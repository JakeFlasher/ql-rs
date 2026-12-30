#![feature(portable_simd)]

use ql_ad::{Dual, Dual2, F64x8, Jet1, Real, SimdTapeScope, TapeScope, TapeVar};
use ql_dml::{
    DeepHedgingError, DeepHedgingMlp, DeepHedgingMlpConfig, DeepHedgingMlpEngine,
    DeepHedgingOptimizer, FbsdeBasisKind, FbsdeDriverReal, FbsdeObstacleSpec, FbsdePayoffKind,
    FrictionConfig, GbmMarketSpec, HedgingPathBatch, HedgingPayoff, HestonMarketSpec,
    IftPayoffKind, IftRiskKind, IndifferenceBaselineMode, MlpActivation, NonlinearFbsdeIftSpec,
    OceRiskMeasure, ProportionalCostBasis, RoughBergomiMarketSpec, SignatureHedgingBasis,
    SignatureHedgingConfig, SignatureHedgingEngine, SignatureHedgingIftSpec, SignaturePolicyMode,
    bsm_european_price_delta_gamma, compute_leland_benchmark, evaluate_bsm_delta_hedge_benchmark,
    evaluate_hedging_strategy, simulate_gbm_hedging_paths, simulate_heston_hedging_paths,
    simulate_rough_bergomi_hedging_paths, try_solve_dbdp_ift, try_solve_signature_hedging_ift,
};

#[test]
fn frictionless_bsm_recovery_and_m_step_error_collapse() {
    let (s0, strike, r, q, vol, maturity) = (100.0, 100.0, 0.03, 0.0, 0.20, 0.5);
    let (bsm_call, bsm_call_delta, _) =
        bsm_european_price_delta_gamma(s0, strike, r, q, vol, maturity, true).unwrap();
    let (bsm_put, bsm_put_delta, _) =
        bsm_european_price_delta_gamma(s0, strike, r, q, vol, maturity, false).unwrap();

    let call_payoff = HedgingPayoff::EuropeanCall {
        strike,
        asset_index: 0,
    };
    let mut std_by_m = Vec::new();
    let mut price_by_m = Vec::new();
    let mut best_call_price = 0.0;
    let mut best_call_delta0 = 0.0;

    for &m in &[2usize, 6, 16] {
        let gbm = GbmMarketSpec::single_asset(s0, vol, r, q, maturity, m);
        let train = simulate_gbm_hedging_paths(&gbm, 1600, true, 101 + m as u64).unwrap();
        let eval = simulate_gbm_hedging_paths(&gbm, 2400, true, 202 + m as u64).unwrap();

        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::Entropic {
                risk_aversion: 0.10,
            },
        );
        cfg.basis = SignatureHedgingBasis::TruncatedSignature;
        cfg.truncation_level = 3;
        cfg.policy_mode = SignaturePolicyMode::SharedWeights;
        cfg.ridge_lambda = 1e-7;

        let (model, rep) =
            SignatureHedgingEngine::fit_and_evaluate(&train, &eval, &call_payoff, &cfg).unwrap();
        assert!(
            model.train_converged && model.train_kkt_grad_inf_norm < 1e-8,
            "Newton KKT failed for M={m}: grad_inf={}",
            model.train_kkt_grad_inf_norm
        );
        std_by_m.push(rep.hedging_error_std);
        price_by_m.push(rep.indifference_price);
        if m == 16 {
            best_call_price = rep.indifference_price;
            best_call_delta0 = rep.initial_hedge[0];
        }
    }

    assert!(
        std_by_m[2] < std_by_m[1] && std_by_m[1] < std_by_m[0],
        "out-of-sample hedging error std must strictly collapse as M grows: {std_by_m:?}"
    );
    assert!(
        std_by_m[2] < 0.62 * std_by_m[0],
        "expected strong M=2 -> M=16 hedging error reduction (>60% variance drop): {std_by_m:?}"
    );
    assert!(
        (price_by_m[2] - bsm_call).abs() < (price_by_m[1] - bsm_call).abs()
            && (price_by_m[1] - bsm_call).abs() < (price_by_m[0] - bsm_call).abs(),
        "indifference price must converge monotonically toward BSM {bsm_call:.4}: {price_by_m:?}"
    );
    assert!(
        (best_call_price - bsm_call).abs() < 0.18,
        "indifference price {best_call_price:.4} vs BSM call {bsm_call:.4}"
    );
    assert!(
        (best_call_delta0 - bsm_call_delta).abs() < 0.02,
        "initial hedge {best_call_delta0:.4} vs BSM delta {bsm_call_delta:.4}"
    );

    // European Put recovery under QuadraticMse & SmoothCvar OCE measures.
    let gbm_put = GbmMarketSpec::single_asset(s0, vol, r, q, maturity, 12);
    let train_p = simulate_gbm_hedging_paths(&gbm_put, 1200, true, 777).unwrap();
    let eval_p = simulate_gbm_hedging_paths(&gbm_put, 1600, true, 888).unwrap();
    let put_payoff = HedgingPayoff::EuropeanPut {
        strike,
        asset_index: 0,
    };

    let mut cfg_mse = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::QuadraticMse {
            variance_weight: 0.5,
        },
    );
    cfg_mse.truncation_level = 3;
    cfg_mse.policy_mode = SignaturePolicyMode::SharedWeights;
    let (put_model, put_rep) =
        SignatureHedgingEngine::fit_and_evaluate(&train_p, &eval_p, &put_payoff, &cfg_mse).unwrap();
    assert!(put_model.train_converged && put_model.train_kkt_grad_inf_norm < 1e-8);
    // Exact Follmer--Schweizer minimum-variance replication capital w* = E[Z_T - W_T] matches BSM put.
    assert!(
        (put_rep.oce_shift_w - bsm_put).abs() < 0.18,
        "put MSE replication capital w* {:.4} vs BSM put {:.4}",
        put_rep.oce_shift_w,
        bsm_put
    );
    // And hedged_risk satisfies exact Mean--Variance OCE identity: E[L] + (lam / 2) * Var(L).
    let expected_mv_risk =
        put_rep.oce_shift_w + 0.25 * put_rep.hedging_error_std * put_rep.hedging_error_std;
    assert!(
        (put_rep.hedged_risk - expected_mv_risk).abs() < 1e-10,
        "QuadraticMse OCE identity mismatch: {} vs {expected_mv_risk}",
        put_rep.hedged_risk
    );
    assert!(
        (put_rep.initial_hedge[0] - bsm_put_delta).abs() < 0.03,
        "put delta {:.4} vs BSM put delta {:.4}",
        put_rep.initial_hedge[0],
        bsm_put_delta
    );

    let cfg_cvar = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::SmoothCvar {
            alpha: 0.90,
            smoothing_eta: 0.15,
        },
    );
    let (cvar_model, cvar_rep) =
        SignatureHedgingEngine::fit_and_evaluate(&train_p, &eval_p, &put_payoff, &cfg_cvar)
            .unwrap();
    assert!(cvar_model.train_converged && cvar_model.train_kkt_grad_inf_norm < 1e-8);
    assert!(cvar_rep.indifference_price >= bsm_put - 0.15);
    assert!(cvar_rep.cvar_95.is_finite() && cvar_rep.cvar_99 >= cvar_rep.cvar_95 - 1e-10);
}

#[test]
fn monotonicity_with_transaction_costs_and_risk_aversion() {
    let gbm = GbmMarketSpec::single_asset(100.0, 0.22, 0.0, 0.0, 0.25, 10);
    let train = simulate_gbm_hedging_paths(&gbm, 1200, true, 303).unwrap();
    let eval = simulate_gbm_hedging_paths(&gbm, 1600, true, 404).unwrap();
    let call = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };

    // 1. Strict monotonicity in proportional transaction cost c_prop:
    //    indifference price strictly increases, turnover strictly decreases.
    let costs = [0.0, 0.0025, 0.0075, 0.015];
    let mut prices_by_cost = Vec::new();
    let mut turnover_by_cost = Vec::new();
    for &c in &costs {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::Entropic { risk_aversion: 0.2 },
        );
        cfg.friction = FrictionConfig::proportional(vec![c], ProportionalCostBasis::Notional);
        cfg.friction.smoothing_eps = 1e-3;
        cfg.baseline_mode = IndifferenceBaselineMode::OptimalTrading;

        let (model, rep) =
            SignatureHedgingEngine::fit_and_evaluate(&train, &eval, &call, &cfg).unwrap();
        assert!(model.train_converged, "failed at c={c}");
        prices_by_cost.push(rep.indifference_price);
        turnover_by_cost.push(rep.mean_turnover_shares);
    }
    for w in prices_by_cost.windows(2) {
        assert!(
            w[1] > w[0] + 1e-3,
            "indifference price must strictly increase with c_prop: {prices_by_cost:?}"
        );
    }
    for w in turnover_by_cost.windows(2) {
        assert!(
            w[1] < w[0] - 1e-3,
            "turnover must strictly decrease as c_prop increases: {turnover_by_cost:?}"
        );
    }

    // 2. Strict monotonicity in risk aversion gamma:
    //    indifference price strictly increases with gamma.
    let gammas = [0.02, 0.10, 0.35, 0.85];
    let mut prices_by_gamma = Vec::new();
    for &g in &gammas {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::Entropic { risk_aversion: g },
        );
        cfg.friction = FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional);
        cfg.friction.smoothing_eps = 1e-3;

        let (model, rep) =
            SignatureHedgingEngine::fit_and_evaluate(&train, &eval, &call, &cfg).unwrap();
        assert!(model.train_converged, "failed at gamma={g}");
        prices_by_gamma.push(rep.indifference_price);
    }
    for w in prices_by_gamma.windows(2) {
        assert!(
            w[1] > w[0] + 1e-3,
            "indifference price must strictly increase with gamma: {prices_by_gamma:?}"
        );
    }

    // 3. Soft-box position limit + quadratic impact + PerShare cost basis preserve strict convexity.
    let mut cfg_box = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::Entropic { risk_aversion: 0.2 },
    );
    cfg_box.friction = FrictionConfig {
        proportional_costs: vec![0.25],
        quadratic_impact: vec![vec![0.4]],
        smoothing_eps: 1e-3,
        cost_basis: ProportionalCostBasis::PerShare,
        terminal_liquidation: true,
        position_limits: Some(vec![0.65]),
        box_penalty_weight: 200.0,
        box_penalty_smoothing: 0.01,
    };
    let (box_model, box_rep) =
        SignatureHedgingEngine::fit_and_evaluate(&train, &eval, &call, &cfg_box).unwrap();
    assert!(box_model.train_converged && box_model.train_kkt_grad_inf_norm < 1e-8);
    assert!(box_rep.mean_quadratic_cost > 0.0 && box_rep.mean_proportional_cost > 0.0);
    assert!(
        box_rep.max_abs_position[0] < 0.78,
        "soft-box penalty should constrain positions near 0.65, got {}",
        box_rep.max_abs_position[0]
    );
}

#[test]
fn deep_hedging_mlp_simd8_grad_parity_and_beats_bsm_under_costs() {
    // Part A: Exact 8-lane ArenaTape<F64x8> gradient parity vs central FD
    // across non-multiple-of-8 batch size (19 paths), all 3 OCE measures, Tanh & SiLU,
    // quadratic impact, and smooth position limits.
    let gbm_small = GbmMarketSpec::single_asset(100.0, 0.25, 0.02, 0.0, 0.25, 5);
    let small_batch = simulate_gbm_hedging_paths(&gbm_small, 19, false, 555).unwrap();
    let call_small = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };
    let small_payoffs = small_batch.evaluate_payoff(&call_small).unwrap();

    let test_cases = [
        (
            OceRiskMeasure::Entropic { risk_aversion: 0.3 },
            MlpActivation::Tanh,
            true,
            ProportionalCostBasis::Notional,
        ),
        (
            OceRiskMeasure::SmoothCvar {
                alpha: 0.85,
                smoothing_eta: 0.25,
            },
            MlpActivation::Silu,
            false,
            ProportionalCostBasis::PerShare,
        ),
        (
            OceRiskMeasure::QuadraticMse {
                variance_weight: 0.4,
            },
            MlpActivation::Silu,
            true,
            ProportionalCostBasis::Notional,
        ),
    ];

    let h_fd = 1e-6;
    for (risk, act, residual_mode, basis) in test_cases {
        let friction = FrictionConfig {
            proportional_costs: vec![if matches!(basis, ProportionalCostBasis::Notional) {
                0.01
            } else {
                0.5
            }],
            quadratic_impact: vec![vec![0.15]],
            smoothing_eps: 1e-2,
            cost_basis: basis,
            terminal_liquidation: true,
            position_limits: Some(vec![1.2]),
            box_penalty_weight: 0.0,
            box_penalty_smoothing: 0.02,
        };
        let mut cfg = DeepHedgingMlpConfig::default_for_assets(1, risk, friction.clone());
        cfg.hidden_dims = vec![5];
        cfg.activation = act;
        cfg.residual_trade_mode = residual_mode;
        cfg.weight_decay = 1e-3;
        cfg.reference_strike = Some(100.0);

        let mut mlp = DeepHedgingMlp::new_initialized(
            1,
            &cfg.hidden_dims,
            vec![100.0],
            vec![100.0],
            act,
            residual_mode,
            friction.position_limits.clone(),
            99,
        )
        .unwrap();
        mlp.oce_shift_w = 2.5;

        let (_, grad_simd) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
            &mlp,
            &small_batch,
            &small_payoffs,
            &cfg,
        )
        .unwrap();

        let n_params = mlp.param_count();
        for idx in 0..grad_simd.len() {
            let mut m_p = mlp.clone();
            let mut m_m = mlp.clone();
            if idx < n_params {
                m_p.params[idx] += h_fd;
                m_m.params[idx] -= h_fd;
            } else {
                m_p.oce_shift_w += h_fd;
                m_m.oce_shift_w -= h_fd;
            }
            let (fp, _) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
                &m_p,
                &small_batch,
                &small_payoffs,
                &cfg,
            )
            .unwrap();
            let (fm, _) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
                &m_m,
                &small_batch,
                &small_payoffs,
                &cfg,
            )
            .unwrap();
            let g_fd = (fp - fm) / (2.0 * h_fd);
            let err = (grad_simd[idx] - g_fd).abs();
            let tol = 1e-6 * (1.0 + g_fd.abs());
            assert!(
                err <= tol,
                "SIMD8 gradient mismatch at idx={idx} for {risk:?}/{act:?}: simd={}, fd={g_fd}, err={err}",
                grad_simd[idx]
            );
        }
    }

    // Part B: Deep Hedging MLP outperforms naive daily BSM delta hedging under proportional costs,
    // learns a Whalley--Wilmott no-trade band, and cross-checks against Leland modified-vol price.
    let (s0, strike, vol, maturity, m_steps) = (100.0, 100.0, 0.20, 30.0 / 365.0, 20);
    let c_prop = 0.01; // 100 bps one-way notional cost
    let gbm = GbmMarketSpec::single_asset(s0, vol, 0.0, 0.0, maturity, m_steps);
    let train = simulate_gbm_hedging_paths(&gbm, 512, true, 1234).unwrap();
    let eval = simulate_gbm_hedging_paths(&gbm, 1024, true, 5678).unwrap();
    let call = HedgingPayoff::EuropeanCall {
        strike,
        asset_index: 0,
    };

    let mut friction = FrictionConfig::proportional(vec![c_prop], ProportionalCostBasis::Notional);
    friction.smoothing_eps = 1e-3;
    friction.position_limits = Some(vec![1.15]);

    let mut cfg_ent = DeepHedgingMlpConfig::default_for_assets(
        1,
        OceRiskMeasure::Entropic { risk_aversion: 0.4 },
        friction.clone(),
    );
    cfg_ent.hidden_dims = vec![14, 14];
    cfg_ent.activation = MlpActivation::Tanh;
    cfg_ent.optimizer = DeepHedgingOptimizer::AdamThenLbfgs {
        adam_epochs: 30,
        learning_rate: 1.5e-2,
        lbfgs_max_iterations: 60,
        lbfgs_memory: 12,
        grad_tol: 1e-6,
    };

    let rep_ent = DeepHedgingMlpEngine::train_and_evaluate_with_bsm_benchmark(
        &train, &eval, &call, vol, &cfg_ent,
    )
    .unwrap();
    let bsm_bench = rep_ent.bsm_delta_benchmark.as_ref().unwrap();
    let leland = rep_ent.leland_benchmark.as_ref().unwrap();

    assert!(
        rep_ent.train_loss_history.last().unwrap() < rep_ent.train_loss_history.first().unwrap(),
        "MLP training objective must decrease"
    );
    assert!(
        rep_ent.evaluation.indifference_price < bsm_bench.indifference_price - 0.10,
        "Deep Hedging MLP risk ({:.4}) must strictly beat naive BSM delta hedging ({:.4})",
        rep_ent.evaluation.indifference_price,
        bsm_bench.indifference_price
    );
    assert!(
        rep_ent.evaluation.mean_total_transaction_cost
            < bsm_bench.mean_total_transaction_cost * 0.85,
        "Deep Hedging MLP cost ({:.4}) must be substantially lower than naive BSM ({:.4})",
        rep_ent.evaluation.mean_total_transaction_cost,
        bsm_bench.mean_total_transaction_cost
    );
    assert!(
        rep_ent.evaluation.mean_turnover_shares < bsm_bench.mean_turnover_shares * 0.85,
        "Deep Hedging MLP turnover ({:.4}) must be substantially lower than naive BSM ({:.4})",
        rep_ent.evaluation.mean_turnover_shares,
        bsm_bench.mean_turnover_shares
    );
    assert!(
        rep_ent.evaluation.cvar_95 < bsm_bench.cvar_95,
        "Deep Hedging MLP CVaR95 ({:.4}) must beat naive BSM ({:.4})",
        rep_ent.evaluation.cvar_95,
        bsm_bench.cvar_95
    );
    assert!(
        rep_ent.evaluation.max_abs_position[0] < 1.15,
        "smooth tanh box limit must strictly enforce |delta| < 1.15"
    );

    // Cross-check analytical Leland modified-volatility & Whalley--Wilmott benchmark.
    let leland_direct = compute_leland_benchmark(
        s0, strike, 0.0, 0.0, vol, maturity, m_steps, true, c_prop, 0.4,
    )
    .unwrap();
    assert_eq!(leland, &leland_direct);
    assert!(leland.leland_volatility > vol && leland.leland_price > leland.bsm_price);
    assert!(leland.whalley_wilmott_band_half_width > 0.0);
    assert!(
        rep_ent.evaluation.indifference_price > leland.bsm_price
            && rep_ent.evaluation.indifference_price < leland.leland_price + 1.2,
        "MLP indifference price {:.4} should exceed frictionless BSM {:.4} and track Leland {:.4}",
        rep_ent.evaluation.indifference_price,
        leland.bsm_price,
        leland.leland_price
    );

    // Verify learned Whalley--Wilmott no-trade / attenuated-trade band around mid-maturity BSM delta.
    let (_, bsm_mid_delta, _) =
        bsm_european_price_delta_gamma(100.0, strike, 0.0, 0.0, vol, 0.5 * maturity, true).unwrap();
    let near_prev = bsm_mid_delta + 0.04;
    let far_prev = bsm_mid_delta + 0.45;
    let d_near = rep_ent
        .model
        .forward_step(0.5, &[100.0], &[near_prev])
        .unwrap()[0];
    let d_far = rep_ent
        .model
        .forward_step(0.5, &[100.0], &[far_prev])
        .unwrap()[0];
    assert!(
        (d_near - near_prev).abs() < (d_far - far_prev).abs(),
        "learned policy should trade less inside the no-trade band (|{:.4}|) than far outside (|{:.4}|)",
        d_near - near_prev,
        d_far - far_prev
    );

    // Also verify SmoothCvar + SiLU + pure Adam optimizer beats naive BSM delta hedging.
    let mut cfg_cvar = DeepHedgingMlpConfig::default_for_assets(
        1,
        OceRiskMeasure::SmoothCvar {
            alpha: 0.90,
            smoothing_eta: 0.15,
        },
        friction,
    );
    cfg_cvar.hidden_dims = vec![12, 12];
    cfg_cvar.activation = MlpActivation::Silu;
    cfg_cvar.optimizer = DeepHedgingOptimizer::Adam {
        learning_rate: 1.5e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        epochs: 70,
        grad_clip: 10.0,
    };
    let rep_cvar = DeepHedgingMlpEngine::train_and_evaluate_with_bsm_benchmark(
        &train, &eval, &call, vol, &cfg_cvar,
    )
    .unwrap();
    let bsm_cvar = rep_cvar.bsm_delta_benchmark.as_ref().unwrap();
    assert!(
        rep_cvar.evaluation.hedged_risk < bsm_cvar.hedged_risk,
        "SmoothCvar SiLU Adam MLP ({:.4}) must beat naive BSM ({:.4})",
        rep_cvar.evaluation.hedged_risk,
        bsm_cvar.hedged_risk
    );
}

#[test]
fn multi_asset_basket_and_non_markovian_asian_signature_advantage() {
    // Part A: Multi-asset correlated basket hedging (d = 2) with both Signature and Deep MLP.
    let gbm_2d = GbmMarketSpec {
        spots: vec![100.0, 100.0],
        vols: vec![0.20, 0.26],
        drifts: vec![0.02, 0.02],
        dividend_yields: vec![0.0, 0.0],
        correlation: Some(vec![vec![1.0, 0.6], vec![0.6, 1.0]]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 8,
    };
    let train_2d = simulate_gbm_hedging_paths(&gbm_2d, 1000, true, 901).unwrap();
    let eval_2d = simulate_gbm_hedging_paths(&gbm_2d, 1200, true, 902).unwrap();
    let basket = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![0.5, 0.5],
    };

    let eval_payoffs_2d = eval_2d.evaluate_payoff(&basket).unwrap();
    let mean_z = eval_payoffs_2d.iter().sum::<f64>() / (eval_payoffs_2d.len() as f64);
    let unhedged_std = (eval_payoffs_2d
        .iter()
        .map(|&z| (z - mean_z).powi(2))
        .sum::<f64>()
        / (eval_payoffs_2d.len() as f64))
        .sqrt();

    let mut cfg_2d = SignatureHedgingConfig::default_for_assets(
        2,
        OceRiskMeasure::Entropic {
            risk_aversion: 0.10,
        },
    );
    cfg_2d.basis = SignatureHedgingBasis::LogSignatureLyndon;
    cfg_2d.truncation_level = 2;
    cfg_2d.friction = FrictionConfig {
        proportional_costs: vec![0.001, 0.0015],
        quadratic_impact: vec![vec![0.05, 0.01], vec![0.01, 0.06]],
        smoothing_eps: 1e-3,
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: false,
        position_limits: None,
        box_penalty_weight: 0.0,
        box_penalty_smoothing: 0.02,
    };
    let (sig_2d_model, sig_2d_rep) =
        SignatureHedgingEngine::fit_and_evaluate(&train_2d, &eval_2d, &basket, &cfg_2d).unwrap();
    assert!(sig_2d_model.train_converged && sig_2d_model.train_kkt_grad_inf_norm < 1e-8);
    assert!(
        sig_2d_rep.initial_hedge[0] > 0.15
            && sig_2d_rep.initial_hedge[0] < 0.40
            && sig_2d_rep.initial_hedge[1] > 0.15
            && sig_2d_rep.initial_hedge[1] < 0.40,
        "2D basket initial hedge should be near ~0.27 each, got {:?}",
        sig_2d_rep.initial_hedge
    );
    assert!(
        sig_2d_rep.hedging_error_std < 0.45 * unhedged_std,
        "2D LogSignature basket hedge std ({:.3}) with quadratic impact must beat unhedged std ({:.3})",
        sig_2d_rep.hedging_error_std,
        unhedged_std
    );
    // Frictionless 2D TruncatedSignature level-2 basket hedge achieves tight replication (< 30% of unhedged std).
    let mut cfg_2d_free = SignatureHedgingConfig::default_for_assets(
        2,
        OceRiskMeasure::Entropic {
            risk_aversion: 0.35,
        },
    );
    cfg_2d_free.basis = SignatureHedgingBasis::TruncatedSignature;
    cfg_2d_free.truncation_level = 2;
    cfg_2d_free.policy_mode = SignaturePolicyMode::SharedWeights;
    cfg_2d_free.ridge_lambda = 1e-7;
    let (sig_2d_free_model, sig_2d_free_rep) =
        SignatureHedgingEngine::fit_and_evaluate(&train_2d, &eval_2d, &basket, &cfg_2d_free)
            .unwrap();
    assert!(sig_2d_free_model.train_converged);
    assert!(
        sig_2d_free_rep.hedging_error_std < 0.30 * unhedged_std,
        "2D frictionless signature basket hedge std ({:.3}) must be < 30% of unhedged std ({:.3})",
        sig_2d_free_rep.hedging_error_std,
        unhedged_std
    );

    let mut mlp_cfg_2d = DeepHedgingMlpConfig::default_for_assets(
        2,
        OceRiskMeasure::QuadraticMse {
            variance_weight: 0.5,
        },
        FrictionConfig::frictionless(2),
    );
    mlp_cfg_2d.hidden_dims = vec![12, 12];
    mlp_cfg_2d.optimizer = DeepHedgingOptimizer::Lbfgs {
        max_iterations: 45,
        memory: 10,
        grad_tol: 1e-6,
    };
    let mlp_2d_rep =
        DeepHedgingMlpEngine::train_and_evaluate(&train_2d, &eval_2d, &basket, &mlp_cfg_2d)
            .unwrap();
    assert!(
        mlp_2d_rep.evaluation.hedging_error_std < 0.35 * unhedged_std,
        "2D Deep Hedging MLP std ({:.3}) must drastically beat unhedged std ({:.3})",
        mlp_2d_rep.evaluation.hedging_error_std,
        unhedged_std
    );

    // Part B: Non-Markovian path-dependent Asian Call — Signature & Lyndon Log-Signature
    // strictly outperform Markovian spot-only basis!
    let gbm_asian = GbmMarketSpec::single_asset(100.0, 0.30, 0.0, 0.0, 1.0, 12);
    let train_a = simulate_gbm_hedging_paths(&gbm_asian, 2400, true, 1111).unwrap();
    let eval_a = simulate_gbm_hedging_paths(&gbm_asian, 2400, true, 2222).unwrap();
    let asian = HedgingPayoff::AsianCall {
        strike: 100.0,
        asset_index: 0,
        include_initial: true,
    };

    let risk_a = OceRiskMeasure::QuadraticMse {
        variance_weight: 1.0,
    };
    let mut cfg_markov = SignatureHedgingConfig::default_for_assets(1, risk_a);
    cfg_markov.basis = SignatureHedgingBasis::MarkovianSpotPoly { degree: 3 };
    cfg_markov.policy_mode = SignaturePolicyMode::SharedWeights;

    let mut cfg_sig = SignatureHedgingConfig::default_for_assets(1, risk_a);
    cfg_sig.basis = SignatureHedgingBasis::TruncatedSignature;
    cfg_sig.truncation_level = 3;
    cfg_sig.policy_mode = SignaturePolicyMode::SharedWeights;

    let mut cfg_logsig = SignatureHedgingConfig::default_for_assets(1, risk_a);
    cfg_logsig.basis = SignatureHedgingBasis::LogSignatureLyndon;
    cfg_logsig.truncation_level = 3;
    cfg_logsig.policy_mode = SignaturePolicyMode::TimeIndexed;
    cfg_logsig.ridge_lambda = 1e-6;

    let (_, rep_markov) =
        SignatureHedgingEngine::fit_and_evaluate(&train_a, &eval_a, &asian, &cfg_markov).unwrap();
    let (m_sig, rep_sig) =
        SignatureHedgingEngine::fit_and_evaluate(&train_a, &eval_a, &asian, &cfg_sig).unwrap();
    let (m_lsig, rep_lsig) =
        SignatureHedgingEngine::fit_and_evaluate(&train_a, &eval_a, &asian, &cfg_logsig).unwrap();

    assert!(m_sig.train_converged && m_lsig.train_converged);
    assert!(
        rep_sig.hedging_error_std < 0.85 * rep_markov.hedging_error_std
            && rep_sig.hedged_risk < rep_markov.hedged_risk,
        "TruncatedSignature Asian hedge (std={:.4}, risk={:.4}) must outperform Markovian spot-only (std={:.4}, risk={:.4})",
        rep_sig.hedging_error_std,
        rep_sig.hedged_risk,
        rep_markov.hedging_error_std,
        rep_markov.hedged_risk
    );
    assert!(
        rep_lsig.hedging_error_std < 0.85 * rep_markov.hedging_error_std
            && rep_lsig.hedged_risk < rep_markov.hedged_risk,
        "LogSignatureLyndon Asian hedge (std={:.4}, risk={:.4}) must outperform Markovian spot-only (std={:.4}, risk={:.4})",
        rep_lsig.hedging_error_std,
        rep_lsig.hedged_risk,
        rep_markov.hedging_error_std,
        rep_markov.hedged_risk
    );

    // Part C: Heston, Rough Bergomi, BarrierUpOutCall, Custom Payoff, and SharedWeights + recurrent inertia.
    let heston_spec = HestonMarketSpec {
        spot: 100.0,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        xi: 0.35,
        rho: -0.65,
        drift: 0.01,
        risk_free_rate: 0.01,
        dividend_yield: 0.0,
        maturity: 0.5,
        n_steps: 6,
        sub_steps_per_rebalance: 4,
    };
    let h_train = simulate_heston_hedging_paths(&heston_spec, 400, true, 31).unwrap();
    let h_eval = simulate_heston_hedging_paths(&heston_spec, 400, true, 32).unwrap();
    let barrier = HedgingPayoff::BarrierUpOutCall {
        strike: 98.0,
        barrier: 122.0,
        asset_index: 0,
    };
    let mut cfg_h = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::Entropic {
            risk_aversion: 0.15,
        },
    );
    cfg_h.policy_mode = SignaturePolicyMode::SharedWeights;
    cfg_h.recurrent_inertia = 0.25;
    cfg_h.include_variance_channel = true;
    let (h_model, h_rep) =
        SignatureHedgingEngine::fit_and_evaluate(&h_train, &h_eval, &barrier, &cfg_h).unwrap();
    assert!(h_model.train_converged && h_rep.indifference_price.is_finite());

    let rb_spec = RoughBergomiMarketSpec {
        spot: 100.0,
        v0: 0.04,
        eta: 1.2,
        rho: -0.7,
        hurst: 0.15,
        risk_free_rate: 0.0,
        maturity: 0.25,
        n_steps: 5,
    };
    let rb_train = simulate_rough_bergomi_hedging_paths(&rb_spec, 300, true, 41).unwrap();
    let rb_eval = simulate_rough_bergomi_hedging_paths(&rb_spec, 300, true, 42).unwrap();
    let custom_z_train = rb_train
        .evaluate_custom_payoff(|path| (path.last().unwrap()[0] - 100.0).max(0.0))
        .unwrap();
    let custom_z_eval = rb_eval
        .evaluate_custom_payoff(|path| (path.last().unwrap()[0] - 100.0).max(0.0))
        .unwrap();
    let rb_cfg = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::Entropic {
            risk_aversion: 0.15,
        },
    );
    let rb_model =
        SignatureHedgingEngine::fit_with_payoffs(&rb_train, &custom_z_train, &rb_cfg).unwrap();
    let rb_rep = rb_model.evaluate(&rb_eval, &custom_z_eval).unwrap();
    assert!(rb_model.train_converged && rb_rep.indifference_price > 0.0);
}

#[test]
fn exact_real_optimality_ift_parity_dual_dual2_tapevar() {
    // Base parameters: q = (S0, sigma, c_prop, gamma, K)
    let q0 = [100.0_f64, 0.22, 0.008, 0.25, 101.0];

    let build_spec = |q: [f64; 5],
                      basis: SignatureHedgingBasis,
                      mode: SignaturePolicyMode,
                      risk_kind: IftRiskKind| {
        SignatureHedgingIftSpec::<f64> {
            spot: q[0],
            vol: q[1],
            rate: 0.02,
            dividend: 0.0,
            maturity: 0.5,
            strike: q[4],
            proportional_cost: q[2],
            quadratic_impact: 0.05,
            risk_aversion: q[3],
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind,
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: true,
            smoothing_eps: 5e-3,
            payoff_smoothing_eps: 0.15, // smooth C^inf across kink for exact 2nd-order FD check
            basis,
            truncation_level: 2,
            policy_mode: mode,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::OptimalTrading,
            ridge_lambda: 1e-4,
            grad_tol: 1e-12,
            max_newton_iters: 80,
            svd_rel_tol: 1e-12,
            n_steps: 4,
            n_paths: 96,
            antithetic: true,
            seed: 2026,
        }
    };

    // 1. Entropic + TimeIndexed + TruncatedSignature: Full 5-parameter Dual<5>, Dual2<5>, TapeVar vs central FD!
    let spec_d1 = SignatureHedgingIftSpec::<Dual<5>> {
        spot: Dual::variable(q0[0], 0),
        vol: Dual::variable(q0[1], 1),
        rate: Dual::from_value(0.02),
        dividend: Dual::from_value(0.0),
        maturity: Dual::from_value(0.5),
        strike: Dual::variable(q0[4], 4),
        proportional_cost: Dual::variable(q0[2], 2),
        quadratic_impact: Dual::from_value(0.05),
        risk_aversion: Dual::variable(q0[3], 3),
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::Entropic,
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: true,
        smoothing_eps: 5e-3,
        payoff_smoothing_eps: 0.15,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 2,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::OptimalTrading,
        ridge_lambda: 1e-4,
        grad_tol: 1e-12,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 4,
        n_paths: 96,
        antithetic: true,
        seed: 2026,
    };
    let rep_d1 = try_solve_signature_hedging_ift(&spec_d1).unwrap();
    assert!(rep_d1.kkt_grad_inf_norm < 1e-11 && rep_d1.baseline_kkt_grad_inf_norm < 1e-11);

    let spec_d2 = SignatureHedgingIftSpec::<Dual2<5>> {
        spot: Dual2::variable(q0[0], 0),
        vol: Dual2::variable(q0[1], 1),
        rate: Dual2::from_value(0.02),
        dividend: Dual2::from_value(0.0),
        maturity: Dual2::from_value(0.5),
        strike: Dual2::variable(q0[4], 4),
        proportional_cost: Dual2::variable(q0[2], 2),
        quadratic_impact: Dual2::from_value(0.05),
        risk_aversion: Dual2::variable(q0[3], 3),
        payoff_kind: spec_d1.payoff_kind,
        risk_kind: spec_d1.risk_kind,
        cost_basis: spec_d1.cost_basis,
        terminal_liquidation: spec_d1.terminal_liquidation,
        smoothing_eps: spec_d1.smoothing_eps,
        payoff_smoothing_eps: spec_d1.payoff_smoothing_eps,
        basis: spec_d1.basis,
        truncation_level: spec_d1.truncation_level,
        policy_mode: spec_d1.policy_mode,
        recurrent_inertia: spec_d1.recurrent_inertia,
        baseline_mode: spec_d1.baseline_mode,
        ridge_lambda: spec_d1.ridge_lambda,
        grad_tol: spec_d1.grad_tol,
        max_newton_iters: spec_d1.max_newton_iters,
        svd_rel_tol: spec_d1.svd_rel_tol,
        n_steps: spec_d1.n_steps,
        n_paths: spec_d1.n_paths,
        antithetic: spec_d1.antithetic,
        seed: spec_d1.seed,
    };
    let rep_d2 = try_solve_signature_hedging_ift(&spec_d2).unwrap();

    // Reverse-mode TapeVar check for both indifference_price and initial_hedge.
    let (tape_p_grad, tape_d0_grad, tape_p_val, tape_d0_val) = {
        let _guard = TapeScope::guard();
        let vars = [
            TapeScope::with_active(|t| t.input(q0[0])),
            TapeScope::with_active(|t| t.input(q0[1])),
            TapeScope::with_active(|t| t.input(q0[2])),
            TapeScope::with_active(|t| t.input(q0[3])),
            TapeScope::with_active(|t| t.input(q0[4])),
        ];
        let spec_tv = SignatureHedgingIftSpec::<TapeVar> {
            spot: vars[0],
            vol: vars[1],
            rate: TapeVar::from_f64(0.02),
            dividend: TapeVar::from_f64(0.0),
            maturity: TapeVar::from_f64(0.5),
            strike: vars[4],
            proportional_cost: vars[2],
            quadratic_impact: TapeVar::from_f64(0.05),
            risk_aversion: vars[3],
            payoff_kind: spec_d1.payoff_kind,
            risk_kind: spec_d1.risk_kind,
            cost_basis: spec_d1.cost_basis,
            terminal_liquidation: spec_d1.terminal_liquidation,
            smoothing_eps: spec_d1.smoothing_eps,
            payoff_smoothing_eps: spec_d1.payoff_smoothing_eps,
            basis: spec_d1.basis,
            truncation_level: spec_d1.truncation_level,
            policy_mode: spec_d1.policy_mode,
            recurrent_inertia: spec_d1.recurrent_inertia,
            baseline_mode: spec_d1.baseline_mode,
            ridge_lambda: spec_d1.ridge_lambda,
            grad_tol: spec_d1.grad_tol,
            max_newton_iters: spec_d1.max_newton_iters,
            svd_rel_tol: spec_d1.svd_rel_tol,
            n_steps: spec_d1.n_steps,
            n_paths: spec_d1.n_paths,
            antithetic: spec_d1.antithetic,
            seed: spec_d1.seed,
        };
        let rep_tv = try_solve_signature_hedging_ift(&spec_tv).unwrap();
        let adj_p = TapeScope::gradient_from(rep_tv.indifference_price);
        let adj_d0 = TapeScope::gradient_from(rep_tv.initial_hedge);
        let gp: [f64; 5] = core::array::from_fn(|i| adj_p.gradient(vars[i]));
        let gd: [f64; 5] = core::array::from_fn(|i| adj_d0.gradient(vars[i]));
        (
            gp,
            gd,
            rep_tv.indifference_price.val,
            rep_tv.initial_hedge.val,
        )
    };

    assert!((rep_d1.indifference_price.val - rep_d2.indifference_price.val).abs() < 1e-13);
    assert!((rep_d1.indifference_price.val - tape_p_val).abs() < 1e-13);
    assert!((rep_d1.initial_hedge.val - tape_d0_val).abs() < 1e-13);

    // Central FD step sizes scaled to each parameter.
    let steps = [1e-3, 1e-4, 1e-5, 1e-4, 1e-3];
    let eval_f64 = |q: [f64; 5]| {
        try_solve_signature_hedging_ift(&build_spec(
            q,
            SignatureHedgingBasis::TruncatedSignature,
            SignaturePolicyMode::TimeIndexed,
            IftRiskKind::Entropic,
        ))
        .unwrap()
    };
    let rep0 = eval_f64(q0);

    for i in 0..5 {
        // Exact machine-precision agreement across Dual, Dual2, and TapeVar.
        assert!(
            (rep_d1.indifference_price.d[i] - rep_d2.indifference_price.d1[i]).abs() < 1e-11,
            "Dual vs Dual2 d1 price mismatch on param {i}"
        );
        assert!(
            (rep_d1.indifference_price.d[i] - tape_p_grad[i]).abs() < 1e-11,
            "Dual vs TapeVar price mismatch on param {i}: {} vs {}",
            rep_d1.indifference_price.d[i],
            tape_p_grad[i]
        );
        assert!(
            (rep_d1.initial_hedge.d[i] - rep_d2.initial_hedge.d1[i]).abs() < 1e-11
                && (rep_d1.initial_hedge.d[i] - tape_d0_grad[i]).abs() < 1e-11,
            "Dual vs Dual2/TapeVar d0 mismatch on param {i}"
        );

        let mut qp = q0;
        let mut qm = q0;
        qp[i] += steps[i];
        qm[i] -= steps[i];
        let rp = eval_f64(qp);
        let rm = eval_f64(qm);

        let fd1_p = (rp.indifference_price - rm.indifference_price) / (2.0 * steps[i]);
        let fd1_d0 = (rp.initial_hedge - rm.initial_hedge) / (2.0 * steps[i]);
        let fd2_p = (rp.indifference_price - 2.0 * rep0.indifference_price + rm.indifference_price)
            / (steps[i] * steps[i]);
        let fd2_d0 = (rp.initial_hedge - 2.0 * rep0.initial_hedge + rm.initial_hedge)
            / (steps[i] * steps[i]);

        assert!(
            (rep_d1.indifference_price.d[i] - fd1_p).abs() <= 1e-5 * (1.0 + fd1_p.abs()),
            "d1 indifference_price mismatch on param {i}: ad={}, fd={fd1_p}",
            rep_d1.indifference_price.d[i]
        );
        assert!(
            (rep_d1.initial_hedge.d[i] - fd1_d0).abs() <= 1e-5 * (1.0 + fd1_d0.abs()),
            "d1 initial_hedge mismatch on param {i}: ad={}, fd={fd1_d0}",
            rep_d1.initial_hedge.d[i]
        );
        assert!(
            (rep_d2.indifference_price.d2[i][i] - fd2_p).abs() <= 2e-4 * (1.0 + fd2_p.abs()),
            "d2 indifference_price mismatch on param {i}: ad={}, fd={fd2_p}",
            rep_d2.indifference_price.d2[i][i]
        );
        assert!(
            (rep_d2.initial_hedge.d2[i][i] - fd2_d0).abs() <= 2e-4 * (1.0 + fd2_d0.abs()),
            "d2 initial_hedge mismatch on param {i}: ad={}, fd={fd2_d0}",
            rep_d2.initial_hedge.d2[i][i]
        );
    }

    // Check selected mixed off-diagonal second partials (S0 x sigma) and (c_prop x gamma).
    for &(a, b) in &[(0usize, 1usize), (2, 3), (0, 4)] {
        let (ha, hb) = (steps[a], steps[b]);
        let mut qpp = q0;
        let mut qpm = q0;
        let mut qmp = q0;
        let mut qmm = q0;
        qpp[a] += ha;
        qpp[b] += hb;
        qpm[a] += ha;
        qpm[b] -= hb;
        qmp[a] -= ha;
        qmp[b] += hb;
        qmm[a] -= ha;
        qmm[b] -= hb;
        let fd_mix_p = (eval_f64(qpp).indifference_price
            - eval_f64(qpm).indifference_price
            - eval_f64(qmp).indifference_price
            + eval_f64(qmm).indifference_price)
            / (4.0 * ha * hb);
        let fd_mix_d0 = (eval_f64(qpp).initial_hedge
            - eval_f64(qpm).initial_hedge
            - eval_f64(qmp).initial_hedge
            + eval_f64(qmm).initial_hedge)
            / (4.0 * ha * hb);
        assert!(
            (rep_d2.indifference_price.d2[a][b] - fd_mix_p).abs() <= 3e-4 * (1.0 + fd_mix_p.abs()),
            "mixed d2 price ({a},{b}): ad={}, fd={fd_mix_p}",
            rep_d2.indifference_price.d2[a][b]
        );
        assert!(
            (rep_d2.initial_hedge.d2[a][b] - fd_mix_d0).abs() <= 3e-4 * (1.0 + fd_mix_d0.abs()),
            "mixed d2 d0 ({a},{b}): ad={}, fd={fd_mix_d0}",
            rep_d2.initial_hedge.d2[a][b]
        );
    }

    // 2. Verify LogSignatureLyndon + SharedWeights + SmoothCvar joint (Theta, w) IFT parity!
    let cvar_kind = IftRiskKind::SmoothCvar {
        alpha: 0.85,
        smoothing_eta: 0.25,
    };
    let spec_cvar_d2 = SignatureHedgingIftSpec::<Dual2<2>> {
        spot: Dual2::variable(q0[0], 0),
        vol: Dual2::variable(q0[1], 1),
        rate: Dual2::from_value(0.02),
        dividend: Dual2::from_value(0.0),
        maturity: Dual2::from_value(0.5),
        strike: Dual2::from_value(q0[4]),
        proportional_cost: Dual2::from_value(q0[2]),
        quadratic_impact: Dual2::from_value(0.05),
        risk_aversion: Dual2::from_value(1.0),
        payoff_kind: IftPayoffKind::AsianCall,
        risk_kind: cvar_kind,
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: true,
        smoothing_eps: 5e-3,
        payoff_smoothing_eps: 0.15,
        basis: SignatureHedgingBasis::LogSignatureLyndon,
        truncation_level: 2,
        policy_mode: SignaturePolicyMode::SharedWeights,
        recurrent_inertia: 0.2,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 1e-4,
        grad_tol: 1e-12,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 4,
        n_paths: 96,
        antithetic: true,
        seed: 2027,
    };
    let rep_cvar_d2 = try_solve_signature_hedging_ift(&spec_cvar_d2).unwrap();
    let eval_cvar_f64 = |s: f64, v: f64| {
        let mut sp = build_spec(
            [s, v, q0[2], 1.0, q0[4]],
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::SharedWeights,
            cvar_kind,
        );
        sp.payoff_kind = IftPayoffKind::AsianCall;
        sp.recurrent_inertia = 0.2;
        sp.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        sp.seed = 2027;
        try_solve_signature_hedging_ift(&sp).unwrap()
    };
    let cvar_p = eval_cvar_f64(q0[0], q0[1] + 1e-4);
    let cvar_m = eval_cvar_f64(q0[0], q0[1] - 1e-4);
    let fd_vega = (cvar_p.hedged_risk - cvar_m.hedged_risk) / 2e-4;
    let fd_volga = (cvar_p.hedged_risk - 2.0 * rep_cvar_d2.hedged_risk.val + cvar_m.hedged_risk)
        / (1e-4 * 1e-4);
    assert!(
        (rep_cvar_d2.hedged_risk.d1[1] - fd_vega).abs() <= 1e-5 * (1.0 + fd_vega.abs()),
        "LogSignature SmoothCvar vega mismatch: ad={}, fd={fd_vega}",
        rep_cvar_d2.hedged_risk.d1[1]
    );
    assert!(
        (rep_cvar_d2.hedged_risk.d2[1][1] - fd_volga).abs() <= 3e-4 * (1.0 + fd_volga.abs()),
        "LogSignature SmoothCvar volga mismatch: ad={}, fd={fd_volga}",
        rep_cvar_d2.hedged_risk.d2[1][1]
    );

    // 3. Verify QuadraticMse IFT parity wrt spot and variance weight (risk_aversion).
    let mut spec_mse_d2 = spec_cvar_d2.clone();
    spec_mse_d2.risk_kind = IftRiskKind::QuadraticMse;
    spec_mse_d2.payoff_kind = IftPayoffKind::EuropeanPut;
    spec_mse_d2.spot = Dual2::variable(q0[0], 0);
    spec_mse_d2.vol = Dual2::from_value(q0[1]);
    spec_mse_d2.risk_aversion = Dual2::variable(0.4, 1);
    let rep_mse_d2 = try_solve_signature_hedging_ift(&spec_mse_d2).unwrap();
    let eval_mse_f64 = |s: f64, lam: f64| {
        let mut sp = build_spec(
            [s, q0[1], q0[2], lam, q0[4]],
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::SharedWeights,
            IftRiskKind::QuadraticMse,
        );
        sp.payoff_kind = IftPayoffKind::EuropeanPut;
        sp.recurrent_inertia = 0.2;
        sp.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        sp.seed = 2027;
        try_solve_signature_hedging_ift(&sp).unwrap()
    };
    let mse_sp = eval_mse_f64(q0[0] + 1e-3, 0.4);
    let mse_sm = eval_mse_f64(q0[0] - 1e-3, 0.4);
    let mse_lp = eval_mse_f64(q0[0], 0.4 + 1e-4);
    let mse_lm = eval_mse_f64(q0[0], 0.4 - 1e-4);
    let fd_mse_ds = (mse_sp.hedged_risk - mse_sm.hedged_risk) / 2e-3;
    let fd_mse_dl = (mse_lp.hedged_risk - mse_lm.hedged_risk) / 2e-4;
    assert!(
        (rep_mse_d2.hedged_risk.d1[0] - fd_mse_ds).abs() <= 1e-5 * (1.0 + fd_mse_ds.abs()),
        "QuadraticMse IFT d/dS0 mismatch: ad={}, fd={fd_mse_ds}",
        rep_mse_d2.hedged_risk.d1[0]
    );
    assert!(
        (rep_mse_d2.hedged_risk.d1[1] - fd_mse_dl).abs() <= 1e-5 * (1.0 + fd_mse_dl.abs()),
        "QuadraticMse IFT d/dlam mismatch: ad={}, fd={fd_mse_dl}",
        rep_mse_d2.hedged_risk.d1[1]
    );
}

#[test]
fn tape_rollback_on_err_and_input_validation_edge_cases() {
    // 1. Scalar TapeScope::rollback_on_err: zero leaked ops on early & singular-Hessian errors.
    {
        let _guard = TapeScope::guard();
        let x_sentinel = TapeScope::with_active(|t| t.input(3.5));
        let y_sentinel = x_sentinel * x_sentinel + x_sentinel * 2.0;
        let len_before = TapeScope::with_active(|t| t.len());

        // 1a. Invalid negative proportional cost
        let bad_cost_spec = SignatureHedgingIftSpec::<TapeVar> {
            spot: TapeScope::with_active(|t| t.input(100.0)),
            vol: TapeScope::with_active(|t| t.input(0.20)),
            rate: TapeVar::from_f64(0.0),
            dividend: TapeVar::from_f64(0.0),
            maturity: TapeVar::from_f64(0.5),
            strike: TapeVar::from_f64(100.0),
            proportional_cost: TapeVar::from_f64(-0.01),
            quadratic_impact: TapeVar::from_f64(0.0),
            risk_aversion: TapeVar::from_f64(0.2),
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind: IftRiskKind::Entropic,
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: false,
            smoothing_eps: 1e-3,
            payoff_smoothing_eps: 0.0,
            basis: SignatureHedgingBasis::TruncatedSignature,
            truncation_level: 2,
            policy_mode: SignaturePolicyMode::TimeIndexed,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::ZeroHedge,
            ridge_lambda: 1e-6,
            grad_tol: 1e-10,
            max_newton_iters: 50,
            svd_rel_tol: 1e-12,
            n_steps: 3,
            n_paths: 32,
            antithetic: true,
            seed: 1,
        };
        let len_after_inputs = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            try_solve_signature_hedging_ift(&bad_cost_spec),
            Err(DeepHedgingError::InvalidInput(_))
        ));
        assert_eq!(
            TapeScope::with_active(|t| t.len()),
            len_after_inputs,
            "TapeScope leaked ops on invalid input error"
        );

        // 1b. Singular IFT Hessian (ridge_lambda = 0 on collinear level-2 step-1 features).
        let mut singular_spec = bad_cost_spec.clone();
        singular_spec.proportional_cost = TapeVar::from_f64(0.0);
        singular_spec.ridge_lambda = 0.0;
        singular_spec.svd_rel_tol = 1e-6;
        let res_sing = try_solve_signature_hedging_ift(&singular_spec);
        assert!(
            matches!(
                res_sing,
                Err(DeepHedgingError::SingularIftHessian(_)
                    | DeepHedgingError::OptimizationFailed(_))
            ),
            "expected singular Hessian or convergence error, got {res_sing:?}"
        );
        assert_eq!(
            TapeScope::with_active(|t| t.len()),
            len_after_inputs,
            "TapeScope leaked ops on singular IFT Hessian error"
        );

        // Sentinel adjoint remains completely intact!
        let adj = TapeScope::gradient_from(y_sentinel);
        assert!((adj.gradient(x_sentinel) - 9.0).abs() < 1e-12);
        assert!(len_after_inputs >= len_before);
    }

    // 1c. Poisoned Dual derivative lane rejected cleanly.
    let mut bad_dual = Dual::<1>::variable(100.0, 0);
    bad_dual.d[0] = f64::NAN;
    let bad_dual_spec = SignatureHedgingIftSpec::<Dual<1>> {
        spot: bad_dual,
        vol: Dual::from_value(0.2),
        rate: Dual::from_value(0.0),
        dividend: Dual::from_value(0.0),
        maturity: Dual::from_value(0.5),
        strike: Dual::from_value(100.0),
        proportional_cost: Dual::from_value(0.0),
        quadratic_impact: Dual::from_value(0.0),
        risk_aversion: Dual::from_value(0.2),
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::Entropic,
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: false,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.0,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 2,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 1e-6,
        grad_tol: 1e-10,
        max_newton_iters: 50,
        svd_rel_tol: 1e-12,
        n_steps: 2,
        n_paths: 16,
        antithetic: true,
        seed: 2,
    };
    assert!(matches!(
        try_solve_signature_hedging_ift(&bad_dual_spec),
        Err(DeepHedgingError::NonFinite(_))
    ));

    // 2. SimdTapeScope::rollback_on_err: zero leaked SIMD tape ops on LATE mid-rollout error!
    {
        let _simd_guard = SimdTapeScope::guard();
        let sentinel_in = SimdTapeScope::input_splat(2.0);
        let sentinel_out = sentinel_in * sentinel_in * 3.0;
        let mlp = DeepHedgingMlp::new_initialized(
            1,
            &[4],
            vec![100.0],
            vec![100.0],
            MlpActivation::Tanh,
            true,
            None,
            7,
        )
        .unwrap();
        let param_vars: Vec<_> = mlp
            .params
            .iter()
            .map(|&v| SimdTapeScope::input_splat(v))
            .collect();
        SimdTapeScope::set_mark();
        let (len_before, mark_before) = SimdTapeScope::with_active(|t| (t.len(), t.mark()));

        // Build a 4-step chunk where steps 0 and 1 are valid (recording ops!) and step 2 has NaN.
        let mut bad_spots = vec![
            vec![100.0],
            vec![101.0],
            vec![f64::NAN],
            vec![103.0],
            vec![104.0],
        ];
        let good_spots = vec![
            vec![100.0],
            vec![101.0],
            vec![102.0],
            vec![103.0],
            vec![104.0],
        ];
        let good_ds = vec![vec![1.0]; 4];
        let norm_t = [0.0, 0.25, 0.5, 0.75, 1.0];
        let dfs = [1.0; 5];
        let spots_chunk: [&[Vec<f64>]; 8] = [
            &good_spots,
            &good_spots,
            &good_spots,
            &bad_spots,
            &good_spots,
            &good_spots,
            &good_spots,
            &good_spots,
        ];
        let ds_chunk: [&[Vec<f64>]; 8] = [&good_ds; 8];
        let fric = FrictionConfig::proportional(vec![0.01], ProportionalCostBasis::Notional);

        let err = mlp.try_forward_simd8_chunk(
            &param_vars,
            &norm_t,
            &dfs,
            &spots_chunk,
            &ds_chunk,
            [1.0; 8],
            &fric,
        );
        assert!(matches!(err, Err(DeepHedgingError::NonFinite(_))));
        let (len_after, mark_after) = SimdTapeScope::with_active(|t| (t.len(), t.mark()));
        assert_eq!(
            (len_after, mark_after),
            (len_before, mark_before),
            "SimdTapeScope leaked ops on late mid-rollout NaN error"
        );

        // Also test mismatched param length error.
        bad_spots[2][0] = 102.0;
        let err_dim = mlp.try_forward_simd8_chunk(
            &param_vars[..param_vars.len() - 1],
            &norm_t,
            &dfs,
            &[&good_spots; 8],
            &ds_chunk,
            [1.0; 8],
            &fric,
        );
        assert!(matches!(
            err_dim,
            Err(DeepHedgingError::DimensionMismatch { .. })
        ));
        assert_eq!(
            SimdTapeScope::with_active(|t| (t.len(), t.mark())),
            (len_before, mark_before)
        );

        // Verify training inside an enclosing active SimdTapeScope preserves outer tape via guard().
        let gbm_tiny = GbmMarketSpec::single_asset(100.0, 0.2, 0.0, 0.0, 0.25, 2);
        let b_tiny = simulate_gbm_hedging_paths(&gbm_tiny, 16, true, 12).unwrap();
        let z_tiny = b_tiny
            .evaluate_payoff(&HedgingPayoff::EuropeanCall {
                strike: 100.0,
                asset_index: 0,
            })
            .unwrap();
        let mut cfg_tiny = DeepHedgingMlpConfig::default_for_assets(
            1,
            OceRiskMeasure::Entropic { risk_aversion: 0.2 },
            FrictionConfig::frictionless(1),
        );
        cfg_tiny.hidden_dims = vec![4];
        cfg_tiny.optimizer = DeepHedgingOptimizer::Adam {
            learning_rate: 1e-2,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            epochs: 3,
            grad_clip: 5.0,
        };
        let _ = DeepHedgingMlpEngine::train_with_payoffs(&b_tiny, &z_tiny, &cfg_tiny).unwrap();
        assert_eq!(
            SimdTapeScope::with_active(|t| (t.len(), t.mark())),
            (len_before, mark_before),
            "nested DeepHedgingMlpEngine::train_with_payoffs must isolate its SIMD tape via guard()"
        );

        // Sentinel SIMD adjoint remains intact: d(3*x^2)/dx at x=2 is 12 across all 8 lanes.
        let adj_s = SimdTapeScope::gradient_from(sentinel_out);
        assert_eq!(adj_s.gradient(sentinel_in), F64x8::splat(12.0));
    }

    // 3. Domain & structural validation edge cases (including M = 1 single-interval market).
    let gbm_m1 = GbmMarketSpec::single_asset(100.0, 0.2, 0.0, 0.0, 0.25, 1);
    let b_m1 = simulate_gbm_hedging_paths(&gbm_m1, 64, true, 99).unwrap();
    let call = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };
    let cfg_m1 = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::Entropic { risk_aversion: 0.1 },
    );
    let (m1_model, m1_rep) =
        SignatureHedgingEngine::fit_and_evaluate(&b_m1, &b_m1, &call, &cfg_m1).unwrap();
    assert!(
        m1_model.train_converged && m1_rep.initial_hedge[0] > 0.3 && m1_rep.initial_hedge[0] < 0.7
    );

    // Caller-supplied path batch with non-monotonic times rejected.
    assert!(
        HedgingPathBatch::from_paths(vec![0.0, 0.5, 0.4], vec![vec![vec![100.0]; 3]; 2], 0.0)
            .is_err()
    );

    // Non-PSD quadratic impact matrix rejected.
    let mut bad_fric = FrictionConfig::frictionless(2);
    bad_fric.quadratic_impact = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
    assert!(bad_fric.validate(2).is_err());

    // Invalid SmoothCvar alpha rejected.
    assert!(
        OceRiskMeasure::SmoothCvar {
            alpha: 1.0,
            smoothing_eta: 0.1
        }
        .validate()
        .is_err()
    );

    // Oversized signature truncation level rejected cleanly without integer overflow.
    let mut bad_lvl_cfg = cfg_m1.clone();
    bad_lvl_cfg.truncation_level = 100;
    assert!(matches!(
        SignatureHedgingEngine::fit_payoff(&b_m1, &call, &bad_lvl_cfg),
        Err(DeepHedgingError::SignatureError(_))
    ));

    // Variance-channel model evaluated on a variance-free batch returns Err instead of panicking.
    let h_spec_tiny = HestonMarketSpec {
        spot: 100.0,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        xi: 0.3,
        rho: -0.5,
        drift: 0.0,
        risk_free_rate: 0.0,
        dividend_yield: 0.0,
        maturity: 0.25,
        n_steps: 2,
        sub_steps_per_rebalance: 2,
    };
    let h_batch_tiny = simulate_heston_hedging_paths(&h_spec_tiny, 32, true, 71).unwrap();
    let mut h_var_cfg = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::Entropic { risk_aversion: 0.2 },
    );
    h_var_cfg.include_variance_channel = true;
    let h_var_model = SignatureHedgingEngine::fit_payoff(&h_batch_tiny, &call, &h_var_cfg).unwrap();
    let no_var_batch = simulate_gbm_hedging_paths(
        &GbmMarketSpec::single_asset(100.0, 0.2, 0.0, 0.0, 0.25, 2),
        16,
        true,
        72,
    )
    .unwrap();
    assert!(matches!(
        h_var_model.evaluate_payoff(&no_var_batch, &call),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    // Invalid DeepHedgingMlp position limits & NaN barrier payoff path rejected cleanly.
    assert!(
        DeepHedgingMlp::new_initialized(
            1,
            &[4],
            vec![100.0],
            vec![100.0],
            MlpActivation::Tanh,
            true,
            Some(vec![-0.5]),
            1,
        )
        .is_err()
    );
    let barrier = HedgingPayoff::BarrierUpOutCall {
        strike: 100.0,
        barrier: 120.0,
        asset_index: 0,
    };
    assert!(matches!(
        barrier.evaluate_path(&[vec![100.0], vec![f64::NAN], vec![110.0]], 0.0),
        Err(DeepHedgingError::NonFinite(_))
    ));
}

#[test]
fn smooth_cvar_zero_wealth_baseline_and_bsm_benchmark_parity() {
    let alpha = 0.90;
    let eta = 0.25;
    let smooth_cvar = OceRiskMeasure::SmoothCvar {
        alpha,
        smoothing_eta: eta,
    };
    let expected_rho0 =
        (eta / (1.0 - alpha)) * (-alpha * alpha.ln() - (1.0 - alpha) * (1.0 - alpha).ln());
    let expected_w0 = eta * (alpha / (1.0 - alpha)).ln();

    assert_eq!(
        OceRiskMeasure::Entropic { risk_aversion: 0.3 }.zero_wealth_risk(),
        0.0
    );
    assert_eq!(
        OceRiskMeasure::QuadraticMse {
            variance_weight: 0.5
        }
        .zero_wealth_risk(),
        0.0
    );
    assert!((smooth_cvar.zero_wealth_risk() - expected_rho0).abs() < 1e-14);

    // Symmetric martingale paths so zero hedging is strictly optimal on a zero liability.
    let sym_batch = HedgingPathBatch::from_paths(
        vec![0.0, 0.25, 0.5],
        vec![
            vec![vec![100.0], vec![106.0], vec![112.0]],
            vec![vec![100.0], vec![106.0], vec![100.0]],
            vec![vec![100.0], vec![94.0], vec![100.0]],
            vec![vec![100.0], vec![94.0], vec![88.0]],
        ],
        0.0,
    )
    .unwrap();
    let zero_payoffs = vec![0.0; 4];

    let mut cfg_zh = SignatureHedgingConfig::default_for_assets(1, smooth_cvar);
    cfg_zh.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
    let model_zh =
        SignatureHedgingEngine::fit_with_payoffs(&sym_batch, &zero_payoffs, &cfg_zh).unwrap();
    let rep_zh = model_zh.evaluate(&sym_batch, &zero_payoffs).unwrap();
    assert!((model_zh.zero_liability_w - expected_w0).abs() < 1e-13);
    assert!((rep_zh.baseline_risk - expected_rho0).abs() < 1e-13);
    assert!((rep_zh.hedged_risk - expected_rho0).abs() < 1e-11);
    assert!(rep_zh.indifference_price.abs() < 1e-11);
    assert!(rep_zh.mean_hedging_error.abs() < 1e-11);
    assert!(rep_zh.funded_pnl.iter().all(|v| v.abs() < 1e-11));

    let mut cfg_opt = cfg_zh.clone();
    cfg_opt.baseline_mode = IndifferenceBaselineMode::OptimalTrading;
    let model_opt =
        SignatureHedgingEngine::fit_with_payoffs(&sym_batch, &zero_payoffs, &cfg_opt).unwrap();
    let rep_opt = model_opt.evaluate(&sym_batch, &zero_payoffs).unwrap();
    assert!((rep_opt.baseline_risk - expected_rho0).abs() < 1e-11);
    assert!((rep_opt.hedged_risk - rep_zh.hedged_risk).abs() < 1e-11);
    assert!(rep_opt.indifference_price.abs() < 1e-11);

    // Optimality-IFT indifference pricing of a zero payoff under SmoothCvar ZeroHedge & OptimalTrading.
    let build_zero_ift = |vol: f64, mode: IndifferenceBaselineMode| SignatureHedgingIftSpec::<f64> {
        spot: 100.0,
        vol,
        rate: 0.0,
        dividend: 0.0,
        maturity: 0.5,
        strike: 10_000.0,
        proportional_cost: 0.05,
        quadratic_impact: 0.0,
        risk_aversion: 1.0,
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::SmoothCvar {
            alpha,
            smoothing_eta: eta,
        },
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: true,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.0,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: mode,
        ridge_lambda: 1e-3,
        grad_tol: 1e-12,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 2,
        n_paths: 32,
        antithetic: true,
        seed: 42,
    };
    let ift_zh =
        try_solve_signature_hedging_ift(&build_zero_ift(0.0, IndifferenceBaselineMode::ZeroHedge))
            .unwrap();
    let ift_opt = try_solve_signature_hedging_ift(&build_zero_ift(
        0.0,
        IndifferenceBaselineMode::OptimalTrading,
    ))
    .unwrap();
    assert!((ift_zh.baseline_risk - expected_rho0).abs() < 1e-13);
    assert!((ift_zh.hedged_risk - expected_rho0).abs() < 1e-12);
    assert!(ift_zh.indifference_price.abs() < 1e-12);
    assert!((ift_opt.baseline_risk - expected_rho0).abs() < 1e-12);
    assert!(ift_opt.indifference_price.abs() < 1e-12);

    // Positive-volatility zero-payoff market: ZeroHedge uses exact rho(0) baseline (never +rho(0) bias),
    // while OptimalTrading yields exact zero indifference price.
    let ift_pos_zh =
        try_solve_signature_hedging_ift(&build_zero_ift(0.20, IndifferenceBaselineMode::ZeroHedge))
            .unwrap();
    let ift_pos_opt = try_solve_signature_hedging_ift(&build_zero_ift(
        0.20,
        IndifferenceBaselineMode::OptimalTrading,
    ))
    .unwrap();
    assert!((ift_pos_zh.baseline_risk - expected_rho0).abs() < 1e-13);
    assert!(ift_pos_zh.indifference_price <= 1e-12);
    assert!(ift_pos_opt.indifference_price.abs() < 1e-12);

    // Standalone BSM delta-hedge benchmark on a zero-payoff far-OTM call.
    let gbm_rn = GbmMarketSpec::single_asset(100.0, 0.20, 0.0, 0.0, 0.5, 4);
    let rn_batch = simulate_gbm_hedging_paths(&gbm_rn, 64, true, 701).unwrap();
    let bsm_zero = evaluate_bsm_delta_hedge_benchmark(
        &rn_batch,
        10_000.0,
        0.20,
        true,
        &FrictionConfig::frictionless(1),
        smooth_cvar,
    )
    .unwrap();
    assert!((bsm_zero.baseline_risk - expected_rho0).abs() < 1e-13);
    assert!((bsm_zero.hedged_risk - expected_rho0).abs() < 1e-12);
    assert!(bsm_zero.indifference_price.abs() < 1e-12);
    assert!(bsm_zero.mean_hedging_error.abs() < 1e-12);

    // DeepHedgingMlpEngine ZeroHedge & OptimalTrading baseline parity with embedded BSM benchmark.
    let gbm_drift = GbmMarketSpec {
        spots: vec![100.0],
        vols: vec![0.20],
        drifts: vec![0.12],
        dividend_yields: vec![0.0],
        correlation: None,
        risk_free_rate: 0.0,
        maturity: 0.25,
        n_steps: 4,
    };
    let train_b = simulate_gbm_hedging_paths(&gbm_drift, 64, true, 702).unwrap();
    let eval_b = simulate_gbm_hedging_paths(&gbm_drift, 64, true, 703).unwrap();
    let call_atm = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };

    let mut mlp_cfg =
        DeepHedgingMlpConfig::default_for_assets(1, smooth_cvar, FrictionConfig::frictionless(1));
    mlp_cfg.hidden_dims = vec![6];
    mlp_cfg.optimizer = DeepHedgingOptimizer::Adam {
        learning_rate: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        epochs: 8,
        grad_clip: 5.0,
    };

    mlp_cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
    let mlp_zh = DeepHedgingMlpEngine::train_and_evaluate_with_bsm_benchmark(
        &train_b, &eval_b, &call_atm, 0.20, &mlp_cfg,
    )
    .unwrap();
    let bsm_zh = mlp_zh.bsm_delta_benchmark.as_ref().unwrap();
    assert!((mlp_zh.evaluation.baseline_risk - expected_rho0).abs() < 1e-13);
    assert!((bsm_zh.baseline_risk - mlp_zh.evaluation.baseline_risk).abs() < 1e-14);
    let bsm_standalone = evaluate_bsm_delta_hedge_benchmark(
        &eval_b,
        100.0,
        0.20,
        true,
        &mlp_cfg.friction,
        smooth_cvar,
    )
    .unwrap();
    assert!((bsm_zh.indifference_price - bsm_standalone.indifference_price).abs() < 1e-13);

    mlp_cfg.baseline_mode = IndifferenceBaselineMode::OptimalTrading;
    let mlp_opt = DeepHedgingMlpEngine::train_and_evaluate_with_bsm_benchmark(
        &train_b, &eval_b, &call_atm, 0.20, &mlp_cfg,
    )
    .unwrap();
    let bsm_opt = mlp_opt.bsm_delta_benchmark.as_ref().unwrap();
    assert!(
        (bsm_opt.baseline_risk - mlp_opt.evaluation.baseline_risk).abs() < 1e-14,
        "embedded BSM benchmark baseline_risk ({}) must equal MLP evaluation baseline_risk ({})",
        bsm_opt.baseline_risk,
        mlp_opt.evaluation.baseline_risk
    );
    assert!(
        ((mlp_opt.evaluation.indifference_price - bsm_opt.indifference_price)
            - (mlp_opt.evaluation.hedged_risk - bsm_opt.hedged_risk))
            .abs()
            < 1e-13
    );

    // Zero-payoff far-OTM call with zero volatility under DeepHedgingMlpEngine ZeroHedge.
    let gbm_zero_vol = GbmMarketSpec::single_asset(100.0, 0.0, 0.0, 0.0, 0.25, 2);
    let zv_batch = simulate_gbm_hedging_paths(&gbm_zero_vol, 16, true, 704).unwrap();
    let far_otm = HedgingPayoff::EuropeanCall {
        strike: 10_000.0,
        asset_index: 0,
    };
    mlp_cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
    let mlp_zero =
        DeepHedgingMlpEngine::train_and_evaluate(&zv_batch, &zv_batch, &far_otm, &mlp_cfg).unwrap();
    assert!((mlp_zero.evaluation.baseline_risk - expected_rho0).abs() < 1e-13);
    assert!(mlp_zero.evaluation.indifference_price.abs() < 1e-12);
}

#[test]
fn smooth_cvar_sharp_tail_ift_parity_dual_dual2_tapevar() {
    let risk_kind = IftRiskKind::SmoothCvar {
        alpha: 0.50,
        smoothing_eta: 1e-5,
    };
    // Choose maturity so the median loss gap across w* puts both active tails past |z| > 37
    // (where naive sig * (1 - sig) collapses to 0 on the positive tail while h_ww > svd_rel_tol).
    let maturity = 0.0085;
    let build_f64 = |spot: f64| SignatureHedgingIftSpec::<f64> {
        spot,
        vol: 1e-3,
        rate: 0.0,
        dividend: 0.0,
        maturity,
        strike: 100.0,
        proportional_cost: 0.0,
        quadratic_impact: 0.0,
        risk_aversion: 1.0,
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind,
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: false,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.0,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 1.0,
        grad_tol: 1e-12,
        max_newton_iters: 100,
        svd_rel_tol: 1e-12,
        n_steps: 1,
        n_paths: 4,
        antithetic: true,
        seed: 2026,
    };

    let s0 = 100.0;
    let h = 1e-5;
    let rep0 = try_solve_signature_hedging_ift(&build_f64(s0)).unwrap();
    // Verify we are strictly past the |z| > 36.74 positive-tail cancellation cliff (h_ww < 1e-11).
    assert!(
        rep0.hessian_condition_number > 1e11,
        "expected extreme-tail SmoothCvar regime (cond > 1e11), got {:.3e}",
        rep0.hessian_condition_number
    );
    let rep_p = try_solve_signature_hedging_ift(&build_f64(s0 + h)).unwrap();
    let rep_m = try_solve_signature_hedging_ift(&build_f64(s0 - h)).unwrap();

    let spec_d1 = SignatureHedgingIftSpec::<Dual<1>> {
        spot: Dual::variable(s0, 0),
        vol: Dual::from_value(1e-3),
        rate: Dual::from_value(0.0),
        dividend: Dual::from_value(0.0),
        maturity: Dual::from_value(maturity),
        strike: Dual::from_value(100.0),
        proportional_cost: Dual::from_value(0.0),
        quadratic_impact: Dual::from_value(0.0),
        risk_aversion: Dual::from_value(1.0),
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind,
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: false,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.0,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 1.0,
        grad_tol: 1e-12,
        max_newton_iters: 100,
        svd_rel_tol: 1e-12,
        n_steps: 1,
        n_paths: 4,
        antithetic: true,
        seed: 2026,
    };
    let rep_d1 = try_solve_signature_hedging_ift(&spec_d1).unwrap();

    let spec_d2 = SignatureHedgingIftSpec::<Dual2<1>> {
        spot: Dual2::variable(s0, 0),
        vol: Dual2::from_value(1e-3),
        rate: Dual2::from_value(0.0),
        dividend: Dual2::from_value(0.0),
        maturity: Dual2::from_value(maturity),
        strike: Dual2::from_value(100.0),
        proportional_cost: Dual2::from_value(0.0),
        quadratic_impact: Dual2::from_value(0.0),
        risk_aversion: Dual2::from_value(1.0),
        payoff_kind: spec_d1.payoff_kind,
        risk_kind: spec_d1.risk_kind,
        cost_basis: spec_d1.cost_basis,
        terminal_liquidation: spec_d1.terminal_liquidation,
        smoothing_eps: spec_d1.smoothing_eps,
        payoff_smoothing_eps: spec_d1.payoff_smoothing_eps,
        basis: spec_d1.basis,
        truncation_level: spec_d1.truncation_level,
        policy_mode: spec_d1.policy_mode,
        recurrent_inertia: spec_d1.recurrent_inertia,
        baseline_mode: spec_d1.baseline_mode,
        ridge_lambda: spec_d1.ridge_lambda,
        grad_tol: spec_d1.grad_tol,
        max_newton_iters: spec_d1.max_newton_iters,
        svd_rel_tol: spec_d1.svd_rel_tol,
        n_steps: spec_d1.n_steps,
        n_paths: spec_d1.n_paths,
        antithetic: spec_d1.antithetic,
        seed: spec_d1.seed,
    };
    let rep_d2 = try_solve_signature_hedging_ift(&spec_d2).unwrap();

    let (tv_p_d1, tv_w_d1, tv_d0_d1) = {
        let _guard = TapeScope::guard();
        let s_var = TapeScope::with_active(|t| t.input(s0));
        let spec_tv = SignatureHedgingIftSpec::<TapeVar> {
            spot: s_var,
            vol: TapeVar::from_f64(1e-3),
            rate: TapeVar::from_f64(0.0),
            dividend: TapeVar::from_f64(0.0),
            maturity: TapeVar::from_f64(maturity),
            strike: TapeVar::from_f64(100.0),
            proportional_cost: TapeVar::from_f64(0.0),
            quadratic_impact: TapeVar::from_f64(0.0),
            risk_aversion: TapeVar::from_f64(1.0),
            payoff_kind: spec_d1.payoff_kind,
            risk_kind: spec_d1.risk_kind,
            cost_basis: spec_d1.cost_basis,
            terminal_liquidation: spec_d1.terminal_liquidation,
            smoothing_eps: spec_d1.smoothing_eps,
            payoff_smoothing_eps: spec_d1.payoff_smoothing_eps,
            basis: spec_d1.basis,
            truncation_level: spec_d1.truncation_level,
            policy_mode: spec_d1.policy_mode,
            recurrent_inertia: spec_d1.recurrent_inertia,
            baseline_mode: spec_d1.baseline_mode,
            ridge_lambda: spec_d1.ridge_lambda,
            grad_tol: spec_d1.grad_tol,
            max_newton_iters: spec_d1.max_newton_iters,
            svd_rel_tol: spec_d1.svd_rel_tol,
            n_steps: spec_d1.n_steps,
            n_paths: spec_d1.n_paths,
            antithetic: spec_d1.antithetic,
            seed: spec_d1.seed,
        };
        let rep_tv = try_solve_signature_hedging_ift(&spec_tv).unwrap();
        let gp = TapeScope::gradient_from(rep_tv.indifference_price).gradient(s_var);
        let gw = TapeScope::gradient_from(rep_tv.oce_shift_w).gradient(s_var);
        let gd0 = TapeScope::gradient_from(rep_tv.initial_hedge).gradient(s_var);
        (gp, gw, gd0)
    };

    let fd1_p = (rep_p.indifference_price - rep_m.indifference_price) / (2.0 * h);
    let fd1_w = (rep_p.oce_shift_w - rep_m.oce_shift_w) / (2.0 * h);
    let fd1_d0 = (rep_p.initial_hedge - rep_m.initial_hedge) / (2.0 * h);
    let fd2_p = (rep_p.indifference_price - 2.0 * rep0.indifference_price
        + rep_m.indifference_price)
        / (h * h);
    let fd2_w = (rep_p.oce_shift_w - 2.0 * rep0.oce_shift_w + rep_m.oce_shift_w) / (h * h);
    let fd2_d0 = (rep_p.initial_hedge - 2.0 * rep0.initial_hedge + rep_m.initial_hedge) / (h * h);

    // Exact machine-precision consistency across Dual (1-pass), TapeVar (1-pass), and Dual2 (2-pass).
    assert!((rep_d1.indifference_price.d[0] - tv_p_d1).abs() < 1e-10);
    assert!((rep_d1.indifference_price.d[0] - rep_d2.indifference_price.d1[0]).abs() < 1e-10);
    assert!((rep_d1.oce_shift_w.d[0] - tv_w_d1).abs() < 1e-10);
    assert!((rep_d1.oce_shift_w.d[0] - rep_d2.oce_shift_w.d1[0]).abs() < 1e-10);
    assert!((rep_d1.initial_hedge.d[0] - tv_d0_d1).abs() < 1e-10);
    assert!((rep_d1.initial_hedge.d[0] - rep_d2.initial_hedge.d1[0]).abs() < 1e-10);

    // Tight parity against central finite differences on both 1st and 2nd derivatives.
    assert!(
        (rep_d1.indifference_price.d[0] - fd1_p).abs() <= 1e-5 * (1.0 + fd1_p.abs()),
        "sharp SmoothCvar d1 price mismatch: ad={}, fd={fd1_p}",
        rep_d1.indifference_price.d[0]
    );
    assert!(
        (rep_d1.oce_shift_w.d[0] - fd1_w).abs() <= 1e-5 * (1.0 + fd1_w.abs()),
        "sharp SmoothCvar d1 oce_shift_w mismatch: ad={}, fd={fd1_w}",
        rep_d1.oce_shift_w.d[0]
    );
    assert!(
        (rep_d1.initial_hedge.d[0] - fd1_d0).abs() <= 1e-5 * (1.0 + fd1_d0.abs()),
        "sharp SmoothCvar d1 initial_hedge mismatch: ad={}, fd={fd1_d0}",
        rep_d1.initial_hedge.d[0]
    );
    assert!(
        (rep_d2.indifference_price.d2[0][0] - fd2_p).abs() <= 5e-4 * (1.0 + fd2_p.abs()),
        "sharp SmoothCvar d2 price mismatch: ad={}, fd={fd2_p}",
        rep_d2.indifference_price.d2[0][0]
    );
    assert!(
        (rep_d2.oce_shift_w.d2[0][0] - fd2_w).abs() <= 5e-4 * (1.0 + fd2_w.abs()),
        "sharp SmoothCvar d2 oce_shift_w mismatch: ad={}, fd={fd2_w}",
        rep_d2.oce_shift_w.d2[0][0]
    );
    assert!(
        (rep_d2.initial_hedge.d2[0][0] - fd2_d0).abs() <= 5e-4 * (1.0 + fd2_d0.abs()),
        "sharp SmoothCvar d2 initial_hedge mismatch: ad={}, fd={fd2_d0}",
        rep_d2.initial_hedge.d2[0][0]
    );
}

fn symmetric_one_step_paths() -> HedgingPathBatch {
    HedgingPathBatch::from_paths(
        vec![0.0, 1.0],
        vec![
            vec![vec![100.0], vec![99.0]],
            vec![vec![100.0], vec![101.0]],
        ],
        0.0,
    )
    .unwrap()
}

#[test]
fn quadratic_one_step_solution_counts_the_final_accepted_update() {
    let paths = symmetric_one_step_paths();
    let mut cfg = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::QuadraticMse {
            variance_weight: 1.0,
        },
    );
    cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
    cfg.ridge_lambda = 1.0;
    cfg.max_newton_iters = 1;
    // Equal probabilities give J(δ) = 1 + (1 - δ)² / 2 + δ² / 2.
    let fit = SignatureHedgingEngine::fit_with_payoffs(&paths, &[0.0, 2.0], &cfg).unwrap();
    assert!(fit.train_converged);
    assert!((2.0 * fit.weights[0] - 1.0).abs() <= f64::EPSILON);
    assert_eq!(fit.train_iterations, 1);
    let flat = SignatureHedgingEngine::fit_with_payoffs(&paths, &[0.0, 0.0], &cfg).unwrap();
    assert_eq!(flat.train_iterations, 0);
}

#[test]
fn smooth_cvar_fit_handles_a_payoff_spread_larger_than_max_cash() {
    let paths =
        HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![100.0], vec![100.0]]; 2], 0.0)
            .unwrap();
    // Losses are ±10η. At α=0.4, u=exp(w/η) solves 1.2u² + b u − 0.8 = 0.
    let b = 0.4 * 10_f64.cosh();
    let shift = (1.6 / (b + (b * b + 3.84).sqrt())).ln();
    let risk = shift + ((10.0 - shift).exp().ln_1p() + (-10.0 - shift).exp().ln_1p()) / 1.2;
    for eta in [1.0, 1e307] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.4,
                smoothing_eta: eta,
            },
        );
        cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        cfg.ridge_lambda = 1.0;
        let payoffs = [-10.0 * eta, 10.0 * eta];
        for threshold in [1024, 0] {
            cfg.lbfgs_dim_threshold = threshold;
            let fit = SignatureHedgingEngine::fit_with_payoffs(&paths, &payoffs, &cfg).unwrap();
            let report = fit.evaluate(&paths, &payoffs).unwrap();
            assert!(fit.train_converged);
            assert_eq!(fit.weights, [0.0]);
            assert!((fit.oce_shift_w / eta - shift).abs() <= 16.0 * f64::EPSILON * shift.abs());
            assert!((report.hedged_risk / eta - risk).abs() <= 16.0 * f64::EPSILON * risk);
        }
    }
}

#[test]
fn wide_polynomial_basis_satisfies_smooth_cvar_stationarity() {
    let paths = symmetric_one_step_paths();
    let eta = 0.01;
    let mut cfg = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::SmoothCvar {
            alpha: 0.5,
            smoothing_eta: eta,
        },
    );
    cfg.ridge_lambda = 1.0;
    cfg.policy_mode = SignaturePolicyMode::SharedWeights;
    cfg.basis = SignatureHedgingBasis::MarkovianSpotPoly { degree: 1024 };
    let fit = SignatureHedgingEngine::fit_with_payoffs(&paths, &[0.0, 2.0], &cfg).unwrap();
    // At t=0 only the intercept is active. The two losses δ and 2−δ are symmetric
    // about w*=1. The derivative of the ridge-regularized risk is δ + tanh((δ−1)/2η).
    let delta = fit.weights[0];
    assert!(fit.train_converged);
    assert!((delta + ((delta - 1.0) / (2.0 * eta)).tanh()).abs() <= cfg.grad_tol);
    assert!((fit.oce_shift_w - 1.0).abs() <= cfg.grad_tol);
    assert!(fit.weights[1..].iter().all(|&w| w == 0.0));
    assert!(fit.zero_liability_weights.iter().all(|&w| w == 0.0));
    assert_eq!(fit.zero_liability_w, 0.0);
    cfg.basis = SignatureHedgingBasis::MarkovianSpotPoly { degree: usize::MAX };
    assert!(matches!(
        SignatureHedgingEngine::fit_with_payoffs(&paths, &[0.0, 2.0], &cfg),
        Err(DeepHedgingError::SignatureError(_))
    ));
}

#[test]
fn dense_and_matrix_free_solvers_reject_overflowing_gradient_coordinates() {
    // At zero hedge the last coordinate is (S²/2 − S²) / 2. Rounding the
    // path derivatives separately gives inf − inf, which cannot certify a zero norm.
    let s = 2_f64.powi(600);
    let mut batch = HedgingPathBatch::from_paths(
        vec![0.0, 1.0, 2.0],
        vec![
            vec![vec![s], vec![s], vec![s * 0.5]],
            vec![vec![s], vec![s], vec![s * 1.5]],
        ],
        0.0,
    )
    .unwrap();
    batch.variances = Some(vec![
        vec![vec![1.0], vec![s], vec![1.0]],
        vec![vec![1.0], vec![s * 2.0], vec![1.0]],
    ]);
    let mut cfg = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::QuadraticMse {
            variance_weight: 1.0,
        },
    );
    cfg.include_variance_channel = true;
    cfg.truncation_level = 1;
    cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
    for threshold in [1024, 0] {
        cfg.lbfgs_dim_threshold = threshold;
        assert!(matches!(
            SignatureHedgingEngine::fit_with_payoffs(&batch, &[0.0, 0.0], &cfg),
            Err(DeepHedgingError::NonFinite(_))
        ));
    }
}

#[test]
fn quadratic_impact_psd_is_independent_of_cash_scale() {
    let validate = |impact: Vec<Vec<f64>>| {
        let n = impact.len();
        let mut friction = FrictionConfig::frictionless(n);
        friction.quadratic_impact = impact;
        friction.validate(n)
    };
    for impact in [
        vec![vec![-1e-20]],
        vec![vec![0.0, 1e-12], vec![1e-12, 0.0]],
        vec![vec![1e-250, 2e-250], vec![2e-250, 1e-250]],
        vec![vec![1e-250, 1e-12], vec![-1e-12, 1e-250]],
    ] {
        assert!(matches!(
            validate(impact),
            Err(DeepHedgingError::InvalidInput(_))
        ));
    }
    validate(vec![vec![f64::MAX]]).unwrap();
    validate(vec![vec![1e-250, 1.0], vec![1.0, 1e250]]).unwrap();
}

#[test]
fn correlation_psd_zero_pivot_and_input_validation_regressions() {
    // 1. Indefinite correlation matrix with a zero intermediate Cholesky pivot must be rejected.
    let base_3d = GbmMarketSpec {
        spots: vec![100.0, 100.0, 100.0],
        vols: vec![0.20, 0.20, 0.20],
        drifts: vec![0.0, 0.0, 0.0],
        dividend_yields: vec![0.0, 0.0, 0.0],
        correlation: None,
        risk_free_rate: 0.0,
        maturity: 0.5,
        n_steps: 4,
    };

    let mut indef_spec = base_3d.clone();
    indef_spec.correlation = Some(vec![
        vec![1.0, 1.0, 0.0],
        vec![1.0, 1.0, 1.0],
        vec![0.0, 1.0, 1.0],
    ]);
    assert!(matches!(
        simulate_gbm_hedging_paths(&indef_spec, 16, true, 1),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    let mut indef_spec_2 = base_3d.clone();
    indef_spec_2.correlation = Some(vec![
        vec![1.0, 1.0, 0.5],
        vec![1.0, 1.0, -0.5],
        vec![0.5, -0.5, 1.0],
    ]);
    assert!(matches!(
        simulate_gbm_hedging_paths(&indef_spec_2, 16, true, 2),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    // det(C) = (1 − r²)(1 − t²) − (s − rt)². A tiny pivot can support nonzero s − rt.
    for (r, t, s, valid) in [
        (1.0, 0.0, 1e-12, false),
        (1_f64.next_down(), 0.0, 1e-8, true),
        (1_f64.next_down(), 0.0, 2e-8, false),
        (-1_f64.next_down(), -0.2, 0.2000000146000966, true),
        (1_f64.next_down(), 0.9999999999, 0.9999999999 + 1e-12, false),
    ] {
        let mut spec = base_3d.clone();
        spec.correlation = Some(vec![vec![1.0, r, t], vec![r, 1.0, s], vec![t, s, 1.0]]);
        assert_eq!(
            simulate_gbm_hedging_paths(&spec, 16, true, 1).is_ok(),
            valid
        );
        // Adding an independent fourth asset must leave these bounds unchanged.
        spec.spots.push(100.0);
        spec.vols.push(0.2);
        spec.drifts.push(0.0);
        spec.dividend_yields.push(0.0);
        let corr = spec.correlation.as_mut().unwrap();
        for row in &mut *corr {
            row.push(0.0);
        }
        corr.push(vec![0.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            simulate_gbm_hedging_paths(&spec, 16, true, 1).is_ok(),
            valid
        );
    }

    // Valid rank-1 and rank-2 PSD correlation matrices must still succeed cleanly.
    let mut rank1_spec = base_3d.clone();
    rank1_spec.correlation = Some(vec![
        vec![1.0, 1.0, 1.0],
        vec![1.0, 1.0, 1.0],
        vec![1.0, 1.0, 1.0],
    ]);
    let rank1_batch = simulate_gbm_hedging_paths(&rank1_spec, 16, true, 3).unwrap();
    for path in &rank1_batch.spots {
        for step in path {
            assert!((step[0] - step[1]).abs() < 1e-12 && (step[0] - step[2]).abs() < 1e-12);
        }
    }

    let mut rank2_spec = base_3d;
    rank2_spec.correlation = Some(vec![
        vec![1.0, 1.0, 0.5],
        vec![1.0, 1.0, 0.5],
        vec![0.5, 0.5, 1.0],
    ]);
    let rank2_batch = simulate_gbm_hedging_paths(&rank2_spec, 16, true, 4).unwrap();
    for path in &rank2_batch.spots {
        for step in path {
            assert!((step[0] - step[1]).abs() < 1e-12);
        }
    }

    // 2. SignatureHedgingModel::predict_path_hedges bounds, finiteness, and weight guards
    //    (specifically exercising MarkovianSpotPoly and unchecked-overflow protection).
    let gbm_2d = GbmMarketSpec {
        spots: vec![100.0, 100.0],
        vols: vec![0.20, 0.25],
        drifts: vec![0.0, 0.0],
        dividend_yields: vec![0.0, 0.0],
        correlation: Some(vec![vec![1.0, 0.4], vec![0.4, 1.0]]),
        risk_free_rate: 0.0,
        maturity: 0.5,
        n_steps: 3,
    };
    let batch_2d = simulate_gbm_hedging_paths(&gbm_2d, 32, true, 55).unwrap();
    let basket = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![0.5, 0.5],
    };
    let mut cfg_poly = SignatureHedgingConfig::default_for_assets(
        2,
        OceRiskMeasure::Entropic { risk_aversion: 0.2 },
    );
    cfg_poly.basis = SignatureHedgingBasis::MarkovianSpotPoly { degree: 2 };
    cfg_poly.policy_mode = SignaturePolicyMode::SharedWeights;
    let mut poly_model = SignatureHedgingEngine::fit_payoff(&batch_2d, &basket, &cfg_poly).unwrap();

    // Short asset row returns DimensionMismatch instead of panicking.
    let short_spots = vec![
        vec![100.0, 100.0],
        vec![101.0],
        vec![102.0, 99.0],
        vec![103.0, 98.0],
    ];
    assert!(matches!(
        poly_model.predict_path_hedges(&batch_2d.times, &short_spots, None),
        Err(DeepHedgingError::DimensionMismatch {
            expected: 2,
            actual: 1,
            ..
        })
    ));

    // NaN spot and NaN time return NonFinite.
    let nan_spots = vec![
        vec![100.0, 100.0],
        vec![101.0, f64::NAN],
        vec![102.0, 99.0],
        vec![103.0, 98.0],
    ];
    assert!(matches!(
        poly_model.predict_path_hedges(&batch_2d.times, &nan_spots, None),
        Err(DeepHedgingError::NonFinite(_))
    ));
    let nan_times = vec![0.0, f64::NAN, 0.3, 0.5];
    assert!(matches!(
        poly_model.predict_path_hedges(&nan_times, &batch_2d.spots[0], None),
        Err(DeepHedgingError::NonFinite(_))
    ));

    // Non-positive spot and non-monotonic times return InvalidInput.
    let nonpos_spots = vec![
        vec![100.0, 100.0],
        vec![101.0, 0.0],
        vec![102.0, 99.0],
        vec![103.0, 98.0],
    ];
    assert!(matches!(
        poly_model.predict_path_hedges(&batch_2d.times, &nonpos_spots, None),
        Err(DeepHedgingError::InvalidInput(_))
    ));
    let bad_times = vec![0.0, 0.3, 0.2, 0.5];
    assert!(matches!(
        poly_model.predict_path_hedges(&bad_times, &batch_2d.spots[0], None),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    // Externally truncated or NaN weights are rejected cleanly.
    let orig_weights = poly_model.weights.clone();
    poly_model.weights.pop();
    assert!(matches!(
        poly_model.predict_path_hedges(&batch_2d.times, &batch_2d.spots[0], None),
        Err(DeepHedgingError::DimensionMismatch { .. })
    ));
    poly_model.weights = orig_weights;
    poly_model.weights[0] = f64::NAN;
    assert!(matches!(
        poly_model.predict_path_hedges(&batch_2d.times, &batch_2d.spots[0], None),
        Err(DeepHedgingError::NonFinite(_))
    ));

    // Overflowing MarkovianSpotPoly degree returns SignatureError cleanly.
    let mut cfg_overflow = cfg_poly.clone();
    for degree in [usize::MAX, usize::MAX / 4] {
        cfg_overflow.basis = SignatureHedgingBasis::MarkovianSpotPoly { degree };
        assert!(matches!(
            SignatureHedgingEngine::fit_payoff(&batch_2d, &basket, &cfg_overflow),
            Err(DeepHedgingError::SignatureError(_))
        ));
    }

    // 3. Subnormal smoothing widths where eps^2 == 0.0 are rejected across all configs.
    let mut sub_fric = FrictionConfig::proportional(vec![0.01], ProportionalCostBasis::Notional);
    sub_fric.smoothing_eps = 1e-200;
    assert!(matches!(
        sub_fric.validate(1),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    let mut sub_box = FrictionConfig::frictionless(1);
    sub_box.position_limits = Some(vec![1.0]);
    sub_box.box_penalty_smoothing = 1e-200;
    assert!(matches!(
        sub_box.validate(1),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    assert!(matches!(
        OceRiskMeasure::SmoothCvar {
            alpha: 0.90,
            smoothing_eta: 1e-200,
        }
        .validate(),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    let base_ift = SignatureHedgingIftSpec::<f64> {
        spot: 100.0,
        vol: 0.20,
        rate: 0.0,
        dividend: 0.0,
        maturity: 0.5,
        strike: 100.0,
        proportional_cost: 0.01,
        quadratic_impact: 0.0,
        risk_aversion: 0.2,
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::Entropic,
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: false,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.0,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 1e-3,
        grad_tol: 1e-10,
        max_newton_iters: 50,
        svd_rel_tol: 1e-12,
        n_steps: 2,
        n_paths: 16,
        antithetic: true,
        seed: 7,
    };
    let mut ift_sub_eps = base_ift.clone();
    ift_sub_eps.smoothing_eps = 1e-200;
    assert!(matches!(
        try_solve_signature_hedging_ift(&ift_sub_eps),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    let mut ift_sub_cvar = base_ift.clone();
    ift_sub_cvar.risk_kind = IftRiskKind::SmoothCvar {
        alpha: 0.90,
        smoothing_eta: 1e-200,
    };
    assert!(matches!(
        try_solve_signature_hedging_ift(&ift_sub_cvar),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    let mut ift_sub_pay = base_ift;
    ift_sub_pay.payoff_smoothing_eps = 1e-200;
    assert!(matches!(
        try_solve_signature_hedging_ift(&ift_sub_pay),
        Err(DeepHedgingError::InvalidInput(_))
    ));
}

#[test]
fn tiny_smoothing_width_convergence_ift_ad_and_drifted_zero_liability_w() {
    let call = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };

    // 1. Smoothing widths below the 1e-100 minimum floor are rejected across all entry points.
    let mut below_floor_fric =
        FrictionConfig::proportional(vec![0.01], ProportionalCostBasis::Notional);
    below_floor_fric.smoothing_eps = 1e-101;
    assert!(matches!(
        below_floor_fric.validate(1),
        Err(DeepHedgingError::InvalidInput(_))
    ));
    let mut below_floor_box = FrictionConfig::frictionless(1);
    below_floor_box.position_limits = Some(vec![1.0]);
    below_floor_box.box_penalty_smoothing = 1e-101;
    assert!(matches!(
        below_floor_box.validate(1),
        Err(DeepHedgingError::InvalidInput(_))
    ));
    assert!(matches!(
        OceRiskMeasure::SmoothCvar {
            alpha: 0.90,
            smoothing_eta: 1e-101,
        }
        .validate(),
        Err(DeepHedgingError::InvalidInput(_))
    ));
    assert!(matches!(
        call.evaluate_path(&[vec![100.0], vec![105.0]], 1e-101),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    // 2. SignatureHedgingEngine::fit_payoff at smoothing_eps = 1e-100 and 1e-90 converges
    //    to the ATM delta (~0.50, never stalling at zero weights) for 1-step and 4-step
    //    TimeIndexed and SharedWeights policies.
    for &eps in &[1e-100, 1e-90] {
        for &n_steps in &[1usize, 4] {
            let batch = simulate_gbm_hedging_paths(
                &GbmMarketSpec::single_asset(100.0, 0.20, 0.0, 0.0, 0.5, n_steps),
                64,
                true,
                17,
            )
            .unwrap();
            for mode in [
                SignaturePolicyMode::TimeIndexed,
                SignaturePolicyMode::SharedWeights,
            ] {
                let mut cfg = SignatureHedgingConfig::default_for_assets(
                    1,
                    OceRiskMeasure::Entropic { risk_aversion: 0.2 },
                );
                cfg.policy_mode = mode;
                cfg.truncation_level = 1;
                cfg.friction = FrictionConfig {
                    smoothing_eps: eps,
                    ..FrictionConfig::proportional(vec![0.01], ProportionalCostBasis::Notional)
                };
                let model = SignatureHedgingEngine::fit_payoff(&batch, &call, &cfg).unwrap();
                assert!(model.weights.iter().all(|w| w.is_finite()));
                assert!(
                    (model.weights[0] - 0.50).abs() < 0.12,
                    "expected ATM delta_0* near 0.50 at eps={eps:.0e} steps={n_steps} mode={mode:?}, got {}",
                    model.weights[0]
                );
                if n_steps == 1 {
                    assert!(
                        model.train_converged && model.train_kkt_grad_inf_norm < 1e-10,
                        "expected full convergence at eps={eps:.0e} steps=1 mode={mode:?}: conv={} grad={:.2e}",
                        model.train_converged,
                        model.train_kkt_grad_inf_norm
                    );
                }
            }
        }
    }

    // 3. try_solve_signature_hedging_ift across f64, Dual<2>, Dual2<2>, and TapeVar at
    //    smoothing_eps = 1e-100 and 1e-90 on ATM and far-OTM zero-payoff calls.
    for &eps in &[1e-100, 1e-90] {
        for &(spot, strike, c_prop, n_steps, baseline, risk_kind, is_atm) in &[
            (
                100.0,
                100.0,
                0.01,
                1usize,
                IndifferenceBaselineMode::ZeroHedge,
                IftRiskKind::Entropic,
                true,
            ),
            (
                100.0,
                10_000.0,
                0.05,
                2usize,
                IndifferenceBaselineMode::ZeroHedge,
                IftRiskKind::Entropic,
                false,
            ),
            (
                100.0,
                10_000.0,
                0.05,
                2usize,
                IndifferenceBaselineMode::OptimalTrading,
                IftRiskKind::Entropic,
                false,
            ),
            (
                100.0,
                100.0,
                0.01,
                1usize,
                IndifferenceBaselineMode::ZeroHedge,
                IftRiskKind::SmoothCvar {
                    alpha: 0.90,
                    smoothing_eta: 0.15,
                },
                true,
            ),
            (
                100.0,
                10_000.0,
                0.05,
                2usize,
                IndifferenceBaselineMode::ZeroHedge,
                IftRiskKind::QuadraticMse,
                false,
            ),
            (
                100_000.0,
                10_000_000.0,
                0.05,
                2usize,
                IndifferenceBaselineMode::ZeroHedge,
                IftRiskKind::Entropic,
                false,
            ),
        ] {
            let spec_f = SignatureHedgingIftSpec::<f64> {
                spot,
                vol: 0.20,
                rate: 0.0,
                dividend: 0.0,
                maturity: 0.5,
                strike,
                proportional_cost: c_prop,
                quadratic_impact: 0.0,
                risk_aversion: 0.2,
                payoff_kind: IftPayoffKind::EuropeanCall,
                risk_kind,
                cost_basis: ProportionalCostBasis::Notional,
                terminal_liquidation: true,
                smoothing_eps: eps,
                payoff_smoothing_eps: 0.0,
                basis: SignatureHedgingBasis::TruncatedSignature,
                truncation_level: 1,
                policy_mode: SignaturePolicyMode::TimeIndexed,
                recurrent_inertia: 0.0,
                baseline_mode: baseline,
                ridge_lambda: 1e-4,
                grad_tol: 1e-10,
                max_newton_iters: 80,
                svd_rel_tol: 1e-12,
                n_steps,
                n_paths: 64,
                antithetic: true,
                seed: 23,
            };
            let rf = try_solve_signature_hedging_ift(&spec_f).unwrap();
            assert!(rf.kkt_grad_inf_norm < 1e-10);
            if is_atm {
                assert!((rf.initial_hedge - 0.50).abs() < 0.10);
            } else {
                assert!(rf.initial_hedge.abs() < 1e-80);
                assert!(rf.indifference_price.abs() < 1e-80);
            }

            let spec_d1 = SignatureHedgingIftSpec::<Dual<2>> {
                spot: Dual::variable(spot, 0),
                vol: Dual::variable(0.20, 1),
                rate: Dual::from_value(0.0),
                dividend: Dual::from_value(0.0),
                maturity: Dual::from_value(0.5),
                strike: Dual::from_value(strike),
                proportional_cost: Dual::from_value(c_prop),
                quadratic_impact: Dual::from_value(0.0),
                risk_aversion: Dual::from_value(0.2),
                payoff_kind: spec_f.payoff_kind,
                risk_kind: spec_f.risk_kind,
                cost_basis: spec_f.cost_basis,
                terminal_liquidation: spec_f.terminal_liquidation,
                smoothing_eps: eps,
                payoff_smoothing_eps: 0.0,
                basis: spec_f.basis,
                truncation_level: spec_f.truncation_level,
                policy_mode: spec_f.policy_mode,
                recurrent_inertia: spec_f.recurrent_inertia,
                baseline_mode: spec_f.baseline_mode,
                ridge_lambda: spec_f.ridge_lambda,
                grad_tol: spec_f.grad_tol,
                max_newton_iters: spec_f.max_newton_iters,
                svd_rel_tol: spec_f.svd_rel_tol,
                n_steps,
                n_paths: spec_f.n_paths,
                antithetic: spec_f.antithetic,
                seed: spec_f.seed,
            };
            let rd1 = try_solve_signature_hedging_ift(&spec_d1).unwrap();

            let spec_d2 = SignatureHedgingIftSpec::<Dual2<2>> {
                spot: Dual2::variable(spot, 0),
                vol: Dual2::variable(0.20, 1),
                rate: Dual2::from_value(0.0),
                dividend: Dual2::from_value(0.0),
                maturity: Dual2::from_value(0.5),
                strike: Dual2::from_value(strike),
                proportional_cost: Dual2::from_value(c_prop),
                quadratic_impact: Dual2::from_value(0.0),
                risk_aversion: Dual2::from_value(0.2),
                payoff_kind: spec_f.payoff_kind,
                risk_kind: spec_f.risk_kind,
                cost_basis: spec_f.cost_basis,
                terminal_liquidation: spec_f.terminal_liquidation,
                smoothing_eps: eps,
                payoff_smoothing_eps: 0.0,
                basis: spec_f.basis,
                truncation_level: spec_f.truncation_level,
                policy_mode: spec_f.policy_mode,
                recurrent_inertia: spec_f.recurrent_inertia,
                baseline_mode: spec_f.baseline_mode,
                ridge_lambda: spec_f.ridge_lambda,
                grad_tol: spec_f.grad_tol,
                max_newton_iters: spec_f.max_newton_iters,
                svd_rel_tol: spec_f.svd_rel_tol,
                n_steps,
                n_paths: spec_f.n_paths,
                antithetic: spec_f.antithetic,
                seed: spec_f.seed,
            };
            let rd2 = try_solve_signature_hedging_ift(&spec_d2).unwrap();

            let (tv_price, tv_hedge, tv_p_grad, tv_h_grad) = {
                let _guard = TapeScope::guard();
                let s_tv = TapeScope::with_active(|t| t.input(spot));
                let v_tv = TapeScope::with_active(|t| t.input(0.20));
                let spec_tv = SignatureHedgingIftSpec::<TapeVar> {
                    spot: s_tv,
                    vol: v_tv,
                    rate: TapeVar::from_f64(0.0),
                    dividend: TapeVar::from_f64(0.0),
                    maturity: TapeVar::from_f64(0.5),
                    strike: TapeVar::from_f64(strike),
                    proportional_cost: TapeVar::from_f64(c_prop),
                    quadratic_impact: TapeVar::from_f64(0.0),
                    risk_aversion: TapeVar::from_f64(0.2),
                    payoff_kind: spec_f.payoff_kind,
                    risk_kind: spec_f.risk_kind,
                    cost_basis: spec_f.cost_basis,
                    terminal_liquidation: spec_f.terminal_liquidation,
                    smoothing_eps: eps,
                    payoff_smoothing_eps: 0.0,
                    basis: spec_f.basis,
                    truncation_level: spec_f.truncation_level,
                    policy_mode: spec_f.policy_mode,
                    recurrent_inertia: spec_f.recurrent_inertia,
                    baseline_mode: spec_f.baseline_mode,
                    ridge_lambda: spec_f.ridge_lambda,
                    grad_tol: spec_f.grad_tol,
                    max_newton_iters: spec_f.max_newton_iters,
                    svd_rel_tol: spec_f.svd_rel_tol,
                    n_steps,
                    n_paths: spec_f.n_paths,
                    antithetic: spec_f.antithetic,
                    seed: spec_f.seed,
                };
                let rtv = try_solve_signature_hedging_ift(&spec_tv).unwrap();
                let gp = TapeScope::gradient_from(rtv.indifference_price);
                let gh = TapeScope::gradient_from(rtv.initial_hedge);
                (
                    rtv.indifference_price.val,
                    rtv.initial_hedge.val,
                    [gp.gradient(s_tv), gp.gradient(v_tv)],
                    [gh.gradient(s_tv), gh.gradient(v_tv)],
                )
            };

            assert!((rf.indifference_price - rd1.indifference_price.val).abs() < 1e-12);
            assert!((rf.indifference_price - rd2.indifference_price.val).abs() < 1e-12);
            assert!((rf.indifference_price - tv_price).abs() < 1e-12);
            assert!((rf.initial_hedge - rd1.initial_hedge.val).abs() < 1e-12);
            assert!((rf.initial_hedge - rd2.initial_hedge.val).abs() < 1e-12);
            assert!((rf.initial_hedge - tv_hedge).abs() < 1e-12);
            assert!(
                rd1.indifference_price.all_lanes_finite() && rd1.initial_hedge.all_lanes_finite()
            );
            assert!(
                rd2.indifference_price.all_lanes_finite() && rd2.initial_hedge.all_lanes_finite()
            );
            for j in 0..2 {
                let p_scale = 1.0 + rd1.indifference_price.d[j].abs();
                let h_scale = 1.0 + rd1.initial_hedge.d[j].abs();
                assert!(
                    (rd1.indifference_price.d[j] - rd2.indifference_price.d1[j]).abs()
                        < 1e-10 * p_scale
                );
                assert!((rd1.indifference_price.d[j] - tv_p_grad[j]).abs() < 1e-10 * p_scale);
                assert!((rd1.initial_hedge.d[j] - rd2.initial_hedge.d1[j]).abs() < 1e-10 * h_scale);
                assert!((rd1.initial_hedge.d[j] - tv_h_grad[j]).abs() < 1e-10 * h_scale);
            }
        }
    }

    // 4. Drifted market (mu != r) with zero payoffs under OptimalTrading:
    //    zero_liability_w matches oce_shift_w across all three OCE risk measures.
    let drifted_spec = GbmMarketSpec {
        spots: vec![100.0],
        vols: vec![0.20],
        drifts: vec![0.12],
        dividend_yields: vec![0.0],
        correlation: None,
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 4,
    };
    let drifted_batch = simulate_gbm_hedging_paths(&drifted_spec, 128, true, 31).unwrap();
    let zero_payoffs = vec![0.0; 128];
    for risk_measure in [
        OceRiskMeasure::Entropic { risk_aversion: 0.2 },
        OceRiskMeasure::QuadraticMse {
            variance_weight: 0.5,
        },
        OceRiskMeasure::SmoothCvar {
            alpha: 0.90,
            smoothing_eta: 0.15,
        },
    ] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(1, risk_measure);
        cfg.baseline_mode = IndifferenceBaselineMode::OptimalTrading;
        cfg.truncation_level = 1;
        let model =
            SignatureHedgingEngine::fit_with_payoffs(&drifted_batch, &zero_payoffs, &cfg).unwrap();
        assert!(
            (model.zero_liability_w - model.oce_shift_w).abs() < 1e-14,
            "risk={risk_measure:?}: zero_liability_w={} != oce_shift_w={}",
            model.zero_liability_w,
            model.oce_shift_w
        );
        let zero_hedge_w = match risk_measure {
            OceRiskMeasure::Entropic { .. } | OceRiskMeasure::QuadraticMse { .. } => 0.0,
            OceRiskMeasure::SmoothCvar {
                alpha,
                smoothing_eta,
            } => smoothing_eta * (alpha / (1.0 - alpha)).ln(),
        };
        assert!(
            (model.zero_liability_w - zero_hedge_w).abs() > 1e-4,
            "expected non-trivial drifted optimal trading shift for risk={risk_measure:?}, got {}",
            model.zero_liability_w
        );
    }
}

#[test]
fn mlp_lbfgs_line_search_progress_retention_and_train_objective_parity() {
    let gbm = GbmMarketSpec::single_asset(100.0, 0.20, 0.02, 0.0, 0.5, 4);
    let call = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };

    // 1. L-BFGS on sharp SmoothCvar + sharp proportional cost: preserves accepted progress even
    //    when line search terminates early, records a non-increasing checkpoint history, and
    //    reports train_objective identically matching evaluate_objective_and_gradient_simd8.
    for antithetic in [false, true] {
        let batch = simulate_gbm_hedging_paths(&gbm, 32, antithetic, 7).unwrap();
        let payoffs = batch.evaluate_payoff(&call).unwrap();
        let mut fric = FrictionConfig::proportional(vec![0.01], ProportionalCostBasis::Notional);
        fric.smoothing_eps = 1e-12;
        let mut cfg = DeepHedgingMlpConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: 1e-10,
            },
            fric,
        );
        cfg.hidden_dims = vec![8];
        cfg.optimizer = DeepHedgingOptimizer::Lbfgs {
            max_iterations: 80,
            memory: 8,
            grad_tol: 1e-12,
        };

        let rep = DeepHedgingMlpEngine::train_and_evaluate(&batch, &batch, &call, &cfg).unwrap();
        let (eval_obj, _) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
            &rep.model, &batch, &payoffs, &cfg,
        )
        .unwrap();
        assert!(
            (rep.train_objective - eval_obj).abs() <= 1e-13 * (1.0 + eval_obj.abs()),
            "L-BFGS train_objective={} != eval(rep.model)={eval_obj} (antithetic={antithetic})",
            rep.train_objective
        );
        assert_eq!(
            rep.train_loss_history.last().copied(),
            Some(rep.train_objective),
            "L-BFGS history tail must match final train_objective"
        );
        assert!(
            rep.train_loss_history.windows(2).all(|w| w[1] <= w[0]),
            "L-BFGS history must record monotone best checkpoints, got {:?}",
            rep.train_loss_history
        );
        assert!(
            rep.train_objective < rep.train_loss_history[0] - 1.0,
            "L-BFGS must retain substantial descent progress: start={}, final={}",
            rep.train_loss_history[0],
            rep.train_objective
        );
    }

    // 2. Adam with high learning rate triggering best-checkpoint rollback: train_objective and
    //    train_loss_history tail must match the restored best model identically.
    let batch = simulate_gbm_hedging_paths(&gbm, 32, false, 7).unwrap();
    let payoffs = batch.evaluate_payoff(&call).unwrap();
    let fric_adam = FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional);
    let mut cfg_adam = DeepHedgingMlpConfig::default_for_assets(
        1,
        OceRiskMeasure::Entropic { risk_aversion: 0.5 },
        fric_adam.clone(),
    );
    cfg_adam.hidden_dims = vec![8];
    cfg_adam.optimizer = DeepHedgingOptimizer::Adam {
        learning_rate: 0.5,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        epochs: 12,
        grad_clip: 100.0,
    };
    let rep_adam =
        DeepHedgingMlpEngine::train_and_evaluate(&batch, &batch, &call, &cfg_adam).unwrap();
    let (eval_adam, _) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
        &rep_adam.model,
        &batch,
        &payoffs,
        &cfg_adam,
    )
    .unwrap();
    let min_hist = rep_adam
        .train_loss_history
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(
        (rep_adam.train_objective - eval_adam).abs() <= 1e-13 * (1.0 + eval_adam.abs()),
        "Adam train_objective={} != eval(rep.model)={eval_adam}",
        rep_adam.train_objective
    );
    assert_eq!(
        rep_adam.train_loss_history.last().copied(),
        Some(rep_adam.train_objective)
    );
    assert!(
        rep_adam.train_objective <= min_hist + 1e-13,
        "Adam final objective {} must match restored best checkpoint {min_hist}",
        rep_adam.train_objective
    );

    // 3. AdamThenLbfgs: exact parity between rep.train_objective, history tail, and model eval.
    let mut cfg_hyb = DeepHedgingMlpConfig::default_for_assets(
        1,
        OceRiskMeasure::Entropic { risk_aversion: 0.5 },
        fric_adam,
    );
    cfg_hyb.hidden_dims = vec![8];
    cfg_hyb.optimizer = DeepHedgingOptimizer::AdamThenLbfgs {
        adam_epochs: 8,
        learning_rate: 0.25,
        lbfgs_max_iterations: 20,
        lbfgs_memory: 8,
        grad_tol: 1e-10,
    };
    let rep_hyb =
        DeepHedgingMlpEngine::train_and_evaluate(&batch, &batch, &call, &cfg_hyb).unwrap();
    let (eval_hyb, _) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
        &rep_hyb.model,
        &batch,
        &payoffs,
        &cfg_hyb,
    )
    .unwrap();
    assert!(
        (rep_hyb.train_objective - eval_hyb).abs() <= 1e-13 * (1.0 + eval_hyb.abs()),
        "AdamThenLbfgs train_objective={} != eval(rep.model)={eval_hyb}",
        rep_hyb.train_objective
    );
    assert_eq!(
        rep_hyb.train_loss_history.last().copied(),
        Some(rep_hyb.train_objective)
    );
}

#[test]
fn smooth_cvar_variable_projection_small_eta_convergence_and_ift_guard() {
    let gbm = GbmMarketSpec::single_asset(100.0, 0.20, 0.02, 0.0, 0.5, 2);
    let batch = simulate_gbm_hedging_paths(&gbm, 100, true, 42).unwrap();
    let call = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };

    // 1. SignatureHedgingEngine::fit_payoff converges cleanly across eta = 1e-2, 1e-4, 1e-5, 1e-8
    //    with integer N*(1-alpha) = 100 * 0.05 = 5, keeping w centered in the active quantile band.
    let mut ref_w = 0.0;
    let mut ref_d0 = 0.0;
    for &eta in &[1e-2, 1e-4, 1e-5, 1e-8] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        cfg.basis = SignatureHedgingBasis::TruncatedSignature;
        cfg.truncation_level = 1;
        cfg.ridge_lambda = 1e-4;
        cfg.friction = FrictionConfig {
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional)
        };
        let model = SignatureHedgingEngine::fit_payoff(&batch, &call, &cfg).unwrap();
        // Binary64 gradient quantization floor scales as O(eps * ||H||) = O(eps / eta) at active ties.
        let expected_grad_bound = (1e-8_f64).max(2e-15 / eta);
        assert!(
            model.train_converged && model.train_kkt_grad_inf_norm <= expected_grad_bound,
            "fit_payoff failed to converge at eta={eta:.0e}: conv={}, grad_inf={:.3e} (bound={:.3e}), d0={}, w={}",
            model.train_converged,
            model.train_kkt_grad_inf_norm,
            expected_grad_bound,
            model.weights[0],
            model.oce_shift_w
        );
        if eta == 1e-2 {
            ref_w = model.oce_shift_w;
            ref_d0 = model.weights[0];
        } else {
            assert!(
                (model.oce_shift_w - ref_w).abs() < 0.5,
                "oce_shift_w at eta={eta:.0e} drifted from eta=1e-2: {} vs {ref_w}",
                model.oce_shift_w
            );
            assert!(
                (model.weights[0] - ref_d0).abs() < 0.05,
                "delta_0 at eta={eta:.0e} drifted from eta=1e-2: {} vs {ref_d0}",
                model.weights[0]
            );
        }
    }

    // Also verify the large-dim reduced L-BFGS branch converges at sharp eta = 1e-4, 1e-5.
    for &eta in &[1e-4, 1e-5] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        cfg.basis = SignatureHedgingBasis::TruncatedSignature;
        cfg.truncation_level = 1;
        cfg.ridge_lambda = 1e-4;
        cfg.lbfgs_dim_threshold = 0;
        cfg.grad_tol = 1e-8;
        cfg.friction = FrictionConfig {
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional)
        };
        let model = SignatureHedgingEngine::fit_payoff(&batch, &call, &cfg).unwrap();
        assert!(
            model.train_converged && model.train_kkt_grad_inf_norm < 1e-8,
            "reduced L-BFGS SmoothCvar failed at eta={eta:.0e}: conv={}, grad_inf={:.3e}",
            model.train_converged,
            model.train_kkt_grad_inf_norm
        );
    }

    // 2. try_solve_signature_hedging_ift converges at eta = 1e-2, 1e-4, 1e-5, 1e-8 with Dual vs
    //    central finite-difference derivative agreement.
    let build_ift_f64 = |spot: f64, vol: f64, eta: f64| SignatureHedgingIftSpec::<f64> {
        spot,
        vol,
        rate: 0.02,
        dividend: 0.0,
        maturity: 0.5,
        strike: 100.0,
        proportional_cost: 0.005,
        quadratic_impact: 0.0,
        risk_aversion: 1.0,
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::SmoothCvar {
            alpha: 0.95,
            smoothing_eta: eta,
        },
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: true,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 1e-3,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::OptimalTrading,
        ridge_lambda: 1e-4,
        grad_tol: 1e-10,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 2,
        n_paths: 100,
        antithetic: true,
        seed: 42,
    };

    for &eta in &[1e-2, 1e-4, 1e-5, 1e-8] {
        let rep0 = try_solve_signature_hedging_ift(&build_ift_f64(100.0, 0.20, eta)).unwrap();
        let expected_grad_bound = (1e-8_f64).max(2e-15 / eta);
        assert!(
            rep0.kkt_grad_inf_norm <= expected_grad_bound
                && rep0.baseline_kkt_grad_inf_norm <= expected_grad_bound,
            "IFT grad_inf too large at eta={eta:.0e}: hedged={:.3e}, base={:.3e}",
            rep0.kkt_grad_inf_norm,
            rep0.baseline_kkt_grad_inf_norm
        );

        let spec_d1 = SignatureHedgingIftSpec::<Dual<2>> {
            spot: Dual::variable(100.0, 0),
            vol: Dual::variable(0.20, 1),
            rate: Dual::from_value(0.02),
            dividend: Dual::from_value(0.0),
            maturity: Dual::from_value(0.5),
            strike: Dual::from_value(100.0),
            proportional_cost: Dual::from_value(0.005),
            quadratic_impact: Dual::from_value(0.0),
            risk_aversion: Dual::from_value(1.0),
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind: IftRiskKind::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: true,
            smoothing_eps: 1e-3,
            payoff_smoothing_eps: 1e-3,
            basis: SignatureHedgingBasis::TruncatedSignature,
            truncation_level: 1,
            policy_mode: SignaturePolicyMode::TimeIndexed,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::OptimalTrading,
            ridge_lambda: 1e-4,
            grad_tol: 1e-10,
            max_newton_iters: 80,
            svd_rel_tol: 1e-12,
            n_steps: 2,
            n_paths: 100,
            antithetic: true,
            seed: 42,
        };
        let rep_d1 = try_solve_signature_hedging_ift(&spec_d1).unwrap();
        let h_s = (1e-4_f64).min(0.5 * eta.max(1e-6));
        let h_v = (1e-5_f64).min(0.5 * eta.max(1e-7));
        let fd_s = (try_solve_signature_hedging_ift(&build_ift_f64(100.0 + h_s, 0.20, eta))
            .unwrap()
            .indifference_price
            - try_solve_signature_hedging_ift(&build_ift_f64(100.0 - h_s, 0.20, eta))
                .unwrap()
                .indifference_price)
            / (2.0 * h_s);
        let fd_v = (try_solve_signature_hedging_ift(&build_ift_f64(100.0, 0.20 + h_v, eta))
            .unwrap()
            .indifference_price
            - try_solve_signature_hedging_ift(&build_ift_f64(100.0, 0.20 - h_v, eta))
                .unwrap()
                .indifference_price)
            / (2.0 * h_v);
        assert!(
            (rep_d1.indifference_price.d[0] - fd_s).abs() <= 1e-4 * (1.0 + fd_s.abs()),
            "SmoothCvar IFT d(price)/dS mismatch at eta={eta:.0e}: ad={}, fd={fd_s}",
            rep_d1.indifference_price.d[0]
        );
        assert!(
            (rep_d1.indifference_price.d[1] - fd_v).abs() <= 1e-4 * (1.0 + fd_v.abs()),
            "SmoothCvar IFT d(price)/dVol mismatch at eta={eta:.0e}: ad={}, fd={fd_v}",
            rep_d1.indifference_price.d[1]
        );
    }

    // 3. When a genuine finite-sample loss gap underflows H_ww to 0.0, fit_payoff still converges
    //    cleanly while try_solve_signature_hedging_ift returns SingularIftHessian and rolls back
    //    the active TapeScope cleanly.
    let gap_batch = simulate_gbm_hedging_paths(
        &GbmMarketSpec::single_asset(100.0, 0.01, 0.0, 0.0, 0.5, 1),
        4,
        true,
        2026,
    )
    .unwrap();
    let mut gap_cfg = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::SmoothCvar {
            alpha: 0.50,
            smoothing_eta: 1e-5,
        },
    );
    gap_cfg.truncation_level = 1;
    gap_cfg.ridge_lambda = 10.0;
    gap_cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
    let gap_model = SignatureHedgingEngine::fit_payoff(&gap_batch, &call, &gap_cfg).unwrap();
    assert!(
        gap_model.train_converged && gap_model.train_kkt_grad_inf_norm < 1e-10,
        "underflow-gap fit_payoff should still converge: conv={}, grad={:.3e}",
        gap_model.train_converged,
        gap_model.train_kkt_grad_inf_norm
    );

    let _guard = TapeScope::guard();
    let s_var = TapeScope::with_active(|t| t.input(100.0));
    let len_before = TapeScope::with_active(|t| t.len());
    let singular_spec = SignatureHedgingIftSpec::<TapeVar> {
        spot: s_var,
        vol: TapeVar::from_f64(0.01),
        rate: TapeVar::from_f64(0.0),
        dividend: TapeVar::from_f64(0.0),
        maturity: TapeVar::from_f64(0.5),
        strike: TapeVar::from_f64(100.0),
        proportional_cost: TapeVar::from_f64(0.0),
        quadratic_impact: TapeVar::from_f64(0.0),
        risk_aversion: TapeVar::from_f64(1.0),
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::SmoothCvar {
            alpha: 0.50,
            smoothing_eta: 1e-5,
        },
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: false,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.0,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 10.0,
        grad_tol: 1e-12,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 1,
        n_paths: 4,
        antithetic: true,
        seed: 2026,
    };
    let err = try_solve_signature_hedging_ift(&singular_spec).unwrap_err();
    assert!(
        matches!(err, DeepHedgingError::SingularIftHessian(_)),
        "expected SingularIftHessian when H_ww underflows to 0.0, got {err:?}"
    );
    let len_after = TapeScope::with_active(|t| t.len());
    assert_eq!(
        len_before, len_after,
        "TapeScope::rollback_on_err must leave tape length unchanged on singular H_ww"
    );
}

#[test]
fn non_finite_payoffs_return_clean_error_without_panic() {
    let gbm = GbmMarketSpec::single_asset(100.0, 0.20, 0.02, 0.0, 0.5, 4);
    let batch = simulate_gbm_hedging_paths(&gbm, 32, true, 19).unwrap();
    let risk = OceRiskMeasure::SmoothCvar {
        alpha: 0.95,
        smoothing_eta: 0.1,
    };
    let sig_cfg = SignatureHedgingConfig::default_for_assets(1, risk);
    let fric = FrictionConfig::frictionless(1);
    let mut mlp_cfg = DeepHedgingMlpConfig::default_for_assets(1, risk, fric.clone());
    mlp_cfg.hidden_dims = vec![4];
    let mlp = DeepHedgingMlp::new_initialized(
        1,
        &mlp_cfg.hidden_dims,
        vec![100.0],
        vec![100.0],
        mlp_cfg.activation,
        mlp_cfg.residual_trade_mode,
        None,
        7,
    )
    .unwrap();
    let zero_hedges = vec![vec![vec![0.0]; 4]; 32];

    for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut payoffs = vec![1.0; 32];
        payoffs[5] = bad_val;
        assert_eq!(
            SignatureHedgingEngine::fit_with_payoffs(&batch, &payoffs, &sig_cfg).unwrap_err(),
            DeepHedgingError::NonFinite("payoffs")
        );
        assert_eq!(
            DeepHedgingMlpEngine::train_with_payoffs(&batch, &payoffs, &mlp_cfg).unwrap_err(),
            DeepHedgingError::NonFinite("payoffs")
        );
        assert_eq!(
            DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
                &mlp, &batch, &payoffs, &mlp_cfg
            )
            .unwrap_err(),
            DeepHedgingError::NonFinite("payoffs")
        );
        assert_eq!(
            evaluate_hedging_strategy(&batch, &payoffs, &zero_hedges, &fric, risk, 0.0)
                .unwrap_err(),
            DeepHedgingError::NonFinite("payoffs")
        );
    }

    let all_nan = vec![f64::NAN; 32];
    assert_eq!(
        SignatureHedgingEngine::fit_with_payoffs(&batch, &all_nan, &sig_cfg).unwrap_err(),
        DeepHedgingError::NonFinite("payoffs")
    );
}

#[test]
fn hedging_rejects_bad_limits_and_unrepresentable_asset_indices() {
    let batch =
        HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![100.0]; 2]; 2], 0.0).unwrap();
    let risk = OceRiskMeasure::Entropic { risk_aversion: 0.2 };
    let mut friction = FrictionConfig::frictionless(1);
    for limits in [vec![], vec![-1.0], vec![f64::NAN]] {
        friction.position_limits = Some(limits);
        assert_eq!(
            evaluate_bsm_delta_hedge_benchmark(&batch, 100.0, 0.2, true, &friction, risk)
                .unwrap_err(),
            friction.validate(1).unwrap_err()
        );
    }
    friction.position_limits = Some(vec![0.25]);
    let report =
        evaluate_bsm_delta_hedge_benchmark(&batch, 100.0, 0.2, true, &friction, risk).unwrap();
    assert_eq!(report.initial_hedge, [0.25]);
    for payoff in [
        HedgingPayoff::EuropeanCall {
            strike: 100.0,
            asset_index: usize::MAX,
        },
        HedgingPayoff::BarrierUpOutCall {
            strike: 100.0,
            barrier: 120.0,
            asset_index: usize::MAX,
        },
    ] {
        assert!(matches!(
            batch.evaluate_payoff(&payoff),
            Err(DeepHedgingError::DimensionMismatch { .. })
        ));
    }
}

#[test]
fn hedging_simulators_reject_unrepresentable_batches() {
    let mut gbm = GbmMarketSpec::single_asset(100.0, 0.0, 0.0, 0.0, 1.0, 1);
    for drift in [1000.0, -1000.0] {
        gbm.drifts[0] = drift;
        assert!(simulate_gbm_hedging_paths(&gbm, 2, true, 42).is_err());
    }
    let mut heston = HestonMarketSpec {
        spot: 100.0,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        xi: 0.3,
        rho: -0.5,
        drift: 1000.0,
        risk_free_rate: 0.0,
        dividend_yield: 0.0,
        maturity: 1.0,
        n_steps: 2,
        sub_steps_per_rebalance: 1,
    };
    assert!(simulate_heston_hedging_paths(&heston, 2, true, 42).is_err());
    heston.drift = 0.0;
    heston.sub_steps_per_rebalance = (u32::MAX as usize / 2) + 2;
    assert!(matches!(
        simulate_heston_hedging_paths(&heston, 2, true, 42),
        Err(DeepHedgingError::InvalidInput(_))
    ));
    let rough = RoughBergomiMarketSpec {
        spot: 100.0,
        v0: 0.04,
        eta: 0.0,
        rho: 0.0,
        hurst: 0.15,
        risk_free_rate: 1000.0,
        maturity: 1.0,
        n_steps: 1,
    };
    assert!(simulate_rough_bergomi_hedging_paths(&rough, 2, true, 42).is_err());
}

#[test]
fn high_dim_gbm_philox_stride_eliminates_cross_step_collisions_and_guards_overflow() {
    let d = 260;
    let spec = GbmMarketSpec {
        spots: vec![100.0; d],
        vols: vec![0.20; d],
        drifts: vec![0.0; d],
        dividend_yields: vec![0.0; d],
        correlation: None,
        risk_free_rate: 0.0,
        maturity: 1.0,
        n_steps: 4,
    };
    let batch = simulate_gbm_hedging_paths(&spec, 64, false, 42).unwrap();

    // Exact cross-step collision check for asset 256 (step 0->1) vs asset 0 (step 1->2).
    let max_diff = (0..64)
        .map(|p| {
            let r_step0_a256 = (batch.spots[p][1][256] / batch.spots[p][0][256]).ln();
            let r_step1_a0 = (batch.spots[p][2][0] / batch.spots[p][1][0]).ln();
            (r_step0_a256 - r_step1_a0).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff > 0.1,
        "expected independent Philox shocks across asset 256 / step 0 and asset 0 / step 1, max_diff={max_diff:.3e}"
    );

    // Also verify none of the 4 assets in block 64 (assets 256..260) collide with block 0 across any adjacent steps.
    for k in 0..3 {
        for offset in 0..4 {
            let diff = (0..64)
                .map(|p| {
                    let r_a = (batch.spots[p][k + 1][256 + offset]
                        / batch.spots[p][k][256 + offset])
                        .ln();
                    let r_b = (batch.spots[p][k + 2][offset] / batch.spots[p][k + 1][offset]).ln();
                    (r_a - r_b).abs()
                })
                .fold(0.0_f64, f64::max);
            assert!(
                diff > 0.1,
                "collision detected between (step={k}, asset={}) and (step={}, asset={offset}): diff={diff:.3e}",
                256 + offset,
                k + 1
            );
        }
    }

    // Overflowing the u32 Philox step*stride counter returns InvalidInput cleanly without panic/OOM.
    let mut overflow_spec = GbmMarketSpec::single_asset(100.0, 0.20, 0.0, 0.0, 1.0, 1);
    overflow_spec.n_steps = (u32::MAX as usize / 64) + 2;
    assert!(matches!(
        simulate_gbm_hedging_paths(&overflow_spec, 2, false, 42),
        Err(DeepHedgingError::InvalidInput(_))
    ));
}

#[test]
fn smooth_cvar_ultra_small_and_sub_ulp_eta_convergence_and_ift_guard() {
    let call = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };

    // 1. SmoothCvar fit_payoff converges across eta in {1e-12, 1e-16} for integer and
    //    non-integer N*(1-alpha), and try_solve_signature_hedging_ift either matches central
    //    FD accurately (eta = 1e-12) or returns SingularIftHessian with zero tape leaks (1e-16).
    for &(n_paths, alpha) in &[(100usize, 0.95), (64, 0.95), (100, 0.99)] {
        let gbm = GbmMarketSpec::single_asset(100.0, 0.20, 0.02, 0.0, 0.5, 2);
        let batch = simulate_gbm_hedging_paths(&gbm, n_paths, true, 42).unwrap();

        let make_cfg = |eta: f64| {
            let mut cfg = SignatureHedgingConfig::default_for_assets(
                1,
                OceRiskMeasure::SmoothCvar {
                    alpha,
                    smoothing_eta: eta,
                },
            );
            cfg.basis = SignatureHedgingBasis::TruncatedSignature;
            cfg.truncation_level = 1;
            cfg.ridge_lambda = 1e-4;
            cfg.friction = FrictionConfig {
                smoothing_eps: 1e-3,
                ..FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional)
            };
            cfg
        };
        let ref_model = SignatureHedgingEngine::fit_payoff(&batch, &call, &make_cfg(1e-4)).unwrap();
        assert!(ref_model.train_converged);

        for &eta in &[1e-12, 1e-16] {
            let model = SignatureHedgingEngine::fit_payoff(&batch, &call, &make_cfg(eta)).unwrap();
            assert!(
                model.train_converged,
                "fit_payoff failed to converge for N={n_paths}, alpha={alpha}, eta={eta:.0e} (grad={:.3e})",
                model.train_kkt_grad_inf_norm
            );
            assert!(
                (model.weights[0] - ref_model.weights[0]).abs() < 1e-2,
                "d0 drifted at N={n_paths}, alpha={alpha}, eta={eta:.0e}: {} vs {}",
                model.weights[0],
                ref_model.weights[0]
            );
            assert!(
                (model.oce_shift_w - ref_model.oce_shift_w).abs() < 5e-2,
                "oce_shift_w drifted at N={n_paths}, alpha={alpha}, eta={eta:.0e}: {} vs {}",
                model.oce_shift_w,
                ref_model.oce_shift_w
            );

            let build_f64 = |spot: f64| SignatureHedgingIftSpec::<f64> {
                spot,
                vol: 0.20,
                rate: 0.02,
                dividend: 0.0,
                maturity: 0.5,
                strike: 100.0,
                proportional_cost: 0.005,
                quadratic_impact: 0.0,
                risk_aversion: 1.0,
                payoff_kind: IftPayoffKind::EuropeanCall,
                risk_kind: IftRiskKind::SmoothCvar {
                    alpha,
                    smoothing_eta: eta,
                },
                cost_basis: ProportionalCostBasis::Notional,
                terminal_liquidation: true,
                smoothing_eps: 1e-3,
                payoff_smoothing_eps: 1e-3,
                basis: SignatureHedgingBasis::TruncatedSignature,
                truncation_level: 1,
                policy_mode: SignaturePolicyMode::TimeIndexed,
                recurrent_inertia: 0.0,
                baseline_mode: IndifferenceBaselineMode::OptimalTrading,
                ridge_lambda: 1e-4,
                grad_tol: 1e-10,
                max_newton_iters: 80,
                svd_rel_tol: 1e-12,
                n_steps: 2,
                n_paths,
                antithetic: true,
                seed: 42,
            };
            let spec_d1 = SignatureHedgingIftSpec::<Dual<1>> {
                spot: Dual::variable(100.0, 0),
                vol: Dual::from_value(0.20),
                rate: Dual::from_value(0.02),
                dividend: Dual::from_value(0.0),
                maturity: Dual::from_value(0.5),
                strike: Dual::from_value(100.0),
                proportional_cost: Dual::from_value(0.005),
                quadratic_impact: Dual::from_value(0.0),
                risk_aversion: Dual::from_value(1.0),
                payoff_kind: IftPayoffKind::EuropeanCall,
                risk_kind: IftRiskKind::SmoothCvar {
                    alpha,
                    smoothing_eta: eta,
                },
                cost_basis: ProportionalCostBasis::Notional,
                terminal_liquidation: true,
                smoothing_eps: 1e-3,
                payoff_smoothing_eps: 1e-3,
                basis: SignatureHedgingBasis::TruncatedSignature,
                truncation_level: 1,
                policy_mode: SignaturePolicyMode::TimeIndexed,
                recurrent_inertia: 0.0,
                baseline_mode: IndifferenceBaselineMode::OptimalTrading,
                ridge_lambda: 1e-4,
                grad_tol: 1e-10,
                max_newton_iters: 80,
                svd_rel_tol: 1e-12,
                n_steps: 2,
                n_paths,
                antithetic: true,
                seed: 42,
            };
            match try_solve_signature_hedging_ift(&spec_d1) {
                Ok(rep) => {
                    let h = 1e-4;
                    let rp = try_solve_signature_hedging_ift(&build_f64(100.0 + h)).unwrap();
                    let rm = try_solve_signature_hedging_ift(&build_f64(100.0 - h)).unwrap();
                    let fd_p = (rp.indifference_price - rm.indifference_price) / (2.0 * h);
                    let fd_d0 = (rp.initial_hedge - rm.initial_hedge) / (2.0 * h);
                    assert!(
                        (rep.indifference_price.d[0] - fd_p).abs() <= 1e-3 * (1.0 + fd_p.abs()),
                        "IFT d(price)/dS mismatch at N={n_paths}, alpha={alpha}, eta={eta:.0e}: ad={}, fd={fd_p}",
                        rep.indifference_price.d[0]
                    );
                    assert!(
                        (rep.initial_hedge.d[0] - fd_d0).abs() <= 1e-2 * (1.0 + fd_d0.abs()),
                        "IFT d(d0)/dS mismatch at N={n_paths}, alpha={alpha}, eta={eta:.0e}: ad={}, fd={fd_d0}",
                        rep.initial_hedge.d[0]
                    );
                }
                Err(DeepHedgingError::SingularIftHessian(_)) => {}
                Err(other) => {
                    panic!(
                        "unexpected IFT error at N={n_paths}, alpha={alpha}, eta={eta:.0e}: {other:?}"
                    );
                }
            }

            // Sub-ULP eta = 1e-16 must cleanly return SingularIftHessian with zero tape leaks.
            if eta <= 1e-15 {
                let _guard = TapeScope::guard();
                let s_var = TapeScope::with_active(|t| t.input(100.0));
                let len_before = TapeScope::with_active(|t| t.len());
                let spec_tv = SignatureHedgingIftSpec::<TapeVar> {
                    spot: s_var,
                    vol: TapeVar::from_f64(0.20),
                    rate: TapeVar::from_f64(0.02),
                    dividend: TapeVar::from_f64(0.0),
                    maturity: TapeVar::from_f64(0.5),
                    strike: TapeVar::from_f64(100.0),
                    proportional_cost: TapeVar::from_f64(0.005),
                    quadratic_impact: TapeVar::from_f64(0.0),
                    risk_aversion: TapeVar::from_f64(1.0),
                    payoff_kind: IftPayoffKind::EuropeanCall,
                    risk_kind: IftRiskKind::SmoothCvar {
                        alpha,
                        smoothing_eta: eta,
                    },
                    cost_basis: ProportionalCostBasis::Notional,
                    terminal_liquidation: true,
                    smoothing_eps: 1e-3,
                    payoff_smoothing_eps: 1e-3,
                    basis: SignatureHedgingBasis::TruncatedSignature,
                    truncation_level: 1,
                    policy_mode: SignaturePolicyMode::TimeIndexed,
                    recurrent_inertia: 0.0,
                    baseline_mode: IndifferenceBaselineMode::OptimalTrading,
                    ridge_lambda: 1e-4,
                    grad_tol: 1e-10,
                    max_newton_iters: 80,
                    svd_rel_tol: 1e-12,
                    n_steps: 2,
                    n_paths,
                    antithetic: true,
                    seed: 42,
                };
                assert!(matches!(
                    try_solve_signature_hedging_ift(&spec_tv),
                    Err(DeepHedgingError::SingularIftHessian(_))
                ));
                assert_eq!(
                    TapeScope::with_active(|t| t.len()),
                    len_before,
                    "sub-ULP IFT error must leave TapeScope unchanged"
                );
            }
        }
    }

    // 2. Zero-vol ITM call (S0 = 1000, K = 900, all losses = 100.0): fit_payoff converges cleanly
    //    at eta in {1e-12, 1e-16}, while sub-ULP IFT returns SingularIftHessian with zero leak.
    let gbm_zero = GbmMarketSpec::single_asset(1000.0, 0.0, 0.0, 0.0, 0.5, 2);
    let batch_zero = simulate_gbm_hedging_paths(&gbm_zero, 16, true, 42).unwrap();
    let itm_call = HedgingPayoff::EuropeanCall {
        strike: 900.0,
        asset_index: 0,
    };
    for &eta in &[1e-12, 1e-16] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        cfg.truncation_level = 1;
        cfg.ridge_lambda = 1e-3;
        let model = SignatureHedgingEngine::fit_payoff(&batch_zero, &itm_call, &cfg).unwrap();
        assert!(
            model.train_converged,
            "zero-vol ITM fit_payoff failed at eta={eta:.0e} (grad={:.3e})",
            model.train_kkt_grad_inf_norm
        );
        assert!(model.weights[0].abs() < 1e-10);
        assert!((model.oce_shift_w - 100.0).abs() < 1e-9);

        let _guard = TapeScope::guard();
        let s_var = TapeScope::with_active(|t| t.input(1000.0));
        let len_before = TapeScope::with_active(|t| t.len());
        let spec_tv = SignatureHedgingIftSpec::<TapeVar> {
            spot: s_var,
            vol: TapeVar::from_f64(0.0),
            rate: TapeVar::from_f64(0.0),
            dividend: TapeVar::from_f64(0.0),
            maturity: TapeVar::from_f64(0.5),
            strike: TapeVar::from_f64(900.0),
            proportional_cost: TapeVar::from_f64(0.0),
            quadratic_impact: TapeVar::from_f64(0.0),
            risk_aversion: TapeVar::from_f64(1.0),
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind: IftRiskKind::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: false,
            smoothing_eps: 1e-4,
            payoff_smoothing_eps: 0.0,
            basis: SignatureHedgingBasis::TruncatedSignature,
            truncation_level: 1,
            policy_mode: SignaturePolicyMode::TimeIndexed,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::ZeroHedge,
            ridge_lambda: 1e-3,
            grad_tol: 1e-10,
            max_newton_iters: 80,
            svd_rel_tol: 1e-12,
            n_steps: 2,
            n_paths: 16,
            antithetic: true,
            seed: 42,
        };
        assert!(matches!(
            try_solve_signature_hedging_ift(&spec_tv),
            Err(DeepHedgingError::SingularIftHessian(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    }
}

#[test]
fn smooth_cvar_dual2_ift_bit_exact_parity_and_second_order_guard() {
    // Verify bit-for-bit primal/RealIftContext parity + 3-pass Dual2 IFT accuracy against
    // central finite differences across N in {100, 64, 50} and eta in {1e-4, 1e-5, 1e-8, 1e-10},
    // and clean SingularIftHessian rollback when 3rd-order ULP amplification destabilizes Dual2.
    for &n_paths in &[100usize, 64, 50] {
        for &eta in &[1e-4, 1e-5, 1e-8, 1e-10] {
            let build_f64 = |spot: f64| SignatureHedgingIftSpec::<f64> {
                spot,
                vol: 0.20,
                rate: 0.02,
                dividend: 0.0,
                maturity: 0.5,
                strike: 100.0,
                proportional_cost: 0.005,
                quadratic_impact: 0.0,
                risk_aversion: 1.0,
                payoff_kind: IftPayoffKind::EuropeanCall,
                risk_kind: IftRiskKind::SmoothCvar {
                    alpha: 0.95,
                    smoothing_eta: eta,
                },
                cost_basis: ProportionalCostBasis::Notional,
                terminal_liquidation: true,
                smoothing_eps: 1e-3,
                payoff_smoothing_eps: 0.15,
                basis: SignatureHedgingBasis::TruncatedSignature,
                truncation_level: 1,
                policy_mode: SignaturePolicyMode::TimeIndexed,
                recurrent_inertia: 0.0,
                baseline_mode: IndifferenceBaselineMode::OptimalTrading,
                ridge_lambda: 1e-4,
                grad_tol: 1e-10,
                max_newton_iters: 80,
                svd_rel_tol: 1e-12,
                n_steps: 2,
                n_paths,
                antithetic: true,
                seed: 42,
            };
            let spec_d2 = SignatureHedgingIftSpec::<Dual2<1>> {
                spot: Dual2::variable(100.0, 0),
                vol: Dual2::from_value(0.20),
                rate: Dual2::from_value(0.02),
                dividend: Dual2::from_value(0.0),
                maturity: Dual2::from_value(0.5),
                strike: Dual2::from_value(100.0),
                proportional_cost: Dual2::from_value(0.005),
                quadratic_impact: Dual2::from_value(0.0),
                risk_aversion: Dual2::from_value(1.0),
                payoff_kind: IftPayoffKind::EuropeanCall,
                risk_kind: IftRiskKind::SmoothCvar {
                    alpha: 0.95,
                    smoothing_eta: eta,
                },
                cost_basis: ProportionalCostBasis::Notional,
                terminal_liquidation: true,
                smoothing_eps: 1e-3,
                payoff_smoothing_eps: 0.15,
                basis: SignatureHedgingBasis::TruncatedSignature,
                truncation_level: 1,
                policy_mode: SignaturePolicyMode::TimeIndexed,
                recurrent_inertia: 0.0,
                baseline_mode: IndifferenceBaselineMode::OptimalTrading,
                ridge_lambda: 1e-4,
                grad_tol: 1e-10,
                max_newton_iters: 80,
                svd_rel_tol: 1e-12,
                n_steps: 2,
                n_paths,
                antithetic: true,
                seed: 42,
            };
            let h = 1e-3;
            let r0 = try_solve_signature_hedging_ift(&build_f64(100.0)).unwrap();
            let rp = try_solve_signature_hedging_ift(&build_f64(100.0 + h)).unwrap();
            let rm = try_solve_signature_hedging_ift(&build_f64(100.0 - h)).unwrap();
            let fd2_p = (rp.indifference_price - 2.0 * r0.indifference_price
                + rm.indifference_price)
                / (h * h);
            let fd2_d0 = (rp.initial_hedge - 2.0 * r0.initial_hedge + rm.initial_hedge) / (h * h);

            match try_solve_signature_hedging_ift(&spec_d2) {
                Ok(rd2) => {
                    let ad2_p = rd2.indifference_price.d2[0][0];
                    let ad2_d0 = rd2.initial_hedge.d2[0][0];
                    assert!(
                        (ad2_p - fd2_p).abs() <= 1e-2 * fd2_p.abs().max(1e-6),
                        "Dual2 d2(price)/dS0^2 mismatch at N={n_paths}, eta={eta:.0e}: ad={ad2_p:.6e}, fd={fd2_p:.6e}"
                    );
                    assert!(
                        (ad2_d0 - fd2_d0).abs() <= 1e-2 * fd2_d0.abs().max(1e-6),
                        "Dual2 d2(delta_0)/dS0^2 mismatch at N={n_paths}, eta={eta:.0e}: ad={ad2_d0:.6e}, fd={fd2_d0:.6e}"
                    );
                    assert_eq!(
                        ad2_p.signum(),
                        fd2_p.signum(),
                        "sign mismatch on price gamma at N={n_paths}, eta={eta:.0e}"
                    );
                    assert_eq!(
                        ad2_d0.signum(),
                        fd2_d0.signum(),
                        "sign mismatch on delta_0 curvature at N={n_paths}, eta={eta:.0e}"
                    );
                }
                Err(DeepHedgingError::SingularIftHessian(_)) => {
                    assert!(
                        eta < 1e-5,
                        "well-conditioned eta={eta:.0e} should not reject Dual2 at N={n_paths}"
                    );
                }
                Err(other) => {
                    panic!("unexpected Dual2 error at N={n_paths}, eta={eta:.0e}: {other:?}")
                }
            }
        }
    }

    // At eta = 1e-12, 2nd-order ULP amplification exceeds stability bounds: Dual2 and 2nd-order
    // TapeScope must return SingularIftHessian cleanly with zero tape leaks.
    let _guard = TapeScope::guard_with_hessian();
    let s_var = TapeScope::with_active(|t| t.input(100.0));
    let len_before = TapeScope::with_active(|t| t.len());
    let spec_tv2 = SignatureHedgingIftSpec::<TapeVar> {
        spot: s_var,
        vol: TapeVar::from_f64(0.20),
        rate: TapeVar::from_f64(0.02),
        dividend: TapeVar::from_f64(0.0),
        maturity: TapeVar::from_f64(0.5),
        strike: TapeVar::from_f64(100.0),
        proportional_cost: TapeVar::from_f64(0.005),
        quadratic_impact: TapeVar::from_f64(0.0),
        risk_aversion: TapeVar::from_f64(1.0),
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::SmoothCvar {
            alpha: 0.95,
            smoothing_eta: 1e-12,
        },
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: true,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.15,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::OptimalTrading,
        ridge_lambda: 1e-4,
        grad_tol: 1e-10,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 2,
        n_paths: 100,
        antithetic: true,
        seed: 42,
    };
    assert!(matches!(
        try_solve_signature_hedging_ift(&spec_tv2),
        Err(DeepHedgingError::SingularIftHessian(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before,
        "2nd-order TapeScope must roll back cleanly on SmoothCvar SingularIftHessian"
    );
}

#[test]
fn large_dim_basket_signature_and_preconditioned_lbfgs_convergence() {
    // 1. Default lbfgs_dim_threshold >= 1024 solves 2D 20-step Basket Call (dim = 421) via dense
    //    Cholesky Newton cleanly across SmoothCvar, Entropic, and QuadraticMse (including 1e-30).
    let gbm2 = GbmMarketSpec {
        spots: vec![100.0, 100.0],
        vols: vec![0.20, 0.25],
        drifts: vec![0.02, 0.02],
        dividend_yields: vec![0.0, 0.0],
        correlation: Some(vec![vec![1.0, 0.5], vec![0.5, 1.0]]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 20,
    };
    let batch2 = simulate_gbm_hedging_paths(&gbm2, 1600, true, 42).unwrap();
    let basket = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![0.5, 0.5],
    };

    let mut cvar_ref_d0 = [0.0_f64; 2];
    let mut cvar_ref_w = 0.0_f64;
    for &eta in &[1e-1, 1e-4, 1e-8] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            2,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        assert!(cfg.lbfgs_dim_threshold >= 1024);
        cfg.ridge_lambda = 1e-3;
        cfg.friction = FrictionConfig {
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(vec![0.005, 0.005], ProportionalCostBasis::Notional)
        };
        let model = SignatureHedgingEngine::fit_payoff(&batch2, &basket, &cfg).unwrap();
        assert_eq!(model.weights.len(), 420);
        assert!(
            model.train_converged,
            "2D 20-step Basket SmoothCvar failed at eta={eta:.0e} (grad={:.3e})",
            model.train_kkt_grad_inf_norm
        );
        if eta == 1e-4 {
            cvar_ref_d0 = [model.weights[0], model.weights[1]];
            cvar_ref_w = model.oce_shift_w;
        } else if eta == 1e-8 {
            assert!((model.weights[0] - cvar_ref_d0[0]).abs() < 1e-3);
            assert!((model.weights[1] - cvar_ref_d0[1]).abs() < 1e-3);
            assert!((model.oce_shift_w - cvar_ref_w).abs() < 1e-2);
        }
    }

    let mut ent_ref_d0 = [0.0_f64; 2];
    let mut mse_ref_d0 = [0.0_f64; 2];
    for &(is_ent, risk) in &[
        (true, OceRiskMeasure::Entropic { risk_aversion: 0.3 }),
        (
            false,
            OceRiskMeasure::QuadraticMse {
                variance_weight: 0.5,
            },
        ),
    ] {
        for &eps in &[1e-3, 1e-8, 1e-12, 1e-30] {
            let mut cfg = SignatureHedgingConfig::default_for_assets(2, risk);
            cfg.ridge_lambda = 1e-4;
            cfg.friction = FrictionConfig {
                smoothing_eps: eps,
                ..FrictionConfig::proportional(vec![0.01, 0.01], ProportionalCostBasis::Notional)
            };
            let model = SignatureHedgingEngine::fit_payoff(&batch2, &basket, &cfg).unwrap();
            assert!(
                model.train_converged,
                "2D 20-step Basket {:?} failed at eps={eps:.0e} (grad={:.3e})",
                risk, model.train_kkt_grad_inf_norm
            );
            if eps == 1e-3 {
                if is_ent {
                    ent_ref_d0 = [model.weights[0], model.weights[1]];
                } else {
                    mse_ref_d0 = [model.weights[0], model.weights[1]];
                }
            } else {
                let ref_d0 = if is_ent { ent_ref_d0 } else { mse_ref_d0 };
                assert!((model.weights[0] - ref_d0[0]).abs() < 2e-3);
                assert!((model.weights[1] - ref_d0[1]).abs() < 2e-3);
            }
        }
    }

    // 2. Explicit lbfgs_dim_threshold = 0: preconditioned L-BFGS converges cleanly with
    //    ULP-floor recognition on 1D SmoothCvar at eta = 1e-5, 1e-8 and never aborts on
    //    sharp smoothing_eps = 1e-30 on the 2D 20-step Basket Call.
    let gbm1 = GbmMarketSpec::single_asset(100.0, 0.20, 0.02, 0.0, 0.5, 2);
    let batch1 = simulate_gbm_hedging_paths(&gbm1, 64, true, 42).unwrap();
    let call = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };
    for &eta in &[1e-5, 1e-8] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        cfg.truncation_level = 1;
        cfg.ridge_lambda = 1e-4;
        cfg.lbfgs_dim_threshold = 0;
        cfg.friction = FrictionConfig {
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional)
        };
        let model = SignatureHedgingEngine::fit_payoff(&batch1, &call, &cfg).unwrap();
        assert!(
            model.train_converged,
            "1D SmoothCvar lbfgs_dim_threshold=0 failed at eta={eta:.0e} (grad={:.3e})",
            model.train_kkt_grad_inf_norm
        );
    }

    // Preconditioned L-BFGS on 2D 20-step Basket Call (dim = 421, lbfgs_dim_threshold = 0):
    // converges at grad_tol = 1e-6 for smooth objectives and recovers cleanly at eps = 1e-30.
    let mut cvar_lbfgs_cfg = SignatureHedgingConfig::default_for_assets(
        2,
        OceRiskMeasure::SmoothCvar {
            alpha: 0.95,
            smoothing_eta: 1e-1,
        },
    );
    cvar_lbfgs_cfg.ridge_lambda = 1e-3;
    cvar_lbfgs_cfg.lbfgs_dim_threshold = 0;
    cvar_lbfgs_cfg.grad_tol = 1e-6;
    cvar_lbfgs_cfg.friction = FrictionConfig {
        smoothing_eps: 1e-3,
        ..FrictionConfig::proportional(vec![0.005, 0.005], ProportionalCostBasis::Notional)
    };
    let cvar_lbfgs = SignatureHedgingEngine::fit_payoff(&batch2, &basket, &cvar_lbfgs_cfg).unwrap();
    assert!(
        cvar_lbfgs.train_converged,
        "Basket SmoothCvar lbfgs_dim_threshold=0 failed (grad={:.3e})",
        cvar_lbfgs.train_kkt_grad_inf_norm
    );

    for &(is_ent, risk) in &[
        (true, OceRiskMeasure::Entropic { risk_aversion: 0.3 }),
        (
            false,
            OceRiskMeasure::QuadraticMse {
                variance_weight: 0.5,
            },
        ),
    ] {
        let ref_d0 = if is_ent { ent_ref_d0 } else { mse_ref_d0 };
        let mut cfg_smooth = SignatureHedgingConfig::default_for_assets(2, risk);
        cfg_smooth.ridge_lambda = 1e-4;
        cfg_smooth.lbfgs_dim_threshold = 0;
        cfg_smooth.grad_tol = 1e-6;
        cfg_smooth.friction = FrictionConfig {
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(vec![0.01, 0.01], ProportionalCostBasis::Notional)
        };
        let m_smooth = SignatureHedgingEngine::fit_payoff(&batch2, &basket, &cfg_smooth).unwrap();
        assert!(
            m_smooth.train_converged,
            "Basket {:?} lbfgs_dim_threshold=0 smooth failed (grad={:.3e})",
            risk, m_smooth.train_kkt_grad_inf_norm
        );
        assert!((m_smooth.weights[0] - ref_d0[0]).abs() < 5e-4);
        assert!((m_smooth.weights[1] - ref_d0[1]).abs() < 5e-4);

        let mut cfg_sharp = cfg_smooth.clone();
        cfg_sharp.friction.smoothing_eps = 1e-30;
        let m_sharp = SignatureHedgingEngine::fit_payoff(&batch2, &basket, &cfg_sharp).unwrap();
        assert!(
            m_sharp.train_converged,
            "Basket {:?} lbfgs_dim_threshold=0 eps=1e-30 failed (grad={:.3e})",
            risk, m_sharp.train_kkt_grad_inf_norm
        );
        assert!(m_sharp.weights.iter().all(|w| w.is_finite()));
        assert!((m_sharp.weights[0] - ref_d0[0]).abs() < 2e-3);
        assert!((m_sharp.weights[1] - ref_d0[1]).abs() < 2e-3);
    }
}

#[test]
fn smooth_cvar_default_level2_high_notional_and_sharp_friction_convergence() {
    // 1. Default truncation_level = 2 with collinear step-1 signature features (M in {3, 4}),
    //    LogSignatureLyndon & TruncatedSignature, N in {100, 64, 50}, eta in {1e-10..1e-16}.
    let call_100 = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };
    let gbm_m4 = GbmMarketSpec::single_asset(100.0, 0.20, 0.02, 0.0, 0.5, 4);
    for &(basis, n_paths, alpha, etas) in &[
        (
            SignatureHedgingBasis::LogSignatureLyndon,
            64usize,
            0.95,
            &[1e-11, 1e-12, 1e-16][..],
        ),
        (
            SignatureHedgingBasis::LogSignatureLyndon,
            50usize,
            0.95,
            &[1e-11, 1e-12, 1e-16][..],
        ),
        (
            SignatureHedgingBasis::LogSignatureLyndon,
            100usize,
            0.99,
            &[1e-10, 1e-11][..],
        ),
        (
            SignatureHedgingBasis::TruncatedSignature,
            50usize,
            0.95,
            &[1e-12, 1e-16][..],
        ),
    ] {
        let batch = simulate_gbm_hedging_paths(&gbm_m4, n_paths, true, 42).unwrap();
        for &eta in etas {
            let mut cfg = SignatureHedgingConfig::default_for_assets(
                1,
                OceRiskMeasure::SmoothCvar {
                    alpha,
                    smoothing_eta: eta,
                },
            );
            cfg.basis = basis;
            cfg.truncation_level = 2;
            cfg.policy_mode = SignaturePolicyMode::TimeIndexed;
            cfg.ridge_lambda = 1e-4;
            cfg.friction = FrictionConfig {
                smoothing_eps: 1e-3,
                ..FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional)
            };
            let model = SignatureHedgingEngine::fit_payoff(&batch, &call_100, &cfg).unwrap();
            assert!(
                model.train_converged,
                "level=2 fit_payoff failed for {basis:?}, N={n_paths}, alpha={alpha}, eta={eta:.0e} (grad={:.3e})",
                model.train_kkt_grad_inf_norm
            );
        }
    }

    // 2. Primal IFT at default truncation_level = 2 across M in {3, 4}, N in {100, 64, 50},
    //    TimeIndexed & SharedWeights, must never abort with OptimizationFailed.
    for &(n_steps, basis, policy_mode, n_paths, eta) in &[
        (
            4usize,
            SignatureHedgingBasis::TruncatedSignature,
            SignaturePolicyMode::TimeIndexed,
            64usize,
            1e-12,
        ),
        (
            4,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::TimeIndexed,
            64,
            1e-11,
        ),
        (
            4,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::TimeIndexed,
            64,
            1e-12,
        ),
        (
            4,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::TimeIndexed,
            50,
            1e-11,
        ),
        (
            4,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::TimeIndexed,
            50,
            1e-12,
        ),
        (
            4,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::SharedWeights,
            64,
            1e-12,
        ),
        (
            3,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::TimeIndexed,
            100,
            1e-10,
        ),
        (
            3,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::TimeIndexed,
            64,
            1e-11,
        ),
        (
            3,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::TimeIndexed,
            50,
            1e-12,
        ),
    ] {
        let spec = SignatureHedgingIftSpec::<Dual<1>> {
            spot: Dual::variable(100.0, 0),
            vol: Dual::from_value(0.20),
            rate: Dual::from_value(0.02),
            dividend: Dual::from_value(0.0),
            maturity: Dual::from_value(0.5),
            strike: Dual::from_value(100.0),
            proportional_cost: Dual::from_value(0.005),
            quadratic_impact: Dual::from_value(0.0),
            risk_aversion: Dual::from_value(1.0),
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind: IftRiskKind::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: true,
            smoothing_eps: 1e-3,
            payoff_smoothing_eps: 0.15,
            basis,
            truncation_level: 2,
            policy_mode,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::OptimalTrading,
            ridge_lambda: 1e-4,
            grad_tol: 1e-10,
            max_newton_iters: 80,
            svd_rel_tol: 1e-12,
            n_steps,
            n_paths,
            antithetic: true,
            seed: 42,
        };
        match try_solve_signature_hedging_ift(&spec) {
            Ok(rep) => {
                assert!(rep.indifference_price.val.is_finite());
                assert!(rep.indifference_price.d[0].is_finite());
            }
            Err(DeepHedgingError::SingularIftHessian(_)) => {}
            Err(other) => panic!(
                "unexpected IFT error for M={n_steps}, {basis:?}, {policy_mode:?}, N={n_paths}, eta={eta:.0e}: {other:?}"
            ),
        }
    }

    // 3. High-notional S0 = K = 50_000 (M = 2, L = 1, N = 100, alpha = 0.99, eta = 5e-6..1e-16).
    let gbm_hi = GbmMarketSpec::single_asset(50_000.0, 0.20, 0.02, 0.0, 0.5, 2);
    let batch_hi = simulate_gbm_hedging_paths(&gbm_hi, 100, true, 42).unwrap();
    let call_hi = HedgingPayoff::EuropeanCall {
        strike: 50_000.0,
        asset_index: 0,
    };
    for &eta in &[5e-6, 1e-8, 5e-10, 1e-16] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.99,
                smoothing_eta: eta,
            },
        );
        cfg.truncation_level = 1;
        cfg.ridge_lambda = 1e-4;
        cfg.friction = FrictionConfig {
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional)
        };
        let model = SignatureHedgingEngine::fit_payoff(&batch_hi, &call_hi, &cfg).unwrap();
        assert!(
            model.train_converged,
            "high-notional S0=50_000 fit_payoff failed at eta={eta:.0e} (grad={:.3e})",
            model.train_kkt_grad_inf_norm
        );
    }
    let build_hi_f64 = |spot: f64| SignatureHedgingIftSpec::<f64> {
        spot,
        vol: 0.20,
        rate: 0.02,
        dividend: 0.0,
        maturity: 0.5,
        strike: 50_000.0,
        proportional_cost: 0.005,
        quadratic_impact: 0.0,
        risk_aversion: 1.0,
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::SmoothCvar {
            alpha: 0.99,
            smoothing_eta: 5e-6,
        },
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: true,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 1e-3,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::OptimalTrading,
        ridge_lambda: 1e-4,
        grad_tol: 1e-10,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 2,
        n_paths: 100,
        antithetic: true,
        seed: 42,
    };
    let spec_hi_d1 = SignatureHedgingIftSpec::<Dual<1>> {
        spot: Dual::variable(50_000.0, 0),
        vol: Dual::from_value(0.20),
        rate: Dual::from_value(0.02),
        dividend: Dual::from_value(0.0),
        maturity: Dual::from_value(0.5),
        strike: Dual::from_value(50_000.0),
        proportional_cost: Dual::from_value(0.005),
        quadratic_impact: Dual::from_value(0.0),
        risk_aversion: Dual::from_value(1.0),
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::SmoothCvar {
            alpha: 0.99,
            smoothing_eta: 5e-6,
        },
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: true,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 1e-3,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::OptimalTrading,
        ridge_lambda: 1e-4,
        grad_tol: 1e-10,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 2,
        n_paths: 100,
        antithetic: true,
        seed: 42,
    };
    let rep_hi = try_solve_signature_hedging_ift(&spec_hi_d1).unwrap();
    let h_hi = 1e-2;
    let rp_hi = try_solve_signature_hedging_ift(&build_hi_f64(50_000.0 + h_hi)).unwrap();
    let rm_hi = try_solve_signature_hedging_ift(&build_hi_f64(50_000.0 - h_hi)).unwrap();
    let fd_hi_p = (rp_hi.indifference_price - rm_hi.indifference_price) / (2.0 * h_hi);
    assert!(
        (rep_hi.indifference_price.d[0] - fd_hi_p).abs() <= 1e-4 * (1.0 + fd_hi_p.abs()),
        "high-notional IFT d(price)/dS mismatch: ad={}, fd={fd_hi_p}",
        rep_hi.indifference_price.d[0]
    );

    // 4. Simultaneous sharp friction (smoothing_eps in {1e-16, 1e-30}) with SmoothCvar (eta = 1e-4).
    let batch_fric = simulate_gbm_hedging_paths(&gbm_m4, 100, true, 42).unwrap();
    let mut ref_sharp_w0 = 0.0;
    for &eps in &[1e-3, 1e-16, 1e-30] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: 1e-4,
            },
        );
        cfg.truncation_level = 2;
        cfg.ridge_lambda = 1e-4;
        cfg.friction = FrictionConfig {
            smoothing_eps: eps,
            ..FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional)
        };
        let model = SignatureHedgingEngine::fit_payoff(&batch_fric, &call_100, &cfg).unwrap();
        assert!(
            model.train_converged,
            "SmoothCvar + sharp friction eps={eps:.0e} failed (grad={:.3e})",
            model.train_kkt_grad_inf_norm
        );
        if eps == 1e-3 {
            ref_sharp_w0 = model.weights[0];
        } else {
            assert!((model.weights[0] - ref_sharp_w0).abs() < 5e-3);
        }
    }
}

#[test]
fn smooth_cvar_dual2_ieee_division_parity_and_h_ww_small_guard() {
    // 1. Dual2 vs 2nd-order TapeVar vs central FD parity at eta = 1e-10 across M in {2, 3, 4},
    //    L in {1, 2}, N in {100, 64, 50}, TruncatedSignature & LogSignatureLyndon.
    for &(n_steps, basis, policy_mode, level, n_paths, q, quad) in &[
        (
            4usize,
            SignatureHedgingBasis::TruncatedSignature,
            SignaturePolicyMode::SharedWeights,
            2usize,
            100usize,
            0.0,
            0.0,
        ),
        (
            4,
            SignatureHedgingBasis::TruncatedSignature,
            SignaturePolicyMode::SharedWeights,
            2,
            64,
            0.0,
            0.0,
        ),
        (
            4,
            SignatureHedgingBasis::TruncatedSignature,
            SignaturePolicyMode::SharedWeights,
            2,
            50,
            0.0,
            0.0,
        ),
        (
            3,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::SharedWeights,
            2,
            64,
            0.0,
            0.0,
        ),
        (
            3,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::SharedWeights,
            2,
            50,
            0.0,
            0.0,
        ),
        (
            2,
            SignatureHedgingBasis::TruncatedSignature,
            SignaturePolicyMode::TimeIndexed,
            1,
            100,
            0.01,
            0.01,
        ),
    ] {
        let eta = 1e-10;
        let build_f64 = |spot: f64| SignatureHedgingIftSpec::<f64> {
            spot,
            vol: 0.20,
            rate: 0.02,
            dividend: q,
            maturity: 0.5,
            strike: 100.0,
            proportional_cost: 0.005,
            quadratic_impact: quad,
            risk_aversion: 1.0,
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind: IftRiskKind::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: true,
            smoothing_eps: 1e-3,
            payoff_smoothing_eps: 0.15,
            basis,
            truncation_level: level,
            policy_mode,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::OptimalTrading,
            ridge_lambda: 1e-4,
            grad_tol: 1e-10,
            max_newton_iters: 80,
            svd_rel_tol: 1e-12,
            n_steps,
            n_paths,
            antithetic: true,
            seed: 42,
        };
        let spec_d2 = SignatureHedgingIftSpec::<Dual2<1>> {
            spot: Dual2::variable(100.0, 0),
            vol: Dual2::from_value(0.20),
            rate: Dual2::from_value(0.02),
            dividend: Dual2::from_value(q),
            maturity: Dual2::from_value(0.5),
            strike: Dual2::from_value(100.0),
            proportional_cost: Dual2::from_value(0.005),
            quadratic_impact: Dual2::from_value(quad),
            risk_aversion: Dual2::from_value(1.0),
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind: IftRiskKind::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: true,
            smoothing_eps: 1e-3,
            payoff_smoothing_eps: 0.15,
            basis,
            truncation_level: level,
            policy_mode,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::OptimalTrading,
            ridge_lambda: 1e-4,
            grad_tol: 1e-10,
            max_newton_iters: 80,
            svd_rel_tol: 1e-12,
            n_steps,
            n_paths,
            antithetic: true,
            seed: 42,
        };

        let rd2 = try_solve_signature_hedging_ift(&spec_d2).unwrap();

        let (tv2_p_d2, tv2_d0_d2) = {
            let _guard = TapeScope::guard_with_hessian();
            let s_var = TapeScope::with_active(|t| t.input(100.0));
            let spec_tv2 = SignatureHedgingIftSpec::<TapeVar> {
                spot: s_var,
                vol: TapeVar::from_f64(0.20),
                rate: TapeVar::from_f64(0.02),
                dividend: TapeVar::from_f64(q),
                maturity: TapeVar::from_f64(0.5),
                strike: TapeVar::from_f64(100.0),
                proportional_cost: TapeVar::from_f64(0.005),
                quadratic_impact: TapeVar::from_f64(quad),
                risk_aversion: TapeVar::from_f64(1.0),
                payoff_kind: IftPayoffKind::EuropeanCall,
                risk_kind: IftRiskKind::SmoothCvar {
                    alpha: 0.95,
                    smoothing_eta: eta,
                },
                cost_basis: ProportionalCostBasis::Notional,
                terminal_liquidation: true,
                smoothing_eps: 1e-3,
                payoff_smoothing_eps: 0.15,
                basis,
                truncation_level: level,
                policy_mode,
                recurrent_inertia: 0.0,
                baseline_mode: IndifferenceBaselineMode::OptimalTrading,
                ridge_lambda: 1e-4,
                grad_tol: 1e-10,
                max_newton_iters: 80,
                svd_rel_tol: 1e-12,
                n_steps,
                n_paths,
                antithetic: true,
                seed: 42,
            };
            let rep_tv2 = try_solve_signature_hedging_ift(&spec_tv2).unwrap();
            let hp = TapeScope::with_active(|t| {
                t.value_grad_and_hessian(&rep_tv2.indifference_price, &[s_var])
                    .2[0][0]
            });
            let hd0 = TapeScope::with_active(|t| {
                t.value_grad_and_hessian(&rep_tv2.initial_hedge, &[s_var]).2[0][0]
            });
            (hp, hd0)
        };

        let h = 1e-3;
        let r0 = try_solve_signature_hedging_ift(&build_f64(100.0)).unwrap();
        let rp = try_solve_signature_hedging_ift(&build_f64(100.0 + h)).unwrap();
        let rm = try_solve_signature_hedging_ift(&build_f64(100.0 - h)).unwrap();
        let fd2_p =
            (rp.indifference_price - 2.0 * r0.indifference_price + rm.indifference_price) / (h * h);
        let fd2_d0 = (rp.initial_hedge - 2.0 * r0.initial_hedge + rm.initial_hedge) / (h * h);

        let d2_p = rd2.indifference_price.d2[0][0];
        let d2_d0 = rd2.initial_hedge.d2[0][0];
        assert!(
            (d2_p - tv2_p_d2).abs() <= 1e-7 * tv2_p_d2.abs().max(1e-8),
            "Dual2 vs TapeVar2 d2(price)/dS0^2 mismatch for M={n_steps}, {basis:?}, N={n_paths}: dual2={d2_p:.6e}, tv2={tv2_p_d2:.6e}"
        );
        assert!(
            (d2_d0 - tv2_d0_d2).abs() <= 1e-7 * tv2_d0_d2.abs().max(1e-8),
            "Dual2 vs TapeVar2 d2(d0)/dS0^2 mismatch for M={n_steps}, {basis:?}, N={n_paths}: dual2={d2_d0:.6e}, tv2={tv2_d0_d2:.6e}"
        );
        assert!(
            (d2_p - fd2_p).abs() <= 1e-2 * fd2_p.abs().max(1e-6),
            "Dual2 vs FD d2(price)/dS0^2 mismatch for M={n_steps}, {basis:?}, N={n_paths}: dual2={d2_p:.6e}, fd={fd2_p:.6e}"
        );
        assert!(
            (d2_d0 - fd2_d0).abs() <= 1e-2 * fd2_d0.abs().max(1e-6),
            "Dual2 vs FD d2(d0)/dS0^2 mismatch for M={n_steps}, {basis:?}, N={n_paths}: dual2={d2_d0:.6e}, fd={fd2_d0:.6e}"
        );
    }

    // 2. Quantile-gap regime with 0 < h_ww <= 1.0 (S0=200, K=100, vol=6.2032e-12, eta=2e-12):
    //    both Dual2 and 2nd-order TapeVar must return Err(SingularIftHessian) with 0 leaked ops.
    let spec_gap_d2 = SignatureHedgingIftSpec::<Dual2<1>> {
        spot: Dual2::from_value(200.0),
        vol: Dual2::variable(6.2032e-12, 0),
        rate: Dual2::from_value(0.0),
        dividend: Dual2::from_value(0.0),
        maturity: Dual2::from_value(0.5),
        strike: Dual2::from_value(100.0),
        proportional_cost: Dual2::from_value(0.0),
        quadratic_impact: Dual2::from_value(0.0),
        risk_aversion: Dual2::from_value(1.0),
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::SmoothCvar {
            alpha: 0.50,
            smoothing_eta: 2e-12,
        },
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: false,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.0,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 10.0,
        grad_tol: 1e-10,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 1,
        n_paths: 4,
        antithetic: true,
        seed: 2026,
    };
    assert!(matches!(
        try_solve_signature_hedging_ift(&spec_gap_d2),
        Err(DeepHedgingError::SingularIftHessian(_))
    ));

    let _guard = TapeScope::guard_with_hessian();
    let v_var = TapeScope::with_active(|t| t.input(6.2032e-12));
    let len_before = TapeScope::with_active(|t| t.len());
    let spec_gap_tv2 = SignatureHedgingIftSpec::<TapeVar> {
        spot: TapeVar::from_f64(200.0),
        vol: v_var,
        rate: TapeVar::from_f64(0.0),
        dividend: TapeVar::from_f64(0.0),
        maturity: TapeVar::from_f64(0.5),
        strike: TapeVar::from_f64(100.0),
        proportional_cost: TapeVar::from_f64(0.0),
        quadratic_impact: TapeVar::from_f64(0.0),
        risk_aversion: TapeVar::from_f64(1.0),
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::SmoothCvar {
            alpha: 0.50,
            smoothing_eta: 2e-12,
        },
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: false,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.0,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.0,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 10.0,
        grad_tol: 1e-10,
        max_newton_iters: 80,
        svd_rel_tol: 1e-12,
        n_steps: 1,
        n_paths: 4,
        antithetic: true,
        seed: 2026,
    };
    assert!(matches!(
        try_solve_signature_hedging_ift(&spec_gap_tv2),
        Err(DeepHedgingError::SingularIftHessian(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before,
        "h_ww <= 1.0 SingularIftHessian must leave 2nd-order TapeScope unchanged"
    );
}

#[test]
fn matrix_free_newton_krylov_2d_basket_default_tol_convergence() {
    // 1. Forced lbfgs_dim_threshold = 0 on 2D 20-step Basket Call (dim = 420..421) at default
    //    grad_tol = 1e-10 across SmoothCvar (eta in {1e-1..1e-16}), Entropic, and QuadraticMse
    //    (eps in {1e-3..1e-30}), matching dense Newton's optimal risk.
    let gbm2 = GbmMarketSpec {
        spots: vec![100.0, 100.0],
        vols: vec![0.20, 0.25],
        drifts: vec![0.02, 0.02],
        dividend_yields: vec![0.0, 0.0],
        correlation: Some(vec![vec![1.0, 0.5], vec![0.5, 1.0]]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 20,
    };
    let batch2 = simulate_gbm_hedging_paths(&gbm2, 1600, true, 42).unwrap();
    let basket2 = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![0.5, 0.5],
    };

    for &eta in &[1e-1, 1e-4, 1e-8, 1e-12, 1e-16] {
        let mut cfg_dense = SignatureHedgingConfig::default_for_assets(
            2,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        cfg_dense.ridge_lambda = 1e-3;
        cfg_dense.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        cfg_dense.friction = FrictionConfig {
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(vec![0.005, 0.005], ProportionalCostBasis::Notional)
        };
        let mut cfg_mf = cfg_dense.clone();
        cfg_mf.lbfgs_dim_threshold = 0;

        let (m_dense, rep_dense) =
            SignatureHedgingEngine::fit_and_evaluate(&batch2, &batch2, &basket2, &cfg_dense)
                .unwrap();
        let (m_mf, rep_mf) =
            SignatureHedgingEngine::fit_and_evaluate(&batch2, &batch2, &basket2, &cfg_mf).unwrap();
        assert!(
            m_dense.train_converged,
            "2D Basket dense SmoothCvar failed at eta={eta:.0e} (grad={:.3e})",
            m_dense.train_kkt_grad_inf_norm
        );
        assert!(
            m_mf.train_converged,
            "2D Basket matrix-free SmoothCvar failed at eta={eta:.0e} (grad={:.3e})",
            m_mf.train_kkt_grad_inf_norm
        );
        assert!(
            (rep_mf.hedged_risk - rep_dense.hedged_risk).abs()
                <= 1e-6 * (1.0 + rep_dense.hedged_risk.abs()),
            "2D Basket matrix-free vs dense SmoothCvar risk mismatch at eta={eta:.0e}: mf={}, dense={}",
            rep_mf.hedged_risk,
            rep_dense.hedged_risk
        );
    }

    for &risk in &[
        OceRiskMeasure::Entropic { risk_aversion: 0.3 },
        OceRiskMeasure::QuadraticMse {
            variance_weight: 0.5,
        },
    ] {
        for &eps in &[1e-3, 1e-8, 1e-12, 1e-30] {
            let mut cfg_mf = SignatureHedgingConfig::default_for_assets(2, risk);
            cfg_mf.ridge_lambda = 1e-4;
            cfg_mf.lbfgs_dim_threshold = 0;
            cfg_mf.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
            cfg_mf.friction = FrictionConfig {
                smoothing_eps: eps,
                ..FrictionConfig::proportional(vec![0.01, 0.01], ProportionalCostBasis::Notional)
            };
            let (m_mf, rep_mf) =
                SignatureHedgingEngine::fit_and_evaluate(&batch2, &batch2, &basket2, &cfg_mf)
                    .unwrap();
            assert!(
                m_mf.train_converged,
                "2D Basket matrix-free {risk:?} failed at eps={eps:.0e} (grad={:.3e})",
                m_mf.train_kkt_grad_inf_norm
            );
            if eps == 1e-3 || eps == 1e-30 {
                let mut cfg_dense = cfg_mf.clone();
                cfg_dense.lbfgs_dim_threshold = usize::MAX;
                let (m_dense, rep_dense) = SignatureHedgingEngine::fit_and_evaluate(
                    &batch2, &batch2, &basket2, &cfg_dense,
                )
                .unwrap();
                assert!(
                    m_dense.train_converged,
                    "2D Basket dense {risk:?} failed at eps={eps:.0e} (grad={:.3e}, iters={})",
                    m_dense.train_kkt_grad_inf_norm, m_dense.train_iterations
                );
                assert!(
                    (rep_mf.hedged_risk - rep_dense.hedged_risk).abs()
                        <= 1e-6 * (1.0 + rep_dense.hedged_risk.abs()),
                    "2D Basket matrix-free vs dense {risk:?} risk mismatch at eps={eps:.0e}: mf={}, dense={}",
                    rep_mf.hedged_risk,
                    rep_dense.hedged_risk
                );
            }
        }
    }

    assert!(batch2.spots.len() == 1600);
}

#[test]
fn matrix_free_newton_krylov_3d_basket_smooth_cvar_default_tol_convergence() {
    // Default lbfgs_dim_threshold = 1024 on 3D 20-step Basket Call (dim = 1087 > 1024)
    // at default grad_tol = 1e-10 across SmoothCvar eta in {1e-1..1e-16}.
    let gbm3 = GbmMarketSpec {
        spots: vec![100.0, 100.0, 100.0],
        vols: vec![0.20, 0.25, 0.18],
        drifts: vec![0.02, 0.02, 0.02],
        dividend_yields: vec![0.0, 0.0, 0.0],
        correlation: Some(vec![
            vec![1.0, 0.5, 0.3],
            vec![0.5, 1.0, 0.4],
            vec![0.3, 0.4, 1.0],
        ]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 20,
    };
    let batch3 = simulate_gbm_hedging_paths(&gbm3, 1600, true, 42).unwrap();
    let basket3 = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    };

    for &eta in &[1e-1, 1e-4, 1e-8, 1e-12, 1e-16] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            3,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        assert_eq!(cfg.lbfgs_dim_threshold, 1024);
        cfg.ridge_lambda = 1e-3;
        if eta != 1e-1 {
            cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        }
        cfg.friction = FrictionConfig {
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(
                vec![0.005, 0.005, 0.005],
                ProportionalCostBasis::Notional,
            )
        };
        let (model, rep) =
            SignatureHedgingEngine::fit_and_evaluate(&batch3, &batch3, &basket3, &cfg).unwrap();
        assert_eq!(model.weights.len(), 1086);
        assert!(
            model.train_converged,
            "3D Basket default-config SmoothCvar failed at eta={eta:.0e} (grad={:.3e})",
            model.train_kkt_grad_inf_norm
        );
        assert!(rep.hedged_risk.is_finite());
    }
}

#[test]
fn matrix_free_newton_krylov_3d_basket_entropic_and_mse_default_tol_convergence() {
    // Default lbfgs_dim_threshold = 1024 on 3D 20-step Basket Call (dim = 1086 > 1024)
    // at default grad_tol = 1e-10 across Entropic and QuadraticMse (eps in {1e-3..1e-30}).
    let gbm3 = GbmMarketSpec {
        spots: vec![100.0, 100.0, 100.0],
        vols: vec![0.20, 0.25, 0.18],
        drifts: vec![0.02, 0.02, 0.02],
        dividend_yields: vec![0.0, 0.0, 0.0],
        correlation: Some(vec![
            vec![1.0, 0.5, 0.3],
            vec![0.5, 1.0, 0.4],
            vec![0.3, 0.4, 1.0],
        ]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 20,
    };
    let batch3 = simulate_gbm_hedging_paths(&gbm3, 1600, true, 42).unwrap();
    let basket3 = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    };

    for &risk in &[
        OceRiskMeasure::Entropic { risk_aversion: 0.3 },
        OceRiskMeasure::QuadraticMse {
            variance_weight: 0.5,
        },
    ] {
        for &eps in &[1e-3, 1e-8, 1e-12, 1e-30] {
            let mut cfg = SignatureHedgingConfig::default_for_assets(3, risk);
            assert_eq!(cfg.lbfgs_dim_threshold, 1024);
            cfg.ridge_lambda = 1e-4;
            if eps != 1e-3 {
                cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
            }
            cfg.friction = FrictionConfig {
                smoothing_eps: eps,
                ..FrictionConfig::proportional(
                    vec![0.01, 0.01, 0.01],
                    ProportionalCostBasis::Notional,
                )
            };
            let (model, rep) =
                SignatureHedgingEngine::fit_and_evaluate(&batch3, &batch3, &basket3, &cfg).unwrap();
            assert_eq!(model.weights.len(), 1086);
            assert!(
                model.train_converged,
                "3D Basket default-config {risk:?} failed at eps={eps:.0e} (grad={:.3e})",
                model.train_kkt_grad_inf_norm
            );
            if eps == 1e-3 && matches!(risk, OceRiskMeasure::QuadraticMse { .. }) {
                let mut cfg_dense = cfg.clone();
                cfg_dense.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
                cfg_dense.lbfgs_dim_threshold = usize::MAX;
                let (m_dense, rep_dense) = SignatureHedgingEngine::fit_and_evaluate(
                    &batch3, &batch3, &basket3, &cfg_dense,
                )
                .unwrap();
                assert!(
                    m_dense.train_converged,
                    "3D Basket dense {risk:?} failed at eps={eps:.0e} (grad={:.3e}, iters={})",
                    m_dense.train_kkt_grad_inf_norm, m_dense.train_iterations
                );
                assert!(
                    (rep.hedged_risk - rep_dense.hedged_risk).abs()
                        <= 1e-6 * (1.0 + rep_dense.hedged_risk.abs()),
                    "3D Basket {risk:?}(1e-3) matrix-free vs dense risk mismatch: mf={}, dense={}",
                    rep.hedged_risk,
                    rep_dense.hedged_risk
                );
            }
        }
    }
}

#[test]
fn smooth_cvar_level2_crease_floor_and_simultaneous_sharp_friction_convergence() {
    // 1. Level-2 primal SmoothCvar IFT solves at tiny eta must never fail primal Newton
    //    convergence (they either succeed or cleanly report SingularIftHessian from SVD).
    for &(m, basis, n_paths, ridge, eta) in &[
        (
            3usize,
            SignatureHedgingBasis::LogSignatureLyndon,
            100usize,
            1e-4,
            1e-12,
        ),
        (
            3,
            SignatureHedgingBasis::TruncatedSignature,
            64,
            1e-7,
            1e-11,
        ),
        (
            3,
            SignatureHedgingBasis::TruncatedSignature,
            50,
            1e-7,
            1e-12,
        ),
    ] {
        let spec = SignatureHedgingIftSpec::<f64> {
            spot: 100.0,
            vol: 0.20,
            rate: 0.02,
            dividend: 0.0,
            maturity: 0.5,
            strike: 100.0,
            proportional_cost: 0.005,
            quadratic_impact: 0.0,
            risk_aversion: 1.0,
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind: IftRiskKind::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: true,
            smoothing_eps: 1e-3,
            payoff_smoothing_eps: 0.15,
            basis,
            truncation_level: 2,
            policy_mode: SignaturePolicyMode::TimeIndexed,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::OptimalTrading,
            ridge_lambda: ridge,
            grad_tol: 1e-10,
            max_newton_iters: 80,
            svd_rel_tol: 1e-12,
            n_steps: m,
            n_paths,
            antithetic: true,
            seed: 42,
        };
        assert!(
            !matches!(
                try_solve_signature_hedging_ift(&spec),
                Err(DeepHedgingError::OptimizationFailed(_))
            ),
            "level-2 IFT primal Newton failed at M={m}, {basis:?}, N={n_paths}, ridge={ridge:.0e}, eta={eta:.0e}"
        );
    }

    // 2. Level-2 SmoothCvar fit_and_evaluate across tight eta and simultaneous sharp friction.
    for &(m, basis, n_paths, alpha, ridge, eps, eta) in &[
        (
            3usize,
            SignatureHedgingBasis::TruncatedSignature,
            64usize,
            0.95,
            1e-4,
            1e-3,
            1e-12,
        ),
        (
            3,
            SignatureHedgingBasis::TruncatedSignature,
            64,
            0.95,
            1e-4,
            1e-3,
            1e-16,
        ),
        (
            4,
            SignatureHedgingBasis::TruncatedSignature,
            64,
            0.95,
            1e-4,
            1e-3,
            1e-16,
        ),
        (
            3,
            SignatureHedgingBasis::LogSignatureLyndon,
            100,
            0.95,
            1e-7,
            1e-3,
            1e-16,
        ),
        (
            3,
            SignatureHedgingBasis::TruncatedSignature,
            100,
            0.99,
            1e-7,
            1e-3,
            1e-12,
        ),
        (
            3,
            SignatureHedgingBasis::TruncatedSignature,
            100,
            0.99,
            1e-7,
            1e-3,
            1e-16,
        ),
        (
            4,
            SignatureHedgingBasis::TruncatedSignature,
            100,
            0.95,
            1e-4,
            1e-16,
            1e-12,
        ),
        (
            4,
            SignatureHedgingBasis::TruncatedSignature,
            100,
            0.95,
            1e-4,
            1e-30,
            1e-16,
        ),
        (
            4,
            SignatureHedgingBasis::TruncatedSignature,
            100,
            0.95,
            1e-7,
            1e-16,
            1e-12,
        ),
        (
            4,
            SignatureHedgingBasis::TruncatedSignature,
            100,
            0.95,
            1e-7,
            1e-30,
            1e-16,
        ),
    ] {
        let gbm = GbmMarketSpec::single_asset(100.0, 0.20, 0.02, 0.0, 0.5, m);
        let batch = simulate_gbm_hedging_paths(&gbm, n_paths, true, 42).unwrap();
        let payoff = HedgingPayoff::EuropeanCall {
            strike: 100.0,
            asset_index: 0,
        };
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha,
                smoothing_eta: eta,
            },
        );
        cfg.basis = basis;
        cfg.truncation_level = 2;
        cfg.ridge_lambda = ridge;
        cfg.friction = FrictionConfig {
            smoothing_eps: eps,
            ..FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional)
        };
        let (model, rep) =
            SignatureHedgingEngine::fit_and_evaluate(&batch, &batch, &payoff, &cfg).unwrap();
        assert!(
            model.train_converged && rep.hedged_risk.is_finite(),
            "level-2 SmoothCvar failed at M={m}, {basis:?}, N={n_paths}, alpha={alpha}, ridge={ridge:.0e}, eps={eps:.0e}, eta={eta:.0e} (grad={:.3e})",
            model.train_kkt_grad_inf_norm
        );
    }

    // 3. Drifted sub-ULP friction + CVaR and 2D Basket Quad + Box sharp continuation.
    let mut gbm_drift = GbmMarketSpec::single_asset(100.0, 0.20, 0.02, 0.0, 0.5, 4);
    gbm_drift.drifts = vec![0.10];
    let batch_drift = simulate_gbm_hedging_paths(&gbm_drift, 80, true, 42).unwrap();
    let call = HedgingPayoff::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };
    let mut cfg_drift = SignatureHedgingConfig::default_for_assets(
        1,
        OceRiskMeasure::SmoothCvar {
            alpha: 0.95,
            smoothing_eta: 1e-50,
        },
    );
    cfg_drift.truncation_level = 2;
    cfg_drift.friction = FrictionConfig {
        smoothing_eps: 1e-30,
        ..FrictionConfig::proportional(vec![0.005], ProportionalCostBasis::Notional)
    };
    let (m_drift, r_drift) =
        SignatureHedgingEngine::fit_and_evaluate(&batch_drift, &batch_drift, &call, &cfg_drift)
            .unwrap();
    assert!(
        m_drift.train_converged && r_drift.hedged_risk.is_finite(),
        "drifted sharp friction+CVaR failed (grad={:.3e})",
        m_drift.train_kkt_grad_inf_norm
    );

    let gbm2 = GbmMarketSpec {
        spots: vec![100.0, 100.0],
        vols: vec![0.20, 0.25],
        drifts: vec![0.02, 0.02],
        dividend_yields: vec![0.0, 0.0],
        correlation: Some(vec![vec![1.0, 0.5], vec![0.5, 1.0]]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 4,
    };
    let batch2 = simulate_gbm_hedging_paths(&gbm2, 120, true, 42).unwrap();
    let basket2 = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![0.5, 0.5],
    };
    for &eta in &[1e-8, 1e-16] {
        let mut cfg2 = SignatureHedgingConfig::default_for_assets(
            2,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        cfg2.truncation_level = 2;
        cfg2.friction = FrictionConfig {
            proportional_costs: vec![0.005, 0.005],
            quadratic_impact: vec![vec![0.01, 0.0], vec![0.0, 0.01]],
            smoothing_eps: 1e-12,
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: true,
            position_limits: Some(vec![0.8, 0.8]),
            box_penalty_weight: 10.0,
            box_penalty_smoothing: 0.02,
        };
        let (m2, r2) =
            SignatureHedgingEngine::fit_and_evaluate(&batch2, &batch2, &basket2, &cfg2).unwrap();
        assert!(
            m2.train_converged && r2.hedged_risk.is_finite(),
            "2D Basket Quad+Box eps=1e-12 eta={eta:.0e} failed (grad={:.3e})",
            m2.train_kkt_grad_inf_norm
        );
    }
}

#[test]
fn smooth_cvar_second_order_quantile_gap_ulp_bias_guard_and_rollback() {
    fn build_gap_spec<T: Real>(
        s0: f64,
        rate: f64,
        eta: f64,
        vol_t: T,
    ) -> SignatureHedgingIftSpec<T> {
        SignatureHedgingIftSpec {
            spot: T::from_f64(s0),
            vol: vol_t,
            rate: T::from_f64(rate),
            dividend: T::from_f64(0.0),
            maturity: T::from_f64(0.5),
            strike: T::from_f64(100.0),
            proportional_cost: T::from_f64(0.0),
            quadratic_impact: T::from_f64(0.0),
            risk_aversion: T::from_f64(1.0),
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind: IftRiskKind::SmoothCvar {
                alpha: 0.50,
                smoothing_eta: eta,
            },
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: false,
            smoothing_eps: 1e-3,
            payoff_smoothing_eps: 0.0,
            basis: SignatureHedgingBasis::TruncatedSignature,
            truncation_level: 1,
            policy_mode: SignaturePolicyMode::TimeIndexed,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::ZeroHedge,
            ridge_lambda: 10.0,
            grad_tol: 1e-10,
            max_newton_iters: 80,
            svd_rel_tol: 1e-12,
            n_steps: 1,
            n_paths: 4,
            antithetic: true,
            seed: 2026,
        }
    }

    // 1. Quantile-gap O(eta^-2) ULP bias regimes across eta in [5e-11, 1e-7] must reject for
    //    both Dual2<1> and 2nd-order TapeVar (with 0 leaked ops), while 1st-order AD stays valid.
    for &(s0, rate, eta, vol) in &[
        (200.0, 0.0, 5e-11, 9.7024e-11),
        (200.3, 0.017, 5e-11, 9.6879e-11),
        (200.0, 0.0, 5e-10, 1.3870e-9),
        (200.0, 0.0, 1e-8, 3.1156e-8),
        (200.3, 0.017, 1e-7, 1.6373e-7),
    ] {
        let spec_d2 = build_gap_spec(s0, rate, eta, Dual2::<1>::variable(vol, 0));
        assert!(
            matches!(
                try_solve_signature_hedging_ift(&spec_d2),
                Err(DeepHedgingError::SingularIftHessian(_))
            ),
            "Dual2 quantile-gap regime (S0={s0}, eta={eta:.0e}) must return SingularIftHessian"
        );

        let _guard = TapeScope::guard_with_hessian();
        let v_var = TapeScope::with_active(|t| t.input(vol));
        let len_before = TapeScope::with_active(|t| t.len());
        let spec_tv2 = build_gap_spec(s0, rate, eta, v_var);
        assert!(
            matches!(
                try_solve_signature_hedging_ift(&spec_tv2),
                Err(DeepHedgingError::SingularIftHessian(_))
            ),
            "TapeVar2 quantile-gap regime (S0={s0}, eta={eta:.0e}) must return SingularIftHessian"
        );
        assert_eq!(
            TapeScope::with_active(|t| t.len()),
            len_before,
            "quantile-gap rejection must leave 0 leaked ops on 2nd-order TapeScope"
        );
    }

    // 1st-order Dual and TapeVar must still succeed on the well-conditioned eta=5e-11 point.
    let r_d1 = try_solve_signature_hedging_ift(&build_gap_spec(
        200.0,
        0.0,
        5e-11,
        Dual::<1>::variable(9.7024e-11, 0),
    ))
    .unwrap();
    let g_tv1 = {
        let _guard = TapeScope::guard();
        let v_var = TapeScope::with_active(|t| t.input(9.7024e-11));
        let rep =
            try_solve_signature_hedging_ift(&build_gap_spec(200.0, 0.0, 5e-11, v_var)).unwrap();
        TapeScope::gradient_from(rep.oce_shift_w).gradient(v_var)
    };
    assert!((r_d1.oce_shift_w.d[0] - g_tv1).abs() <= 1e-10);

    // 2. Valid tied SmoothCvar Dual2<2> (spot + vol) and 2nd-order TapeVar regimes at eta=1e-10
    //    must continue to pass with tight Dual2 == TapeVar2 and central FD parity.
    fn build_valid_spec<T: Real>(
        spot: T,
        vol: T,
        m: usize,
        level: usize,
        basis: SignatureHedgingBasis,
        policy: SignaturePolicyMode,
        n_paths: usize,
    ) -> SignatureHedgingIftSpec<T> {
        SignatureHedgingIftSpec {
            spot,
            vol,
            rate: T::from_f64(0.02),
            dividend: T::from_f64(0.01),
            maturity: T::from_f64(0.5),
            strike: T::from_f64(100.0),
            proportional_cost: T::from_f64(0.005),
            quadratic_impact: T::from_f64(0.001),
            risk_aversion: T::from_f64(1.0),
            payoff_kind: IftPayoffKind::EuropeanCall,
            risk_kind: IftRiskKind::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: 1e-10,
            },
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: true,
            smoothing_eps: 1e-3,
            payoff_smoothing_eps: 0.15,
            basis,
            truncation_level: level,
            policy_mode: policy,
            recurrent_inertia: 0.0,
            baseline_mode: IndifferenceBaselineMode::OptimalTrading,
            ridge_lambda: 1e-4,
            grad_tol: 1e-10,
            max_newton_iters: 80,
            svd_rel_tol: 1e-12,
            n_steps: m,
            n_paths,
            antithetic: true,
            seed: 42,
        }
    }

    for &(m, level, basis, policy, n_paths) in &[
        (
            2usize,
            1usize,
            SignatureHedgingBasis::TruncatedSignature,
            SignaturePolicyMode::TimeIndexed,
            100usize,
        ),
        (
            3,
            2,
            SignatureHedgingBasis::LogSignatureLyndon,
            SignaturePolicyMode::SharedWeights,
            64,
        ),
    ] {
        let rd2 = try_solve_signature_hedging_ift(&build_valid_spec(
            Dual2::<2>::variable(100.0, 0),
            Dual2::<2>::variable(0.20, 1),
            m,
            level,
            basis,
            policy,
            n_paths,
        ))
        .unwrap();
        let tv2_hess = {
            let _guard = TapeScope::guard_with_hessian();
            let s_var = TapeScope::with_active(|t| t.input(100.0));
            let v_var = TapeScope::with_active(|t| t.input(0.20));
            let rep_tv2 = try_solve_signature_hedging_ift(&build_valid_spec(
                s_var, v_var, m, level, basis, policy, n_paths,
            ))
            .unwrap();
            TapeScope::with_active(|t| {
                t.value_grad_and_hessian(&rep_tv2.indifference_price, &[s_var, v_var])
                    .2
            })
        };
        let h = 1e-3;
        let r0 = try_solve_signature_hedging_ift(&build_valid_spec(
            100.0, 0.20, m, level, basis, policy, n_paths,
        ))
        .unwrap();
        let rp = try_solve_signature_hedging_ift(&build_valid_spec(
            100.0 + h,
            0.20,
            m,
            level,
            basis,
            policy,
            n_paths,
        ))
        .unwrap();
        let rm = try_solve_signature_hedging_ift(&build_valid_spec(
            100.0 - h,
            0.20,
            m,
            level,
            basis,
            policy,
            n_paths,
        ))
        .unwrap();
        let fd2_ss =
            (rp.indifference_price - 2.0 * r0.indifference_price + rm.indifference_price) / (h * h);
        for a in 0..2 {
            for b in 0..2 {
                assert!(
                    (rd2.indifference_price.d2[a][b] - tv2_hess[a][b]).abs()
                        <= 1e-7 * tv2_hess[a][b].abs().max(1e-8),
                    "Dual2 vs TapeVar2 hess[{a}][{b}] mismatch for M={m}, L={level}"
                );
            }
        }
        assert!(
            (rd2.indifference_price.d2[0][0] - fd2_ss).abs() <= 1e-2 * fd2_ss.abs().max(1e-6),
            "Dual2 vs FD d2(price)/dS0^2 mismatch for M={m}, L={level}: ad={}, fd={fd2_ss}",
            rd2.indifference_price.d2[0][0]
        );
    }
}

#[test]
fn matrix_free_3d_basket_default_ridge_sub_ulp_and_level3_block_tridiag() {
    // 1. 3D 20-step Basket (dim = 1087) at default ridge_lambda = 1e-7 and sub-ULP eta = 1e-16.
    let gbm3_20 = GbmMarketSpec {
        spots: vec![100.0, 100.0, 100.0],
        vols: vec![0.20, 0.25, 0.18],
        drifts: vec![0.02, 0.02, 0.02],
        dividend_yields: vec![0.0, 0.0, 0.0],
        correlation: Some(vec![
            vec![1.0, 0.5, 0.3],
            vec![0.5, 1.0, 0.4],
            vec![0.3, 0.4, 1.0],
        ]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 20,
    };
    let batch3_20 = simulate_gbm_hedging_paths(&gbm3_20, 1600, true, 42).unwrap();
    let basket3 = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    };
    let mut cfg_16 = SignatureHedgingConfig::default_for_assets(
        3,
        OceRiskMeasure::SmoothCvar {
            alpha: 0.95,
            smoothing_eta: 1e-16,
        },
    );
    cfg_16.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
    cfg_16.friction = FrictionConfig {
        smoothing_eps: 1e-3,
        ..FrictionConfig::proportional(vec![0.005, 0.005, 0.005], ProportionalCostBasis::Notional)
    };
    let (m_16, r_16) =
        SignatureHedgingEngine::fit_and_evaluate(&batch3_20, &batch3_20, &basket3, &cfg_16)
            .unwrap();
    assert_eq!(m_16.weights.len(), 1086);
    assert!(
        m_16.train_converged && (r_16.hedged_risk - 7.717184).abs() < 1e-4,
        "3D 20-step Basket default ridge=1e-7 eta=1e-16 failed: conv={}, risk={:.6}, grad={:.3e}",
        m_16.train_converged,
        r_16.hedged_risk,
        m_16.train_kkt_grad_inf_norm
    );

    // 2. 3D 8-step Basket at truncation_level = 3 (feature_dim = 82, dim = 1726 > 1024)
    //    must keep exact block-tridiagonal + Woodbury active and converge to grad_tol.
    let gbm3_8 = GbmMarketSpec {
        n_steps: 8,
        ..gbm3_20
    };
    let batch3_8 = simulate_gbm_hedging_paths(&gbm3_8, 800, true, 42).unwrap();
    let mut cfg_l3 = SignatureHedgingConfig::default_for_assets(
        3,
        OceRiskMeasure::SmoothCvar {
            alpha: 0.95,
            smoothing_eta: 1e-4,
        },
    );
    cfg_l3.truncation_level = 3;
    cfg_l3.ridge_lambda = 1e-3;
    cfg_l3.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
    cfg_l3.friction = FrictionConfig {
        smoothing_eps: 1e-3,
        ..FrictionConfig::proportional(vec![0.005, 0.005, 0.005], ProportionalCostBasis::Notional)
    };
    let (m_l3, r_l3) =
        SignatureHedgingEngine::fit_and_evaluate(&batch3_8, &batch3_8, &basket3, &cfg_l3).unwrap();
    assert_eq!(m_l3.weights.len(), 1725);
    assert!(
        m_l3.train_converged && m_l3.train_kkt_grad_inf_norm <= cfg_l3.grad_tol,
        "3D 8-step L=3 Basket failed: conv={}, grad={:.3e}, risk={:.6}",
        m_l3.train_converged,
        m_l3.train_kkt_grad_inf_norm,
        r_l3.hedged_risk
    );
}

#[test]
fn smooth_cvar_2d_20step_quad_box_sharp_friction_mf_and_dense_parity() {
    let gbm2 = GbmMarketSpec {
        spots: vec![100.0, 100.0],
        vols: vec![0.20, 0.25],
        drifts: vec![0.02, 0.02],
        dividend_yields: vec![0.0, 0.0],
        correlation: Some(vec![vec![1.0, 0.5], vec![0.5, 1.0]]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 20,
    };
    let batch2 = simulate_gbm_hedging_paths(&gbm2, 800, true, 42).unwrap();
    let basket2 = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![0.5, 0.5],
    };

    for &eta in &[1e-8, 1e-16] {
        let mut base = SignatureHedgingConfig::default_for_assets(
            2,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        base.ridge_lambda = 1e-4;
        base.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        base.friction = FrictionConfig {
            proportional_costs: vec![0.005, 0.005],
            quadratic_impact: vec![vec![0.08, 0.02], vec![0.02, 0.09]],
            smoothing_eps: 1e-12,
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: true,
            position_limits: Some(vec![0.55, 0.55]),
            box_penalty_weight: 100.0,
            box_penalty_smoothing: 0.01,
        };

        let mut cfg_mf = base.clone();
        cfg_mf.lbfgs_dim_threshold = 0;
        let (m_mf, r_mf) =
            SignatureHedgingEngine::fit_and_evaluate(&batch2, &batch2, &basket2, &cfg_mf).unwrap();

        let mut cfg_dn = base;
        cfg_dn.lbfgs_dim_threshold = usize::MAX;
        let (m_dn, r_dn) =
            SignatureHedgingEngine::fit_and_evaluate(&batch2, &batch2, &basket2, &cfg_dn).unwrap();

        let risk_err = (r_mf.hedged_risk - r_dn.hedged_risk).abs();
        let d0_err = m_mf.weights[..2]
            .iter()
            .zip(m_dn.weights[..2].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            m_mf.train_converged
                && m_dn.train_converged
                && r_mf.hedged_risk.is_finite()
                && r_dn.hedged_risk.is_finite()
                && risk_err < 1e-5
                && d0_err < 1e-5,
            "2D 20-step Quad+Box eps=1e-12 eta={eta:.0e} mismatch: mf_conv={}, dn_conv={}, risk_err={risk_err:.3e}, d0_err={d0_err:.3e}",
            m_mf.train_converged,
            m_dn.train_converged
        );
    }
}

#[test]
fn smooth_cvar_3d_20step_prop_only_sharp_friction_and_cvar_convergence() {
    let gbm3_20 = GbmMarketSpec {
        spots: vec![100.0, 100.0, 100.0],
        vols: vec![0.20, 0.25, 0.18],
        drifts: vec![0.02, 0.02, 0.02],
        dividend_yields: vec![0.0, 0.0, 0.0],
        correlation: Some(vec![
            vec![1.0, 0.5, 0.3],
            vec![0.5, 1.0, 0.4],
            vec![0.3, 0.4, 1.0],
        ]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 20,
    };
    let batch3_20 = simulate_gbm_hedging_paths(&gbm3_20, 1600, true, 42).unwrap();
    let basket3 = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    };
    let mut cfg = SignatureHedgingConfig::default_for_assets(
        3,
        OceRiskMeasure::SmoothCvar {
            alpha: 0.95,
            smoothing_eta: 1e-16,
        },
    );
    cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
    cfg.friction = FrictionConfig {
        smoothing_eps: 1e-16,
        ..FrictionConfig::proportional(vec![0.005, 0.005, 0.005], ProportionalCostBasis::Notional)
    };
    let (model, rep) =
        SignatureHedgingEngine::fit_and_evaluate(&batch3_20, &batch3_20, &basket3, &cfg).unwrap();
    assert_eq!(model.weights.len(), 1086);
    assert!(
        model.train_converged
            && rep.hedged_risk.is_finite()
            && (rep.hedged_risk - 7.746659).abs() < 1e-4,
        "3D 20-step Prop-ONLY ridge=1e-7 eps=1e-16 eta=1e-16 failed: conv={}, risk={:.6}, grad={:.3e}",
        model.train_converged,
        rep.hedged_risk,
        model.train_kkt_grad_inf_norm
    );
}

#[test]
fn smooth_cvar_repeated_paths_satisfy_the_ridge_stationarity_equations() {
    // Repeated paths can stall SVD or leave a large Newton residual.
    for (distinct, amplitude) in [(7, 2e-6), (13, 2e-3), (2, 2e-3)] {
        let paths = (0..97)
            .map(|p| {
                let mut spot = 100.0;
                let mut path = vec![vec![spot]];
                for t in 0..100 {
                    spot += amplitude * ((t * 79 + (p % distinct) * 107 + 29) as f64).cos();
                    path.push(vec![spot]);
                }
                path
            })
            .collect();
        let times = (0..=100).map(|t| t as f64 / 100.0).collect();
        let batch = HedgingPathBatch::from_paths(times, paths, 0.0).unwrap();
        let (alpha, eta) = (0.6, 1e-7);
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            1,
            OceRiskMeasure::SmoothCvar {
                alpha,
                smoothing_eta: eta,
            },
        );
        cfg.basis = SignatureHedgingBasis::MarkovianSpotPoly { degree: 1 };
        cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        cfg.ridge_lambda = 1e-3;
        let model = SignatureHedgingEngine::fit_with_payoffs(&batch, &[0.0; 97], &cfg).unwrap();
        assert!(model.train_converged);
        assert_eq!(model.weights.len(), 199);
        let report = model.evaluate(&batch, &[0.0; 97]).unwrap();
        let mut grad: Vec<_> = model.weights.iter().map(|w| cfg.ridge_lambda * w).collect();
        let mut mass = 0.0;
        for (path, &pnl) in batch.spots.iter().zip(&report.unfunded_pnl) {
            let w = 1.0 / (97.0 * (1.0 - alpha) * (1.0 + ((pnl + model.oce_shift_w) / eta).exp()));
            mass += w;
            grad[0] -= w * (path[1][0] - path[0][0]);
            for (pair, g) in path[1..].windows(2).zip(grad[1..].as_chunks_mut::<2>().0) {
                let gain = w * (pair[1][0] - pair[0][0]);
                g[0] -= gain;
                g[1] -= gain * ((pair[0][0] - 100.0) / 100.0);
            }
        }
        assert!((mass - 1.0).abs() <= cfg.grad_tol);
        assert!(grad.iter().all(|g| g.abs() <= cfg.grad_tol));
    }
}

#[test]
fn smooth_cvar_partial_woodbury_panels_match_dense_with_cross_impact() {
    let market = GbmMarketSpec {
        spots: vec![100.0, 1.0],
        vols: vec![0.2, 0.4],
        drifts: vec![0.02, 0.02],
        dividend_yields: vec![0.0, 0.0],
        correlation: Some(vec![vec![1.0, -0.3], vec![-0.3, 1.0]]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 4,
    };
    // A broad smoothing window keeps 35 active paths, leaving both panels incomplete.
    let batch = simulate_gbm_hedging_paths(&market, 35, false, 17).unwrap();
    let payoff = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![0.6, 40.0],
    };
    let (alpha, eta) = (0.83, 2.0);
    let risk = OceRiskMeasure::SmoothCvar {
        alpha,
        smoothing_eta: eta,
    };
    for mode in [
        SignaturePolicyMode::TimeIndexed,
        SignaturePolicyMode::SharedWeights,
    ] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(2, risk);
        cfg.policy_mode = mode;
        cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        cfg.ridge_lambda = 1e-3;
        cfg.friction = FrictionConfig {
            quadratic_impact: vec![vec![0.08, -0.002], vec![-0.002, 0.0002]],
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(vec![0.005, 0.005], ProportionalCostBasis::Notional)
        };
        let dense = SignatureHedgingEngine::fit_payoff(&batch, &payoff, &cfg).unwrap();
        cfg.lbfgs_dim_threshold = 0;
        let (mf, report) =
            SignatureHedgingEngine::fit_and_evaluate(&batch, &batch, &payoff, &cfg).unwrap();
        assert!(dense.train_converged && mf.train_converged);
        assert_eq!(dense.weights.len(), mf.weights.len());
        for (&a, &b) in dense.weights.iter().zip(&mf.weights) {
            assert!(
                (a - b).abs() <= 1e-6 * (1.0 + a.abs()),
                "{mode:?} {a} vs {b}"
            );
        }
        // The OCE shift solves the empirical soft exceedance equation.
        let tail = report
            .unfunded_pnl
            .iter()
            .map(|&pnl| 1.0 / (1.0 + ((mf.oce_shift_w + pnl) / eta).exp()))
            .sum::<f64>()
            / report.unfunded_pnl.len() as f64;
        assert!((tail - (1.0 - alpha)).abs() < 1e-10);
    }
}

#[test]
fn smooth_cvar_3d_8step_level3_default_ridge_woodbury_precond_convergence() {
    let gbm3_8 = GbmMarketSpec {
        spots: vec![100.0, 100.0, 100.0],
        vols: vec![0.20, 0.25, 0.18],
        drifts: vec![0.02, 0.02, 0.02],
        dividend_yields: vec![0.0, 0.0, 0.0],
        correlation: Some(vec![
            vec![1.0, 0.5, 0.3],
            vec![0.5, 1.0, 0.4],
            vec![0.3, 0.4, 1.0],
        ]),
        risk_free_rate: 0.02,
        maturity: 0.5,
        n_steps: 8,
    };
    let batch3_8 = simulate_gbm_hedging_paths(&gbm3_8, 800, true, 42).unwrap();
    let basket3 = HedgingPayoff::BasketCall {
        strike: 100.0,
        weights: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    };

    for &eta in &[1e-4, 1e-8, 1e-16] {
        let mut cfg = SignatureHedgingConfig::default_for_assets(
            3,
            OceRiskMeasure::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            },
        );
        cfg.truncation_level = 3;
        cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        cfg.friction = FrictionConfig {
            smoothing_eps: 1e-3,
            ..FrictionConfig::proportional(
                vec![0.005, 0.005, 0.005],
                ProportionalCostBasis::Notional,
            )
        };
        let (model, rep) =
            SignatureHedgingEngine::fit_and_evaluate(&batch3_8, &batch3_8, &basket3, &cfg).unwrap();
        assert_eq!(model.weights.len(), 1725);
        assert!(
            model.train_converged
                && rep.hedged_risk.is_finite()
                && (rep.hedged_risk - 3.854).abs() < 2e-3,
            "3D 8-step L=3 default ridge=1e-7 eta={eta:.0e} failed: conv={}, risk={:.6}, grad={:.3e}",
            model.train_converged,
            rep.hedged_risk,
            model.train_kkt_grad_inf_norm
        );
    }
}

#[test]
fn mlp_tail_hedges_and_simd_adjoints_match_the_one_step_gain() {
    // Both paths gain one per share. With zero liability the loss is −delta.
    let paths =
        HedgingPathBatch::from_paths(vec![0., 1.], vec![vec![vec![1.], vec![2.]]; 2], 0.).unwrap();
    let mut cfg = DeepHedgingMlpConfig::default_for_assets(
        1,
        OceRiskMeasure::QuadraticMse {
            variance_weight: 1.,
        },
        FrictionConfig::frictionless(1),
    );
    cfg.weight_decay = 0.;
    cfg.hidden_dims = vec![1];
    cfg.residual_trade_mode = false;
    let mut model = DeepHedgingMlp::new_initialized(
        1,
        &[1],
        vec![1.],
        vec![1.],
        MlpActivation::Silu,
        false,
        None,
        7,
    )
    .unwrap();
    let check = |actual: f64, expected: f64| {
        assert!(
            (actual / expected - 1.).abs() < 2e-13,
            "{actual} vs {expected}"
        );
    };
    cfg.activation = MlpActivation::Silu;
    for (bias, weight) in [(-40., 1e15), (-37., 1e15), (1e308, 1e-308), (1e-200, 1e200)] {
        model.params = vec![0., 0., 0., 0., bias, weight, 0.];
        let s = 1. / (1. + (-bias).exp());
        let hedge = bias * weight * s;
        check(model.forward_step(0., &[1.], &[0.]).unwrap()[0], hedge);
        let (loss, g) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
            &model,
            &paths,
            &[0., 0.],
            &cfg,
        )
        .unwrap();
        check(loss, -hedge);
        check(g[4], -weight * s * (1. + bias * (1. - s)));
        check(g[5], -bias * s);
    }

    cfg.activation = MlpActivation::Tanh;
    model.activation = cfg.activation;
    for (anchor, loading) in [(1e-320, 1e-3), (1. - 0.5 * f64::EPSILON, 1e15)] {
        model.spot_anchor[0] = anchor;
        model.params = vec![0., loading, 0., 0., 0., 1., 0.];
        let log_return = -anchor.ln();
        let hedge = (loading * log_return).tanh();
        check(model.forward_step(0., &[1.], &[0.]).unwrap()[0], hedge);
        let (loss, g) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
            &model,
            &paths,
            &[0., 0.],
            &cfg,
        )
        .unwrap();
        check(loss, -hedge);
        check(g[1], -log_return * (1. - hedge * hedge));
    }
}

#[test]
fn mlp_rejects_malformed_layers_and_invalid_paths_in_scalar_and_simd() {
    let model = DeepHedgingMlp::new_initialized(
        1,
        &[2],
        vec![1.],
        vec![1.],
        MlpActivation::Tanh,
        false,
        None,
        7,
    )
    .unwrap();
    let path = vec![vec![1.]; 3];
    let times = [0., 0.5, 1.];
    let _guard = SimdTapeScope::guard();
    let params = model
        .params
        .iter()
        .map(|&v| SimdTapeScope::input_splat(v))
        .collect::<Vec<_>>();
    let ds = vec![vec![0.]; 2];
    let begin = SimdTapeScope::with_active(|t| t.len());
    for corrupt in [
        DeepHedgingMlp {
            layer_dims: vec![],
            ..model.clone()
        },
        DeepHedgingMlp {
            layer_dims: vec![4, usize::MAX, 1],
            ..model.clone()
        },
        DeepHedgingMlp {
            params: vec![],
            ..model.clone()
        },
        DeepHedgingMlp {
            reference_strikes: vec![],
            ..model.clone()
        },
        DeepHedgingMlp {
            position_limits: Some(vec![f64::NAN]),
            ..model.clone()
        },
    ] {
        assert!(corrupt.forward_step(0., &[1.], &[0.]).is_err());
        assert!(
            corrupt
                .try_forward_simd8_chunk(
                    &params,
                    &times,
                    &[1.; 3],
                    &[&path; 8],
                    &[&ds; 8],
                    [0.; 8],
                    &FrictionConfig::frictionless(1)
                )
                .is_err()
        );
        assert_eq!(begin, SimdTapeScope::with_active(|t| t.len()));
    }
    assert!(
        DeepHedgingMlp::new_initialized(
            1,
            &[usize::MAX],
            vec![1.],
            vec![1.],
            MlpActivation::Tanh,
            false,
            None,
            7
        )
        .is_err()
    );
    assert!(model.predict_path_hedges(&[0., 0., 1.], &path).is_err());
    assert!(
        model
            .predict_path_hedges(&[0., 1., f64::NAN], &path)
            .is_err()
    );
    for terminal in [vec![], vec![0.], vec![f64::NAN]] {
        let mut invalid_path = path.clone();
        invalid_path[2] = terminal;
        assert!(model.predict_path_hedges(&times, &invalid_path).is_err());
        assert!(
            model
                .try_forward_simd8_chunk(
                    &params,
                    &times,
                    &[1.; 3],
                    &[&invalid_path; 8],
                    &[&ds; 8],
                    [0.; 8],
                    &FrictionConfig::frictionless(1),
                )
                .is_err()
        );
        assert_eq!(begin, SimdTapeScope::with_active(|t| t.len()));
    }
    let short = model
        .predict_path_hedges(&[0., 5e-16, 1e-15], &path)
        .unwrap();
    assert_eq!(model.predict_path_hedges(&times, &path).unwrap(), short);
}

fn single_step_ift_spec<T: Real>(g: T) -> SignatureHedgingIftSpec<T> {
    SignatureHedgingIftSpec {
        spot: T::from_f64(100.),
        vol: T::from_f64(0.2),
        rate: T::zero(),
        dividend: T::zero(),
        maturity: T::from_f64(0.5),
        strike: T::from_f64(100.),
        proportional_cost: T::zero(),
        quadratic_impact: T::zero(),
        risk_aversion: g,
        payoff_kind: IftPayoffKind::EuropeanCall,
        risk_kind: IftRiskKind::Entropic,
        cost_basis: ProportionalCostBasis::Notional,
        terminal_liquidation: false,
        smoothing_eps: 1e-3,
        payoff_smoothing_eps: 0.,
        basis: SignatureHedgingBasis::TruncatedSignature,
        truncation_level: 1,
        policy_mode: SignaturePolicyMode::TimeIndexed,
        recurrent_inertia: 0.,
        baseline_mode: IndifferenceBaselineMode::ZeroHedge,
        ridge_lambda: 1.,
        grad_tol: 1e-10,
        max_newton_iters: 80,
        svd_rel_tol: 1e-10,
        n_steps: 1,
        n_paths: 64,
        antithetic: true,
        seed: 42,
    }
}

#[test]
fn quadratic_ift_respects_constant_cash_payoffs() {
    for spot in [1e100, 1e200, 1e308] {
        let mut spec = single_step_ift_spec(Dual2::<1>::from_f64(1.0));
        spec.spot = Dual2::variable(spot, 0);
        spec.vol = Dual2::zero();
        spec.strike = Dual2::zero();
        spec.risk_kind = IftRiskKind::QuadraticMse;
        spec.n_paths = 7;
        let r = try_solve_signature_hedging_ift(&spec).unwrap();
        assert_eq!(r.hedged_risk.val, spot);
        assert_eq!(r.hedged_risk.d1, [1.0]);
        assert_eq!(r.hedged_risk.d2, [[0.0]]);
    }
}

#[test]
fn entropic_ift_recovers_the_zero_risk_aversion_limit_and_two_derivatives() {
    // At zero risk aversion and unit ridge, the hedge is the mean spot increment.
    let gbm = GbmMarketSpec::single_asset(100., 0.2, 0., 0., 0.5, 1);
    let batch = simulate_gbm_hedging_paths(&gbm, 64, true, 42).unwrap();
    let ds: Vec<_> = batch.spots.iter().map(|p| p[1][0] - p[0][0]).collect();
    let hedge = ds.iter().sum::<f64>() / 64.;
    let losses: Vec<_> = ds.iter().map(|&x| x.max(0.) - hedge * x).collect();
    let mean = losses.iter().sum::<f64>() / 64.;
    let moment = |i, j| {
        ds.iter()
            .zip(&losses)
            .map(|(x, l)| (x - hedge).powi(i) * (l - mean).powi(j))
            .sum::<f64>()
            / 64.
    };
    let hedge_d1 = moment(1, 1);
    let hedge_d2 = moment(1, 2) - 2. * hedge_d1 * moment(2, 0);
    let expected = [
        mean,
        moment(0, 2) / 2. - hedge * hedge_d1,
        moment(0, 3) / 3. - 2. * hedge_d1.powi(2) - hedge * hedge_d2,
    ];
    let dual =
        try_solve_signature_hedging_ift(&single_step_ift_spec(Dual2::<1>::variable(1e-20, 0)))
            .unwrap()
            .hedged_risk;
    let _guard = TapeScope::guard_with_hessian();
    let g = TapeScope::with_active(|t| t.input(1e-180));
    let rev = try_solve_signature_hedging_ift(&single_step_ift_spec(g))
        .unwrap()
        .hedged_risk;
    let (price, grad, hess) = TapeScope::with_active(|t| t.value_grad_and_hessian(&rev, &[g]));
    for actual in [
        [dual.val, dual.d1[0], dual.d2[0][0]],
        [price, grad[0], hess[0][0]],
    ] {
        for (a, e) in actual.into_iter().zip(expected) {
            assert!((a - e).abs() <= 1e-11 * (1. + e.abs()), "{a} vs {e}");
        }
    }
}

#[test]
fn hedging_report_rescales_extreme_cash_units_and_checks_final_values() {
    let batch = HedgingPathBatch::from_paths(vec![0., 1.], vec![vec![vec![1.]; 2]; 2], 0.).unwrap();
    let fric = FrictionConfig::frictionless(1);
    let evaluate = |pay: [f64; 2], risk, baseline| {
        evaluate_hedging_strategy(
            &batch,
            &pay,
            &vec![vec![vec![0.]]; 2],
            &fric,
            risk,
            baseline,
        )
    };
    for unit in [1e-200, 1., 1e200] {
        let risk = OceRiskMeasure::QuadraticMse {
            variance_weight: 1. / unit,
        };
        let r = evaluate([-unit, unit], risk, 0.).unwrap();
        assert_eq!(r.mean_payoff, 0.);
        assert!((r.hedged_risk / unit - 0.5).abs() < 1e-14);
        assert!((r.hedging_error_std / unit - 1.).abs() < 1e-14);
        assert!((r.hedging_error_rmse / unit - 1.25_f64.sqrt()).abs() < 1e-14);
    }
    let entropic = |g| OceRiskMeasure::Entropic { risk_aversion: g };
    let tiny = evaluate([-1., 1.], entropic(1e-200), 0.).unwrap();
    assert_eq!(tiny.hedged_risk, 5e-201); // log(cosh(g))/g
    let cvar = OceRiskMeasure::SmoothCvar {
        alpha: 0.95,
        smoothing_eta: 1e307,
    };
    let r = evaluate([0.; 2], cvar, 0.).unwrap();
    assert!((r.oce_shift_w / 1e307 - 19_f64.ln()).abs() < 1e-14);
    assert!((r.hedged_risk / cvar.zero_wealth_risk() - 1.).abs() < 1e-14);
    for risk in [
        entropic(2.),
        OceRiskMeasure::QuadraticMse {
            variance_weight: 1.,
        },
    ] {
        let r = evaluate([1e308; 2], risk, 0.).unwrap();
        assert_eq!(
            (r.hedged_risk, r.mean_payoff, r.hedging_error_std),
            (1e308, 1e308, 0.)
        );
        assert!(matches!(
            evaluate([1e308; 2], risk, -1e308),
            Err(DeepHedgingError::NonFinite(_))
        ));
    }
}

#[test]
fn hedging_variance_is_invariant_to_a_large_cash_offset() {
    let batch = HedgingPathBatch::from_paths(vec![0., 1.], vec![vec![vec![1.]; 2]; 7], 0.).unwrap();
    let x = 1e100_f64;
    for y in [x, x.next_up()] {
        let mut pay = [x; 7];
        pay[0] = y;
        let r = evaluate_hedging_strategy(
            &batch,
            &pay,
            &vec![vec![vec![0.]]; 7],
            &FrictionConfig::frictionless(1),
            OceRiskMeasure::QuadraticMse {
                variance_weight: 1.,
            },
            0.,
        )
        .unwrap();
        let sd = (y - x) * 6_f64.sqrt() / 7.;
        let risk = x + (y - x) / 7. + 0.5 * sd * sd;
        assert!((r.hedged_risk / risk - 1.).abs() < 1e-14);
        assert!((r.hedging_error_std - sd).abs() <= 1e-14 * sd);
    }
}

#[test]
fn hedging_report_preserves_tail_mass_and_position_means_near_max_cash() {
    let batch =
        HedgingPathBatch::from_paths(vec![0., 1.], vec![vec![vec![1.]; 2]; 40], 0.).unwrap();
    let mut pay = [-1e308; 40];
    pay[..2].fill(1e308);
    let r = evaluate_hedging_strategy(
        &batch,
        &pay,
        &vec![vec![vec![1e308]]; 40],
        &FrictionConfig::frictionless(1),
        OceRiskMeasure::Entropic { risk_aversion: 2. },
        1e308,
    )
    .unwrap();
    assert_eq!(r.var_95, -1e308);
    assert!((r.cvar_95 / 1e308 - 1.).abs() < 1e-14);
    assert!((r.hedging_error_std / 1e308 - 0.19_f64.sqrt()).abs() < 1e-14);
    for mean in [
        r.initial_hedge[0],
        r.mean_abs_position[0],
        r.mean_turnover_shares,
        r.mean_turnover_notional,
    ] {
        assert!((mean / 1e308 - 1.).abs() < 1e-14);
    }
    let mut hedges = vec![vec![vec![0.]]; 40];
    hedges[..20].fill(vec![vec![1e308]]);
    let mut friction = FrictionConfig::frictionless(1);
    friction.terminal_liquidation = true;
    let r = evaluate_hedging_strategy(
        &batch,
        &[0.; 40],
        &hedges,
        &friction,
        OceRiskMeasure::Entropic { risk_aversion: 1. },
        0.,
    )
    .unwrap();
    assert!((r.mean_turnover_notional / 1e308 - 1.).abs() < 1e-14);
    assert_eq!(r.mean_turnover_notional, r.mean_turnover_shares);
}

#[test]
fn finite_smoothed_hedge_payoffs_survive_large_cash_units() {
    let path = vec![vec![1e308]; 3];
    for payoff in [
        HedgingPayoff::EuropeanCall {
            strike: 1.,
            asset_index: 0,
        },
        HedgingPayoff::AsianCall {
            strike: 1.,
            asset_index: 0,
            include_initial: false,
        },
        HedgingPayoff::AsianCall {
            strike: 1.,
            asset_index: 0,
            include_initial: true,
        },
    ] {
        assert_eq!(payoff.evaluate_path(&path, 1.).unwrap(), 1e308);
    }
}

#[test]
fn bsm_and_leland_delegate_to_ql_vol_and_guard_zero_strike_put() {
    for &(s, k, r, q, v, t, is_call) in &[
        (100.0, 100.0, 0.0, 0.0, 0.2, 1e-16, true),
        (100.0, 100.0, 0.0, 0.0, 1e-16, 1.0, true),
        (100.0, 10.0, 0.0, 0.0, 0.25, 1.0, false),
        (1e300, 1e300, 0.0, 0.0, 1e-15, 1.0, false),
    ] {
        let (price, delta, gamma) =
            bsm_european_price_delta_gamma(s, k, r, q, v, t, is_call).unwrap();
        let sp = Dual2::<1>::variable(s, 0);
        let [kd, vd, td, rd, qd] = [k, v, t, r, q].map(Dual2::from_value);
        let ref_p = ql_vol::black_scholes_price(sp, kd, vd, td, rd, qd, is_call);
        assert!(
            (price - ref_p.val).abs() <= 1e-12 * ref_p.val.abs().max(1e-300),
            "price mismatch for ({s:e}, {k:e}, {v:e}, {t:e}): {price:e} vs {:e}",
            ref_p.val
        );
        assert!(
            (delta - ref_p.d1[0]).abs() <= 1e-12 * ref_p.d1[0].abs().max(1e-300),
            "delta mismatch for ({s:e}, {k:e}, {v:e}, {t:e}): {delta:e} vs {:e}",
            ref_p.d1[0]
        );
        assert!(
            (gamma - ref_p.d2[0][0]).abs() <= 1e-12 * ref_p.d2[0][0].abs().max(1e-300),
            "gamma mismatch for ({s:e}, {k:e}, {v:e}, {t:e}): {gamma:e} vs {:e}",
            ref_p.d2[0][0]
        );
    }

    assert!(matches!(
        bsm_european_price_delta_gamma(100.0, 100.0, -800.0, -800.0, 0.2, 1.0, true),
        Err(DeepHedgingError::NonFinite(_))
    ));
    // Zero-strike put with overflowing carry must short-circuit cleanly without (+inf) * 0 = NaN.
    assert_eq!(
        bsm_european_price_delta_gamma(100.0, 0.0, 0.0, -800.0, 0.2, 1.0, false).unwrap(),
        (0.0, 0.0, 0.0)
    );
    assert!(matches!(
        bsm_european_price_delta_gamma(100.0, 0.0, 0.0, -800.0, 0.2, 1.0, true),
        Err(DeepHedgingError::NonFinite(_))
    ));
    let (price, delta, gamma) =
        bsm_european_price_delta_gamma(1e300, 0., 0., 800., 0.2, 1., true).unwrap();
    let expected = 1e300 * (-400f64).exp() * (-400f64).exp();
    assert!((price / expected - 1.).abs() < 1e-14);
    assert_eq!((delta, gamma), (0., 0.));

    // Whalley-Wilmott cube overflow and underflow both stay finite via Wide cube-root scaling.
    let rep_hi =
        compute_leland_benchmark(100.0, 100.0, 0.0, 0.0, 0.2, 1.0, 10, true, 100.0, 1e-308)
            .unwrap();
    let expected_hi =
        (1.5_f64 * 100.0 * 100.0 * rep_hi.bsm_gamma * rep_hi.bsm_gamma).cbrt() * (1e308_f64).cbrt();
    assert!(
        (rep_hi.whalley_wilmott_band_half_width / expected_hi - 1.0).abs() < 1e-13,
        "{:e} vs {:e}",
        rep_hi.whalley_wilmott_band_half_width,
        expected_hi
    );

    let rep_lo =
        compute_leland_benchmark(100.0, 10.0, 0.0, 0.0, 0.25, 1.0, 10, false, 1e-100, 1e200)
            .unwrap();
    let expected_lo = (1.5_f64 * 100.0 * (rep_lo.bsm_gamma * 1e21).powi(2)).cbrt() * 1e-114;
    assert!(
        (rep_lo.whalley_wilmott_band_half_width / expected_lo - 1.0).abs() < 1e-13,
        "{:e} vs {:e}",
        rep_lo.whalley_wilmott_band_half_width,
        expected_lo
    );

    // Both zero and nonzero subnormal steps lose precision before the square root.
    for (steps, root_dt) in [
        (1_000_000_000_000_000_000, 2e-163),
        (10_000_000_000_000_000, 2e-162),
    ] {
        let rep =
            compute_leland_benchmark(100., 100., 0., 0., 0.2, 4e-308, steps, true, 2e-165, 1.)
                .unwrap();
        let expected = (8. / std::f64::consts::PI).sqrt() * 2e-165 / (0.2 * root_dt);
        assert!((rep.leland_number / expected - 1.).abs() < 1e-13);
    }
}

#[test]
fn signature_layout_time_scaling_and_stale_config_validation() {
    let risk = OceRiskMeasure::QuadraticMse {
        variance_weight: 1.0,
    };
    let batch = HedgingPathBatch::from_paths(
        vec![0.0, 0.5, 1.0],
        vec![
            vec![vec![100.0], vec![100.0], vec![105.0]],
            vec![vec![100.0], vec![100.0], vec![95.0]],
        ],
        0.0,
    )
    .unwrap();
    let mut cfg = SignatureHedgingConfig::default_for_assets(1, risk);
    cfg.policy_mode = SignaturePolicyMode::SharedWeights;
    cfg.basis = SignatureHedgingBasis::MarkovianSpotPoly { degree: 1 };
    cfg.ridge_lambda = 1.0;
    cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;

    let mut model = SignatureHedgingEngine::fit_with_payoffs(&batch, &[5.0, 0.0], &cfg).unwrap();
    model.weights = vec![0.0, 1.0, 0.0];
    let p_unit = model
        .predict_path_hedges(&batch.times, &batch.spots[0], None)
        .unwrap();
    let p_tiny = model
        .predict_path_hedges(&[0.0, 5e-16, 1e-15], &batch.spots[0], None)
        .unwrap();
    assert_eq!(p_unit, p_tiny);
    assert_eq!(p_tiny, vec![vec![0.0], vec![0.5]]);

    // Mutating policy_mode / basis / truncation_level / recurrent_inertia must return InvalidInput, never panic OOB.
    let mut stale_mode = model.clone();
    stale_mode.config.policy_mode = SignaturePolicyMode::TimeIndexed;
    stale_mode.weights.resize(4, 0.0);
    assert!(matches!(
        stale_mode.predict_path_hedges(&batch.times, &batch.spots[0], None),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    let mut stale_basis = model.clone();
    stale_basis.config.basis = SignatureHedgingBasis::TruncatedSignature;
    assert!(matches!(
        stale_basis.predict_path_hedges(&batch.times, &batch.spots[0], None),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    let mut stale_lvl = model.clone();
    stale_lvl.config.truncation_level = 99;
    assert!(matches!(
        stale_lvl.predict_path_hedges(&batch.times, &batch.spots[0], None),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    for inertia in [0.25, f64::NAN] {
        let mut bad_inertia = model.clone();
        bad_inertia.config.recurrent_inertia = inertia;
        assert!(matches!(
            bad_inertia.predict_path_hedges(&batch.times, &batch.spots[0], None),
            Err(DeepHedgingError::InvalidInput(_))
        ));
    }
    // Shared weights apply to other grids, but the fitted step count is immutable.
    let predict_short = |m: &ql_dml::SignatureHedgingModel| {
        m.predict_path_hedges(&[0., 1.], &batch.spots[0][..2], None)
    };
    predict_short(&model).unwrap();
    let mut stale = model.clone();
    stale.n_steps = 1;
    assert!(matches!(
        predict_short(&stale),
        Err(DeepHedgingError::InvalidInput(_))
    ));
    stale = model.clone();
    stale.config.include_variance_channel = true;
    assert!(matches!(
        predict_short(&stale),
        Err(DeepHedgingError::InvalidInput(_))
    ));
    assert!(matches!(
        stale.config.validate(1),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    // Requesting variance channels without variances in training paths must return InvalidInput.
    let mut var_cfg = SignatureHedgingConfig::default_for_assets(1, risk);
    var_cfg.include_variance_channel = true;
    assert!(matches!(
        SignatureHedgingEngine::fit_with_payoffs(&batch, &[5.0, 0.0], &var_cfg),
        Err(DeepHedgingError::InvalidInput(_))
    ));

    // Overflowing time span must be rejected cleanly.
    assert!(matches!(
        HedgingPathBatch::from_paths(
            vec![-1e308, 1e308],
            vec![vec![vec![1.0], vec![1.0]]; 2],
            0.0,
        ),
        Err(DeepHedgingError::NonFinite(_))
    ));
}

#[test]
fn quadratic_impact_basket_discounting_holding_gain_and_cvar_cancellation() {
    let risk = OceRiskMeasure::Entropic { risk_aversion: 0.1 };
    let fric = FrictionConfig::frictionless(1);

    // 1. Signed BasketCall cancellation.
    let basket = HedgingPayoff::BasketCall {
        strike: 1.0,
        weights: vec![1.0, 1.0, -1.0],
    };
    assert_eq!(
        basket.evaluate_path(&[vec![1e18, 4.0, 1e18]], 0.0).unwrap(),
        3.0
    );

    // 2. Small-carry discounting cancellation.
    let batch_carry =
        HedgingPathBatch::from_paths(vec![0.0, 0.5, 1.0], vec![vec![vec![1e18]; 3]; 2], 1e-17)
            .unwrap();
    let rep_carry = evaluate_hedging_strategy(
        &batch_carry,
        &[0.0, 0.0],
        &vec![vec![vec![1.0]; 2]; 2],
        &fric,
        risk,
        0.0,
    )
    .unwrap();
    let expected_carry = 1e18 * (-1e-17_f64).exp_m1();
    assert!(
        (rep_carry.mean_trading_gains - expected_carry).abs() <= 1e-13 * expected_carry.abs(),
        "{} vs {expected_carry}",
        rep_carry.mean_trading_gains
    );

    // 3. Multi-step holding gain cancellation.
    let batch_hold = HedgingPathBatch::from_paths(
        vec![0.0, 1.0, 2.0],
        vec![vec![vec![10.0], vec![1e18], vec![20.0]]; 2],
        0.0,
    )
    .unwrap();
    let rep_hold = evaluate_hedging_strategy(
        &batch_hold,
        &[0.0; 2],
        &vec![vec![vec![1.0]; 2]; 2],
        &fric,
        risk,
        0.0,
    )
    .unwrap();
    assert_eq!(rep_hold.mean_trading_gains, 10.0);

    // 4. Round-trip hedged P&L cancellation (gain == payoff == 1e18, prop cost ~ 0.5).
    let batch_rt =
        HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![1e18], vec![2e18]]; 2], 0.0)
            .unwrap();
    let prop = FrictionConfig::proportional(vec![0.25], ProportionalCostBasis::PerShare);
    let rep_rt = evaluate_hedging_strategy(
        &batch_rt,
        &[1e18; 2],
        &vec![vec![vec![1.0]]; 2],
        &prop,
        risk,
        0.0,
    )
    .unwrap();
    assert!(
        (rep_rt.indifference_price - rep_rt.mean_total_transaction_cost).abs() <= 1e-14,
        "{} vs {}",
        rep_rt.indifference_price,
        rep_rt.mean_total_transaction_cost
    );

    // 5. Quadratic impact near-null spread across report, convex solver, and SIMD8 MLP tape.
    let mut quad_fric = FrictionConfig::frictionless(2);
    quad_fric.quadratic_impact = vec![vec![1.0, -1.0], vec![-1.0, 1.0]];
    let batch2 =
        HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![1.0, 1.0]; 2]; 2], 0.0)
            .unwrap();
    for a in [1e8, 1e9, 1e12, 1e14, 1e15, 3.456e15] {
        let rep = evaluate_hedging_strategy(
            &batch2,
            &[0.0, 0.0],
            &vec![vec![vec![a, a + 1.0]]; 2],
            &quad_fric,
            risk,
            0.0,
        )
        .unwrap();
        assert!(
            (rep.mean_quadratic_cost - 0.5).abs() < 1e-14,
            "a={a:e}: got {}",
            rep.mean_quadratic_cost
        );
    }

    let mut mlp = DeepHedgingMlp::new_initialized(
        2,
        &[1],
        vec![1.0, 1.0],
        vec![1.0, 1.0],
        MlpActivation::Tanh,
        false,
        None,
        7,
    )
    .unwrap();
    // Layer dims [7, 1, 2] => 12 params; zero weights and output biases [1e14, 1e14 + 1].
    mlp.params.fill(0.0);
    let p_len = mlp.params.len();
    mlp.params[p_len - 2] = 1e14;
    mlp.params[p_len - 1] = 1e14 + 1.0;
    let mut mlp_cfg = DeepHedgingMlpConfig::default_for_assets(
        2,
        OceRiskMeasure::QuadraticMse {
            variance_weight: 1.0,
        },
        quad_fric,
    );
    mlp_cfg.hidden_dims = vec![1];
    mlp_cfg.residual_trade_mode = false;
    mlp_cfg.weight_decay = 0.0;
    let (mlp_obj, mlp_grad) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
        &mlp,
        &batch2,
        &[0.0, 0.0],
        &mlp_cfg,
    )
    .unwrap();
    assert!((mlp_obj - 0.5).abs() < 1e-14, "mlp_obj={mlp_obj}");
    assert!(
        (mlp_grad[p_len - 2] - (-1.0)).abs() < 1e-14 && (mlp_grad[p_len - 1] - 1.0).abs() < 1e-14,
        "mlp_grad={:?}",
        &mlp_grad[p_len - 2..]
    );

    // 6. Empirical CVaR95 tail cancellation.
    for (n, v) in [(20usize, 1e18_f64), (100, 1e20), (200, 1e20)] {
        let s =
            HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![1.0], vec![1.0]]; n], 0.0)
                .unwrap();
        let mut pay = vec![-v; n];
        pay[..n / 20].fill(1.0);
        let rep = evaluate_hedging_strategy(&s, &pay, &vec![vec![vec![0.0]]; n], &fric, risk, 0.0)
            .unwrap();
        let m = n as f64;
        let q = 1.0 - 0.95;
        let expected = (m / 20.0 - v * m.mul_add(q, -m / 20.0)) / (m * q);
        assert!(
            (rep.cvar_95 - expected).abs() <= 1e-13 * expected.abs(),
            "n={n}: got {:.17e} vs expected {:.17e}",
            rep.cvar_95,
            expected
        );
    }
}

#[test]
fn smooth_cvar_centered_large_eta_scalar_and_ift_accuracy() {
    let batch =
        HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![1.0], vec![1.0]]; 2], 0.0)
            .unwrap();
    let fric = FrictionConfig::frictionless(1);
    let zeros = vec![vec![vec![0.0]]; 2];

    for alpha in [0.5, 0.95, 0.999] {
        for eta in [0.1, 1e3, 1e5, 1e10, 1e20, 1e250] {
            let cv = OceRiskMeasure::SmoothCvar {
                alpha,
                smoothing_eta: eta,
            };
            // Constant cash payoff [4, 4] must yield indifference_price == 4.0 at all eta.
            let r_const = evaluate_hedging_strategy(
                &batch,
                &[4.0, 4.0],
                &zeros,
                &fric,
                cv,
                cv.zero_wealth_risk(),
            )
            .unwrap();
            assert!(
                (r_const.indifference_price - 4.0).abs() <= 1e-14,
                "alpha={alpha} eta={eta:e}: got {:.17e}",
                r_const.indifference_price
            );

            // Zero-mean [-1, 1]: asymptotic excess risk is alpha / (2 * eta).
            let r_sym = evaluate_hedging_strategy(
                &batch,
                &[-1.0, 1.0],
                &zeros,
                &fric,
                cv,
                cv.zero_wealth_risk(),
            )
            .unwrap();
            if eta >= 1e10 {
                let asymp = alpha / (2.0 * eta);
                assert!(
                    (r_sym.indifference_price / asymp - 1.0).abs() < 1e-13,
                    "alpha={alpha} eta={eta:e}: got {:.17e} vs {asymp:.17e}",
                    r_sym.indifference_price
                );
            } else {
                assert!(r_sym.indifference_price > 0.0 && r_sym.indifference_price < 1.0);
            }

            // Shifted [1, 7]: mean 4.0 + variance 9.0 * alpha / (2 * eta).
            let r_shift = evaluate_hedging_strategy(
                &batch,
                &[1.0, 7.0],
                &zeros,
                &fric,
                cv,
                cv.zero_wealth_risk(),
            )
            .unwrap();
            if eta == 1e10 {
                let expected = 4.0 + 9.0 * alpha / (2.0 * eta);
                assert!(
                    (r_shift.indifference_price - expected).abs() <= 1e-14 * expected,
                    "alpha={alpha} eta={eta:e}: got {:.17e} vs {expected:.17e}",
                    r_shift.indifference_price
                );
                assert!(
                    ((r_shift.indifference_price - 4.0) / (9.0 * alpha / (2.0 * eta)) - 1.0).abs()
                        < 1e-5
                );
            } else if eta >= 1e20 {
                assert_eq!(r_shift.indifference_price, 4.0);
            }
        }
    }

    // Reparameterized SmoothCvar IFT across large eta for constant cash and non-constant payoffs.
    for alpha in [0.5, 0.95] {
        for eta in [0.1, 1e10, 1e16, 1e20, 1e250] {
            let mut spec = single_step_ift_spec(Dual2::<1>::from_value(1.0));
            spec.vol = Dual2::zero();
            spec.ridge_lambda = 1e-10;
            spec.svd_rel_tol = 1e-18;
            spec.spot = Dual2::variable(4.0, 0);
            spec.strike = Dual2::zero();
            spec.risk_kind = IftRiskKind::SmoothCvar {
                alpha,
                smoothing_eta: eta,
            };
            let rep = try_solve_signature_hedging_ift(&spec).unwrap();
            assert!(
                (rep.indifference_price.val - 4.0).abs() <= 1e-14
                    && (rep.indifference_price.d1[0] - 1.0).abs() <= 1e-14
                    && rep.indifference_price.d2[0][0].abs() <= 1e-14,
                "alpha={alpha} eta={eta:e}: got {:?}",
                rep.indifference_price
            );
        }
    }

    // Non-constant payoff SmoothCvar IFT at large eta: Dual2 vs TapeVar2 vs central FD.
    for baseline_mode in [
        IndifferenceBaselineMode::ZeroHedge,
        IndifferenceBaselineMode::OptimalTrading,
    ] {
        for eta in [1e10, 1e20] {
            let build_spec = |spot: Dual2<1>| {
                let mut spec = single_step_ift_spec(Dual2::<1>::from_value(1.0));
                spec.spot = spot;
                spec.payoff_smoothing_eps = 0.25;
                spec.baseline_mode = baseline_mode;
                spec.risk_kind = IftRiskKind::SmoothCvar {
                    alpha: 0.95,
                    smoothing_eta: eta,
                };
                spec
            };
            let rd2 =
                try_solve_signature_hedging_ift(&build_spec(Dual2::variable(100.0, 0))).unwrap();
            let h = 1e-2;
            let p0 = try_solve_signature_hedging_ift(&build_spec(Dual2::from_value(100.0)))
                .unwrap()
                .indifference_price
                .val;
            let pp = try_solve_signature_hedging_ift(&build_spec(Dual2::from_value(100.0 + h)))
                .unwrap()
                .indifference_price
                .val;
            let pm = try_solve_signature_hedging_ift(&build_spec(Dual2::from_value(100.0 - h)))
                .unwrap()
                .indifference_price
                .val;
            let fd1 = (pp - pm) / (2.0 * h);
            let fd2 = (pp - 2.0 * p0 + pm) / (h * h);
            assert!(
                (rd2.indifference_price.d1[0] - fd1).abs() <= 1e-5 * (1.0 + fd1.abs()),
                "{baseline_mode:?} eta={eta:e} d1: {} vs {fd1}",
                rd2.indifference_price.d1[0]
            );
            assert!(
                (rd2.indifference_price.d2[0][0] - fd2).abs() <= 1e-3 * (1.0 + fd2.abs()),
                "{baseline_mode:?} eta={eta:e} d2: {} vs {fd2}",
                rd2.indifference_price.d2[0][0]
            );

            let _guard = TapeScope::guard_with_hessian();
            let s_var = TapeScope::with_active(|t| t.input(100.0));
            let mut spec_tv = single_step_ift_spec(TapeVar::from_f64(1.0));
            spec_tv.spot = s_var;
            spec_tv.payoff_smoothing_eps = 0.25;
            spec_tv.baseline_mode = baseline_mode;
            spec_tv.risk_kind = IftRiskKind::SmoothCvar {
                alpha: 0.95,
                smoothing_eta: eta,
            };
            let rep_tv = try_solve_signature_hedging_ift(&spec_tv).unwrap();
            let (tv_val, tv_g, tv_h) = TapeScope::with_active(|t| {
                t.value_grad_and_hessian(&rep_tv.indifference_price, &[s_var])
            });
            assert!((tv_val - rd2.indifference_price.val).abs() <= 1e-12 * (1.0 + tv_val.abs()));
            assert!(
                (tv_g[0] - rd2.indifference_price.d1[0]).abs() <= 1e-10 * (1.0 + tv_g[0].abs())
            );
            assert!(
                (tv_h[0][0] - rd2.indifference_price.d2[0][0]).abs()
                    <= 1e-9 * (1.0 + tv_h[0][0].abs())
            );
        }
    }
}

#[test]
fn fourth_order_fixed_pass_ift_signature_and_dbdp() {
    type D = Dual2<1>;
    type J = Jet1<Jet1<D>>;

    // 1. Signature hedging IFT 3rd and 4th derivatives vs exact rational formula.
    let g = 0.01;
    let jj = J::variable(Jet1::<D>::variable(D::variable(g, 0)));
    let mut spec = single_step_ift_spec(jj);
    spec.risk_kind = IftRiskKind::QuadraticMse;
    let rep = try_solve_signature_hedging_ift(&spec).unwrap();
    let batch = simulate_gbm_hedging_paths(
        &GbmMarketSpec::single_asset(100.0, 0.2, 0.0, 0.0, 0.5, 1),
        64,
        true,
        42,
    )
    .unwrap();
    let ds: Vec<f64> = batch.spots.iter().map(|p| p[1][0] - p[0][0]).collect();
    let mean = ds.iter().sum::<f64>() / 64.0;
    let var = ds.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 64.0;
    let cov = ds.iter().map(|&x| (x - mean) * x.max(0.0)).sum::<f64>() / 64.0;
    let exact = (jj * cov + mean) / (jj * var + 1.0);
    assert!(
        (rep.initial_hedge.dv.dv.d1[0] - exact.dv.dv.d1[0]).abs()
            <= 1e-11 * exact.dv.dv.d1[0].abs(),
        "3rd deriv mismatch: {} vs {}",
        rep.initial_hedge.dv.dv.d1[0],
        exact.dv.dv.d1[0]
    );
    assert!(
        (rep.initial_hedge.dv.dv.d2[0][0] - exact.dv.dv.d2[0][0]).abs()
            <= 1e-11 * exact.dv.dv.d2[0][0].abs(),
        "4th deriv mismatch: {} vs {}",
        rep.initial_hedge.dv.dv.d2[0][0],
        exact.dv.dv.d2[0][0]
    );

    // 2. DBDP stepwise IFT 3rd and 4th derivatives wrt borrowing rate vs central FD of Dual2.
    fn make_dbdp<T: Real>(r_b: T) -> NonlinearFbsdeIftSpec<T> {
        NonlinearFbsdeIftSpec {
            spots: vec![T::from_f64(100.0)],
            drifts: vec![T::from_f64(0.02)],
            dividends: vec![T::zero()],
            vols: vec![T::from_f64(0.20)],
            corr: vec![vec![T::one()]],
            maturity: T::from_f64(0.5),
            driver: FbsdeDriverReal::Bergman {
                lending_rate: T::from_f64(0.02),
                borrowing_rate: r_b,
                ref_rate: T::from_f64(0.02),
                smoothing_eps: 0.25,
            },
            terminal_payoff: FbsdePayoffKind::EuropeanCall {
                strike: 100.0,
                asset_index: 0,
            },
            obstacle: FbsdeObstacleSpec::Unreflected,
            basis: FbsdeBasisKind::HermitePolynomial { degree: 1 },
            n_steps: 2,
            n_paths: 32,
            ridge_lambda: 1e-3,
            newton_tol: 1e-12,
            max_newton_iters: 30,
            svd_rel_tol: 1e-12,
            payoff_smoothing_eps: 0.5,
            obstacle_smoothing_eps: 0.0,
            antithetic: true,
            seed: 42,
        }
    }
    let rb0 = 0.065;
    let rb_j = J::variable(Jet1::<D>::variable(D::variable(rb0, 0)));
    let dbdp_j = try_solve_dbdp_ift(&make_dbdp(rb_j)).unwrap();
    let h = 1e-3;
    let d2_0 = try_solve_dbdp_ift(&make_dbdp(D::variable(rb0, 0)))
        .unwrap()
        .y0
        .d2[0][0];
    let d2_p = try_solve_dbdp_ift(&make_dbdp(D::variable(rb0 + h, 0)))
        .unwrap()
        .y0
        .d2[0][0];
    let d2_m = try_solve_dbdp_ift(&make_dbdp(D::variable(rb0 - h, 0)))
        .unwrap()
        .y0
        .d2[0][0];
    let fd3 = (d2_p - d2_m) / (2.0 * h);
    let fd4 = (d2_p - 2.0 * d2_0 + d2_m) / (h * h);
    let jet3 = dbdp_j.y0.dv.dv.d1[0];
    let jet4 = dbdp_j.y0.dv.dv.d2[0][0];
    assert!(
        (jet3 - fd3).abs() <= 1e-4 * (1.0 + fd3.abs()),
        "DBDP 3rd deriv mismatch: {jet3:e} vs {fd3:e}"
    );
    assert!(
        (jet4 - fd4).abs() <= 1e-2 * (1.0 + fd4.abs()),
        "DBDP 4th deriv mismatch: {jet4:e} vs {fd4:e}"
    );
}

#[test]
fn smooth_cvar_tracks_the_active_tail_across_remote_cash_outliers() {
    let batch =
        HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![1.0], vec![2.0]]; 4], 0.0)
            .unwrap();
    let friction = FrictionConfig::frictionless(1);
    let risk = OceRiskMeasure::SmoothCvar {
        alpha: 0.625,
        smoothing_eta: 0.1,
    };
    // At w=2 the opposing logits cancel, leaving 1 + 1/2 exceedances.
    let risk_at_two =
        2.0 + (1.0 + 0.1 * (std::f64::consts::LN_2 + 2.0 * (-10_f64).exp().ln_1p())) / 1.5;
    let hedges = vec![vec![vec![0.0]]; 4];
    for remote in [-1e20, -1e300, -1e8] {
        let losses = [remote, 1.0, 2.0, 3.0];
        let report = evaluate_hedging_strategy(
            &batch,
            &losses,
            &hedges,
            &friction,
            risk,
            risk.zero_wealth_risk(),
        )
        .unwrap();
        assert!((report.oce_shift_w - 2.0).abs() < 1e-13, "{report:?}");
        assert!((report.hedged_risk - risk_at_two).abs() < 1e-13);
        assert!(
            (report.indifference_price - (risk_at_two - risk.zero_wealth_risk())).abs() < 1e-13
        );
        // The stock earns one per share on every path. Cash invariance
        // makes the regularized objective rho(L) - delta + delta^2/2.
        let mut cfg = SignatureHedgingConfig::default_for_assets(1, risk);
        cfg.baseline_mode = IndifferenceBaselineMode::ZeroHedge;
        cfg.ridge_lambda = 1.;
        for threshold in [0, 1024] {
            cfg.lbfgs_dim_threshold = threshold;
            let fit = SignatureHedgingEngine::fit_with_payoffs(&batch, &losses, &cfg).unwrap();
            assert!(fit.train_converged && fit.train_kkt_grad_inf_norm < 1e-10);
            assert!((fit.weights[0] - 1.).abs() < 1e-10);
            assert!((fit.oce_shift_w - 1.).abs() < 1e-10);
        }
    }
    let median = OceRiskMeasure::SmoothCvar {
        alpha: 0.5,
        smoothing_eta: 1.0,
    };
    // The top atom contributes one, the other three must each contribute 1/3.
    let report =
        evaluate_hedging_strategy(&batch, &[0., 0., 0., 1e20], &hedges, &friction, median, 0.)
            .unwrap();
    assert!(
        (report.oce_shift_w - std::f64::consts::LN_2).abs() < 1e-13,
        "{report:?}"
    );
    // At an integer tail count, three identical low atoms balance the
    // high atom when 3*exp(-w) = exp(w-2000), to binary64 precision.
    for (alpha, losses, sign) in [
        (0.75, [0., 0., 0., 2000.], 1.),
        (0.25, [0., 2000., 2000., 2000.], -1.),
    ] {
        let risk = OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta: 1.,
        };
        let r = evaluate_hedging_strategy(&batch, &losses, &hedges, &friction, risk, 0.).unwrap();
        let expected = 1000. + sign * 0.5 * 3_f64.ln();
        assert!((r.oce_shift_w - expected).abs() < 2e-13);
    }
}

#[test]
fn mlp_smooth_cvar_fixed_shift_retains_the_tail_value_and_gradient() {
    let batch =
        HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![1.0], vec![2.0]]; 4], 0.0)
            .unwrap();
    let risk = OceRiskMeasure::SmoothCvar {
        alpha: 0.625,
        smoothing_eta: 0.1,
    };
    let mut cfg =
        DeepHedgingMlpConfig::default_for_assets(1, risk, FrictionConfig::frictionless(1));
    cfg.weight_decay = 0.;
    let mut model = DeepHedgingMlp::new_initialized(
        1,
        &[1],
        vec![1.],
        vec![1.],
        MlpActivation::Tanh,
        false,
        None,
        7,
    )
    .unwrap();
    model.params.fill(0.);
    model.oce_shift_w = 2.;
    let (obj, g) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
        &model,
        &batch,
        &[-1e20, 1., 2., 3.],
        &cfg,
    )
    .unwrap();
    let expected =
        2.0 + (1.0 + 0.1 * (std::f64::consts::LN_2 + 2.0 * (-10_f64).exp().ln_1p())) / 1.5;
    assert!(
        (obj - expected).abs() < 1e-13,
        "obj={obj}, expected={expected}"
    );
    assert!((g[model.param_count() - 1] + 1.).abs() < 1e-13);
    assert!(g[model.param_count()].abs() < 1e-13);
    // At a supplied shift exactly equal to every loss, all logits are zero.
    // The total weight is 0.5/(1-alpha), even if w+eta rounds back to w.
    model.oce_shift_w = 1e20;
    let (_, g) = DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
        &model, &batch, &[1e20; 4], &cfg,
    )
    .unwrap();
    assert!((g[model.param_count() - 1] + 4. / 3.).abs() < 1e-13);
    assert!((g[model.param_count()] + 1. / 3.).abs() < 1e-13);
}

#[test]
fn mlp_rejects_nonfinite_smooth_cvar_shifts() {
    let batch =
        HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![1.0]; 2]; 2], 0.0).unwrap();
    let risk = OceRiskMeasure::SmoothCvar {
        alpha: 0.625,
        smoothing_eta: 0.1,
    };
    let cfg = DeepHedgingMlpConfig::default_for_assets(1, risk, FrictionConfig::frictionless(1));
    let mut model = DeepHedgingMlp::new_initialized(
        1,
        &[1],
        vec![1.],
        vec![1.],
        MlpActivation::Tanh,
        false,
        None,
        7,
    )
    .unwrap();
    for shift in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        model.oce_shift_w = shift;
        assert!(matches!(
            DeepHedgingMlpEngine::evaluate_objective_and_gradient_simd8(
                &model, &batch, &[0.; 2], &cfg
            ),
            Err(DeepHedgingError::NonFinite(_))
        ));
    }
    // Finite inputs can still produce an unrepresentable initial shift.
    let mut cfg = cfg;
    cfg.risk_measure = OceRiskMeasure::SmoothCvar {
        alpha: 0.01,
        smoothing_eta: 1e308,
    };
    assert!(cfg.risk_measure.zero_wealth_risk().is_finite());
    assert!(matches!(
        DeepHedgingMlpEngine::train_with_payoffs(&batch, &[0.; 2], &cfg),
        Err(DeepHedgingError::NonFinite(_))
    ));
}

#[test]
fn embedded_bsm_benchmark_uses_the_same_large_eta_trading_baseline() {
    let batch =
        HedgingPathBatch::from_paths(vec![0.0, 1.0], vec![vec![vec![100.0], vec![101.0]]; 2], 0.0)
            .unwrap();
    let risk = OceRiskMeasure::SmoothCvar {
        alpha: 0.95,
        smoothing_eta: 1e20,
    };
    let mut cfg =
        DeepHedgingMlpConfig::default_for_assets(1, risk, FrictionConfig::frictionless(1));
    cfg.baseline_mode = IndifferenceBaselineMode::OptimalTrading;
    cfg.hidden_dims = vec![1];
    cfg.optimizer = DeepHedgingOptimizer::Adam {
        learning_rate: 0.05,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        epochs: 2,
        grad_clip: 10.,
    };
    let pay = HedgingPayoff::EuropeanCall {
        strike: 100.,
        asset_index: 0,
    };
    let report = DeepHedgingMlpEngine::train_and_evaluate_with_bsm_benchmark(
        &batch, &batch, &pay, 0.2, &cfg,
    )
    .unwrap();
    let model = report.evaluation;
    let bench = report.bsm_delta_benchmark.unwrap();
    // Both P&Ls are deterministic, so the common baseline drops out.
    let gap = model.indifference_price - bench.indifference_price;
    let expected = bench.unfunded_pnl[0] - model.unfunded_pnl[0];
    assert!(
        (gap - expected).abs() < 1e-13,
        "got {gap}, expected {expected}"
    );
}
