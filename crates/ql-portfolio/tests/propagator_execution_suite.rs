mod common;

use ql_ad::Real;
use ql_portfolio::{
    ClosedFormMultiAssetOwSpec, GlftSpectralSpec, MultiAssetPropagatorSpec,
    OrnsteinUhlenbeckAlphaSpec, PropagatorExecutionError, PropagatorKernelSpec,
    TerminalExecutionTarget, build_nystrom_propagator_blocks, solve_closed_form_multi_asset_ow,
    solve_glft_spectral_market_making, solve_multi_asset_propagator_execution,
    verify_no_price_manipulation_spd,
};

fn zero_matrix<T: Real>(d: usize) -> Vec<Vec<T>> {
    vec![vec![T::zero(); d]; d]
}

fn diag_matrix<T: Real>(diag: &[T]) -> Vec<Vec<T>> {
    let d = diag.len();
    let mut m = zero_matrix(d);
    for (i, &v) in diag.iter().enumerate() {
        m[i][i] = v;
    }
    m
}

// ============================================================================
// 1. Power-Law Volterra Propagator: U-Shape, Exact Liquidation, Cross-Hedging
// ============================================================================

#[test]
fn power_law_propagator_u_shaped_profile_exact_liquidation_and_cross_hedging() {
    for gamma in [0.4_f64, 0.6_f64] {
        let n = 40usize;
        let horizon = 1.0_f64;
        let dt = horizon / n as f64;
        let cross_spd = vec![vec![0.08, 0.035], vec![0.035, 0.06]];
        // Heterogeneous temporary slippage (asset 1 more liquid than asset 0) induces genuine
        // dynamic cross-asset round-trip hedging when off-diagonal cross-impact C_{12} != 0.
        let temp = vec![vec![0.004, 0.0], vec![0.0, 0.0005]];
        let cov = vec![vec![0.04, 0.01], vec![0.01, 0.03]];

        // Case A: Single-asset / symmetric liquidation X_0 = [100, 0] with C_{12} != 0.
        let x0 = vec![100.0, 0.0];
        let spec = MultiAssetPropagatorSpec {
            initial_inventory: x0.clone(),
            horizon,
            num_steps: n,
            kernel: PropagatorKernelSpec::PowerLawFactorized {
                cross_impact_spd: cross_spd.clone(),
                gamma,
            },
            temporary_impact: temp.clone(),
            risk_aversion_phi: 0.0,
            covariance: cov.clone(),
            terminal_target: TerminalExecutionTarget::ExactFullLiquidation,
            alpha_signal: None,
        };

        let report = solve_multi_asset_propagator_execution(&spec)
            .expect("SPD power-law cross-impact propagator should solve");

        // 1a. Exact full liquidation sum_k u_k * dt == X_0 to < 1e-12 for every asset.
        for (asset, &target_x0) in x0.iter().enumerate() {
            let liquidated: f64 = report.trading_rates.iter().map(|uk| uk[asset] * dt).sum();
            assert!(
                (liquidated - target_x0).abs() < 1e-12,
                "gamma={gamma}, asset={asset}: liquidated={liquidated}, target={target_x0}"
            );
            assert!(
                report.inventory_trajectory[n][asset].abs() < 1e-12,
                "gamma={gamma}, asset={asset}: terminal inventory={}",
                report.inventory_trajectory[n][asset]
            );
        }

        // 1b. U-shaped execution profile in asset 0: boundary rates strictly exceed interior midpoint,
        // and time-reversal symmetry u_k == u_{N - 1 - k} holds when phi = 0 and alpha = 0.
        let u0_start = report.trading_rates[0][0];
        let u0_mid = report.trading_rates[n / 2][0];
        let u0_end = report.trading_rates[n - 1][0];
        assert!(
            u0_start > 1.35 * u0_mid && u0_end > 1.35 * u0_mid,
            "gamma={gamma}: expected U-shaped profile, got start={u0_start}, mid={u0_mid}, end={u0_end}"
        );
        for k in 0..n {
            assert!(
                report.trading_rates[k][0] > 0.0,
                "gamma={gamma}: asset 0 rate at k={k} should be positive, got {}",
                report.trading_rates[k][0]
            );
            assert!(
                (report.trading_rates[k][0] - report.trading_rates[n - 1 - k][0]).abs() < 1e-11,
                "gamma={gamma}: symmetric U-shape violated at k={k}"
            );
        }

        // 1c. Non-zero cross-asset round-trip hedging flow in asset 1 (X_{0,1} = 0) when C_{12} != 0,
        // strictly lowering total impact cost compared with trading asset 0 alone!
        let max_hedge_rate = report
            .trading_rates
            .iter()
            .map(|uk| uk[1].abs())
            .fold(0.0_f64, f64::max);
        let max_hedge_inventory = report
            .inventory_trajectory
            .iter()
            .map(|xk| xk[1].abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_hedge_rate > 0.5 && max_hedge_inventory > 0.01,
            "gamma={gamma}: expected non-trivial cross-asset hedging in asset 1, got max_rate={max_hedge_rate}, max_inv={max_hedge_inventory}"
        );

        // Compare against restricted 1D execution in asset 0 alone (same C_{00} and temp_{00}).
        let spec_1d = MultiAssetPropagatorSpec {
            initial_inventory: vec![100.0],
            horizon,
            num_steps: n,
            kernel: PropagatorKernelSpec::PowerLawFactorized {
                cross_impact_spd: vec![vec![cross_spd[0][0]]],
                gamma,
            },
            temporary_impact: vec![vec![temp[0][0]]],
            risk_aversion_phi: 0.0,
            covariance: vec![vec![cov[0][0]]],
            terminal_target: TerminalExecutionTarget::ExactFullLiquidation,
            alpha_signal: None,
        };
        let report_1d = solve_multi_asset_propagator_execution(&spec_1d).unwrap();
        assert!(
            report.total_objective_cost < report_1d.total_objective_cost - 1e-4,
            "gamma={gamma}: cross-hedging must strictly reduce execution cost ({} vs {})",
            report.total_objective_cost,
            report_1d.total_objective_cost
        );
    }
}

#[test]
fn regularized_power_law_and_multi_exponential_nystrom_consistency() {
    let c_mat = vec![vec![0.05, 0.015], vec![0.015, 0.04]];
    let horizon = 1.0;
    let n = 32usize;
    let gamma = 0.5;

    // RegularizedPowerLaw converges to PowerLawFactorized as shift_delta -> 0+.
    let blocks_singular = build_nystrom_propagator_blocks(
        &PropagatorKernelSpec::PowerLawFactorized {
            cross_impact_spd: c_mat.clone(),
            gamma,
        },
        horizon,
        n,
    )
    .unwrap();

    let mut prev_err = f64::INFINITY;
    for delta in [1e-3, 1e-5, 1e-7] {
        let blocks_reg = build_nystrom_propagator_blocks(
            &PropagatorKernelSpec::RegularizedPowerLaw {
                cross_impact_spd: c_mat.clone(),
                gamma,
                shift_delta: delta,
            },
            horizon,
            n,
        )
        .unwrap();
        let err = blocks_singular
            .iter()
            .zip(&blocks_reg)
            .flat_map(|(a, b)| a.iter().flatten().zip(b.iter().flatten()))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < prev_err, "expected monotone convergence in delta");
        prev_err = err;
    }
    assert!(
        prev_err < 2e-4,
        "expected tight convergence at delta=1e-7, got {prev_err}"
    );

    // RegularizedPowerLaw also handles removable-singularity exponents gamma = 1.0 and gamma = 2.0 smoothly.
    for g_special in [1.0 - 1e-7, 1.0, 1.0 + 1e-7, 2.0 - 1e-7, 2.0, 2.0 + 1e-7] {
        let min_eig = verify_no_price_manipulation_spd(
            &PropagatorKernelSpec::RegularizedPowerLaw {
                cross_impact_spd: c_mat.clone(),
                gamma: g_special,
                shift_delta: 0.05,
            },
            &zero_matrix(2),
            horizon,
            16,
        )
        .expect("regularized power law at gamma=1,2 should be SPD");
        assert!(min_eig > 0.0);
    }

    // MultiExponentialSum matches exact linear superposition of single ExponentialMatrix blocks.
    let c1 = vec![vec![0.04, 0.01], vec![0.01, 0.03]];
    let c2 = vec![vec![0.02, -0.005], vec![-0.005, 0.025]];
    let b1 = 0.8;
    let b2 = 3.5;
    let blk_sum = build_nystrom_propagator_blocks(
        &PropagatorKernelSpec::MultiExponentialSum {
            modes: vec![(c1.clone(), b1), (c2.clone(), b2)],
        },
        horizon,
        n,
    )
    .unwrap();
    let blk_1 = build_nystrom_propagator_blocks(
        &PropagatorKernelSpec::ExponentialMatrix {
            cross_impact: c1,
            resilience_rate: b1,
        },
        horizon,
        n,
    )
    .unwrap();
    let blk_2 = build_nystrom_propagator_blocks(
        &PropagatorKernelSpec::ExponentialMatrix {
            cross_impact: c2,
            resilience_rate: b2,
        },
        horizon,
        n,
    )
    .unwrap();
    for m in 0..n {
        for r in 0..2 {
            for c in 0..2 {
                let diff = (blk_sum[m][r][c] - (blk_1[m][r][c] + blk_2[m][r][c])).abs();
                assert!(diff < 1e-15, "mismatch at lag {m}: {diff}");
            }
        }
    }
}

// ============================================================================
// 2. Huberman-Stanzl / Gatheral No-Price-Manipulation Gate
// ============================================================================

#[test]
fn huberman_stanzl_gate_rejects_manipulable_cross_impact_kernels() {
    // Symmetric indefinite cross-impact: eigenvalues of [[0.04, 0.09], [0.09, 0.04]] are 0.13 and -0.05 < 0.
    let indefinite_c = vec![vec![0.04, 0.09], vec![0.09, 0.04]];
    let zero_temp = zero_matrix::<f64>(2);

    let err_gate = verify_no_price_manipulation_spd(
        &PropagatorKernelSpec::PowerLawFactorized {
            cross_impact_spd: indefinite_c.clone(),
            gamma: 0.5,
        },
        &zero_temp,
        1.0,
        24,
    )
    .expect_err("indefinite cross-impact kernel must fail Huberman-Stanzl SPD check");

    match err_gate {
        PropagatorExecutionError::PriceManipulationAdmissible {
            min_symmetric_eigenvalue,
        } => {
            assert!(
                min_symmetric_eigenvalue < 0.0,
                "expected negative eigenvalue, got {min_symmetric_eigenvalue}"
            );
        }
        other => panic!("unexpected error variant: {other:?}"),
    }

    // Strongly asymmetric cross-impact with positive diagonal [[0.03, 0.12], [0.0, 0.03]]:
    // symmetric part [[0.03, 0.06], [0.06, 0.03]] has negative eigenvalue -0.03 -> quasi-arbitrage!
    let asym_manipulable = vec![vec![0.03, 0.12], vec![0.0, 0.03]];
    let spec_bad = MultiAssetPropagatorSpec {
        initial_inventory: vec![50.0, 50.0],
        horizon: 1.0,
        num_steps: 20,
        kernel: PropagatorKernelSpec::ExponentialMatrix {
            cross_impact: asym_manipulable,
            resilience_rate: 1.5,
        },
        temporary_impact: zero_temp,
        risk_aversion_phi: 0.0,
        covariance: diag_matrix(&[0.04, 0.04]),
        terminal_target: TerminalExecutionTarget::ExactFullLiquidation,
        alpha_signal: None,
    };

    let err_solver = solve_multi_asset_propagator_execution(&spec_bad)
        .expect_err("solver must reject price-manipulable asymmetric cross-impact");
    assert!(matches!(
        err_solver,
        PropagatorExecutionError::PriceManipulationAdmissible {
            min_symmetric_eigenvalue
        } if min_symmetric_eigenvalue < 0.0
    ));
}

// ============================================================================
// 3. Exponential Nyström Convergence to Ackermann-Kruse-Urusov Closed-Form OW
// ============================================================================

#[test]
fn exponential_nystrom_converges_to_closed_form_ow_and_exact_1d_reduction() {
    // 3a. Exact d = 1 reduction to classical Obizhaeva-Wang initial/terminal jumps X_0 / (2 + beta * T).
    let x0_1d = 120.0_f64;
    let gamma_1d = 0.075_f64;
    let beta_1d = 1.8_f64;
    let horizon = 1.5_f64;
    let ow_1d = solve_closed_form_multi_asset_ow(&ClosedFormMultiAssetOwSpec {
        initial_inventory: vec![x0_1d],
        cross_impact_gamma: vec![vec![gamma_1d]],
        resilience_theta: vec![vec![beta_1d]],
        horizon,
    })
    .expect("1D closed-form OW should succeed");

    let expected_jump = -x0_1d / (2.0 + beta_1d * horizon);
    let expected_rate = -beta_1d * x0_1d / (2.0 + beta_1d * horizon);
    let expected_cost = gamma_1d * x0_1d * x0_1d / (2.0 + beta_1d * horizon);

    assert!((ow_1d.initial_block_jump[0] - expected_jump).abs() < 1e-13);
    assert!((ow_1d.terminal_block_jump[0] - expected_jump).abs() < 1e-13);
    assert!((ow_1d.interior_trading_rate[0] - expected_rate).abs() < 1e-13);
    assert!(
        (ow_1d.initial_block_jump[0]
            + horizon * ow_1d.interior_trading_rate[0]
            + ow_1d.terminal_block_jump[0]
            + x0_1d)
            .abs()
            < 1e-13
    );
    assert!((ow_1d.optimal_expected_cost - expected_cost).abs() < 1e-12);

    // 3b. Multi-asset convergence of ExponentialMatrix Nyström solver (N = 16, 64, 256) with
    // vanishing temporary friction toward solve_closed_form_multi_asset_ow.
    let x0 = vec![80.0, -35.0];
    let c_spd = vec![vec![0.06, 0.02], vec![0.02, 0.05]];
    let beta = 1.4;
    let t_hor = 1.25;

    let ow_ref = solve_closed_form_multi_asset_ow(&ClosedFormMultiAssetOwSpec {
        initial_inventory: x0.clone(),
        cross_impact_gamma: c_spd.clone(),
        resilience_theta: vec![vec![beta, 0.0], vec![0.0, beta]],
        horizon: t_hor,
    })
    .unwrap();

    let mut errors = Vec::new();
    for &n in &[16usize, 64, 256] {
        // Vanishing temporary impact scaled well below cell impact.
        let eps_temp = 1e-9;
        let rep = solve_multi_asset_propagator_execution(&MultiAssetPropagatorSpec {
            initial_inventory: x0.clone(),
            horizon: t_hor,
            num_steps: n,
            kernel: PropagatorKernelSpec::ExponentialMatrix {
                cross_impact: c_spd.clone(),
                resilience_rate: beta,
            },
            temporary_impact: diag_matrix(&[eps_temp, eps_temp]),
            risk_aversion_phi: 0.0,
            covariance: zero_matrix(2),
            terminal_target: TerminalExecutionTarget::ExactFullLiquidation,
            alpha_signal: None,
        })
        .unwrap();

        let cost_err = (rep.expected_impact_cost - ow_ref.optimal_expected_cost).abs();
        assert!(
            rep.expected_impact_cost >= ow_ref.optimal_expected_cost - 1e-10,
            "piecewise-constant subspace cost cannot beat continuous-time OW optimum"
        );
        errors.push(cost_err);

        // At N = 256, check interior slice rate matches -v^* and boundary slice quantities
        // capture the initial/terminal OW impulses + boundary cell interior flow.
        if n == 256 {
            let mid = n / 2;
            for r in 0..2 {
                assert!(
                    (rep.position_velocities[mid][r] - ow_ref.interior_trading_rate[r]).abs()
                        < 2e-3 * ow_ref.interior_trading_rate[r].abs().max(1.0),
                    "interior rate mismatch on asset {r}: {} vs {}",
                    rep.position_velocities[mid][r],
                    ow_ref.interior_trading_rate[r]
                );
            }
        }
    }

    assert!(
        errors[1] < 0.27 * errors[0] && errors[2] < 0.27 * errors[1],
        "expected O(1/N) (~4x per 4x step refinement) Nyström cost convergence across N=16,64,256, got {errors:?}"
    );
    assert!(
        errors[2] < 1.5e-3 * ow_ref.optimal_expected_cost,
        "N=256 relative cost error too large: {:?} vs {}",
        errors,
        ow_ref.optimal_expected_cost
    );
}

#[test]
fn closed_form_multi_asset_ow_asymmetric_theta_optimality_and_dissipativity_gate() {
    // Non-diagonal ASYMMETRIC Theta satisfying Gamma*Theta + Theta^T*Gamma > 0
    // while Gamma*Theta != Theta^T*Gamma (Ackermann-Kruse-Urusov Cor. 3.11 & Ex. 3.12).
    let gamma = vec![vec![1.0, 0.25], vec![0.25, 2.0]];
    let theta_asym = vec![vec![1.2, 0.9], vec![-0.3, 0.8]];
    let x0 = vec![50.0, 20.0];
    let horizon = 1.5;

    let rep = solve_closed_form_multi_asset_ow(&ClosedFormMultiAssetOwSpec {
        initial_inventory: x0.clone(),
        cross_impact_gamma: gamma.clone(),
        resilience_theta: theta_asym.clone(),
        horizon,
    })
    .expect("dissipative asymmetric Theta should succeed");

    assert!(rep.min_dissipativity_eigenvalue > 0.0);

    // Conservation of inventory: Delta X_0 + T * v^* + Delta X_T == -X_0.
    for r in 0..2 {
        let sum = rep.initial_block_jump[r]
            + horizon * rep.interior_trading_rate[r]
            + rep.terminal_block_jump[r];
        assert!(
            (sum + x0[r]).abs() < 1e-12,
            "inventory conservation failed on asset {r}: {sum} vs -{}",
            x0[r]
        );
    }

    // Because Gamma*Theta != Theta^T*Gamma, initial jump != terminal jump,
    // while boundary stationarity Gamma * Theta * Delta X_0 == Theta^T * Gamma * Delta X_T holds!
    let jump_diff = (rep.initial_block_jump[0] - rep.terminal_block_jump[0]).abs()
        + (rep.initial_block_jump[1] - rep.terminal_block_jump[1]).abs();
    assert!(
        jump_diff > 1.0,
        "asymmetric Theta must produce distinct initial and terminal block jumps"
    );

    for r in 0..2 {
        let mut lhs = 0.0;
        let mut rhs = 0.0;
        for c in 0..2 {
            let mut gt_rc = 0.0;
            let mut ttg_rc = 0.0;
            for k in 0..2 {
                gt_rc += gamma[r][k] * theta_asym[k][c];
                ttg_rc += theta_asym[k][r] * gamma[k][c];
            }
            lhs += gt_rc * rep.initial_block_jump[c];
            rhs += ttg_rc * rep.terminal_block_jump[c];
        }
        assert!(
            (lhs - rhs).abs() < 1e-12,
            "boundary stationarity mismatch on row {r}: {lhs} vs {rhs}"
        );
    }

    // Direct physical cost evaluation:
    // 0.5 * dx0^T Gamma dx0 + T * (v^*)^T (Gamma dx0) + dxT^T (Gamma dx0) + 0.5 * dxT^T Gamma dxT
    // must match 0.5 * X_0^T M_OW X_0, and strictly beat any perturbed strategy!
    let eval_constant_rate_cost = |dx0: &[f64], v: &[f64]| -> f64 {
        // E(t) solves dE/dt = -Gamma * Theta * Gamma^{-1} E + Gamma * v; more simply D(t) solves
        // dD/dt = -Theta * D + v with D(0+) = dx0, E(t) = Gamma * D(t), dxT = -X_0 - dx0 - T * v.
        let n_fine = 2000usize;
        let h = horizon / n_fine as f64;
        let mat_vec = |m: &[Vec<f64>], x: &[f64]| -> [f64; 2] {
            [
                m[0][0] * x[0] + m[0][1] * x[1],
                m[1][0] * x[0] + m[1][1] * x[1],
            ]
        };
        let dot = |a: &[f64], b: &[f64]| -> f64 { a[0] * b[0] + a[1] * b[1] };

        let g_dx0 = mat_vec(&gamma, dx0);
        let mut cost = 0.5 * dot(dx0, &g_dx0);
        let mut d_cur = [dx0[0], dx0[1]];
        let rhs_d = |d_st: &[f64; 2]| -> [f64; 2] {
            let td = mat_vec(&theta_asym, d_st);
            [v[0] - td[0], v[1] - td[1]]
        };
        for _ in 0..n_fine {
            let k1 = rhs_d(&d_cur);
            let d2 = [d_cur[0] + 0.5 * h * k1[0], d_cur[1] + 0.5 * h * k1[1]];
            let k2 = rhs_d(&d2);
            let d3 = [d_cur[0] + 0.5 * h * k2[0], d_cur[1] + 0.5 * h * k2[1]];
            let k3 = rhs_d(&d3);
            let d4 = [d_cur[0] + h * k3[0], d_cur[1] + h * k3[1]];
            let k4 = rhs_d(&d4);
            let d_next = [
                d_cur[0] + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
                d_cur[1] + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
            ];
            let d_mid = [0.5 * (d_cur[0] + d_next[0]), 0.5 * (d_cur[1] + d_next[1])];
            let e_mid = mat_vec(&gamma, &d_mid);
            cost += h * dot(v, &e_mid);
            d_cur = d_next;
        }
        let dxt = [
            -x0[0] - dx0[0] - horizon * v[0],
            -x0[1] - dx0[1] - horizon * v[1],
        ];
        let e_tm = mat_vec(&gamma, &d_cur);
        let g_dxt = mat_vec(&gamma, &dxt);
        cost += dot(&dxt, &e_tm) + 0.5 * dot(&dxt, &g_dxt);
        cost
    };

    let direct_cost = eval_constant_rate_cost(&rep.initial_block_jump, &rep.interior_trading_rate);
    assert!(
        (direct_cost - rep.optimal_expected_cost).abs() < 1e-11,
        "direct ODE cost {direct_cost} != closed-form M_OW cost {}",
        rep.optimal_expected_cost
    );

    // Any perturbation of (dx0, v^*) strictly increases execution cost (including symmetric TWAP/jumps!).
    for (p_dx0, p_v) in [
        ([2.0, -1.5], [0.0, 0.0]),
        ([-1.5, 2.5], [1.0, -1.0]),
        ([0.0, 0.0], [2.0, -2.0]),
    ] {
        let trial_dx0 = [
            rep.initial_block_jump[0] + p_dx0[0],
            rep.initial_block_jump[1] + p_dx0[1],
        ];
        let trial_v = [
            rep.interior_trading_rate[0] + p_v[0],
            rep.interior_trading_rate[1] + p_v[1],
        ];
        let perturbed_cost = eval_constant_rate_cost(&trial_dx0, &trial_v);
        assert!(
            perturbed_cost > rep.optimal_expected_cost + 1e-3,
            "perturbed strategy cost {perturbed_cost} did not exceed optimal {}",
            rep.optimal_expected_cost
        );
    }

    // Non-dissipative Theta (Gamma*Theta + Theta^T*Gamma has negative eigenvalue) must return NonDissipativeCrossImpact.
    let theta_non_diss = vec![vec![0.2, 3.0], vec![0.5, 0.2]];
    let err = solve_closed_form_multi_asset_ow(&ClosedFormMultiAssetOwSpec {
        initial_inventory: x0,
        cross_impact_gamma: gamma,
        resilience_theta: theta_non_diss,
        horizon,
    })
    .expect_err("non-dissipative cross-impact resilience must fail");
    assert_eq!(err, PropagatorExecutionError::NonDissipativeCrossImpact);
}

// ============================================================================
// 4. Stochastic Ornstein-Uhlenbeck Alpha Signal Tilt & Zero-Alpha Reduction
// ============================================================================

#[test]
fn stochastic_ou_alpha_tilts_initial_speed_and_reduces_at_zero_alpha() {
    let base_spec = MultiAssetPropagatorSpec {
        initial_inventory: vec![60.0, 60.0],
        horizon: 1.0,
        num_steps: 32,
        kernel: PropagatorKernelSpec::PowerLawFactorized {
            cross_impact_spd: vec![vec![0.05, 0.012], vec![0.012, 0.045]],
            gamma: 0.45,
        },
        temporary_impact: diag_matrix(&[0.002, 0.002]),
        risk_aversion_phi: 0.15,
        covariance: vec![vec![0.04, 0.008], vec![0.008, 0.03]],
        terminal_target: TerminalExecutionTarget::ExactFullLiquidation,
        alpha_signal: None,
    };

    let det_rep = solve_multi_asset_propagator_execution(&base_spec).unwrap();

    // 4a. alpha_0 = [0, 0] reduces identically to deterministic propagator.
    let mut zero_alpha_spec = base_spec.clone();
    zero_alpha_spec.alpha_signal = Some(OrnsteinUhlenbeckAlphaSpec {
        initial_alpha: vec![0.0, 0.0],
        mean_reversion_rate: 2.5,
        alpha_volatility: vec![0.3, 0.25],
    });
    let zero_alpha_rep = solve_multi_asset_propagator_execution(&zero_alpha_spec).unwrap();

    for k in 0..base_spec.num_steps {
        for r in 0..2 {
            assert!(
                (zero_alpha_rep.trading_rates[k][r] - det_rep.trading_rates[k][r]).abs() < 1e-13
            );
            assert!(zero_alpha_rep.alpha_tilt_rates[k][r].abs() < 1e-14);
        }
    }
    assert!(zero_alpha_rep.expected_alpha_pnl.abs() < 1e-14);
    assert!((zero_alpha_rep.total_objective_cost - det_rep.total_objective_cost).abs() < 1e-13);

    // 4b. Non-zero directional alpha_0 = [+0.8, -0.6] dynamically tilts initial position velocity
    // v_0 = -u_0 strictly in the direction of alpha_0 (alpha_0^T (v_0(alpha) - v_0(0)) > 0),
    // matches initial_alpha_velocity_gain * alpha_0 to machine precision, and flips under -alpha_0.
    let alpha_pos = vec![0.8_f64, -0.6_f64];
    let mut pos_spec = base_spec.clone();
    pos_spec.alpha_signal = Some(OrnsteinUhlenbeckAlphaSpec {
        initial_alpha: alpha_pos.clone(),
        mean_reversion_rate: 2.5,
        alpha_volatility: vec![0.3, 0.25],
    });
    let pos_rep = solve_multi_asset_propagator_execution(&pos_spec).unwrap();

    let mut neg_spec = base_spec.clone();
    neg_spec.alpha_signal = Some(OrnsteinUhlenbeckAlphaSpec {
        initial_alpha: vec![-alpha_pos[0], -alpha_pos[1]],
        mean_reversion_rate: 2.5,
        alpha_volatility: vec![0.3, 0.25],
    });
    let neg_rep = solve_multi_asset_propagator_execution(&neg_spec).unwrap();

    let dv0 = [
        pos_rep.position_velocities[0][0] - det_rep.position_velocities[0][0],
        pos_rep.position_velocities[0][1] - det_rep.position_velocities[0][1],
    ];
    // Asset 0 has positive drift (+0.8) -> initial buying tilt (dv0[0] > 0, slower selling);
    // Asset 1 has negative drift (-0.6) -> initial selling tilt (dv0[1] < 0, faster liquidation).
    assert!(
        dv0[0] > 0.5 && dv0[1] < -0.5,
        "unexpected initial velocity tilt: {dv0:?}"
    );
    let directional_alignment = alpha_pos[0] * dv0[0] + alpha_pos[1] * dv0[1];
    assert!(directional_alignment > 1.0);

    // Exact linear feedback gain identity dv0 == K_{v,0} * alpha_0 and antisymmetry under -alpha_0.
    for r in 0..2 {
        let gain_pred = pos_rep.initial_alpha_velocity_gain[r][0] * alpha_pos[0]
            + pos_rep.initial_alpha_velocity_gain[r][1] * alpha_pos[1];
        assert!((dv0[r] - gain_pred).abs() < 1e-12);

        let dv0_neg = -neg_rep.alpha_tilt_rates[0][r];
        assert!((-pos_rep.alpha_tilt_rates[0][r] + dv0_neg).abs() < 1e-13);
        assert!(
            (dv0[r] + (neg_rep.position_velocities[0][r] - det_rep.position_velocities[0][r]))
                .abs()
                < 1e-10
        );
    }

    // Soft terminal penalty also works cleanly and allows net terminal inventory tilt.
    let mut soft_spec = pos_spec;
    soft_spec.terminal_target = TerminalExecutionTarget::SoftTerminalPenalty { penalty_rho: 5.0 };
    let soft_rep = solve_multi_asset_propagator_execution(&soft_spec).unwrap();
    assert!(soft_rep.terminal_lagrange_multiplier.is_none());
    assert!(soft_rep.expected_terminal_penalty_cost > 0.0);
}

// ============================================================================
// 5. Spectral GLFT vs 4,000-Step RK4, Skew Symmetry, Monotonicity, Asymptotics
// ============================================================================

fn rk4_glft_reference(spec: &GlftSpectralSpec<f64>, n_steps: usize) -> Vec<f64> {
    let q_max = spec.max_inventory_q;
    let m = 2 * q_max + 1;
    let q_i32 = q_max as i32;
    let gamma = spec.risk_aversion_gamma;
    let sigma = spec.volatility_sigma;
    let a = spec.arrival_baseline_a;
    let k = spec.fill_decay_k;
    let alpha = 0.5 * k * gamma * sigma * sigma;
    let beta = a * (1.0 + gamma / k).powf(-(1.0 + k / gamma));

    let apply_neg_h = |v: &[f64]| -> Vec<f64> {
        // Backward evolution w(tau) = v(T - tau) solves dw/dtau = -H_GLFT * w, w(0) = 1.
        let mut out = vec![0.0_f64; m];
        for idx in 0..m {
            let q = (-q_i32 + idx as i32) as f64;
            let mut acc = -alpha * q * q * v[idx];
            if idx > 0 {
                acc += beta * v[idx - 1];
            }
            if idx + 1 < m {
                acc += beta * v[idx + 1];
            }
            out[idx] = acc;
        }
        out
    };

    let h = spec.horizon / n_steps as f64;
    let mut w = vec![1.0_f64; m];
    for _ in 0..n_steps {
        let k1 = apply_neg_h(&w);
        let w2: Vec<f64> = (0..m).map(|i| w[i] + 0.5 * h * k1[i]).collect();
        let k2 = apply_neg_h(&w2);
        let w3: Vec<f64> = (0..m).map(|i| w[i] + 0.5 * h * k2[i]).collect();
        let k3 = apply_neg_h(&w3);
        let w4: Vec<f64> = (0..m).map(|i| w[i] + h * k3[i]).collect();
        let k4 = apply_neg_h(&w4);
        for i in 0..m {
            w[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    w
}

#[test]
fn spectral_glft_matches_4000_step_rk4_and_satisfies_skew_and_asymptotics() {
    let spec = GlftSpectralSpec {
        max_inventory_q: 8,
        risk_aversion_gamma: 0.12,
        volatility_sigma: 1.5,
        arrival_baseline_a: 1.8,
        fill_decay_k: 1.4,
        horizon: 2.5,
    };

    let rep = solve_glft_spectral_market_making(&spec).expect("GLFT spectral solve should succeed");
    let v_rk4 = rk4_glft_reference(&spec, 4_000);

    // 5a. Match 4,000-step RK4 ODE integration to < 1e-11 across v(0) and optimal quotes.
    let base_spread = (1.0 / spec.risk_aversion_gamma)
        * (1.0 + spec.risk_aversion_gamma / spec.fill_decay_k).ln();
    for i in 0..rep.cole_hopf_v0.len() {
        let rel_err = (rep.cole_hopf_v0[i] - v_rk4[i]).abs() / v_rk4[i].max(1.0);
        assert!(
            rel_err < 1e-12,
            "v0[{i}] mismatch vs 4000-step RK4: spectral={} vs rk4={} (rel_err={rel_err})",
            rep.cole_hopf_v0[i],
            v_rk4[i]
        );
    }
    for idx in 1..v_rk4.len() {
        let ask_rk4 = base_spread + (v_rk4[idx] / v_rk4[idx - 1]).ln() / spec.fill_decay_k;
        assert!(
            (rep.ask_half_spreads[idx - 1] - ask_rk4).abs() < 1e-11,
            "ask[{idx}] mismatch vs RK4: {} vs {ask_rk4}",
            rep.ask_half_spreads[idx - 1]
        );
    }
    for idx in 0..(v_rk4.len() - 1) {
        let bid_rk4 = base_spread + (v_rk4[idx] / v_rk4[idx + 1]).ln() / spec.fill_decay_k;
        assert!(
            (rep.bid_half_spreads[idx] - bid_rk4).abs() < 1e-11,
            "bid[{idx}] mismatch vs RK4: {} vs {bid_rk4}",
            rep.bid_half_spreads[idx]
        );
    }

    // 5b. Exact reflection symmetry delta^a_q == delta^b_{-q} (< 1e-13) across all active q.
    let q_max = spec.max_inventory_q as i32;
    for q in (-q_max + 1)..=q_max {
        let da = rep.ask_half_spread_at(q).unwrap();
        let db_neg = rep.bid_half_spread_at(-q).unwrap();
        assert!(
            (da - db_neg).abs() < 1e-13,
            "symmetry violated at q={q}: ask(q)={da} vs bid(-q)={db_neg}"
        );
    }

    // 5c. Strict monotone inventory skew: delta^a_{q+1} < delta^a_q and delta^b_{q+1} > delta^b_q.
    for w in rep.ask_half_spreads.windows(2) {
        assert!(
            w[1] < w[0],
            "ask half-spread not strictly decreasing: {} >= {}",
            w[1],
            w[0]
        );
    }
    for w in rep.bid_half_spreads.windows(2) {
        assert!(
            w[1] > w[0],
            "bid half-spread not strictly increasing: {} <= {}",
            w[1],
            w[0]
        );
    }

    // 5d. Convergence to infinite-horizon stationary quotes as T grows, plus agreement with
    // closed-form harmonic-oscillator continuum quotes in the interior for larger Q.
    let mut prev_inf_gap = f64::INFINITY;
    for &t_hor in &[1.0_f64, 5.0, 20.0, 80.0] {
        let rep_t = solve_glft_spectral_market_making(&GlftSpectralSpec {
            horizon: t_hor,
            ..spec
        })
        .unwrap();
        let gap = rep_t
            .ask_half_spreads
            .iter()
            .zip(&rep_t.infinite_horizon_ask_half_spreads)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            gap < prev_inf_gap,
            "expected monotone T -> inf quote convergence, got gap={gap}"
        );
        prev_inf_gap = gap;
    }
    assert!(
        prev_inf_gap < 1e-12,
        "expected exponential convergence to stationary GLFT quotes at T=80, got {prev_inf_gap}"
    );

    // Check continuum harmonic-oscillator closed-form agrees closely near q = 0 for Q = 25,
    // with lattice-discretization gap O(alpha / beta) shrinking as volatility decreases.
    let large_q_mod = solve_glft_spectral_market_making(&GlftSpectralSpec {
        max_inventory_q: 25,
        risk_aversion_gamma: 0.05,
        volatility_sigma: 0.8,
        arrival_baseline_a: 2.0,
        fill_decay_k: 1.5,
        horizon: 100.0,
    })
    .unwrap();
    let large_q_small_vol = solve_glft_spectral_market_making(&GlftSpectralSpec {
        max_inventory_q: 25,
        risk_aversion_gamma: 0.05,
        volatility_sigma: 0.2,
        arrival_baseline_a: 2.0,
        fill_decay_k: 1.5,
        horizon: 200.0,
    })
    .unwrap();
    let idx_q0 = 24usize; // q = 0 in ask_half_spreads (-24..=25)
    let gap_mod = (large_q_mod.infinite_horizon_ask_half_spreads[idx_q0]
        - large_q_mod.closed_form_asymptotic_ask_half_spreads[idx_q0])
        .abs();
    let gap_small = (large_q_small_vol.infinite_horizon_ask_half_spreads[idx_q0]
        - large_q_small_vol.closed_form_asymptotic_ask_half_spreads[idx_q0])
        .abs();
    assert!(
        gap_mod < 5e-3 && gap_small < 3e-4 && gap_small < gap_mod,
        "continuum GLFT approximation gap should shrink with alpha/beta: gap_mod={gap_mod}, gap_small={gap_small}"
    );
}

// ============================================================================
// 6. First- & Second-Order AD Sensitivities (Dual, Dual2, ArenaTape) vs Central FD
// ============================================================================

fn eval_volterra_scalar<T: Real>(p: &[T; 6]) -> T {
    // p = [c00, c01, gamma, temp0, phi, alpha0_0]
    let [c00, c01, gamma, temp0, phi, alpha0] = *p;
    let c11 = T::from_f64(0.05);
    let temp1 = T::from_f64(0.0025);
    let spec = MultiAssetPropagatorSpec {
        initial_inventory: vec![T::from_f64(40.0), T::from_f64(-15.0)],
        horizon: T::from_f64(1.2),
        num_steps: 12,
        kernel: PropagatorKernelSpec::PowerLawFactorized {
            cross_impact_spd: vec![vec![c00, c01], vec![c01, c11]],
            gamma,
        },
        temporary_impact: vec![vec![temp0, T::zero()], vec![T::zero(), temp1]],
        risk_aversion_phi: phi,
        covariance: vec![
            vec![T::from_f64(0.04), T::from_f64(0.01)],
            vec![T::from_f64(0.01), T::from_f64(0.03)],
        ],
        terminal_target: TerminalExecutionTarget::ExactFullLiquidation,
        alpha_signal: Some(OrnsteinUhlenbeckAlphaSpec {
            initial_alpha: vec![alpha0, T::from_f64(-0.2)],
            mean_reversion_rate: T::from_f64(1.8),
            alpha_volatility: vec![T::from_f64(0.2), T::from_f64(0.2)],
        }),
    };
    let rep = solve_multi_asset_propagator_execution(&spec).unwrap();
    // Combine objective cost AND initial optimal trading rate u_0[0] so both KKT primal
    // solution sensitivities and quadratic objective sensitivities are exercised!
    rep.total_objective_cost + T::from_f64(0.3) * rep.trading_rates[0][0]
}

#[test]
fn volterra_propagator_dual_dual2_and_arena_tape_match_central_fd() {
    let base: [f64; 6] = [0.06, 0.018, 0.45, 0.003, 0.22, 0.35];
    let (y_dual, y_dual2) =
        common::eval_dual_and_dual2(&base, eval_volterra_scalar, eval_volterra_scalar);
    let grad_vjp = common::eval_tape_vjp(&base, eval_volterra_scalar);
    let (val_htape, grad_htape, hess_htape) =
        common::eval_tape_hessian(&base, eval_volterra_scalar);

    let y0 = eval_volterra_scalar(&base);
    assert!((y_dual.val - y0).abs() < 1e-13);
    assert!((y_dual2.val - y0).abs() < 1e-13);
    assert!((val_htape - y0).abs() < 1e-13);

    // Compare JVP, VJP, Dual2 gradient & Hessian, and ArenaTape Hessian against central FD.
    for i in 0..6 {
        let h_fd1 = 1e-6 * base[i].abs().max(0.05);
        let fd_grad = common::central_fd_grad(eval_volterra_scalar::<f64>, &base, i, h_fd1);

        assert!(
            (y_dual.d[i] - fd_grad).abs() < 1e-6 * fd_grad.abs().max(1.0),
            "Volterra Dual JVP mismatch at {i}: {} vs {fd_grad}",
            y_dual.d[i]
        );
        assert!(
            (grad_vjp[i] - fd_grad).abs() < 1e-6 * fd_grad.abs().max(1.0),
            "Volterra Tape VJP mismatch at {i}: {} vs {fd_grad}",
            grad_vjp[i]
        );
        assert!(
            (y_dual2.d1[i] - y_dual.d[i]).abs() < 1e-12 * y_dual.d[i].abs().max(1.0),
            "Dual2 d1 mismatch vs Dual d at {i}"
        );
        assert!(
            (grad_htape[i] - y_dual.d[i]).abs() < 1e-11 * y_dual.d[i].abs().max(1.0),
            "Hessian-tape grad mismatch at {i}: {} vs {}",
            grad_htape[i],
            y_dual.d[i]
        );

        for j in i..6 {
            let fd_hess =
                common::central_fd_hessian_4th(eval_volterra_scalar::<f64>, &base, y0, i, j);
            assert!(
                (y_dual2.d2[i][j] - fd_hess).abs() < 1e-5 * fd_hess.abs().max(1.0),
                "Volterra Dual2 d2[{i}][{j}] mismatch: {} vs {fd_hess}",
                y_dual2.d2[i][j]
            );
            assert!(
                (hess_htape[i][j] - y_dual2.d2[i][j]).abs()
                    < 1e-10 * y_dual2.d2[i][j].abs().max(1.0),
                "Volterra ArenaTape Hessian[{i}][{j}] mismatch: {} vs {}",
                hess_htape[i][j],
                y_dual2.d2[i][j]
            );
        }
    }
}

fn eval_glft_scalar<T: Real>(p: &[T; 5]) -> T {
    // p = [gamma, sigma, A, k, T]
    let [gamma, sigma, a, k, horizon] = *p;
    let rep = solve_glft_spectral_market_making(&GlftSpectralSpec {
        max_inventory_q: 6,
        risk_aversion_gamma: gamma,
        volatility_sigma: sigma,
        arrival_baseline_a: a,
        fill_decay_k: k,
        horizon,
    })
    .unwrap();
    // Weighted combination of finite-horizon skewed ask quote, reservation value,
    // and stationary ground-state infinite-horizon quote!
    rep.ask_half_spread_at(2).unwrap()
        + T::from_f64(0.5) * rep.reservation_values[3]
        + T::from_f64(0.25) * rep.infinite_horizon_ask_at(2).unwrap()
}

#[test]
fn spectral_glft_dual_dual2_and_arena_tape_match_central_fd() {
    let base: [f64; 5] = [0.15, 1.35, 1.9, 1.45, 2.2];
    let (y_dual, y_dual2) = common::eval_dual_and_dual2(&base, eval_glft_scalar, eval_glft_scalar);
    let grad_vjp = common::eval_tape_vjp(&base, eval_glft_scalar);
    let (val_htape, grad_htape, hess_htape) = common::eval_tape_hessian(&base, eval_glft_scalar);

    let y0 = eval_glft_scalar(&base);
    assert!((y_dual.val - y0).abs() < 1e-13);
    assert!((y_dual2.val - y0).abs() < 1e-13);
    assert!((val_htape - y0).abs() < 1e-13);

    let h_fd1 = 1e-6;
    let h_fd2 = 1e-4;
    for i in 0..5 {
        let fd_grad = common::central_fd_grad(eval_glft_scalar::<f64>, &base, i, h_fd1);
        assert!(
            (y_dual.d[i] - fd_grad).abs() < 1e-7 * fd_grad.abs().max(1.0),
            "GLFT Dual JVP mismatch at {i}: {} vs {fd_grad}",
            y_dual.d[i]
        );
        assert!(
            (grad_vjp[i] - fd_grad).abs() < 1e-7 * fd_grad.abs().max(1.0),
            "GLFT Tape VJP mismatch at {i}: {} vs {fd_grad}",
            grad_vjp[i]
        );
        assert!((y_dual2.d1[i] - y_dual.d[i]).abs() < 1e-13);
        assert!((grad_htape[i] - y_dual.d[i]).abs() < 1e-13);

        for j in i..5 {
            let fd_hess =
                common::central_fd_hessian_2nd(eval_glft_scalar::<f64>, &base, y0, i, j, h_fd2);
            assert!(
                (y_dual2.d2[i][j] - fd_hess).abs() < 1e-6 * fd_hess.abs().max(1.0),
                "GLFT Dual2 d2[{i}][{j}] mismatch: {} vs {fd_hess}",
                y_dual2.d2[i][j]
            );
            assert!(
                (hess_htape[i][j] - y_dual2.d2[i][j]).abs() < 1e-11,
                "GLFT ArenaTape Hessian[{i}][{j}] mismatch: {} vs {}",
                hess_htape[i][j],
                y_dual2.d2[i][j]
            );
        }
    }
}

fn eval_closed_form_ow_scalar<T: Real>(p: &[T; 4]) -> T {
    let [g01, th01, horizon, x0_0] = *p;
    let rep = solve_closed_form_multi_asset_ow(&ClosedFormMultiAssetOwSpec {
        initial_inventory: vec![x0_0, T::from_f64(25.0)],
        cross_impact_gamma: vec![vec![T::from_f64(1.2), g01], vec![g01, T::from_f64(1.8)]],
        resilience_theta: vec![
            vec![T::from_f64(1.1), th01],
            vec![T::from_f64(-0.25), T::from_f64(0.9)],
        ],
        horizon,
    })
    .unwrap();
    rep.optimal_expected_cost + rep.initial_block_jump[0] * T::from_f64(0.4)
}

#[test]
fn closed_form_ow_dual_dual2_and_arena_tape_match_central_fd() {
    let base: [f64; 4] = [0.22, 0.65, 1.4, 45.0];
    let (y_dual, y_dual2) = common::eval_dual_and_dual2(
        &base,
        eval_closed_form_ow_scalar,
        eval_closed_form_ow_scalar,
    );
    let grad_vjp = common::eval_tape_vjp(&base, eval_closed_form_ow_scalar);

    let y0 = eval_closed_form_ow_scalar(&base);
    for i in 0..4 {
        let h1 = 1e-6 * base[i].abs().max(0.05);
        let fd1 = common::central_fd_grad(eval_closed_form_ow_scalar::<f64>, &base, i, h1);
        assert!((y_dual.d[i] - fd1).abs() < 1e-6 * fd1.abs().max(1.0));
        assert!((grad_vjp[i] - fd1).abs() < 1e-6 * fd1.abs().max(1.0));

        for (j, &d2_ij) in y_dual2.d2[i].iter().enumerate().skip(i) {
            let fd2 =
                common::central_fd_hessian_4th(eval_closed_form_ow_scalar::<f64>, &base, y0, i, j);
            assert!(
                (d2_ij - fd2).abs() < 1e-5 * fd2.abs().max(1.0),
                "OW Dual2 d2[{i}][{j}] mismatch: {d2_ij} vs {fd2}"
            );
        }
    }
}

#[test]
fn execution_grid_dimensions_fail_before_overflowing_storage() {
    let kernel = PropagatorKernelSpec::ExponentialMatrix {
        cross_impact: vec![vec![1.]],
        resilience_rate: 1.,
    };
    for size in [usize::MAX, usize::MAX / 2, i32::MAX as usize + 1] {
        let result = solve_glft_spectral_market_making(&GlftSpectralSpec {
            max_inventory_q: size,
            risk_aversion_gamma: 0.1,
            volatility_sigma: 1.,
            arrival_baseline_a: 1.,
            fill_decay_k: 1.,
            horizon: 1.,
        });
        assert_eq!(result.unwrap_err(), PropagatorExecutionError::InvalidInput);
        assert_eq!(
            verify_no_price_manipulation_spd(&kernel, &[vec![1.]], 1., size),
            Err(PropagatorExecutionError::InvalidInput)
        );
    }
    assert_eq!(
        build_nystrom_propagator_blocks(&kernel, 1., usize::MAX).unwrap_err(),
        PropagatorExecutionError::InvalidInput
    );
    assert!(build_nystrom_propagator_blocks(&kernel, f64::from_bits(1), 2).is_err());
}

#[test]
fn rejected_impact_blocks_restore_the_callers_tape() {
    use ql_ad::TapeScope;
    let _scope = TapeScope::guard();
    let (impact, beta, horizon) =
        TapeScope::with_active(|t| (t.input(f64::MAX), t.input(0.), t.input(4.)));
    let kernel = PropagatorKernelSpec::ExponentialMatrix {
        cross_impact: vec![vec![impact]],
        resilience_rate: beta,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(build_nystrom_propagator_blocks(&kernel, horizon, 1).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn tiny_risk_weight_cannot_hide_indefinite_covariance() {
    for phi in [1., 1e-12, 1e-28] {
        let s = MultiAssetPropagatorSpec {
            initial_inventory: vec![1.],
            horizon: 1.,
            num_steps: 2,
            kernel: PropagatorKernelSpec::ExponentialMatrix {
                cross_impact: vec![vec![1.]],
                resilience_rate: 1.,
            },
            temporary_impact: vec![vec![1.]],
            risk_aversion_phi: phi,
            covariance: vec![vec![-1.]],
            terminal_target: TerminalExecutionTarget::ExactFullLiquidation,
            alpha_signal: None,
        };
        assert_eq!(
            solve_multi_asset_propagator_execution(&s).unwrap_err(),
            PropagatorExecutionError::InvalidInput
        );
    }
}

#[test]
fn input_validation_guards_reject_nonfinite_and_invalid_domains() {
    assert_eq!(
        solve_glft_spectral_market_making(&GlftSpectralSpec {
            max_inventory_q: 4,
            risk_aversion_gamma: f64::NAN,
            volatility_sigma: 1.0,
            arrival_baseline_a: 1.0,
            fill_decay_k: 1.0,
            horizon: 1.0,
        })
        .unwrap_err(),
        PropagatorExecutionError::NonFiniteParameter
    );

    assert_eq!(
        solve_glft_spectral_market_making(&GlftSpectralSpec {
            max_inventory_q: 0,
            risk_aversion_gamma: 0.1,
            volatility_sigma: 1.0,
            arrival_baseline_a: 1.0,
            fill_decay_k: 1.0,
            horizon: 1.0,
        })
        .unwrap_err(),
        PropagatorExecutionError::InvalidInput
    );

    assert_eq!(
        verify_no_price_manipulation_spd(
            &PropagatorKernelSpec::PowerLawFactorized {
                cross_impact_spd: vec![vec![0.1]],
                gamma: 1.0, // invalid singular exponent >= 1
            },
            &[vec![0.0]],
            1.0,
            8,
        )
        .unwrap_err(),
        PropagatorExecutionError::InvalidInput
    );
}

#[test]
fn glft_long_horizon_normalized_cole_hopf_derivatives_match_fd() {
    use ql_ad::{Dual2, TapeScope, TapeVar};

    let make_f64 = |horizon: f64, gamma: f64, sigma: f64| {
        solve_glft_spectral_market_making(&GlftSpectralSpec {
            max_inventory_q: 5,
            risk_aversion_gamma: gamma,
            volatility_sigma: sigma,
            arrival_baseline_a: 1.8,
            fill_decay_k: 1.5,
            horizon,
        })
        .unwrap()
    };

    // Horizon 600.0 & 2000.0 force normalized cole_hopf_v0 = exp(lam_0(theta)) * v_q(theta).
    for horizon in [600.0_f64, 2000.0_f64] {
        let rep = solve_glft_spectral_market_making(&GlftSpectralSpec {
            max_inventory_q: 5,
            risk_aversion_gamma: Dual2::<2>::variable(0.1, 1),
            volatility_sigma: Dual2::from_f64(0.25),
            arrival_baseline_a: Dual2::from_f64(1.8),
            fill_decay_k: Dual2::from_f64(1.5),
            horizon: Dual2::variable(horizon, 0),
        })
        .unwrap();

        let h_t = 1e-3;
        let tp = make_f64(horizon + h_t, 0.1, 0.25);
        let tm = make_f64(horizon - h_t, 0.1, 0.25);
        let t0 = make_f64(horizon, 0.1, 0.25);

        let h_g = 1e-5;
        let gp = make_f64(horizon, 0.1 + h_g, 0.25);
        let gm = make_f64(horizon, 0.1 - h_g, 0.25);
        let tpgp = make_f64(horizon + h_t, 0.1 + h_g, 0.25);
        let tpgm = make_f64(horizon + h_t, 0.1 - h_g, 0.25);
        let tmgp = make_f64(horizon - h_t, 0.1 + h_g, 0.25);
        let tmgm = make_f64(horizon - h_t, 0.1 - h_g, 0.25);

        for i in 0..rep.cole_hopf_v0.len() {
            let fd_dt = (tp.cole_hopf_v0[i] - tm.cole_hopf_v0[i]) / (2.0 * h_t);
            let fd_dg = (gp.cole_hopf_v0[i] - gm.cole_hopf_v0[i]) / (2.0 * h_g);
            let fd_d2gg =
                (gp.cole_hopf_v0[i] - 2.0 * t0.cole_hopf_v0[i] + gm.cole_hopf_v0[i]) / (h_g * h_g);
            let fd_d2tg = (tpgp.cole_hopf_v0[i] - tpgm.cole_hopf_v0[i] - tmgp.cole_hopf_v0[i]
                + tmgm.cole_hopf_v0[i])
                / (4.0 * h_t * h_g);
            assert!(
                (rep.cole_hopf_v0[i].d1[0] - fd_dt).abs() < 1e-8 * (1.0 + fd_dt.abs()),
                "horizon={horizon} idx={i}: d/dT ad={} fd={fd_dt}",
                rep.cole_hopf_v0[i].d1[0]
            );
            assert!(
                (rep.cole_hopf_v0[i].d1[1] - fd_dg).abs() < 1e-6 * (1.0 + fd_dg.abs()),
                "horizon={horizon} idx={i}: d/dgamma ad={} fd={fd_dg}",
                rep.cole_hopf_v0[i].d1[1]
            );
            assert!(
                (rep.cole_hopf_v0[i].d2[1][1] - fd_d2gg).abs() < 1e-4 * (1.0 + fd_d2gg.abs()),
                "horizon={horizon} idx={i}: d2/dgamma2 ad={} fd={fd_d2gg}",
                rep.cole_hopf_v0[i].d2[1][1]
            );
            assert!(
                (rep.cole_hopf_v0[i].d2[0][1] - fd_d2tg).abs() < 1e-5 * (1.0 + fd_d2tg.abs()),
                "horizon={horizon} idx={i}: d2/dT dgamma ad={} fd={fd_d2tg}",
                rep.cole_hopf_v0[i].d2[0][1]
            );
        }
        // Center inventory q = 0 (index 5) must have near-zero d/dT, never frozen-shift +1.601.
        assert!(rep.cole_hopf_v0[5].d1[0].abs() < 1e-9);
    }

    // Verify TapeVar 1st- and 2nd-order parity at horizon = 600.0.
    let guard = TapeScope::guard_with_hessian();
    let t_tv = TapeScope::with_active(|t| t.input(600.0));
    let g_tv = TapeScope::with_active(|t| t.input(0.1));
    let rep_tv = solve_glft_spectral_market_making(&GlftSpectralSpec {
        max_inventory_q: 5,
        risk_aversion_gamma: g_tv,
        volatility_sigma: TapeVar::from_f64(0.25),
        arrival_baseline_a: TapeVar::from_f64(1.8),
        fill_decay_k: TapeVar::from_f64(1.5),
        horizon: t_tv,
    })
    .unwrap();
    let mut tape = guard.stop().unwrap();
    let (_, grad, hess) = tape.value_grad_and_hessian(&rep_tv.cole_hopf_v0[5], &[t_tv, g_tv]);
    tape.clear();
    let rep_d2 = solve_glft_spectral_market_making(&GlftSpectralSpec {
        max_inventory_q: 5,
        risk_aversion_gamma: Dual2::<2>::variable(0.1, 1),
        volatility_sigma: Dual2::from_f64(0.25),
        arrival_baseline_a: Dual2::from_f64(1.8),
        fill_decay_k: Dual2::from_f64(1.5),
        horizon: Dual2::variable(600.0, 0),
    })
    .unwrap();
    assert!((grad[0] - rep_d2.cole_hopf_v0[5].d1[0]).abs() < 1e-12);
    assert!((grad[1] - rep_d2.cole_hopf_v0[5].d1[1]).abs() < 1e-12);
    assert!((hess[1][1] - rep_d2.cole_hopf_v0[5].d2[1][1]).abs() < 1e-10);
}

#[test]
fn glft_cole_hopf_primal_parity_near_overflow_boundary() {
    use ql_ad::{Dual2, TapeScope, TapeVar};

    let base_unit = solve_glft_spectral_market_making(&GlftSpectralSpec {
        max_inventory_q: 5,
        risk_aversion_gamma: 0.1_f64,
        volatility_sigma: 0.25,
        arrival_baseline_a: 1.8,
        fill_decay_k: 1.5,
        horizon: 1.0,
    })
    .unwrap();
    let mu0 = base_unit.generator_eigenvalues[0];
    assert!(mu0 < 0.0);

    // At -lam_min = 699.9, exp(699.9) fits in f64 but 2nd derivatives would overflow f64;
    // the pure-primal 500.0 headroom threshold guarantees f64, Dual2, and TapeVar stay on
    // the exact same primal branch with finite matching gradients and Hessians.
    for target_exp in [490.0_f64, 699.9_f64] {
        let horizon = -target_exp / mu0;
        let rep_f64 = solve_glft_spectral_market_making(&GlftSpectralSpec {
            max_inventory_q: 5,
            risk_aversion_gamma: 0.1_f64,
            volatility_sigma: 0.25,
            arrival_baseline_a: 1.8,
            fill_decay_k: 1.5,
            horizon,
        })
        .unwrap();
        let rep_d2 = solve_glft_spectral_market_making(&GlftSpectralSpec {
            max_inventory_q: 5,
            risk_aversion_gamma: Dual2::<2>::variable(0.1, 1),
            volatility_sigma: Dual2::from_f64(0.25),
            arrival_baseline_a: Dual2::from_f64(1.8),
            fill_decay_k: Dual2::from_f64(1.5),
            horizon: Dual2::variable(horizon, 0),
        })
        .unwrap();

        let guard = TapeScope::guard_with_hessian();
        let t_tv = TapeScope::with_active(|t| t.input(horizon));
        let g_tv = TapeScope::with_active(|t| t.input(0.1));
        let rep_tv = solve_glft_spectral_market_making(&GlftSpectralSpec {
            max_inventory_q: 5,
            risk_aversion_gamma: g_tv,
            volatility_sigma: TapeVar::from_f64(0.25),
            arrival_baseline_a: TapeVar::from_f64(1.8),
            fill_decay_k: TapeVar::from_f64(1.5),
            horizon: t_tv,
        })
        .unwrap();
        let mut tape = guard.stop().unwrap();
        let (tv_val, tv_grad, tv_hess) =
            tape.value_grad_and_hessian(&rep_tv.cole_hopf_v0[5], &[t_tv, g_tv]);
        tape.clear();

        for i in 0..rep_f64.cole_hopf_v0.len() {
            let f_v = rep_f64.cole_hopf_v0[i];
            let d_v = rep_d2.cole_hopf_v0[i];
            let t_v = rep_tv.cole_hopf_v0[i].val();
            assert!(d_v.all_lanes_finite());
            assert!(
                (d_v.val - f_v).abs() <= 1e-13 * f_v.abs().max(1.0),
                "target_exp={target_exp} idx={i}: Dual2 primal {} != f64 {f_v}",
                d_v.val
            );
            assert!(
                (t_v - f_v).abs() <= 1e-13 * f_v.abs().max(1.0),
                "target_exp={target_exp} idx={i}: TapeVar primal {t_v} != f64 {f_v}"
            );
        }
        assert!(
            (tv_val - rep_f64.cole_hopf_v0[5]).abs()
                <= 1e-13 * rep_f64.cole_hopf_v0[5].abs().max(1.0)
        );
        for a in 0..2 {
            assert!(tv_grad[a].is_finite());
            assert!(
                (tv_grad[a] - rep_d2.cole_hopf_v0[5].d1[a]).abs()
                    <= 1e-11 * rep_d2.cole_hopf_v0[5].d1[a].abs().max(1.0)
            );
            for b in 0..2 {
                assert!(tv_hess[a][b].is_finite());
                assert!(
                    (tv_hess[a][b] - rep_d2.cole_hopf_v0[5].d2[a][b]).abs()
                        <= 1e-10 * rep_d2.cole_hopf_v0[5].d2[a][b].abs().max(1.0)
                );
            }
        }
    }
}

#[test]
fn power_law_cells_match_direct_integrals_and_gamma_curvature() {
    use ql_ad::Dual2;
    use ql_math::quadrature::gauss_legendre;
    type D = Dual2<1>;
    // Lagged cells integrate the kernel against the triangular overlap.
    // Differentiate the integrand independently with respect to gamma.
    let rule = gauss_legendre(32);
    for (delta, g, lag) in [
        (0., 1. - 1e-14, 29),
        (1e-16, 8., 35),
        (1e12, 0.6, 0),
        (1e12, 1., 1),
        (1e12, 2., 2),
        (0.25, 1., 6),
        (0.25, 2., 6),
    ] {
        let gamma = D::variable(g, 0);
        let cross_impact_spd = vec![vec![D::one()]];
        let kernel = if delta == 0. {
            PropagatorKernelSpec::PowerLawFactorized {
                cross_impact_spd,
                gamma,
            }
        } else {
            PropagatorKernelSpec::RegularizedPowerLaw {
                cross_impact_spd,
                gamma,
                shift_delta: D::from_value(delta),
            }
        };
        let blocks = build_nystrom_propagator_blocks(&kernel, D::from_value(36.), 36).unwrap();
        let actual = blocks[lag][0][0];
        let mut reference = [0.; 3];
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let t = (1. + node) * 0.5;
            for x in [t, -t] {
                if lag == 0 && x < 0. {
                    continue;
                }
                let scale = delta + lag as f64 + x;
                let v = 0.5 * weight * (1. - t) * scale.powf(-g);
                let d = -scale.ln();
                reference[0] += v;
                reference[1] += v * d;
                reference[2] += v * d * d;
            }
        }
        for (x, y) in [actual.val, actual.d1[0], actual.d2[0][0]]
            .into_iter()
            .zip(reference)
        {
            assert!(
                (x - y).abs() <= 2e-12 * (reference[0] + y.abs()),
                "δ={delta} γ={g} lag={lag} {x} vs {y}"
            );
        }
    }
}

#[test]
fn tiny_impact_units_still_enforce_symmetry_and_dissipativity() {
    for s in [1., 1e-40] {
        let mut spec = ClosedFormMultiAssetOwSpec {
            initial_inventory: vec![1., -0.5],
            cross_impact_gamma: vec![vec![s, s * 0.1], vec![0., s]],
            resilience_theta: vec![vec![1., 0.], vec![0., 1.]],
            horizon: 1.,
        };
        assert_eq!(
            solve_closed_form_multi_asset_ow(&spec),
            Err(PropagatorExecutionError::InvalidInput)
        );
        spec.cross_impact_gamma[0][1] = 0.;
        spec.resilience_theta[1][1] = -0.5;
        assert_eq!(
            solve_closed_form_multi_asset_ow(&spec),
            Err(PropagatorExecutionError::NonDissipativeCrossImpact)
        );
    }
}

#[test]
fn glft_long_run_quotes_and_normalized_risk_match_the_three_state_ground_mode() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    let sigma = D::variable(1., 0);
    // For Q=1 the ground vector is proportional to (1,r,1).
    // β = 1 in the base time unit and r² − α r − 2 = 0.
    let a = sigma * sigma * 0.5;
    let r = (a + (a * a + 8.).sqrt()) * 0.5;
    let quote = c(2_f64.ln()) - r.ln();
    let center = r * (r + 2.) / (r * r + 2.);
    for (unit, t) in [(1_f64, 1e20), (1e-190, 1000.), (1e190, 1000.)] {
        let v = solve_glft_spectral_market_making(&GlftSpectralSpec {
            max_inventory_q: 1,
            risk_aversion_gamma: c(1.),
            volatility_sigma: sigma * unit.sqrt(),
            arrival_baseline_a: c(4. * unit),
            fill_decay_k: c(1.),
            horizon: c(t / unit),
        })
        .unwrap();
        for (x, y) in [
            (v.ask_half_spread_at(1).unwrap(), quote),
            (v.infinite_horizon_ask_at(1).unwrap(), quote),
            (v.cole_hopf_v0[1], center),
        ] {
            assert!((x.val - y.val).abs() < 2e-12, "{unit} {t} {x:?} vs {y:?}");
            assert!((x.d1[0] - y.d1[0]).abs() < 2e-12);
            assert!((x.d2[0][0] - y.d2[0][0]).abs() < 2e-11);
        }
        assert!((v.generator_eigenvalues[0] / unit - (a - r).val).abs() < 2e-13);
    }
}
