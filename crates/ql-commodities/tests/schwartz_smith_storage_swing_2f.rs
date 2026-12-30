use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_commodities::*;
use ql_instruments::OptionType;
use ql_math::PhiloxRng;

fn seasonal_gas_curve<T: Real>(pillars: &[T]) -> CommodityFuturesCurve<T> {
    let times: Vec<T> = [0.25, 0.50, 0.75, 1.00]
        .iter()
        .copied()
        .map(T::from_f64)
        .collect();
    let seasonal = SeasonalParams {
        a1: T::from_f64(0.18),
        b1: T::from_f64(-0.06),
        a2: T::from_f64(0.03),
        b2: T::from_f64(0.01),
    };
    CommodityFuturesCurve::from_futures_pillars(times, pillars, seasonal)
}

fn flat_zero_seasonal_curve<T: Real>(times: &[f64], fwds: &[T]) -> CommodityFuturesCurve<T> {
    let ts: Vec<T> = times.iter().copied().map(T::from_f64).collect();
    let z = T::zero();
    CommodityFuturesCurve::from_futures_pillars(
        ts,
        fwds,
        SeasonalParams {
            a1: z,
            b1: z,
            a2: z,
            b2: z,
        },
    )
}

fn sample_ratchets() -> Vec<StorageRatchetPoint> {
    vec![
        StorageRatchetPoint {
            inventory: 0.0,
            max_injection: 1.0,
            max_withdrawal: 0.45,
        },
        StorageRatchetPoint {
            inventory: 2.0,
            max_injection: 0.80,
            max_withdrawal: 0.75,
        },
        StorageRatchetPoint {
            inventory: 4.0,
            max_injection: 0.45,
            max_withdrawal: 1.0,
        },
    ]
}

// ============================================================================
// 1. Model Exact Moments, Variance-Drift Convexity & Smooth kappa -> 0 Limit
// ============================================================================

#[test]
fn model_exact_moments_conditional_futures_and_kappa_zero_limit() {
    let curve = seasonal_gas_curve(&[3.10_f64, 2.75, 3.30, 4.15]);
    let model = SchwartzSmith2fParams {
        kappa_chi: 1.65,
        sigma_chi: 0.42,
        mu_xi_star: 0.07,
        sigma_xi: 0.19,
        rho: 0.35,
    };

    // Law of total variance: V_S(0, T) == V_F(t, T) + V_S(0, T - t) identically
    for &(t, mat) in &[(0.0, 1.0), (0.25, 0.75), (0.5, 1.25), (1.0, 1.0)] {
        let vs_t = model.log_spot_variance(mat).unwrap();
        let vf = model.log_futures_variance(t, mat).unwrap();
        let v_rem = model.residual_spot_variance(t, mat).unwrap();
        assert!(
            (vs_t - (vf + v_rem)).abs() < 1e-14,
            "total variance identity failed at ({t}, {mat}): {vs_t} vs {} + {}",
            vf,
            v_rem
        );

        // Matches SchwartzSmith2F::log_futures_variance identically
        let ss = SchwartzSmith2F {
            chi0: 0.0,
            xi0: 0.0,
            kappa: model.kappa_chi,
            sigma_chi: model.sigma_chi,
            mu_xi: model.mu_xi_star,
            sigma_xi: model.sigma_xi,
            rho: model.rho,
        };
        assert!((vf - ss.log_futures_variance(t, mat)).abs() < 1e-14);
    }

    // Exact martingale anchor at t = 0: F(0, T) == F_mkt(0, T) and F(T, T) == S_T
    for &mat in &[0.25, 0.60, 1.0] {
        let f0 = model
            .conditional_futures_price(&curve, 0.0, mat, 0.0, 0.0)
            .unwrap();
        assert!((f0 - curve.futures_price(mat)).abs() < 1e-14);
        let s_t = model.spot_price(&curve, mat, 0.12, -0.05).unwrap();
        let f_tt = model
            .conditional_futures_price(&curve, mat, mat, 0.12, -0.05)
            .unwrap();
        assert!((s_t - f_tt).abs() < 1e-13);
    }

    // Monte Carlo martingale verification: E[S_t] == F_mkt(0, t) and E[F(t, T)] == F_mkt(0, T)
    let t_obs = 0.5;
    let t_mat = 1.0;
    let tr = model.bivariate_transition(t_obs).unwrap();
    let rng = PhiloxRng::new(2026);
    let n_paths = 32_768usize;
    let mut sum_s = 0.0;
    let mut sum_f = 0.0;
    for p in 0..n_paths {
        let pair = (p / 2) as u64;
        let sgn = if p % 2 == 1 { -1.0 } else { 1.0 };
        let z = rng.normal4(pair, 0);
        let z1 = sgn * z[0];
        let z2 = sgn * z[1];
        let chi = tr.std_chi * z1;
        let xi = tr.drift_xi + tr.std_xi * (tr.step_corr * z1 + tr.step_corr_perp * z2);
        sum_s += model.spot_price(&curve, t_obs, chi, xi).unwrap();
        sum_f += model
            .conditional_futures_price(&curve, t_obs, t_mat, chi, xi)
            .unwrap();
    }
    let mean_s = sum_s / (n_paths as f64);
    let mean_f = sum_f / (n_paths as f64);
    let fwd_obs = curve.futures_price(t_obs);
    let fwd_mat = curve.futures_price(t_mat);
    assert!(
        (mean_s - fwd_obs).abs() / fwd_obs < 1.5e-3,
        "E[S_t] = {mean_s} vs F_mkt = {fwd_obs}"
    );
    assert!(
        (mean_f - fwd_mat).abs() / fwd_mat < 1.5e-3,
        "E[F(t, T)] = {mean_f} vs F_mkt = {fwd_mat}"
    );

    // Smooth kappa_chi -> 0 limit (exact at 0.0 and matches 1e-8)
    let m_zero = SchwartzSmith2fParams {
        kappa_chi: 0.0,
        ..model
    };
    let m_tiny = SchwartzSmith2fParams {
        kappa_chi: 1e-8,
        ..model
    };
    let v0 = m_zero.log_spot_variance(0.8).unwrap();
    let v_tiny = m_tiny.log_spot_variance(0.8).unwrap();
    let exact_bm_var = 0.8
        * (model.sigma_chi.powi(2)
            + model.sigma_xi.powi(2)
            + 2.0 * model.rho * model.sigma_chi * model.sigma_xi);
    assert!((v0 - exact_bm_var).abs() < 1e-14);
    assert!((v0 - v_tiny).abs() < 1e-7);
    let tr0 = m_zero.bivariate_transition(0.25).unwrap();
    assert!((tr0.step_corr - model.rho).abs() < 1e-14);
}

// ============================================================================
// 2. Limiting Case 1(a): 1F Limit (sigma_xi -> 0, mu_xi* -> 0) vs 1F Trinomial Tree
// ============================================================================

#[test]
fn limit_1a_1f_gas_storage_and_swing_match_1f_trinomial_tree() {
    let curve = seasonal_gas_curve(&[3.00_f64, 2.70, 3.40, 4.10]);
    let kappa = 1.5_f64;
    let sigma = 0.35_f64;
    let rate = 0.03_f64;

    // (i) 1F Gas Storage parity: uniform monthly dates dt = 1/12, R_in = 12, R_out = 12 => q_step = 1.0
    let dt = 1.0 / 12.0;
    let decision_times: Vec<f64> = (1..=12).map(|m| (m as f64) * dt).collect();
    let tree_storage_spec = GasStorageSpec {
        decision_times: decision_times.clone(),
        max_capacity: 4.0,
        initial_inventory: 1.0,
        max_injection_rate: 12.0, // 1.0 per monthly step
        max_withdrawal_rate: 12.0,
        injection_loss: 0.02,
        withdrawal_loss: 0.01,
        injection_cost: 0.05,
        withdrawal_cost: 0.04,
        inventory_grid_points: 20,
    };
    let tree_storage_val = price_gas_storage(&tree_storage_spec, &curve, kappa, sigma, rate);

    let storage_2f_spec = Storage2fSpec {
        decision_times: decision_times.clone(),
        max_capacity: 4.0,
        initial_inventory: 1.0,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: None,
        injection_loss: 0.02,
        withdrawal_loss: 0.01,
        injection_fee: 0.05,
        withdrawal_fee: 0.04,
        discount_rate: rate,
        terminal_rule: TerminalInventoryRule::ZeroSalvage,
    };
    let model_1f = SchwartzSmith2fParams {
        kappa_chi: kappa,
        sigma_chi: sigma,
        mu_xi_star: 0.0,
        sigma_xi: 0.0,
        rho: 0.0,
    };
    let pde_cfg = Pde2fConfig {
        n_chi: 61,
        n_xi: 15,
        steps_per_interval: 6,
        inventory_grid_points: 21,
        ..Pde2fConfig::default()
    };
    let pde_1f = price_storage_2f_pde(&model_1f, &curve, &storage_2f_spec, &pde_cfg).unwrap();
    let rel_err_storage = (pde_1f.total_value - tree_storage_val).abs() / tree_storage_val.abs();
    assert!(
        rel_err_storage < 0.015,
        "1F gas storage PDE ({}) vs 1F trinomial tree ({}): rel_err = {rel_err_storage:.4}",
        pde_1f.total_value,
        tree_storage_val
    );

    // Continuity as sigma_xi -> 0+ (tiny sigma_xi = 1e-5 matches exact sigma_xi = 0.0)
    let model_near_1f = SchwartzSmith2fParams {
        sigma_xi: 1e-5,
        ..model_1f
    };
    let pde_near_1f =
        price_storage_2f_pde(&model_near_1f, &curve, &storage_2f_spec, &pde_cfg).unwrap();
    assert!(
        (pde_near_1f.total_value - pde_1f.total_value).abs() < 1e-3,
        "sigma_xi -> 0 continuity failed: {} vs {}",
        pde_near_1f.total_value,
        pde_1f.total_value
    );

    // (ii) 1F Multi-Exercise Swing parity: Call & Put with hard min/max exercises
    let ex_times: Vec<f64> = (1..=8).map(|m| (m as f64) * 0.125).collect();
    for &is_call in &[true, false] {
        let strike = 3.30;
        let tree_swing = price_swing_option(
            &SwingOptionSpec {
                exercise_times: ex_times.clone(),
                strike,
                unit_volume: 1.0,
                min_exercises: 2,
                max_exercises: 5,
                is_call,
            },
            &curve,
            kappa,
            sigma,
            rate,
            6,
        );
        let swing_2f = Swing2fSpec {
            decision_times: ex_times.clone(),
            q_min: 0.0,
            q_max: 1.0,
            v_min: 2.0,
            v_max: 5.0,
            strike: SwingStrike::Fixed(strike),
            option_type: if is_call {
                OptionType::Call
            } else {
                OptionType::Put
            },
            discount_rate: rate,
            take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        };
        let pde_swing = price_swing_2f_pde(&model_1f, &curve, &swing_2f, &pde_cfg).unwrap();
        let abs_diff = (pde_swing.total_value - tree_swing).abs();
        let scale = tree_swing.abs().max(1.0);
        assert!(
            abs_diff / scale < 0.01,
            "1F swing (is_call={is_call}) PDE ({}) vs tree ({}): rel_err = {:.4}",
            pde_swing.total_value,
            tree_swing,
            abs_diff / scale
        );
    }
}

// ============================================================================
// 3. Limiting Case 1(b): Deterministic Limit (sigma_chi, sigma_xi -> 0) == Intrinsic DP
// ============================================================================

#[test]
fn limit_1b_deterministic_limit_equals_intrinsic_dp_zero_extrinsic() {
    let curve = seasonal_gas_curve(&[2.90_f64, 2.50, 3.20, 4.30]);
    let spec = Storage2fSpec {
        decision_times: (1..=8).map(|m| (m as f64) * 0.125).collect(),
        max_capacity: 4.0,
        initial_inventory: 1.2,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: Some(sample_ratchets()),
        injection_loss: 0.015,
        withdrawal_loss: 0.010,
        injection_fee: 0.04,
        withdrawal_fee: 0.03,
        discount_rate: 0.04,
        terminal_rule: TerminalInventoryRule::TargetPenalty {
            target_inventory: 1.0,
            shortfall_penalty_per_unit: 0.5,
            shortfall_spot_multiplier: 1.5,
            excess_penalty_per_unit: 0.2,
            excess_spot_multiplier: 0.1,
        },
    };
    let det_model = SchwartzSmith2fParams {
        kappa_chi: 1.2,
        sigma_chi: 0.0,
        mu_xi_star: 0.05,
        sigma_xi: 0.0,
        rho: 0.3,
    };
    let tiny_vol_model = SchwartzSmith2fParams {
        sigma_chi: 1e-5,
        sigma_xi: 1e-5,
        ..det_model
    };

    for &interp in &[
        InventoryInterpolation::Linear,
        InventoryInterpolation::MonotoneCubic,
    ] {
        // Exact zero-vol deterministic identity with ratchets + sharp target penalty:
        let intrinsic = price_storage_2f_intrinsic(&spec, &curve, 81, interp).unwrap();
        let pde_cfg = Pde2fConfig {
            n_chi: 21,
            n_xi: 21,
            steps_per_interval: 3,
            inventory_grid_points: 81,
            inventory_interpolation: interp,
            ..Pde2fConfig::default()
        };
        let lsmc_cfg = Lsmc2fConfig {
            n_train_paths: 256,
            n_eval_paths: 512,
            n_dual_paths: 32,
            n_inner_dual: 16,
            inventory_grid_points: 81,
            inventory_interpolation: interp,
            ..Lsmc2fConfig::default()
        };

        let pde_det = price_storage_2f_pde(&det_model, &curve, &spec, &pde_cfg).unwrap();
        let lsmc_det = price_storage_2f_lsmc(&det_model, &curve, &spec, &lsmc_cfg).unwrap();
        assert!((pde_det.total_value - intrinsic).abs() < 1e-13);
        assert!(pde_det.extrinsic_value.abs() < 1e-14);
        assert!((lsmc_det.primal_lower - intrinsic).abs() < 1e-13);
        assert!((lsmc_det.dual_upper - intrinsic).abs() < 1e-13);
        assert!(lsmc_det.duality_gap.abs() < 1e-14);
        assert!(lsmc_det.extrinsic_value.abs() < 1e-14);

        // Continuous convergence as sigma_chi, sigma_xi -> 0+
        let pde_tiny = price_storage_2f_pde(&tiny_vol_model, &curve, &spec, &pde_cfg).unwrap();
        let lsmc_tiny = price_storage_2f_lsmc(&tiny_vol_model, &curve, &spec, &lsmc_cfg).unwrap();
        assert!(
            (pde_tiny.total_value - intrinsic).abs() < 5e-4,
            "PDE tiny-vol ({}) vs intrinsic ({intrinsic}) for {interp:?}",
            pde_tiny.total_value
        );
        // LSMC Stage-2 tracks exact continuous inventory (no grid re-interpolation diffusion).
        let intrinsic_cont = price_storage_2f_intrinsic(&spec, &curve, 401, interp).unwrap();
        assert!(
            (lsmc_tiny.primal_lower - intrinsic).abs() < 2e-2
                && (lsmc_tiny.dual_upper - intrinsic_cont).abs() < 2e-2,
            "LSMC tiny-vol (primal={}, dual={}) vs intrinsic (grid81={intrinsic}, cont={intrinsic_cont}) for {interp:?}",
            lsmc_tiny.primal_lower,
            lsmc_tiny.dual_upper
        );
    }

    // Commensurate no-ratchet storage: tiny-vol PDE and LSMC match exact intrinsic to < 2e-4
    let no_ratchet = Storage2fSpec {
        initial_inventory: 1.0,
        ratchets: None,
        terminal_rule: TerminalInventoryRule::ZeroSalvage,
        ..spec
    };
    let intr_nr =
        price_storage_2f_intrinsic(&no_ratchet, &curve, 5, InventoryInterpolation::Linear).unwrap();
    let pde_nr = price_storage_2f_pde(
        &tiny_vol_model,
        &curve,
        &no_ratchet,
        &Pde2fConfig {
            n_chi: 21,
            n_xi: 21,
            steps_per_interval: 3,
            inventory_grid_points: 5,
            ..Pde2fConfig::default()
        },
    )
    .unwrap();
    let lsmc_nr = price_storage_2f_lsmc(
        &tiny_vol_model,
        &curve,
        &no_ratchet,
        &Lsmc2fConfig {
            n_train_paths: 256,
            n_eval_paths: 512,
            n_dual_paths: 32,
            n_inner_dual: 16,
            inventory_grid_points: 5,
            ..Lsmc2fConfig::default()
        },
    )
    .unwrap();
    assert!((pde_nr.total_value - intr_nr).abs() < 2e-4);
    assert!((lsmc_nr.primal_lower - intr_nr).abs() < 2e-4);
    assert!((lsmc_nr.dual_upper - intr_nr).abs() < 2e-4);
}

// ============================================================================
// 4. Limiting Case 1(c): Unconstrained Unit Swing == Exact SchwartzSmith2F European Strip
// ============================================================================

#[test]
fn limit_1c_unconstrained_swing_matches_analytical_schwartz_smith_strip() {
    let ss = SchwartzSmith2F {
        chi0: 0.08,
        xi0: 1.25,
        kappa: 1.4,
        sigma_chi: 0.38,
        mu_xi: 0.04,
        sigma_xi: 0.22,
        rho: 0.45,
    };
    let decision_times = vec![0.25, 0.50, 0.75, 1.00, 1.25];
    let fwds: Vec<f64> = decision_times
        .iter()
        .map(|&t| ss.futures_price(t))
        .collect();
    let curve = flat_zero_seasonal_curve(&decision_times, &fwds);
    let model = SchwartzSmith2fParams::from_schwartz_smith(&ss);
    let rate = 0.035;
    let strike = 3.70;

    let pde_cfg = Pde2fConfig {
        n_chi: 45,
        n_xi: 45,
        steps_per_interval: 5,
        std_devs: 6.0,
        ..Pde2fConfig::default()
    };
    let lsmc_cfg = Lsmc2fConfig {
        n_train_paths: 2048,
        n_eval_paths: 8192,
        n_dual_paths: 256,
        n_inner_dual: 64,
        seed: 777,
        ..Lsmc2fConfig::default()
    };

    for &opt_type in &[OptionType::Call, OptionType::Put] {
        let analytic_strip: f64 = decision_times
            .iter()
            .map(|&t| ss.price_futures_option(t, t, strike, rate, opt_type))
            .sum();

        let spec = Swing2fSpec {
            decision_times: decision_times.clone(),
            q_min: 0.0,
            q_max: 1.0,
            v_min: 0.0,
            v_max: decision_times.len() as f64,
            strike: SwingStrike::Fixed(strike),
            option_type: opt_type,
            discount_rate: rate,
            take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        };

        let pde_rep = price_swing_2f_pde(&model, &curve, &spec, &pde_cfg).unwrap();
        let lsmc_rep = price_swing_2f_lsmc(&model, &curve, &spec, &lsmc_cfg).unwrap();

        let rel_pde = (pde_rep.total_value - analytic_strip).abs() / analytic_strip;
        assert!(
            rel_pde < 4e-3,
            "Unconstrained {opt_type:?} swing PDE ({}) vs analytic strip ({analytic_strip}): rel_err = {rel_pde:.5}",
            pde_rep.total_value
        );
        assert!(
            (lsmc_rep.primal_lower - analytic_strip).abs()
                <= 3.0 * lsmc_rep.primal_std_error + 1e-3,
            "Unconstrained {opt_type:?} swing LSMC primal ({}) +/- {:.4} vs analytic ({analytic_strip})",
            lsmc_rep.primal_lower,
            lsmc_rep.primal_std_error
        );
        assert!(
            analytic_strip >= lsmc_rep.primal_lower - 3.0 * lsmc_rep.primal_std_error
                && analytic_strip <= lsmc_rep.dual_upper + 3.0 * lsmc_rep.dual_std_error,
            "Unconstrained {opt_type:?} strip ({analytic_strip}) outside [{}, {}]",
            lsmc_rep.primal_lower,
            lsmc_rep.dual_upper
        );
    }
}

// ============================================================================
// 5. Limiting Case 1(d): Bang-Bang Theorem (Optimum Attained on {q_min, 0, q_max})
// ============================================================================

#[test]
fn limit_1d_bang_bang_theorem_linear_objective_without_ratchets() {
    let curve = seasonal_gas_curve(&[3.10_f64, 2.80, 3.45, 4.10]);
    let model = SchwartzSmith2fParams {
        kappa_chi: 1.3,
        sigma_chi: 0.35,
        mu_xi_star: 0.02,
        sigma_xi: 0.20,
        rho: -0.25,
    };

    // (a) Multi-exercise swing: pure bang-bang {q_min, q_max} vs 8x fine fractional actions
    let swing_spec = Swing2fSpec {
        decision_times: vec![0.25, 0.50, 0.75, 1.00, 1.25],
        q_min: 0.2,
        q_max: 1.2,
        v_min: 2.0, // = 5*0.2 + 1*(1.2 - 0.2) -> exact integer multiple of dq = 1.0
        v_max: 4.0, // = 5*0.2 + 3*(1.2 - 0.2) -> exact integer multiple of dq = 1.0
        strike: SwingStrike::Fixed(3.35),
        option_type: OptionType::Call,
        discount_rate: 0.03,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
    };
    let cfg_bb = Pde2fConfig {
        n_chi: 25,
        n_xi: 25,
        steps_per_interval: 3,
        volume_substeps_per_step: 1,
        ..Pde2fConfig::default()
    };
    let cfg_fine = Pde2fConfig {
        volume_substeps_per_step: 8,
        ..cfg_bb
    };
    let swing_bb = price_swing_2f_pde(&model, &curve, &swing_spec, &cfg_bb).unwrap();
    let swing_fine = price_swing_2f_pde(&model, &curve, &swing_spec, &cfg_fine).unwrap();
    assert!(
        (swing_bb.total_value - swing_fine.total_value).abs() < 1e-11,
        "Swing bang-bang theorem violated: bb={} vs fine={}",
        swing_bb.total_value,
        swing_fine.total_value
    );

    // (b) Gas storage without ratchets on commensurate capacity grid (K = 4, q_in = q_out = 1.0):
    //     actions restricted to {-1, 0, +1} match 4x subdivided fractional actions identically!
    let storage_spec = Storage2fSpec {
        decision_times: vec![0.25, 0.50, 0.75, 1.00],
        max_capacity: 4.0,
        initial_inventory: 2.0,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: None,
        injection_loss: 0.01,
        withdrawal_loss: 0.01,
        injection_fee: 0.03,
        withdrawal_fee: 0.02,
        discount_rate: 0.03,
        terminal_rule: TerminalInventoryRule::ZeroSalvage,
    };
    let st_bb_cfg = Pde2fConfig {
        n_chi: 25,
        n_xi: 25,
        steps_per_interval: 3,
        inventory_grid_points: 5, // {0, 1, 2, 3, 4} -> actions strictly in {-1, 0, +1}
        inventory_interpolation: InventoryInterpolation::Linear,
        ..Pde2fConfig::default()
    };
    let st_fine_cfg = Pde2fConfig {
        inventory_grid_points: 21, // step 0.2 -> allows fractional intermediate actions
        ..st_bb_cfg
    };
    let st_bb = price_storage_2f_pde(&model, &curve, &storage_spec, &st_bb_cfg).unwrap();
    let st_fine = price_storage_2f_pde(&model, &curve, &storage_spec, &st_fine_cfg).unwrap();
    assert!(
        (st_bb.total_value - st_fine.total_value).abs() < 1e-11,
        "Storage bang-bang theorem violated: bb={} vs fine={}",
        st_bb.total_value,
        st_fine.total_value
    );
}

// ============================================================================
// 6. Test 2: 2D HV-ADI PDE vs Two-Pass LSMC Primal + Martingale Dual Parity
// ============================================================================

#[test]
fn pde_vs_lsmc_primal_dual_parity_seasonal_storage_with_ratchets_and_losses() {
    // Seasonal summer-winter natural gas forward curve (cheap summer, expensive winter)
    let curve = seasonal_gas_curve(&[2.75_f64, 2.55, 3.45, 4.35]);
    let model = SchwartzSmith2fParams {
        kappa_chi: 1.8,
        sigma_chi: 0.40,
        mu_xi_star: 0.03,
        sigma_xi: 0.22,
        rho: 0.35,
    };
    let spec = Storage2fSpec {
        decision_times: (1..=8).map(|m| (m as f64) * 0.125).collect(),
        max_capacity: 4.0,
        initial_inventory: 1.5,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: Some(sample_ratchets()),
        injection_loss: 0.02,
        withdrawal_loss: 0.015,
        injection_fee: 0.05,
        withdrawal_fee: 0.04,
        discount_rate: 0.04,
        terminal_rule: TerminalInventoryRule::TargetPenalty {
            target_inventory: 1.0,
            shortfall_penalty_per_unit: 0.4,
            shortfall_spot_multiplier: 1.25,
            excess_penalty_per_unit: 0.15,
            excess_spot_multiplier: 0.0,
        },
    };

    for &interp in &[
        InventoryInterpolation::Linear,
        InventoryInterpolation::MonotoneCubic,
    ] {
        let pde_cfg = Pde2fConfig {
            n_chi: 35,
            n_xi: 35,
            steps_per_interval: 4,
            inventory_grid_points: 81,
            inventory_interpolation: interp,
            ..Pde2fConfig::default()
        };
        let lsmc_cfg = Lsmc2fConfig {
            n_train_paths: 4096,
            n_eval_paths: 8192,
            n_dual_paths: 256,
            n_inner_dual: 64,
            seed: 1001,
            inventory_grid_points: 81,
            inventory_interpolation: interp,
            ..Lsmc2fConfig::default()
        };

        let pde = price_storage_2f_pde(&model, &curve, &spec, &pde_cfg).unwrap();
        let lsmc = price_storage_2f_lsmc(&model, &curve, &spec, &lsmc_cfg).unwrap();

        // Intrinsic + extrinsic decomposition
        assert!((pde.total_value - (pde.intrinsic_value + pde.extrinsic_value)).abs() < 1e-13);
        assert!(
            pde.extrinsic_value > 0.04,
            "expected positive extrinsic optionality"
        );
        assert!((pde.intrinsic_value - lsmc.intrinsic_value).abs() < 1e-13);

        // Certified primal-dual enclosure around 2D HV-ADI PDE price:
        // primal_lower - 2.5 SE <= pde_value <= dual_upper + 2.5 SE
        let lo_bound = lsmc.primal_lower - 2.5 * lsmc.primal_std_error;
        let hi_bound = lsmc.dual_upper + 2.5 * lsmc.dual_std_error;
        assert!(
            pde.total_value >= lo_bound && pde.total_value <= hi_bound,
            "Storage ({interp:?}): PDE={} not enclosed in [{lo_bound}, {hi_bound}] (primal={}±{}, dual={}±{})",
            pde.total_value,
            lsmc.primal_lower,
            lsmc.primal_std_error,
            lsmc.dual_upper,
            lsmc.dual_std_error
        );
        let rel_gap = (pde.total_value - lsmc.primal_lower).abs() / pde.total_value.abs().max(1.0);
        assert!(
            rel_gap < 0.015,
            "Storage ({interp:?}): |PDE - primal_lower| / PDE = {rel_gap:.4} (PDE={}, primal={}, dual={}, gap={})",
            pde.total_value,
            lsmc.primal_lower,
            lsmc.dual_upper,
            lsmc.duality_gap
        );
    }
}

#[test]
fn pde_vs_lsmc_primal_dual_parity_constrained_and_indexed_swing() {
    let curve = seasonal_gas_curve(&[3.05_f64, 2.85, 3.40, 4.10]);
    let model = SchwartzSmith2fParams {
        kappa_chi: 1.5,
        sigma_chi: 0.36,
        mu_xi_star: 0.02,
        sigma_xi: 0.24,
        rho: -0.30,
    };
    let pde_cfg = Pde2fConfig {
        n_chi: 35,
        n_xi: 35,
        steps_per_interval: 4,
        ..Pde2fConfig::default()
    };
    let lsmc_cfg = Lsmc2fConfig {
        n_train_paths: 4096,
        n_eval_paths: 8192,
        n_dual_paths: 256,
        n_inner_dual: 64,
        seed: 2025,
        ..Lsmc2fConfig::default()
    };

    // Case A: Constrained fixed-strike swing with hard take-or-pay bounds
    let fixed_swing = Swing2fSpec {
        decision_times: vec![0.20, 0.40, 0.60, 0.80, 1.00, 1.20],
        q_min: 0.0,
        q_max: 1.0,
        v_min: 2.0,
        v_max: 4.0,
        strike: SwingStrike::Fixed(3.30),
        option_type: OptionType::Call,
        discount_rate: 0.03,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
    };
    let pde_a = price_swing_2f_pde(&model, &curve, &fixed_swing, &pde_cfg).unwrap();
    let lsmc_a = price_swing_2f_lsmc(&model, &curve, &fixed_swing, &lsmc_cfg).unwrap();
    assert!(
        pde_a.total_value >= lsmc_a.primal_lower - 2.5 * lsmc_a.primal_std_error - 0.02
            && pde_a.total_value <= lsmc_a.dual_upper + 2.5 * lsmc_a.dual_std_error + 0.02,
        "Fixed swing PDE={} vs [{}, {}] (SEs: {}, {})",
        pde_a.total_value,
        lsmc_a.primal_lower,
        lsmc_a.dual_upper,
        lsmc_a.primal_std_error,
        lsmc_a.dual_std_error
    );
    assert!(
        (pde_a.total_value - lsmc_a.primal_lower).abs() / pde_a.total_value.abs().max(1.0) < 0.025,
        "Fixed swing |PDE - primal_lower| too large: {} vs {}",
        pde_a.total_value,
        lsmc_a.primal_lower
    );

    // Case B: Forward-indexed strike swing with soft take-or-pay shortfall penalty
    let indexed_swing = Swing2fSpec {
        decision_times: vec![0.25, 0.50, 0.75, 1.00],
        q_min: 0.0,
        q_max: 1.0,
        v_min: 2.0,
        v_max: 3.0,
        strike: SwingStrike::IndexedForward {
            tenor_offset: 0.25,
            multiplier: 0.98,
            spread: 0.05,
        },
        option_type: OptionType::Call,
        discount_rate: 0.03,
        take_or_pay_penalty: TakeOrPayPenalty::LinearShortfall {
            fixed_penalty: 0.35,
            spot_multiplier: 0.25,
        },
    };
    let pde_b = price_swing_2f_pde(&model, &curve, &indexed_swing, &pde_cfg).unwrap();
    let lsmc_b = price_swing_2f_lsmc(&model, &curve, &indexed_swing, &lsmc_cfg).unwrap();
    assert!(
        pde_b.total_value >= lsmc_b.primal_lower - 2.5 * lsmc_b.primal_std_error - 0.02
            && pde_b.total_value <= lsmc_b.dual_upper + 2.5 * lsmc_b.dual_std_error + 0.02,
        "Indexed swing PDE={} vs [{}, {}]",
        pde_b.total_value,
        lsmc_b.primal_lower,
        lsmc_b.dual_upper
    );
    assert!(
        (pde_b.total_value - lsmc_b.primal_lower).abs() / pde_b.total_value.abs().max(1.0) < 0.03
    );
}

// ============================================================================
// 7. Test 3: Full <T: Real> Dual, Dual2, TapeVar AD vs Central FD & IFT Pullback
// ============================================================================

#[test]
fn ad_dual_dual2_tapevar_vs_central_fd_pde_and_lsmc() {
    // 8 active inputs: [F0, F1, F2, F3, kappa_chi, sigma_chi, sigma_xi, rho]
    let x0 = [3.00_f64, 2.70, 3.35, 4.15, 1.50, 0.38, 0.22, 0.30];

    let storage_spec_base = Storage2fSpec {
        decision_times: vec![0.25, 0.50, 0.75, 1.00],
        max_capacity: 4.0,
        initial_inventory: 1.2,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: Some(sample_ratchets()),
        injection_loss: 0.02,
        withdrawal_loss: 0.01,
        injection_fee: 0.05,
        withdrawal_fee: 0.04,
        discount_rate: 0.03,
        terminal_rule: TerminalInventoryRule::TargetPenalty {
            target_inventory: 1.0,
            shortfall_penalty_per_unit: 0.3,
            shortfall_spot_multiplier: 1.0,
            excess_penalty_per_unit: 0.1,
            excess_spot_multiplier: 0.0,
        },
    };
    let pde_cfg = Pde2fConfig {
        n_chi: 21,
        n_xi: 21,
        steps_per_interval: 3,
        inventory_grid_points: 13,
        inventory_interpolation: InventoryInterpolation::Linear,
        ..Pde2fConfig::default()
    };

    let eval_storage_pde = |v: &[f64; 8]| -> f64 {
        let curve = seasonal_gas_curve(&v[0..4]);
        let model = SchwartzSmith2fParams {
            kappa_chi: v[4],
            sigma_chi: v[5],
            mu_xi_star: 0.02,
            sigma_xi: v[6],
            rho: v[7],
        };
        price_storage_2f_pde(&model, &curve, &storage_spec_base, &pde_cfg)
            .unwrap()
            .total_value
    };

    // Dual<8> forward AD on PDE
    let x_dual: [Dual<8>; 8] = std::array::from_fn(|i| Dual::variable(x0[i], i));
    let curve_d = seasonal_gas_curve(&x_dual[0..4]);
    let model_d = SchwartzSmith2fParams {
        kappa_chi: x_dual[4],
        sigma_chi: x_dual[5],
        mu_xi_star: Dual::from_value(0.02),
        sigma_xi: x_dual[6],
        rho: x_dual[7],
    };
    let spec_d = storage_spec_base.map_real(Dual::from_value);
    let rep_d = price_storage_2f_pde(&model_d, &curve_d, &spec_d, &pde_cfg).unwrap();

    // TapeVar reverse AD on PDE
    let (tape_val, tape_grad) = TapeScope::value_and_gradient(&x0, |vars| {
        let curve_t = seasonal_gas_curve(&vars[0..4]);
        let model_t = SchwartzSmith2fParams {
            kappa_chi: vars[4],
            sigma_chi: vars[5],
            mu_xi_star: TapeVar::from_f64(0.02),
            sigma_xi: vars[6],
            rho: vars[7],
        };
        let spec_t = storage_spec_base.map_real(TapeVar::from_f64);
        price_storage_2f_pde(&model_t, &curve_t, &spec_t, &pde_cfg)
            .unwrap()
            .total_value
    });

    assert!((rep_d.total_value.val - tape_val).abs() < 1e-12);
    for i in 0..8 {
        assert!(
            (rep_d.total_value.d[i] - tape_grad[i]).abs() < 1e-10,
            "PDE Dual vs TapeVar mismatch at input {i}: {} vs {}",
            rep_d.total_value.d[i],
            tape_grad[i]
        );
        // Central FD check for 1st derivative
        let h = 1e-5;
        let mut up = x0;
        let mut dn = x0;
        up[i] += h;
        dn[i] -= h;
        let fd1 = (eval_storage_pde(&up) - eval_storage_pde(&dn)) / (2.0 * h);
        let tol1 = 5e-4 * fd1.abs().max(1.0);
        assert!(
            (rep_d.total_value.d[i] - fd1).abs() <= tol1,
            "PDE Dual vs FD mismatch at input {i}: ad={} vs fd={fd1}",
            rep_d.total_value.d[i]
        );
    }

    // Dual2<4> 2nd-order AD on smooth PDE sensitivities w.r.t. (F3, kappa_chi, sigma_chi, sigma_xi)
    let idxs = [3usize, 4, 5, 6];
    let mut x_d2: [Dual2<4>; 8] = std::array::from_fn(|i| Dual2::from_value(x0[i]));
    for (lane, &idx) in idxs.iter().enumerate() {
        x_d2[idx] = Dual2::variable(x0[idx], lane);
    }
    let curve_d2 = seasonal_gas_curve(&x_d2[0..4]);
    let model_d2 = SchwartzSmith2fParams {
        kappa_chi: x_d2[4],
        sigma_chi: x_d2[5],
        mu_xi_star: Dual2::from_value(0.02),
        sigma_xi: x_d2[6],
        rho: x_d2[7],
    };
    let spec_d2 = storage_spec_base.map_real(Dual2::from_value);
    let rep_d2 = price_storage_2f_pde(&model_d2, &curve_d2, &spec_d2, &pde_cfg).unwrap();
    let v0 = eval_storage_pde(&x0);
    for (lane, &idx) in idxs.iter().enumerate() {
        assert!((rep_d2.total_value.d1[lane] - rep_d.total_value.d[idx]).abs() < 1e-11);
        let h = 1e-4;
        let mut up = x0;
        let mut dn = x0;
        up[idx] += h;
        dn[idx] -= h;
        let fd2 = (eval_storage_pde(&up) - 2.0 * v0 + eval_storage_pde(&dn)) / (h * h);
        let ad2 = rep_d2.total_value.d2[lane][lane];
        let tol2 = 5e-3 * fd2.abs().max(1.0);
        assert!(
            (ad2 - fd2).abs() <= tol2,
            "PDE Dual2 diagonal Hessian mismatch at input {idx}: ad2={ad2} vs fd2={fd2}"
        );
    }

    // Two-pass LSMC Danskin AD: exact Dual<8> == TapeVar parity and sign/magnitude consistency with PDE!
    let lsmc_cfg = Lsmc2fConfig {
        n_train_paths: 1024,
        n_eval_paths: 2048,
        n_dual_paths: 64,
        n_inner_dual: 16,
        seed: 55,
        inventory_grid_points: 13,
        inventory_interpolation: InventoryInterpolation::Linear,
        ..Lsmc2fConfig::default()
    };
    let lsmc_d = price_storage_2f_lsmc(&model_d, &curve_d, &spec_d, &lsmc_cfg).unwrap();
    let (lsmc_t_val, lsmc_t_grad) = TapeScope::value_and_gradient(&x0, |vars| {
        let curve_t = seasonal_gas_curve(&vars[0..4]);
        let model_t = SchwartzSmith2fParams {
            kappa_chi: vars[4],
            sigma_chi: vars[5],
            mu_xi_star: TapeVar::from_f64(0.02),
            sigma_xi: vars[6],
            rho: vars[7],
        };
        let spec_t = storage_spec_base.map_real(TapeVar::from_f64);
        price_storage_2f_lsmc(&model_t, &curve_t, &spec_t, &lsmc_cfg)
            .unwrap()
            .primal_lower
    });
    assert!((lsmc_d.primal_lower.val - lsmc_t_val).abs() < 1e-12);
    for i in 0..8 {
        assert!(
            (lsmc_d.primal_lower.d[i] - lsmc_t_grad[i]).abs() < 1e-10,
            "LSMC Danskin Dual vs TapeVar mismatch at input {i}: {} vs {}",
            lsmc_d.primal_lower.d[i],
            lsmc_t_grad[i]
        );
    }
    // Check LSMC Danskin Dual2 compiles and matches Dual 1st derivatives identically
    let lsmc_d2 = price_storage_2f_lsmc(&model_d2, &curve_d2, &spec_d2, &lsmc_cfg).unwrap();
    for (lane, &idx) in idxs.iter().enumerate() {
        assert!((lsmc_d2.primal_lower.d1[lane] - lsmc_d.primal_lower.d[idx]).abs() < 1e-11);
        assert!(lsmc_d2.primal_lower.d2[lane][lane].is_finite());
        assert!(lsmc_d2.dual_upper.d1[lane].is_finite());
    }
    // Verify LSMC Danskin futures pillar & vega sensitivities agree with PDE sensitivities
    for i in [0usize, 1, 2, 3, 5, 6] {
        let pde_g = rep_d.total_value.d[i];
        let lsmc_g = lsmc_d.primal_lower.d[i];
        assert!(
            (lsmc_g - pde_g).abs() <= 0.15 * pde_g.abs().max(1.0),
            "LSMC Danskin grad[{i}] ({lsmc_g}) diverged from PDE grad ({pde_g})"
        );
    }
}

#[test]
fn calibrated_schwartz_smith_ift_pullback_matches_recalibration_central_fd() {
    // Generate exact synthetic market quotes from a known interior SchwartzSmith2F model
    let truth = SchwartzSmith2F {
        chi0: 0.12,
        xi0: 1.25,
        kappa: 1.35,
        sigma_chi: 0.38,
        mu_xi: 0.03,
        sigma_xi: 0.21,
        rho: 0.30,
    };
    let market_times = vec![0.25, 1.00, 3.00];
    let market_futures: Vec<f64> = market_times
        .iter()
        .map(|&t| truth.futures_price(t))
        .collect();
    let option_times = vec![0.50, 1.00, 1.50];
    let option_maturities = vec![0.75, 1.50, 3.00];
    let market_variances: Vec<f64> = option_times
        .iter()
        .zip(&option_maturities)
        .map(|(&t, &m)| truth.log_futures_variance(t, m))
        .collect();

    let initial = SchwartzSmith2F {
        chi0: 0.05,
        xi0: 1.15,
        kappa: 1.0,
        sigma_chi: 0.30,
        mu_xi: 0.03,
        sigma_xi: 0.18,
        rho: 0.10,
    };
    let cal = CalibratedSchwartzSmith2F::calibrate_typed(
        &market_times,
        &market_futures,
        &option_times,
        &option_maturities,
        &market_variances,
        initial,
    )
    .unwrap();

    let swing_spec = Swing2fSpec {
        decision_times: vec![0.25, 0.50, 0.75, 1.00],
        q_min: 0.0,
        q_max: 1.0,
        v_min: 1.0,
        v_max: 3.0,
        strike: SwingStrike::Fixed(3.75),
        option_type: OptionType::Call,
        discount_rate: 0.03,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
    };
    let storage_spec = Storage2fSpec {
        decision_times: vec![0.25, 0.50, 0.75, 1.00],
        max_capacity: 3.0,
        initial_inventory: 1.0,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: None,
        injection_loss: 0.01,
        withdrawal_loss: 0.01,
        injection_fee: 0.02,
        withdrawal_fee: 0.02,
        discount_rate: 0.03,
        terminal_rule: TerminalInventoryRule::ZeroSalvage,
    };
    let pde_cfg = Pde2fConfig {
        n_chi: 21,
        n_xi: 21,
        steps_per_interval: 3,
        inventory_grid_points: 13,
        ..Pde2fConfig::default()
    };

    let swing_report =
        price_calibrated_swing_2f_pde_with_quote_risk(&cal, &swing_spec, &pde_cfg).unwrap();
    let storage_report =
        price_calibrated_storage_2f_pde_with_quote_risk(&cal, &storage_spec, &pde_cfg).unwrap();
    assert_eq!(
        swing_report.futures_quote_deltas.len(),
        market_futures.len()
    );
    assert_eq!(
        swing_report.variance_quote_deltas.len(),
        market_variances.len()
    );
    assert_eq!(
        storage_report.quote_deltas.len(),
        market_futures.len() + market_variances.len()
    );

    // Bump-and-recalibrate central FD verification for BOTH futures & variance quotes on swing
    for k in 0..market_futures.len() {
        let h = 1e-4;
        let mut fut_up = market_futures.clone();
        let mut fut_dn = market_futures.clone();
        fut_up[k] += h;
        fut_dn[k] -= h;
        let cal_up = CalibratedSchwartzSmith2F::calibrate_typed(
            &market_times,
            &fut_up,
            &option_times,
            &option_maturities,
            &market_variances,
            cal.model,
        )
        .unwrap();
        let cal_dn = CalibratedSchwartzSmith2F::calibrate_typed(
            &market_times,
            &fut_dn,
            &option_times,
            &option_maturities,
            &market_variances,
            cal.model,
        )
        .unwrap();
        let v_up = price_calibrated_swing_2f_pde_with_quote_risk(&cal_up, &swing_spec, &pde_cfg)
            .unwrap()
            .value;
        let v_dn = price_calibrated_swing_2f_pde_with_quote_risk(&cal_dn, &swing_spec, &pde_cfg)
            .unwrap()
            .value;
        let fd = (v_up - v_dn) / (2.0 * h);
        let ad = swing_report.futures_quote_deltas[k];
        assert!(
            (ad - fd).abs() <= 2e-3 * fd.abs().max(1.0),
            "Swing IFT futures quote delta[{k}] mismatch: ad={ad} vs fd={fd}"
        );
    }

    for k in 0..market_variances.len() {
        let h = 1e-5;
        let mut var_up = market_variances.clone();
        let mut var_dn = market_variances.clone();
        var_up[k] += h;
        var_dn[k] -= h;
        let cal_up = CalibratedSchwartzSmith2F::calibrate_typed(
            &market_times,
            &market_futures,
            &option_times,
            &option_maturities,
            &var_up,
            cal.model,
        )
        .unwrap();
        let cal_dn = CalibratedSchwartzSmith2F::calibrate_typed(
            &market_times,
            &market_futures,
            &option_times,
            &option_maturities,
            &var_dn,
            cal.model,
        )
        .unwrap();
        let v_up = price_calibrated_swing_2f_pde_with_quote_risk(&cal_up, &swing_spec, &pde_cfg)
            .unwrap()
            .value;
        let v_dn = price_calibrated_swing_2f_pde_with_quote_risk(&cal_dn, &swing_spec, &pde_cfg)
            .unwrap()
            .value;
        let fd = (v_up - v_dn) / (2.0 * h);
        let ad = swing_report.variance_quote_deltas[k];
        assert!(
            (ad - fd).abs() <= 5e-3 * fd.abs().max(1.0),
            "Swing IFT variance quote delta[{k}] mismatch: ad={ad} vs fd={fd}"
        );
    }

    // Also verify LSMC pullback helpers return finite quote deltas consistent with PDE
    let lsmc_cfg = Lsmc2fConfig {
        n_train_paths: 512,
        n_eval_paths: 1024,
        n_dual_paths: 32,
        n_inner_dual: 16,
        inventory_grid_points: 13,
        ..Lsmc2fConfig::default()
    };
    let lsmc_st_q =
        price_calibrated_storage_2f_lsmc_with_quote_risk(&cal, &storage_spec, &lsmc_cfg).unwrap();
    let lsmc_sw_q =
        price_calibrated_swing_2f_lsmc_with_quote_risk(&cal, &swing_spec, &lsmc_cfg).unwrap();
    assert!(lsmc_st_q.quote_deltas.iter().all(|x| x.is_finite()));
    assert!(lsmc_sw_q.quote_deltas.iter().all(|x| x.is_finite()));
}

// ============================================================================
// 8. Failure Contracts, Validation Guards & TapeScope::rollback_on_err Hygiene
// ============================================================================

#[test]
fn failure_contracts_and_tape_scope_rollback_on_err() {
    let curve = seasonal_gas_curve(&[3.0_f64, 2.8, 3.3, 4.0]);
    let good_model = SchwartzSmith2fParams {
        kappa_chi: 1.5,
        sigma_chi: 0.35,
        mu_xi_star: 0.02,
        sigma_xi: 0.20,
        rho: 0.25,
    };
    let good_storage = Storage2fSpec {
        decision_times: vec![0.25, 0.50, 0.75, 1.00],
        max_capacity: 4.0,
        initial_inventory: 1.0,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: None,
        injection_loss: 0.01,
        withdrawal_loss: 0.01,
        injection_fee: 0.02,
        withdrawal_fee: 0.02,
        discount_rate: 0.03,
        terminal_rule: TerminalInventoryRule::ZeroSalvage,
    };
    let good_swing = Swing2fSpec {
        decision_times: vec![0.25, 0.50, 0.75, 1.00],
        q_min: 0.0,
        q_max: 1.0,
        v_min: 1.0,
        v_max: 3.0,
        strike: SwingStrike::Fixed(3.2),
        option_type: OptionType::Call,
        discount_rate: 0.03,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
    };

    // 1. Model validation: |rho| >= 1, negative kappa/sigma, NaN derivative lanes
    let bad_rho = SchwartzSmith2fParams {
        rho: 1.0,
        ..good_model
    };
    assert!(matches!(
        price_storage_2f_pde(&bad_rho, &curve, &good_storage, &Pde2fConfig::default()),
        Err(StorageSwing2fError::InvalidInput(_))
    ));
    let bad_dual_lane = SchwartzSmith2fParams {
        kappa_chi: Dual::<1> {
            val: 1.5,
            d: [f64::NAN],
        },
        sigma_chi: Dual::from_value(0.35),
        mu_xi_star: Dual::from_value(0.0),
        sigma_xi: Dual::from_value(0.20),
        rho: Dual::from_value(0.25),
    };
    assert!(matches!(
        bad_dual_lane.log_spot_variance(Dual::from_value(0.5)),
        Err(StorageSwing2fError::InvalidInput(_))
    ));

    // 2. Ratchet validation: non-increasing inventory / negative rates
    let bad_ratchet = Storage2fSpec {
        ratchets: Some(vec![
            StorageRatchetPoint {
                inventory: 2.0,
                max_injection: 1.0,
                max_withdrawal: 1.0,
            },
            StorageRatchetPoint {
                inventory: 1.0,
                max_injection: 0.5,
                max_withdrawal: 1.0,
            },
        ]),
        ..good_storage.clone()
    };
    assert!(matches!(
        price_storage_2f_pde(&good_model, &curve, &bad_ratchet, &Pde2fConfig::default()),
        Err(StorageSwing2fError::InvalidRatchet(_))
    ));

    // 3. Grid / MC validation: theta < 0.5, n_chi < 5, n_train_paths < 16
    let bad_pde = Pde2fConfig {
        theta: 0.45,
        ..Pde2fConfig::default()
    };
    assert!(matches!(
        price_storage_2f_pde(&good_model, &curve, &good_storage, &bad_pde),
        Err(StorageSwing2fError::InvalidGrid(_))
    ));
    let bad_lsmc = Lsmc2fConfig {
        n_train_paths: 8,
        ..Lsmc2fConfig::default()
    };
    assert!(matches!(
        price_swing_2f_lsmc(&good_model, &curve, &good_swing, &bad_lsmc),
        Err(StorageSwing2fError::InvalidGrid(_))
    ));

    // 4. Infeasible constraints: initial_inventory > max_capacity, v_min > M * q_max
    let bad_inv = Storage2fSpec {
        initial_inventory: 5.0,
        ..good_storage.clone()
    };
    assert!(matches!(
        price_storage_2f_pde(&good_model, &curve, &bad_inv, &Pde2fConfig::default()),
        Err(StorageSwing2fError::InfeasibleConstraint(_))
    ));
    let bad_swing_vol = Swing2fSpec {
        v_min: 5.0,
        v_max: 6.0,
        ..good_swing.clone()
    };
    assert!(matches!(
        price_swing_2f_pde(&good_model, &curve, &bad_swing_vol, &Pde2fConfig::default()),
        Err(StorageSwing2fError::InfeasibleConstraint(_))
    ));

    // 5. TapeScope::rollback_on_err zero-leak verification!
    let guard = TapeScope::guard_with_capacity(4096);
    let f0 = TapeScope::with_active(|t| t.input(3.0));
    let f1 = TapeScope::with_active(|t| t.input(2.8));
    let f2 = TapeScope::with_active(|t| t.input(3.4));
    let f3 = TapeScope::with_active(|t| t.input(4.1));
    let kappa_v = TapeScope::with_active(|t| t.input(1.5));
    let sig_chi_v = TapeScope::with_active(|t| t.input(0.35));
    let sig_xi_v = TapeScope::with_active(|t| t.input(0.20));
    let rho_bad = TapeScope::with_active(|t| t.input(1.05));

    // Record one legitimate operation to ensure prefix is preserved intact
    let prefix_out = f0 * kappa_v + f1;
    let ops_before = TapeScope::with_active(|t| t.ops.len());

    let curve_t = seasonal_gas_curve(&[f0, f1, f2, f3]);
    let ops_after_curve = TapeScope::with_active(|t| t.ops.len());
    assert!(ops_after_curve >= ops_before);

    // Trigger error inside storage PDE, swing PDE, storage LSMC, and spot_price after partial work
    let bad_model_t = SchwartzSmith2fParams {
        kappa_chi: kappa_v,
        sigma_chi: sig_chi_v,
        mu_xi_star: TapeVar::from_f64(0.0),
        sigma_xi: sig_xi_v,
        rho: rho_bad,
    };
    let good_model_t = SchwartzSmith2fParams {
        rho: TapeVar::from_f64(0.3),
        ..bad_model_t
    };
    let storage_t = good_storage.map_real(TapeVar::from_f64);
    let swing_t = good_swing.map_real(TapeVar::from_f64);

    assert!(
        price_storage_2f_pde(&bad_model_t, &curve_t, &storage_t, &Pde2fConfig::default()).is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_after_curve);

    assert!(price_swing_2f_pde(&bad_model_t, &curve_t, &swing_t, &Pde2fConfig::default()).is_err());
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_after_curve);

    assert!(
        price_storage_2f_lsmc(&bad_model_t, &curve_t, &storage_t, &Lsmc2fConfig::default())
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_after_curve);

    // Also trigger error AFTER curve evaluation pushes ops (invalid NaN time/state on spot_price,
    // and curve with a non-positive/NaN pillar evaluated partway through decision_times)
    let bad_curve_t = CommodityFuturesCurve {
        times: vec![TapeVar::from_f64(0.25), TapeVar::from_f64(0.50)],
        log_base_forwards: vec![f0.ln(), TapeVar::from_f64(f64::NAN)],
        seasonal: SeasonalParams {
            a1: TapeVar::zero(),
            b1: TapeVar::zero(),
            a2: TapeVar::zero(),
            b2: TapeVar::zero(),
        },
    };
    let ops_ckpt = TapeScope::with_active(|t| t.ops.len());
    assert!(
        price_storage_2f_pde(
            &good_model_t,
            &bad_curve_t,
            &storage_t,
            &Pde2fConfig::default()
        )
        .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.ops.len()),
        ops_ckpt,
        "TapeScope::rollback_on_err leaked tape ops after partial curve evaluation!"
    );

    // Verify original prefix gradient is still 100% intact
    let grad = TapeScope::try_gradient_from(prefix_out).unwrap();
    assert!((grad.gradient(f0) - 1.5).abs() < 1e-14);
    assert!((grad.gradient(kappa_v) - 3.0).abs() < 1e-14);
    assert!((grad.gradient(f1) - 1.0).abs() < 1e-14);
    drop(guard);
}

#[test]
fn indexed_swing_and_monotone_cubic_ad_plus_t0_and_odd_path_edge_cases() {
    // 1. Indexed-forward swing Dual / Dual2 / TapeVar AD vs central FD
    let x0 = [3.10_f64, 2.85, 3.40, 4.10, 1.40, 0.36, 0.22, -0.20];
    let swing_spec = Swing2fSpec {
        decision_times: vec![0.0, 0.25, 0.50, 0.75],
        q_min: 0.0,
        q_max: 1.0,
        v_min: 1.0,
        v_max: 3.0,
        strike: SwingStrike::IndexedForward {
            tenor_offset: 0.25,
            multiplier: 0.96,
            spread: 0.04,
        },
        option_type: OptionType::Call,
        discount_rate: 0.03,
        take_or_pay_penalty: TakeOrPayPenalty::LinearShortfall {
            fixed_penalty: 0.25,
            spot_multiplier: 0.20,
        },
    };
    let pde_cfg_even = Pde2fConfig {
        n_chi: 20, // even grid exercises origin interpolation & exact t0 = 0 handling
        n_xi: 20,
        steps_per_interval: 3,
        ..Pde2fConfig::default()
    };
    let eval_sw = |v: &[f64; 8]| {
        let c = seasonal_gas_curve(&v[0..4]);
        let m = SchwartzSmith2fParams {
            kappa_chi: v[4],
            sigma_chi: v[5],
            mu_xi_star: 0.01,
            sigma_xi: v[6],
            rho: v[7],
        };
        price_swing_2f_pde(&m, &c, &swing_spec, &pde_cfg_even)
            .unwrap()
            .total_value
    };
    let xd: [Dual<8>; 8] = std::array::from_fn(|i| Dual::variable(x0[i], i));
    let rep_d = price_swing_2f_pde(
        &SchwartzSmith2fParams {
            kappa_chi: xd[4],
            sigma_chi: xd[5],
            mu_xi_star: Dual::from_value(0.01),
            sigma_xi: xd[6],
            rho: xd[7],
        },
        &seasonal_gas_curve(&xd[0..4]),
        &swing_spec.map_real(Dual::from_value),
        &pde_cfg_even,
    )
    .unwrap();
    let (tv, tg) = TapeScope::value_and_gradient(&x0, |vars| {
        price_swing_2f_pde(
            &SchwartzSmith2fParams {
                kappa_chi: vars[4],
                sigma_chi: vars[5],
                mu_xi_star: TapeVar::from_f64(0.01),
                sigma_xi: vars[6],
                rho: vars[7],
            },
            &seasonal_gas_curve(&vars[0..4]),
            &swing_spec.map_real(TapeVar::from_f64),
            &pde_cfg_even,
        )
        .unwrap()
        .total_value
    });
    assert!((rep_d.total_value.val - tv).abs() < 1e-12);
    for i in 0..8 {
        assert!((rep_d.total_value.d[i] - tg[i]).abs() < 1e-10);
        let h = 1e-5;
        let (mut up, mut dn) = (x0, x0);
        up[i] += h;
        dn[i] -= h;
        let fd = (eval_sw(&up) - eval_sw(&dn)) / (2.0 * h);
        assert!(
            (rep_d.total_value.d[i] - fd).abs() <= 5e-4 * fd.abs().max(1.0),
            "Indexed swing AD[{i}]={} vs FD={fd}",
            rep_d.total_value.d[i]
        );
    }

    // 2. MonotoneCubic storage AD (Dual == TapeVar vs FD) + t0 = 0 + LiquidateAtSpot + odd MC paths
    let st_spec = Storage2fSpec {
        decision_times: vec![0.0, 0.25, 0.50, 0.75],
        max_capacity: 4.0,
        initial_inventory: 1.5,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: Some(sample_ratchets()),
        injection_loss: 0.015,
        withdrawal_loss: 0.01,
        injection_fee: 0.03,
        withdrawal_fee: 0.02,
        discount_rate: 0.03,
        terminal_rule: TerminalInventoryRule::LiquidateAtSpot,
    };
    let pde_cubic = Pde2fConfig {
        n_chi: 20,
        n_xi: 20,
        steps_per_interval: 3,
        inventory_grid_points: 25,
        inventory_interpolation: InventoryInterpolation::MonotoneCubic,
        ..Pde2fConfig::default()
    };
    let st_d = price_storage_2f_pde(
        &SchwartzSmith2fParams {
            kappa_chi: xd[4],
            sigma_chi: xd[5],
            mu_xi_star: Dual::from_value(0.01),
            sigma_xi: xd[6],
            rho: xd[7],
        },
        &seasonal_gas_curve(&xd[0..4]),
        &st_spec.map_real(Dual::from_value),
        &pde_cubic,
    )
    .unwrap();
    let (stv, stg) = TapeScope::value_and_gradient(&x0, |vars| {
        price_storage_2f_pde(
            &SchwartzSmith2fParams {
                kappa_chi: vars[4],
                sigma_chi: vars[5],
                mu_xi_star: TapeVar::from_f64(0.01),
                sigma_xi: vars[6],
                rho: vars[7],
            },
            &seasonal_gas_curve(&vars[0..4]),
            &st_spec.map_real(TapeVar::from_f64),
            &pde_cubic,
        )
        .unwrap()
        .total_value
    });
    assert!((st_d.total_value.val - stv).abs() < 1e-12);
    for i in 0..8 {
        assert!((st_d.total_value.d[i] - stg[i]).abs() < 1e-10);
    }

    // Odd path counts (n_eval=513, n_dual=33, n_inner=17) and T = 0 single-date storage
    let model = SchwartzSmith2fParams {
        kappa_chi: x0[4],
        sigma_chi: x0[5],
        mu_xi_star: 0.01,
        sigma_xi: x0[6],
        rho: x0[7],
    };
    let curve = seasonal_gas_curve(&x0[0..4]);
    let odd_lsmc = price_storage_2f_lsmc(
        &model,
        &curve,
        &st_spec,
        &Lsmc2fConfig {
            n_train_paths: 513,
            n_eval_paths: 513,
            n_dual_paths: 33,
            n_inner_dual: 17,
            seed: 99,
            inventory_grid_points: 25,
            inventory_interpolation: InventoryInterpolation::MonotoneCubic,
            ..Lsmc2fConfig::default()
        },
    )
    .unwrap();
    assert!(odd_lsmc.primal_lower.is_finite() && odd_lsmc.dual_upper.is_finite());
    assert!(odd_lsmc.primal_std_error >= 0.0 && odd_lsmc.dual_std_error >= 0.0);

    let t0_only = Storage2fSpec {
        decision_times: vec![0.0],
        ..st_spec
    };
    let pde_t0 = price_storage_2f_pde(&model, &curve, &t0_only, &pde_cubic).unwrap();
    let lsmc_t0 =
        price_storage_2f_lsmc(&model, &curve, &t0_only, &Lsmc2fConfig::default()).unwrap();
    assert!((pde_t0.total_value - pde_t0.intrinsic_value).abs() < 1e-13);
    assert!((lsmc_t0.primal_lower - pde_t0.intrinsic_value).abs() < 1e-13);
    assert!((lsmc_t0.dual_upper - pde_t0.intrinsic_value).abs() < 1e-13);
}

#[test]
fn swing_keeps_a_small_binding_minimum_beside_a_loose_cap() {
    let times = vec![0.5, 1.];
    let curve = flat_zero_seasonal_curve(&times, &[4., 3.]);
    let swing = Swing2fSpec {
        decision_times: times,
        strike: SwingStrike::Fixed(5.),
        option_type: OptionType::Call,
        q_min: 0.,
        q_max: 1.,
        v_min: 1e-12,
        v_max: 2.,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        discount_rate: 0.,
    };
    // Both dates lose money. Take exactly the required volume on the cheaper first date.
    for substeps in [1, 3] {
        let pv = price_swing_2f_intrinsic(&swing, &curve, substeps).unwrap();
        assert!((pv / swing.v_min + 1.).abs() < 1e-12, "{pv}");
    }
}

#[test]
fn swing_feasibility_and_fractional_takes_do_not_depend_on_volume_units() {
    let times = vec![0.5, 1.];
    let curve = flat_zero_seasonal_curve(&times, &[4., 5.]);
    for scale in [1., 1e-12, 1e-16, 1e60] {
        let mut swing = Swing2fSpec {
            decision_times: times.clone(),
            strike: SwingStrike::Fixed(3.),
            option_type: OptionType::Call,
            q_min: 0.,
            q_max: scale,
            v_min: 0.,
            v_max: 1.5 * scale,
            take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
            discount_rate: 0.,
        };
        for substeps in [1, 3] {
            let pv = price_swing_2f_intrinsic(&swing, &curve, substeps).unwrap();
            assert!(
                (pv / scale - 2.5).abs() < 1e-12,
                "scale {scale}, swing {pv}"
            );
        }
        swing.q_min = scale;
        assert!(matches!(
            swing.validate(),
            Err(StorageSwing2fError::InfeasibleConstraint(_))
        ));
        swing.q_min = 0.;
        swing.v_max = 1e100;
        swing.v_min = scale * 3.;
        assert!(matches!(
            swing.validate(),
            Err(StorageSwing2fError::InfeasibleConstraint(_))
        ));
    }
}

#[test]
fn swing_keeps_a_fractional_cap_near_a_whole_number_of_takes() {
    let times = vec![1., 2.];
    let curve = flat_zero_seasonal_curve(&times, &[1., 1.]);
    let mut swing = Swing2fSpec {
        decision_times: times,
        strike: SwingStrike::Schedule(vec![-9., 11.]),
        option_type: OptionType::Call,
        q_min: 0.,
        q_max: 1e10,
        v_min: 2e10 - 0.5,
        v_max: 2e10 - 0.5,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        discount_rate: 0.,
    };
    // Take the full amount at +10 and half a unit less at -10.
    for substeps in [1, 2, 3] {
        assert_eq!(
            price_swing_2f_intrinsic(&swing, &curve, substeps).unwrap(),
            5.
        );
    }
    swing.q_min = swing.q_max;
    assert!(matches!(
        swing.validate(),
        Err(StorageSwing2fError::InfeasibleConstraint(_))
    ));
}

#[test]
fn storage_decisions_are_independent_of_inventory_units() {
    let curve = flat_zero_seasonal_curve(&[0.5, 1.], &[4., 5.]);
    for scale in [1., 1e-16, 1e60] {
        let storage = Storage2fSpec {
            decision_times: vec![0.5, 1.],
            max_capacity: scale,
            initial_inventory: 0.,
            max_injection: scale,
            max_withdrawal: scale,
            ratchets: None,
            injection_loss: 0.,
            withdrawal_loss: 0.,
            injection_fee: 0.,
            withdrawal_fee: 0.,
            discount_rate: 0.,
            terminal_rule: TerminalInventoryRule::ZeroSalvage,
        };
        for interp in [
            InventoryInterpolation::Linear,
            InventoryInterpolation::MonotoneCubic,
        ] {
            let pv = price_storage_2f_intrinsic(&storage, &curve, 5, interp).unwrap();
            assert!(
                (pv / scale - 1.).abs() < 1e-12,
                "scale {scale}, storage {pv}"
            );
        }
    }
}

#[test]
fn adversarial_regressions_fractional_swing_caps_work_caps_share_measure_and_dt0_ad() {
    // 1. HIGH-1: Fractional global swing bounds (v_max = 1.5, HardConstraint v_min = 1.5)
    //    achieve exact bang-bang optimality and valid Rogers dual upper bound at substeps = 1.
    let det_model = SchwartzSmith2fParams {
        kappa_chi: 1.0,
        sigma_chi: 1e-5,
        mu_xi_star: 0.0,
        sigma_xi: 1e-5,
        rho: 0.0,
    };
    let frac_curve = CommodityFuturesCurve::from_futures_pillars(
        vec![0.5, 1.0],
        &[4.0, 5.0],
        SeasonalParams {
            a1: 0.0,
            b1: 0.0,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let frac_spec = Swing2fSpec {
        decision_times: vec![0.5, 1.0],
        strike: SwingStrike::Fixed(3.0),
        option_type: OptionType::Call,
        q_min: 0.0,
        q_max: 1.0,
        v_min: 0.0,
        v_max: 1.5,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        discount_rate: 0.0,
    };
    let pde_sub1 = Pde2fConfig {
        n_chi: 15,
        n_xi: 15,
        steps_per_interval: 4,
        volume_substeps_per_step: 1,
        ..Pde2fConfig::default()
    };
    let lsmc_sub1 = Lsmc2fConfig {
        n_train_paths: 128,
        n_eval_paths: 256,
        n_dual_paths: 32,
        n_inner_dual: 16,
        volume_substeps_per_step: 1,
        ..Lsmc2fConfig::default()
    };
    let pde_frac = price_swing_2f_pde(&det_model, &frac_curve, &frac_spec, &pde_sub1).unwrap();
    let lsmc_frac = price_swing_2f_lsmc(&det_model, &frac_curve, &frac_spec, &lsmc_sub1).unwrap();
    assert!(
        (pde_frac.intrinsic_value - 2.5).abs() < 1e-9
            && (pde_frac.total_value - 2.5).abs() < 1e-3
            && lsmc_frac.dual_upper >= 2.5 - 1e-3,
        "HIGH-1 fractional v_max=1.5 must reach 2.50: intr={}, pde={}, dual={}",
        pde_frac.intrinsic_value,
        pde_frac.total_value,
        lsmc_frac.dual_upper
    );

    // HardConstraint fractional v_min = 1.5 with OTM unit payoff -1.0 -> exact value -1.50.
    let otm_curve = CommodityFuturesCurve::from_futures_pillars(
        vec![0.5, 1.0],
        &[2.0, 2.0],
        SeasonalParams {
            a1: 0.0,
            b1: 0.0,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let hard_spec = Swing2fSpec {
        v_min: 1.5,
        v_max: 2.0,
        ..frac_spec.clone()
    };
    let pde_hard = price_swing_2f_pde(&det_model, &otm_curve, &hard_spec, &pde_sub1).unwrap();
    let lsmc_hard = price_swing_2f_lsmc(&det_model, &otm_curve, &hard_spec, &lsmc_sub1).unwrap();
    assert!(
        (pde_hard.intrinsic_value + 1.5).abs() < 1e-9
            && (pde_hard.total_value + 1.5).abs() < 1e-3
            && (lsmc_hard.primal_lower + 1.5).abs() < 1e-3
            && (lsmc_hard.dual_upper + 1.5).abs() < 1e-3,
        "HIGH-1 HardConstraint v_min=1.5 must equal -1.50: intr={}, pde={}, primal={}, dual={}",
        pde_hard.intrinsic_value,
        pde_hard.total_value,
        lsmc_hard.primal_lower,
        lsmc_hard.dual_upper
    );

    // 2. HIGH-2: Near-integer v_max = 3.0 + 1e-9 must NOT grant a phantom 4th full unit exercise.
    let eps_curve = CommodityFuturesCurve::from_futures_pillars(
        vec![0.25, 0.5, 0.75, 1.0],
        &[5.0, 5.0, 5.0, 5.0],
        SeasonalParams {
            a1: 0.0,
            b1: 0.0,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let eps_spec = Swing2fSpec {
        decision_times: vec![0.25, 0.5, 0.75, 1.0],
        strike: SwingStrike::Fixed(4.0),
        option_type: OptionType::Call,
        q_min: 0.0,
        q_max: 1.0,
        v_min: 0.0,
        v_max: 3.0 + 1e-9,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        discount_rate: 0.0,
    };
    let pde_eps = price_swing_2f_pde(&det_model, &eps_curve, &eps_spec, &pde_sub1).unwrap();
    assert!(
        (pde_eps.intrinsic_value - (3.0 + 1e-9)).abs() < 1e-6
            && (pde_eps.total_value - 3.0).abs() < 1e-3,
        "HIGH-2 v_max=3+1e-9 must not jump to 4.0: intr={}, pde={}",
        pde_eps.intrinsic_value,
        pde_eps.total_value
    );

    // 3. MEDIUM-1: Extreme PDE / LSMC work caps fail loudly with InvalidGrid instead of OOM.
    assert!(matches!(
        (Pde2fConfig {
            n_chi: 10_000,
            n_xi: 10_000,
            ..Pde2fConfig::default()
        })
        .validate(),
        Err(StorageSwing2fError::InvalidGrid(_))
    ));
    assert!(matches!(
        (Lsmc2fConfig {
            n_dual_paths: 40_000,
            n_inner_dual: 1_000,
            ..Lsmc2fConfig::default()
        })
        .validate(),
        Err(StorageSwing2fError::InvalidGrid(_))
    ));

    // 4. MEDIUM-2: High sigma_xi * sqrt(T) = 1.6 with std_devs = 3.0 preserves E[S_T] = F(0, T).
    let hi_xi_model = SchwartzSmith2fParams {
        kappa_chi: 1.0,
        sigma_chi: 0.10,
        mu_xi_star: 0.0,
        sigma_xi: 0.80,
        rho: 0.2,
    };
    let fwd_4y = CommodityFuturesCurve::from_futures_pillars(
        vec![4.0],
        &[10.0],
        SeasonalParams {
            a1: 0.0,
            b1: 0.0,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let zero_k_swing = Swing2fSpec {
        decision_times: vec![4.0],
        strike: SwingStrike::Fixed(0.0),
        option_type: OptionType::Call,
        q_min: 0.0,
        q_max: 1.0,
        v_min: 0.0,
        v_max: 1.0,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        discount_rate: 0.0,
    };
    let pde_std3 = Pde2fConfig {
        n_chi: 21,
        n_xi: 101,
        steps_per_interval: 16,
        std_devs: 3.0,
        ..Pde2fConfig::default()
    };
    let rep_hi_xi = price_swing_2f_pde(&hi_xi_model, &fwd_4y, &zero_k_swing, &pde_std3).unwrap();
    assert!(
        (rep_hi_xi.total_value - 10.0).abs() < 0.05,
        "MEDIUM-2 high sigma_xi*sqrt(T) zero-strike swing must conserve F(0,4)=10.0, got {}",
        rep_hi_xi.total_value
    );

    // 5. LOW-1: bivariate_transition(dt = 0) preserves primal & rho AD continuity across f64/Dual.
    let m_f = SchwartzSmith2fParams {
        kappa_chi: 1.2,
        sigma_chi: 0.3,
        mu_xi_star: 0.0,
        sigma_xi: 0.2,
        rho: 0.55,
    };
    let m_d = SchwartzSmith2fParams {
        kappa_chi: Dual::<1>::from_value(1.2),
        sigma_chi: Dual::<1>::from_value(0.3),
        mu_xi_star: Dual::<1>::from_value(0.0),
        sigma_xi: Dual::<1>::from_value(0.2),
        rho: Dual::<1>::variable(0.55, 0),
    };
    let mom_f = m_f.bivariate_transition(0.0).unwrap();
    let mom_d = m_d
        .bivariate_transition(Dual::<1>::from_value(0.0))
        .unwrap();
    assert!((mom_f.step_corr - 0.55).abs() < 1e-14);
    assert!((mom_d.step_corr.val - mom_f.step_corr).abs() < 1e-14);
    assert!((mom_d.step_corr.d[0] - 1.0).abs() < 1e-14);
}

#[test]
fn swing_pde_cell_cap_ift_validation_and_sigma_xi_zero_ad_parity() {
    // 1. `price_swing_2f_pde` rejects `n_pts * n_u > 8_388_608` even when
    //    `Pde2fConfig::validate()` passes (small `inventory_grid_points = 2`).
    let model = SchwartzSmith2fParams {
        kappa_chi: 1.5,
        sigma_chi: 0.4,
        mu_xi_star: 0.01,
        sigma_xi: 0.2,
        rho: -0.3,
    };
    let times_60: Vec<f64> = (1..=60).map(|i| i as f64 / 60.0).collect();
    let curve_60 = CommodityFuturesCurve::from_futures_pillars(
        vec![0.0, 0.5, 1.0],
        &[4.0, 4.2, 4.4],
        SeasonalParams {
            a1: 0.0,
            b1: 0.0,
            a2: 0.0,
            b2: 0.0,
        },
    );
    let swing_60 = Swing2fSpec {
        decision_times: times_60,
        strike: SwingStrike::Fixed(4.0),
        option_type: OptionType::Call,
        q_min: 0.0,
        q_max: 1.0,
        v_min: 0.0,
        v_max: 60.0,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        discount_rate: 0.02,
    };
    let cfg_big = Pde2fConfig {
        n_chi: 512,
        n_xi: 512, // n_pts = 262_144
        inventory_grid_points: 2,
        volume_substeps_per_step: 64, // n_u = 3_841 => n_pts * n_u > 1.0e9 > 8_388_608
        ..Pde2fConfig::default()
    };
    assert!(cfg_big.validate().is_ok());
    assert!(matches!(
        price_swing_2f_pde(&model, &curve_60, &swing_60, &cfg_big),
        Err(StorageSwing2fError::InvalidGrid(_))
    ));

    // 2. `calibrated_schwartz_smith_ift_pullback` validates `j_theta` / `j_q`
    //    dimensions and finiteness before calling `vjp` (zero panics).
    let base_cal = {
        let m = SchwartzSmith2F {
            chi0: 0.05,
            xi0: 1.4,
            kappa: 1.5,
            sigma_chi: 0.35,
            mu_xi: 0.01,
            sigma_xi: 0.18,
            rho: -0.25,
        };
        let f_times = vec![0.25, 0.5, 1.0, 1.5, 2.0];
        let f_quotes: Vec<f64> = f_times.iter().map(|&t| m.futures_price(t)).collect();
        let mut cal = ql_commodities::CalibratedSchwartzSmith2F {
            model: m,
            market_times: f_times,
            market_futures: f_quotes,
            option_times: vec![0.25, 0.5],
            option_maturities: vec![0.5, 1.0],
            market_variances: vec![0.04, 0.06],
            sensitivity: ql_ad::IftSystemSensitivity::new(
                nalgebra::DMatrix::identity(6, 6),
                nalgebra::DMatrix::from_element(6, 7, 0.1),
            ),
        };
        cal.sensitivity.j_theta = nalgebra::DMatrix::identity(6, 5);
        cal
    };
    let noop = |_: &SchwartzSmith2fParams<Dual<6>>, _: &CommodityFuturesCurve<Dual<6>>| {
        Ok(Dual::<6>::from_value(1.0))
    };
    assert!(matches!(
        calibrated_schwartz_smith_ift_pullback(&base_cal, &[0.5, 1.0], noop),
        Err(StorageSwing2fError::InvalidInput(_))
    ));
    let mut bad_jq_rows = base_cal.clone();
    bad_jq_rows.sensitivity.j_theta = nalgebra::DMatrix::identity(6, 6);
    bad_jq_rows.sensitivity.j_q = nalgebra::DMatrix::from_element(5, 7, 0.1);
    assert!(matches!(
        calibrated_schwartz_smith_ift_pullback(&bad_jq_rows, &[0.5, 1.0], noop),
        Err(StorageSwing2fError::InvalidInput(_))
    ));
    let mut nan_jtheta = base_cal.clone();
    nan_jtheta.sensitivity.j_theta = nalgebra::DMatrix::identity(6, 6);
    nan_jtheta.sensitivity.j_theta[(0, 0)] = f64::NAN;
    assert!(matches!(
        calibrated_schwartz_smith_ift_pullback(&nan_jtheta, &[0.5, 1.0], noop),
        Err(StorageSwing2fError::NumericalFailure(_))
    ));
    let mut inf_jq = base_cal.clone();
    inf_jq.sensitivity.j_theta = nalgebra::DMatrix::identity(6, 6);
    inf_jq.sensitivity.j_q[(2, 1)] = f64::INFINITY;
    assert!(matches!(
        calibrated_schwartz_smith_ift_pullback(&inf_jq, &[0.5, 1.0], noop),
        Err(StorageSwing2fError::NumericalFailure(_))
    ));
    let mut valid_cal = base_cal;
    valid_cal.sensitivity.j_theta = nalgebra::DMatrix::identity(6, 6);

    // 3. Continuous `v_pad` across `sigma_xi = 0+` preserves `Dual` vs FD parity
    //    when `rho != 0` and `sigma_chi > 0`.
    let sw_spec = Swing2fSpec {
        decision_times: vec![0.25, 0.5, 0.75, 1.0],
        strike: SwingStrike::Fixed(4.1),
        option_type: OptionType::Call,
        q_min: 0.0,
        q_max: 1.0,
        v_min: 0.0,
        v_max: 2.0,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        discount_rate: 0.02,
    };
    let st_spec = Storage2fSpec {
        decision_times: vec![0.25, 0.5, 0.75, 1.0],
        max_capacity: 2.0,
        initial_inventory: 1.0,
        max_injection: 1.0,
        max_withdrawal: 1.0,
        ratchets: None,
        injection_loss: 0.01,
        withdrawal_loss: 0.01,
        injection_fee: 0.02,
        withdrawal_fee: 0.02,
        discount_rate: 0.02,
        terminal_rule: TerminalInventoryRule::ZeroSalvage,
    };
    let pde_cfg = Pde2fConfig {
        n_chi: 25,
        n_xi: 25,
        steps_per_interval: 6,
        inventory_grid_points: 17,
        ..Pde2fConfig::default()
    };
    let curve_d = CommodityFuturesCurve::from_futures_pillars(
        vec![
            Dual::<1>::from_value(0.0),
            Dual::from_value(0.5),
            Dual::from_value(1.0),
        ],
        &[
            Dual::<1>::from_value(4.0),
            Dual::from_value(4.2),
            Dual::from_value(4.4),
        ],
        SeasonalParams {
            a1: Dual::zero(),
            b1: Dual::zero(),
            a2: Dual::zero(),
            b2: Dual::zero(),
        },
    );
    let m_d0 = SchwartzSmith2fParams {
        kappa_chi: Dual::<1>::from_value(1.2),
        sigma_chi: Dual::from_value(0.45),
        mu_xi_star: Dual::from_value(0.01),
        sigma_xi: Dual::variable(0.0, 0),
        rho: Dual::from_value(-0.65),
    };
    let eval_sw = |s_xi: f64| {
        price_swing_2f_pde(
            &SchwartzSmith2fParams {
                kappa_chi: 1.2,
                sigma_chi: 0.45,
                mu_xi_star: 0.01,
                sigma_xi: s_xi,
                rho: -0.65,
            },
            &curve_60,
            &sw_spec,
            &pde_cfg,
        )
        .unwrap()
        .total_value
    };
    let eval_st = |s_xi: f64| {
        price_storage_2f_pde(
            &SchwartzSmith2fParams {
                kappa_chi: 1.2,
                sigma_chi: 0.45,
                mu_xi_star: 0.01,
                sigma_xi: s_xi,
                rho: -0.65,
            },
            &curve_60,
            &st_spec,
            &pde_cfg,
        )
        .unwrap()
        .total_value
    };
    let sw_d = price_swing_2f_pde(
        &m_d0,
        &curve_d,
        &sw_spec.map_real(Dual::from_value),
        &pde_cfg,
    )
    .unwrap()
    .total_value;
    let st_d = price_storage_2f_pde(
        &m_d0,
        &curve_d,
        &st_spec.map_real(Dual::from_value),
        &pde_cfg,
    )
    .unwrap()
    .total_value;
    let h = 1e-5;
    let sw_fd = (-3.0 * eval_sw(0.0) + 4.0 * eval_sw(h) - eval_sw(2.0 * h)) / (2.0 * h);
    let st_fd = (-3.0 * eval_st(0.0) + 4.0 * eval_st(h) - eval_st(2.0 * h)) / (2.0 * h);
    assert!((sw_d.val - eval_sw(0.0)).abs() < 1e-12);
    assert!((st_d.val - eval_st(0.0)).abs() < 1e-12);
    assert!(
        sw_d.d[0].abs() > 1e-3 && (sw_d.d[0] - sw_fd).abs() < 1e-4 * sw_fd.abs().max(1.0),
        "Swing sigma_xi=0 Dual={} vs FD={sw_fd}",
        sw_d.d[0]
    );
    assert!(
        st_d.d[0].abs() > 1e-3 && (st_d.d[0] - st_fd).abs() < 1e-4 * st_fd.abs().max(1.0),
        "Storage sigma_xi=0 Dual={} vs FD={st_fd}",
        st_d.d[0]
    );

    // 4. LSMC training cell cap rejects OOM n_train * n_slices,
    //    and calibrated_schwartz_smith_ift_pullback rejects mismatched j_q.ncols() or bad/non-finite lu_t.
    let huge_lsmc = Lsmc2fConfig {
        n_train_paths: 500_000,
        n_eval_paths: 64,
        n_dual_paths: 16,
        n_inner_dual: 16,
        inventory_grid_points: 200,
        ..Lsmc2fConfig::default()
    };
    assert!(huge_lsmc.validate().is_ok());
    assert!(matches!(
        price_storage_2f_lsmc(&model, &curve_60, &st_spec, &huge_lsmc),
        Err(StorageSwing2fError::InvalidGrid(_))
    ));
    let mut bad_q = valid_cal.clone();
    bad_q.sensitivity.j_q = nalgebra::DMatrix::zeros(6, 1);
    assert!(matches!(
        calibrated_schwartz_smith_ift_pullback(&bad_q, &[0.5, 1.0], noop),
        Err(StorageSwing2fError::InvalidInput(_))
    ));
    let mut bad_lu = valid_cal.clone();
    bad_lu.sensitivity.lu_t = nalgebra::DMatrix::<f64>::zeros(4, 4).lu();
    assert!(matches!(
        calibrated_schwartz_smith_ift_pullback(&bad_lu, &[0.5, 1.0], noop),
        Err(StorageSwing2fError::InvalidInput(_))
    ));
    let mut nan_lu = valid_cal;
    nan_lu.sensitivity.lu_t = nalgebra::DMatrix::<f64>::from_element(6, 6, f64::NAN).lu();
    assert!(matches!(
        calibrated_schwartz_smith_ift_pullback(&nan_lu, &[0.5, 1.0], noop),
        Err(StorageSwing2fError::NumericalFailure(_))
    ));
}

#[test]
fn off_grid_inventory_respects_daily_limits_and_terminal_targets() {
    let curve = flat_zero_seasonal_curve(&[1., 2., 3.], &[100., 100., 100.]);
    let spec = Storage2fSpec {
        decision_times: vec![1., 2., 3.],
        max_capacity: 10.,
        initial_inventory: 3.,
        max_injection: 0.,
        max_withdrawal: 1.,
        ratchets: None,
        injection_loss: 0.,
        withdrawal_loss: 0.,
        injection_fee: 0.,
        withdrawal_fee: 0.,
        discount_rate: 0.,
        terminal_rule: TerminalInventoryRule::ZeroSalvage,
    };
    let model = SchwartzSmith2fParams {
        kappa_chi: 0.,
        sigma_chi: 0.,
        mu_xi_star: 0.,
        sigma_xi: 0.,
        rho: 0.,
    };
    let cfg = Pde2fConfig {
        n_chi: 11,
        n_xi: 11,
        steps_per_interval: 4,
        inventory_grid_points: 3,
        ..Default::default()
    };
    for sigma in [0., 1e-5] {
        let p = price_storage_2f_pde(
            &SchwartzSmith2fParams {
                sigma_chi: sigma,
                ..model
            },
            &curve,
            &spec,
            &cfg,
        )
        .unwrap();
        assert_eq!(p.inventory_grid, vec![0., 5., 10.]);
        assert_eq!(p.initial_value_profile.len(), 3);
        assert!((p.intrinsic_value - 300.).abs() < 1e-10);
        assert!((p.total_value - 300.).abs() < 1e-7);
    }

    // One trade can reach the target between uniform nodes. Buying one
    // unit costs less than missing the target and incurs no excess penalty.
    let mut target = Storage2fSpec {
        decision_times: vec![1.],
        max_injection: 1.75,
        max_withdrawal: 0.,
        initial_inventory: 2.,
        terminal_rule: TerminalInventoryRule::TargetPenalty {
            target_inventory: 3.,
            shortfall_penalty_per_unit: 125.,
            shortfall_spot_multiplier: 0.,
            excess_penalty_per_unit: 30.,
            excess_spot_multiplier: 0.,
        },
        ..spec
    };
    for interp in [
        InventoryInterpolation::Linear,
        InventoryInterpolation::MonotoneCubic,
    ] {
        for (initial, expected) in [(2., -100.), (3., 0.), (4., -30.), (0., -331.25)] {
            target.initial_inventory = initial;
            let v = price_storage_2f_intrinsic(&target, &curve, 2, interp).unwrap();
            assert!(
                (v - expected).abs() < 1e-10,
                "{interp:?} from {initial} got {v}"
            );
            let lcfg = Lsmc2fConfig {
                inventory_grid_points: 2,
                inventory_interpolation: interp,
                ..Default::default()
            };
            let lsmc = price_storage_2f_lsmc(&model, &curve, &target, &lcfg).unwrap();
            assert_eq!(lsmc.primal_lower, v);
            assert_eq!(lsmc.dual_upper, v);
        }
    }
}

#[test]
fn lsmc_preserves_draw_order_and_pair_uncertainty_across_cash_scales() {
    use ql_math::sample_moments::AntitheticStats;
    let model = SchwartzSmith2fParams {
        kappa_chi: 0.,
        sigma_chi: 0.02,
        mu_xi_star: 0.,
        sigma_xi: 0.,
        rho: 0.,
    };
    let s = Swing2fSpec {
        decision_times: vec![1.],
        strike: SwingStrike::Fixed(0.),
        option_type: OptionType::Call,
        q_min: 1.,
        q_max: 1.,
        v_min: 1.,
        v_max: 1.,
        take_or_pay_penalty: TakeOrPayPenalty::HardConstraint,
        discount_rate: 0.,
    };
    for f in [1., 1e-200, 1e200, 1e308] {
        let curve = flat_zero_seasonal_curve(&[1.], &[f]);
        for n in [2, 3, 5, 6, 17] {
            let cfg = Lsmc2fConfig {
                n_train_paths: 16,
                n_eval_paths: n,
                n_dual_paths: n,
                n_inner_dual: 4,
                seed: 42,
                inventory_grid_points: 3,
                ..Default::default()
            };
            let p = price_swing_2f_lsmc(&model, &curve, &s, &cfg).unwrap();
            // The one mandatory take is a single lognormal with known
            // drift, independent of the regression and dual control.
            let rng = PhiloxRng::new(42 ^ 0x9E37_79B9_7F4A_7C15);
            let scale = curve.futures_price(1.) * (-0.0002_f64).exp();
            let mut stats = AntitheticStats::new(true);
            let mut sum = 0.;
            for j in 0..n {
                let z = rng.normal4((j / 2) as u64, 0)[0] * if j % 2 == 0 { 1. } else { -1. };
                let x = scale * (0.02 * z).exp();
                stats.push(x).unwrap();
                sum += x;
            }
            let (mean, se) = stats.finish().unwrap();
            if sum.is_finite() {
                assert_eq!(p.primal_lower, sum * (1. / n as f64));
            }
            assert!((p.primal_lower / mean - 1.).abs() < 2e-15);
            assert!((p.primal_std_error / f - se / f).abs() < 2e-15);
            assert!(p.dual_upper.is_finite() && p.dual_std_error.is_finite());
        }
    }
}
