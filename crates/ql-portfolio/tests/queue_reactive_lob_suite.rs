mod common;

use ql_ad::{Real, TapeScope, TapeVar};
use ql_portfolio::{
    ImbalanceTiltSpec, LobEventKind, LobQueueEvent, MAX_QUEUE_SIZE_1D, MAX_QUEUE_SIZE_2D,
    MAX_QUEUE_SIZE_3D_COMPETING, OrderSide, QueueLevelIntensities, QueueReactiveLobError,
    QueueReactiveMcConfig, QueueReactiveModel2D, QueueReactiveModelI, QueueStateIntensities2D,
    RegenerationKernel, simulate_fifo_competing_risk_mc, simulate_fifo_fill_time_mc,
    simulate_lob_event_log_1d, simulate_queue_reactive_mc, try_birth_death_hitting,
    try_calibrate_model_i_mle, try_calibrate_side_mle, try_calibrate_symmetric_model_i_mle,
    try_fifo_fill_analytics, try_fifo_fill_before_move_3d, try_fifo_fill_before_move_3d_model_i,
    try_fifo_fill_before_move_constant_rate_2d, try_fifo_fill_before_move_front_2d,
    try_mid_price_move_analytics, try_mid_price_move_analytics_model_i,
    try_stationary_distribution_1d, try_stationary_distribution_2d,
    try_stationary_distribution_model_i,
};

fn log_binom(n: usize, k: usize) -> f64 {
    fn ln_fact(m: usize) -> f64 {
        (1..=m).map(|x| (x as f64).ln()).sum()
    }
    ln_fact(n) - ln_fact(k) - ln_fact(n - k)
}

/// Exact negative-binomial closed form for pure-depletion (`lambda = 0`) constant-rate
/// `(d_b, d_a)` 2D up-move probability and expected hitting time.
fn pure_depletion_oracle(q_b: usize, q_a: usize, d_b: f64, d_a: f64) -> (f64, f64) {
    let p = d_a / (d_b + d_a);
    let q = 1.0 - p;
    let mut prob_up = 0.0_f64;
    let mut exp_steps_up = 0.0_f64;
    for j in 0..q_b {
        let term = (log_binom(q_a - 1 + j, j) + (q_a as f64) * p.ln() + (j as f64) * q.ln()).exp();
        prob_up += term;
        exp_steps_up += ((q_a + j) as f64) * term;
    }
    let mut exp_steps_down = 0.0_f64;
    for m in 0..q_a {
        let term = (log_binom(q_b - 1 + m, m) + (q_b as f64) * q.ln() + (m as f64) * p.ln()).exp();
        exp_steps_down += ((q_b + m) as f64) * term;
    }
    (prob_up, (exp_steps_up + exp_steps_down) / (d_b + d_a))
}

fn build_size_dependent_levels<T: Real>(
    q_max: usize,
    lam0: T,
    can0: T,
    mo0: T,
) -> Vec<QueueLevelIntensities<T>> {
    let mut out = Vec::with_capacity(q_max + 1);
    for q in 0..=q_max {
        let qf = q as f64;
        let lam = lam0 / (1.0 + 0.15 * qf);
        let can = if q == 0 {
            T::zero()
        } else {
            can0 * (0.6 + 0.35 * qf)
        };
        let mo = if q == 0 {
            T::zero()
        } else {
            mo0 * (1.0 + 0.08 * qf)
        };
        out.push(QueueLevelIntensities::new(lam, can, mo));
    }
    out
}

/// Independent check of `||G^T pi||_inf` for a 2D reflecting model on `{0..=Q_max}^2`.
fn reflecting_2d_kolmogorov_residual(model: &QueueReactiveModel2D<f64>, pi: &[f64]) -> f64 {
    let q_max = model.max_queue_size;
    let side = q_max + 1;
    let n = side * side;
    let mut g_t_pi = vec![0.0_f64; n];
    for qb in 0..=q_max {
        for qa in 0..=q_max {
            let i = qb * side + qa;
            let st = &model.states[i];
            let p_i = pi[i];
            let lam_b = if qb < q_max { st.bid_limit } else { 0.0 };
            let dep_b = if qb > 0 { st.bid_depletion() } else { 0.0 };
            let lam_a = if qa < q_max { st.ask_limit } else { 0.0 };
            let dep_a = if qa > 0 { st.ask_depletion() } else { 0.0 };
            g_t_pi[i] -= (lam_b + dep_b + lam_a + dep_a) * p_i;
            if qb < q_max {
                g_t_pi[(qb + 1) * side + qa] += lam_b * p_i;
            }
            if qb > 0 {
                g_t_pi[(qb - 1) * side + qa] += dep_b * p_i;
            }
            if qa < q_max {
                g_t_pi[qb * side + (qa + 1)] += lam_a * p_i;
            }
            if qa > 0 {
                g_t_pi[qb * side + (qa - 1)] += dep_a * p_i;
            }
        }
    }
    g_t_pi.into_iter().map(f64::abs).fold(0.0_f64, f64::max)
}

/// Independent check of `||G_regen^T pi||_inf` for depletion regeneration on `{1..=Q_max}^2`.
fn regeneration_2d_kolmogorov_residual(
    model: &QueueReactiveModel2D<f64>,
    r_up: &[f64],
    r_down: &[f64],
    pi: &[f64],
) -> f64 {
    let q_max = model.max_queue_size;
    let n = q_max * q_max;
    let mut g_t_pi = vec![0.0_f64; n];
    let mut rate_up = 0.0_f64;
    let mut rate_down = 0.0_f64;
    for qb in 1..=q_max {
        for qa in 1..=q_max {
            let i = (qb - 1) * q_max + (qa - 1);
            let st = &model.states[model.state_index(qb, qa)];
            let p_i = pi[i];
            let lam_b = if qb < q_max { st.bid_limit } else { 0.0 };
            let dep_b = st.bid_depletion();
            let lam_a = if qa < q_max { st.ask_limit } else { 0.0 };
            let dep_a = st.ask_depletion();
            g_t_pi[i] -= (lam_b + dep_b + lam_a + dep_a) * p_i;
            if qb < q_max {
                g_t_pi[qb * q_max + (qa - 1)] += lam_b * p_i;
            }
            if qb > 1 {
                g_t_pi[(qb - 2) * q_max + (qa - 1)] += dep_b * p_i;
            } else {
                rate_down += dep_b * p_i;
            }
            if qa < q_max {
                g_t_pi[(qb - 1) * q_max + qa] += lam_a * p_i;
            }
            if qa > 1 {
                g_t_pi[(qb - 1) * q_max + (qa - 2)] += dep_a * p_i;
            } else {
                rate_up += dep_a * p_i;
            }
        }
    }
    for i in 0..n {
        g_t_pi[i] += rate_up * r_up[i] + rate_down * r_down[i];
    }
    g_t_pi.into_iter().map(f64::abs).fold(0.0_f64, f64::max)
}

fn assert_ad_full_parity<const N: usize>(
    label: &str,
    base: [f64; N],
    eval_f64: impl Fn(&[f64; N]) -> f64,
    eval_d1: impl FnOnce(&[ql_ad::Dual<N>; N]) -> ql_ad::Dual<N>,
    eval_d2: impl FnOnce(&[ql_ad::Dual2<N>; N]) -> ql_ad::Dual2<N>,
    eval_tv1: impl FnOnce(&[TapeVar<f64>; N]) -> TapeVar<f64>,
    eval_tv2: impl FnOnce(&[TapeVar<f64>; N]) -> TapeVar<f64>,
) {
    let y0 = eval_f64(&base);
    let (y_d1, y_d2) = common::eval_dual_and_dual2(&base, eval_d1, eval_d2);
    let vjp_grad = common::eval_tape_vjp(&base, eval_tv1);
    let (tv_val, tv_grad, tv_hess) = common::eval_tape_hessian(&base, eval_tv2);

    assert!(
        (y_d1.val - y0).abs() <= 1e-13 * y0.abs().max(1.0),
        "{label}: Dual primal {} != {y0}",
        y_d1.val
    );
    assert!(
        (y_d2.val - y0).abs() <= 1e-13 * y0.abs().max(1.0),
        "{label}: Dual2 primal {} != {y0}",
        y_d2.val
    );
    assert!(
        (tv_val - y0).abs() <= 1e-13 * y0.abs().max(1.0),
        "{label}: TapeVar primal {tv_val} != {y0}"
    );

    for i in 0..N {
        let h1 = 1e-6 * base[i].abs().max(0.05);
        let fd1 = common::central_fd_grad(&eval_f64, &base, i, h1);
        let tol1 = 1e-6 * fd1.abs().max(1.0);
        assert!(
            (y_d1.d[i] - fd1).abs() < tol1,
            "{label} d1[{i}] Dual mismatch: {} vs fd {fd1}",
            y_d1.d[i]
        );
        assert!(
            (y_d2.d1[i] - y_d1.d[i]).abs() < 1e-11 * y_d1.d[i].abs().max(1.0),
            "{label} d1[{i}] Dual2 vs Dual mismatch: {} vs {}",
            y_d2.d1[i],
            y_d1.d[i]
        );
        assert!(
            (vjp_grad[i] - y_d1.d[i]).abs() < 1e-11 * y_d1.d[i].abs().max(1.0),
            "{label} d1[{i}] TapeVar VJP mismatch: {} vs {}",
            vjp_grad[i],
            y_d1.d[i]
        );
        assert!(
            (tv_grad[i] - y_d1.d[i]).abs() < 1e-11 * y_d1.d[i].abs().max(1.0),
            "{label} d1[{i}] TapeVar Hessian-grad mismatch: {} vs {}",
            tv_grad[i],
            y_d1.d[i]
        );

        for j in i..N {
            let fd2 = common::central_fd_hessian_4th(&eval_f64, &base, y0, i, j);
            let tol2 = 5e-5 * fd2.abs().max(1.0);
            assert!(
                (y_d2.d2[i][j] - fd2).abs() < tol2,
                "{label} d2[{i}][{j}] Dual2 vs FD mismatch: {} vs {fd2}",
                y_d2.d2[i][j]
            );
            assert!(
                (tv_hess[i][j] - y_d2.d2[i][j]).abs() < 1e-9 * y_d2.d2[i][j].abs().max(1.0),
                "{label} d2[{i}][{j}] TapeVar vs Dual2 mismatch: {} vs {}",
                tv_hess[i][j],
                y_d2.d2[i][j]
            );
        }
    }
}

// ============================================================================
// Oracle 1: Pure-Depletion (lambda = 0) Closed-Form Exact Oracle
// ============================================================================

#[test]
fn pure_depletion_2d_matches_negative_binomial_closed_form() {
    let q_max = 8usize;
    for (d_b, d_a) in [(2.0_f64, 2.0_f64), (1.7, 2.9), (3.4, 1.1)] {
        let model = QueueReactiveModelI::constant_rates(
            q_max,
            QueueLevelIntensities::new(0.0, 0.4 * d_b, 0.6 * d_b),
            QueueLevelIntensities::new(0.0, 0.3 * d_a, 0.7 * d_a),
        )
        .unwrap();
        let res = try_mid_price_move_analytics_model_i(&model).unwrap();

        for qb in 1..=q_max {
            for qa in 1..=q_max {
                let (ref_u, ref_tau) = pure_depletion_oracle(qb, qa, d_b, d_a);
                let u = res.up_move_probability(qb, qa).unwrap();
                let d = res.down_move_probability(qb, qa).unwrap();
                let tau = res.expected_time_to_move(qb, qa).unwrap();
                assert!(
                    (u - ref_u).abs() < 1e-13,
                    "d=({d_b},{d_a}) ({qb},{qa}): u={u} vs ref={ref_u}"
                );
                assert!(
                    (tau - ref_tau).abs() < 1e-13 * ref_tau.max(1.0),
                    "d=({d_b},{d_a}) ({qb},{qa}): tau={tau} vs ref={ref_tau}"
                );
                assert!((u + d - 1.0).abs() < 1e-15);
            }
        }
    }
}

// ============================================================================
// Oracle 2: Symmetric Book Identity (Model I & Coupled 2D Imbalance Tilt)
// ============================================================================

#[test]
fn symmetric_book_identities_hold_for_model_i_and_coupled_2d_tilts() {
    let q_max = 9usize;
    let levels = build_size_dependent_levels(q_max, 2.1_f64, 0.9, 1.3);
    let model_i = QueueReactiveModelI::symmetric(levels).unwrap();
    let m2d_plain = QueueReactiveModel2D::from_model_i(&model_i).unwrap();
    let m2d_exp = QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(
        &model_i,
        ImbalanceTiltSpec::new(0.45, 0.35, 0.55),
    )
    .unwrap();
    let m2d_lin = QueueReactiveModel2D::from_model_i_linear_imbalance_tilt(
        &model_i,
        ImbalanceTiltSpec::new(0.4, 0.3, 0.5),
    )
    .unwrap();

    for (label, model) in [
        ("ModelI", &m2d_plain),
        ("ExpTilt", &m2d_exp),
        ("LinTilt", &m2d_lin),
    ] {
        let res = try_mid_price_move_analytics(model).unwrap();
        for q in 1..=q_max {
            let u_diag = res.up_move_probability(q, q).unwrap();
            assert!(
                (u_diag - 0.5).abs() < 1e-14,
                "{label} diagonal ({q},{q}): u={u_diag}"
            );
        }
        for qb in 1..=q_max {
            for qa in 1..=q_max {
                let u_ba = res.up_move_probability(qb, qa).unwrap();
                let u_ab = res.up_move_probability(qa, qb).unwrap();
                let t_ba = res.expected_time_to_move(qb, qa).unwrap();
                let t_ab = res.expected_time_to_move(qa, qb).unwrap();
                assert!(
                    (u_ba + u_ab - 1.0).abs() < 1e-14,
                    "{label} antisymmetry ({qb},{qa}): {u_ba} + {u_ab}"
                );
                assert!(
                    (t_ba - t_ab).abs() < 1e-13 * t_ba.max(1.0),
                    "{label} time symmetry ({qb},{qa}): {t_ba} vs {t_ab}"
                );
            }
        }
    }

    // Zero tilt reproduces Model I identically.
    let zero_tilt = ImbalanceTiltSpec::new(0.0, 0.0, 0.0);
    let m2d_zero_exp =
        QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(&model_i, zero_tilt).unwrap();
    let m2d_zero_lin =
        QueueReactiveModel2D::from_model_i_linear_imbalance_tilt(&model_i, zero_tilt).unwrap();
    assert_eq!(m2d_plain.states, m2d_zero_exp.states);
    assert_eq!(m2d_plain.states, m2d_zero_lin.states);
}

// ============================================================================
// Oracle 3: 1D Birth–Death Gambler's Ruin & Reflecting Depletion Closed Form
// ============================================================================

#[test]
fn birth_death_1d_matches_gamblers_ruin_and_hitting_time_closed_forms() {
    let q_max = 14usize;
    for (lam, d) in [(1.4_f64, 2.3_f64), (2.7, 1.9), (2.0, 2.0), (0.0, 2.5)] {
        let levels: Vec<_> = (0..=q_max)
            .map(|q| {
                if q == 0 {
                    QueueLevelIntensities::new(lam, 0.0, 0.0)
                } else {
                    QueueLevelIntensities::new(lam, 0.4 * d, 0.6 * d)
                }
            })
            .collect();
        let res = try_birth_death_hitting(&levels).unwrap();
        let refl = res.expected_depletion_times_reflecting.as_ref().unwrap();

        // Exact closed-form reflecting depletion time: sum_{k=1}^q (1 / (d_k pi_k)) sum_{j=k}^Q pi_j
        let mut pi_unnorm = vec![1.0_f64; q_max + 1];
        for q in 1..=q_max {
            pi_unnorm[q] = pi_unnorm[q - 1] * (if q == 1 { 1.0 } else { lam }) / d;
        }

        for q in 0..=q_max {
            let ref_h0 = if lam == 0.0 {
                if q < q_max { 1.0 } else { 0.0 }
            } else if (lam - d).abs() < 1e-14 {
                (q_max - q) as f64 / q_max as f64
            } else {
                let r = lam / d;
                (1.0 - r.powi((q_max - q) as i32)) / (1.0 - r.powi(q_max as i32))
            };
            assert!(
                (res.hit_zero_before_max_probabilities[q] - ref_h0).abs() < 1e-13,
                "lam={lam}, d={d}, q={q}: got {} vs ref {ref_h0}",
                res.hit_zero_before_max_probabilities[q]
            );
            assert!(
                (res.hit_zero_before_max_probabilities[q]
                    + res.hit_max_before_zero_probabilities[q]
                    - 1.0)
                    .abs()
                    < 1e-14
            );

            let ref_exit_t = if q == 0 || q == q_max {
                0.0
            } else if lam == 0.0 {
                q as f64 / d
            } else if (lam - d).abs() < 1e-14 {
                (q * (q_max - q)) as f64 / (2.0 * lam)
            } else {
                (q as f64 - (q_max as f64) * (1.0 - ref_h0)) / (d - lam)
            };
            assert!(
                (res.expected_exit_times[q] - ref_exit_t).abs() < 1e-12 * ref_exit_t.max(1.0),
                "lam={lam}, d={d}, q={q}: exit_t={} vs ref={ref_exit_t}",
                res.expected_exit_times[q]
            );

            // Closed-form reflecting depletion time check.
            let ref_refl = if lam == 0.0 {
                q as f64 / d
            } else {
                let mut sum = 0.0;
                for k in 1..=q {
                    let inner: f64 = pi_unnorm[k..=q_max].iter().sum();
                    sum += inner / (d * pi_unnorm[k]);
                }
                sum
            };
            assert!(
                (refl[q] - ref_refl).abs() < 1e-12 * ref_refl.max(1.0),
                "lam={lam}, d={d}, q={q}: refl={} vs ref={ref_refl}",
                refl[q]
            );
        }
    }

    // Large-Q overflow safety at Q_max = 128 with strong drift.
    let big_levels: Vec<_> = (0..=128)
        .map(|q| {
            QueueLevelIntensities::new(
                0.8,
                if q == 0 { 0.0 } else { 2.0 },
                if q == 0 { 0.0 } else { 1.2 },
            )
        })
        .collect();
    let big = try_birth_death_hitting(&big_levels).unwrap();
    assert!(
        big.hit_zero_before_max_probabilities
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
    );
    assert!(
        big.expected_exit_times
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
    );
}

// ============================================================================
// Oracle 4: HLR (2015) Product-Form Stationary Measure & 2D Regeneration
// ============================================================================

#[test]
fn stationary_distribution_model_i_product_form_matches_2d_and_regeneration() {
    let q_max = 8usize;
    let bid_lvls = build_size_dependent_levels(q_max, 2.4_f64, 0.85, 1.15);
    let ask_lvls = build_size_dependent_levels(q_max, 1.9_f64, 1.05, 1.35);
    let model_i = QueueReactiveModelI::new(bid_lvls, ask_lvls).unwrap();
    let m2d = QueueReactiveModel2D::from_model_i(&model_i).unwrap();

    let stat_i = try_stationary_distribution_model_i(&model_i).unwrap();
    let stat_2d = try_stationary_distribution_2d(&m2d, &RegenerationKernel::Reflecting).unwrap();

    let sum_2d: f64 = stat_2d.probabilities.iter().sum();
    assert!((sum_2d - 1.0).abs() < 1e-14);
    assert!(stat_2d.probabilities.iter().all(|&p| p >= 0.0));
    let kolm_res = reflecting_2d_kolmogorov_residual(&m2d, &stat_2d.probabilities);
    assert!(
        kolm_res < 1e-13,
        "Model I 2D reflecting ||G^T pi||_inf = {kolm_res}"
    );

    for qb in 0..=q_max {
        for qa in 0..=q_max {
            let p_prod = stat_i.joint_probability(qb, qa).unwrap();
            let p_2d = stat_2d.probability(qb, qa).unwrap();
            assert!(
                (p_2d - p_prod).abs() < 1e-13,
                "({qb},{qa}): 2D={p_2d} vs product={p_prod}"
            );
        }
    }

    // Coupled 2D imbalance-tilted model under Reflecting AND asymmetric ResetOnDepletion.
    let m2d_coupled = QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(
        &model_i,
        ImbalanceTiltSpec::new(0.4, 0.3, 0.5),
    )
    .unwrap();
    let stat_c_refl =
        try_stationary_distribution_2d(&m2d_coupled, &RegenerationKernel::Reflecting).unwrap();
    assert!((stat_c_refl.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!(stat_c_refl.probabilities.iter().all(|&p| p >= 0.0));
    let res_c_refl = reflecting_2d_kolmogorov_residual(&m2d_coupled, &stat_c_refl.probabilities);
    assert!(
        res_c_refl < 1e-13,
        "Coupled reflecting residual = {res_c_refl}"
    );

    // Renewal-reward cross-oracle for shared ResetOnDepletion distribution r:
    // alpha_up + alpha_down == 1 / (r^T tau) and alpha_up / (alpha_up + alpha_down) == r^T u!
    let marg_b = [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04];
    let marg_a = [0.15, 0.22, 0.18, 0.14, 0.11, 0.09, 0.06, 0.05];
    let regen_shared = RegenerationKernel::independent_marginal_reset(&marg_b, &marg_a).unwrap();
    let stat_regen = try_stationary_distribution_2d(&m2d_coupled, &regen_shared).unwrap();
    assert!(!stat_regen.includes_zero_state);
    assert!((stat_regen.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!(stat_regen.probabilities.iter().all(|&p| p >= 0.0));

    let RegenerationKernel::ResetOnDepletion {
        on_ask_depletion: r_shared,
        ..
    } = &regen_shared
    else {
        unreachable!();
    };
    let res_regen = regeneration_2d_kolmogorov_residual(
        &m2d_coupled,
        r_shared,
        r_shared,
        &stat_regen.probabilities,
    );
    assert!(
        res_regen < 1e-13,
        "Regeneration ||G_regen^T pi||_inf = {res_regen}"
    );

    let move_an = try_mid_price_move_analytics(&m2d_coupled).unwrap();
    let r_dot_tau: f64 = r_shared
        .iter()
        .zip(&move_an.expected_times_to_move)
        .map(|(r, t)| r * t)
        .sum();
    let r_dot_u: f64 = r_shared
        .iter()
        .zip(&move_an.up_move_probabilities)
        .map(|(r, u)| r * u)
        .sum();
    let a_up = stat_regen.up_move_intensity.unwrap();
    let a_down = stat_regen.down_move_intensity.unwrap();
    assert!(
        ((a_up + a_down) - 1.0 / r_dot_tau).abs() < 1e-13,
        "renewal cycle rate mismatch: {} vs {}",
        a_up + a_down,
        1.0 / r_dot_tau
    );
    assert!(
        (a_up / (a_up + a_down) - r_dot_u).abs() < 1e-13,
        "renewal up-move share mismatch: {} vs {r_dot_u}",
        a_up / (a_up + a_down)
    );

    // Distinct asymmetric point resets on ask vs bid depletion.
    let regen_asym = RegenerationKernel::point_reset(q_max, 2, 5, 5, 2).unwrap();
    let stat_asym = try_stationary_distribution_2d(&m2d_coupled, &regen_asym).unwrap();
    let RegenerationKernel::ResetOnDepletion {
        on_ask_depletion: r_u,
        on_bid_depletion: r_d,
    } = &regen_asym
    else {
        unreachable!();
    };
    assert!((stat_asym.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!(
        regeneration_2d_kolmogorov_residual(&m2d_coupled, r_u, r_d, &stat_asym.probabilities)
            < 1e-13
    );
}

// ============================================================================
// Oracle 5: Erlang-k Exact FIFO Oracle, 2D/3D Lumping Oracle, & Gillespie MC
// ============================================================================

#[test]
fn fifo_erlang_closed_form_and_2d_3d_exact_lumping_oracles() {
    // 5a. When cancel == 0 and market_order == mu is constant, FIFO fill time at position k
    // is exact Erlang(k, mu): E[tau] = k / mu and P(tau <= t) = 1 - exp(-mu*t) sum_{j<k} (mu*t)^j/j!.
    let q_max = 7usize;
    let mu = 1.85_f64;
    let t = 1.35_f64;
    let erlang_levels: Vec<_> = (0..=q_max)
        .map(|q| {
            QueueLevelIntensities::new(1.2 + 0.1 * q as f64, 0.0, if q == 0 { 0.0 } else { mu })
        })
        .collect();
    let fifo = try_fifo_fill_analytics(&erlang_levels, Some(t)).unwrap();
    for q_own in 1..=q_max {
        for k in 1..=q_own {
            let et = fifo.expected_fill_time(k, q_own).unwrap();
            assert!((et - (k as f64) / mu).abs() < 1e-13);

            let mt = mu * t;
            let mut surv = 0.0_f64;
            let mut term = (-mt).exp();
            for j in 0..k {
                if j > 0 {
                    term *= mt / (j as f64);
                }
                surv += term;
            }
            let ref_p = 1.0 - surv;
            let p = fifo.fill_probability_within_horizon(k, q_own).unwrap();
            assert!(
                (p - ref_p).abs() < 1e-14,
                "Erlang({k}, {mu}) q_own={q_own}: p={p} vs ref={ref_p}"
            );
        }
    }

    // 5b. Exact lumping cross-oracle: constant mu_own + linear per-lot cancel c(q) = q * c_lot
    // makes 2D (a, q_opp) IDENTICAL to full 3D (a, b, q_opp) for ANY own-side lambda(q) and any b!
    let q_lump = 6usize;
    let mu_own = 1.4_f64;
    let c_lot = 0.35_f64;
    let own_levels: Vec<_> = (0..=q_lump)
        .map(|q| {
            QueueLevelIntensities::new(
                2.0 / (1.0 + 0.25 * q as f64),
                (q as f64) * c_lot,
                if q == 0 { 0.0 } else { mu_own },
            )
        })
        .collect();
    let opp_levels = build_size_dependent_levels(q_lump, 1.7_f64, 0.8, 1.1);
    let model_lump = QueueReactiveModelI::new(own_levels, opp_levels.clone()).unwrap();

    let res_2d = try_fifo_fill_before_move_constant_rate_2d(mu_own, c_lot, &opp_levels).unwrap();
    let res_3d = try_fifo_fill_before_move_3d_model_i(&model_lump, OrderSide::Bid).unwrap();

    for q_own in 1..=q_lump {
        for k in 1..=q_own {
            for q_opp in 1..=q_lump {
                let p2 = res_2d.fill_probability(k, q_opp).unwrap();
                let p3 = res_3d.fill_probability(k, q_own, q_opp).unwrap();
                let t2 = res_2d.expected_stopping_time(k, q_opp).unwrap();
                let t3 = res_3d.expected_stopping_time(k, q_own, q_opp).unwrap();
                assert!(
                    (p2 - p3).abs() < 1e-13,
                    "lumping p mismatch (k={k}, q_own={q_own}, q_opp={q_opp}): 2D={p2} vs 3D={p3}"
                );
                assert!(
                    (t2 - t3).abs() < 1e-13 * t2.max(1.0),
                    "lumping t mismatch (k={k}, q_own={q_own}, q_opp={q_opp}): 2D={t2} vs 3D={t3}"
                );
            }
        }
    }
}

#[test]
fn philox_gillespie_mc_agrees_within_3_se_across_2d_moves_and_fifo_fill() {
    let q_max = 6usize;
    let bid_lvls = build_size_dependent_levels(q_max, 1.8_f64, 0.7, 1.2);
    let ask_lvls = build_size_dependent_levels(q_max, 1.5_f64, 0.9, 1.1);
    let model_i = QueueReactiveModelI::new(bid_lvls.clone(), ask_lvls).unwrap();
    let m2d_i = QueueReactiveModel2D::from_model_i(&model_i).unwrap();
    let m2d_coupled = QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(
        &model_i,
        ImbalanceTiltSpec::new(0.35, 0.30, 0.45),
    )
    .unwrap();
    let cfg = QueueReactiveMcConfig::new(30_000, 0xB5_2026_u64);

    // 1. Mid-price move: Model I and coupled 2D imbalance model.
    for (label, m2d, qb, qa, seed) in [
        ("ModelI", &m2d_i, 3usize, 4usize, 101u64),
        ("Coupled2D", &m2d_coupled, 4usize, 2usize, 202u64),
    ] {
        let an = try_mid_price_move_analytics(m2d).unwrap();
        let mc = simulate_queue_reactive_mc(
            m2d,
            qb,
            qa,
            QueueReactiveMcConfig::new(cfg.num_paths, seed),
        )
        .unwrap();
        assert_eq!(mc.truncated_paths, 0);
        let u_exact = an.up_move_probability(qb, qa).unwrap();
        let t_exact = an.expected_time_to_move(qb, qa).unwrap();
        assert!(
            (mc.up_move_probability - u_exact).abs() <= 3.0 * mc.up_move_probability_se,
            "{label} u MC={} exact={u_exact} se={}",
            mc.up_move_probability,
            mc.up_move_probability_se
        );
        assert!(
            (mc.expected_time_to_move - t_exact).abs() <= 3.0 * mc.expected_time_to_move_se,
            "{label} tau MC={} exact={t_exact} se={}",
            mc.expected_time_to_move,
            mc.expected_time_to_move_se
        );
    }

    // 2. Single-side FIFO fill time & finite-horizon fill probability.
    let horizon = 1.1_f64;
    let fifo_an = try_fifo_fill_analytics(&bid_lvls, Some(horizon)).unwrap();
    let fifo_mc = simulate_fifo_fill_time_mc(
        &bid_lvls,
        3,
        5,
        Some(horizon),
        QueueReactiveMcConfig::new(30_000, 303),
    )
    .unwrap();
    assert_eq!(fifo_mc.truncated_paths, 0);
    let et_exact = fifo_an.expected_fill_time(3, 5).unwrap();
    let ph_exact = fifo_an.fill_probability_within_horizon(3, 5).unwrap();
    assert!(
        (fifo_mc.expected_fill_time - et_exact).abs() <= 3.0 * fifo_mc.expected_fill_time_se,
        "FIFO fill time MC={} exact={et_exact} se={}",
        fifo_mc.expected_fill_time,
        fifo_mc.expected_fill_time_se
    );
    assert!(
        (fifo_mc.fill_probability_within_horizon.unwrap() - ph_exact).abs()
            <= 3.0 * fifo_mc.fill_probability_within_horizon_se.unwrap(),
        "FIFO horizon prob MC={} exact={ph_exact} se={}",
        fifo_mc.fill_probability_within_horizon.unwrap(),
        fifo_mc.fill_probability_within_horizon_se.unwrap()
    );

    // 3. Competing-risk 3D fill-before-price-move on coupled 2D model (both Bid & Ask sides).
    for (side, k, q_own, q_opp, seed) in [
        (OrderSide::Bid, 3usize, 5usize, 3usize, 404u64),
        (OrderSide::Ask, 2usize, 4usize, 4usize, 505u64),
    ] {
        let cr_an = try_fifo_fill_before_move_3d(&m2d_coupled, side).unwrap();
        let cr_mc = simulate_fifo_competing_risk_mc(
            &m2d_coupled,
            side,
            k,
            q_own,
            q_opp,
            QueueReactiveMcConfig::new(30_000, seed),
        )
        .unwrap();
        assert_eq!(cr_mc.truncated_paths, 0);
        let p_exact = cr_an.fill_probability(k, q_own, q_opp).unwrap();
        let t_exact = cr_an.expected_stopping_time(k, q_own, q_opp).unwrap();
        assert!(
            (cr_mc.fill_probability - p_exact).abs() <= 3.0 * cr_mc.fill_probability_se,
            "{side:?} competing fill prob MC={} exact={p_exact} se={}",
            cr_mc.fill_probability,
            cr_mc.fill_probability_se
        );
        assert!(
            (cr_mc.expected_stopping_time - t_exact).abs() <= 3.0 * cr_mc.expected_stopping_time_se,
            "{side:?} competing stopping time MC={} exact={t_exact} se={}",
            cr_mc.expected_stopping_time,
            cr_mc.expected_stopping_time_se
        );
    }
}

#[test]
fn gillespie_times_and_uncertainty_follow_the_clock_without_changing_event_selection() {
    fn compare(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 3e-13 * expected.abs(),
            "{actual} vs {expected}"
        );
    }
    let cfg = QueueReactiveMcConfig::new(1024, 23);
    let sample = |unit: f64| {
        let level = QueueLevelIntensities::new(0., 0., unit);
        let model = QueueReactiveModelI::symmetric_constant_rates(1, level).unwrap();
        let grid = QueueReactiveModel2D::from_model_i(&model).unwrap();
        let moves = simulate_queue_reactive_mc(&grid, 1, 1, cfg).unwrap();
        let competing =
            simulate_fifo_competing_risk_mc(&grid, OrderSide::Bid, 1, 1, 1, cfg).unwrap();
        let fills = simulate_fifo_fill_time_mc(&model.bid, 1, 1, Some(1. / unit), cfg).unwrap();
        assert_eq!(
            moves.truncated_paths + competing.truncated_paths + fills.truncated_paths,
            0
        );
        compare(competing.fill_probability, 1. - moves.up_move_probability);
        compare(
            competing.expected_stopping_time * 2.,
            fills.expected_fill_time,
        );
        compare(
            competing.expected_stopping_time_se * 2.,
            fills.expected_fill_time_se,
        );
        (
            (
                moves.up_move_probability,
                moves.up_move_probability_se,
                fills.fill_probability_within_horizon,
            ),
            [
                moves.expected_time_to_move,
                moves.expected_time_to_move_se,
                fills.expected_fill_time,
                fills.expected_fill_time_se,
            ]
            .map(|x| x * unit),
        )
    };
    let (events, clocks) = sample(1.);
    for unit in [1e-200, 1e200, 1.2e308] {
        let (actual, times) = sample(unit);
        assert_eq!(actual, events);
        for (t, reference) in times.into_iter().zip(clocks) {
            compare(t, reference);
        }
    }
}

#[test]
fn gillespie_subnormal_rate_cannot_select_an_impossible_queue_transition() {
    let level = QueueLevelIntensities::new(0., 0., f64::from_bits(1));
    let model = QueueReactiveModelI::symmetric_constant_rates(1, level).unwrap();
    let grid = QueueReactiveModel2D::from_model_i(&model).unwrap();
    let cfg = QueueReactiveMcConfig::new(4, 23);
    assert!(matches!(
        simulate_fifo_fill_time_mc(&model.bid, 1, 1, None, cfg),
        Err(QueueReactiveLobError::NonFinite(_))
    ));
    assert!(matches!(
        simulate_queue_reactive_mc(&grid, 1, 1, cfg),
        Err(QueueReactiveLobError::NonFinite(_))
    ));
    assert!(matches!(
        simulate_fifo_competing_risk_mc(&grid, OrderSide::Ask, 1, 1, 1, cfg),
        Err(QueueReactiveLobError::NonFinite(_))
    ));
    // A finite observation window still only sees the censored interval.
    let log = simulate_lob_event_log_1d(&model.bid, 1, 1., 23, 1).unwrap();
    assert_eq!(log.len(), 1);
    assert_eq!(log[0].kind, LobEventKind::SojournOnly);
}

#[test]
fn gillespie_fifo_uses_only_live_rates_and_counts_truncations() {
    let level = QueueLevelIntensities::new(f64::MAX, 1.2e308, 1.2e308);
    let cfg = QueueReactiveMcConfig {
        num_paths: 512,
        seed: 53,
        max_events_per_path: 1,
    };
    let model = QueueReactiveModelI::symmetric_constant_rates(1, level).unwrap();
    let grid = QueueReactiveModel2D::from_model_i(&model).unwrap();
    let observed = simulate_fifo_competing_risk_mc(&grid, OrderSide::Ask, 1, 1, 1, cfg).unwrap();
    // Only the tagged order's fill and the two opposing depletion channels are live.
    let rng = ql_math::PhiloxRng::new(cfg.seed);
    let mut filled = 0;
    let mut clock = 0.;
    for path in 0..cfg.num_paths {
        let [u_t, u_e, _, _] = rng.uniform4(path as u64, 0);
        filled += usize::from(u_e < 1. / 3.);
        clock += -u_t.ln() / 3.;
    }
    assert_eq!(observed.truncated_paths, 0);
    assert!((observed.fill_probability - filled as f64 / cfg.num_paths as f64).abs() < 2e-15);
    assert!(
        (observed.expected_stopping_time * 1.2e308 - clock / cfg.num_paths as f64).abs() < 2e-15
    );

    let slow = QueueLevelIntensities::new(f64::MAX, f64::MAX, 1e-200);
    let fill = simulate_fifo_fill_time_mc(&[slow, slow], 1, 1, None, cfg).unwrap();
    assert!((fill.expected_fill_time * 1e-200 - 3. * clock / cfg.num_paths as f64).abs() < 5e-15);
    let partial = simulate_fifo_fill_time_mc(&[level; 3], 2, 2, Some(1.), cfg).unwrap();
    assert_eq!(partial.truncated_paths, cfg.num_paths);
    assert_eq!(partial.fill_probability_within_horizon, Some(0.));
    assert!(partial.expected_fill_time > 0.);
}

#[test]
fn birth_death_reflecting_keeps_finite_durations_and_derivatives_at_extreme_rates() {
    use ql_ad::{Dual2, Real, TapeScope};
    let zero = QueueLevelIntensities::new(0., 0., 0.);
    let cap = QueueLevelIntensities::new(0., 1.2e308, 1.2e308);
    let at_cap = try_birth_death_hitting(&[zero, cap])
        .unwrap()
        .expected_depletion_times_reflecting
        .unwrap();
    assert_eq!(at_cap[1], 0.5 / 1.2e308);

    // From q=1 the chain waits 1/d₁ plus λ₁/d₁ excursions of mean 1/d₂.
    fn reflected<T: Real>(d: T, rate: f64) -> T {
        let z = T::zero();
        let a = T::from_f64(rate);
        let levels = [
            QueueLevelIntensities::new(z, z, z),
            QueueLevelIntensities::new(a, z, a),
            QueueLevelIntensities::new(z, z, d / rate),
        ];
        try_birth_death_hitting(&levels)
            .unwrap()
            .expected_depletion_times_reflecting
            .unwrap()[2]
            / rate
    }
    // At 1e154 only the Hessian of λ * delta overflows. At 1e200 its value also overflows.
    for rate in [1e154, 1e200] {
        let y = reflected(Dual2::<1>::variable(1., 0), rate);
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(1.));
        let output = reflected(x, rate);
        let (v, g, h) = guard.stop().unwrap().value_grad_and_hessian(&output, &[x]);
        for [val, grad, hess] in [[v, g[0], h[0][0]], [y.val, y.d1[0], y.d2[0][0]]] {
            assert!((val - 2.).abs() < 1e-14);
            assert!((grad + 2.).abs() < 1e-14);
            assert!((hess - 4.).abs() < 1e-14);
        }
    }
}

// ============================================================================
// Oracle 6: Structural Monotonicity Invariants
// ============================================================================

#[test]
fn monotonicity_invariants_across_queues_and_priority_positions() {
    let q_max = 7usize;
    let bid_lvls = build_size_dependent_levels(q_max, 1.9_f64, 0.8, 1.1);
    let ask_lvls = build_size_dependent_levels(q_max, 1.7_f64, 0.9, 1.2);
    let model_i = QueueReactiveModelI::new(bid_lvls.clone(), ask_lvls.clone()).unwrap();
    let m2d_coupled = QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(
        &model_i,
        ImbalanceTiltSpec::new(0.25, 0.20, 0.30),
    )
    .unwrap();

    // up_move_probability(q_b, q_a) strictly increases in q_b and strictly decreases in q_a.
    for m2d in [
        &QueueReactiveModel2D::from_model_i(&model_i).unwrap(),
        &m2d_coupled,
    ] {
        let an = try_mid_price_move_analytics(m2d).unwrap();
        for qa in 1..=q_max {
            for qb in 1..q_max {
                assert!(
                    an.up_move_probability(qb + 1, qa).unwrap()
                        > an.up_move_probability(qb, qa).unwrap()
                );
            }
        }
        for qb in 1..=q_max {
            for qa in 1..q_max {
                assert!(
                    an.up_move_probability(qb, qa + 1).unwrap()
                        < an.up_move_probability(qb, qa).unwrap()
                );
            }
        }
    }

    // expected_fill_time(k, q_own) strictly increases in k; horizon fill prob strictly decreases in k.
    let fifo_t1 = try_fifo_fill_analytics(&bid_lvls, Some(0.8)).unwrap();
    let fifo_t2 = try_fifo_fill_analytics(&bid_lvls, Some(1.6)).unwrap();
    for q_own in 2..=q_max {
        for k in 1..q_own {
            assert!(
                fifo_t1.expected_fill_time(k + 1, q_own).unwrap()
                    > fifo_t1.expected_fill_time(k, q_own).unwrap()
            );
            assert!(
                fifo_t1
                    .fill_probability_within_horizon(k + 1, q_own)
                    .unwrap()
                    < fifo_t1.fill_probability_within_horizon(k, q_own).unwrap()
            );
        }
        for k in 1..=q_own {
            assert!(
                fifo_t2.fill_probability_within_horizon(k, q_own).unwrap()
                    > fifo_t1.fill_probability_within_horizon(k, q_own).unwrap()
            );
        }
    }

    // Competing-risk fill probability strictly decreases in k and strictly increases in q_opp.
    let cr2 = try_fifo_fill_before_move_constant_rate_2d(1.2, 0.3, &ask_lvls).unwrap();
    let cr3 = try_fifo_fill_before_move_3d_model_i(&model_i, OrderSide::Bid).unwrap();
    for q_opp in 1..=q_max {
        for k in 1..q_max {
            assert!(
                cr2.fill_probability(k + 1, q_opp).unwrap()
                    < cr2.fill_probability(k, q_opp).unwrap()
            );
        }
        for q_own in 2..=q_max {
            for k in 1..q_own {
                assert!(
                    cr3.fill_probability(k + 1, q_own, q_opp).unwrap()
                        < cr3.fill_probability(k, q_own, q_opp).unwrap()
                );
            }
        }
    }
    for k in 1..=q_max {
        for q_opp in 1..q_max {
            assert!(
                cr2.fill_probability(k, q_opp + 1).unwrap()
                    > cr2.fill_probability(k, q_opp).unwrap()
            );
        }
    }
    for q_own in 1..=q_max {
        for k in 1..=q_own {
            for q_opp in 1..q_max {
                assert!(
                    cr3.fill_probability(k, q_own, q_opp + 1).unwrap()
                        > cr3.fill_probability(k, q_own, q_opp).unwrap()
                );
            }
        }
    }
}

// ============================================================================
// Oracle 7: CTMC Poisson MLE Parameter Recovery with Tail Pooling
// ============================================================================

#[test]
fn mle_calibration_recovers_size_dependent_intensities_and_tail_pool_within_3_se() {
    let q_max = 8usize;
    let tail_pool_from = 5usize;

    let make_true_curve =
        |lam_base: f64, can_base: f64, mo_base: f64| -> Vec<QueueLevelIntensities<f64>> {
            (0..=q_max)
                .map(|q| {
                    let qb = q.min(tail_pool_from) as f64;
                    let lam = lam_base * (1.25 - 0.10 * qb);
                    let can = if q == 0 {
                        0.0
                    } else {
                        can_base * (0.65 + 0.18 * qb)
                    };
                    let mo = if q == 0 {
                        0.0
                    } else {
                        mo_base * (0.90 + 0.06 * qb)
                    };
                    QueueLevelIntensities::new(lam, can, mo)
                })
                .collect()
        };

    let true_bid = make_true_curve(2.2, 0.9, 1.0);
    let true_ask = make_true_curve(1.9, 0.85, 1.1);

    let bid_log = simulate_lob_event_log_1d(&true_bid, 2, 4_000.0, 0x1111, 500_000).unwrap();
    let ask_log = simulate_lob_event_log_1d(&true_ask, 2, 4_000.0, 0x2222, 500_000).unwrap();

    let cal = try_calibrate_model_i_mle(&bid_log, &ask_log, q_max, tail_pool_from).unwrap();
    assert!(
        (cal.total_log_likelihood - (cal.bid.log_likelihood + cal.ask.log_likelihood)).abs()
            < 1e-12
    );

    for (side_name, truth, fit, ses) in [
        ("bid", &true_bid, &cal.model.bid, &cal.bid.std_errors),
        ("ask", &true_ask, &cal.model.ask, &cal.ask.std_errors),
    ] {
        for q in 0..=q_max {
            assert!(
                (fit[q].limit_arrival - truth[q].limit_arrival).abs()
                    <= 3.0 * ses[q].limit_arrival.max(1e-12),
                "{side_name} q={q} lambda: fit={} true={} se={}",
                fit[q].limit_arrival,
                truth[q].limit_arrival,
                ses[q].limit_arrival
            );
            if q > 0 {
                assert!(
                    (fit[q].cancel - truth[q].cancel).abs() <= 3.0 * ses[q].cancel.max(1e-12),
                    "{side_name} q={q} cancel: fit={} true={} se={}",
                    fit[q].cancel,
                    truth[q].cancel,
                    ses[q].cancel
                );
                assert!(
                    (fit[q].market_order - truth[q].market_order).abs()
                        <= 3.0 * ses[q].market_order.max(1e-12),
                    "{side_name} q={q} mo: fit={} true={} se={}",
                    fit[q].market_order,
                    truth[q].market_order,
                    ses[q].market_order
                );
            } else {
                assert_eq!(fit[0].cancel, 0.0);
                assert_eq!(fit[0].market_order, 0.0);
            }
        }
        // Tail-pooled states must share identical fitted rates and SEs.
        for q in (tail_pool_from + 1)..=q_max {
            assert_eq!(fit[q], fit[tail_pool_from]);
            assert_eq!(ses[q], ses[tail_pool_from]);
        }
    }

    // Symmetric calibration wrapper sanity.
    let sym_cal = try_calibrate_symmetric_model_i_mle(&bid_log, q_max, tail_pool_from).unwrap();
    assert_eq!(sym_cal.model.bid, sym_cal.model.ask);
    assert_eq!(sym_cal.bid.levels, cal.bid.levels);

    // Exact log-likelihood check: MLE strictly dominates perturbed intensities.
    let eval_side_ll = |scale: f64| -> f64 {
        let mut ll = 0.0_f64;
        for q in 0..tail_pool_from {
            let t_q = cal.bid.sojourn_times[q];
            let cnt = cal.bid.event_counts[q];
            let r_l = cal.bid.levels[q].limit_arrival * scale;
            let r_c = cal.bid.levels[q].cancel * scale;
            let r_m = cal.bid.levels[q].market_order * scale;
            ll += (cnt.limit_arrivals as f64) * r_l.ln() - r_l * t_q;
            if q > 0 {
                ll += (cnt.cancels as f64) * r_c.ln() - r_c * t_q;
                ll += (cnt.market_orders as f64) * r_m.ln() - r_m * t_q;
            }
        }
        let t_lim: f64 = cal.bid.sojourn_times[tail_pool_from..q_max].iter().sum();
        let t_all: f64 = cal.bid.sojourn_times[tail_pool_from..=q_max].iter().sum();
        let n_lim: usize = cal.bid.event_counts[tail_pool_from..q_max]
            .iter()
            .map(|c| c.limit_arrivals)
            .sum();
        let n_can: usize = cal.bid.event_counts[tail_pool_from..=q_max]
            .iter()
            .map(|c| c.cancels)
            .sum();
        let n_mo: usize = cal.bid.event_counts[tail_pool_from..=q_max]
            .iter()
            .map(|c| c.market_orders)
            .sum();
        let r_l = cal.bid.levels[tail_pool_from].limit_arrival * scale;
        let r_c = cal.bid.levels[tail_pool_from].cancel * scale;
        let r_m = cal.bid.levels[tail_pool_from].market_order * scale;
        ll += (n_lim as f64) * r_l.ln() - r_l * t_lim;
        ll += (n_can as f64) * r_c.ln() - r_c * t_all;
        ll += (n_mo as f64) * r_m.ln() - r_m * t_all;
        ll
    };
    assert!((eval_side_ll(1.0) - cal.bid.log_likelihood).abs() < 1e-10);
    assert!(cal.bid.log_likelihood > eval_side_ll(0.95));
    assert!(cal.bid.log_likelihood > eval_side_ll(1.05));

    // MLE validation error paths.
    assert!(matches!(
        try_calibrate_side_mle(&[], 4, 2),
        Err(QueueReactiveLobError::CalibrationFailed(_))
    ));
    assert!(matches!(
        try_calibrate_side_mle(
            &[LobQueueEvent {
                sojourn_time: -0.1,
                queue_size: 1,
                kind: LobEventKind::Cancel
            }],
            4,
            2
        ),
        Err(QueueReactiveLobError::CalibrationFailed(_))
    ));
    assert!(matches!(
        try_calibrate_side_mle(
            &[LobQueueEvent {
                sojourn_time: f64::NAN,
                queue_size: 1,
                kind: LobEventKind::Cancel
            }],
            4,
            2
        ),
        Err(QueueReactiveLobError::NonFinite(_))
    ));
    assert!(matches!(
        try_calibrate_side_mle(
            &[LobQueueEvent {
                sojourn_time: 1.0,
                queue_size: 0,
                kind: LobEventKind::MarketOrder
            }],
            4,
            2
        ),
        Err(QueueReactiveLobError::CalibrationFailed(_))
    ));
    // Unpooled state q = 1 never visited -> rejected cleanly.
    assert!(matches!(
        try_calibrate_side_mle(
            &[
                LobQueueEvent {
                    sojourn_time: 1.0,
                    queue_size: 0,
                    kind: LobEventKind::LimitArrival
                },
                LobQueueEvent {
                    sojourn_time: 2.0,
                    queue_size: 2,
                    kind: LobEventKind::SojournOnly
                },
            ],
            4,
            2
        ),
        Err(QueueReactiveLobError::CalibrationFailed(_))
    ));
}

// ============================================================================
// Oracle 8: Full <T: Real> AD Parity (Dual, Dual2, TapeVar 1st & 2nd) + Rollback
// ============================================================================

fn eval_mid_price_coupled_scalar<T: Real>(p: &[T; 4]) -> T {
    let q_max = 5usize;
    let bid = build_size_dependent_levels(q_max, p[0], p[1], p[2]);
    let ask = build_size_dependent_levels(q_max, p[0] * 0.9, p[1] * 1.1, p[2] * 0.95);
    let m1 = QueueReactiveModelI::new(bid, ask).unwrap();
    let m2 = QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(
        &m1,
        ImbalanceTiltSpec::new(p[3] * 0.5, p[3] * 0.3, p[3]),
    )
    .unwrap();
    let an = try_mid_price_move_analytics(&m2).unwrap();
    an.up_move_probability(3, 2).unwrap() + an.expected_time_to_move(2, 4).unwrap() * 0.25
}

fn eval_fifo_fill_scalar<T: Real>(p: &[T; 4]) -> T {
    let lvls = build_size_dependent_levels(5, p[0], p[1], p[2]);
    let an = try_fifo_fill_analytics(&lvls, Some(p[3])).unwrap();
    an.expected_fill_time(3, 4).unwrap() * 0.3 + an.fill_probability_within_horizon(2, 4).unwrap()
}

fn eval_competing_3d_scalar<T: Real>(p: &[T; 4]) -> T {
    let bid = build_size_dependent_levels(4, p[0], p[1], p[2]);
    let ask = build_size_dependent_levels(4, p[0] * 0.85, p[1] * 1.15, p[2] * 1.05);
    let m1 = QueueReactiveModelI::new(bid, ask).unwrap();
    let m2 = QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(
        &m1,
        ImbalanceTiltSpec::new(p[3] * 0.4, p[3] * 0.2, p[3]),
    )
    .unwrap();
    let cr3 = try_fifo_fill_before_move_3d(&m2, OrderSide::Bid).unwrap();
    let cr2 = try_fifo_fill_before_move_constant_rate_2d(p[2], p[1] * 0.4, &m1.ask).unwrap();
    cr3.fill_probability(2, 3, 2).unwrap()
        + cr3.expected_stopping_time(2, 3, 2).unwrap() * 0.2
        + cr2.fill_probability(2, 3).unwrap() * 0.5
}

fn eval_birth_death_scalar<T: Real>(p: &[T; 3]) -> T {
    let lvls = build_size_dependent_levels(6, p[0], p[1], p[2]);
    let bd = try_birth_death_hitting(&lvls).unwrap();
    let refl = bd.expected_depletion_times_reflecting.as_ref().unwrap();
    bd.hit_zero_before_max_probabilities[3] + bd.expected_exit_times[2] * 0.2 + refl[4] * 0.1
}

fn eval_stationary_all_scalar<T: Real>(p: &[T; 4]) -> T {
    let q_max = 4usize;
    let bid = build_size_dependent_levels(q_max, p[0], p[1], p[2]);
    let ask = build_size_dependent_levels(q_max, p[0] * 0.9, p[1] * 1.1, p[2] * 0.95);
    let m1 = QueueReactiveModelI::new(bid, ask).unwrap();
    let m2 = QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(
        &m1,
        ImbalanceTiltSpec::new(p[3] * 0.4, p[3] * 0.3, p[3]),
    )
    .unwrap();
    let st_i = try_stationary_distribution_model_i(&m1).unwrap();
    let st_refl = try_stationary_distribution_2d(&m2, &RegenerationKernel::Reflecting).unwrap();

    // Smooth simplex regeneration parameterized by p[3].
    let w0 = (p[3] * 0.2 + 0.4).min_val(T::from_f64(0.9));
    let w1 = T::one() - w0;
    let marg = [w0 * 0.6, w0 * 0.4, w1 * 0.7, w1 * 0.3];
    let regen = RegenerationKernel::independent_marginal_reset(&marg, &marg).unwrap();
    let st_regen = try_stationary_distribution_2d(&m2, &regen).unwrap();

    st_i.expected_bid_queue() * 0.15
        + st_refl.probability(2, 1).unwrap()
        + st_regen.probability(2, 2).unwrap()
        + st_regen.up_move_intensity.unwrap() * 0.1
}

#[test]
fn full_ad_parity_dual_dual2_and_tapevar_across_all_engines() {
    assert_ad_full_parity(
        "mid_price_coupled",
        [1.8, 0.9, 1.2, 0.35],
        eval_mid_price_coupled_scalar,
        eval_mid_price_coupled_scalar,
        eval_mid_price_coupled_scalar,
        eval_mid_price_coupled_scalar,
        eval_mid_price_coupled_scalar,
    );
    assert_ad_full_parity(
        "fifo_fill_and_horizon",
        [1.7, 0.85, 1.3, 1.15],
        eval_fifo_fill_scalar,
        eval_fifo_fill_scalar,
        eval_fifo_fill_scalar,
        eval_fifo_fill_scalar,
        eval_fifo_fill_scalar,
    );
    assert_ad_full_parity(
        "competing_risk_2d_3d",
        [1.6, 0.8, 1.1, 0.3],
        eval_competing_3d_scalar,
        eval_competing_3d_scalar,
        eval_competing_3d_scalar,
        eval_competing_3d_scalar,
        eval_competing_3d_scalar,
    );
    assert_ad_full_parity(
        "birth_death_1d",
        [1.8, 0.9, 1.25],
        eval_birth_death_scalar,
        eval_birth_death_scalar,
        eval_birth_death_scalar,
        eval_birth_death_scalar,
        eval_birth_death_scalar,
    );
    assert_ad_full_parity(
        "stationary_model_i_reflecting_and_regeneration",
        [1.8, 0.95, 1.15, 0.35],
        eval_stationary_all_scalar,
        eval_stationary_all_scalar,
        eval_stationary_all_scalar,
        eval_stationary_all_scalar,
        eval_stationary_all_scalar,
    );
}

#[test]
fn tape_scope_rollback_leaves_zero_leaked_ops_on_every_error_branch() {
    let guard = TapeScope::guard_with_hessian();
    let lam = TapeScope::with_active(|t| t.input(1.5));
    let can = TapeScope::with_active(|t| t.input(0.8));
    let mo = TapeScope::with_active(|t| t.input(1.1));
    let neg = TapeScope::with_active(|t| t.input(-0.2));
    let nan = TapeScope::with_active(|t| t.input(f64::NAN));
    let zero = TapeVar::from_f64(0.0);

    let assert_zero_leak = |res: Result<(), QueueReactiveLobError>, label: &str| {
        assert!(res.is_err(), "{label}: expected Err");
    };

    // 1. Negative intensity in Model I constructor.
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        QueueReactiveModelI::constant_rates(
            3,
            QueueLevelIntensities::new(lam, neg, mo),
            QueueLevelIntensities::new(lam, can, mo),
        )
        .map(|_| ()),
        "negative intensity",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. Non-finite intensity in exponential tilt (triggers exp ops before later NaN fails).
    let bad_model = QueueReactiveModelI {
        bid: vec![
            QueueLevelIntensities::new(lam, zero, zero),
            QueueLevelIntensities::new(lam, can, mo),
            QueueLevelIntensities::new(nan, can, mo),
        ],
        ask: vec![
            QueueLevelIntensities::new(lam, zero, zero),
            QueueLevelIntensities::new(lam, can, mo),
            QueueLevelIntensities::new(lam, can, mo),
        ],
    };
    let tilt_small = ImbalanceTiltSpec::new(lam * 0.2, can * 0.2, mo * 0.2);
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(&bad_model, tilt_small)
            .map(|_| ()),
        "exp tilt with later NaN",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2b. Exponential tilt that actually computes exp() ops on early states before a negative
    // intensity causes validation failure mid-loop (proving rollback of partial loop ops).
    let late_neg_model = QueueReactiveModelI {
        bid: vec![
            QueueLevelIntensities::new(lam, zero, zero),
            QueueLevelIntensities::new(lam, can, mo),
            QueueLevelIntensities::new(lam, neg, mo),
        ],
        ask: vec![
            QueueLevelIntensities::new(lam, zero, zero),
            QueueLevelIntensities::new(lam, can, mo),
            QueueLevelIntensities::new(lam, can, mo),
        ],
    };
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(&late_neg_model, tilt_small)
            .map(|_| ()),
        "exp tilt with late negative intensity",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. Linear tilt > 1.
    let valid_m1 =
        QueueReactiveModelI::symmetric_constant_rates(3, QueueLevelIntensities::new(lam, can, mo))
            .unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        QueueReactiveModel2D::from_model_i_linear_imbalance_tilt(
            &valid_m1,
            ImbalanceTiltSpec::new(lam, zero, zero), // 1.5 > 1
        )
        .map(|_| ()),
        "linear tilt > 1",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 4. Non-absorbing 2D generator (zero total depletion on all boundary states).
    let no_dep_m1 = QueueReactiveModelI::symmetric_constant_rates(
        3,
        QueueLevelIntensities::new(lam, zero, zero),
    )
    .unwrap();
    let no_dep_m2 = QueueReactiveModel2D::from_model_i(&no_dep_m1).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        try_mid_price_move_analytics(&no_dep_m2).map(|_| ()),
        "non-absorbing 2D",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 5. FIFO fill with zero market_order (fill unreachable).
    let no_mo_lvls = vec![
        QueueLevelIntensities::new(lam, zero, zero),
        QueueLevelIntensities::new(lam, can, zero),
        QueueLevelIntensities::new(lam, can, zero),
    ];
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        try_fifo_fill_analytics(&no_mo_lvls, Some(lam)).map(|_| ()),
        "FIFO zero MO",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 6. Negative FIFO horizon.
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        try_fifo_fill_analytics(&valid_m1.bid, Some(neg)).map(|_| ()),
        "FIFO negative horizon",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 7. 3D competing risk exceeding MAX_QUEUE_SIZE_3D_COMPETING.
    let big_m1 = QueueReactiveModelI::symmetric_constant_rates(
        MAX_QUEUE_SIZE_3D_COMPETING + 1,
        QueueLevelIntensities::new(lam, can, mo),
    )
    .unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        try_fifo_fill_before_move_3d_model_i(&big_m1, OrderSide::Bid).map(|_| ()),
        "3D cap exceeded",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 8. Reducible 1D stationary (lambda(0) == 0).
    let red_1d = vec![
        QueueLevelIntensities::new(zero, zero, zero),
        QueueLevelIntensities::new(lam, can, mo),
        QueueLevelIntensities::new(lam, can, mo),
    ];
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        try_stationary_distribution_1d(&red_1d).map(|_| ()),
        "reducible 1D stationary",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 9. Reducible 2D reflecting stationary & invalid regeneration distribution sum != 1.
    let red_m2 =
        QueueReactiveModel2D::from_model_i(&QueueReactiveModelI::symmetric(red_1d).unwrap())
            .unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        try_stationary_distribution_2d(&red_m2, &RegenerationKernel::Reflecting).map(|_| ()),
        "reducible 2D reflecting",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let valid_m2 = QueueReactiveModel2D::from_model_i(&valid_m1).unwrap();
    let bad_regen = RegenerationKernel::symmetric_reset(vec![lam * 0.05; 9]); // sums to 0.675 != 1
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        try_stationary_distribution_2d(&valid_m2, &bad_regen).map(|_| ()),
        "invalid regen sum",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 10. 1D birth-death zero exit rate & cap checks.
    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        try_birth_death_hitting(&[
            QueueLevelIntensities::new(lam, zero, zero),
            QueueLevelIntensities::new(zero, zero, zero),
            QueueLevelIntensities::new(lam, can, mo),
        ])
        .map(|_| ()),
        "1D birth-death trapped state",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        QueueReactiveModelI::constant_rates(
            MAX_QUEUE_SIZE_1D + 1,
            QueueLevelIntensities::new(lam, can, mo),
            QueueLevelIntensities::new(lam, can, mo),
        )
        .map(|_| ()),
        "1D cap exceeded",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let before = TapeScope::with_active(|t| t.len());
    assert_zero_leak(
        try_fifo_fill_before_move_front_2d(&[mo], &[zero, zero], &valid_m1.ask).map(|_| ()),
        "2D front dim mismatch",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let mut tape = guard.stop().unwrap();
    tape.clear();
}

// ============================================================================
// Edge Cases, Boundary Caps, & Large-Grid Stability
// ============================================================================

#[test]
fn checked_queue_queries_reject_truncated_grids() {
    let m = QueueReactiveModelI::symmetric(build_size_dependent_levels(2, 1., 0.5, 1.)).unwrap();
    let mismatch = Err(QueueReactiveLobError::DimensionMismatch);
    let mut moves = try_mid_price_move_analytics_model_i(&m).unwrap();
    moves.up_move_probabilities.clear();
    assert_eq!(moves.up_move_probability(1, 1), mismatch);
    assert_eq!(moves.down_move_probability(1, 1), mismatch);
    moves.expected_times_to_move.pop();
    assert_eq!(moves.expected_time_to_move(2, 2), mismatch);

    let mut fifo = try_fifo_fill_analytics(&m.bid, Some(1.)).unwrap();
    fifo.expected_fill_times.pop();
    fifo.fill_probabilities_within_horizon
        .as_mut()
        .unwrap()
        .clear();
    assert_eq!(fifo.expected_fill_time(2, 2), mismatch);
    assert_eq!(fifo.fill_probability_within_horizon(1, 1), mismatch);
    let mut front = try_fifo_fill_before_move_constant_rate_2d(1., 0.5, &m.ask).unwrap();
    front.expected_stopping_times.pop();
    assert_eq!(front.expected_stopping_time(2, 2), mismatch);
    let mut book = try_fifo_fill_before_move_3d_model_i(&m, OrderSide::Bid).unwrap();
    book.fill_probabilities.pop();
    assert_eq!(book.fill_probability(2, 2, 2), mismatch);

    let mut product = try_stationary_distribution_model_i(&m).unwrap();
    product.ask.pop();
    assert_eq!(product.joint_probability(2, 2), mismatch);
    let mut joint =
        try_stationary_distribution_2d(&m.to_2d().unwrap(), &RegenerationKernel::Reflecting)
            .unwrap();
    joint.probabilities.pop();
    assert_eq!(joint.probability(2, 2), mismatch);
}

#[test]
fn checked_queue_queries_reject_impossible_dimensions() {
    let m = QueueReactiveModelI::symmetric(build_size_dependent_levels(2, 1., 0.5, 1.)).unwrap();
    let mut grid = m.to_2d().unwrap();
    grid.max_queue_size = usize::MAX;
    assert_eq!(
        grid.get(0, 0),
        Err(QueueReactiveLobError::DimensionMismatch)
    );
    let mut moves = try_mid_price_move_analytics_model_i(&m).unwrap();
    moves.max_queue_size = usize::MAX;
    assert_eq!(
        moves.up_move_probability(3, 1),
        Err(QueueReactiveLobError::DimensionMismatch)
    );
    let mut fifo = try_fifo_fill_analytics(&m.bid, None).unwrap();
    fifo.max_queue_size = usize::MAX;
    assert_eq!(
        fifo.expected_fill_time(1, 1),
        Err(QueueReactiveLobError::DimensionMismatch)
    );
}

#[test]
fn q_max_one_edge_case_and_large_grid_banded_stability() {
    // Q_max = 1 exact closed-form identities across all engines.
    let m1 = QueueReactiveModelI::constant_rates(
        1,
        QueueLevelIntensities::new(2.0_f64, 0.5, 1.5),
        QueueLevelIntensities::new(1.5_f64, 1.0, 2.0),
    )
    .unwrap();
    let mv = try_mid_price_move_analytics_model_i(&m1).unwrap();
    assert!((mv.up_move_probability(1, 1).unwrap() - 3.0 / 5.0).abs() < 1e-15);
    assert!((mv.expected_time_to_move(1, 1).unwrap() - 1.0 / 5.0).abs() < 1e-15);

    let fifo1 = try_fifo_fill_analytics(&m1.bid, Some(0.4)).unwrap();
    assert!((fifo1.expected_fill_time(1, 1).unwrap() - 1.0 / 1.5).abs() < 1e-15);
    assert!(
        (fifo1.fill_probability_within_horizon(1, 1).unwrap() - (1.0 - (-0.6_f64).exp())).abs()
            < 1e-15
    );

    let bd1 = try_birth_death_hitting(&m1.bid).unwrap();
    assert_eq!(bd1.hit_zero_before_max_probabilities, vec![1.0, 0.0]);
    assert!((bd1.expected_depletion_times_reflecting.unwrap()[1] - 0.5).abs() < 1e-15);

    // Out-of-bounds queries rejected cleanly.
    assert!(matches!(
        mv.up_move_probability(0, 1),
        Err(QueueReactiveLobError::InvalidInput(_))
    ));
    assert!(matches!(
        mv.up_move_probability(2, 1),
        Err(QueueReactiveLobError::InvalidInput(_))
    ));
    assert!(matches!(
        fifo1.expected_fill_time(0, 1),
        Err(QueueReactiveLobError::InvalidInput(_))
    ));
    assert!(matches!(
        fifo1.expected_fill_time(2, 1),
        Err(QueueReactiveLobError::InvalidInput(_))
    ));
    assert!(matches!(
        QueueReactiveModel2D::<f64>::new(MAX_QUEUE_SIZE_2D + 1, vec![]),
        Err(QueueReactiveLobError::InvalidInput(_))
    ));
    assert!(matches!(
        QueueReactiveModel2D::<f64>::new(
            2,
            vec![QueueStateIntensities2D::new(1.0, 1.0, 1.0, 1.0, 1.0, 1.0); 4]
        ),
        Err(QueueReactiveLobError::DimensionMismatch)
    ));

    // Large 2D banded LU solve at Q_max = 32 (N = 1,024) and Q_max = 64 (N = 4,096).
    for q_big in [32usize, MAX_QUEUE_SIZE_2D] {
        let lvls = build_size_dependent_levels(q_big, 1.5_f64, 0.8, 1.0);
        let sym = QueueReactiveModelI::symmetric(lvls).unwrap();
        let an = try_mid_price_move_analytics_model_i(&sym).unwrap();
        let mid = q_big / 2;
        assert!((an.up_move_probability(mid, mid).unwrap() - 0.5).abs() < 1e-13);
        assert!(an.expected_time_to_move(mid, mid).unwrap() > 0.0);
    }

    // Large 1D log-space stationary distribution at Q_max = 256 under strong drift (no overflow).
    for (lam, dep) in [(0.5_f64, 2.0_f64), (2.0_f64, 0.5_f64)] {
        let lvls: Vec<_> = (0..=MAX_QUEUE_SIZE_1D)
            .map(|q| QueueLevelIntensities::new(lam, if q == 0 { 0.0 } else { dep }, 0.0))
            .collect();
        let st = try_stationary_distribution_1d(&lvls).unwrap();
        assert!((st.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-13);
        assert!(st.probabilities.iter().all(|p| p.is_finite() && *p >= 0.0));
    }
}

#[test]
fn adversarial_multistep_uniformization_seam_zero_rate_ad_and_opposite_drift_stationary() {
    // 1. Multi-step uniformization AD parity (gamma * horizon > 40) AND huge horizon stability.
    fn eval_fifo_long_horizon<T: Real>(p: &[T; 4]) -> T {
        let lvls = build_size_dependent_levels(5, p[0], p[1], p[2]);
        let an = try_fifo_fill_analytics(&lvls, Some(p[3])).unwrap();
        an.fill_probability_within_horizon(4, 5).unwrap()
    }
    assert_ad_full_parity(
        "fifo_multistep_horizon",
        [1.8, 0.7, 0.9, 9.5], // gamma * horizon ~ 50 -> 2 full steps + remainder
        eval_fifo_long_horizon,
        eval_fifo_long_horizon,
        eval_fifo_long_horizon,
        eval_fifo_long_horizon,
        eval_fifo_long_horizon,
    );

    // Huge horizon (t = 1e8) converges cleanly to 1.0 without hanging or NaN.
    let lvls_f64 = build_size_dependent_levels(5, 1.8_f64, 0.7, 0.9);
    let huge = try_fifo_fill_analytics(&lvls_f64, Some(1e8)).unwrap();
    for q_own in 1..=5 {
        for k in 1..=q_own {
            assert!((huge.fill_probability_within_horizon(k, q_own).unwrap() - 1.0).abs() < 1e-15);
        }
    }

    // 2. Right-hand 1st & 2nd derivative at horizon = 0.0 (active Dual2 & TapeVar).
    let d2_lvls = build_size_dependent_levels(
        4,
        ql_ad::Dual2::<1>::from_f64(1.6),
        ql_ad::Dual2::from_f64(0.8),
        ql_ad::Dual2::from_f64(1.2),
    );
    let at_zero = try_fifo_fill_analytics(&d2_lvls, Some(ql_ad::Dual2::variable(0.0, 0))).unwrap();
    // At a = 0, b = 0 (k = 1, q_own = 1): P(tau <= t) = mu(1)*t + 0.5*(-mu(1)*(mu(1)+lam(1)) + lam(1)*mu(2)?)...
    // Exact check against forward 4th-order Taylor / tiny positive step!
    let p_k1 = at_zero.fill_probability_within_horizon(1, 1).unwrap();
    assert_eq!(p_k1.val, 0.0);
    let expected_d1_k1 = d2_lvls[1].market_order.val;
    assert!((p_k1.d1[0] - expected_d1_k1).abs() < 1e-14);
    let p_k2 = at_zero.fill_probability_within_horizon(2, 2).unwrap();
    assert_eq!(p_k2.val, 0.0);
    assert!(p_k2.d1[0].abs() < 1e-14); // 2 lots ahead -> 0 instantaneous fill rate at t=0+!
    // d2/dt2 at (k=2, q_own=2) = (mu(2) + 0.5*c(2)) * mu(1) (only 2-step path to fill)!
    let expected_d2_k2 =
        (d2_lvls[2].market_order.val + 0.5 * d2_lvls[2].cancel.val) * d2_lvls[1].market_order.val;
    assert!(
        (p_k2.d2[0][0] - expected_d2_k2).abs() < 1e-13,
        "t=0+ d2/dt2 at (k=2,q=2): got {} vs {expected_d2_k2}",
        p_k2.d2[0][0]
    );

    // 3. Right-hand derivative at lambda = 0.0 in 1D birth-death and 2D mid-price move (no ln(0) NaN).
    let eps = 1e-6_f64;
    let bd_at_0 = try_birth_death_hitting(&[
        QueueLevelIntensities::new(
            ql_ad::Dual2::<1>::variable(0.0, 0),
            ql_ad::Dual2::zero(),
            ql_ad::Dual2::zero(),
        ),
        QueueLevelIntensities::new(
            ql_ad::Dual2::variable(0.0, 0),
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::from_f64(1.0),
        ),
        QueueLevelIntensities::new(
            ql_ad::Dual2::variable(0.0, 0),
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::from_f64(1.0),
        ),
        QueueLevelIntensities::new(
            ql_ad::Dual2::variable(0.0, 0),
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::from_f64(1.0),
        ),
    ])
    .unwrap();
    let bd_eps = try_birth_death_hitting(&[
        QueueLevelIntensities::new(eps, 0.0, 0.0),
        QueueLevelIntensities::new(eps, 1.0, 1.0),
        QueueLevelIntensities::new(eps, 1.0, 1.0),
        QueueLevelIntensities::new(eps, 1.0, 1.0),
    ])
    .unwrap();
    assert!(bd_at_0.hit_zero_before_max_probabilities[2].all_lanes_finite());
    let fd_h0 = (bd_eps.hit_zero_before_max_probabilities[2] - 1.0) / eps;
    assert!((bd_at_0.hit_zero_before_max_probabilities[2].d1[0] - fd_h0).abs() < 1e-5);

    // 4. Extreme opposite-drift 2D reflecting stationary distribution (mode at corner (Q_max, 0)).
    let q_opp_drift = 16usize;
    let opp_model_i = QueueReactiveModelI::constant_rates(
        q_opp_drift,
        QueueLevelIntensities::new(10.0_f64, 0.1, 0.1), // bid drifts hard to Q_max
        QueueLevelIntensities::new(0.2_f64, 5.0, 5.0),  // ask drifts hard to 0
    )
    .unwrap();
    let opp_2d = QueueReactiveModel2D::from_model_i(&opp_model_i).unwrap();
    let st_opp_i = try_stationary_distribution_model_i(&opp_model_i).unwrap();
    let st_opp_2d =
        try_stationary_distribution_2d(&opp_2d, &RegenerationKernel::Reflecting).unwrap();
    assert!((st_opp_2d.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    assert!(reflecting_2d_kolmogorov_residual(&opp_2d, &st_opp_2d.probabilities) < 1e-12);
    assert!(
        (st_opp_2d.probability(q_opp_drift, 0).unwrap()
            - st_opp_i.joint_probability(q_opp_drift, 0).unwrap())
        .abs()
            < 1e-13
    );
}

// ============================================================================
// Stability Regressions: Upward Drift, Anchoring, Multi-Scale, Stiff Horizon, MLE, & MC
// ============================================================================

#[test]
fn birth_death_upward_drift_reflecting_recurrence_and_overflow_rollback() {
    // Upward-drift 1D queues across Q_max in 50..=256 at lambda/d = 2.0 (exact E_Q = 2^{Q+1} - Q - 2).
    for q_max in [50usize, 128, MAX_QUEUE_SIZE_1D] {
        let levels: Vec<_> = (0..=q_max)
            .map(|q| {
                QueueLevelIntensities::new(
                    2.0_f64,
                    if q == 0 { 0.0 } else { 0.5 },
                    if q == 0 { 0.0 } else { 0.5 },
                )
            })
            .collect();
        let res = try_birth_death_hitting(&levels).unwrap();
        let refl = res.expected_depletion_times_reflecting.as_ref().unwrap();
        assert!((res.hit_zero_before_max_probabilities[1] - 0.5).abs() < 1e-14);
        let expected_exit_1 = (q_max as f64) * 0.5 - 1.0;
        assert!(
            (res.expected_exit_times[1] - expected_exit_1).abs() < 1e-11 * expected_exit_1,
            "Q_max={q_max}: exit[1]={} vs {expected_exit_1}",
            res.expected_exit_times[1]
        );
        let expected_refl_max = 2.0_f64.powi((q_max + 1) as i32) - (q_max as f64 + 2.0);
        assert!(
            (refl[q_max] - expected_refl_max).abs() <= 1e-12 * expected_refl_max,
            "Q_max={q_max}: refl[{q_max}]={} vs {expected_refl_max}",
            refl[q_max]
        );
    }

    // Steep upward drift: Q_max >= 4 at lambda/d = 1e4.
    let q_steep = 10usize;
    let r = 1e4_f64;
    let steep_levels: Vec<_> = (0..=q_steep)
        .map(|q| {
            QueueLevelIntensities::new(
                r,
                if q == 0 { 0.0 } else { 0.4 },
                if q == 0 { 0.0 } else { 0.6 },
            )
        })
        .collect();
    let steep = try_birth_death_hitting(&steep_levels).unwrap();
    let steep_refl = steep.expected_depletion_times_reflecting.as_ref().unwrap();
    let mut ref_sum = 0.0_f64;
    for (k, &got) in steep_refl.iter().enumerate().take(q_steep + 1).skip(1) {
        let delta_k = (r.powi((q_steep - k + 1) as i32) - 1.0) / (r - 1.0);
        ref_sum += delta_k;
        assert!(
            (got - ref_sum).abs() <= 1e-12 * ref_sum,
            "steep k={k}: {got} vs {ref_sum}"
        );
    }

    // Exact 1st- & 2nd-order <T: Real> AD parity on upward-drift reflecting recurrence.
    fn eval_upward_refl_50<T: Real>(p: &[T; 2]) -> T {
        let levels: Vec<_> = (0..=50)
            .map(|q| {
                QueueLevelIntensities::new(
                    p[0],
                    if q == 0 { T::zero() } else { p[1] * 0.5 },
                    if q == 0 { T::zero() } else { p[1] * 0.5 },
                )
            })
            .collect();
        let res = try_birth_death_hitting(&levels).unwrap();
        res.expected_depletion_times_reflecting.as_ref().unwrap()[50] * 1e-15
            + res.expected_exit_times[1]
    }
    assert_ad_full_parity(
        "birth_death_upward_drift_q50",
        [2.0, 1.0],
        eval_upward_refl_50,
        eval_upward_refl_50,
        eval_upward_refl_50,
        eval_upward_refl_50,
        eval_upward_refl_50,
    );

    fn eval_steep_refl_5<T: Real>(p: &[T; 2]) -> T {
        let levels: Vec<_> = (0..=5)
            .map(|q| {
                QueueLevelIntensities::new(
                    p[0],
                    if q == 0 { T::zero() } else { p[1] * 0.4 },
                    if q == 0 { T::zero() } else { p[1] * 0.6 },
                )
            })
            .collect();
        let res = try_birth_death_hitting(&levels).unwrap();
        res.expected_depletion_times_reflecting.as_ref().unwrap()[5] * 1e-16
    }
    assert_ad_full_parity(
        "birth_death_steep_drift_1e4",
        [1e4, 1.0],
        eval_steep_refl_5,
        eval_steep_refl_5,
        eval_steep_refl_5,
        eval_steep_refl_5,
        eval_steep_refl_5,
    );

    // Inner reflecting overflow at Q_max = 100 (1e4^100 > f64::MAX) rolls back inner tape ops
    // with zero leak while keeping valid two-sided Dual2 and 1st-order TapeVar derivatives.
    let q_overflow = 100usize;
    let d2_levels: Vec<_> = (0..=q_overflow)
        .map(|q| {
            QueueLevelIntensities::new(
                ql_ad::Dual2::<2>::variable(1e4, 0),
                if q == 0 {
                    ql_ad::Dual2::zero()
                } else {
                    ql_ad::Dual2::variable(0.5, 1)
                },
                if q == 0 {
                    ql_ad::Dual2::zero()
                } else {
                    ql_ad::Dual2::variable(0.5, 1)
                },
            )
        })
        .collect();
    let d2_res = try_birth_death_hitting(&d2_levels).unwrap();
    assert!(d2_res.expected_depletion_times_reflecting.is_none());
    assert!(d2_res.expected_exit_times[50].all_lanes_finite());

    let guard = TapeScope::guard();
    let lam_tv = TapeScope::with_active(|t| t.input(1e4));
    let dep_tv = TapeScope::with_active(|t| t.input(0.5));
    let zero_tv = TapeVar::from_f64(0.0);

    let mut skip_levels: Vec<_> = (0..=q_overflow)
        .map(|q| {
            QueueLevelIntensities::new(
                lam_tv,
                if q == 0 { zero_tv } else { dep_tv },
                if q == 0 { zero_tv } else { dep_tv },
            )
        })
        .collect();
    skip_levels[q_overflow] = QueueLevelIntensities::new(lam_tv, zero_tv, zero_tv);
    let len0 = TapeScope::with_active(|t| t.len());
    let skip_res = try_birth_death_hitting(&skip_levels).unwrap();
    assert!(skip_res.expected_depletion_times_reflecting.is_none());
    let ops_without_refl = TapeScope::with_active(|t| t.len()) - len0;

    let ov_levels: Vec<_> = (0..=q_overflow)
        .map(|q| {
            QueueLevelIntensities::new(
                lam_tv,
                if q == 0 { zero_tv } else { dep_tv },
                if q == 0 { zero_tv } else { dep_tv },
            )
        })
        .collect();
    let len1 = TapeScope::with_active(|t| t.len());
    let ov_res = try_birth_death_hitting(&ov_levels).unwrap();
    let ops_with_rolled_back_refl = TapeScope::with_active(|t| t.len()) - len1;
    assert!(ov_res.expected_depletion_times_reflecting.is_none());
    assert_eq!(
        ops_with_rolled_back_refl, ops_without_refl,
        "overflowed reflecting computation leaked tape ops"
    );
    let adj = TapeScope::gradient_from(ov_res.expected_exit_times[50]);
    let ref_exit = d2_res.expected_exit_times[50];
    assert!((adj.gradient(lam_tv) - ref_exit.d1[0]).abs() < 1e-11 * ref_exit.d1[0].abs().max(1.0));
    assert!((adj.gradient(dep_tv) - ref_exit.d1[1]).abs() < 1e-11 * ref_exit.d1[1].abs().max(1.0));
    let _ = guard.stop();

    // 2nd-order TapeScope::guard_with_hessian rollback check on reflecting overflow (Q_max = 8, lam = 1e45).
    let q_ov2 = 8usize;
    let d2_ov2: Vec<_> = (0..=q_ov2)
        .map(|q| {
            QueueLevelIntensities::new(
                ql_ad::Dual2::<2>::variable(1e45, 0),
                if q == 0 {
                    ql_ad::Dual2::zero()
                } else {
                    ql_ad::Dual2::variable(0.5, 1)
                },
                if q == 0 {
                    ql_ad::Dual2::zero()
                } else {
                    ql_ad::Dual2::variable(0.5, 1)
                },
            )
        })
        .collect();
    let ref_ov2 = try_birth_death_hitting(&d2_ov2).unwrap();
    assert!(ref_ov2.expected_depletion_times_reflecting.is_none());

    let guard2 = TapeScope::guard_with_hessian();
    let lam2 = TapeScope::with_active(|t| t.input(1e45));
    let dep2 = TapeScope::with_active(|t| t.input(0.5));
    let mut skip2: Vec<_> = (0..=q_ov2)
        .map(|q| {
            QueueLevelIntensities::new(
                lam2,
                if q == 0 { zero_tv } else { dep2 },
                if q == 0 { zero_tv } else { dep2 },
            )
        })
        .collect();
    skip2[q_ov2] = QueueLevelIntensities::new(lam2, zero_tv, zero_tv);
    let s0 = TapeScope::with_active(|t| t.len());
    let _ = try_birth_death_hitting(&skip2).unwrap();
    let delta_skip2 = TapeScope::with_active(|t| t.len()) - s0;

    let ov2: Vec<_> = (0..=q_ov2)
        .map(|q| {
            QueueLevelIntensities::new(
                lam2,
                if q == 0 { zero_tv } else { dep2 },
                if q == 0 { zero_tv } else { dep2 },
            )
        })
        .collect();
    let s1 = TapeScope::with_active(|t| t.len());
    let res_ov2 = try_birth_death_hitting(&ov2).unwrap();
    let delta_ov2 = TapeScope::with_active(|t| t.len()) - s1;
    assert!(res_ov2.expected_depletion_times_reflecting.is_none());
    assert_eq!(delta_ov2, delta_skip2);

    let y2 = res_ov2.expected_exit_times[4];
    let mut tape2 = guard2.stop().unwrap();
    let (v2, g2, h2) = tape2.value_grad_and_hessian(&y2, &[lam2, dep2]);
    let ref_e2 = ref_ov2.expected_exit_times[4];
    assert!((v2 - ref_e2.val).abs() <= 1e-13 * ref_e2.val.abs().max(1.0));
    for i in 0..2 {
        assert!((g2[i] - ref_e2.d1[i]).abs() <= 1e-11 * ref_e2.d1[i].abs().max(1.0));
        for j in i..2 {
            assert!((h2[i][j] - ref_e2.d2[i][j]).abs() <= 1e-9 * ref_e2.d2[i][j].abs().max(1.0));
        }
    }
    tape2.clear();
}

#[test]
fn reflecting_anchor_mean_reverting_qmax64_and_coupled_reanchor_hops() {
    // Symmetric mean-reverting Model I on Q_max = 64 with off-center mode (16, 16).
    let q_max = MAX_QUEUE_SIZE_2D;
    let levels: Vec<_> = (0..=q_max)
        .map(|q| {
            let lam = if q < 16 { 10.0 } else { 1.0 };
            let (can, mo) = if q == 0 {
                (0.0, 0.0)
            } else if q <= 16 {
                (0.5, 0.5)
            } else {
                (5.0, 5.0)
            };
            QueueLevelIntensities::new(lam, can, mo)
        })
        .collect();
    let model_i = QueueReactiveModelI::symmetric(levels).unwrap();
    let m2d = QueueReactiveModel2D::from_model_i(&model_i).unwrap();

    let st_i = try_stationary_distribution_model_i(&model_i).unwrap();
    let st_2d = try_stationary_distribution_2d(&m2d, &RegenerationKernel::Reflecting).unwrap();

    assert!((st_2d.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    assert!(reflecting_2d_kolmogorov_residual(&m2d, &st_2d.probabilities) < 1e-12);
    assert!(
        (st_2d.probability(16, 16).unwrap() - st_i.joint_probability(16, 16).unwrap()).abs()
            < 1e-13
    );
    let mut max_diff = 0.0_f64;
    for qb in 0..=q_max {
        for qa in 0..=q_max {
            let d = (st_2d.probability(qb, qa).unwrap() - st_i.joint_probability(qb, qa).unwrap())
                .abs();
            max_diff = max_diff.max(d);
        }
    }
    assert!(
        max_diff < 1e-12,
        "Q_max=64 mean-reverting 2D vs Model I product max_diff = {max_diff}"
    );

    // Strongly coupled 2D book whose mode (4, 14) disagrees with marginal averages,
    // exercising multi-hop argmax re-anchoring.
    let q_c = 20usize;
    let side = q_c + 1;
    let mut states = Vec::with_capacity(side * side);
    for qb in 0..=q_c {
        for qa in 0..=q_c {
            // Pulls (qb, qa) hard toward (4, 14) on the upper-left quadrant and weakly toward
            // (16, 4) elsewhere so marginal averages point away from the true mode (4, 14).
            let (lam_b, dep_b) = if qa >= 10 {
                (
                    if qb < 4 { 8.0 } else { 0.5 },
                    if qb <= 4 { 0.5 } else { 8.0 },
                )
            } else {
                (
                    if qb < 16 { 2.0 } else { 1.0 },
                    if qb <= 16 { 1.0 } else { 2.0 },
                )
            };
            let (lam_a, dep_a) = if qb <= 8 {
                (
                    if qa < 14 { 8.0 } else { 0.5 },
                    if qa <= 14 { 0.5 } else { 8.0 },
                )
            } else {
                (
                    if qa < 4 { 2.0 } else { 1.0 },
                    if qa <= 4 { 1.0 } else { 2.0 },
                )
            };
            states.push(QueueStateIntensities2D::new(
                lam_b,
                if qb == 0 { 0.0 } else { 0.5 * dep_b },
                if qb == 0 { 0.0 } else { 0.5 * dep_b },
                lam_a,
                if qa == 0 { 0.0 } else { 0.5 * dep_a },
                if qa == 0 { 0.0 } else { 0.5 * dep_a },
            ));
        }
    }
    let m2d_coupled = QueueReactiveModel2D::new(q_c, states).unwrap();
    let st_c =
        try_stationary_distribution_2d(&m2d_coupled, &RegenerationKernel::Reflecting).unwrap();
    assert!((st_c.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    assert!(st_c.probabilities.iter().all(|&p| p >= -1e-14));
    assert!(reflecting_2d_kolmogorov_residual(&m2d_coupled, &st_c.probabilities) < 1e-12);
    assert!(st_c.probability(4, 14).unwrap() > 0.5);
}

#[test]
fn multiscale_equilibration_and_time_scale_invariance() {
    // Multi-scale Q_max = 2 book: state (2, 2) intensities = 1e7, all other states = 1e-7.
    let q_max = 2usize;
    let side = q_max + 1;
    let mut states = Vec::with_capacity(side * side);
    for qb in 0..=q_max {
        for qa in 0..=q_max {
            let r = if qb == 2 && qa == 2 { 1e7 } else { 1e-7 };
            states.push(QueueStateIntensities2D::new(
                r,
                if qb == 0 { 0.0 } else { r },
                if qb == 0 { 0.0 } else { r },
                r,
                if qa == 0 { 0.0 } else { r },
                if qa == 0 { 0.0 } else { r },
            ));
        }
    }
    let ms_model = QueueReactiveModel2D::new(q_max, states).unwrap();

    let mv = try_mid_price_move_analytics(&ms_model).unwrap();
    assert!((mv.up_move_probability(1, 1).unwrap() - 0.5).abs() < 1e-14);
    assert!((mv.up_move_probability(2, 2).unwrap() - 0.5).abs() < 1e-14);
    assert!(
        (mv.up_move_probability(1, 2).unwrap() + mv.up_move_probability(2, 1).unwrap() - 1.0).abs()
            < 1e-14
    );
    assert!(mv.expected_time_to_move(1, 1).unwrap().is_finite());
    assert!(mv.expected_time_to_move(2, 2).unwrap().is_finite());

    let st_refl =
        try_stationary_distribution_2d(&ms_model, &RegenerationKernel::Reflecting).unwrap();
    assert!((st_refl.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    assert!(st_refl.probabilities.iter().all(|&p| p >= 0.0));
    assert!(reflecting_2d_kolmogorov_residual(&ms_model, &st_refl.probabilities) < 1e-12 * 1e7);
    for qb in 0..=q_max {
        for qa in 0..=q_max {
            assert!(
                (st_refl.probability(qb, qa).unwrap() - st_refl.probability(qa, qb).unwrap()).abs()
                    < 1e-14
            );
        }
    }
    assert!(st_refl.probability(2, 2).unwrap() > 0.0 && st_refl.probability(2, 2).unwrap() < 1e-13);

    let regen = RegenerationKernel::point_reset(q_max, 1, 2, 2, 1).unwrap();
    let st_regen = try_stationary_distribution_2d(&ms_model, &regen).unwrap();
    assert!((st_regen.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    assert!(st_regen.probabilities.iter().all(|&p| p >= 0.0));

    // Time-scale invariance G -> c * G across c in {1e-12, 1.0, 1e8}.
    let q_sc = 5usize;
    let base_bid = build_size_dependent_levels(q_sc, 2.1_f64, 0.85, 1.15);
    let base_ask = build_size_dependent_levels(q_sc, 1.7_f64, 0.95, 1.25);
    let base_m1 = QueueReactiveModelI::new(base_bid, base_ask).unwrap();
    let base_m2 = QueueReactiveModel2D::from_model_i_exponential_imbalance_tilt(
        &base_m1,
        ImbalanceTiltSpec::new(0.3, 0.25, 0.4),
    )
    .unwrap();
    let regen_sc = RegenerationKernel::point_reset(q_sc, 2, 3, 3, 2).unwrap();

    let ref_mv = try_mid_price_move_analytics(&base_m2).unwrap();
    let ref_refl =
        try_stationary_distribution_2d(&base_m2, &RegenerationKernel::Reflecting).unwrap();
    let ref_regen = try_stationary_distribution_2d(&base_m2, &regen_sc).unwrap();

    for c in [1e-12_f64, 1.0, 1e8] {
        let scaled_states: Vec<_> = base_m2
            .states
            .iter()
            .map(|s| {
                QueueStateIntensities2D::new(
                    s.bid_limit * c,
                    s.bid_cancel * c,
                    s.bid_mo * c,
                    s.ask_limit * c,
                    s.ask_cancel * c,
                    s.ask_mo * c,
                )
            })
            .collect();
        let m_scaled = QueueReactiveModel2D::new(q_sc, scaled_states).unwrap();

        let mv_c = try_mid_price_move_analytics(&m_scaled).unwrap();
        for i in 0..ref_mv.up_move_probabilities.len() {
            assert!(
                (mv_c.up_move_probabilities[i] - ref_mv.up_move_probabilities[i]).abs() < 1e-13,
                "scale {c}: u[{i}] mismatch"
            );
            assert!(
                (mv_c.expected_times_to_move[i] * c - ref_mv.expected_times_to_move[i]).abs()
                    < 1e-12 * ref_mv.expected_times_to_move[i].max(1.0),
                "scale {c}: tau[{i}] mismatch"
            );
        }

        let refl_c =
            try_stationary_distribution_2d(&m_scaled, &RegenerationKernel::Reflecting).unwrap();
        for i in 0..ref_refl.probabilities.len() {
            assert!(
                (refl_c.probabilities[i] - ref_refl.probabilities[i]).abs() < 1e-13,
                "scale {c}: reflecting pi[{i}] mismatch"
            );
        }

        let regen_c = try_stationary_distribution_2d(&m_scaled, &regen_sc).unwrap();
        for i in 0..ref_regen.probabilities.len() {
            assert!(
                (regen_c.probabilities[i] - ref_regen.probabilities[i]).abs() < 1e-13,
                "scale {c}: regen pi[{i}] mismatch"
            );
        }
        assert!(
            (regen_c.up_move_intensity.unwrap() / c - ref_regen.up_move_intensity.unwrap()).abs()
                < 1e-12 * ref_regen.up_move_intensity.unwrap()
        );
        assert!(
            (regen_c.down_move_intensity.unwrap() / c - ref_regen.down_move_intensity.unwrap())
                .abs()
                < 1e-12 * ref_regen.down_move_intensity.unwrap()
        );
    }

    // AD parity on a multi-scale 2D reflecting stationary distribution (column+row equilibration).
    fn eval_multiscale_stat_ad<T: Real>(p: &[T; 2]) -> T {
        let mut sts = Vec::with_capacity(9);
        for qb in 0..=2 {
            for qa in 0..=2 {
                let s = if qb == 2 && qa == 2 { p[0] } else { p[1] };
                sts.push(QueueStateIntensities2D::new(
                    s,
                    if qb == 0 { T::zero() } else { s },
                    if qb == 0 { T::zero() } else { s * 0.5 },
                    s * 0.9,
                    if qa == 0 { T::zero() } else { s * 0.8 },
                    if qa == 0 { T::zero() } else { s * 0.6 },
                ));
            }
        }
        let m = QueueReactiveModel2D::new(2, sts).unwrap();
        let st = try_stationary_distribution_2d(&m, &RegenerationKernel::Reflecting).unwrap();
        st.probability(1, 1).unwrap() + st.probability(2, 2).unwrap() * 1e6
    }
    assert_ad_full_parity(
        "multiscale_2d_stationary_ad",
        [1e4, 1e-3],
        eval_multiscale_stat_ad,
        eval_multiscale_stat_ad,
        eval_multiscale_stat_ad,
        eval_multiscale_stat_ad,
        eval_multiscale_stat_ad,
    );
}

#[test]
fn fifo_fill_is_invariant_to_rate_units_and_inaccessible_stiff_states() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let level = |rate| QueueLevelIntensities::new(c(0.), c(0.), rate);
    for (rate, other) in [(1., 1.), (1., 1e18), (1e-28, 1e-28), (1e-36, 1e-36)] {
        let rates = [level(c(0.)), level(c(rate)), level(c(other))];
        let horizon = Dual2::variable(1., 0) / rate;
        let result = try_fifo_fill_analytics(&rates, Some(horizon)).unwrap();
        let p = result.fill_probability_within_horizon(1, 1).unwrap();
        // No arrivals or cancellations. A resting front lot cannot reach q=2.
        let survival = (-1_f64).exp();
        assert!(
            (p.val - (1. - survival)).abs() < 2e-13,
            "{rate} {other} {p:?}"
        );
        assert!((p.d1[0] - survival).abs() < 2e-13);
        assert!((p.d2[0][0] + survival).abs() < 2e-13);
    }
}

#[test]
fn rapid_transitions_preserve_slow_absorption_time_and_risk() {
    // Both interior states have the same unit exit hazard. Cycling between
    // them arbitrarily quickly leaves the absorption law exponential.
    let l = QueueLevelIntensities::new;
    for (rate, ratio) in [(1e-100, 1e13), (1., 1e13), (1e100, 1e13), (1., 1e18)] {
        let churn = rate * ratio;
        let empty = l(0., 0., 0.);
        let drain = l(0., 0., rate);
        let hit = try_birth_death_hitting(&[empty, l(churn, 0., rate), l(rate, 0., churn), drain])
            .unwrap();
        let other = vec![empty, l(churn, 0., 0.), l(0., 0., churn)];
        let book = QueueReactiveModelI::new(vec![empty, drain, drain], other.clone()).unwrap();
        let mid = try_mid_price_move_analytics_model_i(&book).unwrap();
        let front = try_fifo_fill_before_move_constant_rate_2d(rate, 0., &other).unwrap();
        let full = try_fifo_fill_before_move_3d_model_i(&book, OrderSide::Bid).unwrap();
        for q in [1, 2] {
            for time in [
                hit.expected_exit_times[q],
                mid.expected_time_to_move(1, q).unwrap(),
                front.expected_stopping_time(1, q).unwrap(),
                full.expected_stopping_time(1, 1, q).unwrap(),
            ] {
                assert!((time * rate - 1.).abs() < 2e-14, "{time} at {rate}");
            }
        }
    }

    use ql_ad::Dual2;
    let rate = Dual2::<1>::variable(1., 0);
    let c = Dual2::from_value;
    let l = QueueLevelIntensities::new;
    let fifo = try_fifo_fill_analytics(
        &[
            l(c(0.), c(0.), c(0.)),
            l(rate * 1e18, c(0.), rate),
            l(c(0.), rate * 2e18, rate),
        ],
        Some(c(1.)),
    )
    .unwrap();
    for q in [1, 2] {
        let time = fifo.expected_fill_time(1, q).unwrap();
        assert!((time.val - 1.).abs() < 2e-14);
        assert!((time.d1[0] + 1.).abs() < 2e-14);
        assert!((time.d2[0][0] - 2.).abs() < 2e-14);
        let p = fifo.fill_probability_within_horizon(1, q).unwrap();
        assert!((p.val - (1. - (-1_f64).exp())).abs() < 2e-14);
    }

    // At depth two the market order races a cancellation. A first-step
    // calculation gives E[t] = (a + b + y)/(a*y) when the front has no fills
    // at depth one, arrival rate a, cancellation rate b and depth-two rate y.
    fn asymmetric<T: Real>(p: &[T; 1]) -> T {
        let l = QueueLevelIntensities::new;
        let z = T::zero();
        let rates = [
            l(z, z, z),
            l(p[0] * 1e21, z, z),
            l(z, p[0] * 2e30, p[0] * 2.),
        ];
        try_fifo_fill_analytics(&rates, None)
            .unwrap()
            .expected_fill_time(1, 1)
            .unwrap()
            / 500_000_000.5
    }
    assert_ad_full_parity(
        "relative FIFO clock",
        [1.],
        asymmetric,
        asymmetric,
        asymmetric,
        asymmetric,
        asymmetric,
    );
    // At depth two both neighboring depths are reachable. Differentiating
    // the two competing jump rates requires both adjacent time differences.
    fn three_depths<T: Real>(p: &[T; 2]) -> T {
        let l = QueueLevelIntensities::new;
        let z = T::zero();
        let a = T::from_f64(1e18);
        let rates = [
            l(z, z, z),
            l(a, z, T::one()),
            l(p[0] * a, p[1] * a * 2., T::from_f64(0.1)),
            l(z, a * 1.5, T::from_f64(3.)),
        ];
        try_fifo_fill_analytics(&rates, None)
            .unwrap()
            .expected_fill_time(1, 2)
            .unwrap()
    }
    assert_ad_full_parity(
        "competing FIFO arrivals and cancels",
        [1., 1.],
        three_depths,
        three_depths,
        three_depths,
        three_depths,
        three_depths,
    );
}

#[test]
fn event_log_checks_exit_intensity_after_applying_queue_limits() {
    let zero = QueueLevelIntensities::new(0., 0., 0.);
    let high = QueueLevelIntensities::new(1e308, 1e308, 0.);
    assert!(matches!(
        simulate_lob_event_log_1d(&[zero, high, zero], 1, 1., 42, 8),
        Err(QueueReactiveLobError::NonFinite(
            "event-log total intensity"
        ))
    ));
    for (levels, q, first) in [
        ([high, zero], 0, LobEventKind::LimitArrival),
        ([zero, high], 1, LobEventKind::Cancel),
    ] {
        let log = simulate_lob_event_log_1d(&levels, q, 1., 42, 1).unwrap();
        assert_eq!(log.len(), 2);
        assert!(log[0].sojourn_time > 0.);
        assert_eq!(log[0].kind, first);
        assert_eq!(log[1].kind, LobEventKind::SojournOnly);
    }
}

#[test]
fn event_budget_censors_only_after_the_requested_observation_window() {
    let l = QueueLevelIntensities::new;
    let levels = [l(1., 0., 0.), l(0., 0., 1.)];
    let log = simulate_lob_event_log_1d(&levels, 0, 100., 0x111, 1000).unwrap();
    assert!(matches!(
        simulate_lob_event_log_1d(&levels, 0, 100., 0x111, 1),
        Err(QueueReactiveLobError::InvalidInput(_))
    ));
    let horizon = log[0].sojourn_time + 0.5 * log[1].sojourn_time;
    let capped = simulate_lob_event_log_1d(&levels, 0, horizon, 0x111, 1).unwrap();
    assert_eq!(
        capped,
        simulate_lob_event_log_1d(&levels, 0, horizon, 0x111, 100).unwrap()
    );
    assert_eq!(capped[0], log[0]);
    assert_eq!(capped[1].kind, LobEventKind::SojournOnly);
    assert_eq!(capped[1].sojourn_time, horizon - capped[0].sojourn_time);
    let boundary = simulate_lob_event_log_1d(&levels, 0, log[0].sojourn_time, 0x111, 1).unwrap();
    assert_eq!(boundary[0].kind, LobEventKind::SojournOnly);
    let absorbing = [levels[0], l(1., 0., 0.)];
    let censored = simulate_lob_event_log_1d(&absorbing, 0, 100., 0x111, 1).unwrap();
    assert_eq!(censored[0], log[0]);
    assert_eq!(
        censored[1],
        LobQueueEvent {
            queue_size: 1,
            sojourn_time: 100. - log[0].sojourn_time,
            kind: LobEventKind::SojournOnly
        }
    );
}

#[test]
fn stiff_uniformization_binary_squaring_ad_and_tape_budget() {
    // Stiff quote-churn queue (Q_max = 2, lambda = c = 1e5, mu = 1, t = 1): exact P = 1 - e^{-1}.
    let stiff_levels = vec![
        QueueLevelIntensities::new(1e5_f64, 0.0, 0.0),
        QueueLevelIntensities::new(1e5, 1e5, 1.0),
        QueueLevelIntensities::new(1e5, 1e5, 1.0),
    ];
    let stiff = try_fifo_fill_analytics(&stiff_levels, Some(1.0)).unwrap();
    let exact_p = 1.0 - (-1.0_f64).exp();
    for q_own in [1usize, 2] {
        let p = stiff.fill_probability_within_horizon(1, q_own).unwrap();
        assert!(
            (p - exact_p).abs() < 1e-11,
            "stiff k=1 q_own={q_own}: p={p} vs exact={exact_p}"
        );
    }

    // Exact Dual / Dual2 / TapeVar 1st & 2nd AD on the stiff quote-churn queue wrt (mu, t).
    fn eval_stiff_fifo<T: Real>(p: &[T; 2]) -> T {
        let lvls = vec![
            QueueLevelIntensities::new(T::from_f64(1e5), T::zero(), T::zero()),
            QueueLevelIntensities::new(T::from_f64(1e5), T::from_f64(1e5), p[0]),
            QueueLevelIntensities::new(T::from_f64(1e5), T::from_f64(1e5), p[0]),
        ];
        let an = try_fifo_fill_analytics(&lvls, Some(p[1])).unwrap();
        an.fill_probability_within_horizon(1, 2).unwrap()
    }
    assert_ad_full_parity(
        "stiff_fifo_ad",
        [1.0, 1.0],
        eval_stiff_fifo,
        eval_stiff_fifo,
        eval_stiff_fifo,
        eval_stiff_fifo,
        eval_stiff_fifo,
    );
    let (y_d1, y_d2) = common::eval_dual_and_dual2(&[1.0, 1.0], eval_stiff_fifo, eval_stiff_fifo);
    let e_neg1 = (-1.0_f64).exp();
    assert!((y_d1.d[0] - e_neg1).abs() < 1e-10);
    assert!((y_d1.d[1] - e_neg1).abs() < 1e-10);
    assert!((y_d2.d2[0][0] + e_neg1).abs() < 1e-9);
    assert!((y_d2.d2[1][1] + e_neg1).abs() < 1e-9);
    assert!(y_d2.d2[0][1].abs() < 1e-9);

    // Seam smoothness across gamma * t == 20.0 (direct sparse vs binary repeated squaring).
    let seam_lvls = build_size_dependent_levels(
        4,
        ql_ad::Dual2::<1>::from_f64(2.0),
        ql_ad::Dual2::from_f64(1.0),
        ql_ad::Dual2::from_f64(1.2),
    );
    let max_diag = (1..=4)
        .map(|q| {
            let l = &seam_lvls[q];
            let lam = if q < 4 { l.limit_arrival.val } else { 0.0 };
            l.market_order.val + l.cancel.val * ((q - 1) as f64 / q as f64) + lam
        })
        .fold(0.0_f64, f64::max);
    let t_seam = 20.0 / (1.05 * max_diag);
    let p_below = try_fifo_fill_analytics(
        &seam_lvls,
        Some(ql_ad::Dual2::variable(t_seam * (1.0 - 1e-12), 0)),
    )
    .unwrap()
    .fill_probability_within_horizon(2, 4)
    .unwrap();
    let p_above = try_fifo_fill_analytics(
        &seam_lvls,
        Some(ql_ad::Dual2::variable(t_seam * (1.0 + 1e-12), 0)),
    )
    .unwrap()
    .fill_probability_within_horizon(2, 4)
    .unwrap();
    assert!((p_below.val - p_above.val).abs() < 1e-11);
    assert!((p_below.d1[0] - p_above.d1[0]).abs() < 1e-10);
    assert!((p_below.d2[0][0] - p_above.d2[0][0]).abs() < 1e-9);

    // TapeVar op budget at Q_max = 8, gamma * t ~ 21,000 stays strictly below 500k ops.
    let q_budget = 8usize;
    let guard = TapeScope::guard_with_hessian();
    let lam_tv = TapeScope::with_active(|t| t.input(1_000.0));
    let can_tv = TapeScope::with_active(|t| t.input(1_000.0));
    let mo_tv = TapeScope::with_active(|t| t.input(1.0));
    let h_tv = TapeScope::with_active(|t| t.input(10.0));
    let zero_tv = TapeVar::from_f64(0.0);
    let lvls_tv: Vec<_> = (0..=q_budget)
        .map(|q| {
            QueueLevelIntensities::new(
                lam_tv,
                if q == 0 { zero_tv } else { can_tv },
                if q == 0 { zero_tv } else { mo_tv },
            )
        })
        .collect();
    let before = TapeScope::with_active(|t| t.len());
    let an_tv = try_fifo_fill_analytics(&lvls_tv, Some(h_tv)).unwrap();
    let ops_used = TapeScope::with_active(|t| t.len()) - before;
    assert!(
        ops_used < 500_000,
        "Q_max=8 stiff uniformization recorded {ops_used} TapeVar ops (expected < 500,000)"
    );
    let p_k1 = an_tv.fill_probability_within_horizon(1, 5).unwrap();
    assert!((p_k1.val() - (1.0 - (-10.0_f64).exp())).abs() < 1e-10);
    let adj = TapeScope::gradient_from(p_k1);
    let expected_d_mo = 10.0 * (-10.0_f64).exp();
    assert!((adj.gradient(mo_tv) - expected_d_mo).abs() < 1e-9);
    let mut tape = guard.stop().unwrap();
    tape.clear();

    // Large state space (Q_max = 20, N = 210 > 136) uses sparse path & rejects unsafe stiff budget.
    let q_large = 20usize;
    let erlang_large: Vec<_> = (0..=q_large)
        .map(|q| QueueLevelIntensities::new(1.5, 0.0, if q == 0 { 0.0 } else { 2.0 }))
        .collect();
    let large_ok = try_fifo_fill_analytics(&erlang_large, Some(1.5)).unwrap();
    assert!(
        (large_ok.fill_probability_within_horizon(1, 10).unwrap() - (1.0 - (-3.0_f64).exp())).abs()
            < 1e-13
    );
    let stiff_large: Vec<_> = (0..=q_large)
        .map(|q| {
            QueueLevelIntensities::new(
                1e5,
                if q == 0 { 0.0 } else { 1e5 },
                if q == 0 { 0.0 } else { 1.0 },
            )
        })
        .collect();
    assert!(matches!(
        try_fifo_fill_analytics(&stiff_large, Some(1.0)),
        Err(QueueReactiveLobError::InvalidInput(_))
    ));
}

#[test]
fn mle_extreme_sojourns_and_uncapped_tail_pool() {
    // Tiny positive sojourn 1e-310s overflows rate/SE/LL -> rejected with Err(NonFinite).
    let tiny_overflow = [
        LobQueueEvent {
            sojourn_time: 1.0,
            queue_size: 0,
            kind: LobEventKind::LimitArrival,
        },
        LobQueueEvent {
            sojourn_time: 1e-310,
            queue_size: 1,
            kind: LobEventKind::Cancel,
        },
    ];
    assert!(matches!(
        try_calibrate_side_mle(&tiny_overflow, 1, 1),
        Err(QueueReactiveLobError::NonFinite(_))
    ));

    // Exposure 1e-160s: sqrt(cnt)/exposure avoids rate/exp overflow -> finite exact MLE & SE.
    let tiny_representable = [
        LobQueueEvent {
            sojourn_time: 1.0,
            queue_size: 0,
            kind: LobEventKind::LimitArrival,
        },
        LobQueueEvent {
            sojourn_time: 1e-160,
            queue_size: 1,
            kind: LobEventKind::Cancel,
        },
    ];
    let rep_160 = try_calibrate_side_mle(&tiny_representable, 1, 1).unwrap();
    assert!(rep_160.levels[1].cancel.is_finite());
    assert!((rep_160.levels[1].cancel - 1e160).abs() <= 1e-14 * 1e160);
    assert!(rep_160.std_errors[1].cancel.is_finite());
    assert!((rep_160.std_errors[1].cancel - 1e160).abs() <= 1e-14 * 1e160);
    assert!(rep_160.log_likelihood.is_finite());

    // Uncapped log with observed queue_size = 5 > Q_max = 2 disables reflecting-cap exclusion.
    let uncapped_log = [
        LobQueueEvent {
            sojourn_time: 1.0,
            queue_size: 0,
            kind: LobEventKind::LimitArrival,
        },
        LobQueueEvent {
            sojourn_time: 2.0,
            queue_size: 1,
            kind: LobEventKind::LimitArrival,
        },
        LobQueueEvent {
            sojourn_time: 3.0,
            queue_size: 5,
            kind: LobEventKind::Cancel,
        },
    ];
    let uncapped = try_calibrate_side_mle(&uncapped_log, 2, 1).unwrap();
    assert!((uncapped.levels[1].limit_arrival - 0.2).abs() < 1e-15);
    assert!((uncapped.levels[2].limit_arrival - 0.2).abs() < 1e-15);
    assert!((uncapped.levels[1].cancel - 0.2).abs() < 1e-15);
    assert!((uncapped.std_errors[1].limit_arrival - 0.2).abs() < 1e-15);
    assert!(uncapped.log_likelihood.is_finite());
}

#[test]
fn primal_probability_clamping_and_mc_reachability_precheck() {
    // Q_max = 64, lambda = 1e-4, d = 1: probabilities stay strictly in [0, 1].
    let m1_64 = QueueReactiveModelI::symmetric_constant_rates(
        MAX_QUEUE_SIZE_2D,
        QueueLevelIntensities::new(1e-4_f64, 0.4, 0.6),
    )
    .unwrap();
    let mv_64 = try_mid_price_move_analytics_model_i(&m1_64).unwrap();
    for qb in 1..=MAX_QUEUE_SIZE_2D {
        for qa in 1..=MAX_QUEUE_SIZE_2D {
            let u = mv_64.up_move_probability(qb, qa).unwrap();
            let d = mv_64.down_move_probability(qb, qa).unwrap();
            assert!(
                (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&d),
                "Q_max=64 ({qb},{qa}): u={u}, d={d} out of [0, 1]"
            );
        }
    }

    // Q_max = 3, d_b(1) = 0, lambda/d = 2e4, scale = 1e-10: probabilities stay strictly in [0, 1].
    let sc = 1e-10_f64;
    let bid_3 = vec![
        QueueLevelIntensities::new(2e4 * sc, 0.0, 0.0),
        QueueLevelIntensities::new(2e4 * sc, 0.0, 0.0),
        QueueLevelIntensities::new(2e4 * sc, 0.5 * sc, 0.5 * sc),
        QueueLevelIntensities::new(2e4 * sc, 0.5 * sc, 0.5 * sc),
    ];
    let ask_3 = vec![
        QueueLevelIntensities::new(2e4 * sc, 0.0, 0.0),
        QueueLevelIntensities::new(2e4 * sc, 0.5 * sc, 0.5 * sc),
        QueueLevelIntensities::new(2e4 * sc, 0.5 * sc, 0.5 * sc),
        QueueLevelIntensities::new(2e4 * sc, 0.5 * sc, 0.5 * sc),
    ];
    let m1_3 = QueueReactiveModelI::new(bid_3, ask_3).unwrap();
    let mv_3 = try_mid_price_move_analytics_model_i(&m1_3).unwrap();
    assert_eq!(mv_3.up_move_probability(3, 3).unwrap(), 1.0);
    assert_eq!(mv_3.down_move_probability(3, 3).unwrap(), 0.0);

    // Primal clamping preserves unclamped IFT AD lanes at boundary probability = 1.0.
    let d_b1_var = ql_ad::Dual2::<1>::variable(0.0, 0);
    let bid_ad = vec![
        QueueLevelIntensities::new(
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::zero(),
            ql_ad::Dual2::zero(),
        ),
        QueueLevelIntensities::new(ql_ad::Dual2::from_f64(1.0), d_b1_var, ql_ad::Dual2::zero()),
        QueueLevelIntensities::new(
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::from_f64(1.0),
        ),
    ];
    let ask_ad = vec![
        QueueLevelIntensities::new(
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::zero(),
            ql_ad::Dual2::zero(),
        ),
        QueueLevelIntensities::new(
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::from_f64(1.0),
        ),
        QueueLevelIntensities::new(
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::from_f64(1.0),
            ql_ad::Dual2::from_f64(1.0),
        ),
    ];
    let mv_ad =
        try_mid_price_move_analytics_model_i(&QueueReactiveModelI::new(bid_ad, ask_ad).unwrap())
            .unwrap();
    let u11 = mv_ad.up_move_probability(1, 1).unwrap();
    assert_eq!(u11.val, 1.0);
    assert!(
        u11.d1[0] < -0.1,
        "boundary AD lane should stay nonzero: {}",
        u11.d1[0]
    );

    // Non-absorbing Gillespie MC configurations fail fast with Err(SingularGenerator).
    let huge_mc_cfg = QueueReactiveMcConfig {
        num_paths: 10_000,
        seed: 777,
        max_events_per_path: 50_000,
    };
    let no_mo = vec![
        QueueLevelIntensities::new(2.0_f64, 0.0, 0.0),
        QueueLevelIntensities::new(2.0, 1.0, 0.0),
        QueueLevelIntensities::new(2.0, 1.0, 0.0),
    ];
    assert!(matches!(
        simulate_fifo_fill_time_mc(&no_mo, 1, 2, Some(1.0), huge_mc_cfg),
        Err(QueueReactiveLobError::SingularGenerator(_))
    ));

    let no_dep_m1 = QueueReactiveModelI::symmetric_constant_rates(
        3,
        QueueLevelIntensities::new(2.0_f64, 0.0, 0.0),
    )
    .unwrap();
    let no_dep_m2 = QueueReactiveModel2D::from_model_i(&no_dep_m1).unwrap();
    assert!(matches!(
        simulate_queue_reactive_mc(&no_dep_m2, 2, 2, huge_mc_cfg),
        Err(QueueReactiveLobError::SingularGenerator(_))
    ));
    assert!(matches!(
        simulate_fifo_competing_risk_mc(&no_dep_m2, OrderSide::Bid, 1, 2, 2, huge_mc_cfg),
        Err(QueueReactiveLobError::SingularGenerator(_))
    ));
}

#[test]
fn sparse_uniformization_prepass_zero_leak_and_ad_budget() {
    let q_large = 20usize;
    let zero_tv = TapeVar::from_f64(0.0);

    // 1. Stiff Q_max = 20 (m = 210 > 136), (1e5, 1e5, 1.0), horizon = 1.0 (k_full = 10,500 > 4,096):
    // rejects in pure-f64 pre-pass with 0 leaked TapeVar ops under both 1st- and 2nd-order scopes.
    for with_hessian in [false, true] {
        let guard = if with_hessian {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        let lam_tv = TapeScope::with_active(|t| t.input(1e5));
        let can_tv = TapeScope::with_active(|t| t.input(1e5));
        let mo_tv = TapeScope::with_active(|t| t.input(1.0));
        let h_tv = TapeScope::with_active(|t| t.input(1.0));
        let stiff_lvls: Vec<_> = (0..=q_large)
            .map(|q| {
                QueueLevelIntensities::new(
                    lam_tv,
                    if q == 0 { zero_tv } else { can_tv },
                    if q == 0 { zero_tv } else { mo_tv },
                )
            })
            .collect();

        let before = TapeScope::with_active(|t| t.len());
        let res = try_fifo_fill_analytics(&stiff_lvls, Some(h_tv));
        let after = TapeScope::with_active(|t| t.len());
        assert!(matches!(res, Err(QueueReactiveLobError::InvalidInput(_))));
        assert_eq!(
            after,
            before,
            "stiff Q_max=20 (hessian={with_hessian}) leaked {} TapeVar ops",
            after - before
        );

        // Also guard AD budget when k_full <= 4,096 (horizon = 0.2 -> k_full ~ 2,100) before
        // recording any sparse <T: Real> uniformization ops.
        let h_mid = TapeScope::with_active(|t| t.input(0.2));
        let before_mid = TapeScope::with_active(|t| t.len());
        let res_mid = try_fifo_fill_analytics(&stiff_lvls, Some(h_mid));
        let after_mid = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            res_mid,
            Err(QueueReactiveLobError::InvalidInput(_))
        ));
        assert_eq!(
            after_mid,
            before_mid,
            "AD-budget-capped Q_max=20 (hessian={with_hessian}) leaked {} TapeVar ops",
            after_mid - before_mid
        );

        let mut tape = guard.stop().unwrap();
        tape.clear();
    }

    // 2. Fast-absorbing Q_max = 20 (m = 210 > 136) returns Ok(1.0) with 0 leaked uniformization ops.
    for with_hessian in [false, true] {
        let guard = if with_hessian {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        let h_tv = TapeScope::with_active(|t| t.input(100.0));
        let const_lvls: Vec<_> = (0..=q_large)
            .map(|q| {
                QueueLevelIntensities::new(
                    TapeVar::from_f64(1.0),
                    zero_tv,
                    if q == 0 {
                        zero_tv
                    } else {
                        TapeVar::from_f64(2.0)
                    },
                )
            })
            .collect();
        let before_c = TapeScope::with_active(|t| t.len());
        let an_c = try_fifo_fill_analytics(&const_lvls, Some(h_tv)).unwrap();
        let after_c = TapeScope::with_active(|t| t.len());
        assert_eq!(
            after_c,
            before_c,
            "absorbed_all Q_max=20 (const rates, hessian={with_hessian}) leaked {} ops",
            after_c - before_c
        );
        let probs_c = an_c.fill_probabilities_within_horizon.as_ref().unwrap();
        assert!(probs_c.iter().all(|p| p.val() == 1.0));

        // Active levels + absorbed_all horizon: uniformization adds 0 ops beyond horizon=None.
        let lam_a = TapeScope::with_active(|t| t.input(1.0));
        let mo_a = TapeScope::with_active(|t| t.input(2.0));
        let active_lvls: Vec<_> = (0..=q_large)
            .map(|q| {
                QueueLevelIntensities::new(lam_a, zero_tv, if q == 0 { zero_tv } else { mo_a })
            })
            .collect();
        let b0 = TapeScope::with_active(|t| t.len());
        let _ = try_fifo_fill_analytics(&active_lvls, None).unwrap();
        let ops_no_h = TapeScope::with_active(|t| t.len()) - b0;

        let b1 = TapeScope::with_active(|t| t.len());
        let an_a = try_fifo_fill_analytics(&active_lvls, Some(h_tv)).unwrap();
        let ops_with_h = TapeScope::with_active(|t| t.len()) - b1;
        assert_eq!(
            ops_with_h,
            ops_no_h,
            "absorbed_all Q_max=20 (active rates, hessian={with_hessian}) leaked {} ops",
            ops_with_h - ops_no_h
        );
        assert!(
            an_a.fill_probabilities_within_horizon
                .as_ref()
                .unwrap()
                .iter()
                .all(|p| p.val() == 1.0)
        );
        let mut tape = guard.stop().unwrap();
        tape.clear();
    }

    // 3. Moderate multi-step sparse AD on Q_max = 20 (total_gt ~ 28.35 > 20, k_full = 1) matches
    // exact Erlang fill probability `1 - e^{-mu * t}` and its 1st/2nd derivatives.
    let guard = TapeScope::guard_with_hessian();
    let mo_tv = TapeScope::with_active(|t| t.input(0.5));
    let h_tv = TapeScope::with_active(|t| t.input(6.0));
    let erlang_tv: Vec<_> = (0..=q_large)
        .map(|q| {
            QueueLevelIntensities::new(
                TapeVar::from_f64(4.0),
                zero_tv,
                if q == 0 { zero_tv } else { mo_tv },
            )
        })
        .collect();
    let an_sparse = try_fifo_fill_analytics(&erlang_tv, Some(h_tv)).unwrap();
    let p_k1 = an_sparse.fill_probability_within_horizon(1, 10).unwrap();
    let mut tape = guard.stop().unwrap();
    let (v, g, h) = tape.value_grad_and_hessian(&p_k1, &[mo_tv, h_tv]);
    let e_m3 = (-3.0_f64).exp();
    assert!((v - (1.0 - e_m3)).abs() < 1e-13);
    assert!((g[0] - 6.0 * e_m3).abs() < 1e-12 * (6.0 * e_m3));
    assert!((g[1] - 0.5 * e_m3).abs() < 1e-12 * (0.5 * e_m3));
    assert!((h[0][0] + 36.0 * e_m3).abs() < 1e-11 * (36.0 * e_m3));
    assert!((h[1][1] + 0.25 * e_m3).abs() < 1e-11 * (0.25 * e_m3));
    assert!((h[0][1] - (1.0 - 3.0) * e_m3).abs() < 1e-11 * (2.0 * e_m3));
    tape.clear();
}

#[test]
fn coupled_q64_unimodal_reflecting_anchor_convergence() {
    let q_max = MAX_QUEUE_SIZE_2D;
    let side = q_max + 1;

    // Unimodal coupled Q_max = 64 book: ask mean-reverts to qa = 16 (75 vs 1); bid mean-reverts
    // to qb = 16 (75 vs 1) when qa <= 20 and to qb = 52 (112.5 vs 1) when qa > 20. Unweighted
    // marginal averages place qb_mode = 52 (pi <= 1e-60), while alternating coordinate modes
    // locate the unique true mode (16, 16) with pi(16, 16) ~ 0.949.
    let build_coupled = |swap_axes: bool| -> QueueReactiveModel2D<f64> {
        let mut states = Vec::with_capacity(side * side);
        for qb in 0..=q_max {
            for qa in 0..=q_max {
                let (q_indep, q_dep) = if swap_axes { (qb, qa) } else { (qa, qb) };
                let lam_indep = if q_indep < 16 { 75.0 } else { 1.0 };
                let half_dep_indep = if q_indep == 0 {
                    0.0
                } else if q_indep <= 16 {
                    0.5
                } else {
                    37.5
                };
                let (lam_dep, half_dep_dep) = if q_indep <= 20 {
                    (
                        if q_dep < 16 { 75.0 } else { 1.0 },
                        if q_dep == 0 {
                            0.0
                        } else if q_dep <= 16 {
                            0.5
                        } else {
                            37.5
                        },
                    )
                } else {
                    (
                        if q_dep < 52 { 112.5 } else { 1.0 },
                        if q_dep == 0 {
                            0.0
                        } else if q_dep <= 52 {
                            0.5
                        } else {
                            56.25
                        },
                    )
                };
                let (lam_b, hb, lam_a, ha) = if swap_axes {
                    (lam_indep, half_dep_indep, lam_dep, half_dep_dep)
                } else {
                    (lam_dep, half_dep_dep, lam_indep, half_dep_indep)
                };
                states.push(QueueStateIntensities2D::new(lam_b, hb, hb, lam_a, ha, ha));
            }
        }
        QueueReactiveModel2D::new(q_max, states).unwrap()
    };

    for swap_axes in [false, true] {
        let m2d = build_coupled(swap_axes);
        let st = try_stationary_distribution_2d(&m2d, &RegenerationKernel::Reflecting).unwrap();
        assert!((st.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-13);
        assert!(st.probabilities.iter().all(|&p| p >= -1e-14));
        let p_mode = st.probability(16, 16).unwrap();
        assert!(
            (p_mode - 0.9481).abs() < 0.005,
            "swap_axes={swap_axes}: expected pi(16, 16) ~ 0.949, got {p_mode}"
        );

        let mut g_t_row_abs = vec![0.0_f64; side * side];
        for qb in 0..=q_max {
            for qa in 0..=q_max {
                let i = qb * side + qa;
                let s = &m2d.states[i];
                let lb = if qb < q_max { s.bid_limit } else { 0.0 };
                let db = if qb > 0 { s.bid_depletion() } else { 0.0 };
                let la = if qa < q_max { s.ask_limit } else { 0.0 };
                let da = if qa > 0 { s.ask_depletion() } else { 0.0 };
                g_t_row_abs[i] += lb + db + la + da;
                if qb < q_max {
                    g_t_row_abs[(qb + 1) * side + qa] += lb;
                }
                if qb > 0 {
                    g_t_row_abs[(qb - 1) * side + qa] += db;
                }
                if qa < q_max {
                    g_t_row_abs[qb * side + (qa + 1)] += la;
                }
                if qa > 0 {
                    g_t_row_abs[qb * side + (qa - 1)] += da;
                }
            }
        }
        let g_t_inf = g_t_row_abs.into_iter().fold(0.0_f64, f64::max);
        let res = reflecting_2d_kolmogorov_residual(&m2d, &st.probabilities);
        assert!(
            res <= 1e-10 * g_t_inf,
            "swap_axes={swap_axes}: ||G^T pi||_inf = {res} exceeded 1e-10 * {g_t_inf}"
        );
    }
}

#[test]
fn product_form_outward_ad_tiny_rates_and_deep_valley() {
    // 1. try_birth_death_hitting on Q_max = 2 with lam_1 in {1e-9, 1e-17, 1e-200}:
    // exact h0[1] = 1 / (1 + lam_1), d1 = -1/(1+lam_1)^2, d2 = +2/(1+lam_1)^3 across Dual, Dual2, TapeVar.
    for lam_val in [1e-9_f64, 1e-17, 1e-200] {
        let exact_v = 1.0 / (1.0 + lam_val);
        let exact_d1 = -1.0 / (1.0 + lam_val).powi(2);
        let exact_d2 = 2.0 / (1.0 + lam_val).powi(3);

        let d1_lvls = vec![
            QueueLevelIntensities::new(
                ql_ad::Dual::<1>::from_f64(1.0),
                ql_ad::Dual::zero(),
                ql_ad::Dual::zero(),
            ),
            QueueLevelIntensities::new(
                ql_ad::Dual::variable(lam_val, 0),
                ql_ad::Dual::from_f64(0.5),
                ql_ad::Dual::from_f64(0.5),
            ),
            QueueLevelIntensities::new(
                ql_ad::Dual::from_f64(1.0),
                ql_ad::Dual::from_f64(0.5),
                ql_ad::Dual::from_f64(0.5),
            ),
        ];
        let r_d1 = try_birth_death_hitting(&d1_lvls).unwrap();
        assert!((r_d1.hit_zero_before_max_probabilities[1].val - exact_v).abs() < 1e-15);
        assert!((r_d1.hit_zero_before_max_probabilities[1].d[0] - exact_d1).abs() < 1e-14);
        assert!((r_d1.hit_max_before_zero_probabilities[1].d[0] + exact_d1).abs() < 1e-14);

        let d2_lvls = vec![
            QueueLevelIntensities::new(
                ql_ad::Dual2::<1>::from_f64(1.0),
                ql_ad::Dual2::zero(),
                ql_ad::Dual2::zero(),
            ),
            QueueLevelIntensities::new(
                ql_ad::Dual2::variable(lam_val, 0),
                ql_ad::Dual2::from_f64(0.5),
                ql_ad::Dual2::from_f64(0.5),
            ),
            QueueLevelIntensities::new(
                ql_ad::Dual2::from_f64(1.0),
                ql_ad::Dual2::from_f64(0.5),
                ql_ad::Dual2::from_f64(0.5),
            ),
        ];
        let r_d2 = try_birth_death_hitting(&d2_lvls).unwrap();
        let h0_1 = r_d2.hit_zero_before_max_probabilities[1];
        let hq_1 = r_d2.hit_max_before_zero_probabilities[1];
        assert!(h0_1.all_lanes_finite() && hq_1.all_lanes_finite());
        assert!((h0_1.val - exact_v).abs() < 1e-15);
        assert!((h0_1.d1[0] - exact_d1).abs() < 1e-14);
        assert!((h0_1.d2[0][0] - exact_d2).abs() < 1e-13);
        assert!((hq_1.d1[0] + exact_d1).abs() < 1e-14);
        assert!((hq_1.d2[0][0] + exact_d2).abs() < 1e-13);

        let guard = TapeScope::guard_with_hessian();
        let lam_tv = TapeScope::with_active(|t| t.input(lam_val));
        let tv_lvls = vec![
            QueueLevelIntensities::new(TapeVar::from_f64(1.0), TapeVar::zero(), TapeVar::zero()),
            QueueLevelIntensities::new(lam_tv, TapeVar::from_f64(0.5), TapeVar::from_f64(0.5)),
            QueueLevelIntensities::new(
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(0.5),
                TapeVar::from_f64(0.5),
            ),
        ];
        let r_tv = try_birth_death_hitting(&tv_lvls).unwrap();
        let y = r_tv.hit_zero_before_max_probabilities[1];
        let mut tape = guard.stop().unwrap();
        let (v, g, h) = tape.value_grad_and_hessian(&y, &[lam_tv]);
        assert!((v - exact_v).abs() < 1e-15);
        assert!((g[0] - exact_d1).abs() < 1e-14);
        assert!((h[0][0] - exact_d2).abs() < 1e-13);
        tape.clear();
    }

    // 2. try_birth_death_hitting on Q_max = 4 with lam_1 in {1e-9, 1e-17, 1e-200}:
    // exact h0[1] = 7 / (4 * lam_1 + 7), d1 = -28 / (4*lam_1 + 7)^2 (-4/7), d2 = +224 / (4*lam_1 + 7)^3 (+32/49).
    for lam_val in [1e-9_f64, 1e-17, 1e-200] {
        let denom = 4.0 * lam_val + 7.0;
        let exact_v = 7.0 / denom;
        let exact_d1 = -28.0 / denom.powi(2);
        let exact_d2 = 224.0 / denom.powi(3);

        let d2_lvls = vec![
            QueueLevelIntensities::new(
                ql_ad::Dual2::<1>::from_f64(1.0),
                ql_ad::Dual2::zero(),
                ql_ad::Dual2::zero(),
            ),
            QueueLevelIntensities::new(
                ql_ad::Dual2::variable(lam_val, 0),
                ql_ad::Dual2::from_f64(0.5),
                ql_ad::Dual2::from_f64(0.5),
            ),
            QueueLevelIntensities::new(
                ql_ad::Dual2::from_f64(2.0),
                ql_ad::Dual2::from_f64(0.5),
                ql_ad::Dual2::from_f64(0.5),
            ),
            QueueLevelIntensities::new(
                ql_ad::Dual2::from_f64(2.0),
                ql_ad::Dual2::from_f64(0.5),
                ql_ad::Dual2::from_f64(0.5),
            ),
            QueueLevelIntensities::new(
                ql_ad::Dual2::from_f64(2.0),
                ql_ad::Dual2::from_f64(0.5),
                ql_ad::Dual2::from_f64(0.5),
            ),
        ];
        let r_d2 = try_birth_death_hitting(&d2_lvls).unwrap();
        let h0_1 = r_d2.hit_zero_before_max_probabilities[1];
        assert!(h0_1.all_lanes_finite());
        assert!((h0_1.val - exact_v).abs() < 1e-15);
        assert!((h0_1.d1[0] - exact_d1).abs() < 1e-14);
        assert!((h0_1.d2[0][0] - exact_d2).abs() < 1e-13);

        let guard = TapeScope::guard_with_hessian();
        let lam_tv = TapeScope::with_active(|t| t.input(lam_val));
        let tv_lvls = vec![
            QueueLevelIntensities::new(TapeVar::from_f64(1.0), TapeVar::zero(), TapeVar::zero()),
            QueueLevelIntensities::new(lam_tv, TapeVar::from_f64(0.5), TapeVar::from_f64(0.5)),
            QueueLevelIntensities::new(
                TapeVar::from_f64(2.0),
                TapeVar::from_f64(0.5),
                TapeVar::from_f64(0.5),
            ),
            QueueLevelIntensities::new(
                TapeVar::from_f64(2.0),
                TapeVar::from_f64(0.5),
                TapeVar::from_f64(0.5),
            ),
            QueueLevelIntensities::new(
                TapeVar::from_f64(2.0),
                TapeVar::from_f64(0.5),
                TapeVar::from_f64(0.5),
            ),
        ];
        let r_tv = try_birth_death_hitting(&tv_lvls).unwrap();
        let y = r_tv.hit_zero_before_max_probabilities[1];
        let mut tape = guard.stop().unwrap();
        let (v, g, h) = tape.value_grad_and_hessian(&y, &[lam_tv]);
        assert!((v - exact_v).abs() < 1e-15);
        assert!((g[0] - exact_d1).abs() < 1e-14);
        assert!((h[0][0] - exact_d2).abs() < 1e-13);
        tape.clear();
    }

    // 3. try_stationary_distribution_1d on Q_max = 1 with d_1 in {1e-9, 1e-17, 1e-200}:
    // exact pi(1) = 1 / (1 + d_1), d1 = -1/(1+d_1)^2, d2 = +2/(1+d_1)^3 across Dual2 & TapeVar.
    for d_val in [1e-9_f64, 1e-17, 1e-200] {
        let exact_v = 1.0 / (1.0 + d_val);
        let exact_d1 = -1.0 / (1.0 + d_val).powi(2);
        let exact_d2 = 2.0 / (1.0 + d_val).powi(3);

        let d2_lvls = vec![
            QueueLevelIntensities::new(
                ql_ad::Dual2::<1>::from_f64(1.0),
                ql_ad::Dual2::zero(),
                ql_ad::Dual2::zero(),
            ),
            QueueLevelIntensities::new(
                ql_ad::Dual2::from_f64(1.0),
                ql_ad::Dual2::variable(d_val, 0),
                ql_ad::Dual2::zero(),
            ),
        ];
        let st_d2 = try_stationary_distribution_1d(&d2_lvls).unwrap();
        let p1 = st_d2.probabilities[1];
        let p0 = st_d2.probabilities[0];
        assert!(p0.all_lanes_finite() && p1.all_lanes_finite());
        assert!((p1.val - exact_v).abs() < 1e-15);
        assert!((p1.d1[0] - exact_d1).abs() < 1e-14);
        assert!((p1.d2[0][0] - exact_d2).abs() < 1e-13);
        assert!((p0.d1[0] + exact_d1).abs() < 1e-14);
        assert!((p0.d2[0][0] + exact_d2).abs() < 1e-13);

        let guard = TapeScope::guard_with_hessian();
        let d_tv = TapeScope::with_active(|t| t.input(d_val));
        let tv_lvls = vec![
            QueueLevelIntensities::new(TapeVar::from_f64(1.0), TapeVar::zero(), TapeVar::zero()),
            QueueLevelIntensities::new(TapeVar::from_f64(1.0), d_tv, TapeVar::zero()),
        ];
        let st_tv = try_stationary_distribution_1d(&tv_lvls).unwrap();
        let y = st_tv.probabilities[1];
        let mut tape = guard.stop().unwrap();
        let (v, g, h) = tape.value_grad_and_hessian(&y, &[d_tv]);
        assert!((v - exact_v).abs() < 1e-15);
        assert!((g[0] - exact_d1).abs() < 1e-14);
        assert!((h[0][0] - exact_d2).abs() < 1e-13);
        tape.clear();
    }

    // 4. Extreme non-monotone deep-valley 1D stationary book (w = [1, 1e-200, 1e-400, 1e-200, 1])
    // triggers automatic outward log-space fallback and preserves exact symmetry; symmetric
    // extreme-peak hitting book (w = [1e-400, 1e-200, 1, 1e-200, 1e-400]) stays exact in Tier 1.
    let valley_stat = vec![
        QueueLevelIntensities::new(1e-200_f64, 0.0, 0.0),
        QueueLevelIntensities::new(1e-200, 1.0, 0.0),
        QueueLevelIntensities::new(1.0, 1.0, 0.0),
        QueueLevelIntensities::new(1.0, 1e-200, 0.0),
        QueueLevelIntensities::new(1.0, 1e-200, 0.0),
    ];
    let st_v = try_stationary_distribution_1d(&valley_stat).unwrap();
    assert!((st_v.probabilities[0] - 0.5).abs() < 1e-14);
    assert!((st_v.probabilities[4] - 0.5).abs() < 1e-14);

    let peak_hit = vec![
        QueueLevelIntensities::new(1.0_f64, 0.0, 0.0),
        QueueLevelIntensities::new(1e-200, 1.0, 0.0),
        QueueLevelIntensities::new(1e-200, 1.0, 0.0),
        QueueLevelIntensities::new(1.0, 1e-200, 0.0),
        QueueLevelIntensities::new(1.0, 1e-200, 0.0),
        QueueLevelIntensities::new(1.0, 1.0, 0.0),
    ];
    let hit_p = try_birth_death_hitting(&peak_hit).unwrap();
    assert!((hit_p.hit_zero_before_max_probabilities[2] - 1.0).abs() < 1e-14);
    assert!((hit_p.hit_max_before_zero_probabilities[3] - 1.0).abs() < 1e-14);

    // 5. Dense-squaring (m <= 136) absorbed_all also leaks 0 uniformization TapeVar ops.
    let guard_d = TapeScope::guard_with_hessian();
    let h_huge = TapeScope::with_active(|t| t.input(1e8));
    let small_const: Vec<_> = (0..=4)
        .map(|q| {
            QueueLevelIntensities::new(
                TapeVar::from_f64(1.0),
                TapeVar::zero(),
                if q == 0 {
                    TapeVar::zero()
                } else {
                    TapeVar::from_f64(2.0)
                },
            )
        })
        .collect();
    let before_d = TapeScope::with_active(|t| t.len());
    let an_d = try_fifo_fill_analytics(&small_const, Some(h_huge)).unwrap();
    let after_d = TapeScope::with_active(|t| t.len());
    assert_eq!(after_d, before_d);
    assert!(
        an_d.fill_probabilities_within_horizon
            .as_ref()
            .unwrap()
            .iter()
            .all(|p| p.val() == 1.0)
    );
    let mut tape_d = guard_d.stop().unwrap();
    tape_d.clear();
}

#[test]
fn rare_resets_still_identify_the_unique_stationary_class() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    for (eps, unit) in [(0.01, 1.), (1e-20, 1.), (1e-170, 1e170), (1e-170, 1e-170)] {
        let z = D::zero();
        let state =
            |bid, ask| QueueStateIntensities2D::new(z, z, c(bid * unit), z, z, c(ask * unit));
        let mut states = vec![state(1., 1.); 9];
        states[5] = state(4., 0.); // (1,2) only depletes the bid.
        states[7] = state(0., 2.); // (2,1) only depletes the ask.
        let model = QueueReactiveModel2D::new(2, states).unwrap();
        let kernel = |a: D, b: D| RegenerationKernel::ResetOnDepletion {
            on_ask_depletion: vec![z, a, D::one() - a, z],
            on_bid_depletion: vec![z, D::one() - b, b, z],
        };
        let report =
            try_stationary_distribution_2d(&model, &kernel(D::variable(1., 0) * eps, c(2. * eps)))
                .unwrap();
        // Non-self jump rates are 2*x*eps and 8*eps. Thus p(2,1) = 4/(4+x).
        let p = report.probability(2, 1).unwrap();
        assert!((p.val - 0.8).abs() < 2e-14);
        assert!((p.d1[0] + 0.16).abs() < 2e-14);
        assert!((p.d2[0][0] - 0.064).abs() < 2e-14);
        assert!((report.up_move_intensity.unwrap().val / unit - 1.6).abs() < 1e-14);
        assert!((report.down_move_intensity.unwrap().val / unit - 0.8).abs() < 1e-14);
        assert!(matches!(
            try_stationary_distribution_2d(&model, &kernel(z, z)),
            Err(QueueReactiveLobError::SingularGenerator(_))
        ));
    }
}

#[test]
fn nested_hitting_and_fill_times_retain_each_order_of_the_generator() {
    type J = ql_ad::Jet1<ql_ad::Dual2<1>>;
    type Q = ql_ad::Jet1<J>;
    let x = Q::variable(J::variable(ql_ad::Dual2::variable(1., 0)));
    let c = Q::from_f64;
    let z = Q::zero();
    let level = QueueLevelIntensities::new;
    let model = QueueReactiveModelI::constant_rates(2, level(z, z, x), level(z, z, c(1.))).unwrap();
    let r = try_mid_price_move_analytics_model_i(&model).unwrap();
    // Two exponential clocks. The up-move probability and waiting time
    // both equal 1/(1+x) when each side has a single order.
    for y in [
        r.up_move_probability(1, 1).unwrap(),
        r.expected_time_to_move(1, 1).unwrap(),
    ] {
        assert_eq!(y.dv.v.d2[0][0], -0.375);
        assert_eq!(y.dv.dv.d2[0][0], 0.75);
    }

    // The front order can fill only at depth two. At that depth it
    // competes with a cancellation rate of 1e30. The exact mean is
    // 1/2 + (1e30+2)/(2e21 x), even when adjacent times round equal.
    let levels = [
        level(z, z, z),
        level(x * 1e21, z, z),
        level(z, c(2e30), c(2.)),
    ];
    let fifo = try_fifo_fill_analytics(&levels, None).unwrap();
    let time = fifo.expected_fill_time(1, 1).unwrap() / 5e8;
    assert!((time.dv.v.d2[0][0] + 6.).abs() < 1e-12);
    assert!((time.dv.dv.d2[0][0] - 24.).abs() < 1e-12);
}

#[test]
fn event_log_1d_handles_subnormal_races_censored_sojourn_and_clock_stall() {
    // 1. q = 0 subnormal limit_arrival must never underflow q - 1.
    let subnormal_arrival = [
        QueueLevelIntensities::new(2e-308, 0.0, 0.0),
        QueueLevelIntensities::new(0.0, 0.0, 0.0),
    ];
    let mut saw_arrival = false;
    for seed in 0..32_u64 {
        let log = simulate_lob_event_log_1d(&subnormal_arrival, 0, 1e308, seed, 8).unwrap();
        assert_eq!(log.last().unwrap().kind, LobEventKind::SojournOnly);
        for ev in &log[..log.len() - 1] {
            assert_eq!(ev.kind, LobEventKind::LimitArrival);
            assert_eq!(ev.queue_size, 0);
            saw_arrival = true;
        }
    }
    assert!(saw_arrival);

    // 2. r_mo = 0 subnormal levels must never emit spurious MarketOrder events.
    let subnormal_no_mo = [
        QueueLevelIntensities::new(2e-308, 0.0, 0.0),
        QueueLevelIntensities::new(2e-308, 2e-308, 0.0),
        QueueLevelIntensities::new(0.0, 2e-308, 0.0),
    ];
    let mut saw_transition = false;
    for seed in 0..32_u64 {
        let log = simulate_lob_event_log_1d(&subnormal_no_mo, 1, 1e308, seed, 64).unwrap();
        assert_eq!(log.last().unwrap().kind, LobEventKind::SojournOnly);
        for ev in &log[..log.len() - 1] {
            assert_ne!(ev.kind, LobEventKind::MarketOrder);
            saw_transition = true;
        }
    }
    assert!(saw_transition);

    // 3. Tiny subnormal intensity with +inf waiting time censors to exact SojournOnly.
    let tiny = f64::from_bits(1);
    let tiny_levels = [
        QueueLevelIntensities::new(tiny, 0.0, 0.0),
        QueueLevelIntensities::new(0.0, tiny, 0.0),
    ];
    let censored = simulate_lob_event_log_1d(&tiny_levels, 0, 1.0, 42, 10).unwrap();
    assert_eq!(
        censored,
        vec![LobQueueEvent {
            sojourn_time: 1.0,
            queue_size: 0,
            kind: LobEventKind::SojournOnly,
        }]
    );

    // 4. Huge rate after positive elapsed time stalls t + dt == t -> NonFinite
    //    (checked before the max_events transition budget).
    let stall_levels = [
        QueueLevelIntensities::new(1.0, 0.0, 0.0),
        QueueLevelIntensities::new(0.0, 1e308, 0.0),
    ];
    for max_events in [1, 10] {
        assert!(matches!(
            simulate_lob_event_log_1d(&stall_levels, 0, 100.0, 42, max_events),
            Err(QueueReactiveLobError::NonFinite("event-log clock stall"))
        ));
    }
}
