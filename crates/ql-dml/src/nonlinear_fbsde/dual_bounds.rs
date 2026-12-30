//! Out-of-sample diagnostics and SIMD AAD sensitivities for nonlinear and doubly reflected FBSDEs.
//! - [`try_evaluate_fbsde_primal_dual`] uses Fenchel dual controls and a second-order
//!   Brownian martingale control variate.
//! - 8-lane `ArenaTape<F64x8>` (`TapeVar8`) prefix-checkpointed `FrozenPolicyDanskin`
//!   SIMD AAD sensitivities ([`try_compute_fbsde_simd8_sensitivities`]) wrt
//!   $(S_0, \sigma, \Sigma_{\mathrm{corr}}, r_b, r_l, s_{\mathrm{IM}}, \kappa, \lambda_C, \lambda_B)$
//!   and $t = 0$ Malliavin/Itô identity verification.

use super::dbdp_solver::{blend_realized_obstacle_real, sigma_t_mul};
use super::{
    DbdpSolution, FbsdeDriverCurvature, FbsdeDriverSpec, FbsdeObstacleSpec, ForwardSdeSpec,
    NonlinearFbsdeError, NonlinearFbsdeProblem, SimdDriverVars, SliceBasis, SliceBasisKind,
    dot_f64, eval_1d_basis, fbsde_antithetic_pair, fbsde_dim_err, fbsde_invalid,
    fill_philox_normals, is_valid_smoothing_eps, ou_diffusion_scale, smooth_pos_and_d1_simd8,
    step_forward_state_f64,
};
use crate::chebyshev_tensor_train::{ChebyshevTensorTrain, chebyshev_axis_offset};
use ql_ad::{F64x8, SimdTapeScope, TapeVar8};
use ql_math::sample_moments::{AntitheticStats, MonteCarloMoments};
use ql_math::{PhiloxRng, inv_norm_cdf_f64};

fn eval_tt_val_and_grad_simd8(
    tt: &ChebyshevTensorTrain<f64>,
    x: &[TapeVar8],
    grad_u_out: &mut [TapeVar8],
) -> Result<TapeVar8, NonlinearFbsdeError> {
    let d = tt.lower.len();
    if d == 0 || x.len() != d || grad_u_out.len() != d {
        return Err(fbsde_dim_err(d, x.len(), "eval_tt_val_and_grad_simd8"));
    }
    if x.iter().any(|v| !v.all_lanes_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("SIMD8 tensor train input"));
    }
    let n = tt.degree + 1;
    let mut m0: Vec<Vec<TapeVar8>> = Vec::with_capacity(d);
    let mut m1: Vec<Vec<TapeVar8>> = Vec::with_capacity(d);
    for (k, &xk) in x.iter().enumerate() {
        let (r_left, r_right) = (tt.ranks[k], tt.ranks[k + 1]);
        let (a, b) = (tt.lower[k], tt.upper[k]);
        let inv_half = 1.0 / b.midpoint(-a);
        let raw_u = chebyshev_axis_offset(xk, a, b) * inv_half;
        let u_lo = (xk - a).select_ge_zero(raw_u, TapeVar8::from_f64(-1.0));
        let u = (TapeVar8::from_f64(b) - xk).select_ge_zero(u_lo, TapeVar8::one());
        let s1_lo = (xk - a).select_ge_zero(TapeVar8::from_f64(inv_half), TapeVar8::zero());
        let s1 = (TapeVar8::from_f64(b) - xk).select_ge_zero(s1_lo, TapeVar8::zero());

        let mut t_vals = vec![TapeVar8::zero(); n];
        let mut dt_vals = vec![TapeVar8::zero(); n];
        t_vals[0] = TapeVar8::one();
        if n > 1 {
            t_vals[1] = u;
            dt_vals[1] = TapeVar8::one();
            let two_u = u * 2.0;
            for j in 2..n {
                t_vals[j] = two_u * t_vals[j - 1] - t_vals[j - 2];
                dt_vals[j] = t_vals[j - 1] * 2.0 + two_u * dt_vals[j - 1] - dt_vals[j - 2];
            }
        }
        let core = &tt.cores[k];
        let total_ab = r_left * r_right;
        let (mut mk0, mut mk1) = (
            vec![TapeVar8::zero(); total_ab],
            vec![TapeVar8::zero(); total_ab],
        );
        for ab in 0..total_ab {
            let off = ab * n;
            let (mut c0, mut c1) = (TapeVar8::zero(), TapeVar8::zero());
            for j in 0..n {
                let g = core[off + j];
                c0 += t_vals[j] * g;
                c1 += dt_vals[j] * g;
            }
            mk0[ab] = c0;
            mk1[ab] = c1 * s1;
        }
        m0.push(mk0);
        m1.push(mk1);
    }

    let mut left_env: Vec<Vec<TapeVar8>> = Vec::with_capacity(d + 1);
    left_env.push(vec![TapeVar8::one()]);
    for k in 0..d {
        let (r_l, r_r) = (tt.ranks[k], tt.ranks[k + 1]);
        let mut next = vec![TapeVar8::zero(); r_r];
        for (alpha, &lv) in left_env[k].iter().enumerate().take(r_l) {
            let row = alpha * r_r;
            for (beta, out) in next.iter_mut().enumerate().take(r_r) {
                *out += lv * m0[k][row + beta];
            }
        }
        left_env.push(next);
    }
    let value = left_env[d][0];

    let mut right_env: Vec<Vec<TapeVar8>> = vec![Vec::new(); d + 1];
    right_env[d] = vec![TapeVar8::one()];
    for k in (0..d).rev() {
        let (r_l, r_r) = (tt.ranks[k], tt.ranks[k + 1]);
        let mut prev = vec![TapeVar8::zero(); r_l];
        for (alpha, out) in prev.iter_mut().enumerate().take(r_l) {
            let row = alpha * r_r;
            let mut acc = TapeVar8::zero();
            for (beta, &rv) in right_env[k + 1].iter().enumerate().take(r_r) {
                acc += m0[k][row + beta] * rv;
            }
            *out = acc;
        }
        right_env[k] = prev;
    }

    for k in 0..d {
        let (r_l, r_r) = (tt.ranks[k], tt.ranks[k + 1]);
        let mut acc = TapeVar8::zero();
        for (alpha, &lv) in left_env[k].iter().enumerate().take(r_l) {
            let row = alpha * r_r;
            let mut r_dot = TapeVar8::zero();
            for (beta, &rv) in right_env[k + 1].iter().enumerate().take(r_r) {
                r_dot += m1[k][row + beta] * rv;
            }
            acc += lv * r_dot;
        }
        grad_u_out[k] = acc;
    }

    if !value.all_lanes_finite() || grad_u_out.iter().any(|v| !v.all_lanes_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("SIMD8 tensor train output"));
    }
    Ok(value)
}

fn eval_u_and_grad_u_simd8(
    basis: &SliceBasis,
    x: &[TapeVar8],
    theta: &[f64],
    grad_u_out: &mut [TapeVar8],
) -> TapeVar8 {
    let d = basis.dim;
    grad_u_out.fill(TapeVar8::zero());
    match &basis.kind {
        SliceBasisKind::Poly {
            degree,
            multi_indices,
            clip_sigma,
            inv_sqrt_fact,
        } => {
            let (p, dp) = eval_1d_basis!(
                TapeVar8,
                *clip_sigma,
                *degree,
                x,
                basis.mean,
                basis.inv_std,
                inv_sqrt_fact
            );
            let (deg1, mut u) = (degree + 1, TapeVar8::zero());
            for (b, a) in multi_indices.iter().enumerate() {
                let tb = theta[b];
                if tb == 0.0 {
                    continue;
                }
                let mut prod = TapeVar8::from_f64(tb);
                for i in 0..d {
                    prod *= p[i * deg1 + a[i]];
                }
                u += prod;
                for j in 0..d {
                    if a[j] == 0 {
                        continue;
                    }
                    let mut gj = dp[j * deg1 + a[j]] * tb;
                    for i in 0..d {
                        if i != j {
                            gj *= p[i * deg1 + a[i]];
                        }
                    }
                    grad_u_out[j] += gj;
                }
            }
            u
        }
        SliceBasisKind::CosineRff {
            omegas,
            phases,
            scale,
        } => {
            let mut u = TapeVar8::from_f64(theta[0]);
            let mut z = Vec::with_capacity(d);
            for i in 0..d {
                grad_u_out[i] = TapeVar8::from_f64(theta[1 + i] * basis.inv_std[i]);
                let zi = (x[i] - basis.mean[i]) * basis.inv_std[i];
                u += zi * theta[1 + i];
                z.push(zi);
            }
            for (m, w) in omegas.iter().enumerate() {
                let tb = theta[1 + d + m];
                if tb == 0.0 {
                    continue;
                }
                let mut arg = TapeVar8::from_f64(phases[m]);
                for i in 0..d {
                    arg += z[i] * w[i];
                }
                u += arg.cos() * (tb * (*scale));
                let fac = arg.sin() * (-tb * (*scale));
                for i in 0..d {
                    grad_u_out[i] += fac * (w[i] * basis.inv_std[i]);
                }
            }
            u
        }
    }
}

fn solve_lower_triangular_transpose_f64(
    lower: &[Vec<f64>],
    rhs: &[f64],
) -> Result<Vec<f64>, NonlinearFbsdeError> {
    let (n, mut x) = (lower.len(), vec![0.0_f64; lower.len()]);
    for i in (0..n).rev() {
        let s = ((i + 1)..n).fold(rhs[i], |a, j| a - lower[j][i] * x[j]);
        if !lower[i][i].is_finite() || lower[i][i].abs() <= 1e-15 {
            return Err(NonlinearFbsdeError::SingularJacobian(
                "singular lower^T".into(),
            ));
        }
        x[i] = s / lower[i][i];
    }
    Ok(x)
}

fn solve_lower_triangular_ones_simd8(
    lower: &[Vec<TapeVar8>],
) -> Result<Vec<TapeVar8>, NonlinearFbsdeError> {
    let n = lower.len();
    let mut x = vec![TapeVar8::zero(); n];
    for i in 0..n {
        let s = (0..i).fold(TapeVar8::one(), |a, j| a - lower[i][j] * x[j]);
        let diag = lower[i][i];
        if !diag.all_lanes_finite() || diag.val().as_array().iter().any(|v| v.abs() <= 1e-15) {
            return Err(NonlinearFbsdeError::SingularJacobian("SIMD8 lower".into()));
        }
        x[i] = s / diag;
    }
    Ok(x)
}

fn cholesky_lower_simd8(corr: &[Vec<TapeVar8>]) -> Result<Vec<Vec<TapeVar8>>, NonlinearFbsdeError> {
    let n = corr.len();
    if n == 0 {
        return Err(fbsde_dim_err(1, 0, "cholesky_lower_simd8"));
    }
    if let Some(row) = corr.iter().find(|r| r.len() != n) {
        return Err(fbsde_dim_err(n, row.len(), "cholesky_lower_simd8"));
    }
    let mut l = vec![vec![TapeVar8::zero(); n]; n];
    for i in 0..n {
        for j in 0..=i {
            let init = if i == j {
                corr[i][i]
            } else {
                (corr[i][j] + corr[j][i]) * 0.5
            };
            let sum = (0..j).fold(init, |a, k| a - l[i][k] * l[j][k]);
            if i == j {
                if !sum.all_lanes_finite() || sum.val().as_array().iter().any(|&v| v <= 0.0) {
                    return Err(NonlinearFbsdeError::NotPositiveDefinite("SIMD8 corr"));
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok(l)
}

/// Configuration for non-nested out-of-sample primal-dual diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FbsdePrimalDualConfig {
    pub n_eval_paths: usize,
    pub antithetic: bool,
    pub seed: u64,
    pub payoff_smoothing_eps: f64,
}

impl Default for FbsdePrimalDualConfig {
    fn default() -> Self {
        Self {
            n_eval_paths: 4096,
            antithetic: true,
            seed: 2026,
            payoff_smoothing_eps: 0.0,
        }
    }
}

/// Primal-dual diagnostics from [`try_evaluate_fbsde_primal_dual`].
///
/// The legacy bound names indicate the intended direction of each estimate.
/// Neither estimate guarantees coverage. The standard errors include a first-order
/// estimate for dispersion corrections and exclude time discretization and policy error.
#[derive(Clone, Debug, PartialEq)]
pub struct FbsdePrimalDualReport {
    /// Value of the supplied fitted policy, unchanged under market bumps.
    pub y0_dbdp: f64,
    /// Lower-side simulation estimate. It can exceed the target value.
    pub y0_lower_bound: f64,
    pub lower_bound_std_err: f64,
    /// Upper-side simulation estimate. It can fall below the target value.
    pub y0_upper_bound: f64,
    pub upper_bound_std_err: f64,
    /// Upper estimate minus lower estimate. This spread can be negative.
    pub duality_gap: f64,
    pub relative_gap: f64,
    pub mean_stopping_time: f64,
    pub mean_cancel_time: Option<f64>,
    pub curvature: FbsdeDriverCurvature,
}

#[allow(clippy::too_many_arguments)]
fn step_forward_girsanov_f64(
    sde: &ForwardSdeSpec,
    sigma0: &[Vec<f64>],
    dt: f64,
    s_c: &[f64],
    x_c: &[f64],
    dw_g: &[f64],
    gamma_k: &[f64],
    anc: &[f64],
    s_n: &mut [f64],
    x_n: &mut [f64],
) -> Result<(), NonlinearFbsdeError> {
    let dw_orig: Vec<f64> = dw_g
        .iter()
        .zip(gamma_k)
        .map(|(&w, &g)| w - g * dt)
        .collect();
    step_forward_state_f64(sde, sigma0, dt, s_c, x_c, &dw_orig, anc, s_n, x_n)
}

#[inline]
pub(super) fn disc_step_factor(beta: f64, dt: f64) -> Result<f64, NonlinearFbsdeError> {
    let denom = 1.0 + beta * dt;
    if !denom.is_finite() || denom <= 1e-12 {
        return Err(NonlinearFbsdeError::ConvergenceFailure(
            "nonpositive or singular implicit discount denominator".into(),
        ));
    }
    Ok(1.0 / denom)
}

fn quadratic_martingale_and_frob(hw: &[Vec<f64>], dw: &[f64], dt: f64) -> (f64, f64) {
    let (mut quad, mut tr, mut frob_sq) = (0.0, 0.0, 0.0);
    for a in 0..dw.len() {
        tr += hw[a][a];
        for b in 0..dw.len() {
            let hab = hw[a][b];
            quad += dw[a] * hab * dw[b];
            frob_sq += hab * hab;
        }
    }
    (0.5 * (quad - tr * dt), frob_sq.sqrt())
}

#[allow(clippy::type_complexity)]
fn eval_dual_step_node(
    problem: &NonlinearFbsdeProblem,
    sol: &DbdpSolution,
    k: usize,
    s_curr: &[f64],
    x_curr: &[f64],
    eps: f64,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>, Option<f64>, Option<f64>), NonlinearFbsdeError> {
    if k < sol.n_steps {
        let (u, z, hw) = sol.eval_slice_u_z_hess_brownian(k, x_curr)?;
        let (lo, hi) = problem.obstacle.eval_bounds_f64(k, s_curr, eps)?;
        Ok((u, z, hw, lo, hi))
    } else {
        let xi = problem.terminal_payoff.eval_f64(s_curr, eps);
        if !xi.is_finite() {
            return Err(NonlinearFbsdeError::NonFinite("dual terminal payoff"));
        }
        Ok((xi, vec![0.0; sol.dim], Vec::new(), Some(xi), Some(xi)))
    }
}

fn update_hits(
    k: usize,
    n_steps: usize,
    flags: (bool, bool),
    u_h: f64,
    bounds: (Option<f64>, Option<f64>),
    tau_h: &mut Option<usize>,
    sig_h: &mut Option<usize>,
) {
    let ((is_dbl, itm_only), (lo, hi)) = (flags, bounds);
    let use_itm = itm_only && k > 0;
    if tau_h.is_none() && (k == n_steps || lo.is_some_and(|l| (!use_itm || l > 0.0) && l >= u_h)) {
        *tau_h = Some(k);
    }
    if is_dbl && sig_h.is_none() && (k == n_steps || hi.is_some_and(|h| u_h >= h)) {
        *sig_h = Some(k);
    }
}

fn eval_girsanov_fenchel_bound(
    problem: &NonlinearFbsdeProblem,
    sol: &DbdpSolution,
    cfg: &FbsdePrimalDualConfig,
    is_upper_concave: bool,
    seed_salt: u64,
) -> Result<(f64, f64, f64, Option<f64>), NonlinearFbsdeError> {
    let (d, n_steps, n_p) = (sol.dim, sol.n_steps, cfg.n_eval_paths);
    let (dt, is_dbl) = (
        problem.maturity / (n_steps as f64),
        matches!(problem.obstacle, FbsdeObstacleSpec::DoublyReflected { .. }),
    );
    let itm_only = problem.use_itm_only_exercise(cfg.payoff_smoothing_eps);
    let (sqrt_dt, rng) = (dt.sqrt(), PhiloxRng::new(cfg.seed ^ seed_salt));
    let (mut zb, mut dw_g, mut sc, mut xc, mut sn, mut xn) = (
        vec![0.0; d],
        vec![0.0; d],
        vec![0.0; d],
        vec![0.0; d],
        vec![0.0; d],
        vec![0.0; d],
    );
    let (mut stats, mut stop_s, mut can_s) = (AntitheticStats::new(cfg.antithetic), 0.0, 0.0);

    for p in 0..n_p {
        let (bp, sgn) = fbsde_antithetic_pair(p, cfg.antithetic);
        sc.copy_from_slice(problem.forward_sde.initial_state());
        problem
            .forward_sde
            .state_to_coords_f64(&sc, &sol.anchor, &mut xc);
        let (mut g_disc, mut conj, mut mart) = (1.0, 0.0, 0.0);
        let mut best = if is_upper_concave {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        let (mut tau_h, mut sig_h) = (None, None);

        for k in 0..=n_steps {
            let (u_h, z_h, hw, lo, hi) =
                eval_dual_step_node(problem, sol, k, &sc, &xc, cfg.payoff_smoothing_eps)?;
            update_hits(
                k,
                n_steps,
                (is_dbl, itm_only),
                u_h,
                (lo, hi),
                &mut tau_h,
                &mut sig_h,
            );

            if is_upper_concave {
                if sig_h == Some(k) {
                    let pay = if k == n_steps {
                        lo.unwrap_or(u_h)
                    } else {
                        hi.unwrap_or(u_h)
                    };
                    best = best.max(g_disc * pay + conj - mart);
                    break;
                }
                if let Some(l) = lo {
                    best = best.max(g_disc * l + conj - mart);
                }
                if k == n_steps {
                    break;
                }
            } else {
                if tau_h == Some(k) {
                    let cand = g_disc * lo.unwrap_or(u_h) - conj - mart;
                    best = if is_dbl { best.min(cand) } else { cand };
                    break;
                }
                if is_dbl && let Some(h) = hi {
                    best = best.min(g_disc * h - conj - mart);
                }
                if k == n_steps {
                    break;
                }
            }

            let dual = problem
                .driver
                .fenchel_dual_point(u_h, &z_h, &sol.inv_sigma0_ones);
            fill_philox_normals(&rng, bp, k, sgn, &mut zb)?;
            for j in 0..d {
                dw_g[j] = zb[j] * sqrt_dt;
            }
            let g_next = g_disc * disc_step_factor(dual.beta, dt)?;
            let (dn_g, _) = quadratic_martingale_and_frob(&hw, &dw_g, dt);
            conj += g_next * dual.conjugate_value * dt;
            mart += g_next * (dot_f64(&z_h, &dw_g) + dn_g);
            g_disc = g_next;
            step_forward_girsanov_f64(
                &problem.forward_sde,
                &sol.sigma0,
                dt,
                &sc,
                &xc,
                &dw_g,
                &dual.gamma,
                &sol.anchor,
                &mut sn,
                &mut xn,
            )?;
            sc.copy_from_slice(&sn);
            xc.copy_from_slice(&xn);
        }
        stats
            .push(best)
            .map_err(|_| NonlinearFbsdeError::NonFinite("Fenchel-Girsanov bound"))?;
        stop_s += sol.times[tau_h.unwrap_or(n_steps)];
        if is_dbl {
            can_s += sol.times[sig_h.unwrap_or(n_steps)];
        }
    }
    let (mean, se) = stats
        .finish()
        .map_err(|_| NonlinearFbsdeError::NonFinite("Fenchel-Girsanov stats"))?;
    let n = n_p as f64;
    Ok((mean, se, stop_s / n, is_dbl.then(|| can_s / n)))
}

fn eval_forward_portfolio_bound(
    problem: &NonlinearFbsdeProblem,
    sol: &DbdpSolution,
    cfg: &FbsdePrimalDualConfig,
    is_upper: bool,
    girsanov_z: bool,
    seed_salt: u64,
) -> Result<(f64, f64, f64, Option<f64>), NonlinearFbsdeError> {
    let (mut eff_sde, mut eff_drv) = (problem.forward_sde.clone(), problem.driver);
    if !girsanov_z
        && let FbsdeDriverSpec::Bergman {
            lending_rate: rl,
            borrowing_rate: rb,
            ref_rate,
            ..
        } = problem.driver
    {
        let r_mid = 0.5 * (rl + rb);
        if let Some(sh) = problem
            .forward_sde
            .with_uniform_gbm_drift_if_matching(ref_rate, r_mid)
        {
            eff_sde = sh;
            eff_drv = problem.driver.with_bergman_ref_rate(r_mid);
        }
    }
    let meta = eff_drv.dual_bounds_meta(&sol.inv_sigma0_ones);
    let lz = if girsanov_z {
        0.0
    } else {
        meta.l_z
            .ok_or_else(|| fbsde_invalid("requires Lipschitz-in-Z driver"))?
    };
    let cs = (lz * lz * problem.maturity).exp_m1().max(0.0).sqrt();
    let (d, n_steps, n_p) = (sol.dim, sol.n_steps, cfg.n_eval_paths);
    let (dt, is_dbl) = (
        problem.maturity / (n_steps as f64),
        matches!(problem.obstacle, FbsdeObstacleSpec::DoublyReflected { .. }),
    );
    let itm_only = problem.use_itm_only_exercise(cfg.payoff_smoothing_eps);
    let (sqrt_dt, rng) = (dt.sqrt(), PhiloxRng::new(cfg.seed ^ seed_salt));
    // The hedge accrues by the implicit Euler denominator at each step.
    let step_max = disc_step_factor(meta.beta_min, dt)?;
    let step_min = disc_step_factor(meta.beta_max, dt)?;
    // With a single funding slope the initial mark accrues exactly at
    // the discount denominator. Cancel it before computing path differences.
    let initial_mark = if meta.beta_min == meta.beta_max {
        0.
    } else {
        sol.y0
    };
    let (mut zb, mut dw_k, mut df_dz) = (vec![0.0; d], vec![0.0; d], vec![0.0; d]);
    let (mut sc, mut xc, mut sn, mut xn) = (vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d]);
    let (mut stats, mut raw_moments, mut stop_s, mut can_s) = (
        AntitheticStats::new(cfg.antithetic),
        MonteCarloMoments::default(),
        0.0,
        0.0,
    );
    let mut residuals = Vec::new();
    if cs != 0. {
        residuals
            .try_reserve_exact(n_p)
            .map_err(|_| fbsde_invalid("too many portfolio residuals"))?;
    }

    for p in 0..n_p {
        let (bp, sgn) = fbsde_antithetic_pair(p, cfg.antithetic);
        sc.copy_from_slice(eff_sde.initial_state());
        eff_sde.state_to_coords_f64(&sc, &sol.anchor, &mut xc);
        let (mut y_port, mut r_path) = (
            initial_mark,
            if is_upper {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
        );
        let (mut tau_h, mut sig_h) = (None, None);

        let (mut d_max, mut d_min) = (1.0, 1.0);
        for k in 0..=n_steps {
            let (u_h, z_h, hw, lo, hi) =
                eval_dual_step_node(problem, sol, k, &sc, &xc, cfg.payoff_smoothing_eps)?;
            update_hits(
                k,
                n_steps,
                (is_dbl, itm_only),
                u_h,
                (lo, hi),
                &mut tau_h,
                &mut sig_h,
            );

            let score = |diff: f64| {
                if is_upper {
                    d_max * diff.max(0.0) - d_min * (-diff).max(0.0)
                } else {
                    d_min * diff.max(0.0) - d_max * (-diff).max(0.0)
                }
            };
            if is_upper {
                if sig_h == Some(k) {
                    r_path = r_path.max(score(
                        (if k == n_steps {
                            lo.unwrap_or(u_h)
                        } else {
                            hi.unwrap_or(u_h)
                        }) - y_port,
                    ));
                    break;
                }
                if let Some(l) = lo {
                    r_path = r_path.max(score(l - y_port));
                }
                if k == n_steps {
                    break;
                }
            } else {
                if tau_h == Some(k) {
                    let rk = score(lo.unwrap_or(u_h) - y_port);
                    r_path = if is_dbl { r_path.min(rk) } else { rk };
                    break;
                }
                if is_dbl && let Some(h) = hi {
                    r_path = r_path.min(score(h - y_port));
                }
                if k == n_steps {
                    break;
                }
            }

            d_max *= step_max;
            d_min *= step_min;
            let (fv, _) =
                eff_drv.eval_val_and_grad_f64(y_port, &z_h, &sol.inv_sigma0_ones, &mut df_dz);
            fill_philox_normals(&rng, bp, k, sgn, &mut zb)?;
            for j in 0..d {
                dw_k[j] = zb[j] * sqrt_dt;
            }
            if girsanov_z {
                let dual = eff_drv.fenchel_dual_point(u_h, &z_h, &sol.inv_sigma0_ones);
                let z_dw: f64 = z_h
                    .iter()
                    .zip(&dw_k)
                    .zip(&dual.gamma)
                    .map(|((&z, &w), &g)| z * (w - g * dt))
                    .sum();
                let (dn_g, _) = quadratic_martingale_and_frob(&hw, &dw_k, dt);
                y_port = y_port - fv * dt + z_dw + dn_g;
                step_forward_girsanov_f64(
                    &eff_sde,
                    &sol.sigma0,
                    dt,
                    &sc,
                    &xc,
                    &dw_k,
                    &dual.gamma,
                    &sol.anchor,
                    &mut sn,
                    &mut xn,
                )?;
            } else {
                let (dn_k, frob_h) = quadratic_martingale_and_frob(&hw, &dw_k, dt);
                let c_cert = 0.5 * frob_h * lz * lz * dt * dt;
                y_port = y_port - fv * dt
                    + dot_f64(&z_h, &dw_k)
                    + dn_k
                    + if is_upper { -c_cert } else { c_cert };
                step_forward_state_f64(
                    &eff_sde,
                    &sol.sigma0,
                    dt,
                    &sc,
                    &xc,
                    &dw_k,
                    &sol.anchor,
                    &mut sn,
                    &mut xn,
                )?;
            }
            sc.copy_from_slice(&sn);
            xc.copy_from_slice(&xn);
        }
        stats
            .push(r_path)
            .map_err(|_| NonlinearFbsdeError::NonFinite("forward portfolio bound"))?;
        if cs != 0. {
            residuals.push(r_path);
            raw_moments
                .push(r_path)
                .map_err(|_| NonlinearFbsdeError::NonFinite("forward portfolio bound"))?;
        }
        stop_s += sol.times[tau_h.unwrap_or(n_steps)];
        if is_dbl {
            can_s += sol.times[sig_h.unwrap_or(n_steps)];
        }
    }
    let (mean_r, se_r) = stats
        .finish()
        .map_err(|_| NonlinearFbsdeError::NonFinite("forward portfolio stats"))?;
    let n = n_p as f64;
    let mut bound = initial_mark + mean_r;
    let mut bound_se = se_r;
    if cs != 0. {
        let (_, raw_se) = raw_moments
            .estimate()
            .map_err(|_| NonlinearFbsdeError::NonFinite("forward portfolio sample std"))?;
        let sd = raw_se * n.sqrt();
        let coefficient = if is_upper { cs } else { -cs };
        bound += coefficient * sd;
        if sd > 0. {
            // Delta method for mean + coefficient * sample SD. Keep each
            // independent pair together, including covariance of the terms.
            let weight = 0.5 * coefficient * (n / (n - 1.));
            let mut influence = AntitheticStats::new(cfg.antithetic);
            for value in residuals {
                let r = value - mean_r;
                influence
                    .push(r * (1. + weight * (r / sd)))
                    .map_err(|_| NonlinearFbsdeError::NonFinite("forward portfolio influence"))?;
            }
            bound_se = influence
                .finish()
                .map_err(|_| NonlinearFbsdeError::NonFinite("forward portfolio influence"))?
                .1;
        }
    }
    if !bound.is_finite() || !bound_se.is_finite() {
        return Err(NonlinearFbsdeError::NonFinite("forward portfolio bound"));
    }
    Ok((bound, bound_se, stop_s / n, is_dbl.then(|| can_s / n)))
}

/// Evaluate a fitted policy on fresh paths using dual controls and a forward hedge.
///
/// The Girsanov simulation shifts the diffusion drift and discounts by
/// $1/(1+\beta\Delta t)$. This mixes continuous-time drift control with an
/// Euler discount. At finite step size both estimates can lie on the same side
/// of either the Euler value or the continuous-time value, even with unlimited paths.
/// Check sensitivity to the time grid separately from sampling error.
///
/// The discrete comparison in [Bender, Schweizer and Zhuo, §2](https://arxiv.org/pdf/1310.3694)
/// requires bounded increment weights satisfying equation (2). The untruncated
/// Gaussian increments here do not meet that condition in general.
pub fn try_evaluate_fbsde_primal_dual(
    problem: &NonlinearFbsdeProblem,
    solution: &DbdpSolution,
    config: &FbsdePrimalDualConfig,
) -> Result<FbsdePrimalDualReport, NonlinearFbsdeError> {
    let (_, sigma0, inv_w) = problem.validate()?;
    solution.validate_for_problem(problem)?;
    if config.n_eval_paths < 8 || !is_valid_smoothing_eps(config.payoff_smoothing_eps) {
        return Err(fbsde_invalid("invalid FbsdePrimalDualConfig"));
    }
    // Keep the fitted state policy under market bumps. Brownian exposures
    // and the forward dynamics both use the requested diffusion.
    let mut policy = std::borrow::Cow::Borrowed(solution);
    if solution.sigma0 != sigma0 || solution.inv_sigma0_ones != inv_w {
        let grad = solve_lower_triangular_transpose_f64(&solution.sigma0, &solution.z0)?;
        let bumped = policy.to_mut();
        bumped.z0 = sigma_t_mul(&sigma0, &grad);
        bumped.sigma0 = sigma0;
        bumped.inv_sigma0_ones = inv_w;
    }
    let solution = policy.as_ref();
    let meta = problem.driver.dual_bounds_meta(&solution.inv_sigma0_ones);
    let (s1, s2) = (0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
    let ((lo, lo_se, stop_lo, cancel_lo), (up, up_se, _, _)) = match meta.curvature {
        FbsdeDriverCurvature::Concave => (
            eval_forward_portfolio_bound(problem, solution, config, false, false, s2)?,
            eval_girsanov_fenchel_bound(problem, solution, config, true, s1)?,
        ),
        FbsdeDriverCurvature::Convex => (
            eval_girsanov_fenchel_bound(problem, solution, config, false, s1)?,
            eval_forward_portfolio_bound(problem, solution, config, true, false, s2)?,
        ),
        FbsdeDriverCurvature::MixedConvexYConcaveZ => (
            eval_forward_portfolio_bound(problem, solution, config, false, false, s2)?,
            eval_forward_portfolio_bound(problem, solution, config, true, true, s1)?,
        ),
        FbsdeDriverCurvature::MixedConcaveYConvexZ => (
            eval_forward_portfolio_bound(problem, solution, config, false, true, s1)?,
            eval_forward_portfolio_bound(problem, solution, config, true, false, s2)?,
        ),
    };
    let duality_gap = up - lo;
    if !duality_gap.is_finite() || !stop_lo.is_finite() || cancel_lo.is_some_and(|t| !t.is_finite())
    {
        return Err(NonlinearFbsdeError::NonFinite("primal-dual report"));
    }
    Ok(FbsdePrimalDualReport {
        y0_dbdp: solution.y0,
        y0_lower_bound: lo,
        lower_bound_std_err: lo_se,
        y0_upper_bound: up,
        upper_bound_std_err: up_se,
        duality_gap,
        relative_gap: duality_gap / (1.0 + solution.y0.abs()),
        mean_stopping_time: stop_lo,
        mean_cancel_time: cancel_lo,
        curvature: meta.curvature,
    })
}

/// Compatibility name for [`try_evaluate_fbsde_primal_dual`]. The estimates carry no coverage guarantee.
#[doc(inline)]
pub use try_evaluate_fbsde_primal_dual as try_certify_fbsde_primal_dual;

/// Configuration for 8-lane `TapeVar8` prefix-checkpointed `FrozenPolicyDanskin` AAD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FbsdeSimd8Config {
    pub n_eval_paths: usize,
    pub antithetic: bool,
    pub seed: u64,
    pub payoff_smoothing_eps: f64,
    /// `0.0` = crisp branchless `FrozenPolicyDanskin` stopping; `> 0.0` = smooth obstacle blend.
    pub obstacle_smoothing_eps: f64,
    pub implicit_euler_iters: usize,
}

impl Default for FbsdeSimd8Config {
    fn default() -> Self {
        Self {
            n_eval_paths: 4096,
            antithetic: true,
            seed: 9001,
            payoff_smoothing_eps: 0.0,
            obstacle_smoothing_eps: 0.0,
            implicit_euler_iters: 4,
        }
    }
}

impl FbsdeSimd8Config {
    fn validate(&self) -> Result<(), NonlinearFbsdeError> {
        if self.n_eval_paths < 2
            || self.implicit_euler_iters == 0
            || !is_valid_smoothing_eps(self.payoff_smoothing_eps)
            || !is_valid_smoothing_eps(self.obstacle_smoothing_eps)
        {
            return Err(fbsde_invalid("invalid FbsdeSimd8Config"));
        }
        Ok(())
    }
}

/// 8-lane SIMD AAD sensitivity report wrt $(S_0, \sigma, \Sigma_{\mathrm{corr}}, r_b, r_l, s_{\mathrm{IM}}, \kappa, \lambda_C, \lambda_B)$
/// plus $t = 0$ Malliavin/Itô identity verification.
#[derive(Clone, Debug, PartialEq)]
pub struct FbsdeSimd8SensitivityReport {
    pub eval_y0: f64,
    pub eval_std_err: f64,
    pub d_spots: Vec<f64>,
    pub d_vols: Vec<f64>,
    pub d_corr: Vec<Vec<f64>>,
    pub d_r_l: f64,
    pub d_r_b: f64,
    pub d_s_im: f64,
    pub d_kappa: f64,
    pub d_lambda_c: f64,
    pub d_lambda_b: f64,
    pub d_s_f_pos: f64,
    pub d_s_f_neg: f64,
    pub d_gamma: f64,
    pub z0_from_malliavin_ito: Vec<f64>,
    pub malliavin_ito_z0_l2_diff: f64,
}

struct FrozenPolicySetup {
    d: usize,
    sigma0: Vec<Vec<f64>>,
    inv_w: Vec<f64>,
    n_steps: usize,
    dt: f64,
    sqrt_dt: f64,
    itm_only: bool,
    g0: Vec<f64>,
}

impl FrozenPolicySetup {
    fn prepare(
        problem: &NonlinearFbsdeProblem,
        policy: &DbdpSolution,
        config: &FbsdeSimd8Config,
    ) -> Result<Self, NonlinearFbsdeError> {
        let (_, sigma0, inv_w) = problem.validate()?;
        config.validate()?;
        policy.validate_for_problem(problem)?;
        let d = problem.forward_sde.dim();
        let n_steps = problem.n_steps;
        let dt = problem.maturity / (n_steps as f64);
        let g0 = solve_lower_triangular_transpose_f64(&policy.sigma0, &policy.z0)?;
        Ok(Self {
            d,
            sigma0,
            inv_w,
            n_steps,
            dt,
            sqrt_dt: dt.sqrt(),
            itm_only: problem.use_itm_only_exercise(config.payoff_smoothing_eps),
            g0,
        })
    }
}

#[inline]
fn implicit_euler_step_f64(
    driver: &FbsdeDriverSpec<f64>,
    rhs: f64,
    z_k: &[f64],
    inv_w: &[f64],
    dt: f64,
    iters: usize,
    df_dz: &mut [f64],
) -> Result<f64, NonlinearFbsdeError> {
    let mut u = rhs;
    for _ in 0..iters {
        let (fv, df_dy) = driver.eval_val_and_grad_f64(u, z_k, inv_w, df_dz);
        let denom = 1.0 - df_dy * dt;
        if !fv.is_finite() || !denom.is_finite() || denom <= 1e-12 {
            return Err(NonlinearFbsdeError::ConvergenceFailure(
                "frozen-policy implicit Euler pole or non-finite iterate".into(),
            ));
        }
        u -= (u - fv * dt - rhs) / denom;
        if !u.is_finite() {
            return Err(NonlinearFbsdeError::NonFinite(
                "frozen-policy implicit Euler iterate",
            ));
        }
    }
    Ok(u)
}

#[inline]
fn implicit_euler_step_simd8(
    driver_v: &SimdDriverVars,
    rhs: TapeVar8,
    z_k: &[TapeVar8],
    inv_w_v: &[TapeVar8],
    dt: f64,
    iters: usize,
) -> Result<TapeVar8, NonlinearFbsdeError> {
    let mut u = rhs;
    for _ in 0..iters {
        let (fv, df_dy) = driver_v.eval_val_and_dy_simd8(u, z_k, inv_w_v);
        let denom = TapeVar8::one() - df_dy * dt;
        if !fv.all_lanes_finite()
            || !denom.all_lanes_finite()
            || denom.to_array().iter().any(|&v| v <= 1e-12)
        {
            return Err(NonlinearFbsdeError::ConvergenceFailure(
                "SIMD8 implicit Euler pole or non-finite iterate".into(),
            ));
        }
        u = u - (u - fv * dt - rhs) / denom;
        if !u.all_lanes_finite() {
            return Err(NonlinearFbsdeError::NonFinite(
                "SIMD8 implicit Euler iterate",
            ));
        }
    }
    Ok(u)
}

#[allow(clippy::too_many_arguments)]
fn eval_policy_slice_simd8(
    k: usize,
    policy: &DbdpSolution,
    z0_v: &[TapeVar8],
    co_k: &[TapeVar8],
    sigma0_v: &[Vec<TapeVar8>],
    gu_buf: &mut [TapeVar8],
    z_out: &mut [TapeVar8],
) -> Result<TapeVar8, NonlinearFbsdeError> {
    if k == 0 {
        z_out.copy_from_slice(z0_v);
        return Ok(TapeVar8::from_f64(policy.continuation_y0));
    }
    let sl = &policy.slices[k - 1];
    let u_k = if let Some(tt) = &sl.tensor_train {
        eval_tt_val_and_grad_simd8(tt, co_k, gu_buf)?
    } else {
        eval_u_and_grad_u_simd8(&sl.basis, co_k, &sl.theta, gu_buf)
    };
    let d = sigma0_v.len();
    for j in 0..d {
        let mut acc = TapeVar8::zero();
        for i in j..d {
            acc += sigma0_v[i][j] * gu_buf[i];
        }
        z_out[j] = acc;
    }
    Ok(u_k)
}

#[allow(clippy::too_many_arguments)]
fn fill_crisp_obstacle_masks_simd8(
    obstacle: &FbsdeObstacleSpec,
    k: usize,
    st_k: &[TapeVar8],
    u_k: TapeVar8,
    active_lanes: usize,
    use_itm: bool,
    payoff_smoothing_eps: f64,
    obstacle_smoothing_eps: f64,
    ex_mask: &mut [f64; 8],
    can_mask: &mut [f64; 8],
) -> Result<(), NonlinearFbsdeError> {
    *ex_mask = [-1.0; 8];
    *can_mask = [-1.0; 8];
    if !obstacle.can_exercise(k) && !obstacle.can_cancel(k) {
        return Ok(());
    }
    let d = st_k.len();
    let ua = u_k.to_array();
    let mut sl_state = vec![0.0_f64; d];
    for lane in 0..active_lanes {
        for i in 0..d {
            sl_state[i] = st_k[i].to_array()[lane];
        }
        let (lo, hi) = obstacle.eval_bounds_f64(k, &sl_state, payoff_smoothing_eps)?;
        if obstacle_smoothing_eps == 0.0 {
            ex_mask[lane] = match lo {
                Some(l) if (!use_itm || l > 0.0) && l >= ua[lane] => 1.0,
                _ => -1.0,
            };
            can_mask[lane] = if hi.is_some_and(|h| ua[lane] >= h) {
                1.0
            } else {
                -1.0
            };
        }
    }
    if obstacle_smoothing_eps == 0.0 {
        let last = active_lanes - 1;
        for lane in active_lanes..8 {
            ex_mask[lane] = ex_mask[last];
            can_mask[lane] = can_mask[last];
        }
    }
    Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn blend_obstacle_simd8(
    obstacle: &FbsdeObstacleSpec,
    k: usize,
    u: TapeVar8,
    u_h: TapeVar8,
    st_k: &[TapeVar8],
    payoff_eps: f64,
    obstacle_eps: f64,
    ex_mask: [f64; 8],
    can_mask: [f64; 8],
) -> TapeVar8 {
    let lo_v = obstacle
        .active_lower(k)
        .map(|p| p.eval_simd8(st_k, payoff_eps));
    let hi_v = obstacle
        .active_upper(k)
        .map(|p| p.eval_simd8(st_k, payoff_eps));
    if obstacle_eps > 0.0 && (lo_v.is_some() || hi_v.is_some()) {
        let w_lo = lo_v.map_or(TapeVar8::zero(), |l| {
            smooth_pos_and_d1_simd8(l - u_h, obstacle_eps).1
        });
        let w_hi = hi_v.map_or(TapeVar8::zero(), |h| {
            smooth_pos_and_d1_simd8(u_h - h, obstacle_eps).1 * (TapeVar8::one() - w_lo)
        });
        u * (TapeVar8::one() - w_lo - w_hi)
            + lo_v.map_or(TapeVar8::zero(), |l| l * w_lo)
            + hi_v.map_or(TapeVar8::zero(), |h| h * w_hi)
    } else {
        let y1 = hi_v.map_or(u, |h| TapeVar8::from_array(can_mask).select_ge_zero(h, u));
        lo_v.map_or(y1, |l| TapeVar8::from_array(ex_mask).select_ge_zero(l, y1))
    }
}

/// Primal-only `FrozenPolicyDanskin` evaluation matching [`try_compute_fbsde_simd8_sensitivities`].
pub fn try_eval_fbsde_frozen_policy_primal(
    problem: &NonlinearFbsdeProblem,
    policy: &DbdpSolution,
    config: &FbsdeSimd8Config,
) -> Result<(f64, f64), NonlinearFbsdeError> {
    let setup = FrozenPolicySetup::prepare(problem, policy, config)?;
    let (d, n_steps, dt, sqrt_dt) = (setup.d, setup.n_steps, setup.dt, setup.sqrt_dt);
    let z0_cur = sigma_t_mul(&setup.sigma0, &setup.g0);
    let (rng, mut zb, mut df_dz) = (PhiloxRng::new(config.seed), vec![0.0; d], vec![0.0; d]);
    let mut states = vec![vec![0.0; d]; n_steps + 1];
    let mut coords = vec![vec![0.0; d]; n_steps + 1];
    let mut dwp = vec![vec![0.0; d]; n_steps];
    let mut z_h = vec![vec![0.0; d]; n_steps];
    let mut u_h = vec![0.0; n_steps];
    let (mut sn, mut xn, mut stats) = (
        vec![0.0; d],
        vec![0.0; d],
        AntitheticStats::new(config.antithetic),
    );

    for p in 0..config.n_eval_paths {
        let (bp, sgn) = fbsde_antithetic_pair(p, config.antithetic);
        states[0].copy_from_slice(problem.forward_sde.initial_state());
        problem
            .forward_sde
            .state_to_coords_f64(&states[0], &policy.anchor, &mut coords[0]);
        for k in 0..n_steps {
            fill_philox_normals(&rng, bp, k, sgn, &mut zb)?;
            for j in 0..d {
                dwp[k][j] = zb[j] * sqrt_dt;
            }
            step_forward_state_f64(
                &problem.forward_sde,
                &setup.sigma0,
                dt,
                &states[k],
                &coords[k],
                &dwp[k],
                &policy.anchor,
                &mut sn,
                &mut xn,
            )?;
            states[k + 1].copy_from_slice(&sn);
            coords[k + 1].copy_from_slice(&xn);
            if k == 0 {
                u_h[0] = policy.continuation_y0;
                z_h[0].copy_from_slice(&z0_cur);
            } else {
                let (uk, zk) = policy.slices[k - 1].eval_u_and_z(&coords[k], &setup.sigma0)?;
                u_h[k] = uk;
                z_h[k] = zk;
            }
        }
        let mut y_k = problem
            .terminal_payoff
            .eval_f64(&states[n_steps], config.payoff_smoothing_eps);
        if !y_k.is_finite() {
            return Err(NonlinearFbsdeError::NonFinite(
                "frozen-policy terminal payoff",
            ));
        }
        for k in (0..n_steps).rev() {
            let rhs = y_k - dot_f64(&z_h[k], &dwp[k]);
            let u = implicit_euler_step_f64(
                &problem.driver,
                rhs,
                &z_h[k],
                &setup.inv_w,
                dt,
                config.implicit_euler_iters,
                &mut df_dz,
            )?;
            let (lo, hi) =
                problem
                    .obstacle
                    .eval_bounds_f64(k, &states[k], config.payoff_smoothing_eps)?;
            y_k = blend_realized_obstacle_real::<f64>(
                u,
                u_h[k],
                lo,
                hi,
                config.obstacle_smoothing_eps,
                setup.itm_only && k > 0,
            );
            if !y_k.is_finite() {
                return Err(NonlinearFbsdeError::NonFinite("frozen-policy backward Y_k"));
            }
        }
        stats
            .push(y_k)
            .map_err(|_| NonlinearFbsdeError::NonFinite("frozen-policy backward Y_0"))?;
    }
    stats
        .finish()
        .map_err(|_| NonlinearFbsdeError::NonFinite("frozen-policy stats"))
}

fn make_simd_driver_inputs(driver: FbsdeDriverSpec) -> (SimdDriverVars, [Option<TapeVar8>; 9]) {
    let mut v = [None; 9]; // [r_l, r_b, s_im, kappa, lam_c, lam_b, sfp, sfn, gamma]
    let sp = SimdTapeScope::input_splat;
    let dv = match driver {
        FbsdeDriverSpec::Bergman {
            lending_rate: rl,
            borrowing_rate: rb,
            ref_rate: rr,
            smoothing_eps: eps,
        } => {
            let (r_l, r_b) = (sp(rl), sp(rb));
            (v[0], v[1]) = (Some(r_l), Some(r_b));
            SimdDriverVars::Bergman {
                r_l,
                r_b,
                r_ref: TapeVar8::from_f64(rr),
                eps,
            }
        }
        FbsdeDriverSpec::EndogenousImXva {
            risk_free_rate: r,
            funding_spread_pos: sfp,
            funding_spread_neg: sfn,
            counterparty_hazard: lc,
            counterparty_recovery: rec_c,
            own_hazard: lb,
            own_recovery: rec_b,
            collateral_ratio: alpha_vm,
            collateral_const: c_const,
            im_confidence: conf,
            mpor,
            im_funding_spread: sim,
            smoothing_eps: eps,
            convention,
        } => {
            let (s_f_pos, s_f_neg, lambda_c, lambda_b, s_im) =
                (sp(sfp), sp(sfn), sp(lc), sp(lb), sp(sim));
            (v[2], v[4], v[5], v[6], v[7]) = (
                Some(s_im),
                Some(lambda_c),
                Some(lambda_b),
                Some(s_f_pos),
                Some(s_f_neg),
            );
            SimdDriverVars::EndogenousImXva {
                r: TapeVar8::from_f64(r),
                s_f_pos,
                s_f_neg,
                lambda_c,
                rec_c,
                lambda_b,
                rec_b,
                alpha_vm,
                c_const,
                im_mult_const: inv_norm_cdf_f64(conf) * mpor.sqrt(),
                s_im,
                eps,
                convention,
            }
        }
        FbsdeDriverSpec::KnightianAmbiguity {
            rate: r,
            kappa: k,
            upper_expectation,
            smoothing_eps: eps,
        } => {
            let kappa = sp(k);
            v[3] = Some(kappa);
            SimdDriverVars::KnightianAmbiguity {
                r: TapeVar8::from_f64(r),
                kappa,
                upper_expectation,
                eps,
            }
        }
        FbsdeDriverSpec::ColeHopfQuadratic { rate: r, gamma: g } => {
            let gamma = sp(g);
            v[8] = Some(gamma);
            SimdDriverVars::ColeHopfQuadratic {
                r: TapeVar8::from_f64(r),
                gamma,
            }
        }
    };
    (dv, v)
}

/// Compute 8-lane `ArenaTape<F64x8>` (`TapeVar8`) prefix-checkpointed `FrozenPolicyDanskin`
/// sensitivities wrt $(S_0, \sigma, \Sigma_{\mathrm{corr}}, r_b, r_l, s_{\mathrm{IM}}, \kappa, \lambda_C, \lambda_B)$
/// plus the $t = 0$ Malliavin/Itô identity verification.
pub fn try_compute_fbsde_simd8_sensitivities(
    problem: &NonlinearFbsdeProblem,
    policy: &DbdpSolution,
    config: &FbsdeSimd8Config,
) -> Result<FbsdeSimd8SensitivityReport, NonlinearFbsdeError> {
    let setup = FrozenPolicySetup::prepare(problem, policy, config)?;
    let (d, n_steps, dt, sqrt_dt, itm_only) = (
        setup.d,
        setup.n_steps,
        setup.dt,
        setup.sqrt_dt,
        setup.itm_only,
    );
    let (sigma0_p, g0, anc) = (&setup.sigma0, &setup.g0, &policy.anchor);

    let _guard = SimdTapeScope::guard_with_capacity(256 + n_steps * (64 * d + 128));
    SimdTapeScope::rollback_on_err(|| {
        let s0_v: Vec<TapeVar8> = problem
            .forward_sde
            .initial_state()
            .iter()
            .map(|&v| SimdTapeScope::input_splat(v))
            .collect();
        let vol_v: Vec<TapeVar8> = problem
            .forward_sde
            .vols()
            .iter()
            .map(|&v| SimdTapeScope::input_splat(v))
            .collect();
        let corr_f = problem.forward_sde.corr();
        let (mut corr_v, mut corr_pairs) = (vec![vec![TapeVar8::one(); d]; d], Vec::new());
        for i in 0..d {
            for j in (i + 1)..d {
                let rv = SimdTapeScope::input_splat(0.5 * (corr_f[i][j] + corr_f[j][i]));
                corr_v[i][j] = rv;
                corr_v[j][i] = rv;
                corr_pairs.push((i, j, rv));
            }
        }
        let chol_v = cholesky_lower_simd8(&corr_v)?;
        let mut sigma0_v = vec![vec![TapeVar8::zero(); d]; d];
        for i in 0..d {
            for j in 0..=i {
                sigma0_v[i][j] = vol_v[i] * chol_v[i][j];
            }
        }
        let inv_w_v = solve_lower_triangular_ones_simd8(&sigma0_v)?;
        let z0_v: Vec<TapeVar8> = (0..d)
            .map(|j| (j..d).fold(TapeVar8::zero(), |a, i| a + sigma0_v[i][j] * g0[i]))
            .collect();
        let (driver_v, drv_vars) = make_simd_driver_inputs(problem.driver);
        let gbm_drift_v: Vec<TapeVar8> = match &problem.forward_sde {
            ForwardSdeSpec::GbmLogNormal {
                drifts, dividends, ..
            } => (0..d)
                .map(|i| {
                    (TapeVar8::from_f64(drifts[i] - dividends[i]) - vol_v[i] * vol_v[i] * 0.5) * dt
                })
                .collect(),
            ForwardSdeSpec::OrnsteinUhlenbeck { .. } => Vec::new(),
        };
        let init_c_v: Vec<TapeVar8> = (0..d)
            .map(|i| {
                if problem.forward_sde.is_gbm() {
                    super::log_relative_simd8(s0_v[i], anc[i])
                } else {
                    s0_v[i] - anc[i]
                }
            })
            .collect();

        SimdTapeScope::set_mark();
        let (rng, n_eval, inv_n) = (
            PhiloxRng::new(config.seed),
            config.n_eval_paths,
            1.0 / (config.n_eval_paths as f64),
        );
        let (mut stats, mut zb) = (AntitheticStats::new(config.antithetic), vec![0.0; d]);
        let (mut st_v, mut co_v) = (
            vec![vec![TapeVar8::zero(); d]; n_steps + 1],
            vec![vec![TapeVar8::zero(); d]; n_steps + 1],
        );
        let (mut dw_c, mut zh_v, mut uh_v, mut gu_b) = (
            vec![vec![F64x8::splat(0.0); d]; n_steps],
            vec![vec![TapeVar8::zero(); d]; n_steps],
            vec![TapeVar8::zero(); n_steps],
            vec![TapeVar8::zero(); d],
        );
        let (mut ex_m, mut can_m) = (vec![[-1.0; 8]; n_steps], vec![[-1.0; 8]; n_steps]);

        let mut ldw = vec![[0.0; 8]; d];
        for chunk in 0..n_eval.div_ceil(8) {
            let (base, mut seed_a, mut l_paths) = (chunk * 8, [0.0; 8], [0usize; 8]);
            for lane in 0..8 {
                let p = base + lane;
                if p < n_eval {
                    seed_a[lane] = inv_n;
                    l_paths[lane] = p;
                } else {
                    l_paths[lane] = n_eval - 1;
                }
            }
            for (k, dw_k) in dw_c.iter_mut().enumerate().take(n_steps) {
                for lane in 0..8 {
                    let (bp, sgn) = fbsde_antithetic_pair(l_paths[lane], config.antithetic);
                    fill_philox_normals(&rng, bp, k, sgn, &mut zb)?;
                    for j in 0..d {
                        ldw[j][lane] = zb[j] * sqrt_dt;
                    }
                }
                for j in 0..d {
                    dw_k[j] = F64x8::from_array(ldw[j]);
                }
            }
            st_v[0].copy_from_slice(&s0_v);
            co_v[0].copy_from_slice(&init_c_v);
            for k in 0..n_steps {
                for i in 0..d {
                    let diff =
                        (0..=i).fold(TapeVar8::zero(), |a, j| a + sigma0_v[i][j] * dw_c[k][j]);
                    match &problem.forward_sde {
                        ForwardSdeSpec::GbmLogNormal { .. } => {
                            co_v[k + 1][i] = co_v[k][i] + gbm_drift_v[i] + diff;
                            let x = co_v[k + 1][i];
                            st_v[k + 1][i] = if x.to_array().into_iter().any(super::needs_log_level)
                            {
                                (x + anc[i].ln()).exp()
                            } else {
                                x.exp() * anc[i]
                            };
                        }
                        ForwardSdeSpec::OrnsteinUhlenbeck {
                            mean_reversion: mr,
                            long_run_mean: lm,
                            ..
                        } => {
                            let ds = ou_diffusion_scale(mr[i], dt);
                            st_v[k + 1][i] =
                                super::ou_step_mean(st_v[k][i], lm[i], mr[i] * dt) + diff * ds;
                            co_v[k + 1][i] = st_v[k + 1][i] - anc[i];
                        }
                    }
                    let state = st_v[k + 1][i];
                    if !state.all_lanes_finite()
                        || !co_v[k + 1][i].all_lanes_finite()
                        || (problem.forward_sde.is_gbm()
                            && state.to_array().iter().any(|&x| x <= 0.))
                    {
                        return Err(NonlinearFbsdeError::NonFinite("SIMD8 forward path"));
                    }
                }
                uh_v[k] = eval_policy_slice_simd8(
                    k,
                    policy,
                    &z0_v,
                    &co_v[k],
                    &sigma0_v,
                    &mut gu_b,
                    &mut zh_v[k],
                )?;
                fill_crisp_obstacle_masks_simd8(
                    &problem.obstacle,
                    k,
                    &st_v[k],
                    uh_v[k],
                    (n_eval - base).min(8),
                    itm_only && k > 0,
                    config.payoff_smoothing_eps,
                    config.obstacle_smoothing_eps,
                    &mut ex_m[k],
                    &mut can_m[k],
                )?;
            }

            let pe = config.payoff_smoothing_eps;
            let oe = config.obstacle_smoothing_eps;
            let mut y_k = problem.terminal_payoff.eval_simd8(&st_v[n_steps], pe);
            if !y_k.all_lanes_finite() {
                return Err(NonlinearFbsdeError::NonFinite("SIMD8 terminal payoff"));
            }
            for k in (0..n_steps).rev() {
                let rhs = y_k - (0..d).fold(TapeVar8::zero(), |a, j| a + zh_v[k][j] * dw_c[k][j]);
                let u = implicit_euler_step_simd8(
                    &driver_v,
                    rhs,
                    &zh_v[k],
                    &inv_w_v,
                    dt,
                    config.implicit_euler_iters,
                )?;
                y_k = blend_obstacle_simd8(
                    &problem.obstacle,
                    k,
                    u,
                    uh_v[k],
                    &st_v[k],
                    pe,
                    oe,
                    ex_m[k],
                    can_m[k],
                );
            }
            if !y_k.all_lanes_finite() {
                return Err(NonlinearFbsdeError::NonFinite("SIMD8 backward Y_0"));
            }
            for (lane, &v) in y_k.to_array().iter().enumerate() {
                if base + lane < n_eval {
                    stats
                        .push(v)
                        .map_err(|_| NonlinearFbsdeError::NonFinite("SIMD8 backward Y_0"))?;
                }
            }
            SimdTapeScope::try_propagate_to_mark_with_seed(y_k, F64x8::from_array(seed_a))
                .map_err(|e| NonlinearFbsdeError::ConvergenceFailure(e.to_string()))?;
            SimdTapeScope::rewind_to_mark();
        }

        SimdTapeScope::propagate_mark_to_start();
        let red = |v: &TapeVar8| SimdTapeScope::reduce_lanes_to_f64(v.idx);
        let d_spots: Vec<f64> = s0_v.iter().map(red).collect();
        let d_vols: Vec<f64> = vol_v.iter().map(red).collect();
        let mut d_corr = vec![vec![0.0; d]; d];
        for (i, j, rv) in corr_pairs {
            let g = red(&rv);
            (d_corr[i][j], d_corr[j][i]) = (g, g);
        }
        let rd = |idx: usize| drv_vars[idx].as_ref().map_or(0.0, red);
        let (eval_y0, eval_std_err) = stats
            .finish()
            .map_err(|_| NonlinearFbsdeError::NonFinite("SIMD8 stats"))?;
        let init_s = problem.forward_sde.initial_state();
        let gbm = problem.forward_sde.is_gbm();
        let sc_g: Vec<f64> = (0..d)
            .map(|i| {
                if gbm {
                    init_s[i] * d_spots[i]
                } else {
                    d_spots[i]
                }
            })
            .collect();
        let z0_m = sigma_t_mul(sigma0_p, &sc_g);
        let z0_diff = z0_m
            .iter()
            .zip(sigma_t_mul(sigma0_p, g0))
            .map(|(a, b)| a - b)
            .fold(0., f64::hypot);
        if !z0_diff.is_finite()
            || d_spots
                .iter()
                .chain(&d_vols)
                .chain(d_corr.iter().flatten())
                .any(|x| !x.is_finite())
            || (0..drv_vars.len()).any(|idx| !rd(idx).is_finite())
        {
            return Err(NonlinearFbsdeError::NonFinite("SIMD8 sensitivity report"));
        }
        Ok(FbsdeSimd8SensitivityReport {
            eval_y0,
            eval_std_err,
            d_spots,
            d_vols,
            d_corr,
            d_r_l: rd(0),
            d_r_b: rd(1),
            d_s_im: rd(2),
            d_kappa: rd(3),
            d_lambda_c: rd(4),
            d_lambda_b: rd(5),
            d_s_f_pos: rd(6),
            d_s_f_neg: rd(7),
            d_gamma: rd(8),
            z0_from_malliavin_ito: z0_m,
            malliavin_ito_z0_l2_diff: z0_diff,
        })
    })
}
