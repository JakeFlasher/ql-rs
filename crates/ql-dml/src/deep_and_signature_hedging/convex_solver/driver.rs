use super::objectives::{ConvexSignatureProblem, MatrixFreeEval, ObjGradHess, OceHessOp};
use super::preconditioners::{
    BlockPreconditioner, compute_damped_newton_step, solve_matrix_free_newton_step,
};
use super::{EPS_ULP_FLOOR, coord_sens_from_g_paths, dot_slice, inf_norm};
use crate::deep_and_signature_hedging::{DeepHedgingError, OceRiskMeasure};
use nalgebra::{DMatrix, DVector};
use ql_math::{ProjectedLbfgsConfig, minimize_lbfgsb};

pub(in crate::deep_and_signature_hedging) struct ConvexSolveOutput {
    pub(in crate::deep_and_signature_hedging) z_star: Vec<f64>,
    pub(in crate::deep_and_signature_hedging) grad_inf_norm: f64,
    pub(in crate::deep_and_signature_hedging) iterations: usize,
    pub(in crate::deep_and_signature_hedging) converged: bool,
    pub(in crate::deep_and_signature_hedging) hessian: Option<DMatrix<f64>>,
}

#[allow(clippy::too_many_arguments)]
fn line_search_secant_zoom<F>(
    x: &mut [f64],
    f0: f64,
    g0_inf: f64,
    dir: &DVector<f64>,
    dd0: f64,
    require_strict_f: bool,
    mut eval_fg: F,
) -> bool
where
    F: FnMut(&[f64]) -> Option<(f64, Vec<f64>)>,
{
    if !dir.iter().all(|v| v.is_finite()) || !dd0.is_finite() || dd0 >= 0.0 {
        return false;
    }
    let dim = x.len();
    let mut cand = vec![0.0_f64; dim];
    let mut eval_step = |base: &[f64], t: f64, out: &mut [f64]| -> Option<(f64, f64, f64)> {
        let mut moved = false;
        for j in 0..dim {
            let nj = base[j] + t * dir[j];
            moved |= nj != base[j];
            out[j] = nj;
        }
        if !moved {
            return None;
        }
        let (fc, gc) = eval_fg(out)?;
        if !fc.is_finite() {
            return None;
        }
        let dd_c: f64 = gc.iter().zip(dir.iter()).map(|(&g, &d)| g * d).sum();
        Some((fc, dd_c, inf_norm(&gc)))
    };

    let mut best_x = vec![0.0_f64; dim];
    let mut best_f = f0;
    let mut best_g_inf = g0_inf;
    let mut has_best = false;
    let f_tie_tol = 64.0 * f64::EPSILON * (1.0 + f0.abs());

    let mut t = 1.0_f64;
    for _ in 0..40 {
        if let Some((fc, dd_c, g_inf)) = eval_step(x, t, &mut cand) {
            if fc < best_f || (fc == best_f && g_inf < best_g_inf) {
                best_f = fc;
                best_g_inf = g_inf;
                best_x.copy_from_slice(&cand);
                has_best = true;
            }
            let armijo_ok = fc < f0 && fc <= f0 + 1e-4 * t * dd0;
            let near_opt_ok = !require_strict_f && fc <= f0 + f_tie_tol && g_inf < 0.95 * g0_inf;
            if armijo_ok || near_opt_ok {
                x.copy_from_slice(&cand);
                return true;
            }
            if dd_c.is_finite() && dd_c > 0.0 {
                let (mut t_lo, mut f_lo, mut dd_lo) = (0.0_f64, f0, dd0);
                let (mut t_hi, mut dd_hi) = (t, dd_c);
                for _ in 0..64 {
                    let span = t_hi - t_lo;
                    if span <= 1e-14 * t_hi || span <= 0.0 {
                        break;
                    }
                    let t_mid = 0.5 * (t_lo + t_hi);
                    let tz = if dd_hi.is_finite() && dd_lo.is_finite() && dd_hi > dd_lo {
                        let sec = t_lo - dd_lo * span / (dd_hi - dd_lo);
                        if sec >= t_lo + 1e-4 * span && sec <= t_hi - 0.1 * span {
                            sec
                        } else if t_lo == 0.0 && sec > 0.0 && sec < t_lo + 1e-4 * span {
                            (1e-4 * t_hi).max(sec)
                        } else {
                            t_mid
                        }
                    } else {
                        t_mid
                    };
                    if !(tz > t_lo && tz < t_hi) {
                        break;
                    }
                    if !(0..dim).any(|j| x[j] + tz * dir[j] != x[j]) {
                        if t_lo == 0.0 {
                            break;
                        }
                        t_lo = tz;
                        continue;
                    }
                    let Some((fz, dd_z, g_z)) = eval_step(x, tz, &mut cand) else {
                        t_hi = tz;
                        dd_hi = f64::INFINITY;
                        continue;
                    };
                    if fz < best_f || (fz == best_f && g_z < best_g_inf) {
                        best_f = fz;
                        best_g_inf = g_z;
                        best_x.copy_from_slice(&cand);
                        has_best = true;
                    }
                    let z_armijo = fz < f0 && fz <= f0 + 1e-4 * tz * dd0;
                    if z_armijo && dd_z.is_finite() && dd_z.abs() <= 0.9 * dd0.abs() {
                        x.copy_from_slice(&cand);
                        return true;
                    }
                    if dd_z.is_finite() && dd_z < 0.0 && fz <= f_lo + f_tie_tol {
                        t_lo = tz;
                        f_lo = fz;
                        dd_lo = dd_z;
                    } else {
                        t_hi = tz;
                        dd_hi = if dd_z.is_finite() {
                            dd_z
                        } else {
                            f64::INFINITY
                        };
                    }
                }
                break;
            }
        }
        t *= 0.5;
    }
    if has_best
        && (best_f < f0
            || (!require_strict_f && best_f <= f0 + f_tie_tol && best_g_inf < 0.95 * g0_inf))
    {
        x.copy_from_slice(&best_x);
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn line_search_reduced_smooth_cvar(
    prob: &ConvexSignatureProblem<'_>,
    alpha: f64,
    eta: f64,
    eps_override: Option<f64>,
    theta: &mut [f64],
    f0: f64,
    g0_inf: f64,
    dir: &DVector<f64>,
    dd0: f64,
    require_strict_f: bool,
) -> bool {
    line_search_secant_zoom(theta, f0, g0_inf, dir, dd0, require_strict_f, |out| {
        let ev = prob
            .eval_reduced_smooth_cvar_with_eps(out, alpha, eta, eps_override, false)
            .ok()?;
        Some((ev.obj, ev.grad))
    })
}

pub(in crate::deep_and_signature_hedging) fn smooth_cvar_loss_scale(
    prob: &ConvexSignatureProblem<'_>,
) -> f64 {
    let min_p = prob
        .disc_payoffs
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_p = prob
        .disc_payoffs
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let payoff_spread = (max_p - min_p).max(0.0);
    let payoff_mag = min_p.abs().max(max_p.abs());
    let ds_scale = prob
        .ds
        .iter()
        .flatten()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    payoff_spread.max(payoff_mag).max(ds_scale).max(1.0)
}

#[inline]
pub(in crate::deep_and_signature_hedging) fn smooth_cvar_eta_ulp_floor(loss_scale: f64) -> f64 {
    64.0 * f64::EPSILON * loss_scale
}

fn build_eps_schedule(has_prop: bool, final_eps: f64) -> Vec<f64> {
    let mut schedule = Vec::new();
    if has_prop && final_eps < 1e-4 {
        let mut cur = 1e-2_f64;
        while cur > final_eps * 2.0 && schedule.len() < 16 {
            schedule.push(cur);
            cur *= 0.1;
        }
    }
    schedule.push(final_eps);
    schedule
}

fn run_preconditioned_lbfgs<F>(
    x: &mut [f64],
    precond: &BlockPreconditioner,
    max_it: usize,
    grad_tol: f64,
    memory: usize,
    mut eval_fg: F,
) -> Result<(usize, f64, bool), DeepHedgingError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), DeepHedgingError>,
{
    let dim = x.len();
    let (init_f, init_g) = eval_fg(x)?;
    let mut best_f = init_f;
    let mut best_g_inf = inf_norm(&init_g);
    if best_g_inf <= grad_tol {
        return Ok((0, best_g_inf, true));
    }
    let mut best_x = x.to_vec();
    let eff_tol = (grad_tol * precond.min_grad_scale).max(1e-15);
    let y0 = precond.x_to_y(x);
    let cfg = ProjectedLbfgsConfig {
        lower: vec![f64::NEG_INFINITY; dim],
        upper: vec![f64::INFINITY; dim],
        memory,
        projected_gradient_tol: eff_tol,
        relative_f_tol: 1e-15,
        max_iterations: max_it,
        max_line_search: 40,
        armijo_c1: 1e-4,
        wolfe_c2: 0.9,
    };
    let mut x_buf = vec![0.0_f64; dim];
    match minimize_lbfgsb(&y0, &cfg, |y| {
        precond.y_to_x(y, &mut x_buf);
        let (f, g_x) =
            eval_fg(&x_buf).map_err(|e| ql_math::ProjectedLbfgsError::Callback(e.to_string()))?;
        let g_inf = inf_norm(&g_x);
        if f.is_finite()
            && g_inf.is_finite()
            && x_buf.iter().all(|v| v.is_finite())
            && (f < best_f || (f <= best_f + 1e-14 * (1.0 + best_f.abs()) && g_inf < best_g_inf))
        {
            best_f = best_f.min(f);
            best_g_inf = g_inf;
            best_x.copy_from_slice(&x_buf);
        }
        let mut g_y = vec![0.0_f64; dim];
        precond.gx_to_gy(&g_x, &mut g_y);
        Ok((f, g_y))
    }) {
        Ok(res) => {
            precond.y_to_x(&res.solution, &mut x_buf);
            if x_buf.iter().all(|v| v.is_finite())
                && let Ok((f_end, g_end)) = eval_fg(&x_buf)
                && f_end.is_finite()
            {
                let g_end_inf = inf_norm(&g_end);
                if g_end_inf.is_finite()
                    && (f_end < best_f
                        || (f_end <= best_f + 1e-14 * (1.0 + best_f.abs())
                            && g_end_inf < best_g_inf))
                {
                    best_g_inf = g_end_inf;
                    best_x.copy_from_slice(&x_buf);
                }
            }
            x.copy_from_slice(&best_x);
            Ok((res.iterations, best_g_inf, best_g_inf <= grad_tol))
        }
        Err(ql_math::ProjectedLbfgsError::LineSearchFailed) => {
            x.copy_from_slice(&best_x);
            Ok((max_it, best_g_inf, best_g_inf <= grad_tol))
        }
        Err(e) => Err(DeepHedgingError::OptimizationFailed(e.to_string())),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_reduced_smooth_cvar_lbfgs(
    prob: &ConvexSignatureProblem<'_>,
    alpha: f64,
    eta: f64,
    eps_override: Option<f64>,
    loss_scale: f64,
    theta: &mut [f64],
    max_it: usize,
    grad_tol: f64,
) -> Result<(usize, bool), DeepHedgingError> {
    let precond =
        prob.build_lbfgs_preconditioner(theta, eps_override, Some((alpha, eta, loss_scale)))?;
    let (it, _, conv) = run_preconditioned_lbfgs(theta, &precond, max_it, grad_tol, 32, |x| {
        let ev = prob.eval_reduced_smooth_cvar_with_eps(x, alpha, eta, eps_override, false)?;
        Ok((ev.obj, ev.grad))
    })?;
    Ok((it, conv))
}

#[allow(clippy::too_many_arguments)]
fn is_step_at_machine_floor(
    z: &[f64],
    grad: &[f64],
    step: &[f64],
    exact_dec_sq: Option<f64>,
    grad_tol: f64,
    grad_caps: &[f64],
    obj_scale: f64,
    cvar_crease_floor: Option<(f64, f64)>,
) -> bool {
    let dim = z.len();
    if dim == 0
        || grad.len() != dim
        || step.len() != dim
        || grad_caps.len() != dim
        || !obj_scale.is_finite()
        || obj_scale <= 0.0
        || !grad.iter().all(|v| v.is_finite())
        || !step.iter().all(|v| v.is_finite())
    {
        return false;
    }
    let mut dot_dec_sq = 0.0_f64;
    let mut all_strict_step = true;
    for i in 0..dim {
        if !grad_caps[i].is_finite() || grad[i].abs() > grad_caps[i] {
            return false;
        }
        let si = step[i];
        dot_dec_sq += -grad[i] * si;
        let scale_i = 1.0 + z[i].abs();
        let strict_floor = (16.0 * f64::EPSILON * scale_i).min(grad_tol.max(1e-12) * scale_i);
        if si.abs() > strict_floor {
            all_strict_step = false;
        }
    }
    let newton_dec_sq = exact_dec_sq.unwrap_or(dot_dec_sq);
    let mut dec_floor = 64.0 * f64::EPSILON * obj_scale;
    if let Some((alpha, solve_eta)) = cvar_crease_floor {
        let tail_eta = (1.0 - alpha) * solve_eta;
        if tail_eta.is_finite() && tail_eta > 0.0 {
            let crease =
                (65536.0 * (f64::EPSILON * obj_scale).powi(2) / tail_eta).min(1e-11 * obj_scale);
            if crease.is_finite() {
                dec_floor = dec_floor.max(crease);
            }
        }
    }
    all_strict_step
        || (newton_dec_sq.is_finite() && newton_dec_sq >= 0.0 && 0.5 * newton_dec_sq <= dec_floor)
}

fn is_newton_step_at_machine_floor(
    z: &[f64],
    grad: &[f64],
    hess: &DMatrix<f64>,
    grad_tol: f64,
    grad_caps: &[f64],
    obj_scale: f64,
    cvar_crease_floor: Option<(f64, f64)>,
) -> bool {
    let dim = z.len();
    if dim == 0
        || grad.len() != dim
        || grad_caps.len() != dim
        || !grad.iter().all(|v| v.is_finite())
        || !hess.iter().all(|v| v.is_finite())
        || (0..dim).any(|i| !grad_caps[i].is_finite() || grad[i].abs() > grad_caps[i])
    {
        return false;
    }
    let mut diag_scale = Vec::with_capacity(dim);
    for i in 0..dim {
        let d = hess[(i, i)];
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        diag_scale.push(d.sqrt());
    }
    let mut h_scaled = DMatrix::<f64>::zeros(dim, dim);
    for i in 0..dim {
        for j in i..dim {
            let v = (hess[(i, j)] / diag_scale[i]) / diag_scale[j];
            if !v.is_finite() {
                return false;
            }
            h_scaled[(i, j)] = v;
            h_scaled[(j, i)] = v;
        }
    }
    let chol = h_scaled.clone().cholesky().or_else(|| {
        let mut jittered = h_scaled;
        for i in 0..dim {
            jittered[(i, i)] += 1e-14;
        }
        jittered.cholesky()
    });
    let Some(chol) = chol else {
        return false;
    };
    let mut step = DVector::from_fn(dim, |i, _| -grad[i] / diag_scale[i]);
    chol.solve_mut(&mut step);
    for (value, scale) in step.iter_mut().zip(diag_scale) {
        *value /= scale;
    }
    is_step_at_machine_floor(
        z,
        grad,
        step.as_slice(),
        None,
        grad_tol,
        grad_caps,
        obj_scale,
        cvar_crease_floor,
    )
}

#[allow(clippy::too_many_arguments)]
fn is_newton_krylov_step_at_machine_floor(
    z: &[f64],
    grad: &[f64],
    step: &[f64],
    exact_dec_sq: Option<f64>,
    rel_resid: f64,
    grad_tol: f64,
    grad_caps: &[f64],
    obj_scale: f64,
    cvar_crease_floor: Option<(f64, f64)>,
) -> bool {
    rel_resid.is_finite()
        && rel_resid <= 1e-2
        && is_step_at_machine_floor(
            z,
            grad,
            step,
            exact_dec_sq,
            grad_tol,
            grad_caps,
            obj_scale,
            cvar_crease_floor,
        )
}

#[allow(clippy::too_many_arguments)]
fn run_reduced_smooth_cvar_newton_krylov(
    prob: &ConvexSignatureProblem<'_>,
    alpha: f64,
    eta: f64,
    eps_override: Option<f64>,
    loss_scale: f64,
    feat_sens: &[f64],
    theta: &mut [f64],
    stage_tol: f64,
    stage_max: usize,
) -> Result<(usize, f64, bool), DeepHedgingError> {
    let p_dim = prob.theta_dim;
    let eps_cur = eps_override.unwrap_or(prob.config.friction.smoothing_eps);
    let (mut it_used, mut last_g_inf, mut converged) = (0usize, f64::INFINITY, false);

    let mut consec_sd = 0usize;
    for iter in 0..stage_max {
        it_used = iter;
        let mf = prob.eval_matrix_free_reduced_cvar(theta, alpha, eta, eps_override)?;
        last_g_inf = inf_norm(&mf.grad);
        if last_g_inf <= stage_tol {
            converged = true;
            break;
        }
        let cg_tol = if last_g_inf > 1e-2 { 1e-4 } else { 1e-8 };
        let (step, dir_deriv, rel_resid, used_sd) =
            solve_matrix_free_newton_step(prob, &mf, &mf.grad, cg_tol);
        let mut accepted = line_search_reduced_smooth_cvar(
            prob,
            alpha,
            eta,
            eps_override,
            theta,
            mf.obj,
            last_g_inf,
            &step,
            dir_deriv,
            false,
        );
        if accepted {
            consec_sd = 0;
        } else if !used_sd && last_g_inf > 0.0 && consec_sd < 3 {
            let sd = DVector::from_fn(p_dim, |i, _| -mf.grad[i] / last_g_inf);
            let sd_dd: f64 = mf.grad.iter().zip(sd.iter()).map(|(&g, &d)| g * d).sum();
            accepted = line_search_reduced_smooth_cvar(
                prob,
                alpha,
                eta,
                eps_override,
                theta,
                mf.obj,
                last_g_inf,
                &sd,
                sd_dd,
                true,
            );
            if accepted {
                consec_sd += 1;
            }
        }
        if !accepted {
            let delta_scale = prob.max_abs_delta(theta);
            let (caps, obj_scale) = prob.smooth_cvar_grad_caps(
                &coord_sens_from_g_paths(&mf.eval.g_paths, prob.theta_dim),
                feat_sens,
                alpha,
                eta,
                loss_scale,
                eps_cur,
                delta_scale,
                stage_tol,
                false,
            );
            let (check_step, check_dd, check_rel) = if rel_resid > 1e-2 || used_sd {
                let (s_tight, dd_tight, r_tight, _) =
                    solve_matrix_free_newton_step(prob, &mf, &mf.grad, 1e-9);
                (s_tight, dd_tight, r_tight)
            } else {
                (step, dir_deriv, rel_resid)
            };
            let exact_dec =
                (check_rel == 0.0 && check_dd.is_finite() && check_dd < 0.0).then_some(-check_dd);
            converged = is_newton_krylov_step_at_machine_floor(
                theta,
                &mf.grad,
                check_step.as_slice(),
                exact_dec,
                check_rel,
                stage_tol,
                &caps,
                obj_scale,
                None,
            );
            break;
        }
    }
    Ok((it_used, last_g_inf, converged))
}

fn run_matrix_free_convex_newton_krylov(
    prob: &ConvexSignatureProblem<'_>,
    eps_override: Option<f64>,
    feat_sens: &[f64],
    z: &mut [f64],
    stage_tol: f64,
    stage_max: usize,
) -> Result<(usize, f64, bool), DeepHedgingError> {
    let dim = z.len();
    let eps_cur = eps_override.unwrap_or(prob.config.friction.smoothing_eps);
    let (mut it_used, mut last_g_inf, mut converged) = (0usize, f64::INFINITY, false);

    for iter in 0..stage_max {
        it_used = iter;
        let mf = prob.eval_matrix_free_convex(z, eps_override)?;
        last_g_inf = inf_norm(&mf.grad);
        if last_g_inf <= stage_tol {
            converged = true;
            break;
        }
        let cg_tol = if last_g_inf > 1e-2 { 1e-4 } else { 1e-8 };
        let (step, dir_deriv, rel_resid, used_sd) =
            solve_matrix_free_newton_step(prob, &mf, &mf.grad, cg_tol);
        let mut accepted =
            line_search_secant_zoom(z, mf.obj, last_g_inf, &step, dir_deriv, false, |cand| {
                let ev = prob
                    .eval_obj_grad_hess_with_overrides(cand, false, None, eps_override)
                    .ok()?;
                Some((ev.obj, ev.grad))
            });
        if !accepted && !used_sd && last_g_inf > 0.0 {
            let sd = DVector::from_fn(dim, |i, _| -mf.grad[i] / last_g_inf);
            let sd_dd: f64 = mf.grad.iter().zip(sd.iter()).map(|(&g, &d)| g * d).sum();
            accepted = line_search_secant_zoom(z, mf.obj, last_g_inf, &sd, sd_dd, true, |cand| {
                let ev = prob
                    .eval_obj_grad_hess_with_overrides(cand, false, None, eps_override)
                    .ok()?;
                Some((ev.obj, ev.grad))
            });
        }
        if !accepted {
            let delta_scale = prob.max_abs_delta(z);
            if let Some((caps, friction_scale)) =
                prob.friction_grad_caps(feat_sens, eps_cur, delta_scale, stage_tol)
            {
                let (check_step, check_rel) = if rel_resid > 1e-2 || used_sd {
                    let (s_tight, _, r_tight, _) =
                        solve_matrix_free_newton_step(prob, &mf, &mf.grad, 1e-9);
                    (s_tight, r_tight)
                } else {
                    (step, rel_resid)
                };
                converged = is_newton_krylov_step_at_machine_floor(
                    z,
                    &mf.grad,
                    check_step.as_slice(),
                    None,
                    check_rel,
                    stage_tol,
                    &caps,
                    friction_scale,
                    None,
                );
            } else if last_g_inf <= stage_tol * 100.0 && eps_override.is_none() {
                converged = true;
            }
            break;
        }
    }
    Ok((it_used, last_g_inf, converged))
}

#[allow(clippy::too_many_arguments)]
fn check_matrix_free_cvar_joint_floor(
    prob: &ConvexSignatureProblem<'_>,
    theta: &[f64],
    mf: &MatrixFreeEval,
    alpha: f64,
    solve_eta: f64,
    solve_eps: f64,
    loss_scale: f64,
    feat_sens: &[f64],
    grad_tol: f64,
    cvar_crease_floor: Option<(f64, f64)>,
) -> bool {
    let dim = prob.total_opt_dim();
    let mut z = Vec::with_capacity(dim);
    z.extend_from_slice(theta);
    z.push(mf.w_star);
    let mut grad_solve = Vec::with_capacity(dim);
    grad_solve.extend_from_slice(&mf.grad);
    grad_solve.push(mf.d_obj_dw);
    if inf_norm(&grad_solve) <= grad_tol {
        return true;
    }
    // Exact Schur-complement joint Newton-Krylov step & decrement check.
    let (g_theta_eff, h_ww, g_bar_opt) = match &mf.oce_op {
        OceHessOp::SmoothCvarReduced { g_bar, h_ww, .. } if *h_ww > 0.0 && h_ww.is_finite() => {
            let eff: Vec<f64> = mf
                .grad
                .iter()
                .zip(g_bar.iter())
                .map(|(&gt, &gb)| gt + mf.d_obj_dw * gb)
                .collect();
            (eff, *h_ww, Some(g_bar.as_slice()))
        }
        _ => (mf.grad.clone(), 0.0, None),
    };
    let (s_theta, dd_theta, rel_r, _) = solve_matrix_free_newton_step(prob, mf, &g_theta_eff, 1e-9);
    let s_w = if h_ww > 0.0 {
        let gb = g_bar_opt.expect("g_bar present when h_ww > 0");
        -mf.d_obj_dw / h_ww + dot_slice(gb, s_theta.as_slice())
    } else {
        0.0
    };
    let mut s_joint = Vec::with_capacity(dim);
    s_joint.extend_from_slice(s_theta.as_slice());
    s_joint.push(s_w);
    let exact_dec_sq = (rel_r == 0.0 && dd_theta.is_finite() && dd_theta <= 0.0).then(|| {
        let w_term = if h_ww > 0.0 {
            (mf.d_obj_dw * mf.d_obj_dw) / h_ww
        } else {
            0.0
        };
        (-dd_theta) + w_term
    });
    let delta_scale = prob.max_abs_delta(theta);
    let (caps, obj_scale) = prob.smooth_cvar_grad_caps(
        &coord_sens_from_g_paths(&mf.eval.g_paths, prob.theta_dim),
        feat_sens,
        alpha,
        solve_eta,
        loss_scale,
        solve_eps,
        delta_scale,
        grad_tol,
        true,
    );
    let w_ok = h_ww > 0.0 || mf.d_obj_dw.abs() <= grad_tol;
    w_ok && is_newton_krylov_step_at_machine_floor(
        &z,
        &grad_solve,
        &s_joint,
        exact_dec_sq,
        rel_r,
        grad_tol,
        &caps,
        obj_scale,
        cvar_crease_floor,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_dense_cvar_joint_floor(
    prob: &ConvexSignatureProblem<'_>,
    z: &[f64],
    ev: &ObjGradHess,
    hess: &DMatrix<f64>,
    feat_sens: &[f64],
    alpha: f64,
    solve_eta: f64,
    loss_scale: f64,
    solve_eps: f64,
    solve_eps_ov: Option<f64>,
    grad_tol: f64,
    cvar_crease_floor: Option<(f64, f64)>,
) -> bool {
    let p_dim = prob.theta_dim;
    let h_ww = hess[(p_dim, p_dim)];
    let delta_scale = prob.max_abs_delta(&z[..p_dim]);
    if !h_ww.is_finite() || h_ww <= 0.0 {
        let (caps, obj_scale) = prob.smooth_cvar_grad_caps(
            &ev.coord_sens,
            feat_sens,
            alpha,
            solve_eta,
            loss_scale,
            solve_eps,
            delta_scale,
            grad_tol,
            false,
        );
        let h_tt = hess.view((0, 0), (p_dim, p_dim)).into_owned();
        ev.grad[p_dim].abs() <= grad_tol
            && is_newton_step_at_machine_floor(
                &z[..p_dim],
                &ev.grad[..p_dim],
                &h_tt,
                grad_tol,
                &caps,
                obj_scale,
                cvar_crease_floor,
            )
    } else {
        let (caps, obj_scale) = prob.smooth_cvar_grad_caps(
            &ev.coord_sens,
            feat_sens,
            alpha,
            solve_eta,
            loss_scale,
            solve_eps,
            delta_scale,
            grad_tol,
            true,
        );
        if solve_eta < 1e-5 * loss_scale
            && (solve_eps >= 1e-6 || p_dim <= 64)
            && let Some((s_joint, exact_dec_sq)) = prob.solve_dense_cvar_joint_whitened(
                z,
                alpha,
                solve_eta,
                solve_eps_ov,
                &ev.grad,
                Some(hess),
            )
        {
            return is_step_at_machine_floor(
                z,
                &ev.grad,
                &s_joint,
                Some(exact_dec_sq),
                grad_tol,
                &caps,
                obj_scale,
                cvar_crease_floor,
            );
        }
        is_newton_step_at_machine_floor(
            z,
            &ev.grad,
            hess,
            grad_tol,
            &caps,
            obj_scale,
            cvar_crease_floor,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn polish_smooth_cvar_sub_ulp(
    prob: &ConvexSignatureProblem<'_>,
    z_init: &[f64],
    alpha: f64,
    target_eta: f64,
    solve_eta: f64,
    solve_eps: f64,
    solve_eps_ov: Option<f64>,
    loss_scale: f64,
    feat_sens: &[f64],
    grad_tol: f64,
    solve_converged: bool,
    total_iters: &mut usize,
    use_matrix_free: bool,
    require_hessian: bool,
) -> Result<ConvexSolveOutput, DeepHedgingError> {
    let p_dim = prob.theta_dim;
    let ev_init = prob.eval_obj_grad_hess(z_init, false)?;
    let mut best_f = ev_init.obj;
    let mut best_g = inf_norm(&ev_init.grad);
    let mut best_z = z_init.to_vec();
    if let Ok((fc, gc, w_tgt)) =
        prob.eval_projected_smooth_cvar_joint(&z_init[..p_dim], alpha, target_eta, None)
        && fc.is_finite()
    {
        let gc_inf = inf_norm(&gc);
        if fc < best_f || (fc == best_f && gc_inf < best_g) {
            best_f = fc;
            best_g = gc_inf;
            best_z[..p_dim].copy_from_slice(&z_init[..p_dim]);
            best_z[p_dim] = w_tgt;
        }
    }
    let mut theta_pol = best_z[..p_dim].to_vec();
    if use_matrix_free {
        let (pit, _, _) = run_reduced_smooth_cvar_newton_krylov(
            prob,
            alpha,
            target_eta,
            None,
            loss_scale,
            feat_sens,
            &mut theta_pol,
            grad_tol,
            4,
        )?;
        *total_iters = total_iters.saturating_add(pit);
        if let Ok((fc, gc, w_r)) =
            prob.eval_projected_smooth_cvar_joint(&theta_pol, alpha, target_eta, None)
            && fc.is_finite()
        {
            let gc_inf = inf_norm(&gc);
            if fc < best_f || (fc == best_f && gc_inf < best_g) {
                best_g = gc_inf;
                best_z[..p_dim].copy_from_slice(&theta_pol);
                best_z[p_dim] = w_r;
            }
        }
        let mut converged = solve_converged || best_g <= grad_tol;
        if !converged {
            let mf_chk = prob.eval_matrix_free_reduced_cvar(
                &best_z[..p_dim],
                alpha,
                solve_eta,
                solve_eps_ov,
            )?;
            converged = check_matrix_free_cvar_joint_floor(
                prob,
                &best_z[..p_dim],
                &mf_chk,
                alpha,
                solve_eta,
                solve_eps,
                loss_scale,
                feat_sens,
                grad_tol,
                Some((alpha, solve_eta)),
            );
        }
        return Ok(ConvexSolveOutput {
            z_star: best_z,
            grad_inf_norm: best_g,
            iterations: *total_iters,
            converged,
            hessian: None,
        });
    }

    for _ in 0..4 {
        let Ok(ev_r) =
            prob.eval_reduced_smooth_cvar_with_eps(&theta_pol, alpha, target_eta, None, true)
        else {
            break;
        };
        let Some(h_r) = ev_r.hess else {
            break;
        };
        let g_r_inf = inf_norm(&ev_r.grad);
        if g_r_inf <= grad_tol {
            break;
        }
        let (step, dd, _) = compute_damped_newton_step(&ev_r.grad, &h_r);
        if !line_search_reduced_smooth_cvar(
            prob,
            alpha,
            target_eta,
            None,
            &mut theta_pol,
            ev_r.obj,
            g_r_inf,
            &step,
            dd,
            true,
        ) {
            break;
        }
        if let Ok((fc, gc, w_r)) =
            prob.eval_projected_smooth_cvar_joint(&theta_pol, alpha, target_eta, None)
            && fc.is_finite()
        {
            let gc_inf = inf_norm(&gc);
            if fc < best_f || (fc == best_f && gc_inf < best_g) {
                best_f = fc;
                best_g = gc_inf;
                best_z[..p_dim].copy_from_slice(&theta_pol);
                best_z[p_dim] = w_r;
            }
        }
    }
    let _ = best_f;
    let final_ev = prob.eval_obj_grad_hess(&best_z, require_hessian)?;
    let final_grad_inf = inf_norm(&final_ev.grad);
    let mut converged = solve_converged || final_grad_inf <= grad_tol;
    if !converged {
        let w_solve = prob
            .eval_reduced_smooth_cvar_with_eps(
                &best_z[..p_dim],
                alpha,
                solve_eta,
                solve_eps_ov,
                false,
            )?
            .w_star;
        let mut z_chk = Vec::with_capacity(p_dim + 1);
        z_chk.extend_from_slice(&best_z[..p_dim]);
        z_chk.push(w_solve);
        let ev_chk =
            prob.eval_obj_grad_hess_with_overrides(&z_chk, true, Some(solve_eta), solve_eps_ov)?;
        let hess_chk = ev_chk.hess.as_ref().expect("joint Hessian requested");
        let g_chk_inf = inf_norm(&ev_chk.grad);
        let h_ww = hess_chk[(p_dim, p_dim)];
        let w_step_tol = grad_tol.max(1e-12) * (1.0 + z_chk[p_dim].abs());
        let w_ok = h_ww.is_finite()
            && (h_ww <= 0.0 || ev_chk.grad[p_dim].abs() <= w_step_tol * h_ww.min(1.0));
        converged = (g_chk_inf <= grad_tol && w_ok)
            || check_dense_cvar_joint_floor(
                prob,
                &z_chk,
                &ev_chk,
                hess_chk,
                feat_sens,
                alpha,
                solve_eta,
                loss_scale,
                solve_eps,
                solve_eps_ov,
                grad_tol,
                Some((alpha, solve_eta)),
            );
    }
    Ok(ConvexSolveOutput {
        z_star: best_z,
        grad_inf_norm: final_grad_inf,
        iterations: *total_iters,
        converged,
        hessian: if require_hessian { final_ev.hess } else { None },
    })
}

fn solve_smooth_cvar_signature_problem(
    prob: &ConvexSignatureProblem<'_>,
    alpha: f64,
    target_eta: f64,
    require_hessian: bool,
) -> Result<ConvexSolveOutput, DeepHedgingError> {
    let (p_dim, dim) = (prob.theta_dim, prob.total_opt_dim());
    let (grad_tol, max_iters) = (prob.config.grad_tol, prob.config.max_newton_iters);
    let mut theta = vec![0.0_f64; p_dim];

    let loss_scale = smooth_cvar_loss_scale(prob);
    let eta_ulp_floor = smooth_cvar_eta_ulp_floor(loss_scale);
    let sub_ulp_eta = target_eta < eta_ulp_floor;
    let solve_eta = target_eta.max(eta_ulp_floor);

    let target_eps = prob.config.friction.smoothing_eps;
    let has_prop = prob.has_proportional_cost();
    let sub_ulp_eps = has_prop && !require_hessian && target_eps < EPS_ULP_FLOOR;
    let solve_eps = if sub_ulp_eps {
        EPS_ULP_FLOOR
    } else {
        target_eps
    };
    let solve_eps_ov = (solve_eps != target_eps).then_some(solve_eps);
    let sub_ulp = sub_ulp_eta || sub_ulp_eps;

    let mut etas = Vec::new();
    let warm_start_eta = 1e-2 * loss_scale;
    if solve_eta < 0.5 * warm_start_eta {
        let mut cur = warm_start_eta;
        while cur > solve_eta * 1.25 && etas.len() < 32 {
            etas.push(cur);
            cur *= 0.2;
        }
    }
    etas.push(solve_eta);

    let eps_schedule = build_eps_schedule(has_prop, solve_eps);
    let feat_sens = prob.feature_sens();
    let use_matrix_free = !require_hessian && dim > prob.config.lbfgs_dim_threshold;
    let mut total_iters = 0usize;

    let mut stages: Vec<(f64, f64)> = Vec::new();
    if has_prop && solve_eps < 1e-4 {
        let fric_scale = (prob.n_steps * prob.asset_dim) as f64 * prob.max_prop_coeff();
        let eta_per_eps = loss_scale.max(2.0 * fric_scale).max(1.0);
        let tau_min = (solve_eta / eta_per_eps).min(solve_eps);
        let mut tau = 1e-2_f64;
        while tau > tau_min * 1.25 && stages.len() < 32 {
            let eta_s = (tau * eta_per_eps).max(solve_eta);
            let eps_s = tau.max(solve_eps);
            if stages.last().copied() != Some((eta_s, eps_s)) {
                stages.push((eta_s, eps_s));
            }
            tau *= 0.2;
        }
        if stages.last().copied() != Some((solve_eta, solve_eps)) {
            stages.push((solve_eta, solve_eps));
        }
    } else {
        let n_stages = etas.len().max(eps_schedule.len());
        stages.reserve(n_stages);
        for i in 0..n_stages {
            let eta = etas[i.min(etas.len() - 1)];
            let eps_stage = eps_schedule[i.min(eps_schedule.len() - 1)];
            stages.push((eta, eps_stage));
        }
    }

    if use_matrix_free {
        let mut prev_eps = stages[0].1;
        for (idx, &(eta, eps_stage)) in stages.iter().enumerate() {
            let is_final = idx + 1 == stages.len();
            let stage_tol = if is_final {
                grad_tol
            } else {
                (grad_tol * 1e2).clamp(1e-7, 1e-3)
            };
            let eps_ov = (eps_stage != target_eps).then_some(eps_stage);
            let mut conv_l = false;
            if idx == 0 || eps_stage != prev_eps {
                let lbfgs_max = if is_final { 50 } else { 35 };
                let (it_l, c_l) = run_reduced_smooth_cvar_lbfgs(
                    prob, alpha, eta, eps_ov, loss_scale, &mut theta, lbfgs_max, stage_tol,
                )?;
                total_iters = total_iters.saturating_add(it_l);
                conv_l = c_l;
            }
            prev_eps = eps_stage;
            if !conv_l {
                let nk_max = if is_final { max_iters.max(40) } else { 40 };
                let (it_nk, _, _) = run_reduced_smooth_cvar_newton_krylov(
                    prob, alpha, eta, eps_ov, loss_scale, &feat_sens, &mut theta, stage_tol, nk_max,
                )?;
                total_iters = total_iters.saturating_add(it_nk);
            }
        }

        let mf = prob.eval_matrix_free_reduced_cvar(&theta, alpha, solve_eta, solve_eps_ov)?;
        let mut z = Vec::with_capacity(dim);
        z.extend_from_slice(&theta);
        z.push(mf.w_star);
        let grad_solve_inf = inf_norm(&mf.grad).max(mf.d_obj_dw.abs());
        let solve_conv = check_matrix_free_cvar_joint_floor(
            prob,
            &theta,
            &mf,
            alpha,
            solve_eta,
            solve_eps,
            loss_scale,
            &feat_sens,
            grad_tol,
            Some((alpha, solve_eta)),
        );

        if !sub_ulp {
            return Ok(ConvexSolveOutput {
                z_star: z,
                grad_inf_norm: grad_solve_inf,
                iterations: total_iters,
                converged: solve_conv,
                hessian: None,
            });
        }
        return polish_smooth_cvar_sub_ulp(
            prob,
            &z,
            alpha,
            target_eta,
            solve_eta,
            solve_eps,
            solve_eps_ov,
            loss_scale,
            &feat_sens,
            grad_tol,
            solve_conv,
            &mut total_iters,
            true,
            false,
        );
    }

    let run_reduced_newton = |eta: f64,
                              eps_ov: Option<f64>,
                              theta: &mut [f64],
                              stage_tol: f64,
                              stage_max: usize|
     -> Result<(usize, f64, bool), DeepHedgingError> {
        let eps_cur = eps_ov.unwrap_or(target_eps);
        let (mut last_g_inf, mut it_used, mut stage_conv) = (f64::INFINITY, 0usize, false);
        let mut consec_sd = 0usize;
        for iter in 0..stage_max {
            it_used = iter;
            let mf = prob.eval_matrix_free_reduced_cvar(theta, alpha, eta, eps_ov)?;
            last_g_inf = inf_norm(&mf.grad);
            if last_g_inf <= stage_tol {
                stage_conv = true;
                break;
            }
            let whitened = (eta < 1e-5 * loss_scale && eps_cur >= 1e-6)
                .then(|| prob.solve_dense_cvar_reduced_whitened(&mf, &mf.grad))
                .flatten();
            let (step, dir_deriv, used_sd, exact_dec_sq, dense_hess) =
                if let Some((s_vec, dec_sq)) = whitened {
                    if dec_sq > 0.0 {
                        (DVector::from_vec(s_vec), -dec_sq, false, Some(dec_sq), None)
                    } else {
                        let mut h = DMatrix::<f64>::zeros(p_dim, p_dim);
                        prob.assemble_pathwise_hessian(&mf.eval, &mf.a_w, &mut h);
                        prob.assemble_oce_hessian(&mf.eval, &mf.oce_op, &mut h);
                        let (s, dd, sd) = compute_damped_newton_step(&mf.grad, &h);
                        (s, dd, sd, None, Some(h))
                    }
                } else {
                    let mut h = DMatrix::<f64>::zeros(p_dim, p_dim);
                    prob.assemble_pathwise_hessian(&mf.eval, &mf.a_w, &mut h);
                    prob.assemble_oce_hessian(&mf.eval, &mf.oce_op, &mut h);
                    let (s, dd, sd) = compute_damped_newton_step(&mf.grad, &h);
                    (s, dd, sd, None, Some(h))
                };
            let mut accepted = line_search_reduced_smooth_cvar(
                prob, alpha, eta, eps_ov, theta, mf.obj, last_g_inf, &step, dir_deriv, false,
            );
            if accepted {
                consec_sd = 0;
            } else if !used_sd && last_g_inf > 0.0 && consec_sd < 3 {
                let sd = DVector::from_fn(p_dim, |i, _| -mf.grad[i] / last_g_inf);
                let sd_dd: f64 = mf.grad.iter().zip(sd.iter()).map(|(&g, &d)| g * d).sum();
                accepted = line_search_reduced_smooth_cvar(
                    prob, alpha, eta, eps_ov, theta, mf.obj, last_g_inf, &sd, sd_dd, true,
                );
                if accepted {
                    consec_sd += 1;
                }
            }
            if !accepted {
                let delta_scale = prob.max_abs_delta(theta);
                let (caps, obj_scale) = prob.smooth_cvar_grad_caps(
                    &coord_sens_from_g_paths(&mf.eval.g_paths, prob.theta_dim),
                    &feat_sens,
                    alpha,
                    eta,
                    loss_scale,
                    eps_cur,
                    delta_scale,
                    stage_tol,
                    false,
                );
                stage_conv = if let Some(dec_sq) = exact_dec_sq {
                    is_step_at_machine_floor(
                        theta,
                        &mf.grad,
                        step.as_slice(),
                        Some(dec_sq),
                        stage_tol,
                        &caps,
                        obj_scale,
                        None,
                    )
                } else {
                    let h = dense_hess.expect("dense reduced Hessian assembled");
                    is_newton_step_at_machine_floor(
                        theta, &mf.grad, &h, stage_tol, &caps, obj_scale, None,
                    )
                };
                break;
            }
        }
        Ok((it_used, last_g_inf, stage_conv))
    };

    let mut prev_eps = stages[0].1;
    for (idx, &(eta, eps_stage)) in stages.iter().enumerate() {
        let is_final = idx + 1 == stages.len();
        let stage_tol = if is_final {
            grad_tol
        } else {
            (grad_tol * 1e2).clamp(1e-7, 1e-3)
        };
        let stage_max = if is_final { max_iters } else { 45 };
        let eps_ov = (eps_stage != target_eps).then_some(eps_stage);
        if p_dim > 64 && has_prop && eps_stage < 1e-4 && eps_stage != prev_eps {
            let (it_l, _) = run_reduced_smooth_cvar_lbfgs(
                prob, alpha, eta, eps_ov, loss_scale, &mut theta, 35, stage_tol,
            )?;
            total_iters = total_iters.saturating_add(it_l);
        }
        prev_eps = eps_stage;
        let (it, _, stage_conv) =
            run_reduced_newton(eta, eps_ov, &mut theta, stage_tol, stage_max)?;
        total_iters = total_iters.saturating_add(it);
        if is_final && !stage_conv {
            let (lit, _) = run_reduced_smooth_cvar_lbfgs(
                prob, alpha, eta, eps_ov, loss_scale, &mut theta, 200, grad_tol,
            )?;
            total_iters = total_iters.saturating_add(lit);
            let (pit, _, _) = run_reduced_newton(eta, eps_ov, &mut theta, grad_tol, 25)?;
            total_iters = total_iters.saturating_add(pit);
        }
    }

    let w_star = prob
        .eval_reduced_smooth_cvar_with_eps(&theta, alpha, solve_eta, solve_eps_ov, false)?
        .w_star;
    let mut z = Vec::with_capacity(dim);
    z.extend_from_slice(&theta);
    z.push(w_star);

    let check_w_converged = |z_vec: &[f64], grad: &[f64], hess: &DMatrix<f64>| -> bool {
        let h_ww = hess[(p_dim, p_dim)];
        let w_step_tol = grad_tol.max(1e-12) * (1.0 + z_vec[p_dim].abs());
        h_ww.is_finite() && (h_ww <= 0.0 || grad[p_dim].abs() <= w_step_tol * h_ww.min(1.0))
    };

    let polish_tol = if require_hessian {
        grad_tol.min(1e-14)
    } else {
        grad_tol
    };
    let (mut last_grad_inf, mut solve_converged, mut last_hess) = (f64::INFINITY, false, None);
    let mut best_z = z.clone();
    let (mut best_g_inf, mut best_f) = (f64::INFINITY, f64::INFINITY);
    let f_tie_tol = |a: f64, b: f64| 64.0 * f64::EPSILON * (1.0 + a.abs().min(b.abs()));
    for polish in 0..16 {
        let ev = prob.eval_obj_grad_hess_with_overrides(&z, true, Some(solve_eta), solve_eps_ov)?;
        let hess = ev.hess.as_ref().expect("joint Hessian requested");
        last_grad_inf = inf_norm(&ev.grad);
        if !ev.obj.is_finite() || !last_grad_inf.is_finite() {
            return Err(DeepHedgingError::NonFinite("Newton objective or gradient"));
        }
        if ev.obj < best_f
            || (ev.obj <= best_f + f_tie_tol(best_f, ev.obj) && last_grad_inf < best_g_inf)
        {
            best_f = best_f.min(ev.obj);
            best_g_inf = last_grad_inf;
            best_z.copy_from_slice(&z);
        }
        let w_ok = check_w_converged(&z, &ev.grad, hess);
        if last_grad_inf <= polish_tol && w_ok {
            solve_converged = true;
            last_hess = ev.hess;
            break;
        }
        let h_ww = hess[(p_dim, p_dim)];
        if !h_ww.is_finite() || h_ww <= 0.0 {
            solve_converged = (last_grad_inf <= grad_tol && w_ok)
                || check_dense_cvar_joint_floor(
                    prob,
                    &z,
                    &ev,
                    hess,
                    &feat_sens,
                    alpha,
                    solve_eta,
                    loss_scale,
                    solve_eps,
                    solve_eps_ov,
                    grad_tol,
                    Some((alpha, solve_eta)),
                );
            last_hess = ev.hess;
            break;
        }
        let at_floor = check_dense_cvar_joint_floor(
            prob,
            &z,
            &ev,
            hess,
            &feat_sens,
            alpha,
            solve_eta,
            loss_scale,
            solve_eps,
            solve_eps_ov,
            grad_tol,
            None,
        );
        if !require_hessian
            && (at_floor
                || check_dense_cvar_joint_floor(
                    prob,
                    &z,
                    &ev,
                    hess,
                    &feat_sens,
                    alpha,
                    solve_eta,
                    loss_scale,
                    solve_eps,
                    solve_eps_ov,
                    grad_tol,
                    Some((alpha, solve_eta)),
                ))
        {
            solve_converged = true;
            last_hess = ev.hess;
            break;
        }
        let (step, dir_deriv) = if solve_eta < 1e-5 * loss_scale
            && solve_eps >= 1e-6
            && let Some((s_joint, dec_sq)) = prob.solve_dense_cvar_joint_whitened(
                &z,
                alpha,
                solve_eta,
                solve_eps_ov,
                &ev.grad,
                Some(hess),
            )
            && dec_sq > 0.0
        {
            (DVector::from_vec(s_joint), -dec_sq)
        } else {
            let (s, dd, _) = compute_damped_newton_step(&ev.grad, hess);
            (s, dd)
        };

        let mut z_next = vec![0.0_f64; dim];
        let mut accepted = false;
        if step.iter().all(|v| v.is_finite()) && dir_deriv.is_finite() && dir_deriv < 0.0 {
            let mut step_alpha = 1.0_f64;
            for _ in 0..52 {
                let mut moved = false;
                for j in 0..dim {
                    let nj = z[j] + step_alpha * step[j];
                    moved |= nj != z[j];
                    z_next[j] = nj;
                }
                if !moved {
                    break;
                }
                if let Ok(cand_ev) = prob.eval_obj_grad_hess_with_overrides(
                    &z_next,
                    false,
                    Some(solve_eta),
                    solve_eps_ov,
                ) && cand_ev.obj.is_finite()
                {
                    let g_cand_inf = inf_norm(&cand_ev.grad);
                    let armijo_ok = !at_floor
                        && cand_ev.obj < ev.obj
                        && cand_ev.obj <= ev.obj + 1e-4 * step_alpha * dir_deriv;
                    let near_opt_ok = cand_ev.obj <= ev.obj + f_tie_tol(ev.obj, cand_ev.obj)
                        && (g_cand_inf < 0.95 * last_grad_inf
                            || (!w_ok
                                && cand_ev.grad[p_dim].abs() < 0.95 * ev.grad[p_dim].abs()
                                && g_cand_inf <= grad_tol));
                    if armijo_ok || near_opt_ok {
                        z.copy_from_slice(&z_next);
                        accepted = true;
                        break;
                    }
                }
                step_alpha *= 0.5;
            }

            if !accepted {
                // Curved projection onto the optimal valley floor w*(theta + a * d_theta).
                let dd_theta: f64 = (0..p_dim).map(|j| ev.grad[j] * step[j]).sum();
                let mut theta_cand = vec![0.0_f64; p_dim];
                let mut step_alpha = 1.0_f64;
                for _ in 0..52 {
                    let mut moved = false;
                    for j in 0..p_dim {
                        let nj = z[j] + step_alpha * step[j];
                        moved |= nj != z[j];
                        theta_cand[j] = nj;
                    }
                    if !moved {
                        break;
                    }
                    if let Ok((fc, g_cand, w_cand)) = prob.eval_projected_smooth_cvar_joint(
                        &theta_cand,
                        alpha,
                        solve_eta,
                        solve_eps_ov,
                    ) && fc.is_finite()
                    {
                        let g_cand_inf = inf_norm(&g_cand);
                        if fc < best_f
                            || (fc <= best_f + f_tie_tol(best_f, fc) && g_cand_inf < best_g_inf)
                        {
                            best_f = best_f.min(fc);
                            best_g_inf = g_cand_inf;
                            best_z[..p_dim].copy_from_slice(&theta_cand);
                            best_z[p_dim] = w_cand;
                        }
                        let armijo_ref = if dd_theta.is_finite() && dd_theta < 0.0 {
                            dd_theta
                        } else {
                            dir_deriv
                        };
                        let armijo_ok = !at_floor
                            && fc < ev.obj
                            && fc <= ev.obj + 1e-4 * step_alpha * armijo_ref;
                        let near_opt_ok = fc <= ev.obj + f_tie_tol(ev.obj, fc)
                            && (g_cand_inf < 0.95 * last_grad_inf
                                || (!w_ok
                                    && g_cand[p_dim].abs() < 0.95 * ev.grad[p_dim].abs()
                                    && g_cand_inf <= grad_tol));
                        if armijo_ok || near_opt_ok {
                            z[..p_dim].copy_from_slice(&theta_cand);
                            z[p_dim] = w_cand;
                            accepted = true;
                            break;
                        }
                    }
                    step_alpha *= 0.5;
                }
                if !accepted && !at_floor && dd_theta.is_finite() && dd_theta < 0.0 {
                    let step_theta = DVector::from_column_slice(&step.as_slice()[..p_dim]);
                    let mut theta_zoom = z[..p_dim].to_vec();
                    if line_search_reduced_smooth_cvar(
                        prob,
                        alpha,
                        solve_eta,
                        solve_eps_ov,
                        &mut theta_zoom,
                        ev.obj,
                        last_grad_inf,
                        &step_theta,
                        dd_theta,
                        true,
                    ) && let Ok((fc, _, w_cand)) = prob.eval_projected_smooth_cvar_joint(
                        &theta_zoom,
                        alpha,
                        solve_eta,
                        solve_eps_ov,
                    ) && fc.is_finite()
                        && fc < ev.obj
                    {
                        z[..p_dim].copy_from_slice(&theta_zoom);
                        z[p_dim] = w_cand;
                        accepted = true;
                    }
                }
            }
        }

        if !accepted {
            if at_floor {
                for scale in [1.0_f64, 0.5, 2.0] {
                    let cand: Vec<f64> = z
                        .iter()
                        .zip(step.iter())
                        .map(|(&zi, &si)| zi + scale * si)
                        .collect();
                    if cand != z
                        && let Ok(cand_ev) = prob.eval_obj_grad_hess_with_overrides(
                            &cand,
                            false,
                            Some(solve_eta),
                            solve_eps_ov,
                        )
                        && cand_ev.obj.is_finite()
                        && cand_ev.obj <= ev.obj + f_tie_tol(ev.obj, cand_ev.obj)
                    {
                        let gc_inf = inf_norm(&cand_ev.grad);
                        if gc_inf < best_g_inf {
                            best_g_inf = gc_inf;
                            best_z = cand;
                        }
                    }
                }
                if best_g_inf > grad_tol && dim <= 64 {
                    // Greedy best-coordinate 1-ULP binary64 lattice snap when Newton step is
                    // O(1 ULP) at sharp O(1/eta) curvature.
                    for _ in 0..4 {
                        let mut improved = false;
                        let mut next_best_g = best_g_inf;
                        let mut next_best_j = 0usize;
                        let mut next_best_val = 0.0_f64;
                        let mut cand = best_z.clone();
                        for j in 0..dim {
                            let orig = cand[j];
                            for nudged in [orig.next_up(), orig.next_down()] {
                                cand[j] = nudged;
                                if let Ok(cand_ev) = prob.eval_obj_grad_hess_with_overrides(
                                    &cand,
                                    false,
                                    Some(solve_eta),
                                    solve_eps_ov,
                                ) && cand_ev.obj.is_finite()
                                    && cand_ev.obj <= best_f + f_tie_tol(best_f, cand_ev.obj)
                                {
                                    let gc_inf = inf_norm(&cand_ev.grad);
                                    if gc_inf < next_best_g {
                                        next_best_g = gc_inf;
                                        next_best_j = j;
                                        next_best_val = nudged;
                                        improved = true;
                                    }
                                }
                            }
                            cand[j] = orig;
                        }
                        if !improved {
                            break;
                        }
                        best_g_inf = next_best_g;
                        best_z[next_best_j] = next_best_val;
                    }
                }
            }
            if let Ok((fc, gc, w_re)) =
                prob.eval_projected_smooth_cvar_joint(&z[..p_dim], alpha, solve_eta, solve_eps_ov)
                && fc.is_finite()
                && fc <= best_f + f_tie_tol(best_f, fc)
            {
                let gc_inf = inf_norm(&gc);
                if gc_inf < best_g_inf {
                    best_g_inf = gc_inf;
                    best_z[..p_dim].copy_from_slice(&z[..p_dim]);
                    best_z[p_dim] = w_re;
                }
            }
            if best_g_inf < last_grad_inf {
                z.copy_from_slice(&best_z);
            }
            last_hess = None;
            break;
        }
        if polish + 1 == 16 {
            last_hess = None;
        }
    }

    if last_hess.is_none() {
        let ev = prob.eval_obj_grad_hess_with_overrides(&z, true, Some(solve_eta), solve_eps_ov)?;
        let hess = ev.hess.as_ref().expect("joint Hessian requested");
        last_grad_inf = inf_norm(&ev.grad);
        solve_converged = (last_grad_inf <= grad_tol && check_w_converged(&z, &ev.grad, hess))
            || check_dense_cvar_joint_floor(
                prob,
                &z,
                &ev,
                hess,
                &feat_sens,
                alpha,
                solve_eta,
                loss_scale,
                solve_eps,
                solve_eps_ov,
                grad_tol,
                Some((alpha, solve_eta)),
            );
        last_hess = ev.hess;
    }

    if !sub_ulp {
        return Ok(ConvexSolveOutput {
            z_star: z,
            grad_inf_norm: last_grad_inf,
            iterations: total_iters,
            converged: solve_converged,
            hessian: if require_hessian { last_hess } else { None },
        });
    }
    polish_smooth_cvar_sub_ulp(
        prob,
        &z,
        alpha,
        target_eta,
        solve_eta,
        solve_eps,
        solve_eps_ov,
        loss_scale,
        &feat_sens,
        grad_tol,
        solve_converged,
        &mut total_iters,
        false,
        require_hessian,
    )
}

pub(in crate::deep_and_signature_hedging) fn solve_convex_signature_problem(
    prob: &ConvexSignatureProblem<'_>,
    require_hessian: bool,
) -> Result<ConvexSolveOutput, DeepHedgingError> {
    if let OceRiskMeasure::SmoothCvar {
        alpha,
        smoothing_eta,
    } = prob.config.risk_measure
    {
        return solve_smooth_cvar_signature_problem(prob, alpha, smoothing_eta, require_hessian);
    }

    let dim = prob.total_opt_dim();
    let (grad_tol, max_iters) = (prob.config.grad_tol, prob.config.max_newton_iters);
    let mut z = vec![0.0_f64; dim];
    let target_eps = prob.config.friction.smoothing_eps;
    let has_prop = prob.has_proportional_cost();
    let sub_ulp_eps = has_prop && !require_hessian && target_eps < EPS_ULP_FLOOR;
    let solve_eps = if sub_ulp_eps {
        EPS_ULP_FLOOR
    } else {
        target_eps
    };
    let feat_sens = prob.feature_sens();

    let run_lbfgs = |x: &mut [f64],
                     max_it: usize,
                     stage_tol: f64,
                     eps_override: Option<f64>|
     -> Result<(usize, f64, bool), DeepHedgingError> {
        let precond = prob.build_lbfgs_preconditioner(x, eps_override, None)?;
        run_preconditioned_lbfgs(x, &precond, max_it, stage_tol, 32, |cand| {
            let ev = prob.eval_obj_grad_hess_with_overrides(cand, false, None, eps_override)?;
            Ok((ev.obj, ev.grad))
        })
    };

    if !require_hessian && dim > prob.config.lbfgs_dim_threshold {
        let schedule = build_eps_schedule(has_prop, solve_eps);
        let (mut total_it, mut g_inf, mut solve_conv) = (0usize, f64::INFINITY, false);
        for (idx, &eps_stage) in schedule.iter().enumerate() {
            let is_final = idx + 1 == schedule.len();
            let stage_tol = if is_final {
                grad_tol
            } else {
                (grad_tol * 1e2).clamp(1e-5, 1e-4)
            };
            let ov = (eps_stage != target_eps).then_some(eps_stage);
            let lbfgs_max = if is_final { 70 } else { 50 };
            let (it1, g1, c1) = run_lbfgs(&mut z, lbfgs_max, stage_tol, ov)?;
            total_it = total_it.saturating_add(it1);
            g_inf = g1;
            solve_conv = c1;
            if !solve_conv {
                let nk_max = if is_final { max_iters.max(40) } else { 15 };
                let (it2, g2, c2) = run_matrix_free_convex_newton_krylov(
                    prob, ov, &feat_sens, &mut z, stage_tol, nk_max,
                )?;
                total_it = total_it.saturating_add(it2);
                g_inf = g2;
                solve_conv = c2;
            }
        }
        if sub_ulp_eps {
            let ev_init = prob.eval_obj_grad_hess(&z, false)?;
            let mut best_f = ev_init.obj;
            let mut best_g = inf_norm(&ev_init.grad);
            let mut best_z = z.clone();
            let mut z_pol = z.clone();
            let (it_p, _, _) = run_matrix_free_convex_newton_krylov(
                prob, None, &feat_sens, &mut z_pol, grad_tol, 6,
            )?;
            total_it = total_it.saturating_add(it_p);
            if let Ok(ev_c) = prob.eval_obj_grad_hess(&z_pol, false)
                && ev_c.obj.is_finite()
            {
                let gc_inf = inf_norm(&ev_c.grad);
                if ev_c.obj < best_f || (ev_c.obj == best_f && gc_inf < best_g) {
                    best_f = ev_c.obj;
                    best_g = gc_inf;
                    best_z = z_pol;
                }
            }
            let _ = best_f;
            return Ok(ConvexSolveOutput {
                z_star: best_z,
                grad_inf_norm: best_g,
                iterations: total_it,
                converged: solve_conv || best_g <= grad_tol,
                hessian: None,
            });
        }
        return Ok(ConvexSolveOutput {
            z_star: z,
            grad_inf_norm: g_inf,
            iterations: total_it,
            converged: solve_conv,
            hessian: None,
        });
    }

    let at_friction_floor = |z_vec: &[f64],
                             grad: &[f64],
                             hess: &DMatrix<f64>,
                             stage_tol: f64,
                             eps_cur: f64|
     -> bool {
        let delta_scale = prob.max_abs_delta(z_vec);
        let Some((caps, friction_scale)) =
            prob.friction_grad_caps(&feat_sens, eps_cur, delta_scale, stage_tol)
        else {
            return false;
        };
        is_newton_step_at_machine_floor(z_vec, grad, hess, stage_tol, &caps, friction_scale, None)
    };

    type NewtonStageResult = Result<(usize, f64, bool, Option<DMatrix<f64>>), DeepHedgingError>;
    let run_newton_stage = |z_vec: &mut [f64],
                            stage_tol: f64,
                            stage_max: usize,
                            eps_override: Option<f64>,
                            stop_on_kink_stall: bool|
     -> NewtonStageResult {
        let eps_cur = eps_override.unwrap_or(target_eps);
        let (mut iters, mut converged, mut last_grad_inf, mut last_hess) =
            (0usize, false, f64::INFINITY, None);
        let mut prev_grad_inf = f64::INFINITY;
        for iter in 0..stage_max {
            iters = iter;
            let ev = prob.eval_obj_grad_hess_with_overrides(z_vec, true, None, eps_override)?;
            let hess = ev.hess.expect("Hessian requested");
            last_grad_inf = inf_norm(&ev.grad);
            if !ev.obj.is_finite() || !last_grad_inf.is_finite() {
                return Err(DeepHedgingError::NonFinite("Newton objective or gradient"));
            }
            if last_grad_inf <= stage_tol {
                converged = true;
                last_hess = Some(hess);
                break;
            }
            if stop_on_kink_stall && iter >= 2 && last_grad_inf > 0.5 * prev_grad_inf {
                break;
            }
            prev_grad_inf = last_grad_inf;
            let at_floor = at_friction_floor(z_vec, &ev.grad, &hess, stage_tol, eps_cur);
            let (step, dir_deriv, used_sd) = compute_damped_newton_step(&ev.grad, &hess);
            let mut accepted = line_search_secant_zoom(
                z_vec,
                ev.obj,
                last_grad_inf,
                &step,
                dir_deriv,
                false,
                |cand| {
                    let c_ev = prob
                        .eval_obj_grad_hess_with_overrides(cand, false, None, eps_override)
                        .ok()?;
                    Some((c_ev.obj, c_ev.grad))
                },
            );
            if !accepted && !used_sd && last_grad_inf > 0.0 {
                let sd = DVector::from_fn(dim, |i, _| -ev.grad[i] / last_grad_inf);
                let sd_dd: f64 = ev.grad.iter().zip(sd.iter()).map(|(&g, &d)| g * d).sum();
                accepted = line_search_secant_zoom(
                    z_vec,
                    ev.obj,
                    last_grad_inf,
                    &sd,
                    sd_dd,
                    true,
                    |cand| {
                        let c_ev = prob
                            .eval_obj_grad_hess_with_overrides(cand, false, None, eps_override)
                            .ok()?;
                        Some((c_ev.obj, c_ev.grad))
                    },
                );
            }
            if !accepted {
                if at_floor || (last_grad_inf <= stage_tol * 100.0 && eps_override.is_none()) {
                    converged = true;
                    last_hess = Some(hess);
                }
                break;
            }
        }
        Ok((iters, last_grad_inf, converged, last_hess))
    };

    let mut total_iters = 0usize;
    if has_prop && target_eps < 1e-4 {
        let mut z_probe = z.clone();
        let (p_it, p_g, p_conv, p_hess) = run_newton_stage(&mut z_probe, grad_tol, 12, None, true)?;
        if p_conv {
            return Ok(ConvexSolveOutput {
                z_star: z_probe,
                grad_inf_norm: p_g,
                iterations: p_it,
                converged: true,
                hessian: p_hess,
            });
        }
    }

    let schedule = build_eps_schedule(has_prop, solve_eps);
    let (mut last_grad_inf, mut solve_converged, mut last_hess) = (f64::INFINITY, false, None);
    for (idx, &eps_stage) in schedule.iter().enumerate() {
        let is_final = idx + 1 == schedule.len();
        let stage_tol = if is_final {
            grad_tol
        } else {
            (grad_tol * 1e4).clamp(1e-5, 1e-3)
        };
        let stage_max = if is_final { max_iters } else { 25 };
        let ov = (eps_stage != target_eps).then_some(eps_stage);
        let (it, g, conv, h) = run_newton_stage(&mut z, stage_tol, stage_max, ov, false)?;
        total_iters = total_iters.saturating_add(it);
        if is_final {
            last_grad_inf = g;
            solve_converged = conv;
            last_hess = h;
            if !solve_converged {
                let (l_it, g_l, c_l) = run_lbfgs(&mut z, 300, grad_tol, ov)?;
                total_iters = total_iters.saturating_add(l_it);
                last_grad_inf = g_l;
                solve_converged = c_l;
                last_hess = None;
                if !solve_converged {
                    let (p_it, g_p, c_p, h_p) =
                        run_newton_stage(&mut z, grad_tol, max_iters, ov, false)?;
                    total_iters = total_iters.saturating_add(p_it);
                    last_grad_inf = g_p;
                    solve_converged = c_p;
                    last_hess = h_p;
                }
            }
        }
    }

    if sub_ulp_eps {
        let ev_init = prob.eval_obj_grad_hess(&z, false)?;
        let mut best_f = ev_init.obj;
        let mut best_g = inf_norm(&ev_init.grad);
        let mut best_z = z.clone();
        let mut z_pol = z.clone();
        let (p_it, _, _, _) = run_newton_stage(&mut z_pol, grad_tol, 10, None, false)?;
        total_iters = total_iters.saturating_add(p_it);
        if let Ok(ev_c) = prob.eval_obj_grad_hess(&z_pol, false)
            && ev_c.obj.is_finite()
        {
            let gc_inf = inf_norm(&ev_c.grad);
            if ev_c.obj < best_f || (ev_c.obj == best_f && gc_inf < best_g) {
                best_f = ev_c.obj;
                best_g = gc_inf;
                best_z = z_pol;
            }
        }
        let _ = best_f;
        return Ok(ConvexSolveOutput {
            z_star: best_z,
            grad_inf_norm: best_g,
            iterations: total_iters,
            converged: solve_converged || best_g <= grad_tol,
            hessian: None,
        });
    }

    if last_hess.is_none() && (require_hessian || !solve_converged) {
        let ev = prob.eval_obj_grad_hess(&z, true)?;
        let hess = ev.hess.expect("Hessian requested");
        last_grad_inf = inf_norm(&ev.grad);
        solve_converged = last_grad_inf <= grad_tol
            || at_friction_floor(&z, &ev.grad, &hess, grad_tol, target_eps);
        last_hess = Some(hess);
    }
    Ok(ConvexSolveOutput {
        z_star: z,
        grad_inf_norm: last_grad_inf,
        iterations: total_iters,
        converged: solve_converged,
        hessian: last_hess,
    })
}
