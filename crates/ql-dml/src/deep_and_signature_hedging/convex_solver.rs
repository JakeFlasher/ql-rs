//! Globally convex path-signature optimization: safeguarded damped Newton,
//! smooth-CVaR and friction continuation, and matrix-free preconditioned
//! Newton-Krylov (block-tridiagonal PCG + low-rank Woodbury) polishing.

use super::{
    DeepHedgingError, HedgingPathBatch, OceRiskMeasure, SignatureFeatureLayout,
    SignatureHedgingConfig, SignaturePolicyMode, block_off_len, compute_path_features_f64, dim_err,
    evaluate_oce_risk_and_weights, smooth_abs_val_d1_d2, soft_box_val_d1_d2, softplus_val_d1_d2,
    solve_optimal_smooth_cvar_w,
};
use nalgebra::{DMatrix, DVector, DVectorView};
use ql_math::{ProjectedLbfgsConfig, minimize_lbfgsb};

const EPS_ULP_FLOOR: f64 = 4096.0 * f64::EPSILON;
const MAX_BLOCK_TRIDIAG_DIM: usize = 128;
const MAX_WOODBURY_RANK: usize = 1024;

#[inline]
fn add_sym_full_outer_lower(hess: &mut DMatrix<f64>, v: &[f64], scale: f64) {
    if scale == 0.0 {
        return;
    }
    let n = v.len();
    let nrows = hess.nrows();
    let data = hess.as_mut_slice();
    for col in 0..n {
        let vc = scale * v[col];
        if vc == 0.0 {
            continue;
        }
        let col_slice = &mut data[col * nrows + col..col * nrows + n];
        let v_slice = &v[col..n];
        for (dst, &vr) in col_slice.iter_mut().zip(v_slice) {
            *dst += vc * vr;
        }
    }
}

#[inline]
fn mirror_lower_to_upper(hess: &mut DMatrix<f64>, n: usize) {
    for col in 0..n {
        for row in (col + 1)..n {
            hess[(col, row)] = hess[(row, col)];
        }
    }
}

#[inline]
fn add_sym_mat_outer(mat: &mut DMatrix<f64>, off1: usize, off2: usize, v: &[f64], scale: f64) {
    if scale == 0.0 {
        return;
    }
    let n = v.len();
    if off1 == off2 {
        for a in 0..n {
            let va = scale * v[a];
            for b in a..n {
                let add = va * v[b];
                mat[(off1 + a, off1 + b)] += add;
                if a != b {
                    mat[(off1 + b, off1 + a)] += add;
                }
            }
        }
    } else {
        for a in 0..n {
            let va = scale * v[a];
            for b in 0..n {
                let add = va * v[b];
                mat[(off1 + a, off2 + b)] += add;
                mat[(off2 + b, off1 + a)] += add;
            }
        }
    }
}

#[inline]
fn add_rect_mat_outer(
    mat: &mut DMatrix<f64>,
    row_off: usize,
    v_row: &[f64],
    col_off: usize,
    v_col: &[f64],
    scale: f64,
) {
    if scale == 0.0 {
        return;
    }
    for (r, &vr) in v_row.iter().enumerate() {
        let sr = scale * vr;
        for (c, &vc) in v_col.iter().enumerate() {
            mat[(row_off + r, col_off + c)] += sr * vc;
        }
    }
}

#[inline]
fn add_rect_sym_outer(
    hess: &mut DMatrix<f64>,
    off1: usize,
    phi1: &[f64],
    off2: usize,
    phi2: &[f64],
    scale: f64,
) {
    if scale == 0.0 {
        return;
    }
    for (a, &p1) in phi1.iter().enumerate() {
        let pa = scale * p1;
        for (b, &p2) in phi2.iter().enumerate() {
            let add = pa * p2;
            hess[(off1 + a, off2 + b)] += add;
            hess[(off2 + b, off1 + a)] += add;
        }
    }
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn inf_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
}

#[inline]
fn coord_sens_from_g_paths(g_paths: &[Vec<f64>], p_dim: usize) -> Vec<f64> {
    let mut sens = vec![0.0_f64; p_dim];
    for gp in g_paths {
        for (s, &g) in sens.iter_mut().zip(gp.iter()) {
            *s = s.max(g.abs());
        }
    }
    sens
}

pub(super) struct ConvexSignatureProblem<'a> {
    pub(super) n_paths: usize,
    pub(super) n_steps: usize,
    pub(super) asset_dim: usize,
    pub(super) feature_dim: usize,
    pub(super) policy_mode: SignaturePolicyMode,
    pub(super) theta_dim: usize,
    pub(super) disc_payoffs: Vec<f64>,
    pub(super) dfs: Vec<f64>,
    pub(super) ds: Vec<Vec<Vec<f64>>>,
    pub(super) prop_coeff: Vec<Vec<Vec<f64>>>,
    pub(super) features: Vec<Vec<Vec<f64>>>,
    pub(super) config: &'a SignatureHedgingConfig,
}

struct ObjGradHess {
    obj: f64,
    grad: Vec<f64>,
    hess: Option<DMatrix<f64>>,
    coord_sens: Vec<f64>,
}

struct PathLossEval {
    losses: Vec<f64>,
    g_paths: Vec<Vec<f64>>,
    d_tridiag: Vec<Vec<f64>>,
    box_curv: Vec<Vec<f64>>,
}

struct ReducedSmoothCvarEval {
    obj: f64,
    grad: Vec<f64>,
    hess: Option<DMatrix<f64>>,
    w_star: f64,
}

enum OceHessOp {
    WeightedCov {
        weights: Vec<f64>,
        g_bar: Vec<f64>,
    },
    SmoothCvarReduced {
        active_paths: Vec<(usize, f64)>,
        g_bar: Vec<f64>,
        h_ww: f64,
    },
}

struct MatrixFreeEval {
    obj: f64,
    grad: Vec<f64>,
    w_star: f64,
    d_obj_dw: f64,
    a_w: Vec<f64>,
    eval: PathLossEval,
    oce_op: OceHessOp,
}

impl<'a> ConvexSignatureProblem<'a> {
    pub(super) fn new(
        batch: &HedgingPathBatch,
        payoffs: &[f64],
        layout: &SignatureFeatureLayout,
        config: &'a SignatureHedgingConfig,
    ) -> Result<Self, DeepHedgingError> {
        let (n_paths, m, d) = batch.validate()?;
        if payoffs.len() != n_paths {
            return Err(dim_err(
                n_paths,
                payoffs.len(),
                "ConvexSignatureProblem payoffs",
            ));
        }
        if payoffs.iter().any(|z| !z.is_finite()) {
            return Err(DeepHedgingError::NonFinite("payoffs"));
        }
        let (dfs, ds) = batch.discounted_increments_and_dfs();
        let disc_payoffs: Vec<f64> = payoffs.iter().map(|&z| dfs[m] * z).collect();
        if disc_payoffs.iter().any(|z| !z.is_finite()) {
            return Err(DeepHedgingError::NonFinite("payoffs"));
        }
        let mut prop_coeff = Vec::with_capacity(n_paths);
        let mut features = Vec::with_capacity(n_paths);
        for p in 0..n_paths {
            prop_coeff.push(
                (0..=m)
                    .map(|k| {
                        (0..d)
                            .map(|i| config.friction.prop_scale(i, batch.spots[p][k][i], dfs[k]))
                            .collect()
                    })
                    .collect(),
            );
            let pv = batch.variances.as_ref().map(|v| v[p].as_slice());
            features.push(compute_path_features_f64(
                layout,
                &batch.times,
                &batch.spots[p],
                pv,
                config.recurrent_inertia,
                config.policy_mode,
            )?);
        }
        let f_dim = layout.feature_dim;
        let theta_dim = match config.policy_mode {
            SignaturePolicyMode::TimeIndexed => m
                .saturating_sub(1)
                .checked_mul(d)
                .and_then(|v| v.checked_mul(f_dim))
                .and_then(|v| v.checked_add(d))
                .ok_or_else(|| {
                    DeepHedgingError::SignatureError(
                        "TimeIndexed parameter dimension overflow".into(),
                    )
                })?,
            SignaturePolicyMode::SharedWeights => d.checked_mul(f_dim).ok_or_else(|| {
                DeepHedgingError::SignatureError(
                    "SharedWeights parameter dimension overflow".into(),
                )
            })?,
        };
        Ok(Self {
            n_paths,
            n_steps: m,
            asset_dim: d,
            feature_dim: f_dim,
            policy_mode: config.policy_mode,
            theta_dim,
            disc_payoffs,
            dfs,
            ds,
            prop_coeff,
            features,
            config,
        })
    }

    #[inline]
    pub(super) fn has_cvar_w(&self) -> bool {
        matches!(self.config.risk_measure, OceRiskMeasure::SmoothCvar { .. })
    }

    #[inline]
    fn total_opt_dim(&self) -> usize {
        self.theta_dim + usize::from(self.has_cvar_w())
    }

    pub(super) fn eval_path_deltas(&self, theta: &[f64], p: usize, deltas_out: &mut [f64]) {
        let (d, f_dim) = (self.asset_dim, self.feature_dim);
        for k in 0..self.n_steps {
            let phi = &self.features[p][k];
            for i in 0..d {
                let (off, len) = block_off_len(self.policy_mode, k, i, d, f_dim);
                deltas_out[k * d + i] = if len == 1 {
                    theta[off]
                } else {
                    (0..len).map(|j| theta[off + j] * phi[j]).sum()
                };
            }
        }
    }

    /// Fast first-order path evaluation storing flat per-step `dl_dd` (`N * m * d`) without
    /// allocating per-path `g_paths` (`N * theta_dim`), then pulling back directly into `grad`.
    fn eval_losses_and_dl_dd(
        &self,
        theta: &[f64],
        eps_override: Option<f64>,
    ) -> Result<(Vec<f64>, Vec<f64>), DeepHedgingError> {
        let (d, m) = (self.asset_dim, self.n_steps);
        let fric = &self.config.friction;
        let (eps, has_quad, term_liq) = (
            eps_override.unwrap_or(fric.smoothing_eps),
            fric.has_quadratic(),
            fric.terminal_liquidation,
        );
        let limits = fric.position_limits.as_deref();
        let md = m * d;
        let mut losses = Vec::with_capacity(self.n_paths);
        let mut dl_dd_all = vec![0.0_f64; self.n_paths * md];
        let mut deltas = vec![0.0_f64; md];
        let mut tc_d1 = vec![0.0_f64; (m + 1) * d];
        let mut trade = vec![0.0_f64; d];

        for p in 0..self.n_paths {
            self.eval_path_deltas(theta, p, &mut deltas);
            let mut loss_p = self.disc_payoffs[p];
            for k in 0..=m {
                if k == m && !term_liq {
                    tc_d1[m * d..(m + 1) * d].fill(0.0);
                    continue;
                }
                for i in 0..d {
                    let cur = if k < m { deltas[k * d + i] } else { 0.0 };
                    let prev = if k > 0 { deltas[(k - 1) * d + i] } else { 0.0 };
                    let du = cur - prev;
                    trade[i] = du;
                    let c_ki = self.prop_coeff[p][k][i];
                    if c_ki > 0.0 {
                        let (val, d1, _) = smooth_abs_val_d1_d2(du, eps);
                        loss_p += c_ki * val;
                        tc_d1[k * d + i] = c_ki * d1;
                    } else {
                        tc_d1[k * d + i] = 0.0;
                    }
                }
                if has_quad {
                    let df_k = self.dfs[k];
                    for i in 0..d {
                        let mut row_dot = 0.0;
                        for j in 0..d {
                            row_dot += df_k * fric.quadratic_impact[i][j] * trade[j];
                        }
                        loss_p += 0.5 * trade[i] * row_dot;
                        tc_d1[k * d + i] += row_dot;
                    }
                }
            }
            let base = p * md;
            for k in 0..m {
                for i in 0..d {
                    let d_ki = deltas[k * d + i];
                    let ds_ki = self.ds[p][k][i];
                    loss_p -= d_ki * ds_ki;
                    let mut dl_dd = -ds_ki + tc_d1[k * d + i] - tc_d1[(k + 1) * d + i];
                    if let Some(lims) = limits {
                        let (bv, bd1, _) = soft_box_val_d1_d2(
                            d_ki,
                            lims[i],
                            fric.box_penalty_weight,
                            fric.box_penalty_smoothing,
                        );
                        loss_p += bv;
                        dl_dd += bd1;
                    }
                    dl_dd_all[base + k * d + i] = dl_dd;
                }
            }
            if !loss_p.is_finite() {
                return Err(DeepHedgingError::NonFinite("path loss in signature solver"));
            }
            losses.push(loss_p);
        }
        Ok((losses, dl_dd_all))
    }

    fn pullback_weighted_grad(&self, theta: &[f64], dl_dd_all: &[f64], a_w: &[f64]) -> Vec<f64> {
        let (p_dim, d, m, f_dim) = (
            self.theta_dim,
            self.asset_dim,
            self.n_steps,
            self.feature_dim,
        );
        let md = m * d;
        let reg = self.config.ridge_lambda;
        let mut grad: Vec<f64> = (0..p_dim).map(|j| reg * theta[j]).collect();
        for (p, &a_p) in a_w.iter().enumerate() {
            if a_p == 0.0 {
                continue;
            }
            let base = p * md;
            for k in 0..m {
                let phi = &self.features[p][k];
                for i in 0..d {
                    let w_ki = a_p * dl_dd_all[base + k * d + i];
                    if w_ki == 0.0 {
                        continue;
                    }
                    let (off, len) = block_off_len(self.policy_mode, k, i, d, f_dim);
                    if len == 1 {
                        grad[off] += w_ki;
                    } else {
                        for j in 0..len {
                            grad[off + j] += w_ki * phi[j];
                        }
                    }
                }
            }
        }
        grad
    }

    fn eval_paths_with_eps(
        &self,
        theta: &[f64],
        compute_hess: bool,
        eps_override: Option<f64>,
    ) -> Result<PathLossEval, DeepHedgingError> {
        let (p_dim, d, m, f_dim) = (
            self.theta_dim,
            self.asset_dim,
            self.n_steps,
            self.feature_dim,
        );
        let fric = &self.config.friction;
        let (eps, has_quad, term_liq) = (
            eps_override.unwrap_or(fric.smoothing_eps),
            fric.has_quadratic(),
            fric.terminal_liquidation,
        );
        let limits = fric.position_limits.as_deref();

        let mut losses = Vec::with_capacity(self.n_paths);
        let mut g_paths = Vec::with_capacity(self.n_paths);
        let mut d_tridiag = if compute_hess {
            Vec::with_capacity(self.n_paths)
        } else {
            Vec::new()
        };
        let mut box_curv = if compute_hess && limits.is_some() {
            Vec::with_capacity(self.n_paths)
        } else {
            Vec::new()
        };

        let mut deltas = vec![0.0_f64; m * d];
        let mut tc_d1 = vec![0.0_f64; (m + 1) * d];
        let mut trade = vec![0.0_f64; d];

        for p in 0..self.n_paths {
            self.eval_path_deltas(theta, p, &mut deltas);
            let mut loss_p = self.disc_payoffs[p];
            let mut path_d2 = if compute_hess {
                vec![0.0_f64; (m + 1) * d * d]
            } else {
                Vec::new()
            };
            let mut path_box_d2 = if compute_hess && limits.is_some() {
                vec![0.0_f64; m * d]
            } else {
                Vec::new()
            };

            for k in 0..=m {
                if k == m && !term_liq {
                    tc_d1[m * d..(m + 1) * d].fill(0.0);
                    continue;
                }
                for i in 0..d {
                    let cur = if k < m { deltas[k * d + i] } else { 0.0 };
                    let prev = if k > 0 { deltas[(k - 1) * d + i] } else { 0.0 };
                    let du = cur - prev;
                    trade[i] = du;
                    let c_ki = self.prop_coeff[p][k][i];
                    if c_ki > 0.0 {
                        let (val, d1, d2) = smooth_abs_val_d1_d2(du, eps);
                        loss_p += c_ki * val;
                        tc_d1[k * d + i] = c_ki * d1;
                        if compute_hess {
                            path_d2[k * d * d + i * d + i] += c_ki * d2;
                        }
                    } else {
                        tc_d1[k * d + i] = 0.0;
                    }
                }
                if has_quad {
                    let df_k = self.dfs[k];
                    for i in 0..d {
                        let mut row_dot = 0.0;
                        for j in 0..d {
                            let qij = df_k * fric.quadratic_impact[i][j];
                            row_dot += qij * trade[j];
                            if compute_hess {
                                path_d2[k * d * d + i * d + j] += qij;
                            }
                        }
                        loss_p += 0.5 * trade[i] * row_dot;
                        tc_d1[k * d + i] += row_dot;
                    }
                }
            }

            let mut g_p = vec![0.0_f64; p_dim];
            for k in 0..m {
                let phi = &self.features[p][k];
                for i in 0..d {
                    let d_ki = deltas[k * d + i];
                    let ds_ki = self.ds[p][k][i];
                    loss_p -= d_ki * ds_ki;
                    let mut dl_dd = -ds_ki + tc_d1[k * d + i] - tc_d1[(k + 1) * d + i];
                    if let Some(lims) = limits {
                        let (bv, bd1, bd2) = soft_box_val_d1_d2(
                            d_ki,
                            lims[i],
                            fric.box_penalty_weight,
                            fric.box_penalty_smoothing,
                        );
                        loss_p += bv;
                        dl_dd += bd1;
                        if compute_hess {
                            path_box_d2[k * d + i] = bd2;
                        }
                    }
                    let (off, len) = block_off_len(self.policy_mode, k, i, d, f_dim);
                    if len == 1 {
                        g_p[off] += dl_dd;
                    } else {
                        for j in 0..len {
                            g_p[off + j] += dl_dd * phi[j];
                        }
                    }
                }
            }
            if !loss_p.is_finite() {
                return Err(DeepHedgingError::NonFinite("path loss in signature solver"));
            }
            losses.push(loss_p);
            g_paths.push(g_p);
            if compute_hess {
                d_tridiag.push(path_d2);
                if limits.is_some() {
                    box_curv.push(path_box_d2);
                }
            }
        }
        Ok(PathLossEval {
            losses,
            g_paths,
            d_tridiag,
            box_curv,
        })
    }

    fn weighted_obj_and_grad(
        &self,
        theta: &[f64],
        risk_val: f64,
        g_paths: &[Vec<f64>],
        a_w: &[f64],
    ) -> (f64, Vec<f64>) {
        let p_dim = self.theta_dim;
        let reg = self.config.ridge_lambda;
        let obj = risk_val + 0.5 * reg * theta.iter().map(|&v| v * v).sum::<f64>();
        let mut grad: Vec<f64> = (0..p_dim).map(|j| reg * theta[j]).collect();
        for (p, &a_p) in a_w.iter().enumerate() {
            if a_p == 0.0 {
                continue;
            }
            for (g, &gp) in grad.iter_mut().zip(g_paths[p].iter()) {
                *g += a_p * gp;
            }
        }
        (obj, grad)
    }

    fn build_oce_op(
        &self,
        eval: &PathLossEval,
        a_w: &[f64],
        risk_measure: OceRiskMeasure,
        w_opt: Option<f64>,
    ) -> OceHessOp {
        let p_dim = self.theta_dim;
        let inv_n = 1.0 / (self.n_paths as f64);
        match risk_measure {
            OceRiskMeasure::Entropic { risk_aversion: g } => {
                let mut g_bar = vec![0.0_f64; p_dim];
                let mut weights = Vec::with_capacity(self.n_paths);
                for (p, &pi_p) in a_w.iter().enumerate() {
                    weights.push(g * pi_p);
                    for (gb, &gp) in g_bar.iter_mut().zip(eval.g_paths[p].iter()) {
                        *gb += pi_p * gp;
                    }
                }
                OceHessOp::WeightedCov { weights, g_bar }
            }
            OceRiskMeasure::QuadraticMse {
                variance_weight: lam,
            } => {
                let mut g_bar = vec![0.0_f64; p_dim];
                for gp in &eval.g_paths {
                    for (gb, &g) in g_bar.iter_mut().zip(gp.iter()) {
                        *gb += inv_n * g;
                    }
                }
                OceHessOp::WeightedCov {
                    weights: vec![lam * inv_n; self.n_paths],
                    g_bar,
                }
            }
            OceRiskMeasure::SmoothCvar {
                alpha,
                smoothing_eta: eta,
            } => {
                let w = w_opt.expect("w required for SmoothCvar OCE op");
                let scale = inv_n / (1.0 - alpha);
                let mut active_paths = Vec::new();
                let mut h_ww = 0.0_f64;
                for (p, &lp) in eval.losses.iter().enumerate() {
                    let b_p = scale * softplus_val_d1_d2(lp - w, eta).2;
                    if b_p > 0.0 {
                        h_ww += b_p;
                        active_paths.push((p, b_p));
                    }
                }
                let mut g_bar = vec![0.0_f64; p_dim];
                if h_ww > 0.0 && h_ww.is_finite() {
                    for &(p, b_p) in &active_paths {
                        let wt = b_p / h_ww;
                        for (gb, &gp) in g_bar.iter_mut().zip(eval.g_paths[p].iter()) {
                            *gb += wt * gp;
                        }
                    }
                }
                OceHessOp::SmoothCvarReduced {
                    active_paths,
                    g_bar,
                    h_ww,
                }
            }
        }
    }

    fn assemble_pathwise_hessian(&self, eval: &PathLossEval, a_w: &[f64], hess: &mut DMatrix<f64>) {
        let (p_dim, d, m, f_dim) = (
            self.theta_dim,
            self.asset_dim,
            self.n_steps,
            self.feature_dim,
        );
        let fric = &self.config.friction;
        let term_liq = fric.terminal_liquidation;
        let limits = fric.position_limits.as_deref();
        let reg = self.config.ridge_lambda;
        for j in 0..p_dim {
            hess[(j, j)] += reg;
        }

        let mut dphi = vec![0.0_f64; f_dim];
        for (p, &a_p) in a_w.iter().enumerate() {
            if a_p == 0.0 {
                continue;
            }
            let pd2 = &eval.d_tridiag[p];
            match self.policy_mode {
                SignaturePolicyMode::TimeIndexed => {
                    for k in 0..m {
                        let phi_k = if k == 0 {
                            &[1.0][..]
                        } else {
                            &self.features[p][k][..]
                        };
                        for i1 in 0..d {
                            let (off1, _) = block_off_len(self.policy_mode, k, i1, d, f_dim);
                            for i2 in i1..d {
                                let (off2, _) = block_off_len(self.policy_mode, k, i2, d, f_dim);
                                let mut c_val = pd2[k * d * d + i1 * d + i2];
                                if k + 1 < m || term_liq {
                                    c_val += pd2[(k + 1) * d * d + i1 * d + i2];
                                }
                                if i1 == i2 && limits.is_some() {
                                    c_val += eval.box_curv[p][k * d + i1];
                                }
                                add_sym_mat_outer(hess, off1, off2, phi_k, a_p * c_val);
                            }
                        }
                        if k > 0 {
                            let phi_prev = if k == 1 {
                                &[1.0][..]
                            } else {
                                &self.features[p][k - 1][..]
                            };
                            for i1 in 0..d {
                                let (off1, _) = block_off_len(self.policy_mode, k, i1, d, f_dim);
                                for i2 in 0..d {
                                    let (off2, _) =
                                        block_off_len(self.policy_mode, k - 1, i2, d, f_dim);
                                    add_rect_sym_outer(
                                        hess,
                                        off1,
                                        phi_k,
                                        off2,
                                        phi_prev,
                                        -a_p * pd2[k * d * d + i1 * d + i2],
                                    );
                                }
                            }
                        }
                    }
                }
                SignaturePolicyMode::SharedWeights => {
                    for k in 0..=m {
                        if k == m && !term_liq {
                            continue;
                        }
                        for j in 0..f_dim {
                            let cur = if k < m { self.features[p][k][j] } else { 0.0 };
                            let prev = if k > 0 {
                                self.features[p][k - 1][j]
                            } else {
                                0.0
                            };
                            dphi[j] = cur - prev;
                        }
                        for i1 in 0..d {
                            for i2 in i1..d {
                                add_sym_mat_outer(
                                    hess,
                                    i1 * f_dim,
                                    i2 * f_dim,
                                    &dphi,
                                    a_p * pd2[k * d * d + i1 * d + i2],
                                );
                            }
                        }
                    }
                    if limits.is_some() {
                        for k in 0..m {
                            for i in 0..d {
                                add_sym_mat_outer(
                                    hess,
                                    i * f_dim,
                                    i * f_dim,
                                    &self.features[p][k],
                                    a_p * eval.box_curv[p][k * d + i],
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn assemble_oce_hessian(
        &self,
        eval: &PathLossEval,
        oce_op: &OceHessOp,
        hess: &mut DMatrix<f64>,
    ) {
        let p_dim = self.theta_dim;
        let mut g_diff = vec![0.0_f64; p_dim];
        match oce_op {
            OceHessOp::WeightedCov { weights, g_bar } => {
                for (p, &wp) in weights.iter().enumerate() {
                    if wp == 0.0 {
                        continue;
                    }
                    for r in 0..p_dim {
                        g_diff[r] = eval.g_paths[p][r] - g_bar[r];
                    }
                    add_sym_full_outer_lower(hess, &g_diff, wp);
                }
                mirror_lower_to_upper(hess, p_dim);
            }
            OceHessOp::SmoothCvarReduced {
                active_paths,
                g_bar,
                h_ww,
            } if *h_ww > 0.0 && h_ww.is_finite() => {
                for &(p, b_p) in active_paths {
                    for r in 0..p_dim {
                        g_diff[r] = eval.g_paths[p][r] - g_bar[r];
                    }
                    add_sym_full_outer_lower(hess, &g_diff, b_p);
                }
                mirror_lower_to_upper(hess, p_dim);
            }
            _ => {}
        }
    }

    fn apply_pathwise_hess_vec(
        &self,
        eval: &PathLossEval,
        a_w: &[f64],
        v: &[f64],
        out: &mut [f64],
    ) {
        let (p_dim, d, m, f_dim) = (
            self.theta_dim,
            self.asset_dim,
            self.n_steps,
            self.feature_dim,
        );
        let reg = self.config.ridge_lambda;
        for j in 0..p_dim {
            out[j] = reg * v[j];
        }
        let fric = &self.config.friction;
        let term_liq = fric.terminal_liquidation;
        let limits = fric.position_limits.as_deref();
        let has_quad = fric.has_quadratic();

        let mut dv = vec![0.0_f64; m * d];
        let mut q = vec![0.0_f64; (m + 1) * d];
        let mut trade = vec![0.0_f64; d];

        for (p, &a_p) in a_w.iter().enumerate() {
            if a_p == 0.0 {
                continue;
            }
            self.eval_path_deltas(v, p, &mut dv);
            let pd2 = &eval.d_tridiag[p];
            for k in 0..=m {
                if k == m && !term_liq {
                    q[m * d..(m + 1) * d].fill(0.0);
                    continue;
                }
                for i in 0..d {
                    let cur = if k < m { dv[k * d + i] } else { 0.0 };
                    let prev = if k > 0 { dv[(k - 1) * d + i] } else { 0.0 };
                    trade[i] = cur - prev;
                }
                if has_quad {
                    for i in 0..d {
                        let mut acc = 0.0;
                        let row = k * d * d + i * d;
                        for j in 0..d {
                            acc += pd2[row + j] * trade[j];
                        }
                        q[k * d + i] = acc;
                    }
                } else {
                    for i in 0..d {
                        q[k * d + i] = pd2[k * d * d + i * d + i] * trade[i];
                    }
                }
            }
            for k in 0..m {
                let phi = &self.features[p][k];
                for i in 0..d {
                    let mut h_ki = q[k * d + i] - q[(k + 1) * d + i];
                    if limits.is_some() {
                        h_ki += eval.box_curv[p][k * d + i] * dv[k * d + i];
                    }
                    let w_ki = a_p * h_ki;
                    if w_ki == 0.0 {
                        continue;
                    }
                    let (off, len) = block_off_len(self.policy_mode, k, i, d, f_dim);
                    if len == 1 {
                        out[off] += w_ki;
                    } else {
                        for j in 0..len {
                            out[off + j] += w_ki * phi[j];
                        }
                    }
                }
            }
        }
    }

    fn apply_hess_vec(
        &self,
        eval: &PathLossEval,
        a_w: &[f64],
        oce_op: &OceHessOp,
        v: &[f64],
        out: &mut [f64],
    ) {
        self.apply_pathwise_hess_vec(eval, a_w, v, out);
        match oce_op {
            OceHessOp::WeightedCov { weights, g_bar } => {
                let c_bar = dot_slice(g_bar, v);
                let mut s_alpha = 0.0_f64;
                for (p, &wp) in weights.iter().enumerate() {
                    if wp == 0.0 {
                        continue;
                    }
                    let gp = &eval.g_paths[p];
                    let alpha_p = wp * (dot_slice(gp, v) - c_bar);
                    if alpha_p != 0.0 {
                        s_alpha += alpha_p;
                        for (dst, &gj) in out.iter_mut().zip(gp.iter()) {
                            *dst += alpha_p * gj;
                        }
                    }
                }
                if s_alpha != 0.0 {
                    for (dst, &gb) in out.iter_mut().zip(g_bar.iter()) {
                        *dst -= s_alpha * gb;
                    }
                }
            }
            OceHessOp::SmoothCvarReduced {
                active_paths,
                g_bar,
                h_ww,
            } if *h_ww > 0.0 && h_ww.is_finite() => {
                let c_bar = dot_slice(g_bar, v);
                let mut s_alpha = 0.0_f64;
                for &(p, b_p) in active_paths {
                    let gp = &eval.g_paths[p];
                    let alpha_p = b_p * (dot_slice(gp, v) - c_bar);
                    if alpha_p != 0.0 {
                        s_alpha += alpha_p;
                        for (dst, &gj) in out.iter_mut().zip(gp.iter()) {
                            *dst += alpha_p * gj;
                        }
                    }
                }
                if s_alpha != 0.0 {
                    for (dst, &gb) in out.iter_mut().zip(g_bar.iter()) {
                        *dst -= s_alpha * gb;
                    }
                }
            }
            _ => {}
        }
    }

    fn eval_matrix_free_reduced_cvar(
        &self,
        theta: &[f64],
        alpha: f64,
        eta: f64,
        eps_override: Option<f64>,
    ) -> Result<MatrixFreeEval, DeepHedgingError> {
        let eval = self.eval_paths_with_eps(theta, true, eps_override)?;
        let w_star = solve_optimal_smooth_cvar_w(&eval.losses, alpha, eta);
        if !w_star.is_finite() {
            return Err(DeepHedgingError::NonFinite("SmoothCvar optimal shift w"));
        }
        let risk = OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta: eta,
        };
        let (risk_val, _, a_w, d_obj_dw) =
            evaluate_oce_risk_and_weights(&eval.losses, risk, Some(w_star))?;
        let (obj, grad) = self.weighted_obj_and_grad(theta, risk_val, &eval.g_paths, &a_w);
        if !obj.is_finite() || grad.iter().any(|v| !v.is_finite()) {
            return Err(DeepHedgingError::NonFinite(
                "reduced SmoothCvar objective or gradient",
            ));
        }
        let oce_op = self.build_oce_op(&eval, &a_w, risk, Some(w_star));
        Ok(MatrixFreeEval {
            obj,
            grad,
            w_star,
            d_obj_dw,
            a_w,
            eval,
            oce_op,
        })
    }

    fn eval_matrix_free_convex(
        &self,
        theta: &[f64],
        eps_override: Option<f64>,
    ) -> Result<MatrixFreeEval, DeepHedgingError> {
        let eval = self.eval_paths_with_eps(theta, true, eps_override)?;
        let (risk_val, shift_w, a_w, d_obj_dw) =
            evaluate_oce_risk_and_weights(&eval.losses, self.config.risk_measure, None)?;
        let (obj, grad) = self.weighted_obj_and_grad(theta, risk_val, &eval.g_paths, &a_w);
        if !obj.is_finite() || grad.iter().any(|v| !v.is_finite()) {
            return Err(DeepHedgingError::NonFinite(
                "Newton-Krylov objective or gradient",
            ));
        }
        let oce_op = self.build_oce_op(&eval, &a_w, self.config.risk_measure, None);
        Ok(MatrixFreeEval {
            obj,
            grad,
            w_star: shift_w,
            d_obj_dw,
            a_w,
            eval,
            oce_op,
        })
    }

    fn eval_reduced_smooth_cvar_with_eps(
        &self,
        theta: &[f64],
        alpha: f64,
        eta: f64,
        eps_override: Option<f64>,
        compute_hess: bool,
    ) -> Result<ReducedSmoothCvarEval, DeepHedgingError> {
        let risk = OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta: eta,
        };
        if !compute_hess {
            let (losses, dl_dd) = self.eval_losses_and_dl_dd(theta, eps_override)?;
            let w_star = solve_optimal_smooth_cvar_w(&losses, alpha, eta);
            if !w_star.is_finite() {
                return Err(DeepHedgingError::NonFinite("SmoothCvar optimal shift w"));
            }
            let (risk_val, _, a_w, _) = evaluate_oce_risk_and_weights(&losses, risk, Some(w_star))?;
            let obj = risk_val
                + 0.5 * self.config.ridge_lambda * theta.iter().map(|&v| v * v).sum::<f64>();
            let grad = self.pullback_weighted_grad(theta, &dl_dd, &a_w);
            if !obj.is_finite() || grad.iter().any(|v| !v.is_finite()) {
                return Err(DeepHedgingError::NonFinite(
                    "reduced SmoothCvar objective or gradient",
                ));
            }
            return Ok(ReducedSmoothCvarEval {
                obj,
                grad,
                hess: None,
                w_star,
            });
        }
        let mf = self.eval_matrix_free_reduced_cvar(theta, alpha, eta, eps_override)?;
        let mut hess = DMatrix::<f64>::zeros(self.theta_dim, self.theta_dim);
        self.assemble_pathwise_hessian(&mf.eval, &mf.a_w, &mut hess);
        self.assemble_oce_hessian(&mf.eval, &mf.oce_op, &mut hess);
        Ok(ReducedSmoothCvarEval {
            obj: mf.obj,
            grad: mf.grad,
            hess: Some(hess),
            w_star: mf.w_star,
        })
    }

    fn eval_projected_smooth_cvar_joint(
        &self,
        theta: &[f64],
        alpha: f64,
        eta: f64,
        eps_override: Option<f64>,
    ) -> Result<(f64, Vec<f64>, f64), DeepHedgingError> {
        let (losses, dl_dd) = self.eval_losses_and_dl_dd(theta, eps_override)?;
        let w_cand = solve_optimal_smooth_cvar_w(&losses, alpha, eta);
        if !w_cand.is_finite() {
            return Err(DeepHedgingError::NonFinite("SmoothCvar optimal shift w"));
        }
        let risk = OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta: eta,
        };
        let (risk_val, _, a_w, d_obj_dw) =
            evaluate_oce_risk_and_weights(&losses, risk, Some(w_cand))?;
        let obj =
            risk_val + 0.5 * self.config.ridge_lambda * theta.iter().map(|&v| v * v).sum::<f64>();
        let mut grad = self.pullback_weighted_grad(theta, &dl_dd, &a_w);
        grad.push(d_obj_dw);
        Ok((obj, grad, w_cand))
    }

    fn eval_obj_grad_hess(
        &self,
        z: &[f64],
        compute_hess: bool,
    ) -> Result<ObjGradHess, DeepHedgingError> {
        self.eval_obj_grad_hess_with_overrides(z, compute_hess, None, None)
    }

    fn eval_obj_grad_hess_with_overrides(
        &self,
        z: &[f64],
        compute_hess: bool,
        cvar_eta_override: Option<f64>,
        eps_override: Option<f64>,
    ) -> Result<ObjGradHess, DeepHedgingError> {
        let (p_dim, tot_dim) = (self.theta_dim, self.total_opt_dim());
        let theta = &z[..p_dim];
        let risk_measure = match (self.config.risk_measure, cvar_eta_override) {
            (OceRiskMeasure::SmoothCvar { alpha, .. }, Some(eta)) => OceRiskMeasure::SmoothCvar {
                alpha,
                smoothing_eta: eta,
            },
            (rm, _) => rm,
        };
        let fixed_w = self.has_cvar_w().then(|| z[p_dim]);

        if !compute_hess {
            let (losses, dl_dd) = self.eval_losses_and_dl_dd(theta, eps_override)?;
            let (risk_val, _, a_w, d_obj_dw) =
                evaluate_oce_risk_and_weights(&losses, risk_measure, fixed_w)?;
            let obj = risk_val
                + 0.5 * self.config.ridge_lambda * theta.iter().map(|&v| v * v).sum::<f64>();
            let mut grad = self.pullback_weighted_grad(theta, &dl_dd, &a_w);
            if self.has_cvar_w() {
                grad.push(d_obj_dw);
            }
            return Ok(ObjGradHess {
                obj,
                grad,
                hess: None,
                coord_sens: Vec::new(),
            });
        }

        let eval = self.eval_paths_with_eps(theta, true, eps_override)?;
        let (risk_val, _, a_w, d_obj_dw) =
            evaluate_oce_risk_and_weights(&eval.losses, risk_measure, fixed_w)?;
        let (obj, mut grad) = self.weighted_obj_and_grad(theta, risk_val, &eval.g_paths, &a_w);
        if self.has_cvar_w() {
            grad.push(d_obj_dw);
        }
        let coord_sens = coord_sens_from_g_paths(&eval.g_paths, p_dim);
        let mut hess = DMatrix::<f64>::zeros(tot_dim, tot_dim);
        self.assemble_pathwise_hessian(&eval, &a_w, &mut hess);

        match risk_measure {
            OceRiskMeasure::SmoothCvar {
                alpha,
                smoothing_eta: eta,
            } => {
                let (w, scale) = (z[p_dim], 1.0 / ((self.n_paths as f64) * (1.0 - alpha)));
                let mut h_ww = 0.0;
                for (p, &lp) in eval.losses.iter().enumerate() {
                    let b_p = scale * softplus_val_d1_d2(lp - w, eta).2;
                    h_ww += b_p;
                    if b_p == 0.0 {
                        continue;
                    }
                    let gp = &eval.g_paths[p];
                    add_sym_full_outer_lower(&mut hess, gp, b_p);
                    for (r, &gr) in gp.iter().enumerate() {
                        hess[(r, p_dim)] -= b_p * gr;
                        hess[(p_dim, r)] -= b_p * gr;
                    }
                }
                mirror_lower_to_upper(&mut hess, p_dim);
                hess[(p_dim, p_dim)] = h_ww;
            }
            _ => {
                let oce_op = self.build_oce_op(&eval, &a_w, risk_measure, None);
                self.assemble_oce_hessian(&eval, &oce_op, &mut hess);
            }
        }
        Ok(ObjGradHess {
            obj,
            grad,
            hess: Some(hess),
            coord_sens,
        })
    }

    fn accumulate_pathwise_into_chains(
        &self,
        eval: &PathLossEval,
        a_w: &[f64],
        couple_assets: bool,
        diag_mats: &mut [Vec<DMatrix<f64>>],
        mut sub_mats: Option<&mut [Vec<DMatrix<f64>>]>,
    ) -> bool {
        let (d, m, f_dim) = (self.asset_dim, self.n_steps, self.feature_dim);
        let fric = &self.config.friction;
        let term_liq = fric.terminal_liquidation;
        let limits = fric.position_limits.as_deref();
        let mut had_neg_weight = false;
        let mut dphi = vec![0.0_f64; f_dim];

        for (p, &a_p) in a_w.iter().enumerate() {
            if a_p == 0.0 {
                continue;
            }
            if a_p < 0.0 {
                had_neg_weight = true;
            }
            let a_spd = a_p.abs();
            let pd2 = &eval.d_tridiag[p];
            match self.policy_mode {
                SignaturePolicyMode::TimeIndexed => {
                    for k in 0..m {
                        let phi_k = if k == 0 {
                            &[1.0][..]
                        } else {
                            &self.features[p][k][..]
                        };
                        let len_a = phi_k.len();
                        for i1 in 0..d {
                            let i2_end = if couple_assets { d } else { i1 + 1 };
                            for i2 in i1..i2_end {
                                let mut c_val = pd2[k * d * d + i1 * d + i2];
                                if k + 1 < m || term_liq {
                                    c_val += pd2[(k + 1) * d * d + i1 * d + i2];
                                }
                                if i1 == i2 && limits.is_some() {
                                    c_val += eval.box_curv[p][k * d + i1];
                                }
                                let (c_idx, o1, o2) = if couple_assets {
                                    (0, i1 * len_a, i2 * len_a)
                                } else {
                                    (i1, 0, 0)
                                };
                                add_sym_mat_outer(
                                    &mut diag_mats[c_idx][k],
                                    o1,
                                    o2,
                                    phi_k,
                                    a_spd * c_val,
                                );
                            }
                        }
                        if k > 0
                            && let Some(subs) = sub_mats.as_deref_mut()
                        {
                            let phi_prev = if k == 1 {
                                &[1.0][..]
                            } else {
                                &self.features[p][k - 1][..]
                            };
                            let len_prev = phi_prev.len();
                            for i1 in 0..d {
                                let (i2_lo, i2_hi) =
                                    if couple_assets { (0, d) } else { (i1, i1 + 1) };
                                for i2 in i2_lo..i2_hi {
                                    let (c_idx, r_off, c_off) = if couple_assets {
                                        (0, i1 * len_a, i2 * len_prev)
                                    } else {
                                        (i1, 0, 0)
                                    };
                                    add_rect_mat_outer(
                                        &mut subs[c_idx][k - 1],
                                        r_off,
                                        phi_k,
                                        c_off,
                                        phi_prev,
                                        -a_spd * pd2[k * d * d + i1 * d + i2],
                                    );
                                }
                            }
                        }
                    }
                }
                SignaturePolicyMode::SharedWeights => {
                    for k in 0..=m {
                        if k == m && !term_liq {
                            continue;
                        }
                        for j in 0..f_dim {
                            let cur = if k < m { self.features[p][k][j] } else { 0.0 };
                            let prev = if k > 0 {
                                self.features[p][k - 1][j]
                            } else {
                                0.0
                            };
                            dphi[j] = cur - prev;
                        }
                        for i1 in 0..d {
                            let i2_end = if couple_assets { d } else { i1 + 1 };
                            for i2 in i1..i2_end {
                                let (c_idx, o1, o2) = if couple_assets {
                                    (0, i1 * f_dim, i2 * f_dim)
                                } else {
                                    (i1, 0, 0)
                                };
                                add_sym_mat_outer(
                                    &mut diag_mats[c_idx][0],
                                    o1,
                                    o2,
                                    &dphi,
                                    a_spd * pd2[k * d * d + i1 * d + i2],
                                );
                            }
                        }
                    }
                    if limits.is_some() {
                        for k in 0..m {
                            for i in 0..d {
                                let (c_idx, o) = if couple_assets {
                                    (0, i * f_dim)
                                } else {
                                    (i, 0)
                                };
                                add_sym_mat_outer(
                                    &mut diag_mats[c_idx][0],
                                    o,
                                    o,
                                    &self.features[p][k],
                                    a_spd * eval.box_curv[p][k * d + i],
                                );
                            }
                        }
                    }
                }
            }
        }
        had_neg_weight
    }

    fn accumulate_oce_diag_blocks(
        &self,
        eval: &PathLossEval,
        oce_op: &OceHessOp,
        chain_blocks: &[Vec<(usize, usize)>],
        diag_mats: &mut [Vec<DMatrix<f64>>],
    ) {
        let p_dim = self.theta_dim;
        let mut diff = vec![0.0_f64; p_dim];
        let mut add_vec = |gp: &[f64], g_bar: &[f64], weight: f64| {
            if weight == 0.0 {
                return;
            }
            for j in 0..p_dim {
                diff[j] = gp[j] - g_bar[j];
            }
            for (c_idx, blks) in chain_blocks.iter().enumerate() {
                for (k, &(off, len)) in blks.iter().enumerate() {
                    add_sym_mat_outer(
                        &mut diag_mats[c_idx][k],
                        0,
                        0,
                        &diff[off..off + len],
                        weight,
                    );
                }
            }
        };
        match oce_op {
            OceHessOp::WeightedCov { weights, g_bar } => {
                for (p, &wp) in weights.iter().enumerate() {
                    add_vec(&eval.g_paths[p], g_bar, wp);
                }
            }
            OceHessOp::SmoothCvarReduced {
                active_paths,
                g_bar,
                h_ww,
            } if *h_ww > 0.0 && h_ww.is_finite() => {
                for &(p, b_p) in active_paths {
                    add_vec(&eval.g_paths[p], g_bar, b_p);
                }
            }
            _ => {}
        }
    }

    fn build_chain_layout(&self, couple_assets: bool) -> Vec<Vec<(usize, usize)>> {
        let (d, m, f_dim) = (self.asset_dim, self.n_steps, self.feature_dim);
        let mut chain_blocks = Vec::new();
        match self.policy_mode {
            SignaturePolicyMode::TimeIndexed => {
                if couple_assets {
                    let mut blks = Vec::with_capacity(m);
                    blks.push((0, d));
                    for k in 1..m {
                        blks.push((d + (k - 1) * d * f_dim, d * f_dim));
                    }
                    chain_blocks.push(blks);
                } else {
                    for i in 0..d {
                        chain_blocks.push(
                            (0..m)
                                .map(|k| block_off_len(self.policy_mode, k, i, d, f_dim))
                                .collect(),
                        );
                    }
                }
            }
            SignaturePolicyMode::SharedWeights => {
                if couple_assets {
                    chain_blocks.push(vec![(0, d * f_dim)]);
                } else {
                    for i in 0..d {
                        chain_blocks.push(vec![(i * f_dim, f_dim)]);
                    }
                }
            }
        }
        chain_blocks
    }

    fn build_lbfgs_preconditioner(
        &self,
        theta: &[f64],
        eps_override: Option<f64>,
        smooth_cvar_override: Option<(f64, f64, f64)>,
    ) -> Result<BlockPreconditioner, DeepHedgingError> {
        let eps_cur = eps_override.unwrap_or(self.config.friction.smoothing_eps);
        let eps_safe = eps_cur.max(1e-5);
        let mf = if let Some((alpha, eta, _)) = smooth_cvar_override {
            self.eval_matrix_free_reduced_cvar(theta, alpha, eta, Some(eps_safe))?
        } else {
            self.eval_matrix_free_convex(theta, Some(eps_safe))?
        };
        let use_full = self.feature_dim <= MAX_BLOCK_TRIDIAG_DIM;
        let reg = self.config.ridge_lambda;

        let mut factors = Vec::new();
        let mut min_grad_scale = f64::INFINITY;
        if !use_full {
            let diag = self.eval_spd_hess_diag(&mf.eval, &mf.a_w, Some(&mf.oce_op));
            for (j, &dj) in diag.iter().enumerate() {
                let s = dj.max(1e-12).sqrt();
                min_grad_scale = min_grad_scale.min(1.0 / s);
                factors.push((j, 1, DMatrix::from_element(1, 1, s)));
            }
        } else {
            let chain_blocks = self.build_chain_layout(false);
            let mut diag_mats: Vec<Vec<DMatrix<f64>>> = chain_blocks
                .iter()
                .map(|blks| {
                    blks.iter()
                        .map(|&(_, len)| DMatrix::from_diagonal_element(len, len, reg))
                        .collect()
                })
                .collect();
            self.accumulate_pathwise_into_chains(&mf.eval, &mf.a_w, false, &mut diag_mats, None);
            self.accumulate_oce_diag_blocks(&mf.eval, &mf.oce_op, &chain_blocks, &mut diag_mats);
            if let Some((_, _, loss_scale)) = smooth_cvar_override {
                let floor_wt = (1.0 / (self.n_paths as f64)) / loss_scale.max(1.0);
                for gp in &mf.eval.g_paths {
                    for (c_idx, blks) in chain_blocks.iter().enumerate() {
                        for (k, &(off, len)) in blks.iter().enumerate() {
                            add_sym_mat_outer(
                                &mut diag_mats[c_idx][k],
                                0,
                                0,
                                &gp[off..off + len],
                                floor_wt,
                            );
                        }
                    }
                }
            }
            for (c_idx, blks) in chain_blocks.iter().enumerate() {
                for (k, &(off, len)) in blks.iter().enumerate() {
                    let (l_factor, _) = factor_spd_block(&mut diag_mats[c_idx][k], len > 1, 1e-10);
                    let l_inf = (0..len)
                        .map(|r| (0..=r).map(|c| l_factor[(r, c)].abs()).sum::<f64>())
                        .fold(0.0_f64, f64::max);
                    if l_inf.is_finite() && l_inf > 0.0 {
                        min_grad_scale = min_grad_scale.min(1.0 / l_inf);
                    }
                    factors.push((off, len, l_factor));
                }
            }
        }
        Ok(BlockPreconditioner {
            blocks: factors,
            min_grad_scale: if min_grad_scale.is_finite() && min_grad_scale > 0.0 {
                min_grad_scale
            } else {
                1.0
            },
        })
    }

    fn eval_spd_hess_diag(
        &self,
        eval: &PathLossEval,
        a_w: &[f64],
        oce_op: Option<&OceHessOp>,
    ) -> Vec<f64> {
        let (p_dim, d, m, f_dim) = (
            self.theta_dim,
            self.asset_dim,
            self.n_steps,
            self.feature_dim,
        );
        let fric = &self.config.friction;
        let term_liq = fric.terminal_liquidation;
        let limits = fric.position_limits.as_deref();
        let mut diag = vec![self.config.ridge_lambda; p_dim];
        let mut dphi = vec![0.0_f64; f_dim];

        for (p, &a_p) in a_w.iter().enumerate() {
            let a_spd = a_p.abs();
            if a_spd == 0.0 {
                continue;
            }
            let pd2 = &eval.d_tridiag[p];
            match self.policy_mode {
                SignaturePolicyMode::TimeIndexed => {
                    for k in 0..m {
                        let phi_k = if k == 0 {
                            &[1.0][..]
                        } else {
                            &self.features[p][k][..]
                        };
                        for i in 0..d {
                            let (off, _) = block_off_len(self.policy_mode, k, i, d, f_dim);
                            let mut c_val = pd2[k * d * d + i * d + i];
                            if k + 1 < m || term_liq {
                                c_val += pd2[(k + 1) * d * d + i * d + i];
                            }
                            if limits.is_some() {
                                c_val += eval.box_curv[p][k * d + i];
                            }
                            let s = a_spd * c_val;
                            for (a, &pa) in phi_k.iter().enumerate() {
                                diag[off + a] += s * pa * pa;
                            }
                        }
                    }
                }
                SignaturePolicyMode::SharedWeights => {
                    for k in 0..=m {
                        if k == m && !term_liq {
                            continue;
                        }
                        for j in 0..f_dim {
                            let cur = if k < m { self.features[p][k][j] } else { 0.0 };
                            let prev = if k > 0 {
                                self.features[p][k - 1][j]
                            } else {
                                0.0
                            };
                            dphi[j] = cur - prev;
                        }
                        for i in 0..d {
                            let s = a_spd * pd2[k * d * d + i * d + i];
                            for (a, &pa) in dphi.iter().enumerate() {
                                diag[i * f_dim + a] += s * pa * pa;
                            }
                        }
                    }
                    if limits.is_some() {
                        for k in 0..m {
                            for i in 0..d {
                                let s = a_spd * eval.box_curv[p][k * d + i];
                                for (a, &pa) in self.features[p][k].iter().enumerate() {
                                    diag[i * f_dim + a] += s * pa * pa;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(op) = oce_op {
            match op {
                OceHessOp::WeightedCov { weights, g_bar } => {
                    for (p, &wp) in weights.iter().enumerate() {
                        if wp != 0.0 {
                            for j in 0..p_dim {
                                let dj = eval.g_paths[p][j] - g_bar[j];
                                diag[j] += wp * dj * dj;
                            }
                        }
                    }
                }
                OceHessOp::SmoothCvarReduced {
                    active_paths,
                    g_bar,
                    h_ww,
                } if *h_ww > 0.0 && h_ww.is_finite() => {
                    for &(p, b_p) in active_paths {
                        for j in 0..p_dim {
                            let dj = eval.g_paths[p][j] - g_bar[j];
                            diag[j] += b_p * dj * dj;
                        }
                    }
                }
                _ => {}
            }
        }
        diag
    }

    fn build_block_tridiag_preconditioner(
        &self,
        eval: &PathLossEval,
        a_w: &[f64],
        oce_op: Option<&OceHessOp>,
    ) -> BlockTridiagPreconditioner {
        let (d, f_dim) = (self.asset_dim, self.feature_dim);
        let has_quad = self.config.friction.has_quadratic();
        let reg = self.config.ridge_lambda;

        let couple_assets = has_quad && d * f_dim <= MAX_BLOCK_TRIDIAG_DIM;
        let per_asset_blocks = !couple_assets && f_dim <= MAX_BLOCK_TRIDIAG_DIM;

        if !couple_assets && !per_asset_blocks {
            let diag = self.eval_spd_hess_diag(eval, a_w, oce_op);
            let chains = diag
                .into_iter()
                .enumerate()
                .map(|(j, dj)| BlockTridiagChain {
                    blocks: vec![(j, 1)],
                    diag_l: vec![DMatrix::from_element(1, 1, dj.max(1e-12).sqrt())],
                    sub_e: Vec::new(),
                })
                .collect();
            return BlockTridiagPreconditioner {
                chains,
                is_exact_pathwise: false,
            };
        }

        let exact_layout = couple_assets || !has_quad;
        let mut chain_blocks = self.build_chain_layout(couple_assets);
        let mut diag_mats: Vec<Vec<DMatrix<f64>>> = chain_blocks
            .iter()
            .map(|blks| {
                blks.iter()
                    .map(|&(_, len)| DMatrix::from_diagonal_element(len, len, reg))
                    .collect()
            })
            .collect();
        let mut sub_mats: Vec<Vec<DMatrix<f64>>> = chain_blocks
            .iter()
            .map(|blks| {
                (1..blks.len())
                    .map(|k| DMatrix::<f64>::zeros(blks[k].1, blks[k - 1].1))
                    .collect()
            })
            .collect();

        let had_neg_weight = self.accumulate_pathwise_into_chains(
            eval,
            a_w,
            couple_assets,
            &mut diag_mats,
            Some(&mut sub_mats),
        );
        if let Some(op) = oce_op {
            self.accumulate_oce_diag_blocks(eval, op, &chain_blocks, &mut diag_mats);
        }

        let mut had_jitter = false;
        let mut chains = Vec::with_capacity(chain_blocks.len());
        for c_idx in 0..chain_blocks.len() {
            let blks = std::mem::take(&mut chain_blocks[c_idx]);
            let mut d_mats = std::mem::take(&mut diag_mats[c_idx]);
            let s_mats = std::mem::take(&mut sub_mats[c_idx]);
            let n_b = blks.len();
            let mut diag_l = Vec::with_capacity(n_b);
            let mut sub_e = Vec::with_capacity(n_b.saturating_sub(1));
            let mut chain_unstable = false;

            let (l0, j0) = factor_spd_block(&mut d_mats[0], blks[0].1 > 1, 1e-14);
            had_jitter |= j0;
            diag_l.push(l0);

            for k in 1..n_b {
                let (len_k, len_prev) = (blks[k].1, blks[k - 1].1);
                let l_prev = &diag_l[k - 1];
                let c_k = &s_mats[k - 1];
                let mut e_k = DMatrix::<f64>::zeros(len_k, len_prev);
                for r in 0..len_k {
                    for col in 0..len_prev {
                        let mut acc = c_k[(r, col)];
                        for t in 0..col {
                            acc -= l_prev[(col, t)] * e_k[(r, t)];
                        }
                        e_k[(r, col)] = acc / l_prev[(col, col)];
                    }
                }
                let a_k = &d_mats[k];
                let mut schur = DMatrix::<f64>::zeros(len_k, len_k);
                for r in 0..len_k {
                    for c in r..len_k {
                        let mut dot = 0.0;
                        for t in 0..len_prev {
                            dot += e_k[(r, t)] * e_k[(c, t)];
                        }
                        let v = 0.5 * (a_k[(r, c)] + a_k[(c, r)]) - dot;
                        schur[(r, c)] = v;
                        schur[(c, r)] = v;
                    }
                }
                if !schur.iter().all(|v| v.is_finite()) || (0..len_k).any(|r| schur[(r, r)] <= 0.0)
                {
                    chain_unstable = true;
                    break;
                }
                let (l_k, jk) = factor_spd_block(&mut schur, len_k > 1, 1e-14);
                had_jitter |= jk;
                diag_l.push(l_k);
                sub_e.push(e_k);
            }

            if chain_unstable {
                // Safe block-diagonal fallback if Schur cancellation ever loses definiteness.
                had_jitter = true;
                let diag_only: Vec<DMatrix<f64>> = (0..n_b)
                    .map(|k| factor_spd_block(&mut d_mats[k], blks[k].1 > 1, 1e-12).0)
                    .collect();
                let zero_e: Vec<DMatrix<f64>> = (1..n_b)
                    .map(|k| DMatrix::<f64>::zeros(blks[k].1, blks[k - 1].1))
                    .collect();
                chains.push(BlockTridiagChain {
                    blocks: blks,
                    diag_l: diag_only,
                    sub_e: zero_e,
                });
            } else {
                chains.push(BlockTridiagChain {
                    blocks: blks,
                    diag_l,
                    sub_e,
                });
            }
        }

        BlockTridiagPreconditioner {
            chains,
            is_exact_pathwise: exact_layout && oce_op.is_none() && !had_neg_weight && !had_jitter,
        }
    }

    fn max_abs_delta(&self, theta: &[f64]) -> f64 {
        let mut deltas = vec![0.0_f64; self.n_steps * self.asset_dim];
        let mut max_d = 0.0_f64;
        for p in 0..self.n_paths {
            self.eval_path_deltas(theta, p, &mut deltas);
            for &v in &deltas {
                max_d = max_d.max(v.abs());
            }
        }
        max_d
    }

    fn max_prop_coeff(&self) -> f64 {
        self.prop_coeff
            .iter()
            .flatten()
            .flatten()
            .copied()
            .fold(0.0_f64, f64::max)
    }

    #[inline]
    fn has_proportional_cost(&self) -> bool {
        self.config
            .friction
            .proportional_costs
            .iter()
            .any(|&c| c > 0.0)
    }

    fn feature_sens(&self) -> Vec<f64> {
        let (p_dim, d, m, f_dim) = (
            self.theta_dim,
            self.asset_dim,
            self.n_steps,
            self.feature_dim,
        );
        let term_liq = self.config.friction.terminal_liquidation;
        let mut sens = vec![0.0_f64; p_dim];
        match self.policy_mode {
            SignaturePolicyMode::TimeIndexed => {
                sens[..d].fill(2.0);
                for p in 0..self.n_paths {
                    for k in 1..m {
                        let phi = &self.features[p][k];
                        for i in 0..d {
                            let (off, _) = block_off_len(self.policy_mode, k, i, d, f_dim);
                            for j in 0..f_dim {
                                sens[off + j] = sens[off + j].max(2.0 * phi[j].abs());
                            }
                        }
                    }
                }
            }
            SignaturePolicyMode::SharedWeights => {
                let mut path_sum = vec![0.0_f64; f_dim];
                for feats_p in self.features.iter().take(self.n_paths) {
                    path_sum.fill(0.0);
                    for k in 0..=m {
                        if k == m && !term_liq {
                            continue;
                        }
                        for j in 0..f_dim {
                            let cur = if k < m { feats_p[k][j] } else { 0.0 };
                            let prev = if k > 0 { feats_p[k - 1][j] } else { 0.0 };
                            path_sum[j] += (cur - prev).abs();
                        }
                    }
                    for i in 0..d {
                        for j in 0..f_dim {
                            sens[i * f_dim + j] = sens[i * f_dim + j].max(path_sum[j]);
                        }
                    }
                }
            }
        }
        sens
    }

    #[allow(clippy::too_many_arguments)]
    fn smooth_cvar_grad_caps(
        &self,
        coord_sens: &[f64],
        feat_sens: &[f64],
        alpha: f64,
        eta: f64,
        loss_scale: f64,
        eps_cur: f64,
        delta_scale: f64,
        grad_tol: f64,
        include_w: bool,
    ) -> (Vec<f64>, f64) {
        let cvar_base = 128.0 * f64::EPSILON * loss_scale / ((1.0 - alpha) * eta);
        let c_max = if self.has_proportional_cost() && eps_cur <= 1e-9 && delta_scale > 0.0 {
            self.max_prop_coeff()
        } else {
            0.0
        };
        let friction_scale = c_max * delta_scale;
        let fric_base = if friction_scale > 0.0 {
            128.0 * f64::EPSILON * friction_scale / eps_cur
        } else {
            0.0
        };
        let mut caps = Vec::with_capacity(self.theta_dim + usize::from(include_w));
        for i in 0..self.theta_dim {
            let cs = coord_sens.get(i).copied().unwrap_or(1.0);
            let fs = feat_sens.get(i).copied().unwrap_or(0.0);
            caps.push(grad_tol.max(cvar_base * cs + fric_base * fs));
        }
        if include_w {
            caps.push(grad_tol.max(cvar_base));
        }
        (caps, loss_scale.max(friction_scale))
    }

    fn friction_grad_caps(
        &self,
        feat_sens: &[f64],
        eps_cur: f64,
        delta_scale: f64,
        grad_tol: f64,
    ) -> Option<(Vec<f64>, f64)> {
        if !self.has_proportional_cost() || eps_cur > 1e-9 || delta_scale <= 0.0 {
            return None;
        }
        let c_max = self.max_prop_coeff();
        if c_max <= 0.0 {
            return None;
        }
        let friction_scale = c_max * delta_scale;
        let fric_base = 128.0 * f64::EPSILON * friction_scale / eps_cur;
        let caps = (0..self.theta_dim)
            .map(|i| grad_tol.max(fric_base * feat_sens[i]))
            .collect();
        Some((caps, smooth_cvar_loss_scale(self).max(friction_scale)))
    }
}

fn factor_spd_block(
    mat: &mut DMatrix<f64>,
    use_full: bool,
    init_jitter: f64,
) -> (DMatrix<f64>, bool) {
    let len = mat.nrows();
    if !use_full || len <= 1 {
        let mut had_floor = false;
        let l = DMatrix::from_diagonal(&DVector::from_fn(len, |a, _| {
            let v = mat[(a, a)];
            if !v.is_finite() || v < 1e-12 {
                had_floor = true;
                1e-6
            } else {
                v.sqrt()
            }
        }));
        return (l, had_floor);
    }
    let mut had_floor = false;
    let diag_scale: Vec<f64> = (0..len)
        .map(|a| {
            let v = mat[(a, a)];
            if !v.is_finite() || v <= 1e-12 {
                had_floor = true;
                1e-6
            } else {
                v.sqrt()
            }
        })
        .collect();
    let mut scaled = DMatrix::<f64>::zeros(len, len);
    for r in 0..len {
        scaled[(r, r)] = 1.0;
        for c in (r + 1)..len {
            let v = 0.5 * (mat[(r, c)] + mat[(c, r)]) / (diag_scale[r] * diag_scale[c]);
            scaled[(r, c)] = v;
            scaled[(c, r)] = v;
        }
    }
    let mut jitter = 0.0_f64;
    for attempt in 0..10 {
        let mut m_try = scaled.clone();
        if jitter > 0.0 {
            for a in 0..len {
                m_try[(a, a)] += jitter;
            }
        }
        if let Some(ch) = m_try.cholesky() {
            let mut l = ch.unpack();
            if l.iter().all(|v| v.is_finite()) && (0..len).all(|a| l[(a, a)] > 0.0) {
                for r in 0..len {
                    let sr = diag_scale[r];
                    for c in 0..=r {
                        l[(r, c)] *= sr;
                    }
                }
                return (l, had_floor || jitter > 0.0);
            }
        }
        jitter = if attempt == 0 {
            init_jitter
        } else {
            jitter * 10.0
        };
    }
    let l = DMatrix::from_diagonal(&DVector::from_fn(len, |a, _| mat[(a, a)].max(1e-12).sqrt()));
    (l, true)
}

struct BlockPreconditioner {
    blocks: Vec<(usize, usize, DMatrix<f64>)>,
    min_grad_scale: f64,
}

impl BlockPreconditioner {
    fn x_to_y(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0_f64; x.len()];
        for (off, len, l) in &self.blocks {
            for r in 0..*len {
                let mut acc = 0.0;
                for c in r..*len {
                    acc += l[(c, r)] * x[off + c];
                }
                y[off + r] = acc;
            }
        }
        y
    }

    fn y_to_x(&self, y: &[f64], x: &mut [f64]) {
        for (off, len, l) in &self.blocks {
            for r in (0..*len).rev() {
                let mut acc = y[off + r];
                for c in (r + 1)..*len {
                    acc -= l[(c, r)] * x[off + c];
                }
                x[off + r] = acc / l[(r, r)];
            }
        }
    }

    fn gx_to_gy(&self, gx: &[f64], gy: &mut [f64]) {
        for (off, len, l) in &self.blocks {
            for r in 0..*len {
                let mut acc = gx[off + r];
                for c in 0..r {
                    acc -= l[(r, c)] * gy[off + c];
                }
                gy[off + r] = acc / l[(r, r)];
            }
        }
    }
}

struct BlockTridiagChain {
    blocks: Vec<(usize, usize)>,
    diag_l: Vec<DMatrix<f64>>,
    sub_e: Vec<DMatrix<f64>>,
}

struct BlockTridiagPreconditioner {
    chains: Vec<BlockTridiagChain>,
    is_exact_pathwise: bool,
}

impl BlockTridiagPreconditioner {
    fn solve_l(&self, rhs: &[f64], out: &mut [f64]) {
        for chain in &self.chains {
            let n_b = chain.blocks.len();
            for k in 0..n_b {
                let (off, len) = chain.blocks[k];
                let l_k = &chain.diag_l[k];
                for r in 0..len {
                    let mut acc = rhs[off + r];
                    if k > 0 {
                        let (prev_off, prev_len) = chain.blocks[k - 1];
                        let e_k = &chain.sub_e[k - 1];
                        for c in 0..prev_len {
                            acc -= e_k[(r, c)] * out[prev_off + c];
                        }
                    }
                    for c in 0..r {
                        acc -= l_k[(r, c)] * out[off + c];
                    }
                    out[off + r] = acc / l_k[(r, r)];
                }
            }
        }
    }

    fn solve_lt_in_place(&self, out: &mut [f64]) {
        for chain in &self.chains {
            let n_b = chain.blocks.len();
            for k in (0..n_b).rev() {
                let (off, len) = chain.blocks[k];
                let l_k = &chain.diag_l[k];
                for r in (0..len).rev() {
                    let mut acc = out[off + r];
                    if k + 1 < n_b {
                        let (next_off, next_len) = chain.blocks[k + 1];
                        let e_next = &chain.sub_e[k];
                        for row in 0..next_len {
                            acc -= e_next[(row, r)] * out[next_off + row];
                        }
                    }
                    for c in (r + 1)..len {
                        acc -= l_k[(c, r)] * out[off + c];
                    }
                    out[off + r] = acc / l_k[(r, r)];
                }
            }
        }
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        self.solve_l(rhs, out);
        self.solve_lt_in_place(out);
    }
}

enum WhitenedBasis {
    None,
    Svd {
        q_mat: DMatrix<f64>,
        inv_1p_s2: Vec<f64>,
    },
    FactoredSvd {
        q0: DMatrix<f64>,
        u_r: DMatrix<f64>,
        inv_1p_s2: Vec<f64>,
    },
    FactoredQr {
        q0: DMatrix<f64>,
        r_b: DMatrix<f64>,
    },
}

struct WhitenedLowRankFactor {
    basis: WhitenedBasis,
}

impl WhitenedLowRankFactor {
    fn build(
        p_dim: usize,
        u_cols: &[Vec<f64>],
        mut solve_l: impl FnMut(&[f64], &mut [f64]),
    ) -> Option<Self> {
        let k = u_cols.len();
        if k == 0 {
            return Some(Self {
                basis: WhitenedBasis::None,
            });
        }
        let mut u_tilde = DMatrix::<f64>::zeros(p_dim, k);
        let mut col_buf = vec![0.0_f64; p_dim];
        let mut max_abs = 0.0_f64;
        for (col_idx, u_col) in u_cols.iter().enumerate() {
            solve_l(u_col, &mut col_buf);
            for (r, &val) in col_buf.iter().enumerate() {
                if !val.is_finite() {
                    return None;
                }
                max_abs = max_abs.max(val.abs());
                u_tilde[(r, col_idx)] = val;
            }
        }
        Self::from_whitened_matrix(u_tilde, max_abs)
    }

    fn build_from_mat(
        u_mat: &DMatrix<f64>,
        mut solve_l: impl FnMut(&[f64], &mut [f64]),
    ) -> Option<Self> {
        let (p_dim, k) = u_mat.shape();
        if k == 0 {
            return Some(Self {
                basis: WhitenedBasis::None,
            });
        }
        let mut u_tilde = DMatrix::<f64>::zeros(p_dim, k);
        let mut col_buf = vec![0.0_f64; p_dim];
        let mut max_abs = 0.0_f64;
        let data = u_mat.as_slice();
        for col_idx in 0..k {
            let u_col = &data[col_idx * p_dim..(col_idx + 1) * p_dim];
            solve_l(u_col, &mut col_buf);
            for (r, &val) in col_buf.iter().enumerate() {
                if !val.is_finite() {
                    return None;
                }
                max_abs = max_abs.max(val.abs());
                u_tilde[(r, col_idx)] = val;
            }
        }
        Self::from_whitened_matrix(u_tilde, max_abs)
    }

    fn from_whitened_matrix(mut u_tilde: DMatrix<f64>, max_abs: f64) -> Option<Self> {
        let (p_dim, k) = u_tilde.shape();
        if max_abs == 0.0 {
            return Some(Self {
                basis: WhitenedBasis::None,
            });
        }
        let inv_from_sv = |sv: &DVector<f64>| -> Vec<f64> {
            sv.iter()
                .map(|&s| {
                    let sigma = s * max_abs;
                    if !sigma.is_finite() || sigma > 1e150 {
                        0.0
                    } else if sigma > 1.0 {
                        let inv = 1.0 / sigma;
                        (inv * inv) / (1.0 + inv * inv)
                    } else {
                        1.0 / (1.0 + sigma * sigma)
                    }
                })
                .collect()
        };
        if k > 96 && p_dim >= 2 * k {
            let qr = u_tilde.qr();
            let q0 = qr.q();
            let mut r0 = qr.r();
            // For high-rank tall matrices with moderate singular values (<= 1e11), double thin QR
            // solves (I + R_0 R_0^T) via R_B^T R_B = [R_0^T; I]^T [R_0^T; I] without squaring
            // sigma or paying O(k^3) iterative SVD shifts.
            if k > 192 && max_abs <= 1e11 {
                let mut aug = DMatrix::<f64>::zeros(2 * k, k);
                for r in 0..k {
                    for c in r..k {
                        aug[(c, r)] = r0[(r, c)];
                    }
                    aug[(k + r, r)] = 1.0;
                }
                let r_b = aug.qr().r();
                if r_b.iter().all(|v| v.is_finite()) && (0..k).all(|i| r_b[(i, i)].abs() > 1e-15) {
                    return Some(Self {
                        basis: WhitenedBasis::FactoredQr { q0, r_b },
                    });
                }
            }
            r0 /= max_abs;
            let svd = r0.svd(true, false);
            let u_r = svd.u?;
            let inv_1p_s2 = inv_from_sv(&svd.singular_values);
            Some(Self {
                basis: WhitenedBasis::FactoredSvd { q0, u_r, inv_1p_s2 },
            })
        } else {
            u_tilde /= max_abs;
            let svd = u_tilde.svd(true, false);
            let q_mat = svd.u?;
            let inv_1p_s2 = inv_from_sv(&svd.singular_values);
            Some(Self {
                basis: WhitenedBasis::Svd { q_mat, inv_1p_s2 },
            })
        }
    }

    /// Applies `out = (L_0 L_0^T + U U^T)^{-1} rhs` and returns `rhs^T out >= 0`.
    fn apply(
        &self,
        rhs: &[f64],
        mut solve_l: impl FnMut(&[f64], &mut [f64]),
        mut solve_lt_in_place: impl FnMut(&mut [f64]),
        out: &mut [f64],
    ) -> Option<f64> {
        solve_l(rhs, out);
        if !out.iter().all(|v| v.is_finite()) {
            return None;
        }
        let quad = match &self.basis {
            WhitenedBasis::None => dot_slice(out, out),
            WhitenedBasis::Svd { q_mat, inv_1p_s2 } => {
                let r_rank = inv_1p_s2.len();
                let mut out_dv = DVector::from_column_slice(out);
                let mut c = DVector::<f64>::zeros(r_rank);
                for _ in 0..2 {
                    let d = q_mat.tr_mul(&out_dv);
                    c += &d;
                    out_dv -= q_mat * &d;
                }
                let mut quad_acc = out_dv.dot(&out_dv);
                let mut coeff = DVector::<f64>::zeros(r_rank);
                for i in 0..r_rank {
                    let ci = c[i];
                    let inv_val = inv_1p_s2[i];
                    quad_acc += ci * ci * inv_val;
                    coeff[i] = ci * inv_val;
                }
                out_dv += q_mat * &coeff;
                out.copy_from_slice(out_dv.as_slice());
                quad_acc
            }
            WhitenedBasis::FactoredSvd { q0, u_r, inv_1p_s2 } => {
                let k = q0.ncols();
                let r_rank = inv_1p_s2.len();
                let mut out_dv = DVector::from_column_slice(out);
                let mut c0 = DVector::<f64>::zeros(k);
                for _ in 0..2 {
                    let d = q0.tr_mul(&out_dv);
                    c0 += &d;
                    out_dv -= q0 * &d;
                }
                let c = u_r.tr_mul(&c0);
                let mut quad_acc = out_dv.dot(&out_dv);
                let mut coeff_r = DVector::<f64>::zeros(r_rank);
                for i in 0..r_rank {
                    let ci = c[i];
                    let inv_val = inv_1p_s2[i];
                    quad_acc += ci * ci * inv_val;
                    coeff_r[i] = ci * inv_val;
                }
                let coeff_0 = u_r * &coeff_r;
                out_dv += q0 * &coeff_0;
                out.copy_from_slice(out_dv.as_slice());
                quad_acc
            }
            WhitenedBasis::FactoredQr { q0, r_b } => {
                let k = q0.ncols();
                let mut out_dv = DVector::from_column_slice(out);
                let mut c0 = DVector::<f64>::zeros(k);
                for _ in 0..2 {
                    let d = q0.tr_mul(&out_dv);
                    c0 += &d;
                    out_dv -= q0 * &d;
                }
                // Solve R_B^T y = c0 (R_B upper triangular).
                let mut y = vec![0.0_f64; k];
                for i in 0..k {
                    let mut acc = c0[i];
                    for j in 0..i {
                        acc -= r_b[(j, i)] * y[j];
                    }
                    y[i] = acc / r_b[(i, i)];
                }
                let quad_acc = out_dv.dot(&out_dv) + dot_slice(&y, &y);
                // Solve R_B x = y.
                let mut x = DVector::<f64>::zeros(k);
                for i in (0..k).rev() {
                    let mut acc = y[i];
                    for j in (i + 1)..k {
                        acc -= r_b[(i, j)] * x[j];
                    }
                    x[i] = acc / r_b[(i, i)];
                }
                out_dv += q0 * &x;
                out.copy_from_slice(out_dv.as_slice());
                quad_acc
            }
        };
        solve_lt_in_place(out);
        if !quad.is_finite() || !out.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(quad)
    }
}

/// Backward-stable solver for $(L_0 L_0^T + U U^T) s = -g$ without forming $U U^T$ or
/// $U^T (L_0 L_0^T)^{-1} U$, returning `(s, exact_dec_sq)` where `exact_dec_sq = g^T H^{-1} g >= 0`.
fn solve_whitened_low_rank_spd(
    p_dim: usize,
    rhs_grad: &[f64],
    u_cols: &[Vec<f64>],
    mut solve_l: impl FnMut(&[f64], &mut [f64]),
    solve_lt_in_place: impl FnMut(&mut [f64]),
) -> Option<(Vec<f64>, f64)> {
    let factor = WhitenedLowRankFactor::build(p_dim, u_cols, &mut solve_l)?;
    let mut out = vec![0.0_f64; p_dim];
    let exact_dec_sq = factor.apply(rhs_grad, solve_l, solve_lt_in_place, &mut out)?;
    for v in &mut out {
        *v = -*v;
    }
    Some((out, exact_dec_sq))
}

fn solve_dense_h0_whitened_low_rank(
    h0: &DMatrix<f64>,
    rhs_grad: &[f64],
    u_cols: &[Vec<f64>],
) -> Option<(Vec<f64>, f64, bool)> {
    let p_dim = rhs_grad.len();
    if p_dim == 0 || !h0.iter().all(|v| v.is_finite()) || !rhs_grad.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut diag_scale = Vec::with_capacity(p_dim);
    for i in 0..p_dim {
        let d = h0[(i, i)];
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        diag_scale.push(d.sqrt());
    }
    let mut h0_scaled = DMatrix::<f64>::zeros(p_dim, p_dim);
    for i in 0..p_dim {
        for j in i..p_dim {
            let v = (h0[(i, j)] / diag_scale[i]) / diag_scale[j];
            if !v.is_finite() {
                return None;
            }
            h0_scaled[(i, j)] = v;
            h0_scaled[(j, i)] = v;
        }
    }
    let (chol, had_jitter) = if let Some(ch) = h0_scaled.clone().cholesky() {
        (ch, false)
    } else {
        let mut jittered = h0_scaled;
        for i in 0..p_dim {
            jittered[(i, i)] += 1e-14;
        }
        (jittered.cholesky()?, true)
    };
    let l_hat = chol.unpack();
    let solve_l = |rhs: &[f64], out: &mut [f64]| {
        for r in 0..p_dim {
            let mut acc = rhs[r] / diag_scale[r];
            for c in 0..r {
                acc -= l_hat[(r, c)] * out[c];
            }
            out[r] = acc / l_hat[(r, r)];
        }
    };
    let solve_lt_in_place = |x: &mut [f64]| {
        for r in (0..p_dim).rev() {
            let mut acc = x[r];
            for c in (r + 1)..p_dim {
                acc -= l_hat[(c, r)] * x[c];
            }
            x[r] = acc / l_hat[(r, r)];
        }
        for r in 0..p_dim {
            x[r] /= diag_scale[r];
        }
    };
    let (s, dec_sq) =
        solve_whitened_low_rank_spd(p_dim, rhs_grad, u_cols, solve_l, solve_lt_in_place)?;
    Some((s, dec_sq, had_jitter))
}

impl ConvexSignatureProblem<'_> {
    fn solve_dense_cvar_reduced_whitened(
        &self,
        mf: &MatrixFreeEval,
        rhs_grad: &[f64],
    ) -> Option<(Vec<f64>, f64)> {
        let p_dim = self.theta_dim;
        let OceHessOp::SmoothCvarReduced {
            active_paths,
            g_bar,
            h_ww,
        } = &mf.oce_op
        else {
            return None;
        };
        let sig_paths: Vec<(usize, f64)> = if *h_ww > 0.0 && h_ww.is_finite() {
            active_paths
                .iter()
                .copied()
                .filter(|&(_, b)| b > 0.0)
                .collect()
        } else {
            Vec::new()
        };
        if sig_paths.len() > 256 {
            return None;
        }
        let mut h0 = DMatrix::<f64>::zeros(p_dim, p_dim);
        self.assemble_pathwise_hessian(&mf.eval, &mf.a_w, &mut h0);
        let u_cols: Vec<Vec<f64>> = sig_paths
            .iter()
            .map(|&(p, b_p)| {
                let sb = b_p.sqrt();
                let gp = &mf.eval.g_paths[p];
                (0..p_dim).map(|j| sb * (gp[j] - g_bar[j])).collect()
            })
            .collect();
        let (s, dec_sq, had_jitter) = solve_dense_h0_whitened_low_rank(&h0, rhs_grad, &u_cols)?;
        let dd = dot_slice(rhs_grad, &s);
        if !dd.is_finite() || dd >= 0.0 {
            return None;
        }
        if had_jitter {
            let g_norm = dot_slice(rhs_grad, rhs_grad).sqrt();
            if g_norm > 0.0 {
                let mut hv = vec![0.0_f64; p_dim];
                self.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &s, &mut hv);
                let rel_r = (0..p_dim)
                    .map(|j| (hv[j] + rhs_grad[j]).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / g_norm;
                if !rel_r.is_finite() || rel_r > 1e-2 {
                    return None;
                }
            }
        }
        Some((s, dec_sq))
    }

    fn solve_dense_cvar_joint_whitened(
        &self,
        z: &[f64],
        alpha: f64,
        eta: f64,
        eps_override: Option<f64>,
        grad: &[f64],
        hess_check: Option<&DMatrix<f64>>,
    ) -> Option<(Vec<f64>, f64)> {
        let p_dim = self.theta_dim;
        let w = z[p_dim];
        let eval = self
            .eval_paths_with_eps(&z[..p_dim], true, eps_override)
            .ok()?;
        let risk = OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta: eta,
        };
        let (_, _, a_w, _) = evaluate_oce_risk_and_weights(&eval.losses, risk, Some(w)).ok()?;
        let scale = 1.0 / ((self.n_paths as f64) * (1.0 - alpha));
        let mut active_paths = Vec::new();
        let mut h_ww = 0.0_f64;
        for (p, &lp) in eval.losses.iter().enumerate() {
            let b_p = scale * softplus_val_d1_d2(lp - w, eta).2;
            if b_p > 0.0 {
                h_ww += b_p;
                active_paths.push((p, b_p));
            }
        }
        if !h_ww.is_finite() || h_ww <= 0.0 || active_paths.len() > 256 {
            return None;
        }
        let mut g_bar = vec![0.0_f64; p_dim];
        for &(p, b_p) in &active_paths {
            let wt = b_p / h_ww;
            let gp = &eval.g_paths[p];
            for j in 0..p_dim {
                g_bar[j] += wt * gp[j];
            }
        }
        let g_w = grad[p_dim];
        let g_eff: Vec<f64> = (0..p_dim).map(|j| grad[j] + g_w * g_bar[j]).collect();
        let mut h0 = DMatrix::<f64>::zeros(p_dim, p_dim);
        self.assemble_pathwise_hessian(&eval, &a_w, &mut h0);
        let u_cols: Vec<Vec<f64>> = active_paths
            .iter()
            .map(|&(p, b_p)| {
                let sb = b_p.sqrt();
                let gp = &eval.g_paths[p];
                (0..p_dim).map(|j| sb * (gp[j] - g_bar[j])).collect()
            })
            .collect();
        let (s_theta, dec_sq_theta, had_jitter) =
            solve_dense_h0_whitened_low_rank(&h0, &g_eff, &u_cols)?;
        let s_w = -g_w / h_ww + dot_slice(&g_bar, &s_theta);
        let exact_dec_sq = dec_sq_theta + (g_w * g_w) / h_ww;
        if !s_w.is_finite() || !exact_dec_sq.is_finite() {
            return None;
        }
        let mut s_joint = Vec::with_capacity(p_dim + 1);
        s_joint.extend_from_slice(&s_theta);
        s_joint.push(s_w);
        if let Some(hess) = hess_check {
            let dd = dot_slice(grad, &s_joint);
            if !dd.is_finite() || dd >= 0.0 {
                return None;
            }
            if had_jitter {
                let dim = grad.len();
                let g_norm = dot_slice(grad, grad).sqrt();
                if g_norm > 0.0 {
                    let s_dv = DVector::from_column_slice(&s_joint);
                    let hs = hess * &s_dv;
                    let rel_r = (0..dim)
                        .map(|j| (hs[j] + grad[j]).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        / g_norm;
                    if !rel_r.is_finite() || rel_r > 1e-2 {
                        return None;
                    }
                }
            }
        } else if had_jitter {
            return None;
        }
        Some((s_joint, exact_dec_sq))
    }
}

pub(super) struct ConvexSolveOutput {
    pub(super) z_star: Vec<f64>,
    pub(super) grad_inf_norm: f64,
    pub(super) iterations: usize,
    pub(super) converged: bool,
    pub(super) hessian: Option<DMatrix<f64>>,
}

fn solve_scaled_spd_system(mat: &DMatrix<f64>, rhs: &[f64]) -> Option<Vec<f64>> {
    let dim = rhs.len();
    if dim == 0 || !mat.iter().all(|v| v.is_finite()) || !rhs.iter().all(|v| v.is_finite()) {
        return None;
    }
    let diag_scale: Vec<f64> = (0..dim)
        .map(|i| mat[(i, i)].abs().max(1e-12).sqrt())
        .collect();
    let mut h_scaled = DMatrix::<f64>::zeros(dim, dim);
    for i in 0..dim {
        for j in i..dim {
            let v = (mat[(i, j)] / diag_scale[i]) / diag_scale[j];
            if !v.is_finite() {
                return None;
            }
            h_scaled[(i, j)] = v;
            h_scaled[(j, i)] = v;
        }
    }
    let b_scaled = DVector::from_fn(dim, |i, _| rhs[i] / diag_scale[i]);
    let mut mu = 0.0_f64;
    for attempt in 0..16 {
        let mut m_try = h_scaled.clone();
        if mu > 0.0 {
            for i in 0..dim {
                m_try[(i, i)] += mu;
            }
        }
        if let Some(chol) = m_try.cholesky() {
            let x_scaled = chol.solve(&b_scaled);
            let x: Vec<f64> = (0..dim).map(|i| x_scaled[i] / diag_scale[i]).collect();
            if x.iter().all(|v| v.is_finite()) {
                return Some(x);
            }
        }
        mu = if attempt == 0 { 1e-14 } else { mu * 10.0 };
    }
    None
}

fn compute_damped_newton_step(grad: &[f64], hess: &DMatrix<f64>) -> (DVector<f64>, f64, bool) {
    let dim = grad.len();
    let grad_inf = inf_norm(grad);
    let neg_g: Vec<f64> = grad.iter().map(|&g| -g).collect();
    let step_vec = solve_scaled_spd_system(hess, &neg_g).and_then(|x| {
        let dd = dot_slice(grad, &x);
        (dd.is_finite() && dd < 0.0).then(|| DVector::from_vec(x))
    });
    let mut step = step_vec.unwrap_or_else(|| {
        DVector::from_fn(dim, |i, _| {
            let d = hess[(i, i)];
            if d.is_finite() {
                -grad[i] / d.abs().max(1e-6)
            } else {
                -grad[i]
            }
        })
    });
    let mut dir_deriv: f64 = grad.iter().zip(step.iter()).map(|(&g, &d)| g * d).sum();
    let mut used_sd = false;
    if (!step.iter().all(|v| v.is_finite()) || !dir_deriv.is_finite() || dir_deriv >= 0.0)
        && grad_inf > 0.0
    {
        step = DVector::from_fn(dim, |i, _| -grad[i] / grad_inf);
        dir_deriv = grad.iter().zip(step.iter()).map(|(&g, &d)| g * d).sum();
        used_sd = true;
    }
    (step, dir_deriv, used_sd)
}

enum MfPreconditioner {
    BlockTridiag(BlockTridiagPreconditioner),
    WoodburyCholesky {
        m0: BlockTridiagPreconditioner,
        u_mat: DMatrix<f64>,
        v_mat: DMatrix<f64>,
        schur_diag: Vec<f64>,
        schur_chol: nalgebra::Cholesky<f64, nalgebra::Dyn>,
    },
    WoodburyWhitened {
        m0: BlockTridiagPreconditioner,
        factor: WhitenedLowRankFactor,
    },
}

impl MfPreconditioner {
    /// Applies `out = P^{-1} rhs` and returns `Some(rhs^T out)` when finite.
    fn solve(&self, rhs: &[f64], out: &mut [f64]) -> Option<f64> {
        match self {
            Self::BlockTridiag(m) => {
                m.solve(rhs, out);
                out.iter()
                    .all(|v| v.is_finite())
                    .then(|| dot_slice(rhs, out))
            }
            Self::WoodburyCholesky {
                m0,
                u_mat,
                v_mat,
                schur_diag,
                schur_chol,
            } => {
                m0.solve(rhs, out);
                let mut q = u_mat.tr_mul(&DVectorView::from_slice(out, out.len()));
                for (qi, &sd) in q.iter_mut().zip(schur_diag.iter()) {
                    *qi /= sd;
                }
                schur_chol.solve_mut(&mut q);
                for (qi, &sd) in q.iter_mut().zip(schur_diag.iter()) {
                    *qi /= sd;
                    if !qi.is_finite() {
                        return None;
                    }
                }
                let corr = v_mat * &q;
                for (dst, &ci) in out.iter_mut().zip(corr.iter()) {
                    *dst -= ci;
                }
                out.iter()
                    .all(|v| v.is_finite())
                    .then(|| dot_slice(rhs, out))
            }
            Self::WoodburyWhitened { m0, factor } => factor.apply(
                rhs,
                |r, o| m0.solve_l(r, o),
                |x| m0.solve_lt_in_place(x),
                out,
            ),
        }
    }
}

fn solve_matrix_free_newton_step(
    prob: &ConvexSignatureProblem<'_>,
    mf: &MatrixFreeEval,
    rhs_grad: &[f64],
    cg_rel_tol: f64,
) -> (DVector<f64>, f64, f64, bool) {
    let p_dim = prob.theta_dim;
    let g_norm = dot_slice(rhs_grad, rhs_grad).sqrt();
    let g_inf = inf_norm(rhs_grad);
    if !g_norm.is_finite() || g_norm == 0.0 {
        return (DVector::zeros(p_dim), 0.0, 0.0, false);
    }

    let neg_g: Vec<f64> = rhs_grad.iter().map(|&g| -g).collect();
    let mut hv_buf = vec![0.0_f64; p_dim];
    let mut warm_s: Option<(Vec<f64>, f64, f64)> = None;
    let mut custom_precond: Option<MfPreconditioner> = None;

    let eval_cand = |s: &[f64], hv_buf: &mut [f64]| -> Option<(f64, f64, f64)> {
        if !s.iter().all(|v| v.is_finite()) {
            return None;
        }
        prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, s, hv_buf);
        let r_norm = (0..p_dim)
            .map(|j| (neg_g[j] - hv_buf[j]).powi(2))
            .sum::<f64>()
            .sqrt();
        let rel_r = r_norm / g_norm;
        let dd = dot_slice(rhs_grad, s);
        (r_norm.is_finite() && rel_r.is_finite() && dd.is_finite()).then_some((r_norm, rel_r, dd))
    };

    let solve_refined =
        |op: &MfPreconditioner, hv_buf: &mut [f64]| -> Option<(Vec<f64>, f64, f64, f64)> {
            let mut s = vec![0.0_f64; p_dim];
            op.solve(&neg_g, &mut s)?;
            let (mut r_norm, mut rel_r, mut dd) = eval_cand(&s, hv_buf)?;
            if r_norm > 1e-10 * g_norm {
                let r: Vec<f64> = (0..p_dim).map(|j| neg_g[j] - hv_buf[j]).collect();
                let mut ds = vec![0.0_f64; p_dim];
                if op.solve(&r, &mut ds).is_some() {
                    let s_ref: Vec<f64> = s.iter().zip(ds.iter()).map(|(&a, &b)| a + b).collect();
                    if let Some((r_ref, rel_ref, dd_ref)) = eval_cand(&s_ref, hv_buf)
                        && r_ref < r_norm
                        && (dd_ref < 0.0 || dd >= 0.0)
                    {
                        s = s_ref;
                        r_norm = r_ref;
                        rel_r = rel_ref;
                        dd = dd_ref;
                    }
                }
            }
            Some((s, r_norm, rel_r, dd))
        };

    // Low-rank Woodbury / whitened-SVD solve & PCG preconditioner for SmoothCvar on block-tridiagonal M_0.
    if let OceHessOp::SmoothCvarReduced {
        active_paths,
        g_bar,
        h_ww,
    } = &mf.oce_op
    {
        let b_max = active_paths.iter().map(|&(_, b)| b).fold(0.0_f64, f64::max);
        let sig_paths: Vec<(usize, f64)> = if *h_ww > 0.0 && h_ww.is_finite() && b_max > 0.0 {
            let cut = 1e-16 * b_max;
            active_paths
                .iter()
                .copied()
                .filter(|&(_, b)| b >= cut)
                .collect()
        } else {
            Vec::new()
        };
        let woodbury_cap = MAX_WOODBURY_RANK.min(p_dim / 2 + 128);
        if sig_paths.len() <= woodbury_cap {
            let m0 = prob.build_block_tridiag_preconditioner(&mf.eval, &mf.a_w, None);
            let direct_tol = if m0.is_exact_pathwise {
                cg_rel_tol.clamp(1e-6, 1e-3)
            } else {
                cg_rel_tol
            };
            match sig_paths.len() {
                0 => {
                    let op = MfPreconditioner::BlockTridiag(m0);
                    if let Some((s, r_norm, rel_r, dd)) = solve_refined(&op, &mut hv_buf) {
                        if dd < 0.0 && rel_r <= direct_tol {
                            return (DVector::from_vec(s), dd, rel_r, false);
                        }
                        if dd < 0.0 && rel_r < 1.0 {
                            warm_s = Some((s, r_norm, dd));
                        }
                    }
                    custom_precond = Some(op);
                }
                k => {
                    let mut u_mat = DMatrix::<f64>::zeros(p_dim, k);
                    for (col_idx, &(p, b_p)) in sig_paths.iter().enumerate() {
                        let sb = b_p.sqrt();
                        let gp = &mf.eval.g_paths[p];
                        let dst = &mut u_mat.as_mut_slice()[col_idx * p_dim..(col_idx + 1) * p_dim];
                        for j in 0..p_dim {
                            dst[j] = sb * (gp[j] - g_bar[j]);
                        }
                    }

                    // Try fast Cholesky Woodbury when I + U^T M_0^{-1} U is well-conditioned.
                    let mut v_mat = DMatrix::<f64>::zeros(p_dim, k);
                    let mut max_diag = 1.0_f64;
                    let mut chol_viable = true;
                    for col_idx in 0..k {
                        let u_col = &u_mat.as_slice()[col_idx * p_dim..(col_idx + 1) * p_dim];
                        let v_col =
                            &mut v_mat.as_mut_slice()[col_idx * p_dim..(col_idx + 1) * p_dim];
                        m0.solve(u_col, v_col);
                        let diag_i = 1.0 + dot_slice(u_col, v_col);
                        if !diag_i.is_finite() || diag_i > 1e12 {
                            chol_viable = false;
                            break;
                        }
                        max_diag = max_diag.max(diag_i);
                    }

                    let mut m0_opt = Some(m0);
                    let mut u_mat_opt = Some(u_mat);
                    if chol_viable {
                        let u_ref = u_mat_opt.as_ref().unwrap();
                        let mut schur = u_ref.tr_mul(&v_mat);
                        for i in 0..k {
                            schur[(i, i)] += 1.0;
                            for j in (i + 1)..k {
                                let sym = 0.5 * (schur[(i, j)] + schur[(j, i)]);
                                schur[(i, j)] = sym;
                                schur[(j, i)] = sym;
                            }
                        }
                        let schur_diag: Vec<f64> = (0..k)
                            .map(|i| schur[(i, i)].abs().max(1e-12).sqrt())
                            .collect();
                        for i in 0..k {
                            for j in i..k {
                                let v = (schur[(i, j)] / schur_diag[i]) / schur_diag[j];
                                schur[(i, j)] = v;
                                schur[(j, i)] = v;
                            }
                        }
                        if let Some(schur_chol) = schur.cholesky() {
                            let op = MfPreconditioner::WoodburyCholesky {
                                m0: m0_opt.take().unwrap(),
                                u_mat: u_mat_opt.take().unwrap(),
                                v_mat,
                                schur_diag,
                                schur_chol,
                            };
                            let mut chol_ok = false;
                            if let Some((s, r_norm, rel_r, dd)) = solve_refined(&op, &mut hv_buf) {
                                if dd < 0.0 && rel_r <= direct_tol {
                                    return (DVector::from_vec(s), dd, rel_r, false);
                                }
                                if dd < 0.0 && rel_r < 1.0 {
                                    warm_s = Some((s, r_norm, dd));
                                    chol_ok = rel_r <= 1e-2;
                                }
                            }
                            if max_diag <= 1e6 || (max_diag <= 1e10 && chol_ok) {
                                custom_precond = Some(op);
                            } else if let MfPreconditioner::WoodburyCholesky { m0, u_mat, .. } = op
                            {
                                m0_opt = Some(m0);
                                u_mat_opt = Some(u_mat);
                            }
                        }
                    }

                    // Backward-stable whitened SVD operator for ill-conditioned / huge O(1/eta) subspaces.
                    if custom_precond.is_none()
                        && let (Some(m0), Some(u_mat)) = (m0_opt, u_mat_opt)
                        && let Some(factor) =
                            WhitenedLowRankFactor::build_from_mat(&u_mat, |r, o| m0.solve_l(r, o))
                    {
                        let op = MfPreconditioner::WoodburyWhitened { m0, factor };
                        if let Some((s, r_norm, rel_r, dd)) = solve_refined(&op, &mut hv_buf) {
                            if dd < 0.0 && rel_r <= direct_tol {
                                return (DVector::from_vec(s), dd, rel_r, false);
                            }
                            if dd < 0.0
                                && rel_r < 1.0
                                && warm_s.as_ref().is_none_or(|(_, wr, _)| r_norm < *wr)
                            {
                                warm_s = Some((s, r_norm, dd));
                            }
                        }
                        custom_precond = Some(op);
                    }
                }
            }
        }
    }

    // Matrix-free Preconditioned Conjugate Gradient with Woodbury-augmented or block-tridiagonal preconditioner.
    let precond = custom_precond.unwrap_or_else(|| {
        MfPreconditioner::BlockTridiag(prob.build_block_tridiag_preconditioner(
            &mf.eval,
            &mf.a_w,
            Some(&mf.oce_op),
        ))
    });
    let mut s = warm_s
        .as_ref()
        .map(|(v, _, _)| v.clone())
        .unwrap_or_else(|| vec![0.0_f64; p_dim]);
    let mut r = vec![0.0_f64; p_dim];
    if s.iter().any(|&v| v != 0.0) {
        prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &s, &mut hv_buf);
        for j in 0..p_dim {
            r[j] = neg_g[j] - hv_buf[j];
        }
    } else {
        r.copy_from_slice(&neg_g);
    }

    let mut best_s = s.clone();
    let mut best_r_norm = dot_slice(&r, &r).sqrt();
    let mut best_dd = dot_slice(rhs_grad, &s);

    let mut z = vec![0.0_f64; p_dim];
    let mut rz = precond.solve(&r, &mut z).unwrap_or(0.0);
    let mut p = z.clone();
    let max_cg = p_dim.clamp(80, 250);
    let abs_tol = cg_rel_tol * g_norm;

    if rz.is_finite() && rz > 0.0 {
        for iter in 0..max_cg {
            if best_r_norm <= abs_tol && best_dd < 0.0 {
                break;
            }
            prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &p, &mut hv_buf);
            let pap = dot_slice(&p, &hv_buf);
            if !pap.is_finite() || pap <= 0.0 {
                break;
            }
            let alpha_cg = rz / pap;
            if !alpha_cg.is_finite() || alpha_cg <= 0.0 {
                break;
            }
            for j in 0..p_dim {
                s[j] += alpha_cg * p[j];
            }
            if (iter + 1) % 40 == 0 {
                prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &s, &mut hv_buf);
                for j in 0..p_dim {
                    r[j] = neg_g[j] - hv_buf[j];
                }
            } else {
                for j in 0..p_dim {
                    r[j] -= alpha_cg * hv_buf[j];
                }
            }
            let r_norm = dot_slice(&r, &r).sqrt();
            let dd = dot_slice(rhs_grad, &s);
            if r_norm.is_finite() && dd.is_finite() && dd < 0.0 && r_norm < best_r_norm {
                best_r_norm = r_norm;
                best_dd = dd;
                best_s.copy_from_slice(&s);
            }
            if !r_norm.is_finite() || r_norm <= abs_tol {
                break;
            }
            let Some(rz_new) = precond.solve(&r, &mut z) else {
                break;
            };
            if !rz_new.is_finite() || rz_new <= 0.0 {
                break;
            }
            let beta = rz_new / rz;
            for j in 0..p_dim {
                p[j] = z[j] + beta * p[j];
            }
            rz = rz_new;
        }
    }

    if best_s.iter().all(|v| v.is_finite()) && best_dd.is_finite() && best_dd < 0.0 {
        prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &best_s, &mut hv_buf);
        let true_r = (0..p_dim)
            .map(|j| (neg_g[j] - hv_buf[j]).powi(2))
            .sum::<f64>()
            .sqrt();
        if let Some((ws, wr, wdd)) = warm_s
            && wr < true_r
            && wdd < 0.0
        {
            return (DVector::from_vec(ws), wdd, wr / g_norm, false);
        }
        return (DVector::from_vec(best_s), best_dd, true_r / g_norm, false);
    }
    if let Some((ws, wr, wdd)) = warm_s
        && wdd < 0.0
    {
        return (DVector::from_vec(ws), wdd, wr / g_norm, false);
    }

    if precond.solve(&neg_g, &mut z).is_some() {
        let dd_p = dot_slice(rhs_grad, &z);
        if z.iter().all(|v| v.is_finite()) && dd_p.is_finite() && dd_p < 0.0 {
            prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &z, &mut hv_buf);
            let true_r = (0..p_dim)
                .map(|j| (neg_g[j] - hv_buf[j]).powi(2))
                .sum::<f64>()
                .sqrt();
            return (DVector::from_vec(z), dd_p, true_r / g_norm, false);
        }
    }

    let sd = DVector::from_fn(p_dim, |i, _| -rhs_grad[i] / g_inf);
    let dd_sd: f64 = rhs_grad.iter().zip(sd.iter()).map(|(&g, &d)| g * d).sum();
    (sd, dd_sd, 1.0, true)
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

pub(super) fn smooth_cvar_loss_scale(prob: &ConvexSignatureProblem<'_>) -> f64 {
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
pub(super) fn smooth_cvar_eta_ulp_floor(loss_scale: f64) -> f64 {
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

pub(super) fn solve_convex_signature_problem(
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
