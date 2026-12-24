use super::driver::smooth_cvar_loss_scale;
use super::{
    add_rect_mat_outer, add_rect_sym_outer, add_sym_full_outer_lower, add_sym_mat_outer,
    coord_sens_from_g_paths, dot_slice, mirror_lower_to_upper,
};
use crate::deep_and_signature_hedging::{
    DeepHedgingError, HedgingPathBatch, OceRiskMeasure, SignatureFeatureLayout,
    SignatureHedgingConfig, SignaturePolicyMode, block_off_len, compute_path_features_f64, dim_err,
    evaluate_oce_risk_and_weights, smooth_abs_val_d1_d2, soft_box_val_d1_d2, softplus_val_d1_d2,
    solve_optimal_smooth_cvar_w,
};
use nalgebra::DMatrix;

pub(in crate::deep_and_signature_hedging) struct ConvexSignatureProblem<'a> {
    pub(in crate::deep_and_signature_hedging) n_paths: usize,
    pub(in crate::deep_and_signature_hedging) n_steps: usize,
    pub(in crate::deep_and_signature_hedging) asset_dim: usize,
    pub(in crate::deep_and_signature_hedging) feature_dim: usize,
    pub(in crate::deep_and_signature_hedging) policy_mode: SignaturePolicyMode,
    pub(in crate::deep_and_signature_hedging) theta_dim: usize,
    pub(in crate::deep_and_signature_hedging) disc_payoffs: Vec<f64>,
    pub(in crate::deep_and_signature_hedging) dfs: Vec<f64>,
    pub(in crate::deep_and_signature_hedging) ds: Vec<Vec<Vec<f64>>>,
    pub(in crate::deep_and_signature_hedging) prop_coeff: Vec<Vec<Vec<f64>>>,
    pub(in crate::deep_and_signature_hedging) features: Vec<Vec<Vec<f64>>>,
    pub(in crate::deep_and_signature_hedging) config: &'a SignatureHedgingConfig,
}

pub(super) struct ObjGradHess {
    pub(super) obj: f64,
    pub(super) grad: Vec<f64>,
    pub(super) hess: Option<DMatrix<f64>>,
    pub(super) coord_sens: Vec<f64>,
}

pub(super) struct PathLossEval {
    pub(super) losses: Vec<f64>,
    pub(super) g_paths: Vec<Vec<f64>>,
    pub(super) d_tridiag: Vec<Vec<f64>>,
    pub(super) box_curv: Vec<Vec<f64>>,
}

pub(super) struct ReducedSmoothCvarEval {
    pub(super) obj: f64,
    pub(super) grad: Vec<f64>,
    pub(super) hess: Option<DMatrix<f64>>,
    pub(super) w_star: f64,
}

pub(super) enum OceHessOp {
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

pub(super) struct MatrixFreeEval {
    pub(super) obj: f64,
    pub(super) grad: Vec<f64>,
    pub(super) w_star: f64,
    pub(super) d_obj_dw: f64,
    pub(super) a_w: Vec<f64>,
    pub(super) eval: PathLossEval,
    pub(super) oce_op: OceHessOp,
}

impl<'a> ConvexSignatureProblem<'a> {
    pub(in crate::deep_and_signature_hedging) fn new(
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
    pub(in crate::deep_and_signature_hedging) fn has_cvar_w(&self) -> bool {
        matches!(self.config.risk_measure, OceRiskMeasure::SmoothCvar { .. })
    }

    #[inline]
    pub(super) fn total_opt_dim(&self) -> usize {
        self.theta_dim + usize::from(self.has_cvar_w())
    }

    pub(in crate::deep_and_signature_hedging) fn eval_path_deltas(
        &self,
        theta: &[f64],
        p: usize,
        deltas_out: &mut [f64],
    ) {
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
    pub(super) fn eval_losses_and_dl_dd(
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

    pub(super) fn pullback_weighted_grad(
        &self,
        theta: &[f64],
        dl_dd_all: &[f64],
        a_w: &[f64],
    ) -> Vec<f64> {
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

    pub(super) fn eval_paths_with_eps(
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

    pub(super) fn weighted_obj_and_grad(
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

    pub(super) fn build_oce_op(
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

    pub(super) fn assemble_pathwise_hessian(
        &self,
        eval: &PathLossEval,
        a_w: &[f64],
        hess: &mut DMatrix<f64>,
    ) {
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

    pub(super) fn assemble_oce_hessian(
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

    pub(super) fn apply_pathwise_hess_vec(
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

    pub(super) fn apply_hess_vec(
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

    pub(super) fn eval_matrix_free_reduced_cvar(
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

    pub(super) fn eval_matrix_free_convex(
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

    pub(super) fn eval_reduced_smooth_cvar_with_eps(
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

    pub(super) fn eval_projected_smooth_cvar_joint(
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

    pub(super) fn eval_obj_grad_hess(
        &self,
        z: &[f64],
        compute_hess: bool,
    ) -> Result<ObjGradHess, DeepHedgingError> {
        self.eval_obj_grad_hess_with_overrides(z, compute_hess, None, None)
    }

    pub(super) fn eval_obj_grad_hess_with_overrides(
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

    pub(super) fn accumulate_pathwise_into_chains(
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

    pub(super) fn accumulate_oce_diag_blocks(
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

    pub(super) fn build_chain_layout(&self, couple_assets: bool) -> Vec<Vec<(usize, usize)>> {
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

    pub(super) fn max_abs_delta(&self, theta: &[f64]) -> f64 {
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

    pub(super) fn max_prop_coeff(&self) -> f64 {
        self.prop_coeff
            .iter()
            .flatten()
            .flatten()
            .copied()
            .fold(0.0_f64, f64::max)
    }

    #[inline]
    pub(super) fn has_proportional_cost(&self) -> bool {
        self.config
            .friction
            .proportional_costs
            .iter()
            .any(|&c| c > 0.0)
    }

    pub(super) fn feature_sens(&self) -> Vec<f64> {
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
    pub(super) fn smooth_cvar_grad_caps(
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

    pub(super) fn friction_grad_caps(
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
