//! Generic `<T: Real>` path-signature evaluation and optimality-Hessian IFT
//! differentiation for path-signature optimal hedging.

use super::{
    ConvexSignatureProblem, DeepHedgingError, FrictionConfig, GbmMarketSpec, HedgingPayoff,
    IndifferenceBaselineMode, MIN_SMOOTHING_WIDTH, OceRiskMeasure, ProportionalCostBasis,
    SignatureFeatureLayout, SignatureHedgingBasis, SignatureHedgingConfig, SignaturePolicyMode,
    antithetic_index, block_off_len, build_signature_layout, compute_path_features,
    div_ieee_primal, div_ieee_primal_f64, invalid, sigmoid_and_tail_real,
    simulate_gbm_hedging_paths, smooth_abs_deriv_real, smooth_abs_real, smooth_cvar_eta_ulp_floor,
    smooth_cvar_loss_scale, smooth_pos_real, softplus_real, softplus_val_d1_d2,
    solve_convex_signature_problem,
};
use nalgebra::DMatrix;
use ql_ad::{Dual, Real, TapeScope};
use ql_math::PhiloxRng;

/// Payoff family supported by [`try_solve_signature_hedging_ift`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum IftPayoffKind {
    #[default]
    EuropeanCall,
    EuropeanPut,
    AsianCall,
}

/// Risk measure family supported by [`try_solve_signature_hedging_ift`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum IftRiskKind {
    Entropic,
    SmoothCvar { alpha: f64, smoothing_eta: f64 },
    QuadraticMse,
}

/// `<T: Real>`-generic specification for optimality-Hessian IFT differentiation of
/// path-signature optimal hedging wrt $(S_0, \sigma, c_{\text{prop}}, \gamma, K)$.
#[derive(Clone, Debug, PartialEq)]
pub struct SignatureHedgingIftSpec<T: Real = f64> {
    pub spot: T,
    pub vol: T,
    pub rate: T,
    pub dividend: T,
    pub maturity: T,
    pub strike: T,
    pub proportional_cost: T,
    pub quadratic_impact: T,
    pub risk_aversion: T,
    pub payoff_kind: IftPayoffKind,
    pub risk_kind: IftRiskKind,
    pub cost_basis: ProportionalCostBasis,
    pub terminal_liquidation: bool,
    pub smoothing_eps: f64,
    pub payoff_smoothing_eps: f64,
    pub basis: SignatureHedgingBasis,
    pub truncation_level: usize,
    pub policy_mode: SignaturePolicyMode,
    pub recurrent_inertia: f64,
    pub baseline_mode: IndifferenceBaselineMode,
    pub ridge_lambda: f64,
    pub grad_tol: f64,
    pub max_newton_iters: usize,
    pub svd_rel_tol: f64,
    pub n_steps: usize,
    pub n_paths: usize,
    pub antithetic: bool,
    pub seed: u64,
}

impl<T: Real> SignatureHedgingIftSpec<T> {
    fn primal_risk_measure(&self) -> OceRiskMeasure {
        match self.risk_kind {
            IftRiskKind::Entropic => OceRiskMeasure::Entropic {
                risk_aversion: self.risk_aversion.val(),
            },
            IftRiskKind::SmoothCvar {
                alpha,
                smoothing_eta,
            } => OceRiskMeasure::SmoothCvar {
                alpha,
                smoothing_eta,
            },
            IftRiskKind::QuadraticMse => OceRiskMeasure::QuadraticMse {
                variance_weight: self.risk_aversion.val(),
            },
        }
    }
}

/// Lifted `<T: Real>` optimality-Hessian IFT hedging report.
#[derive(Clone, Debug, PartialEq)]
pub struct SignatureHedgingIftReport<T: Real = f64> {
    pub indifference_price: T,
    pub hedged_risk: T,
    pub baseline_risk: T,
    pub initial_hedge: T,
    pub oce_shift_w: T,
    pub optimal_weights: Vec<T>,
    pub kkt_grad_inf_norm: f64,
    pub baseline_kkt_grad_inf_norm: f64,
    pub hessian_condition_number: f64,
    pub iterations: usize,
}

struct RealIftContext<T: Real> {
    n_paths: usize,
    n_steps: usize,
    feature_dim: usize,
    theta_dim: usize,
    policy_mode: SignaturePolicyMode,
    risk_kind: IftRiskKind,
    risk_aversion: T,
    ridge_lambda: f64,
    smoothing_eps: f64,
    terminal_liquidation: bool,
    has_quadratic: bool,
    ds: Vec<Vec<T>>,
    prop_coeff: Vec<Vec<T>>,
    quad_coeff: Vec<T>,
    features: Vec<Vec<Vec<T>>>,
    disc_payoffs: Vec<T>,
}

impl<T: Real> RealIftContext<T> {
    fn eval_losses_and_grads(&self, theta: &[T], compute_grads: bool) -> (Vec<T>, Vec<Vec<T>>) {
        let (p_dim, m, f_dim) = (self.theta_dim, self.n_steps, self.feature_dim);
        let mut losses = Vec::with_capacity(self.n_paths);
        let mut g_paths = if compute_grads {
            Vec::with_capacity(self.n_paths)
        } else {
            Vec::new()
        };
        let mut deltas = vec![T::zero(); m];
        let mut tc_d1 = if compute_grads {
            vec![T::zero(); m + 1]
        } else {
            Vec::new()
        };

        for p in 0..self.n_paths {
            for k in 0..m {
                let (off, len) = block_off_len(self.policy_mode, k, 0, 1, f_dim);
                deltas[k] = if len == 1 {
                    theta[off]
                } else {
                    let mut acc = T::zero();
                    for j in 0..len {
                        acc += theta[off + j] * self.features[p][k][j];
                    }
                    acc
                };
            }
            let mut loss_p = self.disc_payoffs[p];
            for k in 0..=m {
                if k == m && !self.terminal_liquidation {
                    if compute_grads {
                        tc_d1[m] = T::zero();
                    }
                    continue;
                }
                let du = (if k < m { deltas[k] } else { T::zero() })
                    - (if k > 0 { deltas[k - 1] } else { T::zero() });
                let c_k = self.prop_coeff[p][k];
                let mut d1_k = T::zero();
                if c_k.val() != 0.0 || c_k.has_nonzero_derivative_lanes() {
                    loss_p += c_k * smooth_abs_real(du, self.smoothing_eps);
                    if compute_grads {
                        d1_k += c_k * smooth_abs_deriv_real(du, self.smoothing_eps);
                    }
                }
                if self.has_quadratic {
                    let q_k = self.quad_coeff[k];
                    loss_p += du * (q_k * du) * 0.5;
                    if compute_grads {
                        d1_k += q_k * du;
                    }
                }
                if compute_grads {
                    tc_d1[k] = d1_k;
                }
            }
            if compute_grads {
                let mut g_p = vec![T::zero(); p_dim];
                for k in 0..m {
                    loss_p -= deltas[k] * self.ds[p][k];
                    let dl_dd = -self.ds[p][k] + tc_d1[k] - tc_d1[k + 1];
                    let (off, len) = block_off_len(self.policy_mode, k, 0, 1, f_dim);
                    if len == 1 {
                        g_p[off] += dl_dd;
                    } else {
                        for j in 0..len {
                            g_p[off + j] += dl_dd * self.features[p][k][j];
                        }
                    }
                }
                g_paths.push(g_p);
            } else {
                for k in 0..m {
                    loss_p -= deltas[k] * self.ds[p][k];
                }
            }
            losses.push(loss_p);
        }
        (losses, g_paths)
    }

    fn eval_risk_and_kkt_residual(&self, z: &[T]) -> Result<(T, T, Vec<T>), DeepHedgingError> {
        let p_dim = self.theta_dim;
        let has_w = matches!(self.risk_kind, IftRiskKind::SmoothCvar { .. });
        let tot_dim = p_dim + usize::from(has_w);
        let theta = &z[..p_dim];
        let (losses, g_paths) = self.eval_losses_and_grads(theta, true);

        let inv_n = 1.0 / (self.n_paths as f64);
        let mut grad = vec![T::zero(); tot_dim];
        let (risk_val, shift_w) = match self.risk_kind {
            IftRiskKind::Entropic => {
                let g = self.risk_aversion;
                let m_shift = losses
                    .iter()
                    .map(|l| g.val() * l.val())
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut exps = Vec::with_capacity(self.n_paths);
                let mut sum_e = T::zero();
                for &lp in &losses {
                    let e = (g * lp - m_shift).exp();
                    exps.push(e);
                    sum_e += e;
                }
                let rho = div_ieee_primal(T::from_f64(m_shift) + (sum_e * inv_n).ln(), g);
                for (p, &ep) in exps.iter().enumerate() {
                    let pi_p = div_ieee_primal(ep, sum_e);
                    for j in 0..p_dim {
                        grad[j] += pi_p * g_paths[p][j];
                    }
                }
                (rho, rho)
            }
            IftRiskKind::SmoothCvar {
                alpha,
                smoothing_eta: eta,
            } => {
                let w = z[p_dim];
                let inv_tail = 1.0 / (1.0 - alpha);
                let mut sum_v = T::zero();
                let mut n_pos = 0usize;
                let (mut pos_comp_sum, mut neg_sig_sum) = (T::zero(), T::zero());
                for (p, &lp) in losses.iter().enumerate() {
                    let u = lp - w;
                    sum_v += softplus_real(u, eta) * inv_tail;
                    let (sig, tail, is_nonneg) = sigmoid_and_tail_real(div_ieee_primal_f64(u, eta));
                    if is_nonneg {
                        n_pos += 1;
                        pos_comp_sum += tail;
                    } else {
                        neg_sig_sum += tail;
                    }
                    let a_p = sig * (inv_n * inv_tail);
                    for j in 0..p_dim {
                        grad[j] += a_p * g_paths[p][j];
                    }
                }
                let count_diff = (self.n_paths as f64) * (1.0 - alpha) - (n_pos as f64);
                grad[p_dim] =
                    (T::from_f64(count_diff) + (pos_comp_sum - neg_sig_sum)) * (inv_n * inv_tail);
                (w + sum_v * inv_n, w)
            }
            IftRiskKind::QuadraticMse => {
                let lam = self.risk_aversion;
                let mut sum_l = T::zero();
                for &lp in &losses {
                    sum_l += lp;
                }
                let mean_l = sum_l * inv_n;
                let mut var_acc = T::zero();
                for (p, &lp) in losses.iter().enumerate() {
                    let diff = lp - mean_l;
                    var_acc += diff * diff;
                    let a_p = (T::one() + lam * diff) * inv_n;
                    for j in 0..p_dim {
                        grad[j] += a_p * g_paths[p][j];
                    }
                }
                (mean_l + lam * var_acc * (0.5 * inv_n), mean_l)
            }
        };
        for j in 0..p_dim {
            grad[j] += theta[j] * self.ridge_lambda;
        }
        Ok((risk_val, shift_w, grad))
    }
}

fn svd_guarded_inverse(
    hess: &DMatrix<f64>,
    rel_tol: f64,
    label: &str,
) -> Result<(DMatrix<f64>, f64), DeepHedgingError> {
    let n = hess.nrows();
    if n == 0 || hess.ncols() != n {
        return Err(DeepHedgingError::SingularIftHessian(format!(
            "{label}: empty or non-square Hessian"
        )));
    }
    if hess.iter().any(|v| !v.is_finite()) {
        return Err(DeepHedgingError::NonFinite("IFT optimality Hessian"));
    }
    let scale = hess.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(DeepHedgingError::SingularIftHessian(format!(
            "{label}: zero or non-finite Hessian scale"
        )));
    }
    let scaled = hess / scale;
    let svd = scaled.clone().svd(true, true);
    let s_max_s = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let s_min_s = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let cutoff_s = rel_tol * s_max_s.max(1.0 / scale);
    if !s_max_s.is_finite() || !s_min_s.is_finite() || s_max_s <= 0.0 || s_min_s <= cutoff_s {
        return Err(DeepHedgingError::SingularIftHessian(format!(
            "{label}: min singular value {:.3e} <= {:.3e} (max={:.3e})",
            s_min_s * scale,
            cutoff_s * scale,
            s_max_s * scale,
        )));
    }
    let min_eig_s = scaled
        .symmetric_eigenvalues()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !min_eig_s.is_finite() || min_eig_s <= cutoff_s {
        return Err(DeepHedgingError::SingularIftHessian(format!(
            "{label}: optimality Hessian is not strictly positive definite (min_eig={:.3e})",
            min_eig_s * scale,
        )));
    }
    let u = svd
        .u
        .ok_or_else(|| DeepHedgingError::SingularIftHessian(format!("{label}: missing U")))?;
    let vt = svd
        .v_t
        .ok_or_else(|| DeepHedgingError::SingularIftHessian(format!("{label}: missing V^T")))?;
    let mut inv = DMatrix::<f64>::zeros(n, n);
    for k in 0..n {
        let inv_s = (1.0 / svd.singular_values[k]) / scale;
        for r in 0..n {
            let v_rk = vt[(k, r)] * inv_s;
            for c in 0..n {
                inv[(r, c)] += v_rk * u[(c, k)];
            }
        }
    }
    if inv.iter().any(|v| !v.is_finite()) {
        return Err(DeepHedgingError::NonFinite("SVD-inverted IFT Hessian"));
    }
    Ok((inv, s_max_s / s_min_s))
}

/// Guard against irreducible binary64 third-order ULP amplification in second-order
/// (`Dual2` / second-order tape) SmoothCvar IFT when `eta` is small at sharp active ties.
#[allow(clippy::too_many_arguments)]
fn validate_smooth_cvar_ift_stability(
    eta: f64,
    loss_scale: f64,
    kkt_grad_inf: f64,
    hess: &DMatrix<f64>,
    cond_num: f64,
    p_dim: usize,
    needs_second_order: bool,
    label: &str,
) -> Result<(), DeepHedgingError> {
    let h_ww = hess[(p_dim, p_dim)];
    if !h_ww.is_finite() || h_ww <= 0.0 {
        return Err(DeepHedgingError::SingularIftHessian(format!(
            "{label}: SmoothCvar H_ww underflowed to zero"
        )));
    }
    if needs_second_order {
        // 3-pass 2nd-order IFT reduces (I - H^{-1} F_z) z^{(1)}_pp to O((eps * cond)^2 / eta),
        // while binary64 quantization of u = L_p(z*) - w* perturbs sigma''(u / eta) by
        // O(eps * loss_scale / eta) and nonzero KKT residual perturbs J_z * z_pp by O(grad).
        let rel_ulp_3rd = (f64::EPSILON * loss_scale) / eta;
        let eps_cond = f64::EPSILON * cond_num;
        let pass3_amp = (eps_cond * eps_cond) / eta;
        if !rel_ulp_3rd.is_finite()
            || !pass3_amp.is_finite()
            || !kkt_grad_inf.is_finite()
            || rel_ulp_3rd > 5e-4
            || pass3_amp > 1e-3
            || kkt_grad_inf > 1e-3
        {
            return Err(DeepHedgingError::SingularIftHessian(format!(
                "{label}: SmoothCvar second-order IFT unstable at eta={eta:.3e} \
                 (rel_ulp={rel_ulp_3rd:.3e}, pass3_amp={pass3_amp:.3e}, grad={kkt_grad_inf:.3e})"
            )));
        }
    }
    Ok(())
}

/// Guard against $O(\eta^{-2})$ binary64 ULP bias in second-order SmoothCvar IFT
/// across quantile gaps where active paths have non-vanishing first-order residual spread.
#[allow(clippy::too_many_arguments)]
fn validate_smooth_cvar_second_order_ulp_bias(
    z_star: &[f64],
    h_inv: &DMatrix<f64>,
    ctx_d1: &RealIftContext<Dual<1>>,
    alpha: f64,
    eta: f64,
    loss_scale: f64,
    q_k_val: f64,
    label: &str,
) -> Result<(), DeepHedgingError> {
    let dim = z_star.len();
    let p_dim = ctx_d1.theta_dim;
    let mut z_d1: Vec<Dual<1>> = z_star.iter().copied().map(Dual::from_f64).collect();
    let (_, _, r) = ctx_d1.eval_risk_and_kkt_residual(&z_d1)?;
    if r.iter().any(|x| !x.all_lanes_finite()) {
        return Err(DeepHedgingError::NonFinite("IFT KKT residual"));
    }
    for i in 0..dim {
        let mut d_i = 0.0_f64;
        for j in 0..dim {
            let w = h_inv[(i, j)];
            if w != 0.0 {
                d_i += w * r[j].d[0];
            }
        }
        z_d1[i] = Dual {
            val: z_star[i],
            d: [-d_i],
        };
    }
    if z_d1.iter().any(|x| !x.all_lanes_finite()) {
        return Err(DeepHedgingError::SingularIftHessian(format!(
            "{label}: SmoothCvar first-order IFT tangent overflowed at eta={eta:.3e}"
        )));
    }
    let (losses, _) = ctx_d1.eval_losses_and_grads(&z_d1[..p_dim], false);
    let w_d1 = z_d1[p_dim];
    let scale = 1.0 / ((ctx_d1.n_paths as f64) * (1.0 - alpha));
    let mut sum_b = 0.0_f64;
    let mut sum_b_u1_sq = 0.0_f64;
    let mut active_u_scale = w_d1.val.abs();
    for lp in losses {
        let u_p = lp - w_d1;
        let b_p = scale * softplus_val_d1_d2(u_p.val, eta).2;
        if b_p > 0.0 {
            let u1_p = u_p.d[0];
            active_u_scale = active_u_scale.max(lp.val.abs());
            sum_b += b_p;
            sum_b_u1_sq += (b_p * u1_p) * u1_p;
        }
    }
    let v1 = sum_b_u1_sq / sum_b;
    let ulp_2nd_bias = (f64::EPSILON * active_u_scale / (eta * eta)) * v1;
    let denom_q = 1.0 + q_k_val.abs();
    let bias_tol = 1e-3 * (1.0 + loss_scale) / (denom_q * denom_q);
    if !sum_b.is_finite()
        || sum_b <= 0.0
        || !v1.is_finite()
        || !ulp_2nd_bias.is_finite()
        || ulp_2nd_bias > bias_tol
    {
        return Err(DeepHedgingError::SingularIftHessian(format!(
            "{label}: SmoothCvar second-order IFT ULP quantile-gap bias \
             {ulp_2nd_bias:.3e} > {bias_tol:.3e} at eta={eta:.3e} (v1={v1:.3e})"
        )));
    }
    Ok(())
}

fn build_real_ift_context<T: Real, U: Real>(
    spec: &SignatureHedgingIftSpec<T>,
    inputs: [U; 9],
    layout: &SignatureFeatureLayout,
    norm_times: &[f64],
    theta_dim: usize,
) -> Result<RealIftContext<U>, DeepHedgingError> {
    let [
        spot,
        vol,
        rate,
        dividend,
        maturity,
        strike,
        proportional_cost,
        quadratic_impact,
        risk_aversion,
    ] = inputs;
    let m = spec.n_steps;
    let has_quadratic =
        quadratic_impact.val() > 0.0 || quadratic_impact.has_nonzero_derivative_lanes();
    let dt = div_ieee_primal_f64(maturity, m as f64);
    let times_u: Vec<U> = (0..=m)
        .map(|k| {
            if k == 0 {
                U::zero()
            } else if k == m {
                maturity
            } else {
                dt * (k as f64)
            }
        })
        .collect();
    let drift_dt = (rate - dividend - U::from_f64(0.5) * vol * vol) * dt;
    let vol_sqrt_dt = vol * dt.sqrt();
    let div_growth: Vec<U> = (0..m)
        .map(|k| (dividend * (times_u[k + 1] - times_u[k])).exp())
        .collect();
    let dfs: Vec<U> = times_u.iter().map(|&t| (-rate * t).exp()).collect();
    let quad_coeff: Vec<U> = dfs.iter().map(|&df| df * quadratic_impact).collect();

    let rng = PhiloxRng::new(spec.seed);
    let (mut ds_all, mut prop_all, mut feat_all, mut disc_z_u) = (
        Vec::with_capacity(spec.n_paths),
        Vec::with_capacity(spec.n_paths),
        Vec::with_capacity(spec.n_paths),
        Vec::with_capacity(spec.n_paths),
    );
    for p in 0..spec.n_paths {
        let (base_idx, sign) = antithetic_index(p, spec.antithetic);
        let mut s_path = Vec::with_capacity(m + 1);
        let mut augmented = Vec::with_capacity(m);
        let mut s_curr = spot;
        s_path.push(s_curr);
        augmented.push([U::from_f64(norm_times[0]), U::zero()]);
        for k in 0..m {
            let counter = (k as u32)
                .checked_mul(64)
                .ok_or_else(|| invalid("Philox RNG step counter overflow"))?;
            let z_draw = rng.normal4(base_idx, counter)[0] * sign;
            let step_mult = (drift_dt + vol_sqrt_dt * z_draw).exp();
            s_curr *= step_mult;
            s_path.push(s_curr);
            if k + 1 < m {
                augmented.push([
                    U::from_f64(norm_times[k + 1]),
                    div_ieee_primal(s_curr - spot, spot),
                ]);
            }
        }
        ds_all.push(
            (0..m)
                .map(|k| dfs[k + 1] * div_growth[k] * s_path[k + 1] - dfs[k] * s_path[k])
                .collect(),
        );
        prop_all.push(
            (0..=m)
                .map(|k| match spec.cost_basis {
                    ProportionalCostBasis::Notional => dfs[k] * proportional_cost * s_path[k],
                    ProportionalCostBasis::PerShare => dfs[k] * proportional_cost,
                })
                .collect(),
        );
        let raw_z = match spec.payoff_kind {
            IftPayoffKind::EuropeanCall => {
                smooth_pos_real(s_path[m] - strike, spec.payoff_smoothing_eps)
            }
            IftPayoffKind::EuropeanPut => {
                smooth_pos_real(strike - s_path[m], spec.payoff_smoothing_eps)
            }
            IftPayoffKind::AsianCall => {
                let mut acc = U::zero();
                for &sk in &s_path {
                    acc += sk;
                }
                smooth_pos_real(
                    div_ieee_primal_f64(acc, (m + 1) as f64) - strike,
                    spec.payoff_smoothing_eps,
                )
            }
        };
        disc_z_u.push(dfs[m] * raw_z);
        feat_all.push(compute_path_features(
            layout,
            &augmented,
            spec.recurrent_inertia,
            spec.policy_mode,
        )?);
    }

    Ok(RealIftContext {
        n_paths: spec.n_paths,
        n_steps: m,
        feature_dim: layout.feature_dim,
        theta_dim,
        policy_mode: spec.policy_mode,
        risk_kind: spec.risk_kind,
        risk_aversion,
        ridge_lambda: spec.ridge_lambda,
        smoothing_eps: spec.smoothing_eps,
        terminal_liquidation: spec.terminal_liquidation,
        has_quadratic,
        ds: ds_all,
        prop_coeff: prop_all,
        quad_coeff,
        features: feat_all,
        disc_payoffs: disc_z_u,
    })
}

fn lift_optimal_solution_ift<T: Real>(
    z_star: &[f64],
    h_inv: &DMatrix<f64>,
    ctx: &RealIftContext<T>,
    any_deriv: bool,
) -> Result<(Vec<T>, T, T), DeepHedgingError> {
    let dim = z_star.len();
    let mut z_t: Vec<T> = z_star.iter().copied().map(T::from_f64).collect();
    if any_deriv {
        let passes = if T::needs_second_order() { 3 } else { 1 };
        for _ in 0..passes {
            let (_, _, r) = ctx.eval_risk_and_kkt_residual(&z_t)?;
            if r.iter().any(|x| !x.all_lanes_finite()) {
                return Err(DeepHedgingError::NonFinite("IFT KKT residual"));
            }
            let r_centered: Vec<T> = r.iter().map(|&rj| rj - T::from_f64(rj.val())).collect();
            for i in 0..dim {
                let mut delta = T::zero();
                for j in 0..dim {
                    let w = h_inv[(i, j)];
                    if w != 0.0 {
                        delta += r_centered[j] * w;
                    }
                }
                let upd = z_t[i] - delta;
                z_t[i] = T::from_f64(z_star[i]) + (upd - T::from_f64(upd.val()));
            }
        }
    }
    let (risk_val, shift_w, _) = ctx.eval_risk_and_kkt_residual(&z_t)?;
    if z_t.iter().any(|x| !x.all_lanes_finite())
        || !risk_val.all_lanes_finite()
        || !shift_w.all_lanes_finite()
    {
        return Err(DeepHedgingError::NonFinite("lifted IFT outputs"));
    }
    Ok((z_t, risk_val, shift_w))
}

/// Solve path-signature optimal hedging and lift exact first- and second-order `<T: Real>`
/// (`Dual`, `Dual2`, `TapeVar`) sensitivities of $p(\gamma)$, $\rho^*$, and $\delta_0^*$
/// via SVD-guarded optimality-Hessian IFT wrapped in [`TapeScope::rollback_on_err`].
pub fn try_solve_signature_hedging_ift<T: Real>(
    spec: &SignatureHedgingIftSpec<T>,
) -> Result<SignatureHedgingIftReport<T>, DeepHedgingError> {
    TapeScope::rollback_on_err(|| try_solve_signature_hedging_ift_inner(spec))
}

fn try_solve_signature_hedging_ift_inner<T: Real>(
    spec: &SignatureHedgingIftSpec<T>,
) -> Result<SignatureHedgingIftReport<T>, DeepHedgingError> {
    let inputs = [
        spec.spot,
        spec.vol,
        spec.rate,
        spec.dividend,
        spec.maturity,
        spec.strike,
        spec.proportional_cost,
        spec.quadratic_impact,
        spec.risk_aversion,
    ];
    if inputs.iter().any(|x| !x.all_lanes_finite()) {
        return Err(DeepHedgingError::NonFinite(
            "SignatureHedgingIftSpec inputs",
        ));
    }
    let (s0_f, vol_f, r_f, q_f, mat_f, k_f, c_prop_f, quad_f, gamma_f) = (
        spec.spot.val(),
        spec.vol.val(),
        spec.rate.val(),
        spec.dividend.val(),
        spec.maturity.val(),
        spec.strike.val(),
        spec.proportional_cost.val(),
        spec.quadratic_impact.val(),
        spec.risk_aversion.val(),
    );
    let need_gamma = matches!(
        spec.risk_kind,
        IftRiskKind::Entropic | IftRiskKind::QuadraticMse
    );
    if s0_f <= 0.0
        || vol_f < 0.0
        || mat_f <= 0.0
        || k_f < 0.0
        || c_prop_f < 0.0
        || quad_f < 0.0
        || (need_gamma && gamma_f <= 0.0)
        || !spec.smoothing_eps.is_finite()
        || spec.smoothing_eps < MIN_SMOOTHING_WIDTH
        || !spec.payoff_smoothing_eps.is_finite()
        || spec.payoff_smoothing_eps < 0.0
        || (spec.payoff_smoothing_eps > 0.0 && spec.payoff_smoothing_eps < MIN_SMOOTHING_WIDTH)
        || !spec.svd_rel_tol.is_finite()
        || spec.svd_rel_tol <= 0.0
        || spec.n_steps == 0
        || spec.n_paths < 2
    {
        return Err(invalid("invalid SignatureHedgingIftSpec domain parameters"));
    }

    let config = SignatureHedgingConfig {
        basis: spec.basis,
        truncation_level: spec.truncation_level,
        policy_mode: spec.policy_mode,
        recurrent_inertia: spec.recurrent_inertia,
        include_variance_channel: false,
        ridge_lambda: spec.ridge_lambda,
        risk_measure: spec.primal_risk_measure(),
        friction: FrictionConfig {
            proportional_costs: vec![c_prop_f],
            quadratic_impact: if quad_f > 0.0 {
                vec![vec![quad_f]]
            } else {
                Vec::new()
            },
            smoothing_eps: spec.smoothing_eps,
            cost_basis: spec.cost_basis,
            terminal_liquidation: spec.terminal_liquidation,
            position_limits: None,
            box_penalty_weight: 0.0,
            box_penalty_smoothing: 0.02,
        },
        baseline_mode: spec.baseline_mode,
        grad_tol: spec.grad_tol,
        max_newton_iters: spec.max_newton_iters,
        lbfgs_dim_threshold: usize::MAX,
    };
    config.validate(1)?;

    let batch = simulate_gbm_hedging_paths(
        &GbmMarketSpec::single_asset(s0_f, vol_f, r_f, q_f, mat_f, spec.n_steps),
        spec.n_paths,
        spec.antithetic,
        spec.seed,
    )?;
    let payoff_enum = match spec.payoff_kind {
        IftPayoffKind::EuropeanCall => HedgingPayoff::EuropeanCall {
            strike: k_f,
            asset_index: 0,
        },
        IftPayoffKind::EuropeanPut => HedgingPayoff::EuropeanPut {
            strike: k_f,
            asset_index: 0,
        },
        IftPayoffKind::AsianCall => HedgingPayoff::AsianCall {
            strike: k_f,
            asset_index: 0,
            include_initial: true,
        },
    };
    let mut payoffs_f = Vec::with_capacity(spec.n_paths);
    for path in &batch.spots {
        payoffs_f.push(payoff_enum.evaluate_path(path, spec.payoff_smoothing_eps)?);
    }

    let layout = build_signature_layout(&batch, &config)?;
    let prob = ConvexSignatureProblem::new(&batch, &payoffs_f, &layout, &config)?;
    let any_deriv = inputs.iter().any(|x| x.has_nonzero_derivative_lanes());
    let need_second = any_deriv && T::needs_second_order();

    if let IftRiskKind::SmoothCvar { smoothing_eta, .. } = spec.risk_kind {
        let loss_scale = smooth_cvar_loss_scale(&prob);
        let eta_ulp = smooth_cvar_eta_ulp_floor(loss_scale);
        if smoothing_eta < eta_ulp {
            return Err(DeepHedgingError::SingularIftHessian(format!(
                "hedged: SmoothCvar smoothing_eta={smoothing_eta:.3e} below binary64 ULP floor {eta_ulp:.3e}"
            )));
        }
    }

    let sol = solve_convex_signature_problem(&prob, true)?;
    if !sol.converged {
        return Err(DeepHedgingError::OptimizationFailed(format!(
            "primal signature IFT Newton did not converge (grad_inf={:.3e})",
            sol.grad_inf_norm
        )));
    }
    let hess = sol
        .hessian
        .as_ref()
        .ok_or_else(|| DeepHedgingError::SingularIftHessian("missing Hessian".into()))?;
    if prob.has_cvar_w() {
        let h_ww = hess[(prob.theta_dim, prob.theta_dim)];
        if !h_ww.is_finite() || h_ww <= 0.0 {
            return Err(DeepHedgingError::SingularIftHessian(
                "hedged: SmoothCvar H_ww underflowed to zero".into(),
            ));
        }
    }
    let (h_inv, cond_num) = svd_guarded_inverse(hess, spec.svd_rel_tol, "hedged")?;
    if let IftRiskKind::SmoothCvar { smoothing_eta, .. } = spec.risk_kind {
        let loss_scale = smooth_cvar_loss_scale(&prob);
        validate_smooth_cvar_ift_stability(
            smoothing_eta,
            loss_scale,
            sol.grad_inf_norm,
            hess,
            cond_num,
            prob.theta_dim,
            need_second,
            "hedged",
        )?;
    }

    let base_solve = match spec.baseline_mode {
        IndifferenceBaselineMode::ZeroHedge => None,
        IndifferenceBaselineMode::OptimalTrading => {
            let zeros = vec![0.0_f64; spec.n_paths];
            let b_prob = ConvexSignatureProblem::new(&batch, &zeros, &layout, &config)?;
            if let IftRiskKind::SmoothCvar { smoothing_eta, .. } = spec.risk_kind {
                let b_loss_scale = smooth_cvar_loss_scale(&b_prob);
                let b_eta_ulp = smooth_cvar_eta_ulp_floor(b_loss_scale);
                if smoothing_eta < b_eta_ulp {
                    return Err(DeepHedgingError::SingularIftHessian(format!(
                        "baseline: SmoothCvar smoothing_eta={smoothing_eta:.3e} below binary64 ULP floor {b_eta_ulp:.3e}"
                    )));
                }
            }
            let b_sol = solve_convex_signature_problem(&b_prob, true)?;
            if !b_sol.converged {
                return Err(DeepHedgingError::OptimizationFailed(
                    "baseline signature IFT Newton did not converge".into(),
                ));
            }
            let b_hess = b_sol.hessian.as_ref().ok_or_else(|| {
                DeepHedgingError::SingularIftHessian("missing baseline Hessian".into())
            })?;
            if b_prob.has_cvar_w() {
                let bh_ww = b_hess[(b_prob.theta_dim, b_prob.theta_dim)];
                if !bh_ww.is_finite() || bh_ww <= 0.0 {
                    return Err(DeepHedgingError::SingularIftHessian(
                        "baseline: SmoothCvar H_ww underflowed to zero".into(),
                    ));
                }
            }
            let (bh_inv, b_cond) = svd_guarded_inverse(b_hess, spec.svd_rel_tol, "baseline")?;
            let b_loss_scale = if let IftRiskKind::SmoothCvar { smoothing_eta, .. } = spec.risk_kind
            {
                let ls = smooth_cvar_loss_scale(&b_prob);
                validate_smooth_cvar_ift_stability(
                    smoothing_eta,
                    ls,
                    b_sol.grad_inf_norm,
                    b_hess,
                    b_cond,
                    b_prob.theta_dim,
                    need_second,
                    "baseline",
                )?;
                ls
            } else {
                0.0
            };
            Some((b_sol, bh_inv, b_loss_scale))
        }
    };

    let t0 = batch.times[0];
    let span = (batch.times[spec.n_steps] - t0).max(1e-12);
    let norm_times: Vec<f64> = batch.times.iter().map(|&t| (t - t0) / span).collect();

    if need_second
        && let IftRiskKind::SmoothCvar {
            alpha,
            smoothing_eta,
        } = spec.risk_kind
    {
        let hedged_loss_scale = smooth_cvar_loss_scale(&prob);
        for (k, &inp) in inputs.iter().enumerate() {
            if !inp.has_nonzero_derivative_lanes() {
                continue;
            }
            let inputs_d1: [Dual<1>; 9] = std::array::from_fn(|j| {
                if j == k {
                    Dual::variable(inputs[j].val(), 0)
                } else {
                    Dual::from_f64(inputs[j].val())
                }
            });
            let ctx_d1 =
                build_real_ift_context(spec, inputs_d1, &layout, &norm_times, prob.theta_dim)?;
            validate_smooth_cvar_second_order_ulp_bias(
                &sol.z_star,
                &h_inv,
                &ctx_d1,
                alpha,
                smoothing_eta,
                hedged_loss_scale,
                inp.val(),
                "hedged",
            )?;
            if let Some((b_sol, bh_inv, b_loss_scale)) = &base_solve {
                let b_ctx_d1 = RealIftContext {
                    disc_payoffs: vec![Dual::zero(); spec.n_paths],
                    ..ctx_d1
                };
                validate_smooth_cvar_second_order_ulp_bias(
                    &b_sol.z_star,
                    bh_inv,
                    &b_ctx_d1,
                    alpha,
                    smoothing_eta,
                    *b_loss_scale,
                    inp.val(),
                    "baseline",
                )?;
            }
        }
    }

    let ctx = build_real_ift_context(spec, inputs, &layout, &norm_times, prob.theta_dim)?;
    let (z_t, hedged_risk, oce_shift_w) =
        lift_optimal_solution_ift(&sol.z_star, &h_inv, &ctx, any_deriv)?;

    let (baseline_risk, baseline_kkt_grad_inf_norm) = if let Some((b_sol, bh_inv, _)) = base_solve {
        let b_ctx = RealIftContext {
            disc_payoffs: vec![T::zero(); spec.n_paths],
            ..ctx
        };
        let (_, b_risk, _) = lift_optimal_solution_ift(&b_sol.z_star, &bh_inv, &b_ctx, any_deriv)?;
        (b_risk, b_sol.grad_inf_norm)
    } else {
        (T::from_f64(config.risk_measure.zero_wealth_risk()), 0.0)
    };

    let optimal_weights = z_t[..prob.theta_dim].to_vec();
    let initial_hedge = optimal_weights[0]; // Phi_0 = (1, 0, ..., 0) in both TimeIndexed and SharedWeights
    let indifference_price = hedged_risk - baseline_risk;
    if !indifference_price.all_lanes_finite()
        || !hedged_risk.all_lanes_finite()
        || !baseline_risk.all_lanes_finite()
        || !initial_hedge.all_lanes_finite()
        || !oce_shift_w.all_lanes_finite()
        || optimal_weights.iter().any(|x| !x.all_lanes_finite())
    {
        return Err(DeepHedgingError::NonFinite("final IFT report"));
    }

    Ok(SignatureHedgingIftReport {
        indifference_price,
        hedged_risk,
        baseline_risk,
        initial_hedge,
        oce_shift_w,
        optimal_weights,
        kkt_grad_inf_norm: sol.grad_inf_norm,
        baseline_kkt_grad_inf_norm,
        hessian_condition_number: cond_num,
        iterations: sol.iterations,
    })
}
