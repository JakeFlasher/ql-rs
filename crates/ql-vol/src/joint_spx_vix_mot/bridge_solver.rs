use super::{
    CellKind, JointSpxVixBridgeReport, JointSpxVixDualHedge, JointSpxVixMarginals,
    JointSpxVixMotError, JointSpxVixPrior, JointSpxVixTopology, LOG_UNDERFLOW_CUTOFF,
    bregman_log_contract, safe_exp_t,
};
use microlp::{ComparisonOp::Eq, OptimizationDirection, Problem, SolutionStatus, SolveOptions};
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;

// ============================================================================
// Log-Prior Construction in <T: Real>
// ============================================================================

/// Builds normalized $\ln \pi_{0,ijk}$ on all active triples (row-major `n1 * nv * n2`).
/// Inactive or infeasible triples store `f64::NEG_INFINITY` (`T::zero()`).
pub(super) fn build_log_prior_t<T: Real>(
    topo: &JointSpxVixTopology,
    marginals: &JointSpxVixMarginals<T>,
    prior: &JointSpxVixPrior<T>,
) -> Result<Vec<T>, JointSpxVixMotError> {
    let total = topo.n1 * topo.nv * topo.n2;
    let mut log_pi0 = vec![T::zero(); total];
    match prior {
        JointSpxVixPrior::Product => {
            for &(i, j) in &topo.feasible_pairs {
                let ln_pq =
                    marginals.spx_t1.probabilities[i].ln() + marginals.vix_t1.probabilities[j].ln();
                let base = (i * topo.nv + j) * topo.n2;
                for &k in &topo.allowed_k[i] {
                    log_pi0[base + k] = ln_pq + marginals.spx_t2.probabilities[k].ln();
                }
            }
        }
        JointSpxVixPrior::LognormalTransition => {
            let tau = marginals.tau;
            for &(i, j) in &topo.feasible_pairs {
                let fi = marginals.forward_spx_t1(i);
                let v = marginals.vix_t1.support[j];
                let ln_pq =
                    marginals.spx_t1.probabilities[i].ln() + marginals.vix_t1.probabilities[j].ln();
                let base = (i * topo.nv + j) * topo.n2;
                let var = v * v * tau;
                let var_eff = (var * var + T::from_f64(1e-60)).sqrt();
                let ks = &topo.allowed_k[i];
                let mut raw = Vec::with_capacity(ks.len());
                let mut max_raw = f64::NEG_INFINITY;
                let mut max_idx = 0usize;
                let two_var = var_eff * 2.0;
                let half_var = var_eff * 0.5;
                for (pos, &k) in ks.iter().enumerate() {
                    let s2 = marginals.spx_t2.support[k];
                    let lr = (s2 / fi).ln();
                    let z = lr + half_var;
                    let e = -(z * z) / two_var - s2.ln() + marginals.spx_t2.probabilities[k].ln();
                    if !e.all_lanes_finite() {
                        return Err(JointSpxVixMotError::NonFinite);
                    }
                    if e.val() > max_raw {
                        max_raw = e.val();
                        max_idx = pos;
                    }
                    raw.push(e);
                }
                let raw_max = raw[max_idx];
                let mut sum_raw = T::zero();
                for &e in &raw {
                    sum_raw += safe_exp_t(e - raw_max);
                }
                let shift = sum_raw.ln();
                let mut sum_e = T::zero();
                for e in &mut raw {
                    let x = (*e - raw_max) - shift;
                    // Smooth C^infty floor at -500: -500 + 10 * ln(1 + exp((x + 500) / 10)).
                    let t = (x + 500.0) * 0.1;
                    *e = if t.val() >= 0.0 {
                        x + (T::one() + (-t).exp()).ln() * 10.0
                    } else if t.val() > -700.0 {
                        T::from_f64(-500.0) + (T::one() + t.exp()).ln() * 10.0
                    } else {
                        T::from_f64(-500.0)
                    };
                    sum_e += safe_exp_t(*e);
                }
                let ln_sum = sum_e.ln();
                for (&k, &e) in ks.iter().zip(&raw) {
                    log_pi0[base + k] = ln_pq + (e - ln_sum);
                }
            }
        }
        JointSpxVixPrior::Custom(weights) => {
            if weights.len() != total {
                return Err(JointSpxVixMotError::InvalidInput(
                    "custom prior length must equal N1 * NV * N2",
                ));
            }
            if weights.iter().any(|w| !w.all_lanes_finite()) {
                return Err(JointSpxVixMotError::NonFinite);
            }
            if weights.iter().any(|w| w.val() < 0.0) {
                return Err(JointSpxVixMotError::InvalidInput(
                    "custom prior weights must be nonnegative",
                ));
            }
            // Normalize over all active product-grid triples so KL(pi || pi_0) >= 0.
            let mut sum_w = T::zero();
            for &i in &topo.active_i {
                for &j in &topo.active_j {
                    let base = (i * topo.nv + j) * topo.n2;
                    for &k in &topo.active_k {
                        sum_w += weights[base + k];
                    }
                }
            }
            if sum_w.val() <= 0.0 || !sum_w.all_lanes_finite() {
                return Err(JointSpxVixMotError::InvalidInput(
                    "custom prior must have positive total mass on active support",
                ));
            }
            let ln_sum = sum_w.ln();
            for &(i, j) in &topo.feasible_pairs {
                let base = (i * topo.nv + j) * topo.n2;
                let cell = &topo.cells[i * topo.nv + j];
                for &k in &topo.allowed_k[i] {
                    let needed = match *cell {
                        CellKind::Interior { .. } => true,
                        CellKind::Face1 { k0 } => k == k0,
                        CellKind::Face2 { k_lo, k_hi } => k == k_lo || k == k_hi,
                        CellKind::Infeasible => false,
                    };
                    if needed {
                        let w = weights[base + k];
                        if w.val() <= 0.0 {
                            return Err(JointSpxVixMotError::InvalidInput(
                                "custom prior must be strictly positive on all feasible triples",
                            ));
                        }
                        log_pi0[base + k] = w.ln() - ln_sum;
                    }
                }
            }
        }
    }
    Ok(log_pi0)
}

// ============================================================================
// Guyon Cell-Decoupled 2x2 Conditional Solver & Exact Reduced Schur-Complement Newton
// ============================================================================

pub(super) struct CellSolutionF64 {
    delta: [f64; 2],
    log_z: f64,
    /// Conditional probabilities $w_{ijk}^*$ aligned with `topo.allowed_k[i]`.
    pub(super) weights: Vec<f64>,
    /// Inverse $2\times 2$ covariance $C_{ij}^{-1}$ in scaled Bregman coordinates.
    inv_cov: [[f64; 2]; 2],
}

/// Solves $\min_{\delta \in \mathbb{R}^2} \operatorname{logsumexp}_m (\eta_m + \delta_0 a_{m,0} + \delta_1 a_{m,1})$
/// on an interior cell via damped $2\times 2$ Newton with steepest-descent rescue and zero-start retry.
pub(super) fn solve_cell_newton_f64(
    eta: &[f64],
    a0: &[f64],
    a1: &[f64],
    init_delta: [f64; 2],
) -> Result<CellSolutionF64, JointSpxVixMotError> {
    let n = eta.len();
    debug_assert!(n >= 3);

    type CellRes = (f64, f64, f64);
    type PsiEval = (f64, [f64; 2], [f64; 3], CellRes);
    let cancel_tol = |max_z: f64| (1e-9_f64).max(512.0 * f64::EPSILON * max_z);
    let is_converged =
        |r: CellRes| r.0 <= 1e-11 || (r.1 <= 1e-12 && r.0 <= cancel_tol(r.2)) || r.1 <= 1e-14;
    let is_accepted =
        |r: CellRes| r.0 <= 1e-9 || (r.1 <= 1e-12 && r.0 <= cancel_tol(r.2)) || r.1 <= 1e-14;
    let is_better = |c: CellRes, b: CellRes| {
        let (c_ok, b_ok) = (is_accepted(c), is_accepted(b));
        if c_ok != b_ok {
            c_ok
        } else {
            c.0 < b.0 || (c.0 == b.0 && c.1 < b.1)
        }
    };

    let eval_psi =
        |eta_cur: &[f64], d: [f64; 2], w_out: &mut [f64]| -> Result<PsiEval, JointSpxVixMotError> {
            let (mut z_max, mut max_abs_z_term) = (f64::NEG_INFINITY, 0.0_f64);
            for m in 0..n {
                let (t0, t1) = (d[0] * a0[m], d[1] * a1[m]);
                let z = if t1.abs() >= t0.abs() {
                    d[0].mul_add(a0[m], d[1].mul_add(a1[m], eta_cur[m]))
                } else {
                    d[1].mul_add(a1[m], d[0].mul_add(a0[m], eta_cur[m]))
                };
                if !z.is_finite() {
                    return Err(JointSpxVixMotError::NonFinite);
                }
                max_abs_z_term = max_abs_z_term
                    .max(eta_cur[m].abs())
                    .max(t0.abs())
                    .max(t1.abs());
                z_max = z_max.max(z);
                w_out[m] = z;
            }
            let mut sum_e = 0.0;
            for wm in w_out.iter_mut() {
                let e = (*wm - z_max).exp();
                *wm = e;
                sum_e += e;
            }
            if !sum_e.is_finite() || sum_e <= 0.0 {
                return Err(JointSpxVixMotError::NonFinite);
            }
            let inv_s = 1.0 / sum_e;
            let (mut g0, mut g1, mut s0, mut s1) = (0.0, 0.0, 0.0, 0.0);
            for m in 0..n {
                w_out[m] *= inv_s;
                let wm = w_out[m];
                g0 += wm * a0[m];
                g1 += wm * a1[m];
                s0 += wm * a0[m].abs();
                s1 += wm * a1[m].abs();
            }
            let (mut c00, mut c01, mut c11) = (0.0, 0.0, 0.0);
            for m in 0..n {
                let (d0, d1, wm) = (a0[m] - g0, a1[m] - g1, w_out[m]);
                c00 += wm * d0 * d0;
                c01 += wm * d0 * d1;
                c11 += wm * d1 * d1;
            }
            let abs_gn = g0.abs().max(g1.abs());
            let rel_gn = (g0.abs() / s0.max(1e-12)).max(g1.abs() / s1.max(1e-12));
            Ok((
                z_max + sum_e.ln(),
                [g0, g1],
                [c00, c01, c11],
                (rel_gn, abs_gn, max_abs_z_term),
            ))
        };

    let run_from = |eta_cur: &[f64],
                    start: [f64; 2]|
     -> Result<(CellSolutionF64, CellRes), JointSpxVixMotError> {
        let (mut d, mut w, mut w_trial) = (start, vec![0.0; n], vec![0.0; n]);
        let (mut psi, mut g, mut c, mut res) = eval_psi(eta_cur, d, &mut w)?;
        for _ in 0..80 {
            if res.0 <= 1e-14 || res.1 <= 1e-15 {
                break;
            }
            let already_conv = is_converged(res);
            let trace = c[0] + c[2];
            let det = c[0] * c[2] - c[1] * c[1];
            let mut dir = if trace > 1e-26 && det > 1e-15 * trace * trace {
                [
                    (c[2] * g[0] - c[1] * g[1]) / det,
                    (-c[1] * g[0] + c[0] * g[1]) / det,
                ]
            } else if trace > 1e-26 {
                let reg = (1e-10 * trace).max(1e-18);
                let (r00, r11) = (c[0] + reg, c[2] + reg);
                let rdet = r00 * r11 - c[1] * c[1];
                [
                    (r11 * g[0] - c[1] * g[1]) / rdet,
                    (-c[1] * g[0] + r00 * g[1]) / rdet,
                ]
            } else {
                // Collapsed weights rescue: move along steepest descent to revive opposite-side atoms.
                let gn = (g[0] * g[0] + g[1] * g[1]).sqrt().max(1e-30);
                [g[0] / gn * 2.0, g[1] / gn * 2.0]
            };
            let max_dz = (0..n)
                .map(|m| (dir[0] * a0[m] + dir[1] * a1[m]).abs())
                .fold(0.0_f64, f64::max);
            if max_dz > 1e8 {
                let s = 1e8 / max_dz;
                dir[0] *= s;
                dir[1] *= s;
            }
            let mut slope = -(g[0] * dir[0] + g[1] * dir[1]);
            if slope >= 0.0 || !slope.is_finite() {
                let gn = (g[0] * g[0] + g[1] * g[1]).sqrt().max(1e-30);
                dir = [g[0] / gn, g[1] / gn];
                slope = -(g[0] * dir[0] + g[1] * dir[1]);
            }
            let (mut alpha, mut accepted) = (1.0, false);
            for _ in 0..45 {
                let cand = [d[0] - alpha * dir[0], d[1] - alpha * dir[1]];
                if let Ok((p_c, g_c, c_c, res_c)) = eval_psi(eta_cur, cand, &mut w_trial) {
                    let ok = if already_conv {
                        is_converged(res_c)
                            && ((res_c.0 < res.0 && res_c.1 <= res.1.max(1e-15))
                                || (res_c.1 < res.1 && res_c.0 <= res.0.max(1e-12) * 1.05))
                    } else {
                        p_c <= psi + 1e-4 * alpha * slope + 1e-14 * psi.abs().max(1.0)
                            || res_c.0 < res.0
                    };
                    if ok {
                        (d, psi, g, c, res, accepted) = (cand, p_c, g_c, c_c, res_c, true);
                        std::mem::swap(&mut w, &mut w_trial);
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        let (det, trace) = (c[0] * c[2] - c[1] * c[1], c[0] + c[2]);
        let inv_cov = if trace > 0.0 && det > 1e-18 * trace * trace {
            [[c[2] / det, -c[1] / det], [-c[1] / det, c[0] / det]]
        } else {
            let reg = (1e-11 * trace).max(1e-18);
            let (r00, r11) = (c[0] + reg, c[2] + reg);
            let rdet = r00 * r11 - c[1] * c[1];
            [[r11 / rdet, -c[1] / rdet], [-c[1] / rdet, r00 / rdet]]
        };
        Ok((
            CellSolutionF64 {
                delta: d,
                log_z: psi,
                weights: w,
                inv_cov,
            },
            res,
        ))
    };

    let (sol1, res1) = run_from(eta, init_delta)?;
    if is_converged(res1) {
        return Ok(sol1);
    }
    let (mut best_sol, mut best_res) = (sol1, res1);

    // Exact 3-parameter OLS warm start (c, d0, d1) minimizing sum_m (eta_m + c + d0*a0_m + d1*a1_m)^2.
    let inv_n = 1.0 / (n as f64);
    let (mean_eta, mean_a0, mean_a1) = (
        eta.iter().sum::<f64>() * inv_n,
        a0.iter().sum::<f64>() * inv_n,
        a1.iter().sum::<f64>() * inv_n,
    );
    let (mut g00, mut g01, mut g11, mut b0, mut b1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for m in 0..n {
        let (da0, da1, de) = (a0[m] - mean_a0, a1[m] - mean_a1, eta[m] - mean_eta);
        g00 += da0 * da0;
        g01 += da0 * da1;
        g11 += da1 * da1;
        b0 -= da0 * de;
        b1 -= da1 * de;
    }
    let (g_det, g_tr) = (g00 * g11 - g01 * g01, g00 + g11);
    let d_ols = if g_tr > 0.0 && g_det > 1e-18 * g_tr * g_tr {
        [
            (g11 * b0 - g01 * b1) / g_det,
            (-g01 * b0 + g00 * b1) / g_det,
        ]
    } else {
        [0.0, 0.0]
    };
    for start in [d_ols, [0.0, 0.0]] {
        if start.iter().all(|v| v.is_finite()) && start != init_delta {
            if let Ok((s, r)) = run_from(eta, start)
                && is_better(r, best_res)
            {
                (best_sol, best_res) = (s, r);
            }
            if is_converged(best_res) {
                return Ok(best_sol);
            }
        }
    }

    // Adaptive tangent-predictor continuation from t = 0 to t = 1 on OLS-reduced eta.
    let eta_work: Vec<f64> = (0..n)
        .map(|m| {
            d_ols[1].mul_add(
                a1[m] - mean_a1,
                d_ols[0].mul_add(a0[m] - mean_a0, eta[m] - mean_eta),
            )
        })
        .collect();
    let mut eta_scaled = vec![0.0; n];
    if let Ok((mut cur_sol, cur_res)) = run_from(&eta_scaled, [0.0, 0.0])
        && is_accepted(cur_res)
    {
        let mut t = 0.0_f64;
        for _ in 0..256 {
            if t >= 1.0 - 1e-14 {
                break;
            }
            let (d, w, inv_c) = (cur_sol.delta, &cur_sol.weights, cur_sol.inv_cov);
            let z_max = (0..n)
                .map(|m| d[0].mul_add(a0[m], d[1].mul_add(a1[m], t * eta_work[m])))
                .fold(f64::NEG_INFINITY, f64::max);
            let eta_bar: f64 = (0..n).map(|m| w[m] * eta_work[m]).sum();
            let (mut cov0, mut cov1) = (0.0, 0.0);
            for m in 0..n {
                let de = eta_work[m] - eta_bar;
                cov0 += w[m] * a0[m] * de;
                cov1 += w[m] * a1[m] * de;
            }
            let mut dd = [
                -(inv_c[0][0] * cov0 + inv_c[0][1] * cov1),
                -(inv_c[1][0] * cov0 + inv_c[1][1] * cov1),
            ];
            if !dd[0].is_finite() || !dd[1].is_finite() {
                dd = [0.0, 0.0];
            }
            let mut dt = 1.0 - t;
            for m in 0..n {
                let z = d[0].mul_add(a0[m], d[1].mul_add(a1[m], t * eta_work[m]));
                let dz = dd[0].mul_add(a0[m], dd[1].mul_add(a1[m], eta_work[m] - eta_bar));
                if z >= z_max - 40.0 && dz.abs() > 1e-12 {
                    dt = dt.min(20.0 / dz.abs());
                } else if z < z_max - 40.0 && dz > 1e-12 {
                    dt = dt.min((z_max - z).max(20.0) / dz);
                }
            }
            let mut advanced = false;
            for _ in 0..24 {
                let t_next = if t + dt >= 1.0 - 1e-14 { 1.0 } else { t + dt };
                let step_dt = t_next - t;
                let d_pred = [d[0] + step_dt * dd[0], d[1] + step_dt * dd[1]];
                eta_scaled
                    .iter_mut()
                    .zip(&eta_work)
                    .for_each(|(dst, &ew)| *dst = t_next * ew);
                if let Ok((sub, sub_res)) = run_from(&eta_scaled, d_pred)
                    && is_accepted(sub_res)
                {
                    (t, cur_sol, advanced) = (t_next, sub, true);
                    break;
                }
                dt *= 0.5;
                if dt < 1e-12 {
                    break;
                }
            }
            if !advanced {
                break;
            }
        }
        if t >= 1.0 - 1e-14
            && let Ok((sol_h, res_h)) = run_from(
                eta,
                [cur_sol.delta[0] + d_ols[0], cur_sol.delta[1] + d_ols[1]],
            )
            && is_better(res_h, best_res)
        {
            (best_sol, best_res) = (sol_h, res_h);
        }
    }
    if is_accepted(best_res) {
        Ok(best_sol)
    } else {
        Err(JointSpxVixMotError::NotConverged)
    }
}

/// Precomputed scaled Bregman constraint vectors `(a0, a1)` for every interior cell in `f64`.
pub(super) struct CellBasisF64 {
    a0: Vec<Vec<f64>>,
    a1: Vec<Vec<f64>>,
}

impl CellBasisF64 {
    pub(super) fn build(topo: &JointSpxVixTopology, m: &JointSpxVixMarginals<f64>) -> Self {
        let nc = topo.interior_pairs.len();
        let mut a0 = Vec::with_capacity(nc);
        let mut a1 = Vec::with_capacity(nc);
        for &(i, j) in &topo.interior_pairs {
            let cid = i * topo.nv + j;
            let (scale_s, scale_v) = match topo.cells[cid] {
                CellKind::Interior {
                    scale_s, scale_v, ..
                } => (scale_s, scale_v),
                _ => unreachable!(),
            };
            let fi = m.forward_spx_t1(i);
            let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
            let ks = &topo.allowed_k[i];
            let mut r0 = Vec::with_capacity(ks.len());
            let mut r1 = Vec::with_capacity(ks.len());
            for &k in ks {
                let s2 = m.spx_t2.support[k];
                r0.push((s2 - fi) / scale_s);
                r1.push((bregman_log_contract(s2, fi, m.tau) - v2) / scale_v);
            }
            a0.push(r0);
            a1.push(r1);
        }
        Self { a0, a1 }
    }
}

struct ReducedEvalF64 {
    obj: f64,
    grad: Vec<f64>,
    hess: Option<DMatrix<f64>>,
    cell_mass: Vec<f64>,
    cell_log_z: Vec<f64>,
    interior_deltas: Vec<[f64; 2]>,
    interior_weights: Vec<Vec<f64>>,
    interior_inv_cov: Vec<[[f64; 2]; 2]>,
}

/// Evaluates the dimensionless reduced dual objective $\widehat{\mathcal{J}}(\tilde{u})$,
/// gradient $\nabla_{\tilde{u}_{\mathrm{free}}} \widehat{\mathcal{J}}$, and exact Schur-complement
/// Hessian $\nabla^2_{\tilde{u}_{\mathrm{free}}} \widehat{\mathcal{J}}$ by solving every interior
/// cell's $2\times 2$ conditional problem to machine precision.
#[allow(clippy::too_many_arguments)]
fn eval_reduced_dual_f64(
    topo: &JointSpxVixTopology,
    basis: &CellBasisF64,
    m: &JointSpxVixMarginals<f64>,
    log_pi0: &[f64],
    tilt_div_eps: &[f64],
    u_free: &[f64],
    warm_deltas: &[[f64; 2]],
    build_hessian: bool,
) -> Result<ReducedEvalF64, JointSpxVixMotError> {
    let (u1, uv, u2) = topo.unpack_u(u_free);
    let nf = topo.n_free;
    let n_cells = topo.n1 * topo.nv;
    let mut cell_mass = vec![0.0; n_cells];
    let mut cell_log_z = vec![f64::NEG_INFINITY; n_cells];
    let n_int = topo.interior_pairs.len();
    let mut interior_deltas = vec![[0.0; 2]; n_int];
    let mut interior_weights: Vec<Vec<f64>> = vec![Vec::new(); n_int];
    let mut interior_inv_cov = vec![[[0.0; 2]; 2]; n_int];

    let mut grad = vec![0.0; nf];
    let mut lin = 0.0;
    for &i in &topo.active_i {
        if let Some(v) = topo.u1_var[i] {
            let p = m.spx_t1.probabilities[i];
            lin += p * u1[i];
            grad[v] = -p;
        }
    }
    for &j in &topo.active_j {
        if let Some(v) = topo.uv_var[j] {
            let q = m.vix_t1.probabilities[j];
            lin += q * uv[j];
            grad[v] = -q;
        }
    }
    for &k in &topo.active_k {
        if let Some(v) = topo.u2_var[k] {
            let r = m.spx_t2.probabilities[k];
            lin += r * u2[k];
            grad[v] = -r;
        }
    }

    let mut hess = if build_hessian {
        Some(DMatrix::zeros(nf, nf))
    } else {
        None
    };

    let mut sum_pi = 0.0;
    let mut eta_buf = Vec::with_capacity(topo.n2);
    let mut w_a0_buf = Vec::with_capacity(topo.n2);
    let mut w_a1_buf = Vec::with_capacity(topo.n2);

    for &(i, j) in &topo.feasible_pairs {
        let cid = i * topo.nv + j;
        let base = cid * topo.n2;
        match topo.cells[cid] {
            CellKind::Infeasible => continue,
            CellKind::Face1 { k0 } => {
                let log_z = log_pi0[base + k0] + u2[k0] - tilt_div_eps[base + k0];
                let ln_pi_ij = u1[i] + uv[j] + log_z;
                if !ln_pi_ij.is_finite() || ln_pi_ij > 500.0 {
                    return Err(JointSpxVixMotError::NonFinite);
                }
                let pi_ij = if ln_pi_ij < LOG_UNDERFLOW_CUTOFF {
                    0.0
                } else {
                    ln_pi_ij.exp()
                };
                cell_log_z[cid] = log_z;
                cell_mass[cid] = pi_ij;
                sum_pi += pi_ij;

                let vi = topo.u1_var[i];
                let vj = topo.uv_var[j];
                let vk = topo.u2_var[k0];
                if let Some(idx) = vi {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = vj {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = vk {
                    grad[idx] += pi_ij;
                }
                if let Some(hmat) = hess.as_mut()
                    && pi_ij > 0.0
                {
                    let mut active = [0usize; 3];
                    let mut cnt = 0;
                    for idx in [vi, vj, vk].into_iter().flatten() {
                        active[cnt] = idx;
                        cnt += 1;
                    }
                    for a in 0..cnt {
                        let r = active[a];
                        for &c in &active[a..cnt] {
                            hmat[(r, c)] += pi_ij;
                            if r != c {
                                hmat[(c, r)] += pi_ij;
                            }
                        }
                    }
                }
            }
            CellKind::Face2 { k_lo, k_hi } => {
                let fi = m.forward_spx_t1(i);
                let s_lo = m.spx_t2.support[k_lo];
                let s_hi = m.spx_t2.support[k_hi];
                let w_lo = ((s_hi - fi) / (s_hi - s_lo)).clamp(0.0, 1.0);
                let w_hi = 1.0 - w_lo;
                let eta_lo = log_pi0[base + k_lo] + u2[k_lo] - tilt_div_eps[base + k_lo];
                let eta_hi = log_pi0[base + k_hi] + u2[k_hi] - tilt_div_eps[base + k_hi];
                let mut log_z = 0.0;
                if w_lo > 0.0 {
                    log_z += w_lo * (eta_lo - w_lo.ln());
                }
                if w_hi > 0.0 {
                    log_z += w_hi * (eta_hi - w_hi.ln());
                }
                let ln_pi_ij = u1[i] + uv[j] + log_z;
                if !ln_pi_ij.is_finite() || ln_pi_ij > 500.0 {
                    return Err(JointSpxVixMotError::NonFinite);
                }
                let pi_ij = if ln_pi_ij < LOG_UNDERFLOW_CUTOFF {
                    0.0
                } else {
                    ln_pi_ij.exp()
                };
                cell_log_z[cid] = log_z;
                cell_mass[cid] = pi_ij;
                sum_pi += pi_ij;

                let vi = topo.u1_var[i];
                let vj = topo.uv_var[j];
                let vk_lo = topo.u2_var[k_lo];
                let vk_hi = topo.u2_var[k_hi];
                if let Some(idx) = vi {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = vj {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = vk_lo {
                    grad[idx] += pi_ij * w_lo;
                }
                if let Some(idx) = vk_hi {
                    grad[idx] += pi_ij * w_hi;
                }
                if let Some(hmat) = hess.as_mut()
                    && pi_ij > 0.0
                {
                    let entries = [(vi, 1.0), (vj, 1.0), (vk_lo, w_lo), (vk_hi, w_hi)];
                    for (a, &(r_opt, wt_a)) in entries.iter().enumerate() {
                        if let Some(r) = r_opt {
                            let wa = pi_ij * wt_a;
                            for &(c_opt, wt_b) in &entries[a..] {
                                if let Some(c) = c_opt {
                                    let add = wa * wt_b;
                                    hmat[(r, c)] += add;
                                    if r != c {
                                        hmat[(c, r)] += add;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CellKind::Interior { interior_idx, .. } => {
                let ks = &topo.allowed_k[i];
                eta_buf.clear();
                for &k in ks {
                    eta_buf.push(log_pi0[base + k] + u2[k] - tilt_div_eps[base + k]);
                }
                let sol = solve_cell_newton_f64(
                    &eta_buf,
                    &basis.a0[interior_idx],
                    &basis.a1[interior_idx],
                    warm_deltas[interior_idx],
                )?;
                let ln_pi_ij = u1[i] + uv[j] + sol.log_z;
                if !ln_pi_ij.is_finite() || ln_pi_ij > 500.0 {
                    return Err(JointSpxVixMotError::NonFinite);
                }
                let pi_ij = if ln_pi_ij < LOG_UNDERFLOW_CUTOFF {
                    0.0
                } else {
                    ln_pi_ij.exp()
                };
                cell_log_z[cid] = sol.log_z;
                cell_mass[cid] = pi_ij;
                sum_pi += pi_ij;

                let vi = topo.u1_var[i];
                let vj = topo.uv_var[j];
                if let Some(idx) = vi {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = vj {
                    grad[idx] += pi_ij;
                }
                for (m_idx, &k) in ks.iter().enumerate() {
                    if let Some(vk) = topo.u2_var[k] {
                        grad[vk] += pi_ij * sol.weights[m_idx];
                    }
                }
                if let Some(hmat) = hess.as_mut()
                    && pi_ij > 0.0
                {
                    if let Some(ri) = vi {
                        hmat[(ri, ri)] += pi_ij;
                        if let Some(rj) = vj {
                            hmat[(ri, rj)] += pi_ij;
                            hmat[(rj, ri)] += pi_ij;
                        }
                    }
                    if let Some(rj) = vj {
                        hmat[(rj, rj)] += pi_ij;
                    }
                    let inv_c = sol.inv_cov;
                    let a0 = &basis.a0[interior_idx];
                    let a1 = &basis.a1[interior_idx];
                    w_a0_buf.clear();
                    w_a1_buf.clear();
                    for m_idx in 0..ks.len() {
                        let wm = sol.weights[m_idx];
                        w_a0_buf.push(wm * a0[m_idx]);
                        w_a1_buf.push(wm * a1[m_idx]);
                    }
                    for (m_idx, &k) in ks.iter().enumerate() {
                        let Some(rk) = topo.u2_var[k] else {
                            continue;
                        };
                        let wk = sol.weights[m_idx];
                        let pi_wk = pi_ij * wk;
                        if let Some(ri) = vi {
                            hmat[(ri, rk)] += pi_wk;
                            hmat[(rk, ri)] += pi_wk;
                        }
                        if let Some(rj) = vj {
                            hmat[(rj, rk)] += pi_wk;
                            hmat[(rk, rj)] += pi_wk;
                        }
                        // Exact Schur-complement block: pi_ij * (w_k delta_{kl} - (w_k a_k)^T C^{-1} (w_l a_l)).
                        hmat[(rk, rk)] += pi_wk;
                        let p0 = inv_c[0][0] * w_a0_buf[m_idx] + inv_c[0][1] * w_a1_buf[m_idx];
                        let p1 = inv_c[1][0] * w_a0_buf[m_idx] + inv_c[1][1] * w_a1_buf[m_idx];
                        for (l_idx, &kl) in ks.iter().enumerate().skip(m_idx) {
                            let Some(rl) = topo.u2_var[kl] else {
                                continue;
                            };
                            let quad = pi_ij * (p0 * w_a0_buf[l_idx] + p1 * w_a1_buf[l_idx]);
                            hmat[(rk, rl)] -= quad;
                            if rk != rl {
                                hmat[(rl, rk)] -= quad;
                            }
                        }
                    }
                }
                interior_deltas[interior_idx] = sol.delta;
                interior_weights[interior_idx] = sol.weights;
                interior_inv_cov[interior_idx] = sol.inv_cov;
            }
        }
    }

    let obj = (sum_pi - 1.0) - lin;
    if !obj.is_finite() {
        return Err(JointSpxVixMotError::NonFinite);
    }
    Ok(ReducedEvalF64 {
        obj,
        grad,
        hess,
        cell_mass,
        cell_log_z,
        interior_deltas,
        interior_weights,
        interior_inv_cov,
    })
}

/// Guyon Sinkhorn-Newton warm-start: alternating exact closed-form log-domain $u_1$ and $u_V$
/// scaling (preserving exact $u_V$ gauge pins) plus damped $u_2$ log-ratio steps.
#[allow(clippy::too_many_arguments)]
fn sinkhorn_newton_warm_start(
    topo: &JointSpxVixTopology,
    basis: &CellBasisF64,
    m: &JointSpxVixMarginals<f64>,
    log_pi0: &[f64],
    tilt_div_eps: &[f64],
    u_free: &mut [f64],
    warm_deltas: &mut [[f64; 2]],
    sweeps: usize,
) -> Result<(), JointSpxVixMotError> {
    let (mut u1, mut uv, mut u2) = topo.unpack_u(u_free);
    let mut cur_u = u_free.to_vec();
    let mut ev = eval_reduced_dual_f64(
        topo,
        basis,
        m,
        log_pi0,
        tilt_div_eps,
        &cur_u,
        warm_deltas,
        false,
    )?;
    warm_deltas.copy_from_slice(&ev.interior_deltas);

    let mut uv_shiftable_pin = vec![false; topo.nv];
    for &(_, _, pin_j) in &topo.uv_components {
        uv_shiftable_pin[pin_j] = true;
    }

    for _ in 0..sweeps {
        // 1. Exact closed-form log-domain Sinkhorn scaling on free u_1 and u_V (cell_log_z unchanged!).
        for _ in 0..2 {
            for &i in &topo.active_i {
                if topo.u1_var[i].is_none() {
                    continue;
                }
                let mut max_e = f64::NEG_INFINITY;
                for &j in &topo.active_j {
                    let lz = ev.cell_log_z[i * topo.nv + j];
                    if lz.is_finite() {
                        let e = uv[j] + lz;
                        if e > max_e {
                            max_e = e;
                        }
                    }
                }
                if max_e.is_finite() {
                    let mut sum_e = 0.0;
                    for &j in &topo.active_j {
                        let lz = ev.cell_log_z[i * topo.nv + j];
                        if lz.is_finite() {
                            sum_e += (uv[j] + lz - max_e).exp();
                        }
                    }
                    if sum_e > 0.0 {
                        u1[i] = m.spx_t1.probabilities[i].ln() - (max_e + sum_e.ln());
                    }
                }
            }
            for &j in &topo.active_j {
                if topo.uv_var[j].is_none() && !uv_shiftable_pin[j] {
                    continue;
                }
                let mut max_e = f64::NEG_INFINITY;
                for &i in &topo.active_i {
                    let lz = ev.cell_log_z[i * topo.nv + j];
                    if lz.is_finite() {
                        let e = u1[i] + lz;
                        if e > max_e {
                            max_e = e;
                        }
                    }
                }
                if max_e.is_finite() {
                    let mut sum_e = 0.0;
                    for &i in &topo.active_i {
                        let lz = ev.cell_log_z[i * topo.nv + j];
                        if lz.is_finite() {
                            sum_e += (u1[i] + lz - max_e).exp();
                        }
                    }
                    if sum_e > 0.0 {
                        uv[j] = m.vix_t1.probabilities[j].ln() - (max_e + sum_e.ln());
                    }
                }
            }
            // Re-pin u_V on each shiftable bipartite connected component without changing u1[i] + uv[j].
            for (comp_i, comp_j, pin_j) in &topo.uv_components {
                let shift = uv[*pin_j];
                if shift != 0.0 {
                    for &j in comp_j {
                        uv[j] -= shift;
                    }
                    for &i in comp_i {
                        u1[i] += shift;
                    }
                }
            }
        }

        // 2. Damped Sinkhorn log-ratio update on unpinned u_2, accepted only if reduced objective drops.
        let mut r_hat = vec![0.0; topo.n2];
        for &(i, j) in &topo.feasible_pairs {
            let cid = i * topo.nv + j;
            let ln_pi = u1[i] + uv[j] + ev.cell_log_z[cid];
            if ln_pi < LOG_UNDERFLOW_CUTOFF || !ln_pi.is_finite() {
                continue;
            }
            let pi_ij = ln_pi.exp();
            match topo.cells[cid] {
                CellKind::Infeasible => {}
                CellKind::Face1 { k0 } => r_hat[k0] += pi_ij,
                CellKind::Face2 { k_lo, k_hi } => {
                    let fi = m.forward_spx_t1(i);
                    let s_lo = m.spx_t2.support[k_lo];
                    let s_hi = m.spx_t2.support[k_hi];
                    let w_lo = ((s_hi - fi) / (s_hi - s_lo)).clamp(0.0, 1.0);
                    r_hat[k_lo] += pi_ij * w_lo;
                    r_hat[k_hi] += pi_ij * (1.0 - w_lo);
                }
                CellKind::Interior { interior_idx, .. } => {
                    for (m_idx, &k) in topo.allowed_k[i].iter().enumerate() {
                        r_hat[k] += pi_ij * ev.interior_weights[interior_idx][m_idx];
                    }
                }
            }
        }
        let mut du2 = vec![0.0; topo.n2];
        for &k in &topo.active_k {
            if topo.u2_var[k].is_some() {
                let rk = m.spx_t2.probabilities[k];
                let ratio = (rk / r_hat[k].max(1e-300)).ln();
                du2[k] = ratio.clamp(-2.0, 2.0);
            }
        }

        let u_after_1v = topo.pack_u(&u1, &uv, &u2);
        let ev_1v = eval_reduced_dual_f64(
            topo,
            basis,
            m,
            log_pi0,
            tilt_div_eps,
            &u_after_1v,
            warm_deltas,
            false,
        )?;
        let mut accepted = false;
        let mut step = 0.5;
        for _ in 0..4 {
            let mut u2_cand = u2.clone();
            for &k in &topo.active_k {
                u2_cand[k] += step * du2[k];
            }
            let cand_u = topo.pack_u(&u1, &uv, &u2_cand);
            if let Ok(cand_ev) = eval_reduced_dual_f64(
                topo,
                basis,
                m,
                log_pi0,
                tilt_div_eps,
                &cand_u,
                &ev_1v.interior_deltas,
                false,
            ) && cand_ev.obj <= ev_1v.obj + 1e-13 * ev_1v.obj.abs().max(1.0)
            {
                u2 = u2_cand;
                cur_u = cand_u;
                ev = cand_ev;
                warm_deltas.copy_from_slice(&ev.interior_deltas);
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            cur_u = u_after_1v;
            ev = ev_1v;
            warm_deltas.copy_from_slice(&ev.interior_deltas);
        }
        let g_norm = ev.grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_norm <= 1e-6 {
            break;
        }
    }
    u_free.copy_from_slice(&cur_u);
    Ok(())
}

pub(super) struct ConvergedBridgeF64 {
    u_free: Vec<f64>,
    final_eval: ReducedEvalF64,
    min_sv: f64,
    max_sv: f64,
    outer_iterations: usize,
    max_spx_t1_err: f64,
    max_vix_t1_err: f64,
    max_spx_t2_err: f64,
    max_spx_mart_err: f64,
    max_cond_spx_mart_err: f64,
    max_vix_disp_err: f64,
    max_cond_vix_disp_err: f64,
}

fn check_primal_feasibility_f64(
    topo: &JointSpxVixTopology,
    m: &JointSpxVixMarginals<f64>,
    ev: &ReducedEvalF64,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let mut sum1 = vec![0.0; topo.n1];
    let mut sumv = vec![0.0; topo.nv];
    let mut sum2 = vec![0.0; topo.n2];
    let mut max_spx_mart = 0.0_f64;
    let mut max_cond_spx_mart = 0.0_f64;
    let mut max_vix_disp = 0.0_f64;
    let mut max_cond_vix_disp = 0.0_f64;

    for &(i, j) in &topo.feasible_pairs {
        let cid = i * topo.nv + j;
        let pi_ij = ev.cell_mass[cid];
        sum1[i] += pi_ij;
        sumv[j] += pi_ij;
        let fi = m.forward_spx_t1(i);
        let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
        let mut cond_s = 0.0;
        let mut cond_v = 0.0;
        let mut sum_w = 0.0;
        match topo.cells[cid] {
            CellKind::Infeasible => {}
            CellKind::Face1 { k0 } => {
                sum2[k0] += pi_ij;
                let s2 = m.spx_t2.support[k0];
                cond_s = s2 - fi;
                cond_v = -(2.0 / m.tau) * (s2 / fi).ln() - v2;
                sum_w = 1.0;
            }
            CellKind::Face2 { k_lo, k_hi } => {
                let s_lo = m.spx_t2.support[k_lo];
                let s_hi = m.spx_t2.support[k_hi];
                let w_lo = ((s_hi - fi) / (s_hi - s_lo)).clamp(0.0, 1.0);
                let w_hi = 1.0 - w_lo;
                sum2[k_lo] += pi_ij * w_lo;
                sum2[k_hi] += pi_ij * w_hi;
                cond_s = w_lo * (s_lo - fi) + w_hi * (s_hi - fi);
                cond_v = w_lo * (-(2.0 / m.tau) * (s_lo / fi).ln() - v2)
                    + w_hi * (-(2.0 / m.tau) * (s_hi / fi).ln() - v2);
                sum_w = 1.0;
            }
            CellKind::Interior { interior_idx, .. } => {
                for (m_idx, &k) in topo.allowed_k[i].iter().enumerate() {
                    let w = ev.interior_weights[interior_idx][m_idx];
                    sum2[k] += pi_ij * w;
                    let s2 = m.spx_t2.support[k];
                    cond_s += w * (s2 - fi);
                    cond_v += w * (-(2.0 / m.tau) * (s2 / fi).ln() - v2);
                    sum_w += w;
                }
            }
        }
        if pi_ij > 0.0 && sum_w > 0.0 {
            let cs = (cond_s / sum_w).abs();
            let cv = (cond_v / sum_w).abs();
            max_spx_mart = max_spx_mart.max(pi_ij * cs);
            max_vix_disp = max_vix_disp.max(pi_ij * cv);
            if pi_ij > 1e-15 {
                max_cond_spx_mart = max_cond_spx_mart.max(cs);
                max_cond_vix_disp = max_cond_vix_disp.max(cv);
            }
        }
    }

    let max_s1 = sum1
        .iter()
        .zip(&m.spx_t1.probabilities)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_sv = sumv
        .iter()
        .zip(&m.vix_t1.probabilities)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_s2 = sum2
        .iter()
        .zip(&m.spx_t2.probabilities)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    (
        max_s1,
        max_sv,
        max_s2,
        max_spx_mart,
        max_cond_spx_mart,
        max_vix_disp,
        max_cond_vix_disp,
    )
}

/// Phase-I LP check used only when the dual solver fails to converge, to cleanly distinguish
/// genuinely infeasible joint marginals from numerical non-convergence.
fn is_joint_problem_lp_feasible(topo: &JointSpxVixTopology, m: &JointSpxVixMarginals<f64>) -> bool {
    let lp_feas = (1e-9_f64)
        .max(4.0 * (topo.input_prob_mismatch + topo.input_mean_mismatch + topo.input_vix_mismatch));
    let mut lp = Problem::new(OptimizationDirection::Minimize);
    let mut triple_vars = Vec::new();
    let mut s1_buckets: Vec<Vec<(microlp::Variable, f64)>> = vec![Vec::new(); topo.n1];
    let mut v1_buckets: Vec<Vec<(microlp::Variable, f64)>> = vec![Vec::new(); topo.nv];
    let mut s2_buckets: Vec<Vec<(microlp::Variable, f64)>> = vec![Vec::new(); topo.n2];

    for &(i, j) in &topo.feasible_pairs {
        let fi = m.forward_spx_t1(i);
        let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
        let ks = &topo.allowed_k[i];
        let scale_s = ks
            .iter()
            .map(|&k| (m.spx_t2.support[k] - fi).abs())
            .fold(0.0_f64, f64::max);
        let scale_v = ks
            .iter()
            .map(|&k| (bregman_log_contract(m.spx_t2.support[k], fi, m.tau) - v2).abs())
            .fold(0.0_f64, f64::max);
        let mut mart_row = Vec::with_capacity(ks.len());
        let mut vix_row = Vec::with_capacity(ks.len());
        for &k in ks {
            let var = lp.add_var(0.0, (0.0, f64::INFINITY));
            triple_vars.push(var);
            s1_buckets[i].push((var, 1.0));
            v1_buckets[j].push((var, 1.0));
            s2_buckets[k].push((var, 1.0));
            let s2 = m.spx_t2.support[k];
            if scale_s > 0.0 {
                let ds = (s2 - fi) / scale_s;
                if ds != 0.0 {
                    mart_row.push((var, ds));
                }
            }
            if scale_v > 0.0 {
                let dv = (bregman_log_contract(s2, fi, m.tau) - v2) / scale_v;
                if dv != 0.0 {
                    vix_row.push((var, dv));
                }
            }
        }
        if !mart_row.is_empty() {
            lp.add_constraint(mart_row, Eq, 0.0);
        }
        if !vix_row.is_empty() {
            lp.add_constraint(vix_row, Eq, 0.0);
        }
    }
    for &i in &topo.active_i {
        lp.add_constraint(
            std::mem::take(&mut s1_buckets[i]),
            Eq,
            m.spx_t1.probabilities[i],
        );
    }
    for &j in &topo.active_j {
        lp.add_constraint(
            std::mem::take(&mut v1_buckets[j]),
            Eq,
            m.vix_t1.probabilities[j],
        );
    }
    for &k in &topo.active_k {
        lp.add_constraint(
            std::mem::take(&mut s2_buckets[k]),
            Eq,
            m.spx_t2.probabilities[k],
        );
    }
    let mut options = SolveOptions::default();
    options.tolerances.feasibility = lp_feas;
    options.tolerances.prune_epsilon = 1e-14;
    matches!(
        lp.solve_with(options)
            .ok()
            .and_then(|s| s.into_solution().ok())
            .map(|s| s.status()),
        Some(SolutionStatus::Optimal)
    )
}

/// Core `f64` dispersion-constrained martingale Schrödinger bridge solver with
/// $\varepsilon$-continuation, Guyon Sinkhorn-Newton warm-start, and global damped reduced-Newton.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_reduced_bridge_core(
    topo: &JointSpxVixTopology,
    basis: &CellBasisF64,
    m: &JointSpxVixMarginals<f64>,
    log_pi0: &[f64],
    payoff_tilt: &[f64],
    eps: f64,
    max_iters: usize,
    tol: f64,
) -> Result<ConvergedBridgeF64, JointSpxVixMotError> {
    let nf = topo.n_free;
    let total = topo.n1 * topo.nv * topo.n2;
    let max_abs_tilt = payoff_tilt.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let has_tilt = max_abs_tilt > 0.0;

    // Build geometric continuation schedule on effective epsilon when payoff tilt is nonzero.
    let mut schedule = Vec::new();
    if has_tilt {
        let mut cur = eps.max(0.25 * max_abs_tilt);
        while cur > eps * 1.001 {
            schedule.push(cur);
            cur = (cur * 0.35).max(eps);
        }
    }
    schedule.push(eps);

    let mut var_scale = vec![1.0_f64; nf];
    for &i in &topo.active_i {
        if let Some(v) = topo.u1_var[i] {
            var_scale[v] = m.spx_t1.probabilities[i].max(1e-30);
        }
    }
    for &j in &topo.active_j {
        if let Some(v) = topo.uv_var[j] {
            var_scale[v] = m.vix_t1.probabilities[j].max(1e-30);
        }
    }
    for &k in &topo.active_k {
        if let Some(v) = topo.u2_var[k] {
            var_scale[v] = m.spx_t2.probabilities[k].max(1e-30);
        }
    }
    let rel_norm = |grad: &[f64]| -> f64 {
        grad.iter()
            .zip(&var_scale)
            .map(|(g, s)| g.abs() / s)
            .fold(0.0_f64, f64::max)
    };
    let mut u_free = vec![0.0; nf];
    let mut warm_deltas = vec![[0.0; 2]; topo.interior_pairs.len()];
    let mut tilt_div_eps = vec![0.0; total];
    let mut total_outer_iters = 0usize;

    for (stage_idx, &stage_eps) in schedule.iter().enumerate() {
        let is_final = stage_idx + 1 == schedule.len();
        let stage_tol = if is_final { tol } else { (tol * 1e4).max(1e-7) };
        let stage_iters = if is_final {
            max_iters
        } else {
            max_iters.min(35)
        };
        if has_tilt {
            let inv_e = 1.0 / stage_eps;
            for idx in 0..total {
                tilt_div_eps[idx] = payoff_tilt[idx] * inv_e;
            }
        }

        // Warm-start with Sinkhorn-Newton sweeps.
        let warm_sweeps = if stage_idx == 0 { 10 } else { 4 };
        sinkhorn_newton_warm_start(
            topo,
            basis,
            m,
            log_pi0,
            &tilt_div_eps,
            &mut u_free,
            &mut warm_deltas,
            warm_sweeps,
        )?;

        let mut ev = eval_reduced_dual_f64(
            topo,
            basis,
            m,
            log_pi0,
            &tilt_div_eps,
            &u_free,
            &warm_deltas,
            true,
        )?;
        warm_deltas.copy_from_slice(&ev.interior_deltas);
        let mut g_norm = ev.grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let mut rel_gn = rel_norm(&ev.grad);
        let rel_tol = (stage_tol * 1e2).max(1e-10);
        let mut damping = 1e-11;
        let mut trust_cap = 25.0_f64;

        let mut polish_left = if is_final { 2u8 } else { 0u8 };
        for _ in 0..stage_iters {
            let in_polish = g_norm <= stage_tol && (!is_final || rel_gn <= rel_tol);
            if in_polish {
                if polish_left == 0 || (g_norm <= 1e-14 && rel_gn <= 1e-12) {
                    break;
                }
                polish_left -= 1;
            }
            if nf == 0 {
                break;
            }
            total_outer_iters += 1;
            let hess = ev.hess.as_ref().unwrap();
            let rhs = DVector::from_column_slice(&ev.grad);
            let mut step_vec = None;
            for _ in 0..10 {
                let mut h_reg = hess.clone();
                for idx in 0..nf {
                    let diag_scale = if g_norm <= 1e-8 && damping <= 1e-10 {
                        hess[(idx, idx)].abs().max(1e-18)
                    } else {
                        1.0
                    };
                    h_reg[(idx, idx)] += damping * diag_scale;
                }
                if let Some(chol) = h_reg.cholesky() {
                    step_vec = Some(chol.solve(&rhs));
                    break;
                }
                damping = (damping * 10.0).max(1e-10);
            }
            let dir = match step_vec {
                Some(d) => d,
                None => hess
                    .clone()
                    .svd(true, true)
                    .solve(&rhs, 1e-12)
                    .map_err(|_| {
                        JointSpxVixMotError::Numerical("reduced Newton SVD solve failed")
                    })?,
            };
            let slope = -ev
                .grad
                .iter()
                .zip(dir.iter())
                .map(|(g, d)| g * d)
                .sum::<f64>();
            let max_d = dir.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let step_scale = if max_d > trust_cap {
                trust_cap / max_d
            } else {
                1.0
            };
            let mut alpha = 1.0;
            let mut accepted = false;
            while alpha >= 1e-12 {
                let eff_alpha = alpha * step_scale;
                let cand: Vec<f64> = u_free
                    .iter()
                    .enumerate()
                    .map(|(idx, &v)| v - eff_alpha * dir[idx])
                    .collect();
                if let Ok(cand_ev) = eval_reduced_dual_f64(
                    topo,
                    basis,
                    m,
                    log_pi0,
                    &tilt_div_eps,
                    &cand,
                    &warm_deltas,
                    false,
                ) {
                    let cand_gn = cand_ev.grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                    let cand_rel = rel_norm(&cand_ev.grad);
                    let improved = cand_gn < g_norm || (cand_gn <= stage_tol && cand_rel < rel_gn);
                    let ok = if in_polish {
                        improved
                    } else {
                        cand_ev.obj
                            <= ev.obj
                                + 1e-4 * eff_alpha * slope.min(0.0)
                                + 1e-14 * ev.obj.abs().max(1.0)
                            || improved
                    };
                    if ok {
                        u_free = cand;
                        warm_deltas.copy_from_slice(&cand_ev.interior_deltas);
                        ev = eval_reduced_dual_f64(
                            topo,
                            basis,
                            m,
                            log_pi0,
                            &tilt_div_eps,
                            &u_free,
                            &warm_deltas,
                            true,
                        )?;
                        warm_deltas.copy_from_slice(&ev.interior_deltas);
                        g_norm = ev.grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                        rel_gn = rel_norm(&ev.grad);
                        damping = (damping * 0.25).max(1e-15);
                        if alpha == 1.0 && max_d >= 0.5 * trust_cap {
                            trust_cap = (trust_cap * 2.0).min(1e5);
                        } else if alpha < 1.0 {
                            trust_cap = (trust_cap * 0.5).max(15.0);
                        }
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                if in_polish {
                    break;
                }
                damping *= 10.0;
                trust_cap = (trust_cap * 0.5).max(15.0);
                if damping > 1e4 {
                    break;
                }
            }
        }

        if is_final && g_norm > tol.max(1e-11) {
            if !is_joint_problem_lp_feasible(topo, m) {
                return Err(JointSpxVixMotError::InfeasibleJointMarginals);
            }
            return Err(JointSpxVixMotError::NotConverged);
        }
    }

    // Final exact evaluation with Hessian and full unpinned primal feasibility audit.
    let final_eval = eval_reduced_dual_f64(
        topo,
        basis,
        m,
        log_pi0,
        &tilt_div_eps,
        &u_free,
        &warm_deltas,
        true,
    )?;
    let (
        max_spx_t1_err,
        max_vix_t1_err,
        max_spx_t2_err,
        max_spx_mart_err,
        max_cond_spx_mart_err,
        max_vix_disp_err,
        max_cond_vix_disp_err,
    ) = check_primal_feasibility_f64(topo, m, &final_eval);

    let feas_tol = (20.0 * tol).max(1e-10)
        + 10.0 * (topo.input_prob_mismatch + topo.input_mean_mismatch + topo.input_vix_mismatch);
    let max_marg = max_spx_t1_err.max(max_vix_t1_err).max(max_spx_t2_err);
    if max_marg > feas_tol
        || max_spx_mart_err / topo.x_scale > feas_tol
        || max_vix_disp_err / topo.v_var_scale > feas_tol
    {
        if !is_joint_problem_lp_feasible(topo, m) {
            return Err(JointSpxVixMotError::InfeasibleJointMarginals);
        }
        return Err(JointSpxVixMotError::NotConverged);
    }

    let (min_sv, max_sv) = if nf > 0 {
        let svd = final_eval.hess.as_ref().unwrap().clone().svd(false, false);
        let hi = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
        let lo = svd
            .singular_values
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        (lo, hi)
    } else {
        (1.0, 1.0)
    };

    Ok(ConvergedBridgeF64 {
        u_free,
        final_eval,
        min_sv,
        max_sv,
        outer_iterations: total_outer_iters,
        max_spx_t1_err,
        max_vix_t1_err,
        max_spx_t2_err,
        max_spx_mart_err,
        max_cond_spx_mart_err,
        max_vix_disp_err,
        max_cond_vix_disp_err,
    })
}

// ============================================================================
// Decoupled SVD-Guarded 1-/2-Pass Newton-IFT AD Lifting Across <T: Real>
// ============================================================================

struct CellLiftT<T: Real> {
    delta: [T; 2],
    log_z: T,
    weights: Vec<T>,
}

/// Evaluates an interior cell in `<T: Real>` and lifts its $2\times 2$ conditional root $\tilde{\delta}_{ij}$
/// via 1-pass (first-order AD) or 2-pass (second-order `Dual2`) Newton–IFT.
#[allow(clippy::too_many_arguments)]
fn eval_interior_cell_t<T: Real>(
    eta_t: &[T],
    a0_t: &[T],
    a1_t: &[T],
    primal_delta: [f64; 2],
    primal_inv_cov: [[f64; 2]; 2],
    lift_derivs: bool,
    refine: bool,
) -> Result<CellLiftT<T>, JointSpxVixMotError> {
    let n = eta_t.len();
    let mut delta = [T::from_f64(primal_delta[0]), T::from_f64(primal_delta[1])];

    let eval_w = |d: [T; 2]| -> Result<(T, Vec<T>, [T; 2]), JointSpxVixMotError> {
        let mut zs = Vec::with_capacity(n);
        let mut z_max = f64::NEG_INFINITY;
        for m_idx in 0..n {
            let z = eta_t[m_idx] + d[0] * a0_t[m_idx] + d[1] * a1_t[m_idx];
            if !z.all_lanes_finite() {
                return Err(JointSpxVixMotError::NonFinite);
            }
            if z.val() > z_max {
                z_max = z.val();
            }
            zs.push(z);
        }
        let mut exps = Vec::with_capacity(n);
        let mut sum_e = T::zero();
        for &z in &zs {
            let e = safe_exp_t(z - z_max);
            sum_e += e;
            exps.push(e);
        }
        if !sum_e.all_lanes_finite() || sum_e.val() <= 0.0 {
            return Err(JointSpxVixMotError::NonFinite);
        }
        let inv_s = T::one() / sum_e;
        let mut weights = Vec::with_capacity(n);
        let mut g0 = T::zero();
        let mut g1 = T::zero();
        for m_idx in 0..n {
            let wm = exps[m_idx] * inv_s;
            g0 += wm * a0_t[m_idx];
            g1 += wm * a1_t[m_idx];
            weights.push(wm);
        }
        let log_z = sum_e.ln() + z_max;
        Ok((log_z, weights, [g0, g1]))
    };

    if lift_derivs {
        let cell_ill = refine
            || primal_inv_cov[0][0]
                .abs()
                .max(primal_inv_cov[1][1].abs())
                .max(primal_inv_cov[0][1].abs())
                > 1e3;
        let passes = if T::needs_second_order() {
            if cell_ill { 3 } else { 2 }
        } else if cell_ill {
            2
        } else {
            1
        };
        for _ in 0..passes {
            let (_, _, g) = eval_w(delta)?;
            let r0 = g[0] - g[0].val();
            let r1 = g[1] - g[1].val();
            delta[0] -= r0 * primal_inv_cov[0][0] + r1 * primal_inv_cov[0][1];
            delta[1] -= r0 * primal_inv_cov[1][0] + r1 * primal_inv_cov[1][1];
        }
    }
    let (log_z, weights, _) = eval_w(delta)?;
    Ok(CellLiftT {
        delta,
        log_z,
        weights,
    })
}

/// Evaluates the reduced KKT gradient residual $R_{\mathrm{red}}(\tilde{u}_{\mathrm{free}})$ in `<T: Real>`.
#[allow(clippy::too_many_arguments)]
fn eval_reduced_kkt_residual_t<T: Real>(
    topo: &JointSpxVixTopology,
    m: &JointSpxVixMarginals<T>,
    log_pi0_t: &[T],
    tilt_div_eps_t: &[T],
    u_free_t: &[T],
    primal_eval: &ReducedEvalF64,
    lift_cells: bool,
    refine_cells: bool,
) -> Result<Vec<T>, JointSpxVixMotError> {
    let (u1, uv, u2) = topo.unpack_u_t(u_free_t);
    let mut grad = vec![T::zero(); topo.n_free];
    for &i in &topo.active_i {
        if let Some(v) = topo.u1_var[i] {
            grad[v] = -m.spx_t1.probabilities[i];
        }
    }
    for &j in &topo.active_j {
        if let Some(v) = topo.uv_var[j] {
            grad[v] = -m.vix_t1.probabilities[j];
        }
    }
    for &k in &topo.active_k {
        if let Some(v) = topo.u2_var[k] {
            grad[v] = -m.spx_t2.probabilities[k];
        }
    }

    let mut eta_t = Vec::with_capacity(topo.n2);
    let mut a0_t = Vec::with_capacity(topo.n2);
    let mut a1_t = Vec::with_capacity(topo.n2);

    for &(i, j) in &topo.feasible_pairs {
        let cid = i * topo.nv + j;
        let base = cid * topo.n2;
        let vi = topo.u1_var[i];
        let vj = topo.uv_var[j];
        match topo.cells[cid] {
            CellKind::Infeasible => {}
            CellKind::Face1 { k0 } => {
                let log_z = log_pi0_t[base + k0] + u2[k0] - tilt_div_eps_t[base + k0];
                let pi_ij = safe_exp_t(u1[i] + uv[j] + log_z);
                if let Some(idx) = vi {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = vj {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = topo.u2_var[k0] {
                    grad[idx] += pi_ij;
                }
            }
            CellKind::Face2 { k_lo, k_hi } => {
                let fi = m.forward_spx_t1(i);
                let s_lo = m.spx_t2.support[k_lo];
                let s_hi = m.spx_t2.support[k_hi];
                let w_lo = (s_hi - fi) / (s_hi - s_lo);
                let w_hi = T::one() - w_lo;
                let eta_lo = log_pi0_t[base + k_lo] + u2[k_lo] - tilt_div_eps_t[base + k_lo];
                let eta_hi = log_pi0_t[base + k_hi] + u2[k_hi] - tilt_div_eps_t[base + k_hi];
                let mut log_z = T::zero();
                if w_lo.val() > 0.0 {
                    log_z += w_lo * (eta_lo - w_lo.ln());
                }
                if w_hi.val() > 0.0 {
                    log_z += w_hi * (eta_hi - w_hi.ln());
                }
                let pi_ij = safe_exp_t(u1[i] + uv[j] + log_z);
                if let Some(idx) = vi {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = vj {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = topo.u2_var[k_lo] {
                    grad[idx] += pi_ij * w_lo;
                }
                if let Some(idx) = topo.u2_var[k_hi] {
                    grad[idx] += pi_ij * w_hi;
                }
            }
            CellKind::Interior {
                interior_idx,
                scale_s,
                scale_v,
            } => {
                let fi = m.forward_spx_t1(i);
                let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
                let ks = &topo.allowed_k[i];
                eta_t.clear();
                a0_t.clear();
                a1_t.clear();
                for &k in ks {
                    let s2 = m.spx_t2.support[k];
                    eta_t.push(log_pi0_t[base + k] + u2[k] - tilt_div_eps_t[base + k]);
                    a0_t.push((s2 - fi) / scale_s);
                    a1_t.push((bregman_log_contract(s2, fi, m.tau) - v2) / scale_v);
                }
                let cell = eval_interior_cell_t(
                    &eta_t,
                    &a0_t,
                    &a1_t,
                    primal_eval.interior_deltas[interior_idx],
                    primal_eval.interior_inv_cov[interior_idx],
                    lift_cells,
                    refine_cells,
                )?;
                let pi_ij = safe_exp_t(u1[i] + uv[j] + cell.log_z);
                if let Some(idx) = vi {
                    grad[idx] += pi_ij;
                }
                if let Some(idx) = vj {
                    grad[idx] += pi_ij;
                }
                for (m_idx, &k) in ks.iter().enumerate() {
                    if let Some(vk) = topo.u2_var[k] {
                        grad[vk] += pi_ij * cell.weights[m_idx];
                    }
                }
            }
        }
    }
    Ok(grad)
}

/// Lifts a converged primal `f64` Schrödinger bridge solution across `<T: Real>` via
/// SVD-guarded 1- or 2-pass decoupled Newton–IFT and assembles the full [`JointSpxVixBridgeReport`].
#[allow(clippy::too_many_arguments)]
pub(super) fn lift_and_assemble_bridge_report<T: Real>(
    topo: &JointSpxVixTopology,
    m: &JointSpxVixMarginals<T>,
    log_pi0_t: &[T],
    payoff_tilt_t: &[T],
    eps_t: T,
    conv: &ConvergedBridgeF64,
    any_derivs: bool,
) -> Result<JointSpxVixBridgeReport<T>, JointSpxVixMotError> {
    let nf = topo.n_free;
    let total = topo.n1 * topo.nv * topo.n2;
    let tilt_div_eps_t: Vec<T> = payoff_tilt_t.iter().map(|&g| g / eps_t).collect();
    let mut u_free_t: Vec<T> = conv.u_free.iter().map(|&v| T::from_f64(v)).collect();

    let mut outer_ill = false;
    if any_derivs && nf > 0 {
        let hmat = conv.final_eval.hess.as_ref().unwrap().clone();
        let svd = hmat.svd(true, true);
        let sigma_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
        if !sigma_max.is_finite() || sigma_max <= 0.0 {
            return Err(JointSpxVixMotError::Numerical(
                "reduced KKT Hessian SVD inversion failed",
            ));
        }
        let sigma_min = svd
            .singular_values
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let (Some(u_mat), Some(v_t_mat)) = (svd.u.as_ref(), svd.v_t.as_ref()) else {
            return Err(JointSpxVixMotError::Numerical(
                "reduced KKT Hessian SVD factors unavailable",
            ));
        };
        let sv_cutoff = 1e-15 * sigma_max;
        outer_ill = sigma_min < 1e-7 * sigma_max;
        let passes = if T::needs_second_order() {
            if outer_ill { 4 } else { 2 }
        } else if outer_ill {
            3
        } else {
            1
        };
        for _ in 0..passes {
            let r = eval_reduced_kkt_residual_t(
                topo,
                m,
                log_pi0_t,
                &tilt_div_eps_t,
                &u_free_t,
                &conv.final_eval,
                true,
                outer_ill,
            )?;
            let r_delta: Vec<T> = r.iter().map(|&rc| rc - rc.val()).collect();
            let mut z_buf = vec![T::zero(); nf];
            for (p, &sv) in svd.singular_values.iter().enumerate() {
                if sv > sv_cutoff {
                    let mut dot = T::zero();
                    for (col, &rd) in r_delta.iter().enumerate() {
                        let ucp = u_mat[(col, p)];
                        if ucp != 0.0 {
                            dot += rd * ucp;
                        }
                    }
                    z_buf[p] = dot / sv;
                }
            }
            for (row, ui) in u_free_t.iter_mut().enumerate() {
                for (p, &zp) in z_buf.iter().enumerate() {
                    let vpr = v_t_mat[(p, row)];
                    if vpr != 0.0 {
                        *ui -= zp * vpr;
                    }
                }
            }
        }
    }

    // Final `<T: Real>` evaluation of every feasible cell to produce exact lifted coupling,
    // physical dual potentials (converting from Bregman basis back to standard SPX/VIX basis),
    // KL divergence, payoff expectation, and dual objective.
    let (u1_tilde, uv_tilde, u2_tilde) = topo.unpack_u_t(&u_free_t);
    let mut coupling = vec![T::zero(); total];
    let mut dyn_delta_s = vec![T::zero(); topo.n1 * topo.nv];
    let mut dyn_delta_v = vec![T::zero(); topo.n1 * topo.nv];
    let mut kl_div = T::zero();
    let mut payoff_exp = T::zero();
    let mut sum_pi_t = T::zero();
    let two_over_tau = T::from_f64(2.0) / m.tau;

    let mut eta_t = Vec::with_capacity(topo.n2);
    let mut a0_t = Vec::with_capacity(topo.n2);
    let mut a1_t = Vec::with_capacity(topo.n2);

    for &(i, j) in &topo.feasible_pairs {
        let cid = i * topo.nv + j;
        let base = cid * topo.n2;
        match topo.cells[cid] {
            CellKind::Infeasible => {}
            CellKind::Face1 { k0 } => {
                let log_z = log_pi0_t[base + k0] + u2_tilde[k0] - tilt_div_eps_t[base + k0];
                let ln_pi_ij = u1_tilde[i] + uv_tilde[j] + log_z;
                let pi_ij = safe_exp_t(ln_pi_ij);
                coupling[base + k0] = pi_ij;
                sum_pi_t += pi_ij;
                if pi_ij.val() > 0.0 || pi_ij.has_nonzero_derivative_lanes() {
                    let ln_ratio = ln_pi_ij - log_pi0_t[base + k0];
                    kl_div += pi_ij * ln_ratio;
                    payoff_exp += pi_ij * payoff_tilt_t[base + k0];
                }
            }
            CellKind::Face2 { k_lo, k_hi } => {
                let fi = m.forward_spx_t1(i);
                let s_lo = m.spx_t2.support[k_lo];
                let s_hi = m.spx_t2.support[k_hi];
                let w_lo = (s_hi - fi) / (s_hi - s_lo);
                let w_hi = T::one() - w_lo;
                let eta_lo = log_pi0_t[base + k_lo] + u2_tilde[k_lo] - tilt_div_eps_t[base + k_lo];
                let eta_hi = log_pi0_t[base + k_hi] + u2_tilde[k_hi] - tilt_div_eps_t[base + k_hi];
                let mut log_z = T::zero();
                if w_lo.val() > 0.0 {
                    log_z += w_lo * (eta_lo - w_lo.ln());
                }
                if w_hi.val() > 0.0 {
                    log_z += w_hi * (eta_hi - w_hi.ln());
                }
                if w_lo.val() > 0.0 && w_hi.val() > 0.0 {
                    dyn_delta_s[cid] =
                        eps_t * ((eta_lo - w_lo.ln()) - (eta_hi - w_hi.ln())) / (s_hi - s_lo);
                }
                let ln_pi_ij = u1_tilde[i] + uv_tilde[j] + log_z;
                let pi_ij = safe_exp_t(ln_pi_ij);
                sum_pi_t += pi_ij;
                for &(k, wk) in &[(k_lo, w_lo), (k_hi, w_hi)] {
                    if wk.val() > 0.0 {
                        let p_ijk = pi_ij * wk;
                        coupling[base + k] = p_ijk;
                        if p_ijk.val() > 0.0 || p_ijk.has_nonzero_derivative_lanes() {
                            let ln_ratio = ln_pi_ij + wk.ln() - log_pi0_t[base + k];
                            kl_div += p_ijk * ln_ratio;
                            payoff_exp += p_ijk * payoff_tilt_t[base + k];
                        }
                    }
                }
            }
            CellKind::Interior {
                interior_idx,
                scale_s,
                scale_v,
            } => {
                let fi = m.forward_spx_t1(i);
                let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
                let ks = &topo.allowed_k[i];
                eta_t.clear();
                a0_t.clear();
                a1_t.clear();
                for &k in ks {
                    let s2 = m.spx_t2.support[k];
                    eta_t.push(log_pi0_t[base + k] + u2_tilde[k] - tilt_div_eps_t[base + k]);
                    a0_t.push((s2 - fi) / scale_s);
                    a1_t.push((bregman_log_contract(s2, fi, m.tau) - v2) / scale_v);
                }
                let cell = eval_interior_cell_t(
                    &eta_t,
                    &a0_t,
                    &a1_t,
                    conv.final_eval.interior_deltas[interior_idx],
                    conv.final_eval.interior_inv_cov[interior_idx],
                    any_derivs,
                    outer_ill,
                )?;
                let ln_pi_ij = u1_tilde[i] + uv_tilde[j] + cell.log_z;
                let pi_ij = safe_exp_t(ln_pi_ij);
                sum_pi_t += pi_ij;

                // Convert Bregman-basis cell multipliers back to exact physical (Delta_S, Delta_V):
                //   hat_dS * (s2 - f_i) + hat_dV * (q_{i,k} - v_j^2)
                //   == (hat_dS + (2/(tau*f_i)) * hat_dV) * (s2 - f_i) + hat_dV * (-(2/tau) ln(s2/f_i) - v_j^2).
                let hat_ds = eps_t * cell.delta[0] / scale_s;
                let hat_dv = eps_t * cell.delta[1] / scale_v;
                dyn_delta_s[cid] = hat_ds + (two_over_tau / fi) * hat_dv;
                dyn_delta_v[cid] = hat_dv;

                for (m_idx, &k) in ks.iter().enumerate() {
                    let wk = cell.weights[m_idx];
                    let p_ijk = pi_ij * wk;
                    coupling[base + k] = p_ijk;
                    if p_ijk.val() > 0.0 || p_ijk.has_nonzero_derivative_lanes() {
                        // Exact log(pi_{ijk} / pi_{0,ijk}) without taking ln of tiny probabilities.
                        let ln_ratio = u1_tilde[i]
                            + uv_tilde[j]
                            + u2_tilde[k]
                            + cell.delta[0] * a0_t[m_idx]
                            + cell.delta[1] * a1_t[m_idx]
                            - tilt_div_eps_t[base + k];
                        kl_div += p_ijk * ln_ratio;
                        payoff_exp += p_ijk * payoff_tilt_t[base + k];
                    }
                }
            }
        }
    }

    let static_spx_t1: Vec<T> = u1_tilde.into_iter().map(|v| v * eps_t).collect();
    let static_vix_t1: Vec<T> = uv_tilde.into_iter().map(|v| v * eps_t).collect();
    let static_spx_t2: Vec<T> = u2_tilde.into_iter().map(|v| v * eps_t).collect();
    let dual_hedge = JointSpxVixDualHedge {
        static_spx_t1,
        static_vix_t1,
        static_spx_t2,
        dynamic_spx_delta: dyn_delta_s,
        dynamic_var_hedge: dyn_delta_v,
        n_spx_t1: topo.n1,
        n_vix_t1: topo.nv,
        n_spx_t2: topo.n2,
    };
    // Exact dual optimum including stationary -eps*(sum(pi) - 1) term so envelope theorem holds identically.
    let objective_value = dual_hedge.static_cost(m) - eps_t * (sum_pi_t - T::one());

    if !objective_value.all_lanes_finite()
        || !payoff_exp.all_lanes_finite()
        || !kl_div.all_lanes_finite()
        || coupling.iter().any(|v| !v.all_lanes_finite())
        || dual_hedge
            .static_spx_t1
            .iter()
            .chain(&dual_hedge.static_vix_t1)
            .chain(&dual_hedge.static_spx_t2)
            .chain(&dual_hedge.dynamic_spx_delta)
            .chain(&dual_hedge.dynamic_var_hedge)
            .any(|v| !v.all_lanes_finite())
    {
        return Err(JointSpxVixMotError::NonFinite);
    }

    Ok(JointSpxVixBridgeReport {
        coupling,
        n_spx_t1: topo.n1,
        n_vix_t1: topo.nv,
        n_spx_t2: topo.n2,
        dual_hedge,
        objective_value,
        payoff_expectation: payoff_exp,
        kl_divergence: kl_div,
        max_spx_t1_marginal_error: conv.max_spx_t1_err,
        max_vix_t1_marginal_error: conv.max_vix_t1_err,
        max_spx_t2_marginal_error: conv.max_spx_t2_err,
        max_spx_martingale_error: conv.max_spx_mart_err,
        max_conditional_spx_martingale_error: conv.max_cond_spx_mart_err,
        max_vix_dispersion_error: conv.max_vix_disp_err,
        max_conditional_vix_dispersion_error: conv.max_cond_vix_disp_err,
        reduced_hessian_min_singular_value: conv.min_sv,
        reduced_hessian_max_singular_value: conv.max_sv,
        outer_iterations: conv.outer_iterations,
    })
}
