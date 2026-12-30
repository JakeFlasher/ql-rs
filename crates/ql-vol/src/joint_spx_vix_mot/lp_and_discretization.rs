use super::bridge_solver::solve_cell_newton_f64;
use super::{
    JointSpxVixDualHedge, JointSpxVixLpCertification, JointSpxVixMarginals, JointSpxVixMotError,
    JointSpxVixTopology, SpxSmileSpec, TwoRegimeSpxVixSpec, bregman_log_contract,
    checked_grid_triples, validate_joint_spx_vix_marginals,
};
use crate::bass_lv_and_multiperiod_mot::{DiscreteMarginal, transport_grid::PayoffRange};
use crate::black::black76_undiscounted;
use crate::essvi_global_and_sinkhorn_mot::{essvi_density_terms, essvi_within_caps};
use microlp::{ComparisonOp::Eq, OptimizationDirection, Problem, SolutionStatus, SolveOptions};
use ql_ad::{Real, ScaledJetCoeff};
use ql_math::probabilist_gauss_hermite;
use ql_math::scaled_math::log_ratio;

// ============================================================================
// Exact Zero-Regularization microlp LP Sub-/Super-Replication Certification
// ============================================================================

struct LpDirectionCert {
    value: f64,
    duality_gap: f64,
    max_marg_err: f64,
    max_mart_err: f64,
    max_vix_err: f64,
    max_viol: f64,
    hedge: JointSpxVixDualHedge<f64>,
}

struct GridSolution {
    sol: microlp::Solution,
    vars: Vec<Option<microlp::Variable>>,
    s1_con: Vec<Option<microlp::Constraint>>,
    v1_con: Vec<Option<microlp::Constraint>>,
    s2_con: Vec<Option<microlp::Constraint>>,
    mart_con: Vec<Option<(microlp::Constraint, f64)>>,
    vix_con: Vec<Option<(microlp::Constraint, f64)>>,
}

// A zero-cost phase-I solve is restricted to the bridge support.
// Price bounds require all active triples for pointwise domination.
fn solve_grid(
    topo: &JointSpxVixTopology,
    m: &JointSpxVixMarginals<f64>,
    lp_feas: f64,
    cost: Option<&dyn Fn(usize) -> f64>,
) -> Result<GridSolution, JointSpxVixMotError> {
    let total = topo.n1 * topo.nv * topo.n2;
    let mut lp = Problem::new(OptimizationDirection::Minimize);
    let mut vars: Vec<Option<microlp::Variable>> = vec![None; total];
    let mut s1_buckets: Vec<Vec<(microlp::Variable, f64)>> = vec![Vec::new(); topo.n1];
    let mut v1_buckets: Vec<Vec<(microlp::Variable, f64)>> = vec![Vec::new(); topo.nv];
    let mut s2_buckets: Vec<Vec<(microlp::Variable, f64)>> = vec![Vec::new(); topo.n2];

    let mut mart_con = vec![None; topo.n1 * topo.nv];
    let mut vix_con = vec![None; topo.n1 * topo.nv];
    for &i in &topo.active_i {
        let fi = m.forward_spx_t1(i);
        let ks = if cost.is_some() {
            &topo.active_k
        } else {
            &topo.allowed_k[i]
        };
        let ss = ks
            .iter()
            .map(|&k| (m.spx_t2.support[k] - fi).abs())
            .fold(0.0_f64, f64::max);
        for &j in &topo.active_j {
            let cid = i * topo.nv + j;
            if cost.is_none() && matches!(topo.cells[cid], super::CellKind::Infeasible) {
                continue;
            }
            let base = cid * topo.n2;
            let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
            let sv = ks
                .iter()
                .map(|&k| (bregman_log_contract(m.spx_t2.support[k], fi, m.tau) - v2).abs())
                .fold(0.0_f64, f64::max);
            let mut m_row = Vec::with_capacity(ks.len());
            let mut v_row = Vec::with_capacity(ks.len());
            for &k in ks {
                let idx = base + k;
                let var = lp.add_var(cost.map_or(0., |cost| cost(idx)), (0.0, f64::INFINITY));
                vars[idx] = Some(var);
                s1_buckets[i].push((var, 1.0));
                v1_buckets[j].push((var, 1.0));
                s2_buckets[k].push((var, 1.0));
                let s2 = m.spx_t2.support[k];
                if ss > 0.0 {
                    let ds = (s2 - fi) / ss;
                    if ds != 0.0 {
                        m_row.push((var, ds));
                    }
                }
                if sv > 0.0 {
                    let dv = (bregman_log_contract(s2, fi, m.tau) - v2) / sv;
                    if dv != 0.0 {
                        v_row.push((var, dv));
                    }
                }
            }
            if !m_row.is_empty() {
                mart_con[cid] = Some((lp.add_constraint(m_row, Eq, 0.0), ss));
            }
            if !v_row.is_empty() {
                vix_con[cid] = Some((lp.add_constraint(v_row, Eq, 0.0), sv));
            }
        }
    }

    let mut constrain = |buckets: Vec<Vec<(microlp::Variable, f64)>>, p: &[f64]| {
        buckets
            .into_iter()
            .zip(p)
            .map(|(row, &mass)| (mass > 0.).then(|| lp.add_constraint(row, Eq, mass)))
            .collect::<Vec<_>>()
    };
    let s1_con = constrain(s1_buckets, &m.spx_t1.probabilities);
    let v1_con = constrain(v1_buckets, &m.vix_t1.probabilities);
    let s2_con = constrain(s2_buckets, &m.spx_t2.probabilities);

    let mut options = SolveOptions::default();
    options.tolerances.feasibility = lp_feas;
    options.tolerances.prune_epsilon = 1e-14;
    let sol = lp
        .solve_with(options)
        .map_err(|e| match e {
            microlp::Error::Infeasible => JointSpxVixMotError::InfeasibleJointMarginals,
            _ => JointSpxVixMotError::Numerical("microlp solver error"),
        })?
        .into_solution()
        .map_err(|_| JointSpxVixMotError::NotConverged)?;
    if sol.status() != SolutionStatus::Optimal {
        return Err(JointSpxVixMotError::NotConverged);
    }

    Ok(GridSolution {
        sol,
        vars,
        s1_con,
        v1_con,
        s2_con,
        mart_con,
        vix_con,
    })
}

pub(super) fn classify_bridge_failure(
    topo: &JointSpxVixTopology,
    m: &JointSpxVixMarginals<f64>,
) -> JointSpxVixMotError {
    let feasibility = (1e-9_f64)
        .max(4.0 * (topo.input_prob_mismatch + topo.input_mean_mismatch + topo.input_vix_mismatch));
    solve_grid(topo, m, feasibility, None)
        .err()
        .unwrap_or(JointSpxVixMotError::NotConverged)
}

/// Solves exact zero-regularization primal/dual joint SPX–VIX MOT LPs via `microlp`
/// over the **full active product grid** $\operatorname{supp}(\mu_1) \times \operatorname{supp}(\mu_V) \times \operatorname{supp}(\mu_2)$,
/// certifying strong duality and pointwise sub-/super-replication on EVERY grid triple $(i, j, k)$.
pub(super) fn certify_lp_on_grid(
    topo: &JointSpxVixTopology,
    m: &JointSpxVixMarginals<f64>,
    payoff: impl Fn(f64, f64, f64) -> f64,
) -> Result<JointSpxVixLpCertification, JointSpxVixMotError> {
    let total = topo.n1 * topo.nv * topo.n2;
    let mut full_payoffs = vec![0.0; total];
    for i in 0..topo.n1 {
        let s1 = m.spx_t1.support[i];
        for j in 0..topo.nv {
            let v = m.vix_t1.support[j];
            let base = (i * topo.nv + j) * topo.n2;
            for k in 0..topo.n2 {
                let g = payoff(s1, v, m.spx_t2.support[k]);
                if !g.is_finite() {
                    return Err(JointSpxVixMotError::NonFinite);
                }
                full_payoffs[base + k] = g;
            }
        }
    }
    let mut range = PayoffRange::new();
    for &i in &topo.active_i {
        for &j in &topo.active_j {
            let base = (i * topo.nv + j) * topo.n2;
            for &k in &topo.active_k {
                range.add(full_payoffs[base + k]);
            }
        }
    }
    let c_scale = range.lp_scale();
    let cash = range.cash();
    let lp_feas = (1e-10_f64)
        .max(4.0 * (topo.input_prob_mismatch + topo.input_mean_mismatch + topo.input_vix_mismatch));

    let solve_dir = |sign: f64| -> Result<LpDirectionCert, JointSpxVixMotError> {
        if topo.n1 == 1 && topo.nv == 1 && topo.fixed_terminal_law() {
            let hedge = JointSpxVixDualHedge::terminal(topo, full_payoffs.clone());
            return Ok(LpDirectionCert {
                value: hedge.static_cost(m),
                duality_gap: 0.,
                max_marg_err: topo.input_prob_mismatch,
                max_mart_err: topo.summary.martingale_mean_mismatch,
                max_vix_err: topo.summary.log_contract_mismatch,
                max_viol: 0.,
                hedge,
            });
        }
        let GridSolution {
            sol,
            vars,
            s1_con,
            v1_con,
            s2_con,
            mart_con,
            vix_con,
        } = solve_grid(
            topo,
            m,
            lp_feas,
            Some(&|idx| sign * (full_payoffs[idx] - cash) / c_scale),
        )?;

        // Extract primal coupling and check primal constraints.
        let mut sum1 = vec![0.0; topo.n1];
        let mut sumv = vec![0.0; topo.nv];
        let mut sum2 = vec![0.0; topo.n2];
        let mut primal_terms = Vec::new();
        let mut max_mart = 0.0_f64;
        let mut max_vix = 0.0_f64;
        for &i in &topo.active_i {
            let fi = m.forward_spx_t1(i);
            for &j in &topo.active_j {
                let base = (i * topo.nv + j) * topo.n2;
                let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
                let mut cm = 0.0;
                let mut cv = ScaledJetCoeff::ZERO;
                for &k in &topo.active_k {
                    let w = sol[vars[base + k].unwrap()].max(0.0);
                    if !w.is_finite() {
                        return Err(JointSpxVixMotError::NonFinite);
                    }
                    sum1[i] += w;
                    sumv[j] += w;
                    sum2[k] += w;
                    if w > 0. {
                        primal_terms.push((
                            ScaledJetCoeff::from_f64(1.),
                            [w, full_payoffs[base + k] - cash],
                        ));
                    }
                    let s2 = m.spx_t2.support[k];
                    cm += w * (s2 - fi);
                    cv = cv + super::dispersion_gap(s2, fi, m.tau, v2) * w;
                }
                max_mart = max_mart.max(cm.abs());
                max_vix = max_vix.max(cv.to_f64().abs());
            }
        }
        let max_marg = sum1
            .iter()
            .zip(&m.spx_t1.probabilities)
            .chain(sumv.iter().zip(&m.vix_t1.probabilities))
            .chain(sum2.iter().zip(&m.spx_t2.probabilities))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        // Extract dual potentials and convert from Bregman basis back to exact physical (Delta_S, Delta_V).
        let get_dual =
            |c: microlp::Constraint, label: &'static str| -> Result<f64, JointSpxVixMotError> {
                sol.dual(c)
                    .filter(|v| v.is_finite())
                    .map(|d| d * sign * c_scale)
                    .ok_or(JointSpxVixMotError::Numerical(label))
            };
        let mut static_spx_t1 = vec![0.0; topo.n1];
        for (i, c_opt) in s1_con.iter().enumerate() {
            if let Some(c) = *c_opt {
                static_spx_t1[i] = get_dual(c, "non-finite LP SPX(T1) dual")? + cash;
            }
        }
        let mut static_vix_t1 = vec![0.0; topo.nv];
        for (j, c_opt) in v1_con.iter().enumerate() {
            if let Some(c) = *c_opt {
                static_vix_t1[j] = get_dual(c, "non-finite LP VIX(T1) dual")?;
            }
        }
        let mut static_spx_t2 = vec![0.0; topo.n2];
        for (k, c_opt) in s2_con.iter().enumerate() {
            if let Some(c) = *c_opt {
                static_spx_t2[k] = get_dual(c, "non-finite LP SPX(T2) dual")?;
            }
        }
        let mut dynamic_spx_delta = vec![0.0; topo.n1 * topo.nv];
        let mut dynamic_var_hedge = vec![0.0; topo.n1 * topo.nv];
        for &i in &topo.active_i {
            let fi = m.forward_spx_t1(i);
            for &j in &topo.active_j {
                let cid = i * topo.nv + j;
                let hat_ds = match mart_con[cid] {
                    Some((c, scale)) => get_dual(c, "non-finite LP martingale dual")? / scale,
                    None => 0.0,
                };
                let hat_dv = match vix_con[cid] {
                    Some((c, scale)) => get_dual(c, "non-finite LP dispersion dual")? / scale,
                    None => 0.0,
                };
                dynamic_spx_delta[cid] = hat_ds + (2.0 / (m.tau * fi)) * hat_dv;
                dynamic_var_hedge[cid] = hat_dv;
            }
        }

        // Extend zero-probability potentials via zero-cost nodal domination envelopes across 0..n1 x 0..nv x 0..n2.
        let is_sub = sign > 0.0;
        let init_env = if is_sub {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        let combine = |acc: f64, val: f64| if is_sub { acc.min(val) } else { acc.max(val) };
        let two_over_tau = 2.0 / m.tau;

        for (k, s2_u) in static_spx_t2.iter_mut().enumerate() {
            if m.spx_t2.probabilities[k] > 0.0 {
                continue;
            }
            let s2 = m.spx_t2.support[k];
            let mut bound = init_env;
            for &i in &topo.active_i {
                let fi = m.forward_spx_t1(i);
                let (ds, lc) = (s2 - fi, -two_over_tau * log_ratio(s2, fi));
                for &j in &topo.active_j {
                    let cid = i * topo.nv + j;
                    let v2 = m.vix_t1.support[j] * m.vix_t1.support[j];
                    let base_h = static_spx_t1[i]
                        + static_vix_t1[j]
                        + dynamic_spx_delta[cid] * ds
                        + dynamic_var_hedge[cid] * (lc - v2);
                    bound = combine(bound, full_payoffs[cid * topo.n2 + k] - base_h);
                }
            }
            *s2_u = bound;
        }
        for (j, v_u) in static_vix_t1.iter_mut().enumerate() {
            if m.vix_t1.probabilities[j] > 0.0 {
                continue;
            }
            let mut bound = init_env;
            for &i in &topo.active_i {
                let base = (i * topo.nv + j) * topo.n2;
                for (k, &u2k) in static_spx_t2.iter().enumerate() {
                    bound = combine(bound, full_payoffs[base + k] - static_spx_t1[i] - u2k);
                }
            }
            *v_u = bound;
        }
        for (i, s1_u) in static_spx_t1.iter_mut().enumerate() {
            if m.spx_t1.probabilities[i] > 0.0 {
                continue;
            }
            let mut bound = init_env;
            for (j, &uvj) in static_vix_t1.iter().enumerate() {
                let base = (i * topo.nv + j) * topo.n2;
                for (k, &u2k) in static_spx_t2.iter().enumerate() {
                    bound = combine(bound, full_payoffs[base + k] - uvj - u2k);
                }
            }
            *s1_u = bound;
        }

        let mut hedge = JointSpxVixDualHedge {
            static_spx_t1,
            static_vix_t1,
            static_spx_t2,
            dynamic_spx_delta,
            dynamic_var_hedge,
            n_spx_t1: topo.n1,
            n_vix_t1: topo.nv,
            n_spx_t2: topo.n2,
        };
        let dual_val = hedge.static_cost(m);
        // Audit the public physical delta, including every zero-mass
        // triple. Its last rounding can spoil a tight inequality when
        // the delta and the log hedge nearly cancel. The adjacent delta
        // has the same cost. Accept only if the entire cell improves.
        let mut max_viol = 0.0_f64;
        for i in 0..topo.n1 {
            for j in 0..topo.nv {
                let cell = i * topo.nv + j;
                let violation = |h: &JointSpxVixDualHedge<f64>| {
                    let mut worst = 0.0_f64;
                    for k in 0..topo.n2 {
                        let hv = h.evaluate_triple(m, i, j, k);
                        if !hv.is_finite() {
                            return f64::INFINITY;
                        }
                        let g = full_payoffs[cell * topo.n2 + k];
                        worst = worst.max(sign * (hv - g));
                    }
                    worst
                };
                let delta = hedge.dynamic_spx_delta[cell];
                let mut worst = violation(&hedge);
                if worst > range.tolerance(10. * lp_feas) && delta.is_finite() {
                    let mut best = delta;
                    for candidate in [delta.next_down(), delta.next_up()] {
                        hedge.dynamic_spx_delta[cell] = candidate;
                        let next = violation(&hedge);
                        if next < worst {
                            best = candidate;
                            worst = next;
                        }
                    }
                    hedge.dynamic_spx_delta[cell] = best;
                }
                max_viol = max_viol.max(worst);
            }
        }
        if !max_viol.is_finite() {
            return Err(JointSpxVixMotError::Numerical("non-finite LP hedge"));
        }
        let primal_val = ql_ad::sum_products(&primal_terms) + cash;
        Ok(LpDirectionCert {
            value: primal_val,
            duality_gap: (primal_val - dual_val).abs(),
            max_marg_err: max_marg,
            max_mart_err: max_mart,
            max_vix_err: max_vix,
            max_viol,
            hedge,
        })
    };

    let low = solve_dir(1.0)?;
    let up = solve_dir(-1.0)?;
    for plan in [&low, &up] {
        let limit = 10. * lp_feas;
        if !plan.value.is_finite()
            || !plan.duality_gap.is_finite()
            || plan.duality_gap > range.tolerance(limit)
            || plan.max_viol > range.tolerance(limit)
            || plan.max_marg_err > limit
            || plan.max_mart_err / topo.x_scale > limit
            || plan.max_vix_err / topo.v_var_scale > limit
        {
            return Err(JointSpxVixMotError::Numerical(
                "LP certificate outside tolerance",
            ));
        }
    }
    if low.value - up.value > range.tolerance(10. * lp_feas) {
        return Err(JointSpxVixMotError::Numerical("inverted LP bounds"));
    }
    let lower_vanilla_portfolios = low.hedge.checked_vanilla_portfolios(m, low.value)?;
    let upper_vanilla_portfolios = up.hedge.checked_vanilla_portfolios(m, up.value)?;
    Ok(JointSpxVixLpCertification {
        exact_lower_bound: low.value,
        exact_upper_bound: up.value,
        lower_duality_gap: low.duality_gap,
        upper_duality_gap: up.duality_gap,
        max_marginal_error: low.max_marg_err.max(up.max_marg_err),
        max_spx_martingale_error: low.max_mart_err.max(up.max_mart_err),
        max_vix_dispersion_error: low.max_vix_err.max(up.max_vix_err),
        max_sub_replication_violation: low.max_viol,
        max_super_replication_violation: up.max_viol,
        lower_hedge: low.hedge,
        upper_hedge: up.hedge,
        lower_vanilla_portfolios,
        upper_vanilla_portfolios,
    })
}

/// Standalone exact zero-regularization `microlp` LP solver certifying model-free lower and
/// upper bounds and pointwise sub-/super-replicating semi-static hedges over every grid triple.
pub fn certify_joint_spx_vix_mot_lp<F>(
    marginals: &JointSpxVixMarginals<f64>,
    payoff: F,
) -> Result<JointSpxVixLpCertification, JointSpxVixMotError>
where
    F: Fn(f64, f64, f64) -> f64,
{
    let topo = JointSpxVixTopology::build(marginals)?;
    ql_ad::TapeScope::probe(|| certify_lp_on_grid(&topo, marginals, payoff))
}

// ============================================================================
// Consistent Marginal Discretization & Synthetic Two-Regime Generator Helpers
// ============================================================================

/// Exponentially tilts positive weights `w` on strictly increasing `support` so that
/// $\sum_i p_i = 1$ and $\sum_i p_i x_i = \text{target\_mean}$ to machine precision.
fn exponential_mean_tilt(
    support: &[f64],
    base_weights: &[f64],
    target_mean: f64,
) -> Result<Vec<f64>, JointSpxVixMotError> {
    let n = support.len();
    if n < 2
        || base_weights.len() != n
        || target_mean <= support[0]
        || target_mean >= support[n - 1]
    {
        return Err(JointSpxVixMotError::InvalidInput(
            "mean tilt target must lie strictly inside support",
        ));
    }
    let scale = support[n - 1] - support[0];
    let a: Vec<f64> = support.iter().map(|&x| (x - target_mean) / scale).collect();
    let log_w: Vec<f64> = base_weights.iter().map(|&w| w.max(1e-300).ln()).collect();
    let mut lam = 0.0_f64;
    let mut probs = vec![0.0; n];
    for _ in 0..80 {
        let mut z_max = f64::NEG_INFINITY;
        for i in 0..n {
            let z = log_w[i] + lam * a[i];
            if z > z_max {
                z_max = z;
            }
            probs[i] = z;
        }
        let mut s = 0.0;
        for p in &mut probs {
            *p = (*p - z_max).exp();
            s += *p;
        }
        let mut g = 0.0;
        let mut h = 0.0;
        for i in 0..n {
            probs[i] /= s;
            g += probs[i] * a[i];
        }
        if g.abs() <= 1e-14 {
            return Ok(probs);
        }
        for i in 0..n {
            let d = a[i] - g;
            h += probs[i] * d * d;
        }
        if h <= 1e-30 {
            lam -= g.signum() * 0.5;
        } else {
            lam -= (g / h).clamp(-10.0, 10.0);
        }
    }
    Err(JointSpxVixMotError::NotConverged)
}

/// Validates a parametric [`SpxSmileSpec`] and returns `(expiry, atm_std)`.
fn validate_spx_smile(smile: SpxSmileSpec) -> Result<(f64, f64), JointSpxVixMotError> {
    match smile {
        SpxSmileSpec::FlatVol { expiry, vol } => {
            if !expiry.is_finite() || expiry <= 0.0 || !vol.is_finite() || vol <= 0.0 {
                return Err(JointSpxVixMotError::InvalidInput(
                    "FlatVol smile requires expiry > 0 and vol > 0",
                ));
            }
            Ok((expiry, vol * expiry.sqrt()))
        }
        SpxSmileSpec::Essvi {
            expiry,
            theta,
            rho,
            psi,
        } => {
            if ![expiry, theta, psi]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
                || !rho.is_finite()
                || rho.abs() >= 1.0
            {
                return Err(JointSpxVixMotError::InvalidInput(
                    "Essvi smile requires expiry > 0, theta > 0, psi > 0, |rho| < 1",
                ));
            }
            if !essvi_within_caps(theta, rho, psi) {
                return Err(JointSpxVixMotError::InvalidInput(
                    "Essvi smile violates static butterfly no-arbitrage bounds",
                ));
            }
            Ok((expiry, theta.sqrt()))
        }
    }
}

/// Evaluates exact undiscounted `(call, put, cdf = 1 + C'(K), surv = -C'(K))` at `strike > 0`.
fn smile_call_put_cdf(
    forward: f64,
    smile: SpxSmileSpec,
    strike: f64,
) -> Result<(f64, f64, f64, f64), JointSpxVixMotError> {
    let k = log_ratio(strike, forward);
    let (w, dw) = match smile {
        SpxSmileSpec::FlatVol { expiry, vol } => ((vol * expiry.sqrt()).powi(2), 0.0),
        SpxSmileSpec::Essvi {
            theta, rho, psi, ..
        } => {
            let (w, dw, g) = essvi_density_terms(theta, rho, psi, k);
            if !g.is_finite() || g <= 0.0 {
                return Err(JointSpxVixMotError::InvalidInput(
                    "Essvi smile has non-positive risk-neutral density",
                ));
            }
            (w, dw)
        }
    };
    let s = w.sqrt();
    let d2 = -k / s - 0.5 * s;
    let otm = black76_undiscounted(forward, strike, s, 1., strike >= forward);
    let (call, put) = if strike >= forward {
        (otm, otm + (strike - forward))
    } else {
        (otm + (forward - strike), otm)
    };
    let skew = d2.norm_pdf() * (dw / (2.0 * s));
    let cdf = ((-d2).norm_cdf() + skew).clamp(0.0, 1.0);
    let surv = (d2.norm_cdf() - skew).clamp(0.0, 1.0);
    if !call.is_finite() || !put.is_finite() || cdf <= 0.0 || surv <= 0.0 {
        return Err(JointSpxVixMotError::Numerical(
            "smile tail evaluation underflowed",
        ));
    }
    Ok((call, put, cdf, surv))
}

/// Exact analytical cell-barycenter discretization guaranteeing $\mu^{\mathrm{disc}} \le_{\mathrm{cx}} \mu^{\mathrm{cont}}$
/// and exact mean `forward`.
fn discretize_spx_smile_barycenter(
    forward: f64,
    smile: SpxSmileSpec,
    n_nodes: usize,
    z_max: f64,
) -> Result<DiscreteMarginal<f64>, JointSpxVixMotError> {
    let (_, atm_std) = validate_spx_smile(smile)?;
    let span_lo = -0.5 * atm_std * atm_std - z_max * atm_std;
    let step = (2.0 * z_max * atm_std) / ((n_nodes as f64) - 1.0);
    let mut bs = Vec::with_capacity(n_nodes - 1);
    let mut vals = Vec::with_capacity(n_nodes - 1);
    for m in 1..n_nodes {
        let b = forward * (span_lo + ((m as f64) - 0.5) * step).exp();
        bs.push(b);
        vals.push(smile_call_put_cdf(forward, smile, b)?);
    }
    let (mut support, mut probabilities) =
        (Vec::with_capacity(n_nodes), Vec::with_capacity(n_nodes));
    for m in 0..n_nodes {
        let (prob, x) = if m == 0 {
            (vals[0].2, bs[0] - vals[0].1 / vals[0].2)
        } else if m == n_nodes - 1 {
            (
                vals[n_nodes - 2].3,
                bs[n_nodes - 2] + vals[n_nodes - 2].0 / vals[n_nodes - 2].3,
            )
        } else if bs[m] <= forward {
            let p = vals[m].2 - vals[m - 1].2;
            let put = vals[m].1 - vals[m - 1].1 - (bs[m] - bs[m - 1]) * vals[m - 1].2;
            (p, bs[m] - put / p)
        } else {
            let p = vals[m - 1].3 - vals[m].3;
            let call = vals[m - 1].0 - vals[m].0 - (bs[m] - bs[m - 1]) * vals[m].3;
            (p, bs[m - 1] + call / p)
        };
        if !prob.is_finite() || prob <= 0.0 || !x.is_finite() || x <= 0.0 {
            return Err(JointSpxVixMotError::InvalidInput(
                "smile discretization produced non-positive mass or atom",
            ));
        }
        support.push(x);
        probabilities.push(prob);
    }
    if support.windows(2).any(|w| w[1] <= w[0]) {
        return Err(JointSpxVixMotError::InvalidInput(
            "smile discretization produced non-increasing atoms",
        ));
    }
    // Rounding each barycenter to a spot can lose a material fraction of
    // the width of a tight smile. Restore the mean in centered units.
    let probabilities = exponential_mean_tilt(&support, &probabilities, forward)?;
    Ok(DiscreteMarginal {
        support,
        probabilities,
    })
}

/// Exact continuous call-price chord interpolation on strictly increasing `interior_knots`
/// with exact-mean boundary atoms $K_0, K_{n_2-1}$ satisfying $C_{\mathrm{disc}}(K_0) = F_2 - K_0$,
/// $C_{\mathrm{disc}}(K_{n_2-1}) = 0$, $p_0 = 1 + d_1 > 0$, $p_{n_2-1} = -d_{n_2-1} > 0$.
fn discretize_spx_smile_chord(
    forward: f64,
    smile: SpxSmileSpec,
    interior_knots: &[f64],
) -> Result<DiscreteMarginal<f64>, JointSpxVixMotError> {
    let n_int = interior_knots.len();
    let mut vals = Vec::with_capacity(n_int);
    for &k in interior_knots {
        vals.push(smile_call_put_cdf(forward, smile, k)?);
    }
    let (mut d_int, mut one_plus_d) = (
        Vec::with_capacity(n_int.saturating_sub(1)),
        Vec::with_capacity(n_int.saturating_sub(1)),
    );
    for m in 0..n_int.saturating_sub(1) {
        let dk = interior_knots[m + 1] - interior_knots[m];
        if interior_knots[m + 1] <= forward {
            let opd = (vals[m + 1].1 - vals[m].1) / dk;
            one_plus_d.push(opd);
            d_int.push(opd - 1.0);
        } else {
            let d = (vals[m + 1].0 - vals[m].0) / dk;
            d_int.push(d);
            one_plus_d.push(1.0 + d);
        }
    }
    let (_, p_first, f_first, s_first) = vals[0];
    let (c_last, _, _, s_last) = vals[n_int - 1];
    let p0_min = p_first / interior_knots[0];
    let (one_plus_d1, neg_d_last) = if n_int == 1 {
        if !(p0_min < f_first && s_first > 0.0) {
            return Err(JointSpxVixMotError::InvalidInput(
                "smile violates discrete convexity",
            ));
        }
        (0.5 * (p0_min + f_first), 0.5 * s_first)
    } else {
        let (opd_hi, neg_hi) = (one_plus_d[0], -d_int[n_int - 2]);
        if !(p0_min < opd_hi && neg_hi > 0.0) {
            return Err(JointSpxVixMotError::InvalidInput(
                "smile violates discrete convexity at boundary",
            ));
        }
        let opd1 = if f_first > p0_min && f_first < opd_hi {
            f_first
        } else {
            0.5 * (p0_min + opd_hi)
        };
        let ndl = if s_last > 0.0 && s_last < neg_hi {
            s_last
        } else {
            0.5 * neg_hi
        };
        (opd1, ndl)
    };
    let mut support = Vec::with_capacity(n_int + 2);
    support.push(interior_knots[0] - p_first / one_plus_d1);
    support.extend_from_slice(interior_knots);
    support.push(interior_knots[n_int - 1] + c_last / neg_d_last);
    // Use the rounded endpoint distances in the two boundary spreads.
    let one_plus_d1 = p_first / (support[1] - support[0]);
    let neg_d_last = c_last / (support[n_int + 1] - support[n_int]);

    let mut probabilities = Vec::with_capacity(n_int + 2);
    probabilities.push(one_plus_d1);
    if n_int == 1 {
        probabilities.push(1.0 - one_plus_d1 - neg_d_last);
    } else {
        probabilities.push(one_plus_d[0] - one_plus_d1);
        for m in 1..n_int - 1 {
            probabilities.push(if interior_knots[m + 1] <= forward {
                one_plus_d[m] - one_plus_d[m - 1]
            } else {
                d_int[m] - d_int[m - 1]
            });
        }
        probabilities.push((-d_int[n_int - 2]) - neg_d_last);
    }
    probabilities.push(neg_d_last);

    if support.iter().any(|&x| !x.is_finite() || x <= 0.0)
        || support.windows(2).any(|w| w[1] <= w[0])
        || probabilities.iter().any(|&p| !p.is_finite() || p <= 0.0)
    {
        return Err(JointSpxVixMotError::InvalidInput(
            "chord smile discretization failed convexity or positivity",
        ));
    }
    Ok(DiscreteMarginal {
        support,
        probabilities,
    })
}

// Apply log distances to the original levels. A log/exp round trip can
// erase most of a tight grid when the spot unit is very large or small.
fn log_step(level: f64, step: f64) -> f64 {
    ScaledJetCoeff::from_log_product(level, step).to_f64()
}

/// Log-spaced SPX(T2) grid including each forward knot bit-for-bit.
fn build_enclosing_spx_t2_log_grid(
    fwd1: &[f64],
    left_pad: f64,
    right_pad: f64,
    n_target: usize,
) -> Result<Vec<f64>, JointSpxVixMotError> {
    let n1 = fwd1.len();
    let extra = n_target - n1;
    let (n_left, n_right, n_mid) = match extra {
        0 => (0, 0, 0),
        1 => (1, 0, 0),
        _ => {
            let nl = (extra / 4).max(1);
            let nr = (extra / 4).max(1);
            (nl, nr, extra - nl - nr)
        }
    };
    let mut nodes = Vec::with_capacity(n_target);
    for i in (1..=n_left).rev() {
        nodes.push(log_step(fwd1[0], -left_pad * (i as f64 / n_left as f64)));
    }
    let gaps = n1 - 1;
    for (g, levels) in fwd1.windows(2).enumerate() {
        nodes.push(levels[0]);
        let count = n_mid / gaps + usize::from(g < n_mid % gaps);
        let step = log_ratio(levels[1], levels[0]) / (count + 1) as f64;
        for i in 1..=count {
            nodes.push(log_step(levels[0], step * i as f64));
        }
    }
    let last = fwd1[n1 - 1];
    nodes.push(last);
    for i in 1..=n_right {
        nodes.push(log_step(last, right_pad * (i as f64 / n_right as f64)));
    }
    if nodes.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(JointSpxVixMotError::NonFinite);
    }
    if nodes.windows(2).any(|p| p[0] >= p[1]) {
        return Err(JointSpxVixMotError::Numerical("SPX log knots coincide"));
    }
    Ok(nodes)
}

/// Builds a guaranteed jointly feasible, realistic skewed discrete $(\mu_1, \mu_V, \mu_2)$ triple
/// from a two-/multi-regime stochastic-volatility generator, returning `(marginals, generator_coupling)`.
///
/// Each conditional transition $w_{ijk}^0$ is tilted onto the SPX($T_2$) grid to satisfy exact
/// discrete conditional SPX martingale and exact conditional CBOE VIX log-contract dispersion
/// ($< 10^{-13}$), guaranteeing $\pi^{\mathrm{gen}} \in \mathcal{M}_{\mathrm{VIX}}(\mu_1, \mu_V, \mu_2)$
/// with machine-precision no-arbitrage identities.
pub fn build_two_regime_spx_vix_marginals(
    spec: &TwoRegimeSpxVixSpec,
) -> Result<(JointSpxVixMarginals<f64>, Vec<f64>), JointSpxVixMotError> {
    if !spec.forward_t1.is_finite()
        || spec.forward_t1 <= 0.0
        || !spec.t1.is_finite()
        || spec.t1 <= 0.0
        || !spec.tau.is_finite()
        || spec.tau <= 0.0
        || !spec.carry_factor.is_finite()
        || spec.carry_factor <= 0.0
        || !spec.spx_t1_vol.is_finite()
        || spec.spx_t1_vol <= 0.0
        || !spec.spot_vol_leverage.is_finite()
        || !spec.spx_t2_z_max.is_finite()
        || spec.spx_t2_z_max <= 1.5
        || spec.n_spx_t1 < 3
        || spec.n_spx_t2.saturating_sub(spec.n_spx_t1) < 2
        || spec.vix_levels.len() < 2
    {
        return Err(JointSpxVixMotError::InvalidInput(
            "invalid TwoRegimeSpxVixSpec parameters",
        ));
    }
    if spec.vix_levels.iter().any(|&v| !v.is_finite() || v <= 0.0)
        || spec.vix_levels.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(JointSpxVixMotError::InvalidInput(
            "vix_levels must be finite, strictly positive, and strictly increasing",
        ));
    }

    let (n1, nv, n2) = (spec.n_spx_t1, spec.vix_levels.len(), spec.n_spx_t2);
    checked_grid_triples(n1, nv, n2)?;

    // 1. Build mean-exact SPX(T1) marginal via probabilists' Gauss-Hermite nodes.
    let gh = probabilist_gauss_hermite(n1)
        .map_err(|_| JointSpxVixMotError::Numerical("Gauss-Hermite quadrature failed"))?;
    let s1_std = spec.spx_t1_vol * spec.t1.sqrt();
    let s1_support: Vec<f64> = gh
        .nodes()
        .iter()
        .map(|&z| spec.forward_t1 * (-0.5 * s1_std * s1_std + s1_std * z).exp())
        .collect();
    let p_t1 = exponential_mean_tilt(&s1_support, gh.weights(), spec.forward_t1)?;

    // 2. Build SPX(T2) log-grid enclosing all fwd1 atoms plus high-VIX tails so V_min(i) == 0 and V_max(i) > v_max.
    let fwd1: Vec<f64> = s1_support.iter().map(|&s| s * spec.carry_factor).collect();
    let v_max = *spec.vix_levels.last().unwrap();
    let tail_pad =
        (spec.spx_t2_z_max * v_max * spec.tau.sqrt()).max(0.65 * v_max * v_max * spec.tau + 0.5);
    let s2_support = build_enclosing_spx_t2_log_grid(&fwd1, tail_pad, tail_pad, n2)?;

    // 3. Build regime probabilities P(V = v_j | S_1 = s_1^{(i)}) with leverage correlation,
    //    and solve exact conditional martingale + CBOE dispersion transitions w_{ijk}^0.
    let v_span = v_max - spec.vix_levels[0];
    let mut coupling = vec![0.0; n1 * nv * n2];
    let mut q_vix = vec![0.0; nv];
    let mut r_t2 = vec![0.0; n2];

    for i in 0..n1 {
        let fi = fwd1[i];
        let z_spot = log_ratio(s1_support[i], spec.forward_t1) / s1_std.max(1e-6);
        let mut cond_v = vec![0.0; nv];
        let mut max_lv = f64::NEG_INFINITY;
        for j in 0..nv {
            let z_v = (spec.vix_levels[j] - spec.vix_levels[0]) / v_span - 0.5;
            let lv = spec.spot_vol_leverage * z_spot * z_v;
            cond_v[j] = lv;
            if lv > max_lv {
                max_lv = lv;
            }
        }
        let mut sum_cv = 0.0;
        for x in &mut cond_v {
            *x = (*x - max_lv).exp();
            sum_cv += *x;
        }
        for x in &mut cond_v {
            *x /= sum_cv;
        }

        let scale_s = s2_support
            .iter()
            .map(|&s2| (s2 - fi).abs())
            .fold(0.0_f64, f64::max);
        if !scale_s.is_finite() || scale_s == 0. {
            return Err(JointSpxVixMotError::Numerical(
                "degenerate SPX transition grid",
            ));
        }
        let a0: Vec<f64> = s2_support.iter().map(|&s2| (s2 - fi) / scale_s).collect();

        for j in 0..nv {
            let vj = spec.vix_levels[j];
            let v2 = vj * vj;
            let var_tau = v2 * spec.tau;
            let scale_v = s2_support
                .iter()
                .map(|&s2| (bregman_log_contract(s2, fi, spec.tau) - v2).abs())
                .fold(0.0_f64, f64::max);
            if !scale_v.is_finite() || scale_v == 0. || !var_tau.is_finite() || var_tau == 0. {
                return Err(JointSpxVixMotError::Numerical(
                    "unrepresentable transition variance",
                ));
            }
            let a1: Vec<f64> = s2_support
                .iter()
                .map(|&s2| (bregman_log_contract(s2, fi, spec.tau) - v2) / scale_v)
                .collect();
            let mut eta: Vec<f64> = s2_support
                .iter()
                .map(|&s2| {
                    let lr = log_ratio(s2, fi);
                    let z = lr + 0.5 * var_tau;
                    -0.5 * z * z / var_tau - lr
                })
                .collect();
            let max_eta = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for e in &mut eta {
                if *e < max_eta - 400.0 {
                    *e = max_eta - 400.0;
                }
            }
            let sol = solve_cell_newton_f64(&eta, &a0, &a1, [0.0, 0.0])?;
            let cell_mass = p_t1[i] * cond_v[j];
            q_vix[j] += cell_mass;
            let base = (i * nv + j) * n2;
            for k in 0..n2 {
                let w = cell_mass * sol.weights[k];
                coupling[base + k] = w;
                r_t2[k] += w;
            }
        }
    }

    let marginals = JointSpxVixMarginals {
        spx_t1: DiscreteMarginal {
            support: s1_support,
            probabilities: p_t1,
        },
        vix_t1: DiscreteMarginal {
            support: spec.vix_levels.clone(),
            probabilities: q_vix,
        },
        spx_t2: DiscreteMarginal {
            support: s2_support,
            probabilities: r_t2,
        },
        tau: spec.tau,
        carry_factor: spec.carry_factor,
    };
    validate_joint_spx_vix_marginals(&marginals)?;
    Ok((marginals, coupling))
}

/// Discretizes parametric SPX($T_1$) and SPX($T_2$) smiles (`FlatVol` or `Essvi`) together with a
/// lognormal VIX($T_1$) vol-of-vol smile into a mean-exact, log-contract-exact discrete
/// [`JointSpxVixMarginals`] triple ready for Schrödinger bridge calibration or MOT bounds.
/// The two SPX expiries must differ by the VIX horizon `tau` in years, up to rounding.
#[allow(clippy::too_many_arguments)]
pub fn discretize_parametric_spx_vix_marginals(
    forward_t1: f64,
    carry_factor: f64,
    tau: f64,
    spx_t1_smile: SpxSmileSpec,
    spx_t2_smile: SpxSmileSpec,
    vix_vol_of_vol: f64,
    n_spx_t1: usize,
    n_vix_t1: usize,
    n_spx_t2: usize,
    z_max: f64,
) -> Result<JointSpxVixMarginals<f64>, JointSpxVixMotError> {
    if !forward_t1.is_finite()
        || forward_t1 <= 0.0
        || !carry_factor.is_finite()
        || carry_factor <= 0.0
        || !tau.is_finite()
        || tau <= 0.0
        || !vix_vol_of_vol.is_finite()
        || vix_vol_of_vol <= 0.0
        || n_spx_t1 < 3
        || n_vix_t1 < 2
        || n_spx_t2 < 3
        || !z_max.is_finite()
        || z_max <= 1.0
    {
        return Err(JointSpxVixMotError::InvalidInput(
            "invalid parametric SPX-VIX discretization parameters",
        ));
    }
    checked_grid_triples(n_spx_t1, n_vix_t1, n_spx_t2)?;
    let (t1_expiry, _) = validate_spx_smile(spx_t1_smile)?;
    let (t2_expiry, s2_std) = validate_spx_smile(spx_t2_smile)?;
    if t2_expiry <= t1_expiry
        || ((t2_expiry - t1_expiry) - tau).abs() > 4. * f64::EPSILON * t2_expiry
    {
        return Err(JointSpxVixMotError::InvalidInput(
            "SPX smile expiries must span the positive VIX horizon tau",
        ));
    }

    let spx_t1 = discretize_spx_smile_barycenter(forward_t1, spx_t1_smile, n_spx_t1, z_max)?;
    let forward_t2 = forward_t1 * carry_factor;
    let fwd1: Vec<f64> = spx_t1.support.iter().map(|&s| s * carry_factor).collect();

    // Interior SPX(T2) knots K_1..K_{n2-2} include all fwd1 atoms when n_spx_t2 >= n_spx_t1 + 2.
    let n_int = n_spx_t2 - 2;
    let span_lo = -0.5 * s2_std * s2_std - z_max * s2_std;
    let span_hi = -0.5 * s2_std * s2_std + z_max * s2_std;
    let lo = log_ratio(fwd1[0], forward_t2);
    let hi = log_ratio(fwd1[n_spx_t1 - 1], forward_t2);
    let interior_knots: Vec<f64> = if n_spx_t2 >= n_spx_t1 + 2 {
        build_enclosing_spx_t2_log_grid(
            &fwd1,
            (lo - span_lo).max(0.5 * s2_std),
            (span_hi - hi).max(0.5 * s2_std),
            n_int,
        )?
    } else if n_int == 1 {
        vec![forward_t2]
    } else {
        let (ln_lo, ln_hi) = (span_lo.min(lo), span_hi.max(hi));
        let step = (ln_hi - ln_lo) / ((n_int - 1) as f64);
        (0..n_int)
            .map(|m| log_step(forward_t2, ln_lo + (m as f64) * step))
            .collect()
    };
    let spx_t2 = discretize_spx_smile_chord(forward_t2, spx_t2_smile, &interior_knots)?;

    // Compute exact discrete implied forward log-contract variance from discretized SPX slices.
    let target_v2 = super::forward_log_variance(&spx_t1, &spx_t2, carry_factor, tau);
    if !target_v2.is_finite() || target_v2 <= 0.0 {
        return Err(JointSpxVixMotError::ConvexOrderViolation);
    }

    // Discretize lognormal VIX(T1) via Gauss-Hermite nodes and scale so E[V^2] == target_v2 identically.
    let gh = probabilist_gauss_hermite(n_vix_t1)
        .map_err(|_| JointSpxVixMotError::Numerical("Gauss-Hermite quadrature failed"))?;
    let sig_v = vix_vol_of_vol * t1_expiry.sqrt();
    let mut v_raw: Vec<f64> = gh.nodes().iter().map(|&z| (sig_v * z).exp()).collect();
    let raw_v2: f64 = v_raw
        .iter()
        .zip(gh.weights())
        .map(|(&v, &w)| w * v * v)
        .sum();
    let scale = (target_v2 / raw_v2).sqrt();
    for v in &mut v_raw {
        *v *= scale;
    }

    let marginals = JointSpxVixMarginals {
        spx_t1,
        vix_t1: DiscreteMarginal {
            support: v_raw,
            probabilities: gh.weights().to_vec(),
        },
        spx_t2,
        tau,
        carry_factor,
    };
    validate_joint_spx_vix_marginals(&marginals)?;
    Ok(marginals)
}
