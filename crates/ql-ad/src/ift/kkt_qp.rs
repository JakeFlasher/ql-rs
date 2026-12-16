//! First- and second-order active-set KKT implicit differentiation for strictly
//! convex equality- and box-constrained quadratic programs (`Dual`, `Dual2`, `TapeVar`).
use crate::{Real, TapeScope};
use nalgebra::{DMatrix, DVector};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KktQpIftError {
    InvalidDimension,
    NonFiniteInput,
    AsymmetricHessian,
    InfeasibleBounds,
    ConvergenceFailed,
    DegenerateActiveSet,
    SingularReducedKkt,
}

impl fmt::Display for KktQpIftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension => f.write_str("invalid QP matrix or vector dimensions"),
            Self::NonFiniteInput => f.write_str("non-finite QP parameter or AD lane"),
            Self::AsymmetricHessian => f.write_str("QP Hessian is not symmetric"),
            Self::InfeasibleBounds => f.write_str("QP box or equality constraints are infeasible"),
            Self::ConvergenceFailed => f.write_str("primal QP solver failed to converge"),
            Self::DegenerateActiveSet => {
                f.write_str("active-set kink violates strict complementarity")
            }
            Self::SingularReducedKkt => {
                f.write_str("reduced KKT matrix is singular or not strictly convex on ker(E_F)")
            }
        }
    }
}
impl std::error::Error for KktQpIftError {}

/// Strictly convex box- and equality-constrained quadratic program:
/// $\min_\theta \frac{1}{2}\theta^\top H \theta + c^\top \theta$
/// subject to $E \theta = d$ and $\ell_i \le \theta_i \le u_i$.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxEqualityQpSpec<T: Real = f64> {
    pub hessian: Vec<Vec<T>>,
    pub linear: Vec<T>,
    pub eq_mat: Vec<Vec<T>>,
    pub eq_rhs: Vec<T>,
    pub lower: Vec<Option<T>>,
    pub upper: Vec<Option<T>>,
}

/// Primal-dual solution and active-face diagnostics lifted into `<T: Real>`.
///
/// Sign convention for `box_multipliers`: stationarity reads
/// $H\theta^* + c + E^\top \nu^* + \mu_{\mathrm{box}}^* = 0$, so
/// $\mu_{\mathrm{box}, i}^* < 0$ on active lower bounds ($\theta_i^* = \ell_i$),
/// $\mu_{\mathrm{box}, i}^* > 0$ on active upper bounds ($\theta_i^* = u_i$),
/// and $\mu_{\mathrm{box}, i}^* = 0$ on free coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxEqualityQpReport<T: Real = f64> {
    pub solution: Vec<T>,
    pub eq_multipliers: Vec<T>,
    pub box_multipliers: Vec<T>,
    pub objective: T,
    pub active_lower: Vec<bool>,
    pub active_upper: Vec<bool>,
    pub kkt_max_error: f64,
}

struct PrimalQp<'a> {
    h: &'a [Vec<f64>],
    c: &'a [f64],
    e: &'a [Vec<f64>],
    d: &'a [f64],
    lo_list: &'a [(usize, f64)],
    hi_list: &'a [(usize, f64)],
    max_h: f64,
    e_max: f64,
}

struct IpmStep {
    d_th: Vec<f64>,
    d_nu: Vec<f64>,
    d_sl: Vec<f64>,
    d_su: Vec<f64>,
    d_zl: Vec<f64>,
    d_zu: Vec<f64>,
}

struct IpmSolution {
    s_l: Vec<f64>,
    s_u: Vec<f64>,
    z_l: Vec<f64>,
    z_u: Vec<f64>,
    s_x: f64,
    s_z: f64,
}

fn solve_primal_ipm(qp: &PrimalQp<'_>) -> Result<IpmSolution, KktQpIftError> {
    let n = qp.c.len();
    let m = qp.d.len();
    let nl = qp.lo_list.len();
    let nu = qp.hi_list.len();
    let q_tot = nl + nu;

    let mut lo_map = vec![None; n];
    let mut hi_map = vec![None; n];
    for (idx, &(i, val)) in qp.lo_list.iter().enumerate() {
        lo_map[i] = Some((idx, val));
    }
    for (idx, &(i, val)) in qp.hi_list.iter().enumerate() {
        hi_map[i] = Some((idx, val));
    }

    let l_max = qp
        .lo_list
        .iter()
        .map(|&(_, l)| l.abs())
        .fold(0.0_f64, f64::max);
    let u_max = qp
        .hi_list
        .iter()
        .map(|&(_, u)| u.abs())
        .fold(0.0_f64, f64::max);
    let c_max = qp.c.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let d_max = qp.d.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

    // Intrinsic primal length scale prevents s_x from collapsing to s_l on problems
    // whose active optimum sits at theta* = 0 with zero bounds (e.g. theta >= 0).
    let x_ref = if l_max > 0.0 || u_max > 0.0 {
        l_max.max(u_max)
    } else if m > 0 && d_max > 0.0 && qp.e_max > 0.0 {
        d_max / qp.e_max
    } else if c_max > 0.0 && qp.max_h > 0.0 {
        c_max / qp.max_h
    } else {
        1.0
    }
    .max(f64::MIN_POSITIVE);

    let mut theta = vec![0.0_f64; n];
    for i in 0..n {
        theta[i] = match (lo_map[i], hi_map[i]) {
            (Some((_, l)), Some((_, u))) => 0.5 * (l + u),
            (Some((_, l)), None) => l + l.abs().max(x_ref),
            (None, Some((_, u))) => u - u.abs().max(x_ref),
            (None, None) => 0.0,
        };
    }
    let mut s_l: Vec<f64> = qp
        .lo_list
        .iter()
        .map(|&(i, l)| match hi_map[i] {
            Some((_, u)) => 0.5 * (u - l),
            None => l.abs().max(x_ref),
        })
        .collect();
    let mut s_u: Vec<f64> = qp
        .hi_list
        .iter()
        .map(|&(i, u)| match lo_map[i] {
            Some((_, l)) => 0.5 * (u - l),
            None => u.abs().max(x_ref),
        })
        .collect();

    let s_x0 = theta
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(l_max)
        .max(u_max)
        .max(s_l.iter().copied().fold(0.0_f64, f64::max))
        .max(s_u.iter().copied().fold(0.0_f64, f64::max))
        .max(x_ref)
        .max(f64::MIN_POSITIVE);
    let init_z = (qp.max_h * s_x0).max(c_max).max(f64::MIN_POSITIVE);
    let mut nu_eq = vec![0.0_f64; m];
    let mut z_l = vec![init_z; nl];
    let mut z_u = vec![init_z; nu];

    let mut s_x = s_x0;
    let mut s_z = init_z;
    let mut s_e = (qp.e_max * s_x0).max(d_max).max(f64::MIN_POSITIVE);
    let mut converged = false;

    for _ in 0..120 {
        let mut r_d = vec![0.0_f64; n];
        for i in 0..n {
            let mut acc = qp.c[i];
            for j in 0..n {
                acc += qp.h[i][j] * theta[j];
            }
            for r in 0..m {
                acc += qp.e[r][i] * nu_eq[r];
            }
            if let Some((a, _)) = lo_map[i] {
                acc -= z_l[a];
            }
            if let Some((b, _)) = hi_map[i] {
                acc += z_u[b];
            }
            r_d[i] = acc;
        }
        let mut r_e = vec![0.0_f64; m];
        for r in 0..m {
            let mut acc = -qp.d[r];
            for j in 0..n {
                acc += qp.e[r][j] * theta[j];
            }
            r_e[r] = acc;
        }
        let r_sl: Vec<f64> = qp
            .lo_list
            .iter()
            .enumerate()
            .map(|(a, &(i, l))| theta[i] - l - s_l[a])
            .collect();
        let r_su: Vec<f64> = qp
            .hi_list
            .iter()
            .enumerate()
            .map(|(b, &(i, u))| u - theta[i] - s_u[b])
            .collect();

        let theta_max = theta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let sl_max = s_l.iter().copied().fold(0.0_f64, f64::max);
        let su_max = s_u.iter().copied().fold(0.0_f64, f64::max);
        let zl_max = z_l.iter().copied().fold(0.0_f64, f64::max);
        let zu_max = z_u.iter().copied().fold(0.0_f64, f64::max);

        s_x = theta_max
            .max(l_max)
            .max(u_max)
            .max(sl_max)
            .max(su_max)
            .max(x_ref)
            .max(f64::MIN_POSITIVE);
        s_z = (qp.max_h * s_x)
            .max(c_max)
            .max(zl_max)
            .max(zu_max)
            .max(f64::MIN_POSITIVE);
        s_e = (qp.e_max * s_x).max(d_max).max(f64::MIN_POSITIVE);

        let gap_hat_sum: f64 = s_l
            .iter()
            .zip(&z_l)
            .map(|(&s, &z)| (s / s_x) * (z / s_z))
            .sum::<f64>()
            + s_u
                .iter()
                .zip(&z_u)
                .map(|(&s, &z)| (s / s_x) * (z / s_z))
                .sum::<f64>();
        let mu_hat = gap_hat_sum / (q_tot as f64);
        let rd_inf = r_d.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let re_inf = r_e.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let rs_inf = r_sl
            .iter()
            .chain(&r_su)
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        if !mu_hat.is_finite() || !rd_inf.is_finite() || !re_inf.is_finite() || !rs_inf.is_finite()
        {
            break;
        }
        if (rd_inf / s_z) <= 1e-12
            && (re_inf / s_e) <= 1e-12
            && (rs_inf / s_x) <= 1e-12
            && mu_hat <= 1e-13
        {
            converged = true;
            break;
        }

        let mu_factor = mu_hat.clamp(1e-3, 1.0);
        let ratio_zx = (s_z / s_x).clamp(1e-290, 1e290);
        let reg_h = 1e-14 * ratio_zx * mu_factor;
        // Equilibrate the equality block so all blocks share units [Z]/[X];
        // the unscaled equality diagonal equals -1e-14 * e_max^2 * (s_x / s_z) * mu_factor.
        let alpha_e = if m > 0 {
            (ratio_zx / qp.e_max).clamp(1e-290, 1e290)
        } else {
            1.0
        };
        if !reg_h.is_finite() || !alpha_e.is_finite() || alpha_e <= 0.0 {
            break;
        }

        let mut kkt = DMatrix::<f64>::zeros(n + m, n + m);
        for i in 0..n {
            for j in 0..n {
                kkt[(i, j)] = qp.h[i][j];
            }
            let mut d_ip = reg_h;
            if let Some((a, _)) = lo_map[i] {
                d_ip += z_l[a] / s_l[a];
            }
            if let Some((b, _)) = hi_map[i] {
                d_ip += z_u[b] / s_u[b];
            }
            kkt[(i, i)] += d_ip;
        }
        for r in 0..m {
            for j in 0..n {
                let scaled_e = alpha_e * qp.e[r][j];
                kkt[(n + r, j)] = scaled_e;
                kkt[(j, n + r)] = scaled_e;
            }
            kkt[(n + r, n + r)] = -reg_h;
        }
        let lu = kkt.lu();

        let solve_step = |tau_l: &[f64], tau_u: &[f64]| -> Option<IpmStep> {
            let mut rhs = DVector::<f64>::zeros(n + m);
            for i in 0..n {
                let mut v = -r_d[i];
                if let Some((a, _)) = lo_map[i] {
                    v += tau_l[a] - (z_l[a] / s_l[a]) * r_sl[a];
                }
                if let Some((b, _)) = hi_map[i] {
                    v -= tau_u[b] - (z_u[b] / s_u[b]) * r_su[b];
                }
                rhs[i] = v;
            }
            for r in 0..m {
                rhs[n + r] = -alpha_e * r_e[r];
            }
            let sol = lu.solve(&rhs)?;
            if sol.iter().any(|v| !v.is_finite()) {
                return None;
            }
            let d_th: Vec<f64> = (0..n).map(|i| sol[i]).collect();
            let d_nu: Vec<f64> = (0..m).map(|r| alpha_e * sol[n + r]).collect();
            let d_sl: Vec<f64> = (0..nl).map(|a| d_th[qp.lo_list[a].0] + r_sl[a]).collect();
            let d_su: Vec<f64> = (0..nu).map(|b| -d_th[qp.hi_list[b].0] + r_su[b]).collect();
            let d_zl: Vec<f64> = (0..nl)
                .map(|a| tau_l[a] - (z_l[a] / s_l[a]) * d_sl[a])
                .collect();
            let d_zu: Vec<f64> = (0..nu)
                .map(|b| tau_u[b] - (z_u[b] / s_u[b]) * d_su[b])
                .collect();
            if d_nu
                .iter()
                .chain(&d_sl)
                .chain(&d_su)
                .chain(&d_zl)
                .chain(&d_zu)
                .any(|v| !v.is_finite())
            {
                return None;
            }
            Some(IpmStep {
                d_th,
                d_nu,
                d_sl,
                d_su,
                d_zl,
                d_zu,
            })
        };

        let max_alpha = |vals: &[f64], dvals: &[f64]| -> f64 {
            let mut a = 1.0_f64;
            for (&v, &dv) in vals.iter().zip(dvals) {
                if dv < 0.0 {
                    a = a.min(-v / dv);
                }
            }
            a
        };

        let tau_l_aff: Vec<f64> = (0..nl).map(|a| -z_l[a]).collect();
        let tau_u_aff: Vec<f64> = (0..nu).map(|b| -z_u[b]).collect();
        let Some(aff) = solve_step(&tau_l_aff, &tau_u_aff) else {
            break;
        };
        let ap_aff = max_alpha(&s_l, &aff.d_sl).min(max_alpha(&s_u, &aff.d_su));
        let ad_aff = max_alpha(&z_l, &aff.d_zl).min(max_alpha(&z_u, &aff.d_zu));
        let alpha_aff = ap_aff.min(ad_aff);
        let mu_aff_hat = ((0..nl)
            .map(|a| {
                ((s_l[a] + alpha_aff * aff.d_sl[a]) / s_x)
                    * ((z_l[a] + alpha_aff * aff.d_zl[a]) / s_z)
            })
            .sum::<f64>()
            + (0..nu)
                .map(|b| {
                    ((s_u[b] + alpha_aff * aff.d_su[b]) / s_x)
                        * ((z_u[b] + alpha_aff * aff.d_zu[b]) / s_z)
                })
                .sum::<f64>())
            / (q_tot as f64);
        let sigma = if mu_hat > 0.0 && mu_aff_hat.is_finite() {
            (mu_aff_hat / mu_hat).clamp(0.0, 1.0).powi(3)
        } else {
            0.0
        };
        let cor_weight = if alpha_aff < 0.2 {
            (alpha_aff / 0.2).powi(2)
        } else {
            1.0
        };

        let tau_l_cor: Vec<f64> = (0..nl)
            .map(|a| {
                let sn = (s_l[a] / s_x).max(f64::MIN_POSITIVE);
                let num_hat =
                    sigma * mu_hat - cor_weight * (aff.d_sl[a] / s_x) * (aff.d_zl[a] / s_z);
                s_z * (num_hat / sn) - z_l[a]
            })
            .collect();
        let tau_u_cor: Vec<f64> = (0..nu)
            .map(|b| {
                let sn = (s_u[b] / s_x).max(f64::MIN_POSITIVE);
                let num_hat =
                    sigma * mu_hat - cor_weight * (aff.d_su[b] / s_x) * (aff.d_zu[b] / s_z);
                s_z * (num_hat / sn) - z_u[b]
            })
            .collect();
        let Some(cor) = solve_step(&tau_l_cor, &tau_u_cor) else {
            break;
        };
        let alpha = (0.995
            * max_alpha(&s_l, &cor.d_sl)
                .min(max_alpha(&s_u, &cor.d_su))
                .min(max_alpha(&z_l, &cor.d_zl))
                .min(max_alpha(&z_u, &cor.d_zu)))
        .min(1.0);
        if !alpha.is_finite() || alpha <= 0.0 {
            break;
        }

        let s_floor = (1e-30 * s_x).max(f64::MIN_POSITIVE);
        let z_floor = (1e-30 * s_z).max(f64::MIN_POSITIVE);
        for i in 0..n {
            theta[i] += alpha * cor.d_th[i];
        }
        for r in 0..m {
            nu_eq[r] += alpha * cor.d_nu[r];
        }
        for a in 0..nl {
            s_l[a] = (s_l[a] + alpha * cor.d_sl[a]).max(s_floor);
            z_l[a] = (z_l[a] + alpha * cor.d_zl[a]).max(z_floor);
        }
        for b in 0..nu {
            s_u[b] = (s_u[b] + alpha * cor.d_su[b]).max(s_floor);
            z_u[b] = (z_u[b] + alpha * cor.d_zu[b]).max(z_floor);
        }
    }

    if !converged {
        if !theta.iter().all(|v| v.is_finite())
            || !s_l
                .iter()
                .chain(&s_u)
                .chain(&z_l)
                .chain(&z_u)
                .all(|v| v.is_finite())
        {
            return Err(KktQpIftError::ConvergenceFailed);
        }
        let eq_err = (0..m)
            .map(|r| ((0..n).map(|j| qp.e[r][j] * theta[j]).sum::<f64>() - qp.d[r]).abs())
            .fold(0.0_f64, f64::max);
        let box_err = qp
            .lo_list
            .iter()
            .map(|&(i, l)| (l - theta[i]).max(0.0))
            .chain(qp.hi_list.iter().map(|&(i, u)| (theta[i] - u).max(0.0)))
            .fold(0.0_f64, f64::max);
        if !eq_err.is_finite()
            || !box_err.is_finite()
            || (eq_err / s_e) > 1e-6
            || (box_err / s_x) > 1e-6
        {
            return Err(KktQpIftError::InfeasibleBounds);
        }
    }
    Ok(IpmSolution {
        s_l,
        s_u,
        z_l,
        z_u,
        s_x,
        s_z,
    })
}

fn verify_strict_convexity_on_free_nullspace(
    h_ff: &DMatrix<f64>,
    e_f: &DMatrix<f64>,
    max_h: f64,
) -> Result<(), KktQpIftError> {
    let f_dim = h_ff.nrows();
    let m = e_f.nrows();
    if f_dim < m || max_h <= 0.0 {
        return Err(KktQpIftError::SingularReducedKkt);
    }
    let eig_floor = 1e-11 * max_h;
    if f_dim == 0 {
        return Ok(());
    }
    if m == 0 {
        let h_sym = (h_ff + h_ff.transpose()) * 0.5;
        let eigs = h_sym.symmetric_eigenvalues();
        if eigs.iter().any(|&ev| !ev.is_finite() || ev <= eig_floor) {
            return Err(KktQpIftError::SingularReducedKkt);
        }
        return Ok(());
    }
    // Pad E_F (m x f_dim) with zero rows to square (f_dim x f_dim) so V^T is full f_dim x f_dim.
    let mut e_sq = DMatrix::<f64>::zeros(f_dim, f_dim);
    for r in 0..m {
        for c in 0..f_dim {
            e_sq[(r, c)] = e_f[(r, c)];
        }
    }
    let svd = e_sq.svd(false, true);
    if svd.singular_values.len() != f_dim || svd.singular_values.iter().any(|sv| !sv.is_finite()) {
        return Err(KktQpIftError::SingularReducedKkt);
    }
    let mut order: Vec<usize> = (0..f_dim).collect();
    order.sort_by(|&a, &b| svd.singular_values[b].total_cmp(&svd.singular_values[a]));
    let e_norm = svd.singular_values[order[0]];
    if e_norm <= 0.0
        || order[..m]
            .iter()
            .any(|&idx| svd.singular_values[idx] <= 1e-11 * e_norm)
    {
        return Err(KktQpIftError::SingularReducedKkt);
    }
    if f_dim == m {
        return Ok(());
    }
    let Some(v_t) = svd.v_t else {
        return Err(KktQpIftError::SingularReducedKkt);
    };
    let null_dim = f_dim - m;
    let z_null = DMatrix::<f64>::from_fn(f_dim, null_dim, |row, col| v_t[(order[m + col], row)]);
    let proj_h = z_null.transpose() * h_ff * &z_null;
    let proj_sym = (&proj_h + proj_h.transpose()) * 0.5;
    let eigs = proj_sym.symmetric_eigenvalues();
    if eigs.iter().any(|&ev| !ev.is_finite() || ev <= eig_floor) {
        return Err(KktQpIftError::SingularReducedKkt);
    }
    Ok(())
}

/// Solve a strictly convex box- and equality-constrained QP and lift primal-dual
/// solutions and objective into `<T: Real>` (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar`)
/// via 1- or 2-pass active-face KKT implicit differentiation.
pub fn try_solve_box_equality_qp_ift<T: Real>(
    spec: &BoxEqualityQpSpec<T>,
) -> Result<BoxEqualityQpReport<T>, KktQpIftError> {
    TapeScope::rollback_on_err(|| {
        let n = spec.linear.len();
        let m = spec.eq_rhs.len();
        if n == 0
            || spec.hessian.len() != n
            || spec.hessian.iter().any(|row| row.len() != n)
            || spec.lower.len() != n
            || spec.upper.len() != n
            || spec.eq_mat.len() != m
            || spec.eq_mat.iter().any(|row| row.len() != n)
            || m > n
        {
            return Err(KktQpIftError::InvalidDimension);
        }
        if spec.linear.iter().any(|x| !x.all_lanes_finite())
            || spec.hessian.iter().flatten().any(|x| !x.all_lanes_finite())
            || spec.eq_mat.iter().flatten().any(|x| !x.all_lanes_finite())
            || spec.eq_rhs.iter().any(|x| !x.all_lanes_finite())
            || spec.lower.iter().flatten().any(|x| !x.all_lanes_finite())
            || spec.upper.iter().flatten().any(|x| !x.all_lanes_finite())
        {
            return Err(KktQpIftError::NonFiniteInput);
        }

        let mut max_h = 0.0_f64;
        let mut h0 = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                let v = spec.hessian[i][j].val();
                max_h = max_h.max(v.abs());
                h0[i][j] = v;
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                if (h0[i][j] - h0[j][i]).abs() > 1e-11 * max_h {
                    return Err(KktQpIftError::AsymmetricHessian);
                }
                let avg = 0.5 * (h0[i][j] + h0[j][i]);
                h0[i][j] = avg;
                h0[j][i] = avg;
            }
        }

        let c0: Vec<f64> = spec.linear.iter().map(|x| x.val()).collect();
        let e0: Vec<Vec<f64>> = spec
            .eq_mat
            .iter()
            .map(|row| row.iter().map(|x| x.val()).collect())
            .collect();
        let d0: Vec<f64> = spec.eq_rhs.iter().map(|x| x.val()).collect();

        let mut lo_list = Vec::new();
        let mut hi_list = Vec::new();
        for i in 0..n {
            let l_opt = spec.lower[i].map(|v| v.val());
            let u_opt = spec.upper[i].map(|v| v.val());
            if let (Some(l), Some(u)) = (l_opt, u_opt) {
                if l > u {
                    return Err(KktQpIftError::InfeasibleBounds);
                }
                if (u - l) <= 1e-12 * l.abs().max(u.abs()).max(f64::MIN_POSITIVE) {
                    return Err(KktQpIftError::DegenerateActiveSet);
                }
            }
            if let Some(l) = l_opt {
                lo_list.push((i, l));
            }
            if let Some(u) = u_opt {
                hi_list.push((i, u));
            }
        }

        // Upfront equality consistency, rank, and global nullspace strict-convexity checks.
        let mut e_max = 0.0_f64;
        let e0_mat = DMatrix::<f64>::from_fn(m, n, |r, c| e0[r][c]);
        if m > 0 {
            let svd = e0_mat.clone().svd(true, true);
            if svd.singular_values.len() != m
                || svd.singular_values.iter().any(|sv| !sv.is_finite())
            {
                return Err(KktQpIftError::SingularReducedKkt);
            }
            let Some(u) = svd.u else {
                return Err(KktQpIftError::SingularReducedKkt);
            };
            e_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
            let tau_e = 1e-11 * e_max;
            let d_norm = d0.iter().map(|v| v * v).sum::<f64>().sqrt();
            let consistency_tol = 1e-10 * d_norm.max(e_max).max(f64::MIN_POSITIVE);
            for k in 0..m {
                if svd.singular_values[k] <= tau_e {
                    let proj = (0..m).map(|r| u[(r, k)] * d0[r]).sum::<f64>().abs();
                    if !proj.is_finite() || proj > consistency_tol {
                        return Err(KktQpIftError::InfeasibleBounds);
                    }
                }
            }
            if e_max == 0.0 || svd.singular_values.iter().any(|&sv| sv <= tau_e) {
                return Err(KktQpIftError::SingularReducedKkt);
            }
        }
        let h0_mat = DMatrix::<f64>::from_fn(n, n, |r, c| h0[r][c]);
        verify_strict_convexity_on_free_nullspace(&h0_mat, &e0_mat, max_h)?;

        let l_max = lo_list
            .iter()
            .map(|&(_, l)| l.abs())
            .fold(0.0_f64, f64::max);
        let u_max = hi_list
            .iter()
            .map(|&(_, u)| u.abs())
            .fold(0.0_f64, f64::max);
        let c_max = c0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let d_max = d0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

        let data_x_ref = if l_max > 0.0 || u_max > 0.0 {
            l_max.max(u_max)
        } else if m > 0 && d_max > 0.0 && e_max > 0.0 {
            d_max / e_max
        } else if c_max > 0.0 && max_h > 0.0 {
            c_max / max_h
        } else {
            0.0
        };

        let mut active_lower = vec![false; n];
        let mut active_upper = vec![false; n];
        let mut ipm_lo_ratio = vec![0.0_f64; n];
        let mut ipm_hi_ratio = vec![0.0_f64; n];

        if !lo_list.is_empty() || !hi_list.is_empty() {
            let ipm = solve_primal_ipm(&PrimalQp {
                h: &h0,
                c: &c0,
                e: &e0,
                d: &d0,
                lo_list: &lo_list,
                hi_list: &hi_list,
                max_h,
                e_max,
            })?;
            let mut lo_active_r = vec![None; n];
            let mut hi_active_r = vec![None; n];
            for (a, &(i, _)) in lo_list.iter().enumerate() {
                let zn = ipm.z_l[a] / ipm.s_z;
                let sn = ipm.s_l[a] / ipm.s_x;
                let ratio = if sn > 0.0 {
                    zn / sn
                } else if zn > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                };
                ipm_lo_ratio[i] = ratio;
                if zn > sn {
                    lo_active_r[i] = Some(ratio);
                }
            }
            for (b, &(i, _)) in hi_list.iter().enumerate() {
                let zn = ipm.z_u[b] / ipm.s_z;
                let sn = ipm.s_u[b] / ipm.s_x;
                let ratio = if sn > 0.0 {
                    zn / sn
                } else if zn > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                };
                ipm_hi_ratio[i] = ratio;
                if zn > sn {
                    hi_active_r[i] = Some(ratio);
                }
            }
            for i in 0..n {
                match (lo_active_r[i], hi_active_r[i]) {
                    (Some(rl), Some(ru)) => {
                        if rl >= ru {
                            active_lower[i] = true;
                        } else {
                            active_upper[i] = true;
                        }
                    }
                    (Some(_), None) => active_lower[i] = true,
                    (None, Some(_)) => active_upper[i] = true,
                    (None, None) => {}
                }
            }
        }

        // Primal-dual active-set polish loop to exact reduced KKT solution.
        let mut final_free_idx = Vec::new();
        let mut final_lu_f = None;
        let mut final_alpha_e = 1.0_f64;
        let mut theta_star = vec![0.0_f64; n];
        let mut nu_star = vec![0.0_f64; m];
        let mut s_x = f64::MIN_POSITIVE;
        let mut s_z = f64::MIN_POSITIVE;
        let mut s_e = f64::MIN_POSITIVE;
        let mut polished = false;

        for _ in 0..=(3 * n) {
            let free_idx: Vec<usize> = (0..n)
                .filter(|&i| !active_lower[i] && !active_upper[i])
                .collect();
            let f_dim = free_idx.len();

            let h_ff = DMatrix::<f64>::from_fn(f_dim, f_dim, |a, b| h0[free_idx[a]][free_idx[b]]);
            let e_f = DMatrix::<f64>::from_fn(m, f_dim, |r, a| e0[r][free_idx[a]]);
            if let Err(err) = verify_strict_convexity_on_free_nullspace(&h_ff, &e_f, max_h) {
                let mut release_idx: Option<(usize, f64)> = None;
                for i in 0..n {
                    let r_opt = if active_lower[i] {
                        Some(ipm_lo_ratio[i])
                    } else if active_upper[i] {
                        Some(ipm_hi_ratio[i])
                    } else {
                        None
                    };
                    if let Some(r) = r_opt
                        && release_idx.is_none_or(|(_, best)| r < best)
                    {
                        release_idx = Some((i, r));
                    }
                }
                if let Some((i, _)) = release_idx {
                    active_lower[i] = false;
                    active_upper[i] = false;
                    continue;
                }
                return Err(err);
            }

            let alpha_e = if m > 0 {
                let ef_max = e_f.amax();
                if ef_max > 0.0 { max_h / ef_max } else { 1.0 }
            } else {
                1.0
            };

            let k_dim = f_dim + m;
            let mut k_f = DMatrix::<f64>::zeros(k_dim, k_dim);
            for a in 0..f_dim {
                for b in 0..f_dim {
                    k_f[(a, b)] = h_ff[(a, b)];
                }
            }
            for r in 0..m {
                for a in 0..f_dim {
                    let scaled_e = alpha_e * e_f[(r, a)];
                    k_f[(f_dim + r, a)] = scaled_e;
                    k_f[(a, f_dim + r)] = scaled_e;
                }
            }

            theta_star.fill(0.0);
            for i in 0..n {
                if active_lower[i] {
                    theta_star[i] = spec.lower[i].unwrap().val();
                } else if active_upper[i] {
                    theta_star[i] = spec.upper[i].unwrap().val();
                }
            }

            let lu_f = k_f.lu();
            nu_star.fill(0.0);
            if k_dim > 0 {
                let mut rhs0 = DVector::<f64>::zeros(k_dim);
                for (a, &fi) in free_idx.iter().enumerate() {
                    let mut v = -c0[fi];
                    for j in 0..n {
                        if active_lower[j] || active_upper[j] {
                            v -= h0[fi][j] * theta_star[j];
                        }
                    }
                    rhs0[a] = v;
                }
                for r in 0..m {
                    let mut v = d0[r];
                    for j in 0..n {
                        if active_lower[j] || active_upper[j] {
                            v -= e0[r][j] * theta_star[j];
                        }
                    }
                    rhs0[f_dim + r] = alpha_e * v;
                }
                let Some(sol0) = lu_f.solve(&rhs0) else {
                    return Err(KktQpIftError::SingularReducedKkt);
                };
                if sol0.iter().any(|v| !v.is_finite()) {
                    return Err(KktQpIftError::SingularReducedKkt);
                }
                for (a, &fi) in free_idx.iter().enumerate() {
                    theta_star[fi] = sol0[a];
                }
                for r in 0..m {
                    nu_star[r] = alpha_e * sol0[f_dim + r];
                }
                if nu_star.iter().any(|v| !v.is_finite()) {
                    return Err(KktQpIftError::SingularReducedKkt);
                }
            }

            let theta_max = theta_star.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let et_nu_max = (0..n)
                .map(|i| (0..m).map(|r| e0[r][i] * nu_star[r]).sum::<f64>().abs())
                .fold(0.0_f64, f64::max);
            s_x = theta_max
                .max(l_max)
                .max(u_max)
                .max(data_x_ref)
                .max(f64::MIN_POSITIVE);
            s_z = (max_h * s_x)
                .max(c_max)
                .max(et_nu_max)
                .max(f64::MIN_POSITIVE);
            s_e = (e_max * s_x).max(d_max).max(f64::MIN_POSITIVE);

            // 1. Check primal feasibility of free coordinates; activate most violated bound.
            let mut worst_viol_rel = 1e-11_f64;
            let mut viol_action: Option<(usize, bool)> = None;
            for &fi in &free_idx {
                if let Some(l) = spec.lower[fi].map(|v| v.val()) {
                    let viol_rel = (l - theta_star[fi]) / s_x;
                    if viol_rel > worst_viol_rel {
                        worst_viol_rel = viol_rel;
                        viol_action = Some((fi, true));
                    }
                }
                if let Some(u) = spec.upper[fi].map(|v| v.val()) {
                    let viol_rel = (theta_star[fi] - u) / s_x;
                    if viol_rel > worst_viol_rel {
                        worst_viol_rel = viol_rel;
                        viol_action = Some((fi, false));
                    }
                }
            }
            if let Some((fi, is_lower)) = viol_action {
                if is_lower {
                    active_lower[fi] = true;
                } else {
                    active_upper[fi] = true;
                }
                continue;
            }

            // 2. Check dual sign on active coordinates; release most wrong-signed bound.
            let mut worst_dual_rel = 1e-11_f64;
            let mut free_coord: Option<usize> = None;
            for i in 0..n {
                if !active_lower[i] && !active_upper[i] {
                    continue;
                }
                let mut grad_l = c0[i];
                for j in 0..n {
                    grad_l += h0[i][j] * theta_star[j];
                }
                for r in 0..m {
                    grad_l += e0[r][i] * nu_star[r];
                }
                let mu_i = -grad_l;
                if active_lower[i] && (mu_i / s_z) > worst_dual_rel {
                    worst_dual_rel = mu_i / s_z;
                    free_coord = Some(i);
                } else if active_upper[i] && (-mu_i / s_z) > worst_dual_rel {
                    worst_dual_rel = -mu_i / s_z;
                    free_coord = Some(i);
                }
            }
            if let Some(i) = free_coord {
                active_lower[i] = false;
                active_upper[i] = false;
                continue;
            }

            final_free_idx = free_idx;
            final_lu_f = Some(lu_f);
            final_alpha_e = alpha_e;
            polished = true;
            break;
        }

        if !polished {
            return Err(KktQpIftError::ConvergenceFailed);
        }

        let free_idx = final_free_idx;
        let f_dim = free_idx.len();
        let k_dim = f_dim + m;

        // Certify primal feasibility, KKT stationarity, and strict complementarity.
        let mut kkt_max_error = 0.0_f64;
        let mut mu_box_star = vec![0.0_f64; n];
        for i in 0..n {
            let mut grad_l = c0[i];
            for j in 0..n {
                grad_l += h0[i][j] * theta_star[j];
            }
            for r in 0..m {
                grad_l += e0[r][i] * nu_star[r];
            }
            if active_lower[i] {
                let mu_i = -grad_l;
                if !mu_i.is_finite() || (mu_i / s_z) >= -1e-9 {
                    return Err(KktQpIftError::DegenerateActiveSet);
                }
                mu_box_star[i] = mu_i;
            } else if active_upper[i] {
                let mu_i = -grad_l;
                if !mu_i.is_finite() || (mu_i / s_z) <= 1e-9 {
                    return Err(KktQpIftError::DegenerateActiveSet);
                }
                mu_box_star[i] = mu_i;
            } else {
                let g_abs = grad_l.abs();
                if !g_abs.is_finite() || (g_abs / s_z) > 1e-10 {
                    return Err(KktQpIftError::ConvergenceFailed);
                }
                kkt_max_error = kkt_max_error.max(g_abs);

                let l_opt = spec.lower[i].map(|v| v.val());
                let u_opt = spec.upper[i].map(|v| v.val());
                let slack_scale = match (l_opt, u_opt) {
                    (Some(l), Some(u)) => (u - l).min(s_x),
                    _ => s_x,
                }
                .max(f64::MIN_POSITIVE);
                if let Some(l) = l_opt {
                    let slack = theta_star[i] - l;
                    if !slack.is_finite() || (slack / s_x) < -1e-11 {
                        return Err(KktQpIftError::ConvergenceFailed);
                    }
                    if (slack / slack_scale) <= 1e-9 {
                        return Err(KktQpIftError::DegenerateActiveSet);
                    }
                }
                if let Some(u) = u_opt {
                    let slack = u - theta_star[i];
                    if !slack.is_finite() || (slack / s_x) < -1e-11 {
                        return Err(KktQpIftError::ConvergenceFailed);
                    }
                    if (slack / slack_scale) <= 1e-9 {
                        return Err(KktQpIftError::DegenerateActiveSet);
                    }
                }
            }
        }
        for r in 0..m {
            let eq_res = ((0..n).map(|j| e0[r][j] * theta_star[j]).sum::<f64>() - d0[r]).abs();
            if !eq_res.is_finite() || (eq_res / s_e) > 1e-10 {
                return Err(KktQpIftError::ConvergenceFailed);
            }
            kkt_max_error = kkt_max_error.max(eq_res);
        }

        // Symmetrized <T: Real> Hessian so off-diagonal AD tangents preserve H = H^T.
        let h_sym = |i: usize, j: usize| -> T {
            if i == j {
                spec.hessian[i][i]
            } else {
                (spec.hessian[i][j] + spec.hessian[j][i]) * 0.5
            }
        };

        let mut theta_t = vec![T::zero(); n];
        for i in 0..n {
            if active_lower[i] {
                theta_t[i] = spec.lower[i].unwrap();
            } else if active_upper[i] {
                theta_t[i] = spec.upper[i].unwrap();
            } else {
                theta_t[i] = T::from_f64(theta_star[i]);
            }
        }
        let mut nu_t: Vec<T> = nu_star.iter().copied().map(T::from_f64).collect();

        let any_deriv = T::needs_second_order()
            || spec.linear.iter().any(|x| x.has_nonzero_derivative_lanes())
            || spec
                .hessian
                .iter()
                .flatten()
                .any(|x| x.has_nonzero_derivative_lanes())
            || spec
                .eq_mat
                .iter()
                .flatten()
                .any(|x| x.has_nonzero_derivative_lanes())
            || spec.eq_rhs.iter().any(|x| x.has_nonzero_derivative_lanes())
            || spec
                .lower
                .iter()
                .flatten()
                .any(|x| x.has_nonzero_derivative_lanes())
            || spec
                .upper
                .iter()
                .flatten()
                .any(|x| x.has_nonzero_derivative_lanes());

        if any_deriv && k_dim > 0 {
            let lu_f = final_lu_f.ok_or(KktQpIftError::SingularReducedKkt)?;
            let inv_k = lu_f
                .try_inverse()
                .ok_or(KktQpIftError::SingularReducedKkt)?;
            let passes = if T::needs_second_order() { 2 } else { 1 };
            let mut res = vec![T::zero(); k_dim];
            for _ in 0..passes {
                for (a, &fi) in free_idx.iter().enumerate() {
                    let mut r_a = spec.linear[fi];
                    for (j, &th_j) in theta_t.iter().enumerate() {
                        r_a += h_sym(fi, j) * th_j;
                    }
                    for r in 0..m {
                        r_a += spec.eq_mat[r][fi] * nu_t[r];
                    }
                    res[a] = r_a;
                }
                for r in 0..m {
                    let mut r_eq = -spec.eq_rhs[r];
                    for j in 0..n {
                        r_eq += spec.eq_mat[r][j] * theta_t[j];
                    }
                    res[f_dim + r] = r_eq * final_alpha_e;
                }
                for (a, &fi) in free_idx.iter().enumerate() {
                    let mut delta = T::zero();
                    for col in 0..k_dim {
                        delta += res[col] * inv_k[(a, col)];
                    }
                    let updated = theta_t[fi] - delta;
                    theta_t[fi] =
                        T::from_f64(theta_star[fi]) + (updated - T::from_f64(updated.val()));
                }
                for r in 0..m {
                    let mut delta = T::zero();
                    for col in 0..k_dim {
                        delta += res[col] * inv_k[(f_dim + r, col)];
                    }
                    let updated = nu_t[r] - delta * final_alpha_e;
                    nu_t[r] = T::from_f64(nu_star[r]) + (updated - T::from_f64(updated.val()));
                }
            }
        }

        let mut box_mult_t = vec![T::zero(); n];
        for i in 0..n {
            if active_lower[i] || active_upper[i] {
                let mut g = spec.linear[i];
                for (j, &th_j) in theta_t.iter().enumerate() {
                    g += h_sym(i, j) * th_j;
                }
                for r in 0..m {
                    g += spec.eq_mat[r][i] * nu_t[r];
                }
                let raw = -g;
                box_mult_t[i] = T::from_f64(mu_box_star[i]) + (raw - T::from_f64(raw.val()));
            }
        }

        let mut quad = T::zero();
        let mut lin = T::zero();
        for (i, &th_i) in theta_t.iter().enumerate() {
            lin += spec.linear[i] * th_i;
            for (j, &th_j) in theta_t.iter().enumerate() {
                quad += th_i * h_sym(i, j) * th_j;
            }
        }
        let objective = quad * 0.5 + lin;

        if theta_t.iter().any(|x| !x.all_lanes_finite())
            || nu_t.iter().any(|x| !x.all_lanes_finite())
            || box_mult_t.iter().any(|x| !x.all_lanes_finite())
            || !objective.all_lanes_finite()
        {
            return Err(KktQpIftError::NonFiniteInput);
        }

        Ok(BoxEqualityQpReport {
            solution: theta_t,
            eq_multipliers: nu_t,
            box_multipliers: box_mult_t,
            objective,
            active_lower,
            active_upper,
            kkt_max_error,
        })
    })
}
