//! Active-set KKT implicit differentiation for strictly convex quadratic programs
//! with equality and box constraints, including nested tangents.
use crate::{RationalJet2Term, RationalJetCoeff, Real, ScaledJetCoeff, TapeScope, sum_products};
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

impl<T: Real> BoxEqualityQpSpec<T> {
    fn entries(&self) -> impl Iterator<Item = &T> {
        self.linear
            .iter()
            .chain(self.hessian.iter().flatten())
            .chain(self.eq_mat.iter().flatten())
            .chain(&self.eq_rhs)
            .chain(self.lower.iter().flatten())
            .chain(self.upper.iter().flatten())
    }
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

#[derive(Clone, Copy, Default)]
struct Stationarity {
    gradient: f64,
    dual_scale: f64,
    primal_scale: f64,
}

impl PrimalQp<'_> {
    // The opposite bound may be arbitrarily far away. Measure each
    // sign and slack against this coordinate's own KKT terms.
    #[inline]
    fn stationarity(&self, i: usize, theta: &[f64], nu: &[f64]) -> Stationarity {
        let mut gradient = self.c[i];
        let mut dual_scale = gradient.abs().max(f64::MIN_POSITIVE);
        let mut primal_scale = theta[i].abs().max(f64::MIN_POSITIVE);
        for (&h, &x) in self.h[i].iter().zip(theta) {
            let term = h * x;
            gradient += term;
            dual_scale = dual_scale.max(term.abs());
            if self.max_h > 0. {
                primal_scale = primal_scale.max(term.abs() / self.max_h);
            }
        }
        for (r, &v) in nu.iter().enumerate() {
            let a = self.e[r][i];
            let term = a * v;
            gradient += term;
            dual_scale = dual_scale.max(term.abs());
            if a != 0. {
                primal_scale = primal_scale.max(self.d[r].abs() / self.e_max);
            }
        }
        Stationarity {
            gradient,
            dual_scale,
            primal_scale,
        }
    }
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
            (Some((_, l)), Some((_, u))) => l.midpoint(u),
            (Some((_, l)), None) => (l + l.abs().max(x_ref)).min(f64::MAX),
            (None, Some((_, u))) => (u - u.abs().max(x_ref)).max(-f64::MAX),
            (None, None) => 0.0,
        };
    }
    let mut s_l: Vec<f64> = qp
        .lo_list
        .iter()
        .map(|&(i, l)| match hi_map[i] {
            Some((_, u)) => u.midpoint(-l),
            None => l.abs().max(x_ref),
        })
        .collect();
    let mut s_u: Vec<f64> = qp
        .hi_list
        .iter()
        .map(|&(i, u)| match lo_map[i] {
            Some((_, l)) => u.midpoint(-l),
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
            let mut acc = qp.stationarity(i, &theta, &nu_eq).gradient;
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
    if f_dim < m || (f_dim > m && max_h <= 0.0) {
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
    let e_norm = svd.singular_values[0];
    if e_norm <= 0.0 || svd.singular_values[m - 1] <= 1e-11 * e_norm {
        return Err(KktQpIftError::SingularReducedKkt);
    }
    if f_dim == m {
        return Ok(());
    }
    let Some(v_t) = svd.v_t else {
        return Err(KktQpIftError::SingularReducedKkt);
    };
    let null_dim = f_dim - m;
    let z_null = v_t.rows(m, null_dim).transpose();
    let proj_h = z_null.transpose() * h_ff * &z_null;
    let proj_sym = (&proj_h + proj_h.transpose()) * 0.5;
    let eigs = proj_sym.symmetric_eigenvalues();
    if eigs.iter().any(|&ev| !ev.is_finite() || ev <= eig_floor) {
        return Err(KktQpIftError::SingularReducedKkt);
    }
    Ok(())
}

// Limit the extra cubic work and keep the augmented integer matrix within 4 KiB.
const SMALL_KKT: usize = 16;

fn integer_coeff(x: i128) -> ScaledJetCoeff {
    let hi = x as f64;
    ScaledJetCoeff::from_dd_exp2(hi, (x - hi as i128) as f64, 0)
}

// A common denominator lets exactly related right-hand sides cancel
// before rounding each solution component. Preserve the final LU row order.
fn cofactor_map(
    qp: &PrimalQp<'_>,
    free: &[usize],
    pivots: &[usize],
) -> Option<(DMatrix<ScaledJetCoeff>, RationalJetCoeff)> {
    let n = pivots.len();
    if !(2..=SMALL_KKT).contains(&n) {
        return None;
    }
    let f = free.len();
    let entry = |r: usize, j: usize| match (r < f, j < f) {
        (true, true) => qp.h[free[r]][free[j]],
        (true, false) => qp.e[j - f][free[r]],
        (false, true) => qp.e[r - f][free[j]],
        (false, false) => 0.,
    };
    let w = ScaledJetCoeff::from_f64;
    if n == 2 {
        let (a, b, c) = (w(entry(0, 0)), w(entry(0, 1)), w(entry(1, 1)));
        let det = a * c - b * b;
        if det.is_zero() {
            return None;
        }
        let adj = DMatrix::from_row_slice(2, 2, &[c, -b, -b, a]);
        if det.lo != 0. {
            return Some((adj, (w(1.) / det).into()));
        }
        let num = w(det.hi.signum()).scale_exp2(53 - det.exp2);
        return Some((
            adj,
            RationalJetCoeff::new(num, (det.hi.abs() * 2f64.powi(53)) as u64),
        ));
    }
    // Remove the smallest common binary unit, including for subnormals.
    let pow = (0..n)
        .flat_map(|i| (0..n).map(move |j| entry(i, j)))
        .filter(|x| *x != 0.)
        .map(|x| {
            let (m, k) = crate::frexp_bits(x);
            k - 53 + (m.to_bits().trailing_zeros().min(52) as i32)
        })
        .min()?;
    let mut a = DMatrix::zeros(n, 2 * n);
    for (i, &r) in pivots.iter().enumerate() {
        for j in 0..n {
            let v = crate::scalbn_bits(entry(r, j), -pow);
            if v.abs() >= 2f64.powi(63) {
                return None;
            }
            a[(i, j)] = v as i64;
        }
        a[(i, n + r)] = 1;
    }
    // Bareiss elimination on [P K | P]. The division is exact by
    // Sylvester’s identity. Each difference of two i64 products fits i128.
    // If any minor no longer fits i64, use the primal LU instead.
    let mut prev = 1i64;
    for k in 0..n {
        let p = a[(k, k)];
        if p == 0 {
            return None;
        }
        for i in 0..n {
            if i == k {
                continue;
            }
            let m = a[(i, k)];
            if m == 0 && p == prev {
                continue;
            }
            for j in k + 1..2 * n {
                let v =
                    i128::from(p) * i128::from(a[(i, j)]) - i128::from(m) * i128::from(a[(k, j)]);
                a[(i, j)] = i64::try_from(v / i128::from(prev)).ok()?;
            }
        }
        prev = p;
    }
    let scale = w(prev.signum() as f64).scale_exp2(-i64::from(pow));
    Some((
        a.columns(n, n).map(|x| integer_coeff(i128::from(x))),
        RationalJetCoeff::new(scale, prev.unsigned_abs()),
    ))
}

fn solve_cofactors<T: Real>(
    adj: &DMatrix<ScaledJetCoeff>,
    inverse_det: RationalJetCoeff,
    units: impl Fn(usize, usize) -> ScaledJetCoeff,
    rhs: &[T],
    delta: &mut [T],
) {
    // Retain the denominator through the reverse sweep. Rounding even
    // once before a box multiplier is formed can spoil a zero derivative.
    if inverse_det.denom != 1 && rhs.iter().any(|x| x.shares_recorded_node(x)) {
        let mut term = RationalJet2Term::<SMALL_KKT>::zero();
        let mut x = [T::zero(); SMALL_KKT];
        x[..rhs.len()].copy_from_slice(rhs);
        for (i, d) in delta.iter_mut().enumerate() {
            for j in 0..rhs.len() {
                let num = adj[(i, j)] * inverse_det.num * units(i, j);
                term.grad[j] = RationalJetCoeff::new(num, inverse_det.denom);
            }
            *d = T::lift_jet2_rational_terms(&x, 0., std::slice::from_ref(&term));
        }
        return;
    }
    // Contract forward and nested derivatives in one wide sum. Keep the
    // common scale separate from each limb of the cofactor until then.
    let inv = inverse_det.num / integer_coeff(i128::from(inverse_det.denom));
    let mut terms = Vec::with_capacity(rhs.len());
    for (i, d) in delta.iter_mut().enumerate() {
        terms.clear();
        for (j, &r) in rhs.iter().enumerate() {
            let c = adj[(i, j)];
            let scale = inv.scale_exp2(c.exp2) * units(i, j);
            for v in [c.hi, c.lo] {
                if v != 0. {
                    terms.push((scale, [r, T::from_f64(v)]));
                }
            }
        }
        *d = sum_products(&terms);
    }
}

// Solve LU Δ = P r directly with the factors from the final active face.
fn solve_factored<T: Real>(lu: &DMatrix<f64>, pivots: &[usize], rhs: &[T], delta: &mut [T]) {
    for (i, &row) in pivots.iter().enumerate() {
        let mut v = rhs[row];
        for j in 0..i {
            v -= delta[j] * lu[(i, j)];
        }
        delta[i] = v;
    }
    for i in (0..delta.len()).rev() {
        let mut v = delta[i];
        for j in i + 1..delta.len() {
            v -= delta[j] * lu[(i, j)];
        }
        delta[i] = v / lu[(i, i)];
    }
}

fn kkt_row<T: Real>(
    constant: T,
    n: usize,
    scaled: bool,
    unit: f64,
    terms: impl Fn(usize) -> [T; 2],
) -> T {
    if !scaled {
        let mut v = constant;
        for i in 0..n {
            let [a, b] = terms(i);
            v += a * b;
        }
        if v.all_lanes_finite() {
            return v;
        }
    }
    let scale = ScaledJetCoeff::from_f64(1.) / unit;
    let mut products = Vec::with_capacity(n + 1);
    products.push((scale, [constant, T::one()]));
    for i in 0..n {
        products.push((scale, terms(i)));
    }
    sum_products(&products)
}

// Keep complementary products and inverse KKT entries representable. A
// common change of units in the objective or in the equality constraints
// preserves the optimizer, but changes the units of the multipliers.
fn qp_unit(peak: f64) -> f64 {
    if peak > 0. && !(2_f64.powi(-256)..=2_f64.powi(256)).contains(&peak) {
        peak
    } else {
        1.
    }
}

/// Solve a strictly convex quadratic program and differentiate the primal and
/// dual variables and objective on its active face. Each correction recovers an
/// additional derivative order. A constant cofactor map can lift all orders at once.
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
        if spec.entries().any(|x| !x.all_lanes_finite()) {
            return Err(KktQpIftError::NonFiniteInput);
        }

        let objective_unit = qp_unit(
            spec.hessian
                .iter()
                .flatten()
                .chain(&spec.linear)
                .map(|v| v.val().abs())
                .fold(0., f64::max),
        );
        // Each equation can have a different denomination. Equilibrate
        // strongly mismatched rows before testing rank and carry each
        // row's scale through its multiplier and stopping residual.
        let mut equality_units: Vec<_> = spec
            .eq_mat
            .iter()
            .map(|row| row.iter().map(|v| v.val().abs()).fold(0., f64::max))
            .collect();
        let peak = equality_units.iter().copied().fold(0., f64::max);
        let separate = equality_units
            .iter()
            .any(|&u| u != 0. && u < peak * f64::EPSILON.sqrt());
        for (u, &d) in equality_units.iter_mut().zip(&spec.eq_rhs) {
            if *u == 0. && d.val() != 0. {
                return Err(KktQpIftError::InfeasibleBounds);
            }
            if !separate || *u == 0. {
                *u = qp_unit(peak);
            }
        }
        // Scale only the primal problem. A finite tangent can disappear
        // or overflow if first divided by the unit of its primal entry.
        let mut max_h = 0.0_f64;
        let mut h0 = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                let v = spec.hessian[i][j].val() / objective_unit;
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

        let c0: Vec<f64> = spec
            .linear
            .iter()
            .map(|x| x.val() / objective_unit)
            .collect();
        let e0: Vec<Vec<f64>> = spec
            .eq_mat
            .iter()
            .zip(&equality_units)
            .map(|(row, &unit)| row.iter().map(|x| x.val() / unit).collect())
            .collect();
        let d0: Vec<_> = spec
            .eq_rhs
            .iter()
            .zip(&equality_units)
            .map(|(x, &unit)| x.val() / unit)
            .collect();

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
            let svd = e0_mat.clone().svd(true, false);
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
            let d_norm = d0.iter().copied().fold(0., f64::hypot);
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

        let mut active_lower = vec![false; n];
        let mut active_upper = vec![false; n];
        let mut ipm_lo_ratio = vec![0.0_f64; n];
        let mut ipm_hi_ratio = vec![0.0_f64; n];

        let qp = PrimalQp {
            h: &h0,
            c: &c0,
            e: &e0,
            d: &d0,
            lo_list: &lo_list,
            hi_list: &hi_list,
            max_h,
            e_max,
        };
        // Full-rank square E fixes every coordinate. Test the box directly
        // on that singleton, even if the Hessian is zero on all of R^n.
        if m < n && (!lo_list.is_empty() || !hi_list.is_empty()) {
            let ipm = solve_primal_ipm(&qp)?;
            let classify = |slack: f64, dual: f64| {
                let zn = dual / ipm.s_z;
                let sn = slack / ipm.s_x;
                let ratio = if sn > 0. {
                    zn / sn
                } else if zn > 0. {
                    f64::INFINITY
                } else {
                    0.
                };
                (ratio, zn > sn)
            };
            for (a, &(i, _)) in lo_list.iter().enumerate() {
                (ipm_lo_ratio[i], active_lower[i]) = classify(ipm.s_l[a], ipm.z_l[a]);
            }
            for (b, &(i, _)) in hi_list.iter().enumerate() {
                let (ratio, active) = classify(ipm.s_u[b], ipm.z_u[b]);
                ipm_hi_ratio[i] = ratio;
                // Keep the lower bound on a tie.
                if active && (!active_lower[i] || ratio > ipm_lo_ratio[i]) {
                    active_lower[i] = false;
                    active_upper[i] = true;
                }
            }
        }

        // Primal-dual active-set polish loop to exact reduced KKT solution.
        let mut final_free_idx = Vec::new();
        let mut final_lu_f = None;
        let mut final_alpha_e = 1.0_f64;
        let mut theta_star = vec![0.0_f64; n];
        let mut nu_star = vec![0.0_f64; m];
        let mut certificate = vec![Stationarity::default(); n];
        let mut polished = false;

        for _ in 0..=(3 * n) {
            let free_idx: Vec<usize> = (0..n)
                .filter(|&i| !active_lower[i] && !active_upper[i])
                .collect();
            let f_dim = free_idx.len();

            let h_ff = DMatrix::<f64>::from_fn(f_dim, f_dim, |a, b| h0[free_idx[a]][free_idx[b]]);
            let e_f = DMatrix::<f64>::from_fn(m, f_dim, |r, a| e0[r][free_idx[a]]);
            if f_dim < n
                && let Err(err) = verify_strict_convexity_on_free_nullspace(&h_ff, &e_f, max_h)
            {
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
                if max_h == 0.0 {
                    ef_max.recip()
                } else {
                    max_h / ef_max
                }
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

            for (i, c) in certificate.iter_mut().enumerate() {
                *c = qp.stationarity(i, &theta_star, &nu_star);
            }

            // 1. Check primal feasibility of free coordinates; activate most violated bound.
            let mut worst_viol_rel = 1e-11_f64;
            let mut viol_action: Option<(usize, bool)> = None;
            for &fi in &free_idx {
                if let Some(l) = spec.lower[fi].map(|v| v.val()) {
                    let viol_rel = (l - theta_star[fi]) / certificate[fi].primal_scale.max(l.abs());
                    if viol_rel > worst_viol_rel {
                        worst_viol_rel = viol_rel;
                        viol_action = Some((fi, true));
                    }
                }
                if let Some(u) = spec.upper[fi].map(|v| v.val()) {
                    let viol_rel = (theta_star[fi] - u) / certificate[fi].primal_scale.max(u.abs());
                    if viol_rel > worst_viol_rel {
                        worst_viol_rel = viol_rel;
                        viol_action = Some((fi, false));
                    }
                }
            }
            if let Some((fi, is_lower)) = viol_action {
                if m == n {
                    return Err(KktQpIftError::InfeasibleBounds);
                }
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
                let c = certificate[i];
                let violation = if active_lower[i] {
                    -c.gradient
                } else {
                    c.gradient
                };
                let relative = violation / c.dual_scale;
                if relative > worst_dual_rel {
                    worst_dual_rel = relative;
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
            let c = certificate[i];
            if active_lower[i] || active_upper[i] {
                let signed = if active_lower[i] {
                    c.gradient
                } else {
                    -c.gradient
                };
                if !signed.is_finite() || signed / c.dual_scale <= 1e-9 {
                    return Err(KktQpIftError::DegenerateActiveSet);
                }
                mu_box_star[i] = -c.gradient;
            } else {
                let g_abs = c.gradient.abs();
                if !g_abs.is_finite() || g_abs / c.dual_scale > 1e-10 {
                    return Err(KktQpIftError::ConvergenceFailed);
                }
                kkt_max_error = kkt_max_error.max(g_abs * objective_unit);

                let l_opt = spec.lower[i].map(|v| v.val());
                let u_opt = spec.upper[i].map(|v| v.val());
                let width = match (l_opt, u_opt) {
                    (Some(l), Some(u)) => u - l,
                    _ => f64::INFINITY,
                };
                for (bound, sign) in [(l_opt, 1.), (u_opt, -1.)] {
                    let Some(b) = bound else { continue };
                    let scale = c.primal_scale.max(b.abs());
                    let slack = (theta_star[i] - b) * sign;
                    if slack.is_nan() || slack / scale < -1e-11 {
                        return Err(KktQpIftError::ConvergenceFailed);
                    }
                    if slack / scale.min(width).max(f64::MIN_POSITIVE) <= 1e-9 {
                        return Err(KktQpIftError::DegenerateActiveSet);
                    }
                }
            }
        }
        for r in 0..m {
            let mut s_e = d0[r].abs().max(f64::MIN_POSITIVE);
            let eq_res = ((0..n)
                .map(|j| {
                    let p = e0[r][j] * theta_star[j];
                    s_e = s_e.max(e0[r][j].abs() * certificate[j].primal_scale);
                    p
                })
                .sum::<f64>()
                - d0[r])
                .abs();
            if !eq_res.is_finite() || (eq_res / s_e) > 1e-10 {
                return Err(KktQpIftError::ConvergenceFailed);
            }
            kkt_max_error = kkt_max_error.max(eq_res * equality_units[r]);
        }

        // Symmetrized <T: Real> Hessian so off-diagonal AD tangents preserve H = H^T.
        let w = ScaledJetCoeff::from_f64;
        let active = spec.entries().any(|x| x.has_nonzero_derivative_lanes());
        let fixed_h = active
            && !spec
                .hessian
                .iter()
                .flatten()
                .any(|x| x.has_nonzero_derivative_lanes());
        let scaled = objective_unit != 1. || equality_units.iter().any(|&u| u != 1.);
        let h_sym = |i: usize, j: usize| -> T {
            if fixed_h && objective_unit == 1. {
                return T::from_f64(h0[i][j]);
            }
            let a = spec.hessian[i][j];
            if i == j {
                return a;
            }
            let b = spec.hessian[j][i];
            if objective_unit == 1. {
                let avg = (a + b) * 0.5;
                if avg.all_lanes_finite() {
                    return avg;
                }
            }
            sum_products(&[(w(0.5), [a]), (w(0.5), [b])])
        };
        let gradient = |i: usize, theta: &[T], nu: &[T], unit: f64| {
            kkt_row(spec.linear[i], n + m, scaled, unit, |j| {
                if j < n {
                    [h_sym(i, j), theta[j]]
                } else {
                    [spec.eq_mat[j - n][i], nu[j - n]]
                }
            })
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
        let nu_unit = |r: usize| w(objective_unit) / equality_units[r];
        let mut nu_t: Vec<T> = nu_star
            .iter()
            .enumerate()
            .map(|(r, &x)| T::from_f64(if scaled { (nu_unit(r) * x).to_f64() } else { x }))
            .collect();
        if (T::needs_second_order() || active) && k_dim > 0 {
            let lu_f = final_lu_f.ok_or(KktQpIftError::SingularReducedKkt)?;
            let mut pivots = DVector::from_iterator(k_dim, 0..k_dim);
            lu_f.p().permute_rows(&mut pivots);
            let map = cofactor_map(&qp, &free_idx, pivots.as_slice());
            let mut delta = vec![T::zero(); k_dim];
            let mut res = vec![T::zero(); k_dim];
            let stationarity_unit = if map.is_some() { 1. } else { objective_unit };
            let fixed = map.is_some()
                && fixed_h
                && !spec
                    .eq_mat
                    .iter()
                    .flatten()
                    .any(|e| e.has_nonzero_derivative_lanes());
            // With fixed coefficients and bounds only c and d carry shocks.
            // Their original units can matter even if a normalized seed rounds to zero.
            let rhs_only = fixed && !theta_t.iter().any(|x| x.has_nonzero_derivative_lanes());
            let passes = if fixed { 1 } else { T::derivative_order() };
            for _ in 0..passes {
                for (a, &i) in free_idx.iter().enumerate() {
                    res[a] = if rhs_only {
                        spec.linear[i] - spec.linear[i].val()
                    } else {
                        gradient(i, &theta_t, &nu_t, stationarity_unit)
                    };
                }
                // E·dx can overflow or underflow before row scaling when a
                // bound moves. Scale the products inside the contraction.
                for r in 0..m {
                    res[f_dim + r] = if rhs_only {
                        T::from_f64(spec.eq_rhs[r].val()) - spec.eq_rhs[r]
                    } else {
                        kkt_row(-spec.eq_rhs[r], n, scaled, equality_units[r], |j| {
                            [spec.eq_mat[r][j], theta_t[j]]
                        })
                    };
                }
                if let Some((adj, inv_det)) = &map {
                    // Undo row and multiplier units in the same contraction.
                    let units = |i: usize, j: usize| {
                        if !scaled {
                            return w(1.);
                        }
                        let u = if i < f_dim { w(1.) } else { nu_unit(i - f_dim) };
                        if j < f_dim {
                            u / objective_unit
                        } else if rhs_only {
                            u / equality_units[j - f_dim]
                        } else {
                            u
                        }
                    };
                    solve_cofactors(adj, *inv_det, units, &res, &mut delta);
                } else {
                    for v in &mut res[f_dim..] {
                        *v = *v * final_alpha_e;
                    }
                    solve_factored(lu_f.lu_internal(), pivots.as_slice(), &res, &mut delta);
                    for (r, v) in delta[f_dim..].iter_mut().enumerate() {
                        *v = if scaled {
                            sum_products(&[(nu_unit(r) * final_alpha_e, [*v])])
                        } else {
                            *v * final_alpha_e
                        };
                    }
                }
                for (a, &fi) in free_idx.iter().enumerate() {
                    theta_t[fi] -= delta[a] - delta[a].val();
                }
                for r in 0..m {
                    let v = delta[f_dim + r];
                    nu_t[r] -= v - v.val();
                }
            }
        }

        let mut box_mult_t = vec![T::zero(); n];
        for i in 0..n {
            if active_lower[i] || active_upper[i] {
                let g = gradient(i, &theta_t, &nu_t, 1.);
                box_mult_t[i] = T::from_f64(mu_box_star[i] * objective_unit) - (g - g.val());
            }
        }
        let wide_objective = || {
            let mut terms = Vec::new();
            for (i, &x) in theta_t.iter().enumerate() {
                terms.push((w(1.), [spec.linear[i], x, T::one()]));
                for (j, &y) in theta_t.iter().enumerate() {
                    terms.push((w(0.5), [x, h_sym(i, j), y]));
                }
            }
            sum_products(&terms)
        };
        let objective = if objective_unit != 1.
            || theta_star
                .iter()
                .any(|&v| !crate::dual::lane_in_division_box(v))
        {
            wide_objective()
        } else {
            let mut quad = T::zero();
            let mut lin = T::zero();
            for (i, &th_i) in theta_t.iter().enumerate() {
                lin += spec.linear[i] * th_i;
                for (j, &th_j) in theta_t.iter().enumerate() {
                    quad += th_i * h_sym(i, j) * th_j;
                }
            }
            let value = quad * 0.5 + lin;
            if value.all_lanes_finite() {
                value
            } else {
                wide_objective()
            }
        };
        if theta_t.iter().any(|x| !x.all_lanes_finite())
            || nu_t.iter().any(|x| !x.all_lanes_finite())
            || box_mult_t.iter().any(|x| !x.all_lanes_finite())
            || !objective.all_lanes_finite()
            || !kkt_max_error.is_finite()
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
