//! Backward coupled $(Y_k, Z_k)$ nonlinear & doubly-reflected FBSDE solvers:
//! - Primary [`try_solve_dbdp`]: Huré--Pham--Warin (2020) analytic-gradient `DBDP`.
//! - Secondary [`try_solve_bender_denk`]: Bender--Denk (2007) centered martingale projection.
//! - Stepwise IFT [`try_solve_dbdp_ift`]: `<T: Real>` (`f64`/`Dual`/`Dual2`/`TapeVar`)
//!   implicit differentiation through each converged slice root without taping solver sweeps.

use super::drivers::svd_guarded_invert_square;
use super::{
    FbsdeBasisKind, FbsdeDriverReal, FbsdeDriverSpec, FbsdeObstacleSpec, FbsdePayoffKind,
    ForwardSdeSpec, NonlinearFbsdeError, NonlinearFbsdeProblem, SimulatedFbsdePaths, SliceBasis,
    compute_slice_stats_real, dot_f64, fbsde_antithetic_pair, fbsde_dim_err, fbsde_invalid,
    fill_philox_normals, is_valid_smoothing_eps, simulate_fbsde_paths, smooth_pos_and_d1_real,
    solve_lower_triangular_real,
};
use crate::chebyshev_tensor_train::{ChebyshevTensorTrain, ChebyshevTtConfig};
use crate::cholesky_aad::cholesky_lower_generic_typed;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, TapeScope};
use ql_math::PhiloxRng;

pub(super) fn sigma_t_mul(sigma0: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let d = v.len();
    (0..d)
        .map(|j| (j..d).map(|i| sigma0[i][j] * v[i]).sum())
        .collect()
}

fn solve_spd_cholesky(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
) -> Result<DVector<f64>, NonlinearFbsdeError> {
    let n = a.nrows();
    if n == 0 || b.len() != n {
        return Err(fbsde_dim_err(n, b.len(), "solve_spd_cholesky"));
    }
    if a.ncols() != n {
        return Err(fbsde_dim_err(n, a.ncols(), "solve_spd_cholesky"));
    }
    let mut sym = (a + a.transpose()) * 0.5;
    if sym.iter().any(|v| !v.is_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("SPD normal matrix"));
    }
    let solve = |m: DMatrix<f64>| {
        m.cholesky()
            .map(|c| c.solve(b))
            .filter(|s| s.iter().all(|v| v.is_finite()))
    };
    if let Some(s) = solve(sym.clone()) {
        return Ok(s);
    }
    let jit = 1e-12 * sym.diagonal().iter().map(|v| v.abs()).fold(1.0, f64::max);
    for i in 0..n {
        sym[(i, i)] += jit;
    }
    solve(sym).ok_or_else(|| NonlinearFbsdeError::SingularJacobian("SPD Cholesky failed".into()))
}

/// Configuration for the primary analytic-gradient `DBDP` solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DbdpConfig {
    pub basis: FbsdeBasisKind,
    pub n_paths: usize,
    pub ridge_lambda: f64,
    pub newton_tol: f64,
    pub max_newton_iters: usize,
    pub antithetic: bool,
    pub seed: u64,
    pub payoff_smoothing_eps: f64,
    pub obstacle_smoothing_eps: f64,
}

impl Default for DbdpConfig {
    fn default() -> Self {
        Self {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 3 },
            n_paths: 4096,
            ridge_lambda: 1e-6,
            newton_tol: 1e-10,
            max_newton_iters: 25,
            antithetic: true,
            seed: 42,
            payoff_smoothing_eps: 0.0,
            obstacle_smoothing_eps: 0.0,
        }
    }
}

impl DbdpConfig {
    pub fn validate(&self, dim: usize) -> Result<(), NonlinearFbsdeError> {
        self.basis.validate(dim)?;
        let ok = self.n_paths >= 8
            && self.ridge_lambda.is_finite()
            && self.ridge_lambda >= 0.0
            && self.newton_tol.is_finite()
            && self.newton_tol > 0.0
            && self.max_newton_iters > 0
            && is_valid_smoothing_eps(self.payoff_smoothing_eps)
            && is_valid_smoothing_eps(self.obstacle_smoothing_eps);
        ok.then_some(())
            .ok_or_else(|| fbsde_invalid("invalid DbdpConfig"))
    }
}

pub(crate) type SliceEvalHess = (f64, Vec<f64>, Vec<Vec<f64>>);

/// Fitted continuation policy at a single time slice $k \in \{1, \dots, N-1\}$.
#[derive(Clone, Debug)]
pub struct DbdpSlicePolicy {
    pub(crate) basis: SliceBasis,
    pub theta: Vec<f64>,
    pub tensor_train: Option<ChebyshevTensorTrain<f64>>,
    pub stationarity_residual: f64,
    pub newton_iters: usize,
}

fn validate_sigma(sigma0: &[Vec<f64>], d: usize) -> Result<(), NonlinearFbsdeError> {
    if sigma0.len() != d {
        return Err(fbsde_dim_err(d, sigma0.len(), "DbdpSolution.sigma0"));
    }
    if let Some(row) = sigma0.iter().find(|r| r.len() != d) {
        return Err(fbsde_dim_err(d, row.len(), "DbdpSolution.sigma0 row"));
    }
    if sigma0.iter().flatten().any(|v| !v.is_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("DbdpSolution.sigma0"));
    }
    Ok(())
}

impl DbdpSlicePolicy {
    fn validate_parameters(&self, d: usize) -> Result<(), NonlinearFbsdeError> {
        if self.basis.dim != d {
            return Err(fbsde_dim_err(
                d,
                self.basis.dim,
                "DbdpSlicePolicy.basis.dim",
            ));
        }
        if self.theta.len() != self.basis.len() {
            return Err(fbsde_dim_err(
                self.basis.len(),
                self.theta.len(),
                "DbdpSlicePolicy.theta",
            ));
        }
        if self.theta.iter().any(|v| !v.is_finite()) {
            return Err(NonlinearFbsdeError::NonFinite("DbdpSlicePolicy.theta"));
        }
        Ok(())
    }

    pub fn eval_u_and_z(
        &self,
        coords: &[f64],
        sigma0: &[Vec<f64>],
    ) -> Result<(f64, Vec<f64>), NonlinearFbsdeError> {
        let d = coords.len();
        self.validate_parameters(d)?;
        validate_sigma(sigma0, d)?;
        if coords.iter().any(|v| !v.is_finite()) {
            return Err(NonlinearFbsdeError::NonFinite("slice coordinates"));
        }
        let (u, z) = if let Some(tt) = &self.tensor_train {
            let rep = tt.eval_value_delta_gamma(coords)?;
            (rep.value, sigma_t_mul(sigma0, &rep.delta))
        } else {
            eval_parametric_slice_u_and_z(self, coords, sigma0)
        };
        if !u.is_finite() || z.iter().any(|v| !v.is_finite()) {
            return Err(NonlinearFbsdeError::NonFinite("slice evaluation"));
        }
        Ok((u, z))
    }

    pub(crate) fn eval_u_z_hess_brownian(
        &self,
        coords: &[f64],
        sigma0: &[Vec<f64>],
    ) -> Result<SliceEvalHess, NonlinearFbsdeError> {
        let d = coords.len();
        let (u, grad, hx) = if let Some(tt) = &self.tensor_train {
            let r = tt.eval_value_delta_gamma(coords)?;
            (r.value, r.delta, r.cross_gamma)
        } else {
            self.basis.eval_u_grad_hess_f64(coords, &self.theta)
        };
        let mut hw = vec![vec![0.0_f64; d]; d];
        for a in 0..d {
            for b in a..d {
                let v: f64 = (a..d)
                    .map(|i| sigma0[i][a] * (b..d).map(|j| hx[i][j] * sigma0[j][b]).sum::<f64>())
                    .sum();
                (hw[a][b], hw[b][a]) = (v, v);
            }
        }
        Ok((u, sigma_t_mul(sigma0, &grad), hw))
    }
}

fn eval_parametric_slice_u_and_z(
    slice: &DbdpSlicePolicy,
    coords: &[f64],
    sigma0: &[Vec<f64>],
) -> (f64, Vec<f64>) {
    let (d, b_dim) = (coords.len(), slice.basis.len());
    let (mut phi, mut gx, mut gu) = (vec![0.0; b_dim], vec![0.0; b_dim * d], vec![0.0; d]);
    slice.basis.eval_val_and_grad_f64(coords, &mut phi, &mut gx);
    let u = eval_linear_u_z_real(&slice.theta, &phi, &gx, &mut gu);
    (u, sigma_t_mul(sigma0, &gu))
}

/// Complete output of the primary `DBDP` backward solver.
#[derive(Clone, Debug)]
pub struct DbdpSolution {
    pub y0: f64,
    pub continuation_y0: f64,
    pub z0: Vec<f64>,
    pub dim: usize,
    pub n_steps: usize,
    pub times: Vec<f64>,
    pub anchor: Vec<f64>,
    pub sigma0: Vec<Vec<f64>>,
    pub inv_sigma0_ones: Vec<f64>,
    pub slices: Vec<DbdpSlicePolicy>,
    pub max_stationarity_residual: f64,
    pub total_newton_iters: usize,
}

impl DbdpSolution {
    /// Validate that every public field and slice policy in this solution matches `problem`.
    pub fn validate_for_problem(
        &self,
        problem: &NonlinearFbsdeProblem,
    ) -> Result<(), NonlinearFbsdeError> {
        let (d, n_steps, is_gbm) = (
            problem.forward_sde.dim(),
            problem.n_steps,
            problem.forward_sde.is_gbm(),
        );
        if self.dim != d {
            return Err(fbsde_dim_err(d, self.dim, "DbdpSolution.dim"));
        }
        if self.n_steps != n_steps {
            return Err(fbsde_dim_err(n_steps, self.n_steps, "DbdpSolution.n_steps"));
        }
        if !self.y0.is_finite() || !self.continuation_y0.is_finite() {
            return Err(NonlinearFbsdeError::NonFinite("DbdpSolution.y0"));
        }
        if !self.max_stationarity_residual.is_finite() || self.max_stationarity_residual < 0. {
            return Err(fbsde_invalid("invalid DbdpSolution stationarity residual"));
        }
        if self.z0.len() != d {
            return Err(fbsde_dim_err(d, self.z0.len(), "DbdpSolution.z0"));
        }
        if self.z0.iter().any(|v| !v.is_finite()) {
            return Err(NonlinearFbsdeError::NonFinite("DbdpSolution.z0"));
        }
        let dt = super::validate_time_grid(problem.maturity, n_steps, d)?;
        if self.times.len() != n_steps + 1 {
            return Err(fbsde_dim_err(
                n_steps + 1,
                self.times.len(),
                "DbdpSolution.times",
            ));
        }
        if self.times.iter().any(|v| !v.is_finite()) {
            return Err(NonlinearFbsdeError::NonFinite("DbdpSolution.times"));
        }
        if self.times.iter().enumerate().any(|(i, &t)| {
            let target = if i == n_steps {
                problem.maturity
            } else {
                i as f64 * dt
            };
            (t - target).abs() > 4.0 * f64::EPSILON * target
        }) {
            return Err(fbsde_invalid(
                "DbdpSolution.times must match the problem grid",
            ));
        }
        if self.anchor.len() != d {
            return Err(fbsde_dim_err(d, self.anchor.len(), "DbdpSolution.anchor"));
        }
        if self
            .anchor
            .iter()
            .any(|&v| !v.is_finite() || (is_gbm && v <= 0.0))
        {
            return Err(fbsde_invalid(
                "DbdpSolution.anchor must be finite (and > 0 for GBM)",
            ));
        }
        validate_sigma(&self.sigma0, d)?;
        if self
            .sigma0
            .iter()
            .enumerate()
            .any(|(i, row)| row[i] <= 0. || row[i + 1..].iter().any(|&v| v != 0.))
        {
            return Err(fbsde_invalid("invalid DbdpSolution diffusion factor"));
        }
        if self.inv_sigma0_ones.len() != d {
            return Err(fbsde_dim_err(
                d,
                self.inv_sigma0_ones.len(),
                "DbdpSolution.inv_sigma0_ones",
            ));
        }
        if self.inv_sigma0_ones.iter().any(|v| !v.is_finite()) {
            return Err(NonlinearFbsdeError::NonFinite(
                "DbdpSolution.inv_sigma0_ones",
            ));
        }
        let exp_slices = n_steps.saturating_sub(1);
        if self.slices.len() != exp_slices {
            return Err(fbsde_dim_err(
                exp_slices,
                self.slices.len(),
                "DbdpSolution.slices",
            ));
        }
        for sl in &self.slices {
            sl.validate_parameters(d)?;
            if !sl.stationarity_residual.is_finite() || sl.stationarity_residual < 0. {
                return Err(fbsde_invalid(
                    "invalid DbdpSlicePolicy stationarity residual",
                ));
            }
            if let Some(tt) = &sl.tensor_train {
                tt.validate_structure_and_inputs(&self.anchor)
                    .map_err(|_| fbsde_invalid("DbdpSlicePolicy.tensor_train invalid"))?;
            }
        }
        Ok(())
    }

    pub fn eval_slice_u_and_z(
        &self,
        step: usize,
        coords: &[f64],
    ) -> Result<(f64, Vec<f64>), NonlinearFbsdeError> {
        if coords.len() != self.dim {
            return Err(fbsde_dim_err(self.dim, coords.len(), "slice coordinates"));
        }
        if step == 0 {
            if self.z0.len() != self.dim {
                return Err(fbsde_dim_err(self.dim, self.z0.len(), "DbdpSolution.z0"));
            }
            if !self.continuation_y0.is_finite()
                || coords.iter().chain(&self.z0).any(|v| !v.is_finite())
            {
                return Err(NonlinearFbsdeError::NonFinite("initial slice evaluation"));
            }
            Ok((self.continuation_y0, self.z0.clone()))
        } else if step <= self.slices.len() {
            self.slices[step - 1].eval_u_and_z(coords, &self.sigma0)
        } else {
            Err(fbsde_invalid(format!("slice {step} out of bounds")))
        }
    }

    pub(crate) fn eval_slice_u_z_hess_brownian(
        &self,
        step: usize,
        coords: &[f64],
    ) -> Result<SliceEvalHess, NonlinearFbsdeError> {
        if step == 0 {
            let hw0 = match self.slices.first() {
                Some(s1) => s1.eval_u_z_hess_brownian(coords, &self.sigma0)?.2,
                None => vec![vec![0.0; self.dim]; self.dim],
            };
            Ok((self.continuation_y0, self.z0.clone(), hw0))
        } else if step <= self.slices.len() {
            self.slices[step - 1].eval_u_z_hess_brownian(coords, &self.sigma0)
        } else {
            Err(fbsde_invalid(format!("slice {step} out of bounds")))
        }
    }
}

#[inline]
fn eval_linear_u_z_real<T: Real>(theta: &[T], phi_p: &[T], psi_p: &[T], z_out: &mut [T]) -> T {
    let d = z_out.len();
    z_out.fill(T::zero());
    let mut u = T::zero();
    for (b, &tb) in theta.iter().enumerate() {
        u += tb * phi_p[b];
        for j in 0..d {
            z_out[j] += tb * psi_p[b * d + j];
        }
    }
    u
}

#[inline]
pub(crate) fn blend_realized_obstacle_real<T: Real>(
    v_cont: T,
    u_hat: T,
    lo: Option<T>,
    hi: Option<T>,
    obs_eps: f64,
    itm_only: bool,
) -> T {
    if obs_eps <= 0.0 {
        if let Some(l) = lo
            && (!itm_only || l.val() > 0.0)
            && l.val() >= u_hat.val()
        {
            return l;
        }
        if let Some(h) = hi
            && u_hat.val() >= h.val()
        {
            return h;
        }
        return v_cont;
    }
    let w_lo = lo.map_or(T::zero(), |l| smooth_pos_and_d1_real(l - u_hat, obs_eps).1);
    let w_hi = hi.map_or(T::zero(), |h| {
        smooth_pos_and_d1_real(u_hat - h, obs_eps).1 * (T::one() - w_lo)
    });
    let mut out = v_cont * (T::one() - w_lo - w_hi);
    if let Some(l) = lo {
        out += l * w_lo;
    }
    if let Some(h) = hi {
        out += h * w_hi;
    }
    out
}

#[inline]
fn apply_t0_obstacle_real<T: Real>(mut y: T, lo: Option<T>, hi: Option<T>, eps: f64) -> T {
    if let Some(l) = lo {
        y = if eps > 0.0 {
            l + smooth_pos_and_d1_real(y - l, eps).0
        } else {
            y.max_val(l)
        };
    }
    if let Some(h) = hi {
        y = if eps > 0.0 {
            h - smooth_pos_and_d1_real(h - y, eps).0
        } else {
            y.min_val(h)
        };
    }
    y
}

fn build_phi_psi_real_with_stats<T: Real>(
    basis: &SliceBasis,
    coords_k: &[Vec<T>],
    mean: &[T],
    inv_std: &[T],
    sigma0: &[Vec<T>],
) -> (Vec<T>, Vec<T>) {
    let (n_p, b_dim, d) = (coords_k.len(), basis.len(), sigma0.len());
    let (mut phi, mut psi, mut gx) = (
        vec![T::zero(); n_p * b_dim],
        vec![T::zero(); n_p * b_dim * d],
        vec![T::zero(); b_dim * d],
    );
    for p in 0..n_p {
        basis.eval_val_and_grad_real_with_stats(
            &coords_k[p],
            mean,
            inv_std,
            &mut phi[p * b_dim..(p + 1) * b_dim],
            &mut gx,
        );
        let psi_p = &mut psi[p * b_dim * d..(p + 1) * b_dim * d];
        for b in 0..b_dim {
            for j in 0..d {
                psi_p[b * d + j] = (j..d).fold(T::zero(), |a, i| a + sigma0[i][j] * gx[b * d + i]);
            }
        }
    }
    (phi, psi)
}

fn build_k0_phi_psi_real<T: Real>(n_p: usize, d: usize) -> (Vec<T>, Vec<T>) {
    let b0 = 1 + d;
    let (mut phi0, mut psi0) = (vec![T::zero(); n_p * b0], vec![T::zero(); n_p * b0 * d]);
    for p in 0..n_p {
        phi0[p * b0] = T::one();
        for j in 0..d {
            psi0[p * b0 * d + (1 + j) * d + j] = T::one();
        }
    }
    (phi0, psi0)
}

struct SliceNewtonCtx<'a> {
    driver: &'a FbsdeDriverSpec,
    inv_w: &'a [f64],
    dt: f64,
    d: usize,
    ridge: f64,
    tol: f64,
    max_iters: usize,
}

struct SliceNewtonSolution {
    theta: Vec<f64>,
    jac: DMatrix<f64>,
    fobj: f64,
    res_inf: f64,
    converged: bool,
    iters: usize,
}

fn solve_dbdp_slice_newton(
    ctx: &SliceNewtonCtx<'_>,
    v_next: &[f64],
    phi_all: &[f64],
    psi_all: &[f64],
    dw_k: &[Vec<f64>],
    b_dim: usize,
) -> Result<SliceNewtonSolution, NonlinearFbsdeError> {
    let (d, dt, ridge, tol) = (ctx.d, ctx.dt, ctx.ridge, ctx.tol);
    let (n_p, inv_p) = (v_next.len(), 1.0 / (v_next.len() as f64));
    let mut a_all = vec![0.0_f64; n_p * b_dim];
    let (mut ata, mut aty) = (
        DMatrix::<f64>::zeros(b_dim, b_dim),
        DVector::<f64>::zeros(b_dim),
    );
    for p in 0..n_p {
        let (phi_p, psi_p, dw_p) = (
            &phi_all[p * b_dim..(p + 1) * b_dim],
            &psi_all[p * b_dim * d..(p + 1) * b_dim * d],
            &dw_k[p],
        );
        let a_p = &mut a_all[p * b_dim..(p + 1) * b_dim];
        for b in 0..b_dim {
            a_p[b] = phi_p[b] + dot_f64(&psi_p[b * d..(b + 1) * d], dw_p);
        }
        for r in 0..b_dim {
            let ar = a_p[r] * inv_p;
            aty[r] += ar * v_next[p];
            for c in r..b_dim {
                ata[(r, c)] += ar * a_p[c];
            }
        }
    }
    for r in 0..b_dim {
        ata[(r, r)] += ridge;
        for c in (r + 1)..b_dim {
            ata[(c, r)] = ata[(r, c)];
        }
    }
    let mut theta: Vec<f64> = solve_spd_cholesky(&ata, &aty)?.iter().copied().collect();

    let eval_slice = |th: &[f64], need_h: bool, exact_h: bool| {
        let (mut obj, mut grad) = (0.0_f64, DVector::<f64>::zeros(b_dim));
        let h_sz = if need_h { b_dim } else { 0 };
        let mut hess = DMatrix::<f64>::zeros(h_sz, h_sz);
        let (mut z_p, mut df_dz, mut g_p) = (vec![0.0; d], vec![0.0; d], vec![0.0; b_dim]);
        for p in 0..n_p {
            let (phi_p, psi_p, a_p) = (
                &phi_all[p * b_dim..(p + 1) * b_dim],
                &psi_all[p * b_dim * d..(p + 1) * b_dim * d],
                &a_all[p * b_dim..(p + 1) * b_dim],
            );
            let u_p = eval_linear_u_z_real(th, phi_p, psi_p, &mut z_p);
            let (fv, df_dy) = ctx
                .driver
                .eval_val_and_grad_f64(u_p, &z_p, ctx.inv_w, &mut df_dz);
            let r_p = dot_f64(th, a_p) - fv * dt - v_next[p];
            if !r_p.is_finite() {
                return Err(NonlinearFbsdeError::NonFinite("DBDP path residual"));
            }
            obj += inv_p * r_p * r_p;
            let fy = -df_dy * dt;
            for b in 0..b_dim {
                g_p[b] = a_p[b] + fy * phi_p[b] - dt * dot_f64(&psi_p[b * d..(b + 1) * d], &df_dz);
                grad[b] += inv_p * r_p * g_p[b];
            }
            if need_h {
                for r in 0..b_dim {
                    let wr = inv_p * g_p[r];
                    for c in 0..b_dim {
                        hess[(r, c)] += wr * g_p[c];
                    }
                }
                if exact_h {
                    ctx.driver.accum_stationarity_hessian_correction(
                        u_p,
                        &z_p,
                        ctx.inv_w,
                        inv_p * r_p * dt,
                        phi_p,
                        psi_p,
                        &mut hess,
                    );
                }
            }
        }
        for b in 0..b_dim {
            obj += ridge * th[b] * th[b];
            grad[b] += ridge * th[b];
            if need_h {
                hess[(b, b)] += ridge;
            }
        }
        if !obj.is_finite()
            || grad.iter().any(|v| !v.is_finite())
            || (need_h && hess.iter().any(|v| !v.is_finite()))
        {
            return Err(NonlinearFbsdeError::NonFinite("DBDP slice objective"));
        }
        Ok((obj, grad, hess))
    };

    let (mut iters, mut cand) = (0usize, vec![0.0_f64; b_dim]);
    for iter in 0..ctx.max_iters {
        iters = iter + 1;
        let use_ex = iter >= 2;
        let (obj, grad, h_mat) = eval_slice(&theta, true, use_ex)?;
        let grad_inf = grad.abs().max();
        if grad_inf <= tol * (1.0 + obj.sqrt()) {
            break;
        }
        let neg_g = -&grad;
        let step_dir = match solve_spd_cholesky(&h_mat, &neg_g) {
            Ok(dir) if !use_ex || grad.dot(&dir) < 0.0 => dir,
            _ => solve_spd_cholesky(&eval_slice(&theta, true, false)?.2, &neg_g)?,
        };
        let (gd, mut alpha, mut ok) = (grad.dot(&step_dir), 1.0_f64, false);
        for _ in 0..16 {
            for b in 0..b_dim {
                cand[b] = theta[b] + alpha * step_dir[b];
            }
            if let Ok((co, cg, _)) = eval_slice(&cand, false, false)
                && (co <= obj + 2e-4 * alpha * gd
                    || (co <= obj + 1e-12 * (1.0 + obj) && cg.abs().max() < 0.5 * grad_inf))
            {
                theta.copy_from_slice(&cand);
                ok = true;
                break;
            }
            alpha *= 0.5;
        }
        if !ok {
            break;
        }
    }
    let (fobj, fg, fj) = eval_slice(&theta, true, true)?;
    let res_inf = fg.abs().max();
    let converged = fobj.is_finite() && res_inf.is_finite() && res_inf <= tol * (1.0 + fobj.sqrt());
    Ok(SliceNewtonSolution {
        theta,
        jac: fj,
        fobj,
        res_inf,
        converged,
        iters,
    })
}

/// Solve the coupled $(Y_t, Z_t)$ nonlinear / doubly-reflected FBSDE using primary analytic-gradient `DBDP`.
pub fn try_solve_dbdp(
    problem: &NonlinearFbsdeProblem,
    config: &DbdpConfig,
) -> Result<DbdpSolution, NonlinearFbsdeError> {
    problem.validate()?;
    config.validate(problem.forward_sde.dim())?;
    let paths = simulate_fbsde_paths(
        &problem.forward_sde,
        problem.maturity,
        problem.n_steps,
        config.n_paths,
        config.antithetic,
        config.seed,
    )?;
    Ok(solve_dbdp_on_paths(problem, config, &paths, false)?.0)
}

pub(crate) fn solve_dbdp_on_paths(
    problem: &NonlinearFbsdeProblem,
    config: &DbdpConfig,
    paths: &SimulatedFbsdePaths,
    capture_jacs: bool,
) -> Result<(DbdpSolution, Vec<DMatrix<f64>>), NonlinearFbsdeError> {
    let (d, n_steps, n_p) = (paths.dim, paths.n_steps, paths.n_paths);
    let itm_only = problem.use_itm_only_exercise(config.payoff_smoothing_eps);
    let mut v_curr: Vec<f64> = (0..n_p)
        .map(|p| {
            problem
                .terminal_payoff
                .eval_f64(&paths.states[n_steps][p], config.payoff_smoothing_eps)
        })
        .collect();
    if v_curr.iter().any(|v| !v.is_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("DBDP terminal payoff"));
    }

    let mut slices = Vec::with_capacity(n_steps.saturating_sub(1));
    let mut jacs = Vec::with_capacity(if capture_jacs { n_steps } else { 0 });
    let (mut max_res, mut total_iters, mut df_dz, mut z_p) =
        (0.0_f64, 0usize, vec![0.0; d], vec![0.0; d]);
    let smooth_c2 = problem.driver.is_smooth_c2();
    let check_slice_convergence =
        |slice_idx: usize, sol: &SliceNewtonSolution| -> Result<(), NonlinearFbsdeError> {
            if (capture_jacs || smooth_c2) && !sol.converged {
                return Err(NonlinearFbsdeError::ConvergenceFailure(format!(
                    "DBDP slice {slice_idx} Newton stationarity unconverged (res={:.3e})",
                    sol.res_inf
                )));
            }
            if !smooth_c2
                && sol.iters == config.max_newton_iters
                && sol.res_inf > config.newton_tol.max(1e-2) * (1.0 + sol.fobj.sqrt())
            {
                return Err(NonlinearFbsdeError::ConvergenceFailure(format!(
                    "DBDP slice {slice_idx} nonsmooth Newton diverged (res={:.3e})",
                    sol.res_inf
                )));
            }
            Ok(())
        };

    for k in (1..n_steps).rev() {
        let basis = SliceBasis::fit_from_coords(config.basis, &paths.coords[k], k)?;
        let (b_dim, (mean, inv_std)) = (basis.len(), basis.mean_and_inv_std());
        let (phi_all, psi_all) =
            build_phi_psi_real_with_stats(&basis, &paths.coords[k], mean, inv_std, &paths.sigma0);
        let nctx = SliceNewtonCtx {
            driver: &problem.driver,
            inv_w: &paths.inv_sigma0_ones,
            dt: paths.dts[k],
            d,
            ridge: config.ridge_lambda,
            tol: config.newton_tol,
            max_iters: config.max_newton_iters,
        };
        let slice_sol =
            solve_dbdp_slice_newton(&nctx, &v_curr, &phi_all, &psi_all, &paths.dw[k], b_dim)?;
        check_slice_convergence(k, &slice_sol)?;
        let SliceNewtonSolution {
            theta,
            jac,
            res_inf,
            iters,
            ..
        } = slice_sol;
        max_res = max_res.max(res_inf);
        total_iters += iters;
        if capture_jacs {
            jacs.push(jac);
        }

        let tt = match config.basis {
            FbsdeBasisKind::ChebyshevTensorTrain {
                degree,
                max_rank,
                tolerance,
                domain_sigmas,
            } => {
                let lo: Vec<f64> = (0..d)
                    .map(|i| mean[i] - domain_sigmas / inv_std[i])
                    .collect();
                let hi: Vec<f64> = (0..d)
                    .map(|i| mean[i] + domain_sigmas / inv_std[i])
                    .collect();
                let tt_cfg = ChebyshevTtConfig {
                    degree,
                    max_rank,
                    tolerance,
                };
                Some(ChebyshevTensorTrain::<f64>::from_function(
                    &lo,
                    &hi,
                    &tt_cfg,
                    |x| {
                        let (mut phi, mut gx) = (vec![0.0; b_dim], vec![0.0; b_dim * d]);
                        basis.eval_val_and_grad_f64(x, &mut phi, &mut gx);
                        dot_f64(&phi, &theta)
                    },
                )?)
            }
            _ => None,
        };

        let (dt_k, mut v_next) = (paths.dts[k], vec![0.0_f64; n_p]);
        for p in 0..n_p {
            let u_p = if let Some(t) = &tt {
                let r = t.eval_value_delta_gamma(&paths.coords[k][p])?;
                z_p = sigma_t_mul(&paths.sigma0, &r.delta);
                r.value
            } else {
                let (pp, ps) = (
                    &phi_all[p * b_dim..(p + 1) * b_dim],
                    &psi_all[p * b_dim * d..(p + 1) * b_dim * d],
                );
                eval_linear_u_z_real(&theta, pp, ps, &mut z_p)
            };
            let (fv, _) =
                problem
                    .driver
                    .eval_val_and_grad_f64(u_p, &z_p, &paths.inv_sigma0_ones, &mut df_dz);
            let (lo, hi) = problem.obstacle.eval_bounds_f64(
                k,
                &paths.states[k][p],
                config.payoff_smoothing_eps,
            )?;
            v_next[p] = blend_realized_obstacle_real(
                v_curr[p] + fv * dt_k - dot_f64(&z_p, &paths.dw[k][p]),
                u_p,
                lo,
                hi,
                config.obstacle_smoothing_eps,
                itm_only,
            );
        }
        v_curr = v_next;
        slices.push(DbdpSlicePolicy {
            basis,
            theta,
            tensor_train: tt,
            stationarity_residual: res_inf,
            newton_iters: iters,
        });
    }

    let (phi0, psi0) = build_k0_phi_psi_real::<f64>(n_p, d);
    let nctx0 = SliceNewtonCtx {
        driver: &problem.driver,
        inv_w: &paths.inv_sigma0_ones,
        dt: paths.dts[0],
        d,
        ridge: 0.0,
        tol: config.newton_tol,
        max_iters: config.max_newton_iters,
    };
    let slice_sol0 = solve_dbdp_slice_newton(&nctx0, &v_curr, &phi0, &psi0, &paths.dw[0], 1 + d)?;
    check_slice_convergence(0, &slice_sol0)?;
    let SliceNewtonSolution {
        theta: theta0,
        jac: jac0,
        res_inf: res0,
        iters: iters0,
        ..
    } = slice_sol0;
    if capture_jacs {
        jacs.push(jac0);
        jacs.reverse();
    }
    slices.reverse();
    let (cy0, z0) = (theta0[0], theta0[1..].to_vec());
    let (lo0, hi0) =
        problem
            .obstacle
            .eval_bounds_f64(0, &paths.states[0][0], config.payoff_smoothing_eps)?;
    Ok((
        DbdpSolution {
            y0: apply_t0_obstacle_real(cy0, lo0, hi0, config.obstacle_smoothing_eps),
            continuation_y0: cy0,
            z0,
            dim: d,
            n_steps,
            times: paths.times.clone(),
            anchor: paths.anchor.clone(),
            sigma0: paths.sigma0.clone(),
            inv_sigma0_ones: paths.inv_sigma0_ones.clone(),
            slices,
            max_stationarity_residual: max_res.max(res0),
            total_newton_iters: total_iters + iters0,
        },
        jacs,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenderDenkConfig {
    pub basis: FbsdeBasisKind,
    pub n_paths: usize,
    pub ridge_lambda: f64,
    pub implicit_tol: f64,
    pub max_implicit_iters: usize,
    pub antithetic: bool,
    pub seed: u64,
    pub payoff_smoothing_eps: f64,
}

impl Default for BenderDenkConfig {
    fn default() -> Self {
        Self {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 3 },
            n_paths: 4096,
            ridge_lambda: 1e-6,
            implicit_tol: 1e-12,
            max_implicit_iters: 20,
            antithetic: true,
            seed: 42,
            payoff_smoothing_eps: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BenderDenkSolution {
    pub y0: f64,
    pub continuation_y0: f64,
    pub z0: Vec<f64>,
    pub dim: usize,
    pub n_steps: usize,
    pub max_implicit_residual: f64,
}

fn solve_scalar_implicit_euler_f64(
    driver: &FbsdeDriverSpec,
    m_rhs: f64,
    z: &[f64],
    inv_w: &[f64],
    dt: f64,
    tol: f64,
    max_iters: usize,
) -> Result<(f64, f64, f64), NonlinearFbsdeError> {
    let (mut df_dz, mut u) = (vec![0.0; z.len()], m_rhs);
    let scale = tol * (1.0 + m_rhs.abs());
    for _ in 0..max_iters {
        let (fv, df_dy) = driver.eval_val_and_grad_f64(u, z, inv_w, &mut df_dz);
        let res = u - fv * dt - m_rhs;
        if !res.is_finite() {
            return Err(NonlinearFbsdeError::NonFinite("implicit Euler"));
        }
        if res.abs() <= scale {
            return Ok((u, fv, res.abs()));
        }
        let denom = 1.0 - df_dy * dt;
        if !denom.is_finite() || denom <= 1e-12 {
            return Err(NonlinearFbsdeError::ConvergenceFailure(
                "implicit Euler".into(),
            ));
        }
        u -= res / denom;
    }
    let (fv, _) = driver.eval_val_and_grad_f64(u, z, inv_w, &mut df_dz);
    let final_res = (u - fv * dt - m_rhs).abs();
    if !u.is_finite() || !fv.is_finite() || !final_res.is_finite() {
        return Err(NonlinearFbsdeError::NonFinite("implicit Euler"));
    }
    if final_res <= scale {
        Ok((u, fv, final_res))
    } else {
        Err(NonlinearFbsdeError::ConvergenceFailure(format!(
            "implicit Euler unconverged after {max_iters} iterations (res={final_res:.3e})"
        )))
    }
}

/// Secondary Bender--Denk (2007) centered martingale projection + implicit backward Euler solver.
pub fn try_solve_bender_denk(
    problem: &NonlinearFbsdeProblem,
    config: &BenderDenkConfig,
) -> Result<BenderDenkSolution, NonlinearFbsdeError> {
    problem.validate()?;
    let d = problem.forward_sde.dim();
    config.basis.validate(d)?;
    if config.n_paths < 8
        || !config.ridge_lambda.is_finite()
        || config.ridge_lambda < 0.0
        || !config.implicit_tol.is_finite()
        || config.implicit_tol <= 0.0
        || config.max_implicit_iters == 0
        || !is_valid_smoothing_eps(config.payoff_smoothing_eps)
    {
        return Err(fbsde_invalid("invalid BenderDenkConfig"));
    }
    let paths = simulate_fbsde_paths(
        &problem.forward_sde,
        problem.maturity,
        problem.n_steps,
        config.n_paths,
        config.antithetic,
        config.seed,
    )?;
    let (n_steps, n_p, inv_p) = (paths.n_steps, paths.n_paths, 1.0 / (paths.n_paths as f64));
    let itm_only = problem.use_itm_only_exercise(config.payoff_smoothing_eps);
    let mut v_curr: Vec<f64> = (0..n_p)
        .map(|p| {
            problem
                .terminal_payoff
                .eval_f64(&paths.states[n_steps][p], config.payoff_smoothing_eps)
        })
        .collect();
    if v_curr.iter().any(|v| !v.is_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("BenderDenk terminal payoff"));
    }
    let mut max_res = 0.0_f64;

    for k in (1..n_steps).rev() {
        let basis = SliceBasis::fit_from_coords(config.basis, &paths.coords[k], k)?;
        let b_dim = basis.len();
        let (mut phi_all, mut gx) = (vec![0.0; n_p * b_dim], vec![0.0; b_dim * d]);
        let (mut gram, mut rhs_m) = (
            DMatrix::<f64>::zeros(b_dim, b_dim),
            DVector::<f64>::zeros(b_dim),
        );
        for p in 0..n_p {
            let phi_p = &mut phi_all[p * b_dim..(p + 1) * b_dim];
            basis.eval_val_and_grad_f64(&paths.coords[k][p], phi_p, &mut gx);
            for r in 0..b_dim {
                let pr = inv_p * phi_p[r];
                rhs_m[r] += pr * v_curr[p];
                for c in r..b_dim {
                    gram[(r, c)] += pr * phi_p[c];
                }
            }
        }
        for r in 0..b_dim {
            gram[(r, r)] += config.ridge_lambda;
            for c in (r + 1)..b_dim {
                gram[(c, r)] = gram[(r, c)];
            }
        }
        let chol = gram.clone().cholesky();
        let solve_g = |rhs: &DVector<f64>| {
            chol.as_ref()
                .map_or_else(|| solve_spd_cholesky(&gram, rhs), |c| Ok(c.solve(rhs)))
        };
        let alpha = solve_g(&rhs_m)?;
        let m_hat: Vec<f64> = (0..n_p)
            .map(|p| dot_f64(&phi_all[p * b_dim..(p + 1) * b_dim], alpha.as_slice()))
            .collect();
        let (inv_dt, mut z_hat) = (1.0 / paths.dts[k], vec![vec![0.0; d]; n_p]);
        for j in 0..d {
            let mut rhs_z = DVector::<f64>::zeros(b_dim);
            for p in 0..n_p {
                let tgt = (v_curr[p] - m_hat[p]) * paths.dw[k][p][j] * inv_dt;
                for r in 0..b_dim {
                    rhs_z[r] += inv_p * phi_all[p * b_dim + r] * tgt;
                }
            }
            let beta = solve_g(&rhs_z)?;
            for p in 0..n_p {
                z_hat[p][j] = dot_f64(&phi_all[p * b_dim..(p + 1) * b_dim], beta.as_slice());
            }
        }
        let (dt_k, mut v_next) = (paths.dts[k], vec![0.0_f64; n_p]);
        for p in 0..n_p {
            let (u_p, fv, ir) = solve_scalar_implicit_euler_f64(
                &problem.driver,
                m_hat[p],
                &z_hat[p],
                &paths.inv_sigma0_ones,
                dt_k,
                config.implicit_tol,
                config.max_implicit_iters,
            )?;
            max_res = max_res.max(ir);
            let (lo, hi) = problem.obstacle.eval_bounds_f64(
                k,
                &paths.states[k][p],
                config.payoff_smoothing_eps,
            )?;
            v_next[p] = blend_realized_obstacle_real(
                v_curr[p] + fv * dt_k - dot_f64(&z_hat[p], &paths.dw[k][p]),
                u_p,
                lo,
                hi,
                0.0,
                itm_only,
            );
        }
        v_curr = v_next;
    }
    let (m0, inv_dt0) = (v_curr.iter().sum::<f64>() * inv_p, 1.0 / paths.dts[0]);
    let mut z0 = vec![0.0; d];
    for p in 0..n_p {
        let diff = (v_curr[p] - m0) * inv_p * inv_dt0;
        for j in 0..d {
            z0[j] += diff * paths.dw[0][p][j];
        }
    }
    let (cy0, _, imp0) = solve_scalar_implicit_euler_f64(
        &problem.driver,
        m0,
        &z0,
        &paths.inv_sigma0_ones,
        paths.dts[0],
        config.implicit_tol,
        config.max_implicit_iters,
    )?;
    let (lo0, hi0) =
        problem
            .obstacle
            .eval_bounds_f64(0, &paths.states[0][0], config.payoff_smoothing_eps)?;
    Ok(BenderDenkSolution {
        y0: apply_t0_obstacle_real(cy0, lo0, hi0, 0.0),
        continuation_y0: cy0,
        z0,
        dim: d,
        n_steps,
        max_implicit_residual: max_res.max(imp0),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearFbsdeIftSpec<T: Real = f64> {
    pub spots: Vec<T>,
    pub drifts: Vec<T>,
    pub dividends: Vec<T>,
    pub vols: Vec<T>,
    pub corr: Vec<Vec<T>>,
    pub maturity: T,
    pub driver: FbsdeDriverReal<T>,
    pub terminal_payoff: FbsdePayoffKind,
    pub obstacle: FbsdeObstacleSpec,
    pub basis: FbsdeBasisKind,
    pub n_steps: usize,
    pub n_paths: usize,
    pub ridge_lambda: f64,
    pub newton_tol: f64,
    pub max_newton_iters: usize,
    pub svd_rel_tol: f64,
    pub payoff_smoothing_eps: f64,
    pub obstacle_smoothing_eps: f64,
    pub antithetic: bool,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearFbsdeIftReport<T: Real = f64> {
    pub y0: T,
    pub continuation_y0: T,
    pub z0: Vec<T>,
    pub max_stationarity_residual: f64,
    pub max_jacobian_condition: f64,
}

struct IftSliceCtx<'a, T: Real> {
    driver: &'a FbsdeDriverReal<T>,
    inv_w: &'a [T],
    dt: T,
    d: usize,
    passes: usize,
    ridge: f64,
}

fn lift_slice_theta_real<T: Real>(
    ctx: &IftSliceCtx<'_, T>,
    v_next: &[T],
    phi_all: &[T],
    psi_all: &[T],
    dw_k: &[Vec<T>],
    theta_star: &[f64],
    j_inv: &DMatrix<f64>,
) -> Result<Vec<T>, NonlinearFbsdeError> {
    let (d, dt) = (ctx.d, ctx.dt);
    let (n_p, b_dim, inv_p) = (v_next.len(), theta_star.len(), 1.0 / (v_next.len() as f64));
    let mut theta_t: Vec<T> = theta_star.iter().copied().map(T::from_f64).collect();
    let (mut z_p, mut df_dz, mut a_p) = (
        vec![T::zero(); d],
        vec![T::zero(); d],
        vec![T::zero(); b_dim],
    );
    for _ in 0..ctx.passes {
        let mut grad = vec![T::zero(); b_dim];
        for p in 0..n_p {
            let (phi_p, psi_p, dw_p) = (
                &phi_all[p * b_dim..(p + 1) * b_dim],
                &psi_all[p * b_dim * d..(p + 1) * b_dim * d],
                &dw_k[p],
            );
            let u_p = eval_linear_u_z_real(&theta_t, phi_p, psi_p, &mut z_p);
            let mut a_dot = T::zero();
            for b in 0..b_dim {
                a_p[b] = phi_p[b] + (0..d).fold(T::zero(), |a, j| a + psi_p[b * d + j] * dw_p[j]);
                a_dot += theta_t[b] * a_p[b];
            }
            let (fv, df_dy) = ctx
                .driver
                .eval_val_and_grad_real(u_p, &z_p, ctx.inv_w, &mut df_dz);
            let (wr, fy) = ((a_dot - fv * dt - v_next[p]) * inv_p, -df_dy * dt);
            for b in 0..b_dim {
                let fz = (0..d).fold(T::zero(), |a, j| a + psi_p[b * d + j] * df_dz[j]);
                grad[b] += wr * (a_p[b] + fy * phi_p[b] - dt * fz);
            }
        }
        if ctx.ridge != 0.0 {
            for b in 0..b_dim {
                grad[b] += theta_t[b] * ctx.ridge;
            }
        }
        if grad.iter().any(|x| !x.all_lanes_finite()) {
            return Err(NonlinearFbsdeError::NonFinite("IFT grad"));
        }
        let gc: Vec<T> = grad.iter().map(|&v| v - T::from_f64(v.val())).collect();
        for i in 0..b_dim {
            let delta = (0..b_dim).fold(T::zero(), |a, j| a + gc[j] * j_inv[(i, j)]);
            let upd = theta_t[i] - delta;
            theta_t[i] = T::from_f64(theta_star[i]) + (upd - T::from_f64(upd.val()));
        }
    }
    Ok(theta_t)
}

/// Stepwise IFT differentiation of `DBDP` over `f64`/`Dual`/`Dual2`/`TapeVar` wrapped in [`TapeScope::rollback_on_err`].
pub fn try_solve_dbdp_ift<T: Real>(
    spec: &NonlinearFbsdeIftSpec<T>,
) -> Result<NonlinearFbsdeIftReport<T>, NonlinearFbsdeError> {
    TapeScope::rollback_on_err(|| try_solve_dbdp_ift_inner(spec))
}

fn try_solve_dbdp_ift_inner<T: Real>(
    spec: &NonlinearFbsdeIftSpec<T>,
) -> Result<NonlinearFbsdeIftReport<T>, NonlinearFbsdeError> {
    let d = spec.spots.len();
    if d == 0 {
        return Err(fbsde_invalid("NonlinearFbsdeIftSpec requires dim >= 1"));
    }
    if spec.drifts.len() != d {
        return Err(fbsde_dim_err(
            d,
            spec.drifts.len(),
            "NonlinearFbsdeIftSpec.drifts",
        ));
    }
    if spec.dividends.len() != d {
        return Err(fbsde_dim_err(
            d,
            spec.dividends.len(),
            "NonlinearFbsdeIftSpec.dividends",
        ));
    }
    if spec.vols.len() != d {
        return Err(fbsde_dim_err(
            d,
            spec.vols.len(),
            "NonlinearFbsdeIftSpec.vols",
        ));
    }
    if spec.corr.len() != d {
        return Err(fbsde_dim_err(
            d,
            spec.corr.len(),
            "NonlinearFbsdeIftSpec.corr",
        ));
    }
    if let Some(row) = spec.corr.iter().find(|r| r.len() != d) {
        return Err(fbsde_dim_err(
            d,
            row.len(),
            "NonlinearFbsdeIftSpec.corr row",
        ));
    }
    if matches!(spec.basis, FbsdeBasisKind::ChebyshevTensorTrain { .. }) {
        return Err(fbsde_invalid(
            "Stepwise IFT requires Hermite, Chebyshev, or CosineRFF basis",
        ));
    }
    let all_in = || {
        spec.spots
            .iter()
            .chain(&spec.drifts)
            .chain(&spec.dividends)
            .chain(&spec.vols)
            .chain(spec.corr.iter().flatten())
    };
    if !all_in().all(|x| x.all_lanes_finite())
        || !spec.maturity.all_lanes_finite()
        || !spec.driver.all_lanes_finite()
        || !spec.svd_rel_tol.is_finite()
        || spec.svd_rel_tol <= 0.0
    {
        return Err(fbsde_invalid("invalid or non-finite NonlinearFbsdeIftSpec"));
    }
    if (0..d).any(|i| spec.corr[i][i].has_nonzero_derivative_lanes()) {
        return Err(fbsde_invalid(
            "IFT correlation diagonal must be constant 1 without derivative lanes",
        ));
    }
    let vals = |v: &[T]| -> Vec<f64> { v.iter().map(|x| x.val()).collect() };
    let primal_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::GbmLogNormal {
            spots: vals(&spec.spots),
            drifts: vals(&spec.drifts),
            dividends: vals(&spec.dividends),
            vols: vals(&spec.vols),
            corr: spec.corr.iter().map(|r| vals(r)).collect(),
        },
        driver: spec.driver.to_primal(),
        terminal_payoff: spec.terminal_payoff.clone(),
        obstacle: spec.obstacle.clone(),
        maturity: spec.maturity.val(),
        n_steps: spec.n_steps,
    };
    let cfg = DbdpConfig {
        basis: spec.basis,
        n_paths: spec.n_paths,
        ridge_lambda: spec.ridge_lambda,
        newton_tol: spec.newton_tol,
        max_newton_iters: spec.max_newton_iters,
        antithetic: spec.antithetic,
        seed: spec.seed,
        payoff_smoothing_eps: spec.payoff_smoothing_eps,
        obstacle_smoothing_eps: spec.obstacle_smoothing_eps,
    };
    primal_prob.validate()?;
    cfg.validate(d)?;
    let paths = simulate_fbsde_paths(
        &primal_prob.forward_sde,
        primal_prob.maturity,
        primal_prob.n_steps,
        cfg.n_paths,
        cfg.antithetic,
        cfg.seed,
    )?;
    let (primal_sol, primal_jacs) = solve_dbdp_on_paths(&primal_prob, &cfg, &paths, true)?;
    let (mut j_invs, mut max_cond) = (Vec::with_capacity(spec.n_steps), 1.0_f64);
    for jac in &primal_jacs {
        let (inv, cond) = svd_guarded_invert_square(jac, spec.svd_rel_tol, "DBDP IFT")?;
        max_cond = max_cond.max(cond);
        j_invs.push(inv);
    }
    if !all_in().any(|x| x.has_nonzero_derivative_lanes())
        && !spec.maturity.has_nonzero_derivative_lanes()
        && !spec.driver.has_nonzero_derivative_lanes()
    {
        return Ok(NonlinearFbsdeIftReport {
            y0: T::from_f64(primal_sol.y0),
            continuation_y0: T::from_f64(primal_sol.continuation_y0),
            z0: primal_sol.z0.into_iter().map(T::from_f64).collect(),
            max_stationarity_residual: primal_sol.max_stationarity_residual,
            max_jacobian_condition: max_cond,
        });
    }

    let chol_t = cholesky_lower_generic_typed(&spec.corr)
        .map_err(|_| NonlinearFbsdeError::NotPositiveDefinite("IFT corr"))?;
    let mut sigma0_t = vec![vec![T::zero(); d]; d];
    for i in 0..d {
        for j in 0..=i {
            sigma0_t[i][j] = spec.vols[i] * chol_t[i][j];
        }
    }
    let inv_w_t = solve_lower_triangular_real(&sigma0_t, &vec![T::one(); d])?;
    let (n_steps, n_p, dt_t) = (
        spec.n_steps,
        spec.n_paths,
        spec.maturity / (spec.n_steps as f64),
    );
    let sqrt_dt_t = dt_t.sqrt();
    let drift_dt: Vec<T> = (0..d)
        .map(|i| (spec.drifts[i] - spec.dividends[i] - spec.vols[i] * spec.vols[i] * 0.5) * dt_t)
        .collect();
    let mut states_t = vec![vec![vec![T::zero(); d]; n_p]; n_steps + 1];
    let mut coords_t = vec![vec![vec![T::zero(); d]; n_p]; n_steps + 1];
    let mut dw_t = vec![vec![vec![T::zero(); d]; n_p]; n_steps];
    let (rng, mut z_buf) = (PhiloxRng::new(spec.seed), vec![0.0_f64; d]);
    for p in 0..n_p {
        states_t[0][p].copy_from_slice(&spec.spots);
        let (bp, sgn) = fbsde_antithetic_pair(p, spec.antithetic);
        for k in 0..n_steps {
            fill_philox_normals(&rng, bp, k, sgn, &mut z_buf)?;
            for j in 0..d {
                dw_t[k][p][j] = sqrt_dt_t * z_buf[j];
            }
            for i in 0..d {
                let diff = (0..=i).fold(T::zero(), |a, j| a + sigma0_t[i][j] * dw_t[k][p][j]);
                coords_t[k + 1][p][i] = coords_t[k][p][i] + drift_dt[i] + diff;
                states_t[k + 1][p][i] = super::gbm_level(spec.spots[i], coords_t[k + 1][p][i]);
            }
        }
    }

    let itm_only = primal_prob.use_itm_only_exercise(spec.payoff_smoothing_eps);
    let mut v_curr_t: Vec<T> = (0..n_p)
        .map(|p| {
            spec.terminal_payoff
                .eval_real(&states_t[n_steps][p], spec.payoff_smoothing_eps)
        })
        .collect();
    let mut ictx = IftSliceCtx {
        driver: &spec.driver,
        inv_w: &inv_w_t,
        dt: dt_t,
        d,
        passes: T::derivative_order().max(if T::needs_second_order() { 3 } else { 1 }),
        ridge: spec.ridge_lambda,
    };
    let (mut z_p_t, mut df_dz_t) = (vec![T::zero(); d], vec![T::zero(); d]);
    for k in (1..n_steps).rev() {
        let slice = &primal_sol.slices[k - 1];
        let b_dim = slice.basis.len();
        let (mean_t, inv_std_t) = compute_slice_stats_real(&coords_t[k]);
        let (phi_all, psi_all) = build_phi_psi_real_with_stats(
            &slice.basis,
            &coords_t[k],
            &mean_t,
            &inv_std_t,
            &sigma0_t,
        );
        let theta_t = lift_slice_theta_real(
            &ictx,
            &v_curr_t,
            &phi_all,
            &psi_all,
            &dw_t[k],
            &slice.theta,
            &j_invs[k],
        )?;
        let mut next_v = Vec::with_capacity(n_p);
        for p in 0..n_p {
            let u_p = eval_linear_u_z_real(
                &theta_t,
                &phi_all[p * b_dim..(p + 1) * b_dim],
                &psi_all[p * b_dim * d..(p + 1) * b_dim * d],
                &mut z_p_t,
            );
            let (fv, _) = spec
                .driver
                .eval_val_and_grad_real(u_p, &z_p_t, &inv_w_t, &mut df_dz_t);
            let z_dw = (0..d).fold(T::zero(), |a, j| a + z_p_t[j] * dw_t[k][p][j]);
            let (lo, hi) =
                spec.obstacle
                    .eval_bounds_real(k, &states_t[k][p], spec.payoff_smoothing_eps);
            next_v.push(blend_realized_obstacle_real(
                v_curr_t[p] + fv * dt_t - z_dw,
                u_p,
                lo,
                hi,
                spec.obstacle_smoothing_eps,
                itm_only,
            ));
        }
        v_curr_t = next_v;
    }

    let (phi0, psi0) = build_k0_phi_psi_real::<T>(n_p, d);
    let th0_star: Vec<f64> = std::iter::once(primal_sol.continuation_y0)
        .chain(primal_sol.z0.iter().copied())
        .collect();
    ictx.ridge = 0.0;
    let th0_t = lift_slice_theta_real(
        &ictx, &v_curr_t, &phi0, &psi0, &dw_t[0], &th0_star, &j_invs[0],
    )?;
    let (lo0, hi0) = spec
        .obstacle
        .eval_bounds_real(0, &states_t[0][0], spec.payoff_smoothing_eps);
    let (y0_t, z0_t) = (
        apply_t0_obstacle_real(th0_t[0], lo0, hi0, spec.obstacle_smoothing_eps),
        th0_t[1..].to_vec(),
    );
    if !y0_t.all_lanes_finite() || z0_t.iter().any(|x| !x.all_lanes_finite()) {
        return Err(NonlinearFbsdeError::NonFinite("lifted IFT outputs"));
    }
    Ok(NonlinearFbsdeIftReport {
        y0: y0_t,
        continuation_y0: th0_t[0],
        z0: z0_t,
        max_stationarity_residual: primal_sol.max_stationarity_residual,
        max_jacobian_condition: max_cond,
    })
}
