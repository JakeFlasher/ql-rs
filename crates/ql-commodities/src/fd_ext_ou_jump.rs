//! Finite-difference / PIDE engines for extended Ornstein–Uhlenbeck and Kluge jump-OU models:
//! - [`price_fd_ext_ou_jump_vanilla`] (`QuantLib::FdExtOUJumpVanillaEngine`)
//! - [`price_fd_ext_ou_jump_swing`] (`QuantLib::FdSimpleExtOUJumpSwingEngine`)
//! - [`price_fd_ext_ou_storage`] (`QuantLib::FdSimpleExtOUStorageEngine` + inventory ratchets)
//! - [`price_fd_ext_ou_jump_storage`] (3D `(X, Y, Inventory)` jump-OU storage engine with ratchets)

use std::sync::LazyLock;

use nalgebra::{DMatrix, SymmetricEigen};
use ql_instruments::OptionType;
use ql_math::{Interpolator1D, NaturalCubicSpline, inv_norm_cdf_f64, solve_tridiagonal};

use crate::CommodityError;
use crate::power_spike_processes::{ExtOuWithJumpsParams, ExtendedOuParams};

/// ADI time-stepping scheme configuration matching `QuantLib::FdmSchemeDesc`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdSchemeConfig {
    pub theta: f64,
    pub mu: f64,
    pub two_stage_predictor_corrector: bool,
}

impl Default for FdSchemeConfig {
    fn default() -> Self {
        Self::hundsdorfer()
    }
}

impl FdSchemeConfig {
    /// Hundsdorfer–Verwer scheme (`theta = 0.5 + sqrt(3)/6`, `mu = 0.5`).
    pub fn hundsdorfer() -> Self {
        Self {
            theta: 0.5 + 3.0_f64.sqrt() / 6.0,
            mu: 0.5,
            two_stage_predictor_corrector: true,
        }
    }

    /// Modified Hundsdorfer–Verwer scheme (`theta = 1 - sqrt(2)/2`, `mu = 0.5`).
    pub fn modified_hundsdorfer() -> Self {
        Self {
            theta: 1.0 - std::f64::consts::FRAC_1_SQRT_2,
            mu: 0.5,
            two_stage_predictor_corrector: true,
        }
    }

    /// Douglas / Crank–Nicolson ADI splitting (`theta = 0.5`).
    pub fn douglas() -> Self {
        Self {
            theta: 0.5,
            mu: 0.0,
            two_stage_predictor_corrector: false,
        }
    }

    /// Fully implicit directional splitting (`theta = 1.0`).
    pub fn implicit_euler() -> Self {
        Self {
            theta: 1.0,
            mu: 0.0,
            two_stage_predictor_corrector: false,
        }
    }
}

fn compute_gauss_laguerre(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mat = DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            (2 * i + 1) as f64
        } else if i + 1 == j {
            j as f64
        } else if j + 1 == i {
            i as f64
        } else {
            0.0
        }
    });
    let eig = SymmetricEigen::new(mat);
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|col| {
            let lambda = eig.eigenvalues[col];
            let v0 = eig.eigenvectors[(0, col)];
            (lambda, v0 * v0)
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nodes = pairs.iter().map(|p| p.0).collect();
    let weights = pairs.iter().map(|p| p.1).collect();
    (nodes, weights)
}

static GAUSS_LAGUERRE_16: LazyLock<(Vec<f64>, Vec<f64>)> =
    LazyLock::new(|| compute_gauss_laguerre(16));
static GAUSS_LAGUERRE_32: LazyLock<(Vec<f64>, Vec<f64>)> =
    LazyLock::new(|| compute_gauss_laguerre(32));

pub(crate) fn gauss_laguerre_rule(order: usize) -> (Vec<f64>, Vec<f64>) {
    match order {
        16 => GAUSS_LAGUERRE_16.clone(),
        32 => GAUSS_LAGUERRE_32.clone(),
        n => compute_gauss_laguerre(n),
    }
}

/// Evaluates QuantLib's piecewise-right-constant shape `vector<pair<Time, Real>>` lookup:
/// `lower_bound(t - sqrt(DBL_EPSILON))`.
#[inline]
pub(crate) fn eval_shape_schedule(shape: Option<&[(f64, f64)]>, t: f64) -> f64 {
    let Some(sh) = shape else {
        return 0.0;
    };
    if sh.is_empty() {
        return 0.0;
    }
    let query = t - f64::EPSILON.sqrt();
    let idx = sh.partition_point(|&(ts, _)| ts < query);
    sh[idx.min(sh.len() - 1)].1
}

/// Builds QuantLib's `FdmSimpleProcess1dMesher` for an [`ExtendedOuParams`] process,
/// with non-degenerate spacing fallback when `sigma == 0` or `maturity == 0`.
pub(crate) fn build_ou_1d_mesher(size: usize, ou: &ExtendedOuParams, maturity: f64) -> Vec<f64> {
    let n = size.max(2);
    let t_avg_steps = 10usize;
    let eps = 1e-4_f64;

    if maturity <= 0.0 || ou.sigma == 0.0 {
        // Deterministic trajectory range over [0, maturity]; keep u0 exact on node 0 when stationary.
        let end_val = ou.expectation(0.0, ou.u0, maturity.max(0.0));
        let mid_val = ou.expectation(0.0, ou.u0, 0.5 * maturity.max(0.0));
        let lo_det = ou.u0.min(end_val).min(mid_val);
        let hi_det = ou.u0.max(end_val).max(mid_val);
        if (hi_det - lo_det) < 1e-8 {
            // Place u0 exactly at the center node (or node 0 if n == 2) with tiny symmetric padding.
            let half_span = 1e-4;
            let mid_idx = n / 2;
            let step = (2.0 * half_span) / ((n - 1) as f64);
            return (0..n)
                .map(|i| ou.u0 + ((i as isize - mid_idx as isize) as f64) * step)
                .collect();
        }
        let pad = 0.05 * (hi_det - lo_det);
        let start = lo_det - pad;
        let step = (hi_det - lo_det + 2.0 * pad) / ((n - 1) as f64);
        return (0..n).map(|i| start + (i as f64) * step).collect();
    }

    let z_min = inv_norm_cdf_f64(eps);
    let z_max = inv_norm_cdf_f64(1.0 - eps);
    let dp = (1.0 - 2.0 * eps) / ((n - 1) as f64);
    let z_interior: Vec<f64> = (1..n - 1)
        .map(|i| inv_norm_cdf_f64(eps + (i as f64) * dp))
        .collect();

    let mut locations = vec![0.0; n];
    for l in 1..=t_avg_steps {
        let t = maturity * (l as f64) / (t_avg_steps as f64);
        let ev_min = ou.evolve_step(0.0, ou.u0, t, z_min);
        let ev_max = ou.evolve_step(0.0, ou.u0, t, z_max);
        let q_min = ou.u0.min(ev_min);
        let q_max = ou.u0.max(ev_max);
        locations[0] += q_min;
        for (idx, &z) in z_interior.iter().enumerate() {
            locations[idx + 1] += ou.evolve_step(0.0, ou.u0, t, z);
        }
        locations[n - 1] += q_max;
    }
    let inv_steps = 1.0 / (t_avg_steps as f64);
    for loc in &mut locations {
        *loc *= inv_steps;
    }
    for i in 1..n {
        if locations[i] <= locations[i - 1] + 1e-12 {
            locations[i] = locations[i - 1] + 1e-8;
        }
    }
    locations
}

/// Builds QuantLib's `ExponentialJump1dMesher(steps, beta, jumpIntensity, eta, eps = 1e-3)`,
/// handling `jump_intensity == 0` and large `y0` smoothly.
pub(crate) fn build_exp_jump_1d_mesher(
    steps: usize,
    beta: f64,
    jump_intensity: f64,
    eta: f64,
    y0: f64,
    eps: f64,
) -> Vec<f64> {
    let n = steps.max(2);
    let eps_clamped = eps.clamp(1e-8, 0.5);
    let scale = if jump_intensity > 0.0 && beta > 0.0 {
        let ratio = beta / jump_intensity;
        if ratio > 1e-6 {
            1.0 / (-(-ratio).exp_m1())
        } else {
            (1.0 / ratio).min(1e6)
        }
    } else {
        1.0
    };
    let dx = (1.0 - eps_clamped) / ((n - 1) as f64);
    let mut locations: Vec<f64> = (0..n)
        .map(|i| {
            let p = (i as f64) * dx;
            scale * (-(1.0 - p).ln() / eta.max(1e-8))
        })
        .collect();
    if y0 > locations[n - 1] {
        let stretch = (y0 * 1.05) / locations[n - 1].max(1e-8);
        for loc in &mut locations {
            *loc *= stretch;
        }
    } else if y0 < locations[0] {
        let shift = y0;
        for loc in &mut locations {
            *loc += shift;
        }
    }
    for i in 1..n {
        if locations[i] <= locations[i - 1] + 1e-12 {
            locations[i] = locations[i - 1] + 1e-8;
        }
    }
    locations
}

/// 1D finite-difference first and second derivative stencils matching QuantLib
/// `FirstDerivativeOp` and `SecondDerivativeOp`.
#[derive(Clone, Debug)]
pub(crate) struct Stencil1D {
    pub dx_low: Vec<f64>,
    pub dx_diag: Vec<f64>,
    pub dx_up: Vec<f64>,
    pub dxx_low: Vec<f64>,
    pub dxx_diag: Vec<f64>,
    pub dxx_up: Vec<f64>,
}

impl Stencil1D {
    pub fn from_locations(loc: &[f64]) -> Self {
        let n = loc.len();
        let mut dx_low = vec![0.0; n];
        let mut dx_diag = vec![0.0; n];
        let mut dx_up = vec![0.0; n];
        let mut dxx_low = vec![0.0; n];
        let mut dxx_diag = vec![0.0; n];
        let mut dxx_up = vec![0.0; n];

        let hp0 = loc[1] - loc[0];
        dx_diag[0] = -1.0 / hp0;
        dx_up[0] = 1.0 / hp0;

        for k in 1..n - 1 {
            let hm = loc[k] - loc[k - 1];
            let hp = loc[k + 1] - loc[k];
            let zetam1 = hm * (hm + hp);
            let zeta0 = hm * hp;
            let zetap1 = hp * (hm + hp);

            dx_low[k] = -hp / zetam1;
            dx_diag[k] = (hp - hm) / zeta0;
            dx_up[k] = hm / zetap1;

            dxx_low[k] = 2.0 / zetam1;
            dxx_diag[k] = -2.0 / zeta0;
            dxx_up[k] = 2.0 / zetap1;
        }

        let hmn = loc[n - 1] - loc[n - 2];
        dx_low[n - 1] = -1.0 / hmn;
        dx_diag[n - 1] = 1.0 / hmn;

        Self {
            dx_low,
            dx_diag,
            dx_up,
            dxx_low,
            dxx_diag,
            dxx_up,
        }
    }
}

/// 1D tridiagonal operator `L` of dimension `n`, supporting `L * v` and `(I + a * L) u = rhs`.
#[derive(Clone, Debug)]
pub(crate) struct Tridiag1D {
    pub n: usize,
    pub low: Vec<f64>,  // length n (low[0] == 0)
    pub diag: Vec<f64>, // length n
    pub up: Vec<f64>,   // length n (up[n - 1] == 0)
}

impl Tridiag1D {
    pub fn zero(n: usize) -> Self {
        Self {
            n,
            low: vec![0.0; n],
            diag: vec![0.0; n],
            up: vec![0.0; n],
        }
    }

    pub fn from_ou(
        loc: &[f64],
        stencil: &Stencil1D,
        ou: &ExtendedOuParams,
        t_mid: f64,
        discount_rate: f64,
    ) -> Self {
        let n = loc.len();
        let half_sig2 = 0.5 * ou.sigma * ou.sigma;
        let mut op = Self::zero(n);
        for k in 0..n {
            let drift = ou.drift(t_mid, loc[k]);
            op.low[k] = drift * stencil.dx_low[k] + half_sig2 * stencil.dxx_low[k];
            op.diag[k] =
                drift * stencil.dx_diag[k] + half_sig2 * stencil.dxx_diag[k] - discount_rate;
            op.up[k] = drift * stencil.dx_up[k] + half_sig2 * stencil.dxx_up[k];
        }
        op
    }

    pub fn from_spike_decay(y_loc: &[f64], stencil: &Stencil1D, beta: f64) -> Self {
        let n = y_loc.len();
        let mut op = Self::zero(n);
        for k in 0..n {
            let coeff = -beta * y_loc[k];
            op.low[k] = coeff * stencil.dx_low[k];
            op.diag[k] = coeff * stencil.dx_diag[k];
            op.up[k] = coeff * stencil.dx_up[k];
        }
        op
    }

    #[inline]
    pub fn apply_1d(&self, u: &[f64], out: &mut [f64]) {
        let n = self.n;
        out[0] = self.diag[0] * u[0] + self.up[0] * u[1];
        for k in 1..n - 1 {
            out[k] = self.low[k] * u[k - 1] + self.diag[k] * u[k] + self.up[k] * u[k + 1];
        }
        out[n - 1] = self.low[n - 1] * u[n - 2] + self.diag[n - 1] * u[n - 1];
    }

    /// Builds tridiagonal system bands `(lower[n-1], diag[n], upper[n-1])` for `I + a * L`.
    pub fn system_bands(&self, a: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.n;
        let lower: Vec<f64> = (1..n).map(|k| a * self.low[k]).collect();
        let diag: Vec<f64> = (0..n).map(|k| 1.0 + a * self.diag[k]).collect();
        let upper: Vec<f64> = (0..n - 1).map(|k| a * self.up[k]).collect();
        (lower, diag, upper)
    }
}

/// Dense `ny x ny` Gauss-Laguerre exponential spike integral matrix matching `QuantLib::FdmExtOUJumpOp`.
pub(crate) fn build_spike_integro_matrix(
    y_loc: &[f64],
    jump_intensity: f64,
    eta: f64,
    quad_order: usize,
) -> Vec<f64> {
    let ny = y_loc.len();
    let mut mat = vec![0.0; ny * ny];
    if jump_intensity == 0.0 {
        return mat;
    }
    let (z_nodes, weights) = gauss_laguerre_rule(quad_order);
    let y_last = y_loc[ny - 1];
    for iy in 0..ny {
        mat[iy * ny + iy] -= jump_intensity;
        let y = y_loc[iy];
        for (&z_i, &w_i) in z_nodes.iter().zip(&weights) {
            let ys = y + z_i / eta;
            let l = if ys > y_last {
                ny - 2
            } else {
                y_loc[..ny - 1]
                    .partition_point(|&v| v <= ys)
                    .saturating_sub(1)
                    .min(ny - 2)
            };
            let s = (ys - y_loc[l]) / (y_loc[l + 1] - y_loc[l]);
            mat[iy * ny + l] += w_i * jump_intensity * (1.0 - s);
            mat[iy * ny + l + 1] += w_i * jump_intensity * s;
        }
    }
    mat
}

/// Abstract spatial PDE/PIDE operator interface for ADI rollback.
pub(crate) trait FdmSpatialOp {
    fn num_directions(&self) -> usize;
    fn set_time(&mut self, t1: f64, t2: f64);
    fn apply(&self, u: &[f64], out: &mut [f64]);
    fn apply_direction(&self, dir: usize, u: &[f64], out: &mut [f64]);
    fn solve_splitting(&self, dir: usize, rhs: &[f64], a: f64, out: &mut [f64]);
}

/// Performs one ADI time step from `t` back to `t - dt` on a batch of independent state slices.
pub(crate) fn adi_step_slices<O: FdmSpatialOp>(
    op: &mut O,
    slices: &mut [Vec<f64>],
    t: f64,
    dt: f64,
    scheme: FdSchemeConfig,
) {
    if dt <= 0.0 || slices.is_empty() {
        return;
    }
    let t_low = (t - dt).max(0.0);
    op.set_time(t_low, t);
    let n_pts = slices[0].len();
    let n_dirs = op.num_directions();

    let mut l_a = vec![0.0; n_pts];
    let mut y0 = vec![0.0; n_pts];
    let mut y = vec![0.0; n_pts];
    let mut dir_buf = vec![0.0; n_pts];
    let mut rhs = vec![0.0; n_pts];
    let mut diff = vec![0.0; n_pts];
    let mut yt = vec![0.0; n_pts];

    if scheme.theta == 1.0 && !scheme.two_stage_predictor_corrector {
        // Implicit Euler ADI pass: (I - dt * L_0) ... (I - dt * L_{d-1}) u_next = u + dt * L_mixed u
        for a in slices.iter_mut() {
            op.apply(a, &mut l_a);
            for d in 0..n_dirs {
                op.apply_direction(d, a, &mut dir_buf);
                for idx in 0..n_pts {
                    l_a[idx] -= dir_buf[idx];
                }
            }
            for idx in 0..n_pts {
                y[idx] = a[idx] + dt * l_a[idx];
            }
            for d in 0..n_dirs {
                op.solve_splitting(d, &y, -dt, &mut yt);
                std::mem::swap(&mut y, &mut yt);
            }
            a.copy_from_slice(&y);
        }
        return;
    }

    for a in slices.iter_mut() {
        op.apply(a, &mut l_a);
        for idx in 0..n_pts {
            y0[idx] = a[idx] + dt * l_a[idx];
        }
        y.copy_from_slice(&y0);

        for d in 0..n_dirs {
            op.apply_direction(d, a, &mut dir_buf);
            let scale = scheme.theta * dt;
            for idx in 0..n_pts {
                rhs[idx] = y[idx] - scale * dir_buf[idx];
            }
            op.solve_splitting(d, &rhs, -scale, &mut yt);
            std::mem::swap(&mut y, &mut yt);
        }

        if scheme.two_stage_predictor_corrector {
            for idx in 0..n_pts {
                diff[idx] = y[idx] - a[idx];
            }
            op.apply(&diff, &mut l_a);
            let mu_dt = scheme.mu * dt;
            for idx in 0..n_pts {
                yt[idx] = y0[idx] + mu_dt * l_a[idx];
            }
            for d in 0..n_dirs {
                op.apply_direction(d, &y, &mut dir_buf);
                let scale = scheme.theta * dt;
                for idx in 0..n_pts {
                    rhs[idx] = yt[idx] - scale * dir_buf[idx];
                }
                op.solve_splitting(d, &rhs, -scale, &mut y0);
                std::mem::swap(&mut yt, &mut y0);
            }
            a.copy_from_slice(&yt);
        } else {
            a.copy_from_slice(&y);
        }
    }
}

/// Backward rollback from `from` to `to` hitting sorted `stopping_times` exactly
/// (matching `QuantLib::FiniteDifferenceModel::rollbackImpl`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rollback_slices<O, F>(
    op: &mut O,
    slices: &mut [Vec<f64>],
    from: f64,
    to: f64,
    steps: usize,
    stopping_times: &[f64],
    scheme: FdSchemeConfig,
    mut on_step_or_stop: F,
) where
    O: FdmSpatialOp,
    F: FnMut(&mut [Vec<f64>], f64, bool),
{
    let n_steps = steps.max(1);
    let mut user_stops: Vec<f64> = stopping_times
        .iter()
        .copied()
        .filter(|&t| t >= to - 1e-12 && t <= from + 1e-12)
        .map(|t| t.clamp(to, from))
        .collect();
    user_stops.sort_by(f64::total_cmp);
    user_stops.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

    // Match QuantLib `Fdm2DimSolver`/`Fdm3DimSolver`/`FdmNdimSolver` theta snapshot split point.
    let theta_snap = 0.99
        * (1.0_f64 / 365.0).min(if user_stops.is_empty() {
            from
        } else {
            user_stops[0]
        });
    let mut stops = user_stops.clone();
    if theta_snap > to + 1e-13 && theta_snap < from - 1e-13 {
        stops.push(theta_snap);
        stops.sort_by(f64::total_cmp);
        stops.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
    }

    let is_user_stop = |t: f64| -> Option<f64> {
        user_stops
            .iter()
            .copied()
            .find(|&st| (st - t).abs() <= 1e-12)
    };

    if let Some(st_from) = is_user_stop(from) {
        on_step_or_stop(slices, st_from, true);
    }
    if from <= to + 1e-14 {
        return;
    }

    let dt_default = (from - to) / (n_steps as f64);
    let sq_eps = f64::EPSILON.sqrt();
    let mut t = from;

    for i in 0..n_steps {
        let mut now = t;
        let mut next = if i + 1 < n_steps { t - dt_default } else { to };
        if (to - next).abs() < sq_eps {
            next = to;
        }
        let mut hit = false;
        for &st in stops.iter().rev() {
            if next <= st && st < now - 1e-13 {
                hit = true;
                adi_step_slices(op, slices, now, now - st, scheme);
                let user_hit = is_user_stop(st);
                on_step_or_stop(slices, user_hit.unwrap_or(st), user_hit.is_some());
                now = st;
            }
        }
        if hit {
            if now > next + 1e-13 {
                adi_step_slices(op, slices, now, now - next, scheme);
                let hit_next = is_user_stop(next);
                on_step_or_stop(slices, hit_next.unwrap_or(next), hit_next.is_some());
            }
        } else {
            adi_step_slices(op, slices, now, now - next, scheme);
            let hit_next = is_user_stop(next);
            on_step_or_stop(slices, hit_next.unwrap_or(next), hit_next.is_some());
        }
        t -= dt_default;
    }
}

/// 2D natural bicubic spline evaluation at `(x, y)` on layout `u[ix + nx * iy]`.
pub(crate) fn interpolate_2d_cubic(
    x_grid: &[f64],
    y_grid: &[f64],
    values: &[f64],
    x: f64,
    y: f64,
) -> f64 {
    let nx = x_grid.len();
    let ny = y_grid.len();
    let x_clamped = x.clamp(x_grid[0], x_grid[nx - 1]);
    let y_clamped = y.clamp(y_grid[0], y_grid[ny - 1]);

    let mut col_vals = Vec::with_capacity(ny);
    let mut row_buf = vec![0.0; nx];
    for iy in 0..ny {
        let offset = iy * nx;
        row_buf.copy_from_slice(&values[offset..offset + nx]);
        let spline_x = NaturalCubicSpline::new(x_grid.to_vec(), row_buf.clone());
        col_vals.push(spline_x.eval(x_clamped));
    }
    let spline_y = NaturalCubicSpline::new(y_grid.to_vec(), col_vals);
    spline_y.eval(y_clamped)
}

/// 3D natural tricubic spline evaluation at `(x, y, z)` on layout `u[ix + nx * (iy + ny * iz)]`.
pub(crate) fn interpolate_3d_cubic(
    x_grid: &[f64],
    y_grid: &[f64],
    z_grid: &[f64],
    values: &[f64],
    x: f64,
    y: f64,
    z: f64,
) -> f64 {
    let nx = x_grid.len();
    let ny = y_grid.len();
    let nz = z_grid.len();
    let z_clamped = z.clamp(z_grid[0], z_grid[nz - 1]);
    let slab = nx * ny;
    let mut z_vals = Vec::with_capacity(nz);
    for iz in 0..nz {
        let v2d = &values[iz * slab..(iz + 1) * slab];
        z_vals.push(interpolate_2d_cubic(x_grid, y_grid, v2d, x, y));
    }
    let spline_z = NaturalCubicSpline::new(z_grid.to_vec(), z_vals);
    spline_z.eval(z_clamped)
}

/// 2D PIDE operator on `(X, Y)` for [`ExtOuWithJumpsParams`] (`QuantLib::FdmExtOUJumpOp`).
pub(crate) struct ExtOuJump2dOp {
    pub nx: usize,
    pub ny: usize,
    pub x_loc: Vec<f64>,
    pub x_stencil: Stencil1D,
    pub ou_x: ExtendedOuParams,
    pub discount_rate: f64,
    pub op_x: Tridiag1D,
    pub op_y: Tridiag1D,
    pub integro_y: Vec<f64>,
    pub has_jumps: bool,
}

impl ExtOuJump2dOp {
    pub fn new(
        x_loc: Vec<f64>,
        y_loc: &[f64],
        process: &ExtOuWithJumpsParams,
        discount_rate: f64,
        quad_order: usize,
    ) -> Self {
        let nx = x_loc.len();
        let ny = y_loc.len();
        let x_stencil = Stencil1D::from_locations(&x_loc);
        let y_stencil = Stencil1D::from_locations(y_loc);
        let ou_x = process.ou_params();
        let op_x = Tridiag1D::from_ou(&x_loc, &x_stencil, &ou_x, 0.0, discount_rate);
        let op_y = Tridiag1D::from_spike_decay(y_loc, &y_stencil, process.beta);
        let integro_y =
            build_spike_integro_matrix(y_loc, process.jump_intensity, process.eta, quad_order);
        Self {
            nx,
            ny,
            x_loc,
            x_stencil,
            ou_x,
            discount_rate,
            op_x,
            op_y,
            integro_y,
            has_jumps: process.jump_intensity > 0.0,
        }
    }
}

impl FdmSpatialOp for ExtOuJump2dOp {
    fn num_directions(&self) -> usize {
        2
    }

    fn set_time(&mut self, t1: f64, t2: f64) {
        self.op_x = Tridiag1D::from_ou(
            &self.x_loc,
            &self.x_stencil,
            &self.ou_x,
            0.5 * (t1 + t2),
            self.discount_rate,
        );
    }

    fn apply(&self, u: &[f64], out: &mut [f64]) {
        let nx = self.nx;
        let ny = self.ny;
        self.apply_direction(0, u, out);

        let mut y_in = vec![0.0; ny];
        let mut y_out = vec![0.0; ny];
        for ix in 0..nx {
            for iy in 0..ny {
                y_in[iy] = u[ix + nx * iy];
            }
            self.op_y.apply_1d(&y_in, &mut y_out);
            if self.has_jumps {
                for iy in 0..ny {
                    let row = &self.integro_y[iy * ny..(iy + 1) * ny];
                    let mut acc = 0.0;
                    for jy in 0..ny {
                        acc += row[jy] * y_in[jy];
                    }
                    y_out[iy] += acc;
                }
            }
            for iy in 0..ny {
                out[ix + nx * iy] += y_out[iy];
            }
        }
    }

    fn apply_direction(&self, dir: usize, u: &[f64], out: &mut [f64]) {
        let nx = self.nx;
        let ny = self.ny;
        if dir == 0 {
            for iy in 0..ny {
                let off = iy * nx;
                self.op_x
                    .apply_1d(&u[off..off + nx], &mut out[off..off + nx]);
            }
        } else if dir == 1 {
            let mut y_in = vec![0.0; ny];
            let mut y_out = vec![0.0; ny];
            for ix in 0..nx {
                for iy in 0..ny {
                    y_in[iy] = u[ix + nx * iy];
                }
                self.op_y.apply_1d(&y_in, &mut y_out);
                for iy in 0..ny {
                    out[ix + nx * iy] = y_out[iy];
                }
            }
        } else {
            out.fill(0.0);
        }
    }

    fn solve_splitting(&self, dir: usize, rhs: &[f64], a: f64, out: &mut [f64]) {
        let nx = self.nx;
        let ny = self.ny;
        if dir == 0 {
            let (low, diag, up) = self.op_x.system_bands(a);
            let mut scratch = vec![0.0; nx];
            for iy in 0..ny {
                let off = iy * nx;
                solve_tridiagonal(
                    &low,
                    &diag,
                    &up,
                    &rhs[off..off + nx],
                    &mut out[off..off + nx],
                    &mut scratch,
                );
            }
        } else if dir == 1 {
            let (low, diag, up) = self.op_y.system_bands(a);
            let mut scratch = vec![0.0; ny];
            let mut y_rhs = vec![0.0; ny];
            let mut y_sol = vec![0.0; ny];
            for ix in 0..nx {
                for iy in 0..ny {
                    y_rhs[iy] = rhs[ix + nx * iy];
                }
                solve_tridiagonal(&low, &diag, &up, &y_rhs, &mut y_sol, &mut scratch);
                for iy in 0..ny {
                    out[ix + nx * iy] = y_sol[iy];
                }
            }
        } else {
            out.copy_from_slice(rhs);
        }
    }
}

/// 1D PDE operator on `X` (replicated across discrete inventory slices) for `FdSimpleExtOUStorageEngine`.
struct ExtOu1dOp {
    nx: usize,
    ny: usize,
    x_loc: Vec<f64>,
    x_stencil: Stencil1D,
    ou_x: ExtendedOuParams,
    discount_rate: f64,
    op_x: Tridiag1D,
}

impl ExtOu1dOp {
    fn new(x_loc: Vec<f64>, ny: usize, ou_x: ExtendedOuParams, discount_rate: f64) -> Self {
        let nx = x_loc.len();
        let x_stencil = Stencil1D::from_locations(&x_loc);
        let op_x = Tridiag1D::from_ou(&x_loc, &x_stencil, &ou_x, 0.0, discount_rate);
        Self {
            nx,
            ny,
            x_loc,
            x_stencil,
            ou_x,
            discount_rate,
            op_x,
        }
    }
}

impl FdmSpatialOp for ExtOu1dOp {
    fn num_directions(&self) -> usize {
        2
    }

    fn set_time(&mut self, t1: f64, t2: f64) {
        self.op_x = Tridiag1D::from_ou(
            &self.x_loc,
            &self.x_stencil,
            &self.ou_x,
            0.5 * (t1 + t2),
            self.discount_rate,
        );
    }

    fn apply(&self, u: &[f64], out: &mut [f64]) {
        self.apply_direction(0, u, out);
    }

    fn apply_direction(&self, dir: usize, u: &[f64], out: &mut [f64]) {
        if dir == 0 {
            let nx = self.nx;
            for iy in 0..self.ny {
                let off = iy * nx;
                self.op_x
                    .apply_1d(&u[off..off + nx], &mut out[off..off + nx]);
            }
        } else {
            out.fill(0.0);
        }
    }

    fn solve_splitting(&self, dir: usize, rhs: &[f64], a: f64, out: &mut [f64]) {
        if dir == 0 {
            let nx = self.nx;
            let (low, diag, up) = self.op_x.system_bands(a);
            let mut scratch = vec![0.0; nx];
            for iy in 0..self.ny {
                let off = iy * nx;
                solve_tridiagonal(
                    &low,
                    &diag,
                    &up,
                    &rhs[off..off + nx],
                    &mut out[off..off + nx],
                    &mut scratch,
                );
            }
        } else {
            out.copy_from_slice(rhs);
        }
    }
}

/// Exercise style for [`FdExtOuJumpVanillaSpec`].
#[derive(Clone, Debug, PartialEq)]
pub enum FdExerciseStyle {
    European { maturity: f64 },
    Bermudan { exercise_times: Vec<f64> },
    American { start_time: f64, maturity: f64 },
}

/// Specification for [`price_fd_ext_ou_jump_vanilla`] (`QuantLib::FdExtOUJumpVanillaEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct FdExtOuJumpVanillaSpec {
    pub option_type: OptionType,
    pub strike: f64,
    pub exercise: FdExerciseStyle,
    pub discount_rate: f64,
    /// Optional deterministic seasonal/forward shape `(t, f(t))` pairs.
    pub shape: Option<Vec<(f64, f64)>>,
    pub t_grid: usize,
    pub x_grid: usize,
    pub y_grid: usize,
    pub scheme: FdSchemeConfig,
}

impl FdExtOuJumpVanillaSpec {
    pub fn european(
        option_type: OptionType,
        strike: f64,
        maturity: f64,
        discount_rate: f64,
    ) -> Self {
        Self {
            option_type,
            strike,
            exercise: FdExerciseStyle::European { maturity },
            discount_rate,
            shape: None,
            t_grid: 50,
            x_grid: 200,
            y_grid: 50,
            scheme: FdSchemeConfig::hundsdorfer(),
        }
    }
}

#[inline]
fn vanilla_payoff(option_type: OptionType, strike: f64, spot: f64) -> f64 {
    match option_type {
        OptionType::Call => (spot - strike).max(0.0),
        OptionType::Put => (strike - spot).max(0.0),
    }
}

/// Prices a European, Bermudan, or American option under the 2D Kluge jump-OU model
/// (`QuantLib::FdExtOUJumpVanillaEngine`).
pub fn price_fd_ext_ou_jump_vanilla(
    process: &ExtOuWithJumpsParams,
    spec: &FdExtOuJumpVanillaSpec,
) -> Result<f64, CommodityError> {
    process.validate()?;
    if !spec.strike.is_finite()
        || spec.strike < 0.0
        || !spec.discount_rate.is_finite()
        || spec.t_grid == 0
        || spec.x_grid < 2
        || spec.y_grid < 2
    {
        return Err(CommodityError::InvalidInput(
            "FdExtOuJumpVanillaSpec requires finite strike >= 0, finite discount_rate, t_grid >= 1, x_grid >= 2, y_grid >= 2".into(),
        ));
    }
    if let Some(sh) = &spec.shape
        && (sh.iter().any(|(t, v)| !t.is_finite() || !v.is_finite())
            || sh.windows(2).any(|w| w[1].0 < w[0].0))
    {
        return Err(CommodityError::InvalidInput(
            "shape schedule must have sorted finite times and values".into(),
        ));
    }

    let (maturity, bermudan_stops, american_start): (f64, Vec<f64>, Option<f64>) =
        match &spec.exercise {
            FdExerciseStyle::European { maturity } => {
                if !maturity.is_finite() || *maturity < 0.0 {
                    return Err(CommodityError::InvalidInput(
                        "European maturity must be >= 0 and finite".into(),
                    ));
                }
                (*maturity, Vec::new(), None)
            }
            FdExerciseStyle::Bermudan { exercise_times } => {
                if exercise_times.is_empty()
                    || exercise_times.iter().any(|t| !t.is_finite() || *t < 0.0)
                    || exercise_times.windows(2).any(|w| w[1] < w[0])
                {
                    return Err(CommodityError::InvalidInput(
                        "Bermudan exercise_times must be non-empty, finite, and sorted >= 0".into(),
                    ));
                }
                let mat = *exercise_times.last().unwrap_or(&0.0);
                (mat, exercise_times.clone(), None)
            }
            FdExerciseStyle::American {
                start_time,
                maturity,
            } => {
                if !start_time.is_finite()
                    || !maturity.is_finite()
                    || *start_time < 0.0
                    || *maturity < *start_time
                {
                    return Err(CommodityError::InvalidInput(
                        "American requires 0 <= start_time <= maturity".into(),
                    ));
                }
                (*maturity, vec![*start_time], Some(*start_time))
            }
        };

    if maturity == 0.0 {
        let f0 = eval_shape_schedule(spec.shape.as_deref(), 0.0);
        let s0 = (f0 + process.x0 + process.y0).exp();
        return Ok(vanilla_payoff(spec.option_type, spec.strike, s0));
    }

    let ou_x = process.ou_params();
    let x_loc = build_ou_1d_mesher(spec.x_grid, &ou_x, maturity);
    let y_loc = build_exp_jump_1d_mesher(
        spec.y_grid,
        process.beta,
        process.jump_intensity,
        process.eta,
        process.y0,
        1e-3,
    );
    let nx = x_loc.len();
    let ny = y_loc.len();

    let f_mat = eval_shape_schedule(spec.shape.as_deref(), maturity);
    let mut values = vec![0.0; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let spot = (f_mat + x_loc[ix] + y_loc[iy]).exp();
            values[ix + nx * iy] = vanilla_payoff(spec.option_type, spec.strike, spot);
        }
    }

    let mut op = ExtOuJump2dOp::new(x_loc.clone(), &y_loc, process, spec.discount_rate, 32);
    let mut slices = vec![values];
    let shape_ref = spec.shape.as_deref();

    rollback_slices(
        &mut op,
        &mut slices,
        maturity,
        0.0,
        spec.t_grid,
        &bermudan_stops,
        spec.scheme,
        |sl, t, is_stop| {
            let apply_early = match american_start {
                Some(t_start) => t >= t_start - 1e-12,
                None => is_stop && !bermudan_stops.is_empty(),
            };
            if apply_early {
                let ft = eval_shape_schedule(shape_ref, t);
                let v = &mut sl[0];
                for iy in 0..ny {
                    for ix in 0..nx {
                        let spot = (ft + x_loc[ix] + y_loc[iy]).exp();
                        let ex_val = vanilla_payoff(spec.option_type, spec.strike, spot);
                        if ex_val > v[ix + nx * iy] {
                            v[ix + nx * iy] = ex_val;
                        }
                    }
                }
            }
        },
    );

    Ok(interpolate_2d_cubic(
        &x_loc, &y_loc, &slices[0], process.x0, process.y0,
    ))
}

/// Payoff convention at each swing exercise date.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SwingPayoffStyle {
    /// Forward payoff (`S_t - K` for Call, `K - S_t` for Put), matching `QuantLib::VanillaForwardPayoff`
    /// so mandatory minimum exercise rights (`min_exercises > 0`) incur true obligation penalties when OTM.
    #[default]
    Forward,
    /// Clamped option payoff (`max(S_t - K, 0)` / `max(K - S_t, 0)`).
    VanillaOption,
}

/// Specification for [`price_fd_ext_ou_jump_swing`] (`QuantLib::FdSimpleExtOUJumpSwingEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct FdExtOuJumpSwingSpec {
    pub option_type: OptionType,
    pub payoff_style: SwingPayoffStyle,
    pub strike: f64,
    pub exercise_times: Vec<f64>,
    pub min_exercises: usize,
    pub max_exercises: usize,
    pub discount_rate: f64,
    pub shape: Option<Vec<(f64, f64)>>,
    pub t_grid: usize,
    pub x_grid: usize,
    pub y_grid: usize,
    pub scheme: FdSchemeConfig,
}

/// Prices a swing option with `min_exercises..=max_exercises` exercise rights under the 2D Kluge
/// jump-OU model (`QuantLib::FdSimpleExtOUJumpSwingEngine`).
pub fn price_fd_ext_ou_jump_swing(
    process: &ExtOuWithJumpsParams,
    spec: &FdExtOuJumpSwingSpec,
) -> Result<f64, CommodityError> {
    process.validate()?;
    if !spec.strike.is_finite()
        || !spec.discount_rate.is_finite()
        || spec.exercise_times.is_empty()
        || spec
            .exercise_times
            .iter()
            .any(|t| !t.is_finite() || *t < 0.0)
        || spec.exercise_times.windows(2).any(|w| w[0] >= w[1])
        || spec.min_exercises > spec.max_exercises
        || spec.max_exercises > spec.exercise_times.len()
        || spec.t_grid == 0
        || spec.x_grid < 2
        || spec.y_grid < 2
    {
        return Err(CommodityError::InvalidInput(
            "invalid FdExtOuJumpSwingSpec: check exercise_times, 0 <= min_exercises <= max_exercises <= N, and grid sizes".into(),
        ));
    }
    if spec.max_exercises == 0 {
        return Ok(0.0);
    }
    if let Some(sh) = &spec.shape
        && (sh.iter().any(|(t, v)| !t.is_finite() || !v.is_finite())
            || sh.windows(2).any(|w| w[1].0 < w[0].0))
    {
        return Err(CommodityError::InvalidInput(
            "shape schedule must have sorted finite times and values".into(),
        ));
    }

    let maturity = *spec.exercise_times.last().unwrap_or(&0.0);
    let ou_x = process.ou_params();
    let x_loc = build_ou_1d_mesher(spec.x_grid, &ou_x, maturity);
    let y_loc = build_exp_jump_1d_mesher(
        spec.y_grid,
        process.beta,
        process.jump_intensity,
        process.eta,
        process.y0,
        1e-3,
    );
    let nx = x_loc.len();
    let ny = y_loc.len();
    let n_pts = nx * ny;
    let max_ex = spec.max_exercises;

    // Slice k in 0..max_ex represents continuation value with `k` rights already used;
    // k == max_ex has identically zero continuation value, so evolving 0..max_ex suffices!
    let mut slices = vec![vec![0.0; n_pts]; max_ex];
    let mut op = ExtOuJump2dOp::new(x_loc.clone(), &y_loc, process, spec.discount_rate, 32);
    let ex_times = &spec.exercise_times;
    let shape_ref = spec.shape.as_deref();

    rollback_slices(
        &mut op,
        &mut slices,
        maturity,
        0.0,
        spec.t_grid,
        ex_times,
        spec.scheme,
        |sl, t, is_stop| {
            if !is_stop {
                return;
            }
            let Some(pos) = ex_times.iter().position(|&et| (et - t).abs() <= 1e-12) else {
                return;
            };
            // Number of remaining exercise opportunities including `t` (QuantLib `d`).
            let d = ex_times.len() - pos;
            let ft = eval_shape_schedule(shape_ref, t);

            for (iy, &yv) in y_loc.iter().enumerate() {
                for (ix, &xv) in x_loc.iter().enumerate() {
                    let idx = ix + nx * iy;
                    let spot = (ft + xv + yv).exp();
                    let cashflow = match (spec.payoff_style, spec.option_type) {
                        (SwingPayoffStyle::Forward, OptionType::Call) => spot - spec.strike,
                        (SwingPayoffStyle::Forward, OptionType::Put) => spec.strike - spot,
                        (SwingPayoffStyle::VanillaOption, opt) => {
                            vanilla_payoff(opt, spec.strike, spot)
                        }
                    };
                    // Update k = 0..max_ex in ascending order so sl[k] reads pre-update sl[k + 1]!
                    for k in 0..max_ex {
                        let cur = sl[k][idx];
                        let plus_one = if k + 1 < max_ex { sl[k + 1][idx] } else { 0.0 };
                        let ex_total = plus_one + cashflow;
                        if cur < ex_total || k + d <= spec.min_exercises {
                            sl[k][idx] = ex_total;
                        }
                    }
                }
            }
        },
    );

    Ok(interpolate_2d_cubic(
        &x_loc, &y_loc, &slices[0], process.x0, process.y0,
    ))
}

/// Piecewise-linear inventory ratchet constraint point `(inventory, max_injection, max_withdrawal)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StorageRatchetPoint {
    pub inventory: f64,
    pub max_injection: f64,
    pub max_withdrawal: f64,
}

/// Specification for [`price_fd_ext_ou_storage`] (`QuantLib::FdSimpleExtOUStorageEngine`)
/// and [`price_fd_ext_ou_jump_storage`].
#[derive(Clone, Debug, PartialEq)]
pub struct FdExtOuStorageSpec {
    pub exercise_times: Vec<f64>,
    pub capacity: f64,
    pub initial_load: f64,
    pub max_injection_rate: f64,
    pub max_withdrawal_rate: f64,
    /// Optional cavern-pressure ratchet table sorted by `inventory` in `[0, capacity]`.
    /// When `Some`, overrides flat `max_injection_rate` / `max_withdrawal_rate` via linear interpolation.
    pub ratchets: Option<Vec<StorageRatchetPoint>>,
    pub injection_loss: f64,
    pub withdrawal_loss: f64,
    pub injection_cost: f64,
    pub withdrawal_cost: f64,
    /// When `true` (QuantLib `VanillaStorageOption` default), remaining inventory `v` at maturity
    /// is valued at `S_T * v * (1 - withdrawal_loss)`.
    pub liquidate_terminal_inventory: bool,
    pub discount_rate: f64,
    pub shape: Option<Vec<(f64, f64)>>,
    pub t_grid: usize,
    pub x_grid: usize,
    /// Inventory grid size (`None` uses QuantLib's exact elevator mesher when injection == withdrawal rate).
    pub inventory_grid: Option<usize>,
    pub scheme: FdSchemeConfig,
}

impl FdExtOuStorageSpec {
    /// Constructs a standard QuantLib `VanillaStorageOption` specification (`changeRate` symmetric,
    /// zero friction, elevator inventory mesher, terminal inventory liquidation).
    pub fn vanilla_storage(
        exercise_times: Vec<f64>,
        capacity: f64,
        initial_load: f64,
        change_rate: f64,
        discount_rate: f64,
    ) -> Self {
        Self {
            exercise_times,
            capacity,
            initial_load,
            max_injection_rate: change_rate,
            max_withdrawal_rate: change_rate,
            ratchets: None,
            injection_loss: 0.0,
            withdrawal_loss: 0.0,
            injection_cost: 0.0,
            withdrawal_cost: 0.0,
            liquidate_terminal_inventory: true,
            discount_rate,
            shape: None,
            t_grid: 1,
            x_grid: 25,
            inventory_grid: None,
            scheme: FdSchemeConfig::hundsdorfer(),
        }
    }

    fn validate(&self) -> Result<(), CommodityError> {
        if self.exercise_times.is_empty()
            || self
                .exercise_times
                .iter()
                .any(|t| !t.is_finite() || *t < 0.0)
            || self.exercise_times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(CommodityError::InvalidInput(
                "FdExtOuStorageSpec requires non-empty strictly increasing non-negative exercise_times".into(),
            ));
        }
        if ![
            self.capacity,
            self.initial_load,
            self.max_injection_rate,
            self.max_withdrawal_rate,
            self.injection_loss,
            self.withdrawal_loss,
            self.injection_cost,
            self.withdrawal_cost,
            self.discount_rate,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(CommodityError::InvalidInput(
                "FdExtOuStorageSpec parameters must be finite".into(),
            ));
        }
        if self.capacity <= 0.0
            || self.initial_load < 0.0
            || self.initial_load > self.capacity
            || self.max_injection_rate < 0.0
            || self.max_withdrawal_rate < 0.0
            || self.injection_loss < 0.0
            || !(0.0..1.0).contains(&self.withdrawal_loss)
            || self.injection_cost < 0.0
            || self.withdrawal_cost < 0.0
            || self.t_grid == 0
            || self.x_grid < 2
        {
            return Err(CommodityError::InvalidInput(
                "invalid FdExtOuStorageSpec capacity, load, rates, losses, or grid sizes".into(),
            ));
        }
        if let Some(ig) = self.inventory_grid
            && ig < 2
        {
            return Err(CommodityError::InvalidInput(
                "inventory_grid when specified must be >= 2".into(),
            ));
        }
        if let Some(ratchets) = &self.ratchets
            && (ratchets.len() < 2
                || ratchets.iter().any(|r| {
                    !r.inventory.is_finite()
                        || !r.max_injection.is_finite()
                        || !r.max_withdrawal.is_finite()
                        || r.max_injection < 0.0
                        || r.max_withdrawal < 0.0
                })
                || ratchets
                    .windows(2)
                    .any(|w| w[1].inventory <= w[0].inventory))
        {
            return Err(CommodityError::InvalidInput(
                "ratchets must have >= 2 strictly increasing inventory points with non-negative rates".into(),
            ));
        }
        if let Some(sh) = &self.shape
            && (sh.iter().any(|(t, v)| !t.is_finite() || !v.is_finite())
                || sh.windows(2).any(|w| w[1].0 < w[0].0))
        {
            return Err(CommodityError::InvalidInput(
                "shape schedule must have sorted finite times and values".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    fn rates_at_inventory(&self, inv: f64) -> (f64, f64) {
        let Some(ratchets) = &self.ratchets else {
            return (self.max_injection_rate, self.max_withdrawal_rate);
        };
        if inv <= ratchets[0].inventory {
            return (ratchets[0].max_injection, ratchets[0].max_withdrawal);
        }
        let last = ratchets.len() - 1;
        if inv >= ratchets[last].inventory {
            return (ratchets[last].max_injection, ratchets[last].max_withdrawal);
        }
        let idx = ratchets
            .partition_point(|r| r.inventory <= inv)
            .saturating_sub(1)
            .min(last - 1);
        let r0 = ratchets[idx];
        let r1 = ratchets[idx + 1];
        let w = (inv - r0.inventory) / (r1.inventory - r0.inventory);
        (
            r0.max_injection + w * (r1.max_injection - r0.max_injection),
            r0.max_withdrawal + w * (r1.max_withdrawal - r0.max_withdrawal),
        )
    }

    fn build_inventory_grid(&self) -> Vec<f64> {
        if let Some(nv) = self.inventory_grid {
            let step = self.capacity / ((nv - 1) as f64);
            return (0..nv).map(|i| (i as f64) * step).collect();
        }
        let rate = self
            .max_injection_rate
            .min(self.max_withdrawal_rate)
            .max(self.capacity / 50.0);
        if rate <= 0.0 {
            return vec![0.0, self.capacity];
        }
        // QuantLib elevator mesher: {level, capacity - level} deduplicated within machine tolerance.
        let mut vals = vec![0.0, self.capacity];
        let mut level = 0.0;
        let max_iters = ((self.capacity / rate).ceil() as usize).min(2000) + 1;
        for _ in 0..max_iters {
            if level > self.capacity {
                break;
            }
            vals.push(level);
            vals.push((self.capacity - level).max(0.0));
            level += rate;
        }
        vals.sort_by(f64::total_cmp);
        let tol = 100.0 * f64::EPSILON * self.capacity.max(1.0);
        vals.dedup_by(|a, b| (*a - *b).abs() <= tol);
        if vals.len() < 2 {
            vec![0.0, self.capacity]
        } else {
            vals
        }
    }
}

#[inline]
fn interp_1d_linear(xs: &[f64], ys: &[f64], target: f64) -> f64 {
    let n = xs.len();
    if target <= xs[0] {
        return ys[0];
    }
    if target >= xs[n - 1] {
        return ys[n - 1];
    }
    let idx = xs
        .partition_point(|&v| v <= target)
        .saturating_sub(1)
        .min(n - 2);
    let w = (target - xs[idx]) / (xs[idx + 1] - xs[idx]);
    ys[idx] + w * (ys[idx + 1] - ys[idx])
}

#[inline]
fn storage_cashflow(spec: &FdExtOuStorageSpec, spot: f64, delta_inv: f64) -> f64 {
    if delta_inv >= 0.0 {
        // Inject `delta_inv` into cavern: purchase `delta_inv * (1 + injection_loss)` + variable cost.
        -delta_inv * (spot * (1.0 + spec.injection_loss) + spec.injection_cost)
    } else {
        let wd = -delta_inv;
        wd * (spot * (1.0 - spec.withdrawal_loss) - spec.withdrawal_cost)
    }
}

fn optimize_storage_fiber(
    spec: &FdExtOuStorageSpec,
    inv_grid: &[f64],
    spot: f64,
    cont_values: &[f64],
    out_values: &mut [f64],
) {
    let nv = inv_grid.len();
    let v_min = inv_grid[0];
    let v_max = inv_grid[nv - 1];

    for iv in 0..nv {
        let v = inv_grid[iv];
        let (r_inj, r_wd) = spec.rates_at_inventory(v);
        let max_wd = (v - v_min).min(r_wd).max(0.0);
        let max_inj = (v_max - v).min(r_inj).max(0.0);

        let mut best = cont_values[iv];
        if max_inj > 0.0 {
            let buy_val = interp_1d_linear(inv_grid, cont_values, v + max_inj)
                + storage_cashflow(spec, spot, max_inj);
            best = best.max(buy_val);
        }
        if max_wd > 0.0 {
            let sell_val = interp_1d_linear(inv_grid, cont_values, v - max_wd)
                + storage_cashflow(spec, spot, -max_wd);
            best = best.max(sell_val);
        }

        // Check all intermediate inventory grid nodes inside (v - max_wd, v + max_inj)
        let lo = v - max_wd;
        let hi = v + max_inj;
        let start_k = inv_grid.partition_point(|&vk| vk <= lo);
        for k in start_k..nv {
            let vk = inv_grid[k];
            if vk >= hi {
                break;
            }
            if k != iv {
                let candidate = cont_values[k] + storage_cashflow(spec, spot, vk - v);
                best = best.max(candidate);
            }
        }
        out_values[iv] = best;
    }
}

/// Prices a gas/commodity storage facility under an extended Ornstein–Uhlenbeck process
/// (`QuantLib::FdSimpleExtOUStorageEngine`) with optional cavern-pressure ratchet constraints.
pub fn price_fd_ext_ou_storage(
    process: &ExtendedOuParams,
    spec: &FdExtOuStorageSpec,
) -> Result<f64, CommodityError> {
    process.validate()?;
    spec.validate()?;

    let maturity = *spec.exercise_times.last().unwrap_or(&0.0);
    let x_loc = build_ou_1d_mesher(spec.x_grid, process, maturity);
    let inv_grid = spec.build_inventory_grid();
    let nx = x_loc.len();
    let nv = inv_grid.len();

    let f_mat = eval_shape_schedule(spec.shape.as_deref(), maturity);
    let mut values = vec![0.0; nx * nv];
    if spec.liquidate_terminal_inventory {
        let liq_factor = 1.0 - spec.withdrawal_loss;
        for iv in 0..nv {
            for ix in 0..nx {
                let spot = (f_mat + x_loc[ix]).exp();
                values[ix + nx * iv] = spot * inv_grid[iv] * liq_factor;
            }
        }
    }

    let mut op = ExtOu1dOp::new(x_loc.clone(), nv, *process, spec.discount_rate);
    let mut slices = vec![values];
    let ex_times = &spec.exercise_times;
    let shape_ref = spec.shape.as_deref();

    rollback_slices(
        &mut op,
        &mut slices,
        maturity,
        0.0,
        spec.t_grid,
        ex_times,
        spec.scheme,
        |sl, t, is_stop| {
            if !is_stop {
                return;
            }
            if !ex_times.iter().any(|&et| (et - t).abs() <= 1e-12) {
                return;
            }
            let ft = eval_shape_schedule(shape_ref, t);
            let grid_vals = &mut sl[0];
            let mut cont_fiber = vec![0.0; nv];
            let mut next_fiber = vec![0.0; nv];
            for ix in 0..nx {
                let spot = (ft + x_loc[ix]).exp();
                for iv in 0..nv {
                    cont_fiber[iv] = grid_vals[ix + nx * iv];
                }
                optimize_storage_fiber(spec, &inv_grid, spot, &cont_fiber, &mut next_fiber);
                for iv in 0..nv {
                    grid_vals[ix + nx * iv] = next_fiber[iv];
                }
            }
        },
    );

    Ok(interpolate_2d_cubic(
        &x_loc,
        &inv_grid,
        &slices[0],
        process.u0,
        spec.initial_load,
    ))
}

/// Prices a storage facility under the full 2-factor Kluge jump-OU spot process
/// (`ln S_t = f(t) + X_t + Y_t`) on a 3D `(X, Y, Inventory)` lattice with ratchet constraints.
pub fn price_fd_ext_ou_jump_storage(
    process: &ExtOuWithJumpsParams,
    spec: &FdExtOuStorageSpec,
    y_grid: usize,
) -> Result<f64, CommodityError> {
    process.validate()?;
    spec.validate()?;
    if y_grid < 2 {
        return Err(CommodityError::InvalidInput(
            "price_fd_ext_ou_jump_storage requires y_grid >= 2".into(),
        ));
    }

    let maturity = *spec.exercise_times.last().unwrap_or(&0.0);
    let ou_x = process.ou_params();
    let x_loc = build_ou_1d_mesher(spec.x_grid, &ou_x, maturity);
    let y_loc = build_exp_jump_1d_mesher(
        y_grid,
        process.beta,
        process.jump_intensity,
        process.eta,
        process.y0,
        1e-3,
    );
    let inv_grid = spec.build_inventory_grid();
    let nx = x_loc.len();
    let ny = y_loc.len();
    let nv = inv_grid.len();
    let n_pts = nx * ny;

    let f_mat = eval_shape_schedule(spec.shape.as_deref(), maturity);
    let mut slices = vec![vec![0.0; n_pts]; nv];
    if spec.liquidate_terminal_inventory {
        let liq_factor = 1.0 - spec.withdrawal_loss;
        for iv in 0..nv {
            for iy in 0..ny {
                for ix in 0..nx {
                    let spot = (f_mat + x_loc[ix] + y_loc[iy]).exp();
                    slices[iv][ix + nx * iy] = spot * inv_grid[iv] * liq_factor;
                }
            }
        }
    }

    let mut op = ExtOuJump2dOp::new(x_loc.clone(), &y_loc, process, spec.discount_rate, 16);
    let ex_times = &spec.exercise_times;
    let shape_ref = spec.shape.as_deref();

    rollback_slices(
        &mut op,
        &mut slices,
        maturity,
        0.0,
        spec.t_grid,
        ex_times,
        spec.scheme,
        |sl, t, is_stop| {
            if !is_stop {
                return;
            }
            if !ex_times.iter().any(|&et| (et - t).abs() <= 1e-12) {
                return;
            }
            let ft = eval_shape_schedule(shape_ref, t);
            let mut cont_fiber = vec![0.0; nv];
            let mut next_fiber = vec![0.0; nv];
            for (iy, &yv) in y_loc.iter().enumerate() {
                for (ix, &xv) in x_loc.iter().enumerate() {
                    let idx = ix + nx * iy;
                    let spot = (ft + xv + yv).exp();
                    for iv in 0..nv {
                        cont_fiber[iv] = sl[iv][idx];
                    }
                    optimize_storage_fiber(spec, &inv_grid, spot, &cont_fiber, &mut next_fiber);
                    for iv in 0..nv {
                        sl[iv][idx] = next_fiber[iv];
                    }
                }
            }
        },
    );

    let mut inv_vals = Vec::with_capacity(nv);
    for slice in &slices {
        inv_vals.push(interpolate_2d_cubic(
            &x_loc, &y_loc, slice, process.x0, process.y0,
        ));
    }
    let spline_inv = NaturalCubicSpline::new(inv_grid, inv_vals);
    Ok(spline_inv.eval(spec.initial_load))
}
