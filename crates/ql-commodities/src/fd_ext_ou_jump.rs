//! Finite-difference / PIDE engines for extended Ornstein–Uhlenbeck and Kluge jump-OU models:
//! - [`price_fd_ext_ou_jump_vanilla`] (`QuantLib::FdExtOUJumpVanillaEngine`)
//! - [`price_fd_ext_ou_jump_swing`] (`QuantLib::FdSimpleExtOUJumpSwingEngine`)
//! - [`price_fd_ext_ou_storage`] (`QuantLib::FdSimpleExtOUStorageEngine` + inventory ratchets)
//! - [`price_fd_ext_ou_jump_storage`] (3D `(X, Y, Inventory)` jump-OU storage engine with ratchets)

use ql_curves::YieldTermStructure;
use ql_instruments::OptionType;
use ql_math::{
    Interpolator1D, NaturalCubicSpline, gauss_laguerre, inv_norm_cdf_f64, solve_tridiagonal,
};

use crate::CommodityError;
use crate::power_spike_processes::{
    ExtOuWithJumpsParams, ExtendedOuDiscretization, ExtendedOuParams, KlugeExtOuParams, SpikeLaw,
    check_power_workspace, finite,
};
use crate::swing_storage::{include_rate_knots, inventory_grid, storage_value};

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

const MAX_FD_STEPS: usize = 1 << 23;

// The largest live arrays are the value slices, seven ADI work buffers, a mixed derivative,
// the dense jump matrix and the one-dimensional stencils and solvers.
pub(super) fn check_fd_grid(
    steps: usize,
    x: usize,
    y: usize,
    g: usize,
    slices: usize,
    scheme: FdSchemeConfig,
) -> Result<(), CommodityError> {
    if steps == 0 || steps > MAX_FD_STEPS || !scheme.theta.is_finite() || !scheme.mu.is_finite() {
        return Err(CommodityError::InvalidInput(
            "FD scheme must be finite and use 1..=2^23 steps".into(),
        ));
    }
    let points = x.saturating_mul(y).saturating_mul(g);
    let stencils = x.saturating_add(y).saturating_add(g).saturating_mul(26);
    let cells = points
        .saturating_mul(slices.saturating_add(7 + usize::from(g > 1)))
        .saturating_add(y.saturating_mul(y))
        .saturating_add(stencils);
    check_power_workspace(cells.saturating_mul(size_of::<f64>()))
}

pub(super) fn extract_maturity(exercise: &FdExerciseStyle) -> Result<f64, CommodityError> {
    match exercise {
        FdExerciseStyle::European { maturity } => {
            if !maturity.is_finite() || *maturity < 0.0 {
                return Err(CommodityError::InvalidInput(
                    "European maturity must be >= 0 and finite".into(),
                ));
            }
            Ok(*maturity)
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
            Ok(*exercise_times.last().unwrap_or(&0.0))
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
            Ok(*maturity)
        }
    }
}

pub(super) fn validate_shape(
    shape: Option<&[(f64, f64)]>,
    name: &str,
) -> Result<(), CommodityError> {
    if let Some(sh) = shape
        && (sh.iter().any(|(t, v)| !t.is_finite() || !v.is_finite())
            || sh.windows(2).any(|w| w[1].0 < w[0].0))
    {
        return Err(CommodityError::InvalidInput(format!(
            "{name} schedule must have sorted finite times and values"
        )));
    }
    Ok(())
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
    // Distinct contractual knots can be closer than QuantLib's query tolerance.
    let exact = sh.partition_point(|&(ts, _)| ts < t);
    if exact < sh.len() && sh[exact].0 == t {
        return sh[exact].1;
    }
    let query = t - f64::EPSILON.sqrt();
    let idx = sh.partition_point(|&(ts, _)| ts < query);
    sh[idx.min(sh.len() - 1)].1
}

// QuantLib averages OU quantiles over ten maturities. After centering and
// scaling, only the time-averaged standard deviation depends on the OU.
fn ou_axis(size: usize, ou: ExtendedOuParams, t: f64) -> Vec<f64> {
    if t == 0. || ou.sigma == 0. {
        return vec![0.];
    }
    let unit = ExtendedOuParams::new(0., ou.kappa, 1., 0.);
    let width = (1..=10)
        .map(|i| unit.std_deviation(t * (i as f64 / 10.)))
        .sum::<f64>()
        / 10.;
    let eps = 1e-4;
    let dp = (1. - 2. * eps) / (size - 1) as f64;
    (0..size)
        .map(|i| width * inv_norm_cdf_f64(eps + (i as f64) * dp))
        .collect()
}

// In centered unit-volatility coordinates write G = a X + R. Without
// jumps take a=rho, eliminating the mixed derivative. Transition back
// to the jump mesher over its first half quantile cell. Bound the
// residual instantaneous correlation by 1/sqrt(2) on every mesh.
fn gas_projection(rho: f64, jump_probability: f64, ny: usize) -> f64 {
    let independent = (1. - rho) * (1. + rho);
    let cross = if rho * rho > independent {
        independent / rho
    } else {
        rho
    };
    let weight = (2. * (ny - 1) as f64 * jump_probability).min(1.);
    rho - weight * cross
}

fn residual_axis(
    n: usize,
    alpha: f64,
    gas: ExtendedOuParams,
    rho: f64,
    a: f64,
    t: f64,
) -> Vec<f64> {
    if a.abs() == 1. && alpha == gas.kappa {
        return vec![0.];
    }
    let mut grid = ou_axis(n, gas, t);
    if a == 0. {
        return grid;
    }
    // At |rho|=1 the residual is still random if the decay speeds
    // differ. Integrate the squared loadings without subtracting variances.
    let k = gas.kappa;
    let slow = alpha.min(k);
    let mut variance = 0.;
    ql_math::ou_moments::integrate_loadings(slow, t, |u, w| {
        let diff = (alpha - k).signum() * (-slow * u).exp() * -(-(alpha - k).abs() * u).exp_m1();
        let g = (-k * u).exp();
        variance += w * (((rho - a) * g + a * diff).powi(2) + (1. - rho) * (1. + rho) * g * g);
    });
    // A regular grid resolves the wide residual tails when transport
    // dominates diffusion. Interpolate from the original quantile mesh.
    let weight = a.abs();
    for (i, z) in grid.iter_mut().enumerate() {
        let q = 2. * i as f64 / (n - 1) as f64 - 1.;
        *z = (1. - weight) * *z + weight * 4. * variance.sqrt() * q;
    }
    grid
}

// Mesh eta * Y so even very small jump sizes have a resolved grid.
// Limit the stationary width at small decay. Once four standard
// deviations exceed the single-jump tail, the grid must resolve the
// accumulated jumps around their mean. Blend towards uniform spacing.
fn spike_axis(steps: usize, beta: f64, lambda: f64, t: f64) -> Vec<f64> {
    let eps = 1e-3_f64;
    let bt = beta * t;
    let expected = if bt <= 1. {
        lambda * t * ql_math::ou_moments::decay_ratio(bt)
    } else {
        (lambda / beta) * -(-bt).exp_m1()
    };
    let stationary = 1. / -(-beta / lambda).exp_m1();
    let dx = (1. - eps) / (steps - 1) as f64;
    let tail = -eps.ln();
    let buffer = 4. * (expected * (1. + (-bt).exp())).sqrt();
    if buffer > tail {
        let w = (tail / buffer).powi(2);
        let last = expected + buffer;
        return (0..steps)
            .map(|i| {
                let q = -(-(i as f64) * dx).ln_1p() / tail;
                let uniform = i as f64 / (steps - 1) as f64;
                last * (uniform + w * (q - uniform))
            })
            .collect();
    }
    let scale = stationary.min(1. + expected / tail);
    (0..steps)
        .map(|i| -scale * (-(i as f64) * dx).ln_1p())
        .collect()
}

/// 1D finite-difference first and second derivative stencils matching QuantLib
/// `FirstDerivativeOp` and `SecondDerivativeOp`.
#[derive(Clone, Debug)]
struct Stencil1D {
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
struct Tridiag1D {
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
            // A projected residual can have pure drift, even with both
            // physical volatilities nonzero. Upwind if central drift wins.
            if k > 0 && k + 1 < n && ou.sigma < 1. && (op.low[k] < 0. || op.up[k] < 0.) {
                op.low[k] = (-drift).max(0.) / (loc[k] - loc[k - 1]);
                op.up[k] = drift.max(0.) / (loc[k + 1] - loc[k]);
                op.diag[k] = -op.low[k] - op.up[k] - discount_rate;
            }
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
///
/// For bounded payoffs (`clamp_tail = true`), jumps past `y_last` clamp `s <= 1.0` so every
/// off-diagonal transition weight stays non-negative.
fn build_spike_integro_matrix(
    y_loc: &[f64],
    jump_intensity: f64,
    fit: f64,
    quad_order: usize,
    clamp_tail: bool,
) -> Vec<f64> {
    let ny = y_loc.len();
    let mut mat = vec![0.0; ny * ny];
    let rule = gauss_laguerre(quad_order, 0.0)
        .expect("Gauss-Laguerre quadrature with s = 0.0 is always valid");
    let y_last = y_loc[ny - 1];
    for iy in 0..ny {
        mat[iy * ny + iy] -= jump_intensity;
        let y = y_loc[iy];
        for (&z_i, &w_i) in rule.nodes().iter().zip(rule.weights()) {
            let ys = y + z_i;
            let l = if ys > y_last {
                ny - 2
            } else {
                y_loc[..ny - 1]
                    .partition_point(|&v| v <= ys)
                    .saturating_sub(1)
                    .min(ny - 2)
            };
            let h = y_loc[l + 1] - y_loc[l];
            let u = ys - y_loc[l];
            let mut s = if fit == 0. {
                u / h
            } else {
                (fit * u).exp_m1() / (fit * h).exp_m1()
            };
            if clamp_tail {
                s = s.min(1.0);
            }
            mat[iy * ny + l] += w_i * jump_intensity * (1.0 - s);
            mat[iy * ny + l + 1] += w_i * jump_intensity * s;
        }
    }
    mat
}

/// Performs one ADI time step from `t` back to `t - dt` on a batch of independent state slices,
/// substepping for the explicit jump and drift terms.
fn adi_step_slices(
    op: &mut PowerOp<'_>,
    slices: &mut [Vec<f64>],
    t: f64,
    dt: f64,
    scheme: FdSchemeConfig,
) -> Result<(), CommodityError> {
    if dt <= 0.0 || slices.is_empty() || op.directions.is_empty() {
        return Ok(());
    }
    // Keep dt * (jump rate + maximum outgoing transport rate) <= 1/2.
    // Capping the subdivision count would run an unstable explicit step.
    let needed = (dt * op.explicit_rate * 2.).ceil();
    if !needed.is_finite() || needed.max(1.) > op.remaining_steps as f64 {
        return Err(CommodityError::InvalidInput(
            "FD rollback including CFL subdivisions exceeds 2^23 steps".into(),
        ));
    }
    let substeps = (needed as usize).max(1);
    op.remaining_steps -= substeps;

    let n_pts = slices[0].len();
    let n_dirs = op.directions.len();
    let mut l_a = vec![0.0; n_pts];
    let mut y0 = vec![0.0; n_pts];
    let mut y = vec![0.0; n_pts];
    let mut dir_buf = vec![0.0; n_pts];
    let mut rhs = vec![0.0; n_pts];
    let mut diff = vec![0.0; n_pts];
    let mut yt = vec![0.0; n_pts];

    let sub_dt = dt / substeps as f64;
    let t_end = (t - dt).max(0.0);

    for sub in 0..substeps {
        let cur_t = t - sub as f64 * sub_dt;
        let cur_low = if sub + 1 == substeps {
            t_end
        } else {
            (t - (sub + 1) as f64 * sub_dt).max(t_end)
        };
        op.set_time(cur_low, cur_t)?;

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
                    y[idx] = a[idx] + sub_dt * l_a[idx];
                }
                for d in 0..n_dirs {
                    op.solve_splitting(d, &y, -sub_dt, &mut yt);
                    std::mem::swap(&mut y, &mut yt);
                }
                a.copy_from_slice(&y);
            }
            continue;
        }

        for a in slices.iter_mut() {
            op.apply(a, &mut l_a);
            for idx in 0..n_pts {
                y0[idx] = a[idx] + sub_dt * l_a[idx];
            }
            y.copy_from_slice(&y0);

            for d in 0..n_dirs {
                op.apply_direction(d, a, &mut dir_buf);
                let scale = scheme.theta * sub_dt;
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
                let mu_dt = scheme.mu * sub_dt;
                for idx in 0..n_pts {
                    yt[idx] = y0[idx] + mu_dt * l_a[idx];
                }
                for d in 0..n_dirs {
                    op.apply_direction(d, &y, &mut dir_buf);
                    let scale = scheme.theta * sub_dt;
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
    Ok(())
}

/// Backward rollback from `from` to `to` hitting sorted `stopping_times` exactly
/// (matching `QuantLib::FiniteDifferenceModel::rollbackImpl`).
#[allow(clippy::too_many_arguments)]
pub(super) fn rollback_slices<F>(
    op: &mut PowerOp<'_>,
    slices: &mut [Vec<f64>],
    from: f64,
    to: f64,
    steps: usize,
    stopping_times: &[f64],
    scheme: FdSchemeConfig,
    mut on_step_or_stop: F,
) -> Result<(), CommodityError>
where
    F: FnMut(&mut [Vec<f64>], f64, bool) -> Result<(), CommodityError>,
{
    // Keep distinct contractual observations, including adjacent floats.
    // A grid point is an exercise only when the corresponding stop is consumed.
    let mut stops: Vec<_> = stopping_times
        .iter()
        .copied()
        .filter(|&t| to <= t && t <= from)
        .map(|t| (t, true))
        .collect();
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    stops.dedup_by(|a, b| a.0 == b.0);
    let theta = 0.99 * (1. / 365_f64).min(stops.first().map_or(from, |s| s.0));
    if theta > to && theta < from {
        stops.insert(0, (theta, false));
    }
    if stops.last().is_some_and(|s| s.0 == from) {
        stops.pop();
        on_step_or_stop(slices, from, true)?;
    }
    let dt = (from - to) / steps as f64;
    let mut now = from;
    for i in 1..=steps {
        if now <= to {
            break;
        }
        let next = if i == steps { to } else { (now - dt).max(to) };
        while let Some(&(t, user_stop)) = stops.last()
            && t >= next
        {
            stops.pop();
            adi_step_slices(op, slices, now, now - t, scheme)?;
            on_step_or_stop(slices, t, user_stop)?;
            now = t;
        }
        if next < now {
            adi_step_slices(op, slices, now, now - next, scheme)?;
            on_step_or_stop(slices, next, false)?;
            now = next;
        }
    }
    Ok(())
}

fn at_zero(grid: &[f64], values: Vec<f64>) -> Result<f64, CommodityError> {
    if grid.len() == 1 {
        return finite(values[0]);
    }
    let spline = NaturalCubicSpline::try_new(grid.to_vec(), values).map_err(|_| {
        CommodityError::InvalidInput("invalid FD interpolation grid or values".into())
    })?;
    finite(spline.eval(0.))
}

/// Applies a 1D tridiagonal operator (with optional dense integro matrix) along a strided axis.
fn apply_fiber_1d_integro(
    op: &Tridiag1D,
    integro: Option<&[f64]>,
    stride: usize,
    u: &[f64],
    out: &mut [f64],
    add_into: bool,
) {
    let len = op.n;
    let block = len * stride;
    let outer = u.len() / block;
    if stride == 1 && !add_into && integro.is_none() {
        for o in 0..outer {
            let off = o * len;
            op.apply_1d(&u[off..off + len], &mut out[off..off + len]);
        }
        return;
    }
    let mut f_in = vec![0.0; len];
    let mut f_out = vec![0.0; len];
    for o in 0..outer {
        let base = o * block;
        for inner in 0..stride {
            for k in 0..len {
                f_in[k] = u[base + k * stride + inner];
            }
            op.apply_1d(&f_in, &mut f_out);
            if let Some(mat) = integro {
                for row_i in 0..len {
                    let row = &mat[row_i * len..(row_i + 1) * len];
                    let mut acc = 0.0;
                    for col_j in 0..len {
                        acc += row[col_j] * f_in[col_j];
                    }
                    f_out[row_i] += acc;
                }
            }
            if add_into {
                for k in 0..len {
                    out[base + k * stride + inner] += f_out[k];
                }
            } else {
                for k in 0..len {
                    out[base + k * stride + inner] = f_out[k];
                }
            }
        }
    }
}

/// Solves `(I + a * op) out = rhs` along a strided 1D axis.
fn solve_fiber_tridiag(op: &Tridiag1D, a: f64, stride: usize, rhs: &[f64], out: &mut [f64]) {
    let (low, diag, up) = op.system_bands(a);
    let len = op.n;
    let block = len * stride;
    let outer = rhs.len() / block;
    let mut scratch = vec![0.0; len];
    if stride == 1 {
        for o in 0..outer {
            let off = o * len;
            solve_tridiagonal(
                &low,
                &diag,
                &up,
                &rhs[off..off + len],
                &mut out[off..off + len],
                &mut scratch,
            );
        }
        return;
    }
    let mut f_rhs = vec![0.0; len];
    let mut f_sol = vec![0.0; len];
    for o in 0..outer {
        let base = o * block;
        for inner in 0..stride {
            for k in 0..len {
                f_rhs[k] = rhs[base + k * stride + inner];
            }
            solve_tridiagonal(&low, &diag, &up, &f_rhs, &mut f_sol, &mut scratch);
            for k in 0..len {
                out[base + k * stride + inner] = f_sol[k];
            }
        }
    }
}

/// Returns the exact contractual index only at a consumed stop.
#[inline]
pub(crate) fn match_exercise_time(ex_times: &[f64], t: f64, is_stop: bool) -> Option<usize> {
    if !is_stop {
        return None;
    }
    let i = ex_times.partition_point(|&et| et < t);
    (ex_times.get(i) == Some(&t)).then_some(i)
}

fn ou_mean(ou: ExtendedOuParams, t: f64) -> f64 {
    ExtendedOuParams {
        discretization: ExtendedOuDiscretization::Trapezoidal,
        ..ou
    }
    .expectation(0., ou.u0, t)
}

pub(super) fn check_spot_moment(
    power: &ExtOuWithJumpsParams,
    t: f64,
) -> Result<(), CommodityError> {
    if t > 0. && power.jump_intensity > 0. && power.eta <= 1. {
        return Err(CommodityError::InvalidInput(
            "unbounded power payoff requires exponential spike rate eta > 1".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct Discount<'a> {
    pub rate: f64,
    pub curve: Option<&'a dyn YieldTermStructure<f64>>,
}

impl Discount<'_> {
    pub fn flat(rate: f64) -> Self {
        Self { rate, curve: None }
    }
    pub fn df(self, t: f64) -> Result<f64, CommodityError> {
        let df = if t == 0. {
            1.
        } else {
            self.curve
                .map_or_else(|| (-self.rate * t).exp(), |c| c.discount_factor(t))
        };
        if df > 0. && df.is_finite() {
            Ok(df)
        } else {
            Err(CommodityError::InvalidInput(
                "power discount factor must be finite and positive".into(),
            ))
        }
    }
}

// X(t) = m(t) + sigma Z(t), Y(t) = exp(-beta t) Y(0) + J(t).
// The residual factors start at zero. The same mesh works as volatility
// tends to zero, independent of how far the deterministic trajectory moves.
pub(super) struct PowerGrid<'a> {
    x: Vec<f64>,
    y: Vec<f64>,
    g: Vec<f64>,
    ou: ExtendedOuParams,
    gas: Option<ExtendedOuParams>,
    gas_loading: f64,
    spike: f64,
    decay: f64,
    cash: Discount<'a>,
}

impl<'a> PowerGrid<'a> {
    pub fn coupled(
        model: &KlugeExtOuParams,
        shape: [usize; 3],
        t: f64,
        discount: Discount<'a>,
    ) -> (Self, PowerOp<'a>) {
        Self::coupled_with_tail_clamp(model, shape, t, discount, false)
    }

    pub fn coupled_with_tail_clamp(
        model: &KlugeExtOuParams,
        shape: [usize; 3],
        t: f64,
        discount: Discount<'a>,
        clamp_jump_tail: bool,
    ) -> (Self, PowerOp<'a>) {
        Self::new(
            model.power.ou_params(),
            Some(&model.power),
            Some((model.gas, model.rho)),
            shape,
            t,
            16,
            discount,
            clamp_jump_tail,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        ou: ExtendedOuParams,
        spikes: Option<&ExtOuWithJumpsParams>,
        coupled: Option<(ExtendedOuParams, f64)>,
        [nx, ny, ng]: [usize; 3],
        t: f64,
        order: usize,
        discount: Discount<'a>,
        clamp_jump_tail: bool,
    ) -> (Self, PowerOp<'a>) {
        let jumps = spikes.filter(|p| p.jump_intensity > 0. && t > 0.);
        let gas = coupled.map(|(g, _)| g);
        let jump_probability = jumps.map_or(0., |p| -(-p.jump_intensity * t).exp_m1());
        let gas_loading = coupled
            .filter(|(v, _)| ou.sigma > 0. && v.sigma > 0. && t > 0.)
            .map_or(0., |(_, rho)| gas_projection(rho, jump_probability, ny));
        let g = coupled.map_or_else(
            || vec![0.],
            |(v, rho)| residual_axis(ng, ou.kappa, v, rho, gas_loading, t),
        );
        let rank_one = gas_loading != 0. && g.len() == 1;
        let mut x = ou_axis(if rank_one { nx.max(ng) } else { nx }, ou, t);
        let mut y = jumps.map_or_else(|| vec![0.], |p| spike_axis(ny, p.beta, p.jump_intensity, t));
        // Preserve the QuantLib discount splitting on the x direction
        // for the active-jump PIDE. Otherwise discount each exercise directly.
        if jumps.is_some() && x.len() == 1 {
            x.push(1.);
        }
        let mut op = PowerOp {
            directions: Vec::new(),
            jump_matrix: Vec::new(),
            explicit_rate: 0.,
            remaining_steps: MAX_FD_STEPS,
            mixed: None,
            discount: None,
        };
        let axis = |z: &[f64], p: ExtendedOuParams, sigma: f64, r: f64| {
            let unit = ExtendedOuParams::new(0., p.kappa, sigma, 0.);
            let stencil = Stencil1D::from_locations(z);
            let dir = if p.sigma > 0. {
                Tridiag1D::from_ou(z, &stencil, &unit, 0., r)
            } else {
                let mut d = Tridiag1D::zero(z.len());
                d.diag.fill(-r);
                d
            };
            (dir, stencil)
        };
        let mut x_stencil = None;
        if x.len() > 1 {
            let r = if jumps.is_some() && discount.curve.is_none() {
                discount.rate
            } else {
                0.
            };
            let (xt, stencil) = axis(&x, ou, 1., r);
            if jumps.is_some() && discount.curve.is_some() {
                op.discount = Some((discount, xt.diag.clone()));
            }
            op.directions.push((xt, 1));
            x_stencil = Some(stencil);
        }
        if let Some(p) = jumps {
            // The spot-weighted jump intensity is lambda * E[exp(J)].
            // Retain log interpolation for fast reversion. As decay slows,
            // fit the stencil and jump integral in (exp(fit * y) - 1)/fit,
            // reaching spot-linear interpolation at zero decay.
            let fit = if p.eta > 1. {
                (1. - p.beta / p.jump_intensity * (1. - 1. / p.eta)).max(0.) / p.eta
            } else {
                0.
            };
            // Stencil denominators multiply two mesh spacings. A bounded
            // put can stay in log coordinates when spot spacings overflow.
            let fit = if clamp_jump_tail
                && fit > 0.
                && (fit * y[y.len() - 1]).exp_m1() / fit > f64::MAX.sqrt()
            {
                0.
            } else {
                fit
            };
            let coord: Vec<_> = y
                .iter()
                .map(|&v| {
                    if fit == 0. {
                        v
                    } else {
                        (fit * v).exp_m1() / fit
                    }
                })
                .collect();
            let mut yt =
                Tridiag1D::from_spike_decay(&y, &Stencil1D::from_locations(&coord), p.beta);
            for (i, &v) in y.iter().enumerate() {
                let scale = (fit * v).exp();
                yt.low[i] *= scale;
                yt.diag[i] *= scale;
                yt.up[i] *= scale;
            }
            op.directions.push((yt, x.len()));
            op.jump_matrix =
                build_spike_integro_matrix(&y, p.jump_intensity, fit, order, clamp_jump_tail);
            op.explicit_rate = p.jump_intensity;
            for z in &mut y {
                *z /= p.eta;
            }
        }
        if let Some((v, rho)) = coupled.filter(|_| g.len() > 1) {
            let cross = rho - gas_loading;
            let sigma = if gas_loading == 0. {
                1.
            } else {
                cross.hypot(((1. - rho) * (1. + rho)).sqrt())
            };
            let (gt, g_stencil) = axis(&g, v, sigma, 0.);
            op.directions.push((gt, x.len() * y.len()));
            if rho != 0.
                && ou.sigma > 0.
                && let Some(x_stencil) = x_stencil
            {
                // dR has the extra drift a (alpha - kappa) X dt.
                let speed = gas_loading * (ou.kappa - v.kappa);
                let drift = (speed != 0.).then(|| {
                    let rates: Vec<_> = x.iter().map(|z| speed * z).collect();
                    let inverse: Vec<_> = g.windows(2).map(|w| 1. / (w[1] - w[0])).collect();
                    op.explicit_rate += rates.iter().map(|v| v.abs()).fold(0., f64::max)
                        * inverse.iter().copied().fold(0., f64::max);
                    (rates, inverse)
                });
                op.mixed = Some(Mixed {
                    nx: x.len(),
                    ny: y.len(),
                    ng: g.len(),
                    x_stencil,
                    g_stencil,
                    corr_coeff: cross,
                    drift,
                });
            }
        }
        let cash = if jumps.is_some() {
            Discount::flat(0.)
        } else {
            discount
        };
        let (spike, decay) = spikes.map_or((0., 0.), |p| (p.y0, p.beta));
        (
            Self {
                x,
                y,
                g,
                ou,
                gas,
                gas_loading,
                spike,
                decay,
                cash,
            },
            op,
        )
    }

    pub fn len(&self) -> usize {
        self.x.len() * self.y.len() * self.g.len()
    }

    pub fn df(&self, t: f64) -> Result<f64, CommodityError> {
        self.cash.df(t)
    }

    pub fn spots(
        &self,
        t: f64,
        p_shape: f64,
        g_shape: f64,
        mut visit: impl FnMut(usize, f64, f64),
    ) {
        let m = p_shape + ou_mean(self.ou, t) + self.spike * (-self.decay * t).exp();
        let mut prices = Vec::with_capacity(self.x.len() * self.y.len());
        for &j in &self.y {
            prices.extend(self.x.iter().map(|z| (m + self.ou.sigma * z + j).exp()));
        }
        let gas_mean = self.gas.map_or(0., |p| g_shape + ou_mean(p, t));
        let mut gas_prices = vec![
            0.;
            if self.gas_loading == 0. {
                1
            } else {
                self.x.len()
            }
        ];
        for (ig, &g) in self.g.iter().enumerate() {
            if let Some(p) = self.gas {
                for (price, &x) in gas_prices.iter_mut().zip(&self.x) {
                    *price = (gas_mean + p.sigma * (g + self.gas_loading * x)).exp();
                }
            }
            for (i, (&power, &gas)) in prices.iter().zip(gas_prices.iter().cycle()).enumerate() {
                visit(ig * prices.len() + i, power, gas);
            }
        }
    }

    pub fn value(&self, values: &[f64]) -> Result<f64, CommodityError> {
        // The residual spike starts exactly at the first y node.
        let layers = values
            .chunks_exact(self.x.len() * self.y.len())
            .map(|layer| at_zero(&self.x, layer[..self.x.len()].to_vec()))
            .collect::<Result<_, _>>()?;
        at_zero(&self.g, layers)
    }
}

struct Mixed {
    nx: usize,
    ny: usize,
    ng: usize,
    x_stencil: Stencil1D,
    g_stencil: Stencil1D,
    corr_coeff: f64,
    drift: Option<(Vec<f64>, Vec<f64>)>,
}

impl Mixed {
    fn add_mixed(&self, u: &[f64], out: &mut [f64]) {
        let nx = self.nx;
        let ny = self.ny;
        let ng = self.ng;
        let slab = nx * ny;
        if let Some((rates, inverse)) = &self.drift {
            // Upwind each edge of R. At the two truncation boundaries
            // only inward drift contributes.
            for (ig, &inv_h) in inverse.iter().enumerate() {
                for iy in 0..ny {
                    let row = ig * slab + iy * nx;
                    for (ix, &speed) in rates.iter().enumerate() {
                        let lo = row + ix;
                        let hi = lo + slab;
                        let target = if speed >= 0. { lo } else { hi };
                        out[target] += speed * inv_h * (u[hi] - u[lo]);
                    }
                }
            }
        }
        if self.corr_coeff == 0. {
            return;
        }

        let mut du_dx = vec![0.0; nx * ng];

        for iy in 0..ny {
            // 1. First derivative along X for each ig
            for ig in 0..ng {
                let base = iy * nx + ig * slab;
                let row_u = &u[base..base + nx];
                let dst = &mut du_dx[ig * nx..(ig + 1) * nx];
                dst[0] = self.x_stencil.dx_diag[0] * row_u[0] + self.x_stencil.dx_up[0] * row_u[1];
                for ix in 1..nx - 1 {
                    dst[ix] = self.x_stencil.dx_low[ix] * row_u[ix - 1]
                        + self.x_stencil.dx_diag[ix] * row_u[ix]
                        + self.x_stencil.dx_up[ix] * row_u[ix + 1];
                }
                dst[nx - 1] = self.x_stencil.dx_low[nx - 1] * row_u[nx - 2]
                    + self.x_stencil.dx_diag[nx - 1] * row_u[nx - 1];
            }
            // 2. First derivative along G scaled by corr_coeff
            let c = self.corr_coeff;
            for ix in 0..nx {
                out[iy * nx + ix] += c
                    * (self.g_stencil.dx_diag[0] * du_dx[ix]
                        + self.g_stencil.dx_up[0] * du_dx[nx + ix]);
                for ig in 1..ng - 1 {
                    let dg = self.g_stencil.dx_low[ig] * du_dx[(ig - 1) * nx + ix]
                        + self.g_stencil.dx_diag[ig] * du_dx[ig * nx + ix]
                        + self.g_stencil.dx_up[ig] * du_dx[(ig + 1) * nx + ix];
                    out[ig * slab + iy * nx + ix] += c * dg;
                }
                let last = ng - 1;
                let dg_last = self.g_stencil.dx_low[last] * du_dx[(last - 1) * nx + ix]
                    + self.g_stencil.dx_diag[last] * du_dx[last * nx + ix];
                out[last * slab + iy * nx + ix] += c * dg_last;
            }
        }
    }
}

pub(super) struct PowerOp<'a> {
    directions: Vec<(Tridiag1D, usize)>,
    jump_matrix: Vec<f64>,
    explicit_rate: f64,
    remaining_steps: usize,
    mixed: Option<Mixed>,
    discount: Option<(Discount<'a>, Vec<f64>)>,
}

impl PowerOp<'_> {
    fn set_time(&mut self, lo: f64, hi: f64) -> Result<(), CommodityError> {
        if let Some((d, diagonal)) = &self.discount
            && let Some(c) = d.curve
        {
            let r = if hi - lo > 1e-12 {
                (d.df(lo)? / d.df(hi)?).ln() / (hi - lo)
            } else {
                c.instantaneous_forward(0.5 * (lo + hi))
            };
            finite(r)?;
            for (v, &base) in self.directions[0].0.diag.iter_mut().zip(diagonal) {
                *v = base - r;
            }
        }
        Ok(())
    }

    fn apply(&self, u: &[f64], out: &mut [f64]) {
        for (dir, (op, stride)) in self.directions.iter().enumerate() {
            let jump = dir == 1 && !self.jump_matrix.is_empty();
            apply_fiber_1d_integro(
                op,
                jump.then_some(self.jump_matrix.as_slice()),
                *stride,
                u,
                out,
                dir > 0,
            );
        }
        if let Some(m) = &self.mixed {
            m.add_mixed(u, out);
        }
    }

    fn apply_direction(&self, dir: usize, u: &[f64], out: &mut [f64]) {
        let (op, stride) = &self.directions[dir];
        apply_fiber_1d_integro(op, None, *stride, u, out, false);
    }

    fn solve_splitting(&self, dir: usize, rhs: &[f64], a: f64, out: &mut [f64]) {
        let (op, stride) = &self.directions[dir];
        solve_fiber_tridiag(op, a, *stride, rhs, out);
    }
}

/// Exercise style for [`FdExtOuJumpVanillaSpec`].
#[derive(Clone, Debug, PartialEq)]
pub enum FdExerciseStyle {
    European { maturity: f64 },
    Bermudan { exercise_times: Vec<f64> },
    American { start_time: f64, maturity: f64 },
}

impl FdExerciseStyle {
    pub(super) fn terminal_only(&self, maturity: f64) -> bool {
        match self {
            Self::European { .. } => true,
            Self::Bermudan { exercise_times } => exercise_times[0] == maturity,
            Self::American { start_time, .. } => *start_time == maturity,
        }
    }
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

// With deterministic OU diffusion, a terminal put exercises up to a
// single spike threshold. Its payoff is bounded even when eta <= 1.
fn spike_put(p: &ExtOuWithJumpsParams, t: f64, shape: f64, k: f64) -> Result<f64, CommodityError> {
    let base = ExtOuWithJumpsParams {
        jump_intensity: 0.,
        ..*p
    }
    .forward_price(t, shape)?;
    if k <= base {
        return Ok(0.);
    }
    let cut = ql_math::scaled_math::log_ratio(k, base);
    SpikeLaw::new(p, t).average(|y| Ok(-k * (y - cut).min(0.).exp_m1()), cut, 0.)
}

/// Prices a European, Bermudan, or American option under the 2D Kluge jump-OU model
/// (`QuantLib::FdExtOUJumpVanillaEngine`).
///
/// With no incoming jumps, European exercise uses Black's formula with
/// the exact OU terminal mean and variance. A zero-strike European call
/// always uses the discounted forward. A European put with deterministic
/// diffusion integrates the spike density. The jump PIDE uses the QuantLib
/// log-price interpolation for fast reversion, moving to spot-linear
/// interpolation as decay tends to zero. Check time and jump-grid
/// convergence. The finite tail extrapolation can leave a material
/// put-call parity residual, especially near the moment boundary.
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
    validate_shape(spec.shape.as_deref(), "shape")?;
    check_fd_grid(spec.t_grid, spec.x_grid, spec.y_grid, 1, 1, spec.scheme)?;
    let maturity = extract_maturity(&spec.exercise)?;
    let (bermudan_stops, american_start): (&[f64], _) = match &spec.exercise {
        FdExerciseStyle::European { .. } => (&[], None),
        FdExerciseStyle::Bermudan { exercise_times } => (exercise_times, None),
        FdExerciseStyle::American { start_time, .. } => {
            (std::slice::from_ref(start_time), Some(*start_time))
        }
    };

    if maturity == 0.0 {
        let f0 = eval_shape_schedule(spec.shape.as_deref(), 0.0);
        let s0 = (f0 + process.x0 + process.y0).exp();
        return s0
            .is_finite()
            .then(|| vanilla_payoff(spec.option_type, spec.strike, s0))
            .ok_or_else(|| CommodityError::InvalidInput("non-finite exercise spot".into()));
    }

    let shape = spec.shape.as_deref();
    if spec.option_type == OptionType::Call {
        check_spot_moment(process, maturity)?;
    }
    if spec.option_type == OptionType::Put && spec.strike == 0. {
        return Ok(0.);
    }
    if spec.exercise.terminal_only(maturity) && (process.jump_intensity == 0. || spec.strike == 0.)
    {
        let f = process.forward_price(maturity, eval_shape_schedule(shape, maturity))?;
        let df = (-spec.discount_rate * maturity).exp();
        return finite(ql_vol::black76_price(
            f,
            spec.strike,
            process.ou_params().std_deviation(maturity),
            1.,
            df,
            spec.option_type.is_call(),
        ));
    }
    if spec.exercise.terminal_only(maturity)
        && spec.option_type == OptionType::Put
        && process.sigma == 0.
    {
        let df = Discount::flat(spec.discount_rate).df(maturity)?;
        return finite(
            df * spike_put(
                process,
                maturity,
                eval_shape_schedule(shape, maturity),
                spec.strike,
            )?,
        );
    }
    let (mesh, mut op) = PowerGrid::new(
        process.ou_params(),
        Some(process),
        None,
        [spec.x_grid, spec.y_grid, 1],
        maturity,
        32,
        Discount::flat(spec.discount_rate),
        spec.option_type == OptionType::Put,
    );
    let exercise = |t: f64, values: &mut [f64]| -> Result<(), CommodityError> {
        let df = mesh.df(t)?;
        mesh.spots(t, eval_shape_schedule(shape, t), 0., |i, spot, _| {
            let payoff = vanilla_payoff(spec.option_type, spec.strike, spot);
            let take = df * payoff;
            if take > values[i] || !take.is_finite() {
                values[i] = take;
            }
        });
        Ok(())
    };
    let mut slices = vec![vec![0.; mesh.len()]];
    exercise(maturity, &mut slices[0])?;
    rollback_slices(
        &mut op,
        &mut slices,
        maturity,
        0.,
        spec.t_grid,
        bermudan_stops,
        spec.scheme,
        |v, t, stop| {
            if american_start.map_or(stop, |start| t >= start) {
                exercise(t, &mut v[0])?;
            }
            Ok(())
        },
    )?;
    mesh.value(&slices[0])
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
    validate_shape(spec.shape.as_deref(), "shape")?;
    check_fd_grid(
        spec.t_grid,
        spec.x_grid,
        spec.y_grid,
        1,
        spec.max_exercises,
        spec.scheme,
    )?;
    if spec.max_exercises == 0 {
        return Ok(0.0);
    }

    let ex_times = &spec.exercise_times;
    let maturity = ex_times[ex_times.len() - 1];
    let unbounded = process.jump_intensity > 0. && process.eta <= 1. && maturity > 0.;
    let forward = spec.payoff_style == SwingPayoffStyle::Forward;
    let call = spec.option_type == OptionType::Call;
    let first_today = ex_times[0] == 0.;
    if call || (forward && spec.min_exercises > usize::from(first_today)) {
        check_spot_moment(process, maturity)?;
    }
    // With an infinite first moment a required forward put cannot be
    // left to a future date. At most one can be settled immediately.
    let force_today = unbounded && forward && spec.min_exercises == 1;
    let shape = spec.shape.as_deref();
    let mandatory_strip = forward && spec.min_exercises == ex_times.len();
    let independent = spec.max_exercises == ex_times.len() && (!forward || spec.min_exercises == 0);
    if !call && spec.strike <= 0. && (!forward || spec.min_exercises == 0) {
        return Ok(0.);
    }
    // A strip without a joint volume constraint is a sum of forwards
    // or individual option prices. Either sign of the strike is allowed.
    let pure_puts = independent && !call && process.sigma == 0. && process.jump_intensity > 0.;
    if pure_puts
        || mandatory_strip
        || (independent && (process.jump_intensity == 0. || spec.strike <= 0.))
    {
        let sign = if call { 1. } else { -1. };
        let mut total = 0.;
        for &t in ex_times {
            let shift = eval_shape_schedule(shape, t);
            if pure_puts {
                total += Discount::flat(spec.discount_rate).df(t)?
                    * spike_put(process, t, shift, spec.strike)?;
                continue;
            }
            let f = process.forward_price(t, shift)?;
            let df = (-spec.discount_rate * t).exp();
            total += if mandatory_strip || spec.strike <= 0. {
                df * sign * (f - spec.strike)
            } else {
                ql_vol::black76_price(
                    f,
                    spec.strike,
                    process.ou_params().std_deviation(t),
                    1.,
                    df,
                    call,
                )
            };
        }
        return finite(total);
    }

    let (mesh, mut op) = PowerGrid::new(
        process.ou_params(),
        Some(process),
        None,
        [spec.x_grid, spec.y_grid, 1],
        maturity,
        32,
        Discount::flat(spec.discount_rate),
        // One optional right is a Bermudan vanilla. Keep QuantLib's
        // multi-right extrapolation and mandatory forward penalties.
        !call && spec.max_exercises == 1 && (!forward || spec.min_exercises == 0),
    );
    let max_ex = spec.max_exercises;
    let mut slices = vec![vec![0.; mesh.len()]; max_ex];
    rollback_slices(
        &mut op,
        &mut slices,
        maturity,
        0.,
        spec.t_grid,
        ex_times,
        spec.scheme,
        |sl, t, stop| {
            let Some(i) = match_exercise_time(ex_times, t, stop) else {
                return Ok(());
            };

            let df = mesh.df(t)?;
            mesh.spots(t, eval_shape_schedule(shape, t), 0., |idx, spot, _| {
                let intrinsic = if call {
                    spot - spec.strike
                } else {
                    spec.strike - spot
                };
                let cash = df
                    * if forward {
                        intrinsic
                    } else {
                        intrinsic.max(0.)
                    };
                // Ascending usage reads the unmodified next-right slice.
                for k in 0..max_ex {
                    let future = if k + 1 < max_ex { sl[k + 1][idx] } else { 0. };
                    let take = future + cash;
                    let mandatory = if force_today {
                        i == 0 && k == 0
                    } else {
                        k + ex_times.len() - i <= spec.min_exercises
                    };
                    if mandatory || take > sl[k][idx] || take.is_nan() {
                        sl[k][idx] = take;
                    }
                }
            });
            Ok(())
        },
    )?;
    mesh.value(&slices[0])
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
    /// Initial node count. The automatic mesh adds reachable inventory kinks
    /// (up to 256), ratchet knots and the exact opening load.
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
                    !(0. ..=self.capacity).contains(&r.inventory)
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
        validate_shape(self.shape.as_deref(), "shape")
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

    fn build_inventory_grid(&self) -> Result<Vec<f64>, CommodityError> {
        // Keep the opening load and the physical breakpoints as exact nodes.
        // Match the work limit of the two-factor inventory solver.
        const LIMIT: usize = 4096;
        let err = || {
            CommodityError::InvalidInput(
                "storage inventory grid exceeds 4096 slices or is unrepresentable".into(),
            )
        };
        let points = self.inventory_grid.unwrap_or(2);
        if points > LIMIT {
            return Err(err());
        }
        let mut anchors = Vec::new();
        if let Some(ratchets) = &self.ratchets {
            if ratchets.len() > LIMIT {
                return Err(err());
            }
            anchors.extend(ratchets.iter().map(|r| r.inventory));
        } else {
            let rates = std::iter::repeat_n(
                (self.max_injection_rate, self.max_withdrawal_rate),
                self.exercise_times.len(),
            );
            include_rate_knots(
                &mut anchors,
                self.capacity,
                rates,
                LIMIT.saturating_sub(points + 1).min(256),
            );
        }
        // Keep a useful uniform background for ratchets or incommensurate
        // limits without changing the exact symmetric elevator grid.
        let points = if self.inventory_grid.is_none()
            && (self.ratchets.is_some() || self.max_injection_rate != self.max_withdrawal_rate)
        {
            51
        } else {
            points
        };
        anchors.push(self.initial_load);
        inventory_grid(self.capacity, points, &anchors, LIMIT).ok_or_else(err)
    }
}

/// Prices an extended-OU storage facility with optional cavern-pressure ratchets.
pub fn price_fd_ext_ou_storage(
    process: &ExtendedOuParams,
    spec: &FdExtOuStorageSpec,
) -> Result<f64, CommodityError> {
    process.validate()?;
    price_storage(*process, None, spec, 1)
}

/// Storage under a Kluge jump-OU process. A reachable future sale or
/// positive terminal liquidation requires the first spot moment.
pub fn price_fd_ext_ou_jump_storage(
    process: &ExtOuWithJumpsParams,
    spec: &FdExtOuStorageSpec,
    y_grid: usize,
) -> Result<f64, CommodityError> {
    process.validate()?;
    if y_grid < 2 {
        return Err(CommodityError::InvalidInput(
            "price_fd_ext_ou_jump_storage requires y_grid >= 2".into(),
        ));
    }
    price_storage(process.ou_params(), Some(process), spec, y_grid)
}

fn price_storage(
    ou: ExtendedOuParams,
    power: Option<&ExtOuWithJumpsParams>,
    spec: &FdExtOuStorageSpec,
    ny: usize,
) -> Result<f64, CommodityError> {
    spec.validate()?;
    let inventory = spec.build_inventory_grid()?;
    check_fd_grid(
        spec.t_grid,
        spec.x_grid,
        ny,
        1,
        inventory.len(),
        spec.scheme,
    )?;
    let maturity = spec.exercise_times[spec.exercise_times.len() - 1];
    let shape = spec.shape.as_deref();
    let idle = spec.ratchets.as_ref().map_or(
        spec.max_injection_rate == 0. && spec.max_withdrawal_rate == 0.,
        |r| {
            r.iter()
                .all(|q| q.max_injection == 0. && q.max_withdrawal == 0.)
        },
    );
    let single = spec.exercise_times.len() == 1;
    let liquidation = spec.liquidate_terminal_inventory;
    if idle && !liquidation {
        return Ok(0.);
    }
    // One withdrawal opportunity with no terminal credit is a call
    // on the recoverable spot. A terminal credit dominates paid withdrawal.
    let no_jumps = power.is_none_or(|p| p.jump_intensity == 0.);
    if idle || (single && (liquidation || no_jumps || spec.withdrawal_cost == 0.)) {
        let (units, cost) = if liquidation {
            (spec.initial_load, 0.)
        } else {
            (
                spec.initial_load
                    .min(spec.rates_at_inventory(spec.initial_load).1),
                spec.withdrawal_cost,
            )
        };
        if units == 0. {
            return Ok(0.);
        }
        let f = eval_shape_schedule(shape, maturity);
        let forward = match power {
            Some(p) => p.forward_price(maturity, f)?,
            None => ou.forward_price(maturity, f)?,
        } * (1. - spec.withdrawal_loss);
        let df = (-spec.discount_rate * maturity).exp();
        return finite(
            units * ql_vol::black76_price(forward, cost, ou.std_deviation(maturity), 1., df, true),
        );
    }
    if let Some(p) = power
        && p.jump_intensity > 0.
        && p.eta <= 1.
    {
        return spec.no_future_sale(p);
    }
    let (mesh, mut op) = PowerGrid::new(
        ou,
        power,
        None,
        [spec.x_grid, ny, 1],
        maturity,
        16,
        Discount::flat(spec.discount_rate),
        false,
    );
    let mut slices = vec![vec![0.; mesh.len()]; inventory.len()];
    let bounds: Vec<_> = inventory
        .iter()
        .map(|&v| {
            let (buy, sell) = spec.rates_at_inventory(v);
            ((v - sell).max(0.), (v + buy).min(spec.capacity))
        })
        .collect();
    let mut continuation = vec![0.; inventory.len()];
    rollback_slices(
        &mut op,
        &mut slices,
        maturity,
        0.,
        spec.t_grid,
        &spec.exercise_times,
        spec.scheme,
        |sl, t, stop| {
            if !stop {
                return Ok(());
            }

            let df = mesh.df(t)?;
            mesh.spots(t, eval_shape_schedule(shape, t), 0., |k, spot, _| {
                let buy = df * (spot * (1. + spec.injection_loss) + spec.injection_cost);
                let sell = df * (spot * (1. - spec.withdrawal_loss) - spec.withdrawal_cost);
                for (l, dest) in continuation.iter_mut().enumerate() {
                    *dest = if t == maturity && spec.liquidate_terminal_inventory {
                        df * spot * inventory[l] * (1. - spec.withdrawal_loss)
                    } else {
                        sl[l][k]
                    };
                }
                for (l, &v) in inventory.iter().enumerate() {
                    sl[l][k] =
                        storage_value(&continuation, &inventory, v, bounds[l], (buy, sell), 0.);
                }
            });
            Ok(())
        },
    )?;
    let opening = inventory.partition_point(|&v| v < spec.initial_load);
    mesh.value(&slices[opening])
}

impl FdExtOuStorageSpec {
    // At a positive date, any attainable positive withdrawal has an
    // infinite expected price. Piecewise affine ratchets attain extrema
    // at endpoints or knots of the reachable interval.
    fn no_future_sale(&self, p: &ExtOuWithJumpsParams) -> Result<f64, CommodityError> {
        let mut lo = self.initial_load;
        let mut hi = lo;
        let mut cash = 0.;
        for &t in &self.exercise_times {
            if self.liquidate_terminal_inventory && Some(&t) == self.exercise_times.last() {
                if hi > 0. {
                    check_spot_moment(p, t)?;
                }
                return if t > 0. {
                    Ok(cash)
                } else {
                    finite(
                        hi * (1. - self.withdrawal_loss)
                            * p.forward_price(t, eval_shape_schedule(self.shape.as_deref(), t))?,
                    )
                };
            }
            let mut next_lo = lo;
            let mut next_hi = hi;
            let knots = self
                .ratchets
                .iter()
                .flatten()
                .map(|r| r.inventory)
                .filter(|&x| x > lo && x < hi);
            for e in [lo, hi].into_iter().chain(knots) {
                let (buy, sell) = self.rates_at_inventory(e);
                if sell > 0. && hi > 0. {
                    check_spot_moment(p, t)?;
                    let spot =
                        p.forward_price(0., eval_shape_schedule(self.shape.as_deref(), 0.))?;
                    cash = e.min(sell)
                        * (spot * (1. - self.withdrawal_loss) - self.withdrawal_cost).max(0.);
                }
                next_lo = next_lo.min((e - sell).max(0.));
                next_hi = next_hi.max((e + buy).min(self.capacity));
            }
            (lo, hi) = (next_lo, next_hi);
        }
        finite(cash)
    }
}
