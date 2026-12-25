//! Conservative, exact-martingale 2D Hundsdorfer–Verwer ADI Fokker–Planck
//! calibration of the 3-currency FX triangle local-correlation surface
//! $\rho_{\mathrm{loc}}(t, z)$ via Radon–Nikodym weighted Gyöngy projection,
//! plus arbitrage diagnostics and 3-leg smile self-consistency repricing.

use super::{
    AdiOps2D, AdiWorkspace2D, FX_TRIANGLE_DEFAULT_RHO_MAX, FX_TRIANGLE_HV_THETA, FxTriangleError,
    FxTriangleLocalVol, FxTriangleMarket, MAX_TRIANGLE_GRID_CELLS, MAX_TRIANGLE_TIME_STEPS,
    TridiagOp1D, central_first_deriv_weights, checked_grid_cells, dual_cell_widths, linear_bracket,
    martingale_backward_stencil, smooth_clamp_correlation, symmetric_sinh_grid,
    try_implied_black_vol_ift,
};
use ql_ad::{Real, TapeScope};

/// Configuration for 2D HV-ADI Fokker–Planck triangle local-correlation calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxTriangleCalibrationConfig {
    /// Number of log-forward nodes in $x = \ln(X/F_X)$ (odd recommended so $x = 0$ is exact).
    pub nx: usize,
    /// Number of log-forward nodes in $y = \ln(Y/F_Y)$ (odd recommended so $y = 0$ is exact).
    pub ny: usize,
    /// Number of cross log-forward nodes in $z = x - y = \ln(Z/F_Z)$.
    pub nz: usize,
    /// Number of main time intervals spanning $[0, T]$.
    pub nt: usize,
    /// Number of Rannacher implicit Douglas substeps splitting the initial interval $[0, \Delta t]$.
    pub rannacher_substeps: usize,
    /// Predictor-corrector iterations per time slice (`2` recommended for $O(\Delta t^2)$ local-corr coupling).
    pub predictor_corrector_steps: usize,
    /// Number of standard deviations for the spatial domain half-width (default `5.8`).
    pub std_dev_width: f64,
    /// Smooth $C^2$ correlation ceiling $\rho_{\max} \in (0, 1)$ (default `0.995`).
    pub rho_max: f64,
    /// Smooth Tikhonov prior weight in the far wings of the Gyöngy Radon–Nikodym projection.
    pub wing_regularization: f64,
    /// Minimum $\mathbb{Q}_2$ marginal density weight to count a $(t_n, z_k)$ node as active in arbitrage diagnostics.
    pub diagnostic_density_floor: f64,
    /// Optional fixed spatial domain half-widths `(half_x, half_y, half_z)`.
    /// When `None`, half-widths are auto-sized from ATM local volatilities via `std_dev_width`.
    /// Passing explicit half-widths freezes the mesh during bump-and-reprice risk comparisons.
    pub fixed_half_widths: Option<(f64, f64, f64)>,
}

impl Default for FxTriangleCalibrationConfig {
    fn default() -> Self {
        Self {
            nx: 61,
            ny: 61,
            nz: 61,
            nt: 40,
            rannacher_substeps: 4,
            predictor_corrector_steps: 2,
            std_dev_width: 5.8,
            rho_max: FX_TRIANGLE_DEFAULT_RHO_MAX,
            wing_regularization: 1e-10,
            diagnostic_density_floor: 1e-4,
            fixed_half_widths: None,
        }
    }
}

/// Triangle-inequality and local-correlation clamp diagnostic across the calibrated surface.
///
/// Tracks the exact no-arbitrage bounds $|\sigma_X - \sigma_Y| \le \sigma_Z \le \sigma_X + \sigma_Y$
/// (and their conditional $\mathbb{Q}_2$ counterparts $\sqrt{\mathbb{E}[(\tilde\sigma_X \mp \tilde\sigma_Y)^2 \mid z]}$)
/// alongside activation of the smooth $C^2$ clamp onto $[-\rho_{\max}, \rho_{\max}]$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriangleCorrelationArbitrageDiagnostic {
    pub atm_spot_sigma_x: f64,
    pub atm_spot_sigma_y: f64,
    pub atm_spot_sigma_z: f64,
    /// Triangle lower bound $|\sigma_{X,0} - \sigma_{Y,0}|$ at spot ATM.
    pub atm_triangle_lower_bound: f64,
    /// Triangle upper bound $\sigma_{X,0} + \sigma_{Y,0}$ at spot ATM.
    pub atm_triangle_upper_bound: f64,
    /// Flat-law spot implied correlation $(\sigma_{X,0}^2 + \sigma_{Y,0}^2 - \sigma_{Z,0}^2)/(2\sigma_{X,0}\sigma_{Y,0})$.
    pub atm_implied_corr: f64,
    pub rho_max: f64,
    pub soft_clamp_threshold: f64,
    /// Minimum unclamped $\rho_{\mathrm{raw}}(t_n, z_k)$ observed over active density support.
    pub min_raw_corr: f64,
    /// Maximum unclamped $\rho_{\mathrm{raw}}(t_n, z_k)$ observed over active density support.
    pub max_raw_corr: f64,
    /// Minimum $C^2$-clamped $\rho_{\mathrm{loc}}(t_n, z_k)$ over the calibrated surface.
    pub min_clamped_corr: f64,
    /// Maximum $C^2$-clamped $\rho_{\mathrm{loc}}(t_n, z_k)$ over the calibrated surface.
    pub max_clamped_corr: f64,
    /// True if any active $(t_n, z_k)$ node entered the $C^2$ clamp region $|r| > \text{soft\_clamp\_threshold}$.
    pub clamp_activated: bool,
    pub clamped_node_count: usize,
    pub total_active_node_count: usize,
    /// Fraction of $\mathbb{Q}_2$ probability mass across slices residing on clamped $(t_n, z_k)$ nodes.
    pub clamped_mass_fraction: f64,
    /// True if any active node violated $|\rho_{\mathrm{raw}}| > 1$ (triangle-inequality breach).
    pub triangle_inequality_violated: bool,
    /// Maximum shortfall $\max(0, \sigma_{Z,\min} - \sigma_Z)$ across active nodes.
    pub max_lower_bound_violation: f64,
    /// Maximum excess $\max(0, \sigma_Z - \sigma_{Z,\max})$ across active nodes.
    pub max_upper_bound_violation: f64,
    pub worst_violation_time: Option<f64>,
    pub worst_violation_z: Option<f64>,
}

/// Calibrated 3-currency FX triangle local-correlation surface and forward 2D FP terminal law.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedFxTriangleLocalCorr<T: Real = f64> {
    pub market: FxTriangleMarket<T>,
    pub expiry: f64,
    pub times: Vec<f64>,
    pub x_grid: Vec<f64>,
    pub y_grid: Vec<f64>,
    pub z_grid: Vec<f64>,
    pub dx: Vec<f64>,
    pub dy: Vec<f64>,
    /// Precomputed $\tilde\sigma_X(t_n, x_i)$ for each time slice `n` (`times.len() x nx`).
    pub sig_x_slices: Vec<Vec<T>>,
    /// Precomputed $\tilde\sigma_Y(t_n, y_j)$ for each time slice `n` (`times.len() x ny`).
    pub sig_y_slices: Vec<Vec<T>>,
    /// Precomputed $\tilde\sigma_{Z,\mathrm{Dup}}(t_n, z_k)$ for each time slice `n` (`times.len() x nz`).
    pub sig_z_slices: Vec<Vec<T>>,
    /// Unclamped Gyöngy projection $\rho_{\mathrm{raw}}(t_n, z_k)$ (`times.len() x nz`).
    pub rho_raw_slices: Vec<Vec<T>>,
    /// Smoothly $C^2$-clamped local correlation $\rho_{\mathrm{loc}}(t_n, z_k)$ (`times.len() x nz`).
    pub rho_loc_slices: Vec<Vec<T>>,
    /// Terminal 2D cell probability masses $Q_{i,j} \approx q(T, x_i, y_j)\Delta x_i \Delta y_j$ (`nx * ny`, x-major).
    pub terminal_masses_xy: Vec<T>,
    /// Terminal total probability $\sum_{i,j} Q_{i,j}$.
    pub terminal_total_mass: T,
    /// Terminal $X$-martingale expectation $\sum_{i,j} e^{x_i} Q_{i,j}$.
    pub terminal_martingale_x: T,
    /// Terminal $Y$-martingale expectation $\sum_{i,j} e^{y_j} Q_{i,j}$.
    pub terminal_martingale_y: T,
    /// Maximum absolute conservation drift across all time slices for $(1, e^x, e^y)$.
    pub max_slice_conservation_error: f64,
    /// Triangle-inequality and correlation clamp diagnostic.
    pub arbitrage_diagnostic: TriangleCorrelationArbitrageDiagnostic,
}

impl<T: Real> CalibratedFxTriangleLocalCorr<T> {
    #[inline]
    pub fn nx(&self) -> usize {
        self.x_grid.len()
    }

    #[inline]
    pub fn ny(&self) -> usize {
        self.y_grid.len()
    }

    #[inline]
    pub fn nz(&self) -> usize {
        self.z_grid.len()
    }

    #[inline]
    fn time_bracket(&self, t: f64) -> (usize, f64) {
        linear_bracket(&self.times, t)
    }

    /// Bilinear interpolation of calibrated $\rho_{\mathrm{loc}}(t, z)$ with flat clamping.
    pub fn local_corr(&self, t: f64, z: f64) -> T {
        let (it, wt) = self.time_bracket(t);
        let (iz, wz) = linear_bracket(&self.z_grid, z);
        let r0 = self.rho_loc_slices[it][iz] * (1.0 - wz) + self.rho_loc_slices[it][iz + 1] * wz;
        let r1 =
            self.rho_loc_slices[it + 1][iz] * (1.0 - wz) + self.rho_loc_slices[it + 1][iz + 1] * wz;
        r0 * (1.0 - wt) + r1 * wt
    }

    /// Bilinear interpolation of calibrated $\rho_{\mathrm{loc}}(t, z)$ preserving live `<T: Real>` sensitivity in `z`.
    pub fn local_corr_real(&self, t: f64, z: T) -> T {
        let (it, wt) = self.time_bracket(t);
        let nz = self.z_grid.len();
        let zv = z.val();
        let (iz, wz) = if zv <= self.z_grid[0] {
            (0, T::zero())
        } else if zv >= self.z_grid[nz - 1] {
            (nz - 2, T::one())
        } else {
            let hi = self.z_grid.partition_point(|&nd| nd < zv).clamp(1, nz - 1);
            let lo = hi - 1;
            (
                lo,
                (z - self.z_grid[lo]) / (self.z_grid[hi] - self.z_grid[lo]),
            )
        };
        let omz = T::one() - wz;
        let r0 = self.rho_loc_slices[it][iz] * omz + self.rho_loc_slices[it][iz + 1] * wz;
        let r1 = self.rho_loc_slices[it + 1][iz] * omz + self.rho_loc_slices[it + 1][iz + 1] * wz;
        r0 * (1.0 - wt) + r1 * wt
    }

    /// Bilinear interpolation of calibrated $\tilde\sigma_X(t, x)$ with flat clamping.
    pub fn local_vol_x(&self, t: f64, x: f64) -> T {
        let (it, wt) = self.time_bracket(t);
        let (ix, wx) = linear_bracket(&self.x_grid, x);
        let v0 = self.sig_x_slices[it][ix] * (1.0 - wx) + self.sig_x_slices[it][ix + 1] * wx;
        let v1 =
            self.sig_x_slices[it + 1][ix] * (1.0 - wx) + self.sig_x_slices[it + 1][ix + 1] * wx;
        v0 * (1.0 - wt) + v1 * wt
    }

    /// Bilinear interpolation of calibrated $\tilde\sigma_Y(t, y)$ with flat clamping.
    pub fn local_vol_y(&self, t: f64, y: f64) -> T {
        let (it, wt) = self.time_bracket(t);
        let (iy, wy) = linear_bracket(&self.y_grid, y);
        let v0 = self.sig_y_slices[it][iy] * (1.0 - wy) + self.sig_y_slices[it][iy + 1] * wy;
        let v1 =
            self.sig_y_slices[it + 1][iy] * (1.0 - wy) + self.sig_y_slices[it + 1][iy + 1] * wy;
        v0 * (1.0 - wt) + v1 * wt
    }

    /// Bilinear interpolation of calibrated $\tilde\sigma_Y(t, y)$ preserving live `<T: Real>` sensitivity in `y`.
    pub fn local_vol_y_real(&self, t: f64, y: T) -> T {
        let (it, wt) = self.time_bracket(t);
        let ny = self.y_grid.len();
        let yv = y.val();
        let (iy, wy) = if yv <= self.y_grid[0] {
            (0, T::zero())
        } else if yv >= self.y_grid[ny - 1] {
            (ny - 2, T::one())
        } else {
            let hi = self.y_grid.partition_point(|&nd| nd < yv).clamp(1, ny - 1);
            let lo = hi - 1;
            (
                lo,
                (y - self.y_grid[lo]) / (self.y_grid[hi] - self.y_grid[lo]),
            )
        };
        let omy = T::one() - wy;
        let v0 = self.sig_y_slices[it][iy] * omy + self.sig_y_slices[it][iy + 1] * wy;
        let v1 = self.sig_y_slices[it + 1][iy] * omy + self.sig_y_slices[it + 1][iy + 1] * wy;
        v0 * (1.0 - wt) + v1 * wt
    }

    /// Extract primal `f64` calibrated surface (for fast SIMD Monte Carlo simulation).
    pub fn to_primal(&self) -> CalibratedFxTriangleLocalCorr<f64> {
        let map_2d = |slices: &[Vec<T>]| -> Vec<Vec<f64>> {
            slices
                .iter()
                .map(|row| row.iter().map(|v| v.val()).collect())
                .collect()
        };
        CalibratedFxTriangleLocalCorr {
            market: self.market.to_primal(),
            expiry: self.expiry,
            times: self.times.clone(),
            x_grid: self.x_grid.clone(),
            y_grid: self.y_grid.clone(),
            z_grid: self.z_grid.clone(),
            dx: self.dx.clone(),
            dy: self.dy.clone(),
            sig_x_slices: map_2d(&self.sig_x_slices),
            sig_y_slices: map_2d(&self.sig_y_slices),
            sig_z_slices: map_2d(&self.sig_z_slices),
            rho_raw_slices: map_2d(&self.rho_raw_slices),
            rho_loc_slices: map_2d(&self.rho_loc_slices),
            terminal_masses_xy: self.terminal_masses_xy.iter().map(|v| v.val()).collect(),
            terminal_total_mass: self.terminal_total_mass.val(),
            terminal_martingale_x: self.terminal_martingale_x.val(),
            terminal_martingale_y: self.terminal_martingale_y.val(),
            max_slice_conservation_error: self.max_slice_conservation_error,
            arbitrage_diagnostic: self.arbitrage_diagnostic,
        }
    }
}

pub(crate) fn validate_calibrated_surface<T: Real>(
    cal: &CalibratedFxTriangleLocalCorr<T>,
) -> Result<(), FxTriangleError> {
    cal.market.validate()?;
    if !cal.expiry.is_finite() || cal.expiry <= 0.0 {
        return Err(FxTriangleError::InvalidInput(
            "calibrated surface expiry must be finite and positive",
        ));
    }
    let (nt, nx, ny, nz) = (
        cal.times.len(),
        cal.x_grid.len(),
        cal.y_grid.len(),
        cal.z_grid.len(),
    );
    if nt < 2 || nx < 3 || ny < 3 || nz < 3 {
        return Err(FxTriangleError::InvalidInput(
            "calibrated surface grids are too small",
        ));
    }
    if !cal.times.iter().all(|t| t.is_finite()) || !cal.times.windows(2).all(|w| w[1] > w[0]) {
        return Err(FxTriangleError::InvalidInput(
            "calibrated times must be finite and strictly increasing",
        ));
    }
    for grid in [&cal.x_grid, &cal.y_grid, &cal.z_grid] {
        if !grid.iter().all(|v| v.is_finite()) || !grid.windows(2).all(|w| w[1] > w[0]) {
            return Err(FxTriangleError::InvalidInput(
                "calibrated spatial grid must be finite and strictly increasing",
            ));
        }
    }
    if cal.sig_x_slices.len() != nt
        || cal.sig_y_slices.len() != nt
        || cal.sig_z_slices.len() != nt
        || cal.rho_loc_slices.len() != nt
        || cal.terminal_masses_xy.len() != nx * ny
    {
        return Err(FxTriangleError::InvalidInput(
            "calibrated surface slice dimensions mismatch",
        ));
    }
    if cal
        .sig_x_slices
        .iter()
        .any(|s| s.len() != nx || s.iter().any(|v| !v.all_lanes_finite() || v.val() <= 0.0))
        || cal
            .sig_y_slices
            .iter()
            .any(|s| s.len() != ny || s.iter().any(|v| !v.all_lanes_finite() || v.val() <= 0.0))
        || cal.rho_loc_slices.iter().any(|s| {
            s.len() != nz
                || s.iter()
                    .any(|v| !v.all_lanes_finite() || v.val().abs() >= 1.0)
        })
    {
        return Err(FxTriangleError::InvalidInput(
            "calibrated surface contains non-finite or out-of-domain local vols/correlations",
        ));
    }
    Ok(())
}

// =============================================================================
// Conservative Exact-Martingale 2D HV-ADI Forward Fokker-Planck Step Operators
// =============================================================================

/// Precomputed `(iz, wz)` lookup mapping each 2D interior node `(i, j)` to `z = x_i - y_j` on `z_grid`.
struct ZLookupTable {
    idx: Vec<usize>,
    wt: Vec<f64>,
}

impl ZLookupTable {
    fn build(x_grid: &[f64], y_grid: &[f64], z_grid: &[f64]) -> Self {
        let (nx, ny) = (x_grid.len(), y_grid.len());
        let mut idx = vec![0usize; nx * ny];
        let mut wt = vec![0.0_f64; nx * ny];
        for (i, &xi) in x_grid.iter().enumerate() {
            for (j, &yj) in y_grid.iter().enumerate() {
                let (iz, wz) = linear_bracket(z_grid, xi - yj);
                idx[i * ny + j] = iz;
                wt[i * ny + j] = wz;
            }
        }
        Self { idx, wt }
    }
}

/// Precomputed diagonal quadrature lookup for $x = y_j + z_k$ on `x_grid`.
struct DiagonalLookupTable {
    /// For each `k in 0..nz`, list of `(j, ix, wx, exp_y_dy)` where $y_j + z_k \in [x_0, x_{nx-1}]$.
    entries: Vec<Vec<(usize, usize, f64, f64)>>,
    /// Fallback anchor `(ix, wx, iy, wy)` for the Gaussian conditional mean $(x^*(z_k), y^*(z_k))$.
    prior_anchors: Vec<(usize, f64, usize, f64)>,
}

impl DiagonalLookupTable {
    fn build(
        x_grid: &[f64],
        y_grid: &[f64],
        z_grid: &[f64],
        dy: &[f64],
        sig_x0: f64,
        sig_y0: f64,
        sig_z0: f64,
    ) -> Self {
        let (nx, ny, nz) = (x_grid.len(), y_grid.len(), z_grid.len());
        let (x_lo, x_hi) = (x_grid[0], x_grid[nx - 1]);
        let mut entries = Vec::with_capacity(nz);
        let mut prior_anchors = Vec::with_capacity(nz);
        let y_slope = ((sig_x0 * sig_x0 - sig_y0 * sig_y0 - sig_z0 * sig_z0)
            / (2.0 * sig_z0 * sig_z0).max(1e-12))
        .clamp(-1.0, 0.0);
        for &zk in z_grid {
            let mut row = Vec::with_capacity(ny);
            for (j, (&yj, &dyj)) in y_grid.iter().zip(dy.iter()).enumerate() {
                let x = yj + zk;
                if x >= x_lo && x <= x_hi {
                    let (ix, wx) = linear_bracket(x_grid, x);
                    row.push((j, ix, wx, yj.exp() * dyj));
                }
            }
            entries.push(row);
            let y_star = y_slope * zk;
            let x_star = y_star + zk;
            let (ix, wx) = linear_bracket(x_grid, x_star);
            let (iy, wy) = linear_bracket(y_grid, y_star);
            prior_anchors.push((ix, wx, iy, wy));
        }
        Self {
            entries,
            prior_anchors,
        }
    }
}

/// Build the exact-martingale 1D forward FP operator $A = L^T$ acting on cell masses $Q$.
fn build_martingale_fp_1d<T: Real>(nodes: &[f64], sig: &[T], op: &mut TridiagOp1D<T>) {
    let n = nodes.len();
    op.clear();
    for i in 1..n - 1 {
        let hm = nodes[i] - nodes[i - 1];
        let hp = nodes[i + 1] - nodes[i];
        let diff = sig[i] * sig[i];
        let (cm, cp) = martingale_backward_stencil(hm, hp, diff);
        op.upper[i - 1] += cm;
        op.diag[i] -= cm + cp;
        op.lower[i + 1] += cp;
    }
}

struct FpTriangleStepOps<'a, T: Real> {
    x_grid: &'a [f64],
    y_grid: &'a [f64],
    dx_w: &'a [[f64; 3]],
    dy_w: &'a [[f64; 3]],
    z_lookup: &'a ZLookupTable,
    sig_x_stage0: &'a [T],
    sig_y_stage0: &'a [T],
    rho_stage0: &'a [T],
    sig_x_curr: &'a [T],
    sig_y_curr: &'a [T],
    rho_curr: &'a [T],
    op_x: &'a mut TridiagOp1D<T>,
    op_y: &'a mut TridiagOp1D<T>,
    col_in: &'a mut [T],
    col_out: &'a mut [T],
    c_sc: &'a mut [T],
}

impl<T: Real> AdiOps2D<T> for FpTriangleStepOps<'_, T> {
    fn apply(&mut self, is_corr: bool, q: &[T], a0: &mut [T], a1: &mut [T], a2: &mut [T]) {
        let (nx, ny) = (self.x_grid.len(), self.y_grid.len());
        let (sig_x, sig_y, rho_z) = if is_corr {
            (self.sig_x_curr, self.sig_y_curr, self.rho_curr)
        } else {
            (self.sig_x_stage0, self.sig_y_stage0, self.rho_stage0)
        };
        a0.fill(T::zero());
        a1.fill(T::zero());
        a2.fill(T::zero());

        // Direction 1 (x): build once since sig_x depends only on x!
        build_martingale_fp_1d(self.x_grid, sig_x, self.op_x);
        for j in 0..ny {
            for i in 0..nx {
                self.col_in[i] = q[i * ny + j];
            }
            self.op_x
                .apply_into(&self.col_in[..nx], &mut self.col_out[..nx]);
            for i in 0..nx {
                a1[i * ny + j] = self.col_out[i];
            }
        }

        // Direction 2 (y): build once since sig_y depends only on y!
        build_martingale_fp_1d(self.y_grid, sig_y, self.op_y);
        for i in 0..nx {
            let row = i * ny;
            self.op_y
                .apply_into(&q[row..row + ny], &mut a2[row..row + ny]);
        }

        // Mixed derivative transpose A_0 = L_{xy}^T preserving 1, e^x, e^y identically.
        for i in 1..nx - 1 {
            let ax = self.dx_w[i];
            let sx = sig_x[i];
            for j in 1..ny - 1 {
                let idx = i * ny + j;
                let iz = self.z_lookup.idx[idx];
                let wz = self.z_lookup.wt[idx];
                let rho_ij = rho_z[iz] * (1.0 - wz) + rho_z[iz + 1] * wz;
                let m = rho_ij * sx * sig_y[j] * q[idx];
                let ay = self.dy_w[j];
                for (pi, &axi) in ax.iter().enumerate() {
                    if axi == 0.0 {
                        continue;
                    }
                    let ii = i + pi - 1;
                    let m_ax = m * axi;
                    let row = ii * ny;
                    a0[row + j - 1] += m_ax * ay[0];
                    if ay[1] != 0.0 {
                        a0[row + j] += m_ax * ay[1];
                    }
                    a0[row + j + 1] += m_ax * ay[2];
                }
            }
        }
    }

    fn sweep_1(&mut self, rhs: &[T], out: &mut [T], s: f64) {
        let (nx, ny) = (self.x_grid.len(), self.y_grid.len());
        build_martingale_fp_1d(self.x_grid, self.sig_x_curr, self.op_x);
        for j in 0..ny {
            for i in 0..nx {
                self.col_in[i] = rhs[i * ny + j];
            }
            self.op_x.solve_implicit(
                &self.col_in[..nx],
                s,
                &mut self.col_out[..nx],
                &mut self.c_sc[..nx],
            );
            for i in 0..nx {
                out[i * ny + j] = self.col_out[i];
            }
        }
    }

    fn sweep_2(&mut self, rhs: &[T], out: &mut [T], s: f64) {
        let (nx, ny) = (self.x_grid.len(), self.y_grid.len());
        build_martingale_fp_1d(self.y_grid, self.sig_y_curr, self.op_y);
        for i in 0..nx {
            let row = i * ny;
            self.op_y.solve_implicit(
                &rhs[row..row + ny],
                s,
                &mut out[row..row + ny],
                &mut self.c_sc[..ny],
            );
        }
    }
}

/// Evaluate the Radon–Nikodym $\mathbb{Q}_2$ Gyöngy projection for $\rho_{\mathrm{raw}}(t_n, z_k)$
/// and its $C^2$-clamped counterpart $\rho_{\mathrm{loc}}(t_n, z_k)$, plus diagnostic statistics.
#[allow(clippy::too_many_arguments)]
fn project_gyongy_local_corr<T: Real>(
    q_masses: &[T],
    nx: usize,
    ny: usize,
    dx: &[f64],
    dy: &[f64],
    z_grid: &[f64],
    diag_lookup: &DiagonalLookupTable,
    sig_x: &[T],
    sig_y: &[T],
    sig_z: &[T],
    rho_max: f64,
    wing_reg: f64,
    t_slice: f64,
    density_buf: &mut [T],
    rho_raw_out: &mut [T],
    rho_loc_out: &mut [T],
    diag_accum: Option<&mut ArbDiagAccumulator>,
) {
    // Convert cell masses Q_{ij} to positive-part density q^+_{ij} = max(Q_{ij}, 0) / (dx_i * dy_j).
    for (i, &dxi) in dx.iter().enumerate().take(nx) {
        let inv_dxi = 1.0 / dxi;
        let row = i * ny;
        for (j, &dyj) in dy.iter().enumerate().take(ny) {
            let qp = q_masses[row + j].max_val(T::zero());
            density_buf[row + j] = qp * (inv_dxi / dyj);
        }
    }

    let nz = z_grid.len();
    let mut slice_z_dens = vec![0.0_f64; nz];
    let mut slice_max_dens = 0.0_f64;

    for k in 0..nz {
        let mut d0 = T::zero();
        let mut n_var = T::zero();
        let mut n_prod = T::zero();
        for &(j, ix, wx, exp_y_dy) in &diag_lookup.entries[k] {
            let omx = 1.0 - wx;
            let q_interp = density_buf[ix * ny + j] * omx + density_buf[(ix + 1) * ny + j] * wx;
            let w = q_interp * exp_y_dy;
            let sx = sig_x[ix] * omx + sig_x[ix + 1] * wx;
            let sy = sig_y[j];
            d0 += w;
            n_var += w * (sx * sx + sy * sy);
            n_prod += w * (sx * sy * 2.0);
        }
        let (ix_p, wx_p, iy_p, wy_p) = diag_lookup.prior_anchors[k];
        let sx_p = sig_x[ix_p] * (1.0 - wx_p) + sig_x[ix_p + 1] * wx_p;
        let sy_p = sig_y[iy_p] * (1.0 - wy_p) + sig_y[iy_p + 1] * wy_p;
        let sz2 = sig_z[k] * sig_z[k];

        let num = (n_var - sz2 * d0) + (sx_p * sx_p + sy_p * sy_p - sz2) * wing_reg;
        let den = n_prod + (sx_p * sy_p * 2.0) * wing_reg;
        let raw = num / den;
        let (clamped, _hit) = smooth_clamp_correlation(raw, rho_max);
        rho_raw_out[k] = raw;
        rho_loc_out[k] = clamped;
        let dv = d0.val();
        slice_z_dens[k] = dv;
        slice_max_dens = slice_max_dens.max(dv);
    }

    if let Some(acc) = diag_accum {
        let dz = dual_cell_widths(z_grid);
        let floor = acc.density_floor * slice_max_dens.max(1e-12);
        for k in 0..nz {
            let dv = slice_z_dens[k];
            let mass_k = dv * dz[k];
            if dv >= floor {
                let raw_v = rho_raw_out[k].val();
                let clamped_v = rho_loc_out[k].val();
                let clamped = raw_v.abs() > acc.soft_threshold;
                acc.total_active_nodes += 1;
                acc.total_active_mass += mass_k;
                acc.min_raw = acc.min_raw.min(raw_v);
                acc.max_raw = acc.max_raw.max(raw_v);
                if clamped {
                    acc.clamp_activated = true;
                    acc.clamped_nodes += 1;
                    acc.clamped_mass += mass_k;
                }
                // Compute conditional Q_2 triangle bounds directly from raw_v and n_var/n_prod/d0.
                let mut d0_v = 0.0;
                let mut diff_sq = 0.0;
                let mut sum_sq = 0.0;
                for &(j, ix, wx, exp_y_dy) in &diag_lookup.entries[k] {
                    let omx = 1.0 - wx;
                    let qv = density_buf[ix * ny + j].val() * omx
                        + density_buf[(ix + 1) * ny + j].val() * wx;
                    let w = qv * exp_y_dy;
                    let sx = sig_x[ix].val() * omx + sig_x[ix + 1].val() * wx;
                    let sy = sig_y[j].val();
                    d0_v += w;
                    diff_sq += w * (sx - sy) * (sx - sy);
                    sum_sq += w * (sx + sy) * (sx + sy);
                }
                if d0_v > 0.0 {
                    let sz_min = (diff_sq / d0_v).max(0.0).sqrt();
                    let sz_max = (sum_sq / d0_v).max(0.0).sqrt();
                    let sz_v = sig_z[k].val();
                    let lo_viol = (sz_min - sz_v).max(0.0);
                    let hi_viol = (sz_v - sz_max).max(0.0);
                    if raw_v.abs() > 1.0 + 1e-12 || lo_viol > 1e-12 || hi_viol > 1e-12 {
                        acc.triangle_violated = true;
                        let viol = lo_viol.max(hi_viol);
                        if viol > acc.max_lo_viol.max(acc.max_hi_viol) {
                            acc.worst_time = Some(t_slice);
                            acc.worst_z = Some(z_grid[k]);
                        }
                        acc.max_lo_viol = acc.max_lo_viol.max(lo_viol);
                        acc.max_hi_viol = acc.max_hi_viol.max(hi_viol);
                    }
                }
                acc.min_clamped = acc.min_clamped.min(clamped_v);
                acc.max_clamped = acc.max_clamped.max(clamped_v);
            } else {
                let clamped_v = rho_loc_out[k].val();
                acc.min_clamped = acc.min_clamped.min(clamped_v);
                acc.max_clamped = acc.max_clamped.max(clamped_v);
            }
        }
    }
}

struct ArbDiagAccumulator {
    density_floor: f64,
    soft_threshold: f64,
    min_raw: f64,
    max_raw: f64,
    min_clamped: f64,
    max_clamped: f64,
    clamp_activated: bool,
    clamped_nodes: usize,
    total_active_nodes: usize,
    clamped_mass: f64,
    total_active_mass: f64,
    triangle_violated: bool,
    max_lo_viol: f64,
    max_hi_viol: f64,
    worst_time: Option<f64>,
    worst_z: Option<f64>,
}

fn eval_local_vol_slice<T: Real, LV: FxTriangleLocalVol<T>>(
    lv: &LV,
    t: f64,
    grid: &[f64],
    forward: T,
) -> Result<Vec<T>, FxTriangleError> {
    let mut out = Vec::with_capacity(grid.len());
    for &u in grid {
        let s = lv.local_vol_at_log_forward(t, T::from_f64(u), forward)?;
        if !s.all_lanes_finite() || s.val() <= 0.0 {
            return Err(FxTriangleError::LocalVolFailed(
                "local volatility must be finite and strictly positive",
            ));
        }
        out.push(s);
    }
    Ok(out)
}

fn moment_check<T: Real>(
    masses: &[T],
    exp_x: &[f64],
    exp_y: &[f64],
    nx: usize,
    ny: usize,
) -> (T, T, T) {
    let (mut m0, mut mx, mut my) = (T::zero(), T::zero(), T::zero());
    for (i, &ex) in exp_x.iter().enumerate().take(nx) {
        let row = i * ny;
        for (j, &ey) in exp_y.iter().enumerate().take(ny) {
            let q = masses[row + j];
            m0 += q;
            mx += q * ex;
            my += q * ey;
        }
    }
    (m0, mx, my)
}

/// Calibrate the 3-currency FX triangle local-correlation surface $\rho_{\mathrm{loc}}(t, z)$
/// via conservative, exact-martingale 2D HV-ADI Fokker–Planck PDE and Radon–Nikodym weighted
/// Gyöngy projection.
pub fn try_calibrate_fx_triangle_local_corr<
    T: Real,
    LVX: FxTriangleLocalVol<T>,
    LVY: FxTriangleLocalVol<T>,
    LVZ: FxTriangleLocalVol<T>,
>(
    market: &FxTriangleMarket<T>,
    expiry: f64,
    local_vol_x: &LVX,
    local_vol_y: &LVY,
    local_vol_z: &LVZ,
    cfg: &FxTriangleCalibrationConfig,
) -> Result<CalibratedFxTriangleLocalCorr<T>, FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        market.validate()?;
        if !expiry.is_finite()
            || expiry <= 0.0
            || cfg.nx < 15
            || cfg.ny < 15
            || cfg.nz < 15
            || cfg.nt < 4
            || cfg.nt > MAX_TRIANGLE_TIME_STEPS
            || cfg.rannacher_substeps == 0
            || cfg.rannacher_substeps > 64
            || cfg.predictor_corrector_steps == 0
            || cfg.predictor_corrector_steps > 16
            || !cfg.std_dev_width.is_finite()
            || cfg.std_dev_width < 2.5
            || cfg.std_dev_width > 12.0
            || !cfg.rho_max.is_finite()
            || cfg.rho_max <= 0.05
            || cfg.rho_max >= 1.0
            || !cfg.wing_regularization.is_finite()
            || cfg.wing_regularization <= 0.0
            || !cfg.diagnostic_density_floor.is_finite()
            || cfg.diagnostic_density_floor < 0.0
        {
            return Err(FxTriangleError::InvalidInput(
                "invalid FX triangle calibration configuration",
            ));
        }

        let (nx, ny, nz, nt) = (cfg.nx, cfg.ny, cfg.nz, cfg.nt);
        let n2 = checked_grid_cells::<T>(nx, ny, MAX_TRIANGLE_GRID_CELLS)?;
        let total_time_slots = nt
            .checked_add(1)
            .ok_or(FxTriangleError::InvalidInput("time grid overflow"))?;
        let _ = total_time_slots
            .checked_mul(nx.max(ny).max(nz))
            .ok_or(FxTriangleError::InvalidInput("slice storage overflow"))?;

        // Probe ATM local volatilities at t = 0 and t = T/2 to size centered Sinh spatial grids.
        let t_mid = 0.5 * expiry;
        let sx_0 = local_vol_x.local_vol_at_log_forward(0.0, T::zero(), market.spot_x)?;
        let sy_0 = local_vol_y.local_vol_at_log_forward(0.0, T::zero(), market.spot_y)?;
        let sz_0 = local_vol_z.local_vol_at_log_forward(0.0, T::zero(), market.spot_z())?;
        let sx_m =
            local_vol_x.local_vol_at_log_forward(t_mid, T::zero(), market.forward_x(t_mid))?;
        let sy_m =
            local_vol_y.local_vol_at_log_forward(t_mid, T::zero(), market.forward_y(t_mid))?;
        let sz_m =
            local_vol_z.local_vol_at_log_forward(t_mid, T::zero(), market.forward_z(t_mid))?;
        if ![sx_0, sy_0, sz_0, sx_m, sy_m, sz_m]
            .iter()
            .all(|v| v.all_lanes_finite() && v.val() > 0.0)
        {
            return Err(FxTriangleError::LocalVolFailed(
                "non-positive or non-finite ATM local vol",
            ));
        }

        let sqrt_t = expiry.sqrt();
        let (half_x, half_y, half_z, scale_x, scale_y, scale_z, diag_sx, diag_sy, diag_sz) =
            if let Some((hx, hy, hz)) = cfg.fixed_half_widths {
                if ![hx, hy, hz].iter().all(|v| v.is_finite() && *v > 0.05) {
                    return Err(FxTriangleError::InvalidInput(
                        "fixed_half_widths must be finite and > 0.05",
                    ));
                }
                let ratio = 0.35 / cfg.std_dev_width;
                (
                    hx,
                    hy,
                    hz,
                    (ratio * hx).max(0.05),
                    (ratio * hy).max(0.05),
                    (ratio * hz).max(0.05),
                    hx,
                    hy,
                    hz,
                )
            } else {
                let sx_ref = sx_0.val().max(sx_m.val()).max(1e-3);
                let sy_ref = sy_0.val().max(sy_m.val()).max(1e-3);
                let sz_ref = sz_0.val().max(sz_m.val()).max(1e-3);
                (
                    (cfg.std_dev_width * sx_ref * sqrt_t).max(0.25),
                    (cfg.std_dev_width * sy_ref * sqrt_t).max(0.25),
                    (cfg.std_dev_width * sz_ref * sqrt_t).max(0.25),
                    (0.35 * sx_ref * sqrt_t).max(0.05),
                    (0.35 * sy_ref * sqrt_t).max(0.05),
                    (0.35 * sz_ref * sqrt_t).max(0.05),
                    sx_ref,
                    sy_ref,
                    sz_ref,
                )
            };

        let x_grid = symmetric_sinh_grid(nx, half_x, scale_x);
        let y_grid = symmetric_sinh_grid(ny, half_y, scale_y);
        let z_grid = symmetric_sinh_grid(nz, half_z, scale_z);
        let dx = dual_cell_widths(&x_grid);
        let dy = dual_cell_widths(&y_grid);
        let dx_w = central_first_deriv_weights(&x_grid);
        let dy_w = central_first_deriv_weights(&y_grid);
        let exp_x: Vec<f64> = x_grid.iter().map(|&x| x.exp()).collect();
        let exp_y: Vec<f64> = y_grid.iter().map(|&y| y.exp()).collect();

        let z_lookup = ZLookupTable::build(&x_grid, &y_grid, &z_grid);
        let diag_lookup =
            DiagonalLookupTable::build(&x_grid, &y_grid, &z_grid, &dy, diag_sx, diag_sy, diag_sz);

        let dt = expiry / nt as f64;
        let times: Vec<f64> = (0..=nt)
            .map(|m| if m == nt { expiry } else { m as f64 * dt })
            .collect();

        // Exact-martingale initial Dirac (or 2-node moment-matched) cell-mass distribution at (0, 0).
        let mut q = vec![T::zero(); n2];
        let seed_1d = |grid: &[f64]| -> [(usize, f64); 2] {
            let n = grid.len();
            let hi = grid.partition_point(|&v| v < 0.0).clamp(1, n - 1);
            if grid[hi].abs() <= 1e-15 {
                [(hi, 1.0), (hi, 0.0)]
            } else if grid[hi - 1].abs() <= 1e-15 {
                [(hi - 1, 1.0), (hi - 1, 0.0)]
            } else {
                let (ea, eb) = (grid[hi - 1].exp(), grid[hi].exp());
                let w_lo = (eb - 1.0) / (eb - ea);
                [(hi - 1, w_lo), (hi, 1.0 - w_lo)]
            }
        };
        let sx_seed = seed_1d(&x_grid);
        let sy_seed = seed_1d(&y_grid);
        for &(ix, wx) in &sx_seed {
            for &(iy, wy) in &sy_seed {
                if wx > 0.0 && wy > 0.0 {
                    q[ix * ny + iy] += T::from_f64(wx * wy);
                }
            }
        }

        // Precompute local vol slices at all time levels t_0, ..., t_nt.
        let mut sig_x_slices = Vec::with_capacity(total_time_slots);
        let mut sig_y_slices = Vec::with_capacity(total_time_slots);
        let mut sig_z_slices = Vec::with_capacity(total_time_slots);
        for &tm in &times {
            sig_x_slices.push(eval_local_vol_slice(
                local_vol_x,
                tm,
                &x_grid,
                market.forward_x(tm),
            )?);
            sig_y_slices.push(eval_local_vol_slice(
                local_vol_y,
                tm,
                &y_grid,
                market.forward_y(tm),
            )?);
            sig_z_slices.push(eval_local_vol_slice(
                local_vol_z,
                tm,
                &z_grid,
                market.forward_z(tm),
            )?);
        }

        // Analytical t = 0 local-correlation slice from initial local vols at conditional prior anchors.
        let mut rho_raw_slices = Vec::with_capacity(total_time_slots);
        let mut rho_loc_slices = Vec::with_capacity(total_time_slots);
        let mut rho_raw0 = Vec::with_capacity(nz);
        let mut rho_loc0 = Vec::with_capacity(nz);
        for k in 0..nz {
            let (ix_p, wx_p, iy_p, wy_p) = diag_lookup.prior_anchors[k];
            let sx = sig_x_slices[0][ix_p] * (1.0 - wx_p) + sig_x_slices[0][ix_p + 1] * wx_p;
            let sy = sig_y_slices[0][iy_p] * (1.0 - wy_p) + sig_y_slices[0][iy_p + 1] * wy_p;
            let sz = sig_z_slices[0][k];
            let raw = (sx * sx + sy * sy - sz * sz) / (sx * sy * 2.0);
            let (clamped, _) = smooth_clamp_correlation(raw, cfg.rho_max);
            rho_raw0.push(raw);
            rho_loc0.push(clamped);
        }
        rho_raw_slices.push(rho_raw0);
        rho_loc_slices.push(rho_loc0);

        let delta_clamp = 0.04_f64.min(0.1 * cfg.rho_max);
        let soft_threshold = cfg.rho_max - delta_clamp;
        let mut diag_acc = ArbDiagAccumulator {
            density_floor: cfg.diagnostic_density_floor,
            soft_threshold,
            min_raw: f64::INFINITY,
            max_raw: f64::NEG_INFINITY,
            min_clamped: f64::INFINITY,
            max_clamped: f64::NEG_INFINITY,
            clamp_activated: false,
            clamped_nodes: 0,
            total_active_nodes: 0,
            clamped_mass: 0.0,
            total_active_mass: 0.0,
            triangle_violated: false,
            max_lo_viol: 0.0,
            max_hi_viol: 0.0,
            worst_time: None,
            worst_z: None,
        };

        let mut adi = AdiWorkspace2D::new(n2);
        let mut q_next = vec![T::zero(); n2];
        let mut q_sub = vec![T::zero(); n2];
        let mut density_buf = vec![T::zero(); n2];
        let n_max = nx.max(ny);
        let (mut op_x, mut op_y) = (TridiagOp1D::new(nx), TridiagOp1D::new(ny));
        let (mut col_in, mut col_out, mut c_sc) = (
            vec![T::zero(); nx],
            vec![T::zero(); nx],
            vec![T::zero(); n_max],
        );
        let mut rho_raw_curr = vec![T::zero(); nz];
        let mut rho_loc_curr = vec![T::zero(); nz];
        let mut max_cons_err = 0.0_f64;

        // Forward march from t_0 = 0 to t_nt = T.
        for m in 1..=nt {
            let h = times[m] - times[m - 1];
            let rho_prev = &rho_loc_slices[m - 1];
            let pc_iters = cfg.predictor_corrector_steps;

            if m == 1 {
                // Split initial step [0, dt] from Dirac delta into Rannacher implicit Douglas substeps.
                let n_sub = cfg.rannacher_substeps;
                let h_sub = h / n_sub as f64;
                rho_loc_curr.copy_from_slice(rho_prev);
                for pc in 0..pc_iters {
                    q_sub.copy_from_slice(&q);
                    for s_idx in 0..n_sub {
                        let w1 = (s_idx + 1) as f64 / n_sub as f64;
                        let sig_x_s: Vec<T> = sig_x_slices[0]
                            .iter()
                            .zip(sig_x_slices[1].iter())
                            .map(|(&a, &b)| a * (1.0 - w1) + b * w1)
                            .collect();
                        let sig_y_s: Vec<T> = sig_y_slices[0]
                            .iter()
                            .zip(sig_y_slices[1].iter())
                            .map(|(&a, &b)| a * (1.0 - w1) + b * w1)
                            .collect();
                        let rho_s: Vec<T> = rho_prev
                            .iter()
                            .zip(rho_loc_curr.iter())
                            .map(|(&a, &b)| a * (1.0 - w1) + b * w1)
                            .collect();
                        let mut ops = FpTriangleStepOps {
                            x_grid: &x_grid,
                            y_grid: &y_grid,
                            dx_w: &dx_w,
                            dy_w: &dy_w,
                            z_lookup: &z_lookup,
                            sig_x_stage0: &sig_x_s,
                            sig_y_stage0: &sig_y_s,
                            rho_stage0: &rho_s,
                            sig_x_curr: &sig_x_s,
                            sig_y_curr: &sig_y_s,
                            rho_curr: &rho_s,
                            op_x: &mut op_x,
                            op_y: &mut op_y,
                            col_in: &mut col_in,
                            col_out: &mut col_out,
                            c_sc: &mut c_sc,
                        };
                        adi.step_in_place(&mut q_sub, h_sub, 1.0, true, &mut ops);
                    }
                    q_next.copy_from_slice(&q_sub);
                    project_gyongy_local_corr(
                        &q_next,
                        nx,
                        ny,
                        &dx,
                        &dy,
                        &z_grid,
                        &diag_lookup,
                        &sig_x_slices[1],
                        &sig_y_slices[1],
                        &sig_z_slices[1],
                        cfg.rho_max,
                        cfg.wing_regularization,
                        times[1],
                        &mut density_buf,
                        &mut rho_raw_curr,
                        &mut rho_loc_curr,
                        if pc + 1 == pc_iters {
                            Some(&mut diag_acc)
                        } else {
                            None
                        },
                    );
                }
            } else {
                // Standard 2nd-order Hundsdorfer–Verwer ADI step with predictor-corrector coupling.
                rho_loc_curr.copy_from_slice(rho_prev);
                for pc in 0..pc_iters {
                    let mut ops = FpTriangleStepOps {
                        x_grid: &x_grid,
                        y_grid: &y_grid,
                        dx_w: &dx_w,
                        dy_w: &dy_w,
                        z_lookup: &z_lookup,
                        sig_x_stage0: &sig_x_slices[m - 1],
                        sig_y_stage0: &sig_y_slices[m - 1],
                        rho_stage0: rho_prev,
                        sig_x_curr: &sig_x_slices[m],
                        sig_y_curr: &sig_y_slices[m],
                        rho_curr: &rho_loc_curr,
                        op_x: &mut op_x,
                        op_y: &mut op_y,
                        col_in: &mut col_in,
                        col_out: &mut col_out,
                        c_sc: &mut c_sc,
                    };
                    adi.step_into(&q, &mut q_next, h, FX_TRIANGLE_HV_THETA, false, &mut ops);
                    project_gyongy_local_corr(
                        &q_next,
                        nx,
                        ny,
                        &dx,
                        &dy,
                        &z_grid,
                        &diag_lookup,
                        &sig_x_slices[m],
                        &sig_y_slices[m],
                        &sig_z_slices[m],
                        cfg.rho_max,
                        cfg.wing_regularization,
                        times[m],
                        &mut density_buf,
                        &mut rho_raw_curr,
                        &mut rho_loc_curr,
                        if pc + 1 == pc_iters {
                            Some(&mut diag_acc)
                        } else {
                            None
                        },
                    );
                }
            }

            q.copy_from_slice(&q_next);
            let (m0, mx, my) = moment_check(&q, &exp_x, &exp_y, nx, ny);
            if ![m0, mx, my].iter().all(|v| v.all_lanes_finite()) {
                return Err(FxTriangleError::NonFiniteOutput);
            }
            let slice_err = (m0.val() - 1.0)
                .abs()
                .max((mx.val() - 1.0).abs())
                .max((my.val() - 1.0).abs());
            max_cons_err = max_cons_err.max(slice_err);

            rho_raw_slices.push(rho_raw_curr.clone());
            rho_loc_slices.push(rho_loc_curr.clone());
        }

        let (m0, mx, my) = moment_check(&q, &exp_x, &exp_y, nx, ny);
        if q.iter().any(|v| !v.all_lanes_finite())
            || rho_loc_slices
                .iter()
                .flatten()
                .any(|v| !v.all_lanes_finite())
            || ![m0, mx, my].iter().all(|v| v.all_lanes_finite())
        {
            return Err(FxTriangleError::NonFiniteOutput);
        }

        let (sx0_v, sy0_v, sz0_v) = (sx_0.val(), sy_0.val(), sz_0.val());
        let atm_lo = (sx0_v - sy0_v).abs();
        let atm_hi = sx0_v + sy0_v;
        let atm_rho = (sx0_v * sx0_v + sy0_v * sy0_v - sz0_v * sz0_v) / (2.0 * sx0_v * sy0_v);
        if atm_rho.abs() > 1.0 + 1e-12 {
            diag_acc.triangle_violated = true;
            diag_acc.max_lo_viol = diag_acc.max_lo_viol.max((atm_lo - sz0_v).max(0.0));
            diag_acc.max_hi_viol = diag_acc.max_hi_viol.max((sz0_v - atm_hi).max(0.0));
            if diag_acc.worst_time.is_none() {
                diag_acc.worst_time = Some(0.0);
                diag_acc.worst_z = Some(0.0);
            }
        }
        let arbitrage_diagnostic = TriangleCorrelationArbitrageDiagnostic {
            atm_spot_sigma_x: sx0_v,
            atm_spot_sigma_y: sy0_v,
            atm_spot_sigma_z: sz0_v,
            atm_triangle_lower_bound: atm_lo,
            atm_triangle_upper_bound: atm_hi,
            atm_implied_corr: atm_rho,
            rho_max: cfg.rho_max,
            soft_clamp_threshold: soft_threshold,
            min_raw_corr: if diag_acc.min_raw.is_finite() {
                diag_acc.min_raw
            } else {
                atm_rho
            },
            max_raw_corr: if diag_acc.max_raw.is_finite() {
                diag_acc.max_raw
            } else {
                atm_rho
            },
            min_clamped_corr: diag_acc.min_clamped,
            max_clamped_corr: diag_acc.max_clamped,
            clamp_activated: diag_acc.clamp_activated,
            clamped_node_count: diag_acc.clamped_nodes,
            total_active_node_count: diag_acc.total_active_nodes,
            clamped_mass_fraction: if diag_acc.total_active_mass > 0.0 {
                (diag_acc.clamped_mass / diag_acc.total_active_mass).clamp(0.0, 1.0)
            } else {
                0.0
            },
            triangle_inequality_violated: diag_acc.triangle_violated,
            max_lower_bound_violation: diag_acc.max_lo_viol,
            max_upper_bound_violation: diag_acc.max_hi_viol,
            worst_violation_time: diag_acc.worst_time,
            worst_violation_z: diag_acc.worst_z,
        };

        Ok(CalibratedFxTriangleLocalCorr {
            market: market.clone(),
            expiry,
            times,
            x_grid,
            y_grid,
            z_grid,
            dx,
            dy,
            sig_x_slices,
            sig_y_slices,
            sig_z_slices,
            rho_raw_slices,
            rho_loc_slices,
            terminal_masses_xy: q,
            terminal_total_mass: m0,
            terminal_martingale_x: mx,
            terminal_martingale_y: my,
            max_slice_conservation_error: max_cons_err,
            arbitrage_diagnostic,
        })
    })
}

// =============================================================================
// 3-Leg Terminal FP Smile Repricing & IFT Implied-Vol Diagnostics
// =============================================================================

/// Repriced vanilla option prices and IFT-lifted Black-76 implied volatilities across
/// all three triangle legs (`X`, `Y`, and cross `Z` via the $\mathbb{Q}_0$ Margrabe identity).
#[derive(Clone, Debug, PartialEq)]
pub struct TriangleSmileRepricingReport<T: Real = f64> {
    pub leg_x_strikes: Vec<T>,
    pub leg_x_prices_c0: Vec<T>,
    pub leg_x_implied_vols: Vec<T>,
    pub leg_y_strikes: Vec<T>,
    pub leg_y_prices_c0: Vec<T>,
    pub leg_y_implied_vols: Vec<T>,
    pub cross_z_strikes: Vec<T>,
    /// Cross-pair prices in pivot currency $C_2$: $P_2(T)\,\mathbb{E}^{\mathbb{Q}_0}[e^{y_T}(Z_T - K_Z)^+]$.
    pub cross_z_prices_c2: Vec<T>,
    pub cross_z_implied_vols: Vec<T>,
}

/// Reprice all three triangle smiles directly from the calibrated terminal 2D Fokker–Planck
/// cell-mass law $Q_{i,j}$ (including cross pair $Z = X/Y$ via the exact $\mathbb{Q}_0$ Margrabe
/// exchange identity), inverting implied volatilities in `<T: Real>` via [`try_implied_black_vol_ift`].
pub fn try_reprice_triangle_smiles_from_fp<T: Real>(
    cal: &CalibratedFxTriangleLocalCorr<T>,
    strikes_x: &[T],
    strikes_y: &[T],
    strikes_z: &[T],
) -> Result<TriangleSmileRepricingReport<T>, FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        validate_calibrated_surface(cal)?;
        if strikes_x
            .iter()
            .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
            || strikes_y
                .iter()
                .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
            || strikes_z
                .iter()
                .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
        {
            return Err(FxTriangleError::InvalidInput(
                "all repricing strikes must be finite and strictly positive",
            ));
        }
        let (nx, ny) = (cal.nx(), cal.ny());
        let t = cal.expiry;
        let df_c0 = cal.market.df_c0(t);
        let df_c2 = cal.market.df_c2(t);
        let fwd_x = cal.market.forward_x(t);
        let fwd_y = cal.market.forward_y(t);
        let fwd_z = cal.market.forward_z(t);
        let exp_x: Vec<f64> = cal.x_grid.iter().map(|&x| x.exp()).collect();
        let exp_y: Vec<f64> = cal.y_grid.iter().map(|&y| y.exp()).collect();

        // Marginal cell masses for X and Y.
        let mut marg_x = vec![T::zero(); nx];
        let mut marg_y = vec![T::zero(); ny];
        for (i, mx_i) in marg_x.iter_mut().enumerate().take(nx) {
            let row = i * ny;
            for (j, my_j) in marg_y.iter_mut().enumerate().take(ny) {
                let q = cal.terminal_masses_xy[row + j];
                *mx_i += q;
                *my_j += q;
            }
        }

        // Leg X vanillas (price OTM side for maximal implied-vol inversion accuracy).
        let mut leg_x_prices_c0 = Vec::with_capacity(strikes_x.len());
        let mut leg_x_implied_vols = Vec::with_capacity(strikes_x.len());
        for &kx in strikes_x {
            let is_call = kx.val() >= fwd_x.val();
            let mut undisc = T::zero();
            for (i, &ex) in exp_x.iter().enumerate() {
                let x_spot = fwd_x * ex;
                let pay = if is_call {
                    (x_spot - kx).max_val(T::zero())
                } else {
                    (kx - x_spot).max_val(T::zero())
                };
                undisc += marg_x[i] * pay;
            }
            let iv = try_implied_black_vol_ift(fwd_x, kx, t, undisc, is_call)?;
            // Report call price consistently via put-call parity if we inverted the OTM put.
            let call_undisc = if is_call {
                undisc
            } else {
                undisc + (fwd_x - kx)
            };
            leg_x_prices_c0.push(df_c0 * call_undisc);
            leg_x_implied_vols.push(iv);
        }

        // Leg Y vanillas.
        let mut leg_y_prices_c0 = Vec::with_capacity(strikes_y.len());
        let mut leg_y_implied_vols = Vec::with_capacity(strikes_y.len());
        for &ky in strikes_y {
            let is_call = ky.val() >= fwd_y.val();
            let mut undisc = T::zero();
            for (j, &ey) in exp_y.iter().enumerate() {
                let y_spot = fwd_y * ey;
                let pay = if is_call {
                    (y_spot - ky).max_val(T::zero())
                } else {
                    (ky - y_spot).max_val(T::zero())
                };
                undisc += marg_y[j] * pay;
            }
            let iv = try_implied_black_vol_ift(fwd_y, ky, t, undisc, is_call)?;
            let call_undisc = if is_call {
                undisc
            } else {
                undisc + (fwd_y - ky)
            };
            leg_y_prices_c0.push(df_c0 * call_undisc);
            leg_y_implied_vols.push(iv);
        }

        // Cross leg Z via exact Q_0 Margrabe identity:
        // E^{Q_2}[(Z_T - K_Z)_+] = E^{Q_0}[e^{y_T} (F_Z e^{x_T - y_T} - K_Z)_+]
        //                         = E^{Q_0}[(F_Z e^{x_T} - K_Z e^{y_T})_+].
        let mut cross_z_prices_c2 = Vec::with_capacity(strikes_z.len());
        let mut cross_z_implied_vols = Vec::with_capacity(strikes_z.len());
        for &kz in strikes_z {
            let is_call = kz.val() >= fwd_z.val();
            let mut undisc_c2 = T::zero();
            for (i, &ex) in exp_x.iter().enumerate() {
                let fz_ex = fwd_z * ex;
                let row = i * ny;
                for (j, &ey) in exp_y.iter().enumerate() {
                    let kz_ey = kz * ey;
                    let pay = if is_call {
                        (fz_ex - kz_ey).max_val(T::zero())
                    } else {
                        (kz_ey - fz_ex).max_val(T::zero())
                    };
                    undisc_c2 += cal.terminal_masses_xy[row + j] * pay;
                }
            }
            let iv = try_implied_black_vol_ift(fwd_z, kz, t, undisc_c2, is_call)?;
            let call_undisc = if is_call {
                undisc_c2
            } else {
                undisc_c2 + (fwd_z - kz)
            };
            cross_z_prices_c2.push(df_c2 * call_undisc);
            cross_z_implied_vols.push(iv);
        }

        Ok(TriangleSmileRepricingReport {
            leg_x_strikes: strikes_x.to_vec(),
            leg_x_prices_c0,
            leg_x_implied_vols,
            leg_y_strikes: strikes_y.to_vec(),
            leg_y_prices_c0,
            leg_y_implied_vols,
            cross_z_strikes: strikes_z.to_vec(),
            cross_z_prices_c2,
            cross_z_implied_vols,
        })
    })
}
