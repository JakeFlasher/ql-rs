//! Conservative, exact-martingale 2D Hundsdorfer–Verwer ADI Fokker–Planck
//! calibration of the 3-currency FX triangle local-correlation surface
//! $\rho_{\mathrm{loc}}(t, z)$ via Radon–Nikodym weighted Gyöngy projection,
//! plus arbitrage diagnostics and 3-leg smile self-consistency repricing.

use super::{
    AdiOps2D, AdiWorkspace2D, FX_TRIANGLE_DEFAULT_RHO_MAX, FX_TRIANGLE_HV_THETA, FxTriangleError,
    FxTriangleLocalVol, FxTriangleMarket, MAX_TRIANGLE_GRID_CELLS, MAX_TRIANGLE_TIME_STEPS,
    TerminalLeg, TridiagOp1D, central_first_deriv_weights, checked_grid_cells, dual_cell_widths,
    intrinsic, linear_bracket, linear_bracket_real, martingale_backward_stencil,
    smooth_clamp_correlation, symmetric_sinh_grid, try_implied_black_vol_ift,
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

/// Calibrated 3-currency FX triangle local-correlation surface and forward 2D FP quadrature.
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
    /// Signed terminal HV-ADI quadrature weights $Q_{i,j} \approx q(T, x_i, y_j)\Delta x_i \Delta y_j$ (`nx * ny`, x-major).
    /// The mixed stencil preserves mass and both martingales but can produce negative
    /// weights. Use [`Self::try_terminal_probabilities`] before probability calculations.
    pub terminal_masses_xy: Vec<T>,
    /// Terminal total mass $\sum_{i,j} Q_{i,j}$.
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

    /// Return the unmodified weights if every cell is nonnegative and total
    /// mass and both normalized forwards equal one within `1e-10` in primal
    /// units. Recompute the moments since the public mesh and weights are mutable.
    pub fn try_terminal_probabilities(&self) -> Result<&[T], FxTriangleError> {
        validate_calibrated_surface(self)?;
        if self.terminal_masses_xy.iter().any(|q| q.val() < 0.) {
            return Err(FxTriangleError::CalibrationFailed(
                "signed quadrature contains negative weights",
            ));
        }
        let exp_x: Vec<_> = self.x_grid.iter().map(|x| x.exp()).collect();
        let exp_y: Vec<_> = self.y_grid.iter().map(|y| y.exp()).collect();
        let (mass, mx, my) = moment_check(&self.terminal_masses_xy, &exp_x, &exp_y, |q| q.val());
        if [mass, mx, my]
            .into_iter()
            .any(|m| !m.is_finite() || (m - 1.).abs() > 1e-10)
        {
            return Err(FxTriangleError::CalibrationFailed(
                "quadrature violates probability or forward conservation",
            ));
        }
        Ok(&self.terminal_masses_xy)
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
        let (iz, wz) = linear_bracket_real(&self.z_grid, z);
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
        let (iy, wy) = linear_bracket_real(&self.y_grid, y);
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
    let n2 = checked_grid_cells::<T>(nx, ny, MAX_TRIANGLE_GRID_CELLS)?;
    checked_grid_cells::<T>(ny, nz, MAX_TRIANGLE_GRID_CELLS)?;
    if !(2..=MAX_TRIANGLE_TIME_STEPS + 1).contains(&nt) || nx < 3 || ny < 3 || nz < 3 {
        return Err(FxTriangleError::InvalidInput(
            "invalid calibrated surface grid size",
        ));
    }
    if !cal.times.iter().all(|t| t.is_finite())
        || !cal.times.windows(2).all(|w| w[1] > w[0])
        || cal.times[0] != 0.0
        || cal.times[nt - 1] != cal.expiry
    {
        return Err(FxTriangleError::InvalidInput(
            "calibrated times must be finite, strictly increasing, and span [0, expiry]",
        ));
    }
    for grid in [&cal.x_grid, &cal.y_grid, &cal.z_grid] {
        if !grid.iter().all(|v| v.is_finite())
            || !grid.windows(2).all(|w| w[1] > w[0])
            || !(grid[0] < 0.0 && *grid.last().unwrap() > 0.0)
        {
            return Err(FxTriangleError::InvalidInput(
                "calibrated spatial grid must be finite, strictly increasing, and bracket 0.0",
            ));
        }
    }
    if cal.sig_x_slices.len() != nt
        || cal.sig_y_slices.len() != nt
        || cal.sig_z_slices.len() != nt
        || cal.rho_loc_slices.len() != nt
        || cal.terminal_masses_xy.len() != n2
        || cal.rho_raw_slices.len() != nt
        || cal.dx.len() != nx
        || cal.dy.len() != ny
    {
        return Err(FxTriangleError::InvalidInput(
            "calibrated surface slice dimensions mismatch",
        ));
    }
    let bad_vols = |vols: &[Vec<T>], n| {
        vols.iter()
            .any(|s| s.len() != n || s.iter().any(|v| !v.all_lanes_finite() || v.val() <= 0.0))
    };
    if bad_vols(&cal.sig_x_slices, nx)
        || bad_vols(&cal.sig_y_slices, ny)
        || bad_vols(&cal.sig_z_slices, nz)
        || cal
            .dx
            .iter()
            .chain(&cal.dy)
            .any(|&v| !v.is_finite() || v <= 0.)
        || cal.terminal_masses_xy.iter().any(|v| !v.all_lanes_finite())
        || cal
            .rho_raw_slices
            .iter()
            .any(|s| s.len() != nz || s.iter().any(|v| !v.all_lanes_finite()))
        || cal.rho_loc_slices.iter().any(|s| {
            s.len() != nz
                || s.iter()
                    .any(|v| !v.all_lanes_finite() || v.val().abs() >= 1.0)
        })
    {
        return Err(FxTriangleError::InvalidInput(
            "invalid calibrated surface data",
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
    /// For each `k in 0..nz`, list of `(j, ix, wx, exp_y)` where $y_j + z_k \in [x_0, x_{nx-1}]$.
    entries: Vec<Vec<(usize, usize, f64, f64)>>,
    /// Fallback anchor `(ix, wx, iy, wy)` for the Gaussian conditional mean $(x^*(z_k), y^*(z_k))$.
    prior_anchors: Vec<(usize, f64, usize, f64)>,
}

impl DiagonalLookupTable {
    fn build(
        x_grid: &[f64],
        y_grid: &[f64],
        z_grid: &[f64],
        sig_x0: f64,
        sig_y0: f64,
        sig_z0: f64,
    ) -> Self {
        let (nx, ny, nz) = (x_grid.len(), y_grid.len(), z_grid.len());
        let (x_lo, x_hi) = (x_grid[0], x_grid[nx - 1]);
        let mut entries = Vec::with_capacity(nz);
        let mut prior_anchors = Vec::with_capacity(nz);
        let ratio = (sig_x0 - sig_y0) / sig_z0;
        let y_slope =
            ((ratio * sig_x0 / sig_z0 + ratio * sig_y0 / sig_z0 - 1.) * 0.5).clamp(-1., 0.);
        for &zk in z_grid {
            let mut row = Vec::with_capacity(ny);
            for (j, &yj) in y_grid.iter().enumerate() {
                let x = yj + zk;
                if x >= x_lo && x <= x_hi {
                    let (ix, wx) = linear_bracket(x_grid, x);
                    row.push((j, ix, wx, yj.exp()));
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
fn build_martingale_fp_1d<T: Real>(nodes: &[f64], sig: &[T], sqrt_t: f64, op: &mut TridiagOp1D<T>) {
    let n = nodes.len();
    op.clear();
    for i in 1..n - 1 {
        let hm = nodes[i] - nodes[i - 1];
        let hp = nodes[i + 1] - nodes[i];
        let width = sig[i] * sqrt_t;
        let (cm, cp) = martingale_backward_stencil(hm, hp, width);
        op.upper[i - 1] += cm;
        op.diag[i] -= cm + cp;
        op.lower[i + 1] += cp;
    }
}

struct FpTriangleStepOps<'a, T: Real> {
    sqrt_t: f64,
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
        build_martingale_fp_1d(self.x_grid, sig_x, self.sqrt_t, self.op_x);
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
        build_martingale_fp_1d(self.y_grid, sig_y, self.sqrt_t, self.op_y);
        for i in 0..nx {
            let row = i * ny;
            self.op_y
                .apply_into(&q[row..row + ny], &mut a2[row..row + ny]);
        }

        // Mixed derivative transpose A_0 = L_{xy}^T preserving 1, e^x, e^y identically.
        let sx_scale = self.sqrt_t / super::axis_unit(self.x_grid);
        let sy_scale = self.sqrt_t / super::axis_unit(self.y_grid);
        for i in 1..nx - 1 {
            let ax = self.dx_w[i];
            let sx = sig_x[i] * sx_scale;
            for j in 1..ny - 1 {
                let idx = i * ny + j;
                let iz = self.z_lookup.idx[idx];
                let wz = self.z_lookup.wt[idx];
                let rho_ij = rho_z[iz] * (1.0 - wz) + rho_z[iz + 1] * wz;
                let m = rho_ij * sx * (sig_y[j] * sy_scale) * q[idx];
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
        build_martingale_fp_1d(self.x_grid, self.sig_x_curr, self.sqrt_t, self.op_x);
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
        build_martingale_fp_1d(self.y_grid, self.sig_y_curr, self.sqrt_t, self.op_y);
        self.op_y.solve_implicit(rhs, s, out, self.c_sc);
    }
}

// A common power-of-two unit cancels from each covariance ratio and
// preserves equal quoted values even at extreme annualization scales.
fn vol_unit(x: f64, y: f64) -> f64 {
    let peak = x.sqrt() * y.sqrt();
    f64::from_bits(peak.to_bits() & 0x7ff0_0000_0000_0000).max(f64::MIN_POSITIVE)
}

// Form x² + y² − z² without losing the smaller leg when the larger
// volatility equals (or almost equals) the cross volatility.
fn cov_numerator<T: Real>(sx: T, sy: T, sz: T) -> T {
    let (big, small) = if sx.val() >= sy.val() {
        (sx, sy)
    } else {
        (sy, sx)
    };
    (big - sz) * (big + sz) + small * small
}

pub(super) fn implied_corr<T: Real>(sx: T, sy: T, sz: T) -> T {
    let unit = vol_unit(sx.val(), sy.val());
    let (x, y, z) = (sx / unit, sy / unit, sz / unit);
    cov_numerator(x, y, z) / (x * y * 2.)
}

fn interpolate<T: Real>(slice: &[T], i: usize, w: f64) -> T {
    if w <= 0.5 {
        slice[i] + (slice[i + 1] - slice[i]) * w
    } else {
        slice[i + 1] + (slice[i] - slice[i + 1]) * (1. - w)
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
    // The y-cell width in the conditional integral cancels its factor
    // in the density. Form Q⁺/dx directly, even on very narrow meshes.
    for (i, &dxi) in dx.iter().enumerate().take(nx) {
        let inv_dxi = 1.0 / dxi;
        let row = i * ny;
        for j in 0..ny {
            let qp = q_masses[row + j].max_val(T::zero());
            density_buf[row + j] = qp * inv_dxi;
        }
    }

    let nz = z_grid.len();
    let mut bounds = vec![[0.; 3]; nz];
    let mut slice_max_dens = 0.0_f64;

    let max_vol = |s: &[T]| s.iter().map(|s| s.val()).fold(0., f64::max);
    let (mx, my) = (max_vol(sig_x), max_vol(sig_y));
    let unit = vol_unit(mx, my);
    let bound_scale = unit / mx.max(my);
    for k in 0..nz {
        let sz = sig_z[k] / unit;
        let [mut mass, mut lower, mut upper] = [0.; 3];
        let mut n_var = T::zero();
        let mut n_prod = T::zero();
        for &(j, ix, wx, exp_y) in &diag_lookup.entries[k] {
            let omx = 1.0 - wx;
            let q_interp = density_buf[ix * ny + j] * omx + density_buf[(ix + 1) * ny + j] * wx;
            let w = q_interp * exp_y;
            let sx = interpolate(sig_x, ix, wx) / unit;
            let sy = sig_y[j] / unit;
            if diag_accum.is_some() {
                let (x, y) = (sx.val() * bound_scale, sy.val() * bound_scale);
                mass += w.val();
                lower += w.val() * (x - y) * (x - y);
                upper += w.val() * (x + y) * (x + y);
            }
            n_var += w * cov_numerator(sx, sy, sz);
            n_prod += w * (sx * sy * 2.0);
        }
        let (ix_p, wx_p, iy_p, wy_p) = diag_lookup.prior_anchors[k];
        let sx_p = interpolate(sig_x, ix_p, wx_p) / unit;
        let sy_p = interpolate(sig_y, iy_p, wy_p) / unit;
        let num = n_var + cov_numerator(sx_p, sy_p, sz) * wing_reg;
        let den = n_prod + (sx_p * sy_p * 2.0) * wing_reg;
        let raw = num / den;
        let (clamped, _hit) = smooth_clamp_correlation(raw, rho_max);
        rho_raw_out[k] = raw;
        rho_loc_out[k] = clamped;
        bounds[k] = [mass, lower, upper];
        slice_max_dens = slice_max_dens.max(mass);
    }

    if let Some(acc) = diag_accum {
        let unit = mx.max(my);
        let dz = dual_cell_widths(z_grid);
        let floor = acc.density_floor * slice_max_dens.max(1e-12);
        for k in 0..nz {
            let [dv, diff_sq, sum_sq] = bounds[k];
            let clamped_v = rho_loc_out[k].val();
            acc.min_clamped = acc.min_clamped.min(clamped_v);
            acc.max_clamped = acc.max_clamped.max(clamped_v);
            let mass_k = dv * dz[k];
            if dv > 0. && dv >= floor {
                let raw_v = rho_raw_out[k].val();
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
                let sz_min = (diff_sq / dv).sqrt() * unit;
                let sz_max = (sum_sq / dv).sqrt() * unit;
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

fn moment_check<M, T: Real>(
    masses: &[M],
    exp_x: &[f64],
    exp_y: &[f64],
    value: impl Fn(&M) -> T,
) -> (T, T, T) {
    let (mut m0, mut mx, mut my) = (T::zero(), T::zero(), T::zero());
    for (&ex, row) in exp_x.iter().zip(masses.chunks_exact(exp_y.len())) {
        for (&ey, weight) in exp_y.iter().zip(row) {
            let q = value(weight);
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
        // The diagonal projection also allocates up to ny entries per z node.
        checked_grid_cells::<T>(ny, nz, MAX_TRIANGLE_GRID_CELLS)?;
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
                if ![hx, hy, hz]
                    .iter()
                    .all(|v| v.is_finite() && *v > super::MIN_FIXED_HALF_WIDTH)
                {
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
                let sx_ref = sx_0.val().max(sx_m.val()) * sqrt_t;
                let sy_ref = sy_0.val().max(sy_m.val()) * sqrt_t;
                let sz_ref = sz_0.val().max(sz_m.val()) * sqrt_t;
                // Keep the customary mesh at ordinary scales but cap both
                // floors in units of terminal standard deviation.
                let half = |s: f64| (cfg.std_dev_width * s).max(0.25_f64.min(8. * s));
                let scale = |s: f64| (0.35 * s).max(0.05_f64.min(s));
                (
                    half(sx_ref),
                    half(sy_ref),
                    half(sz_ref),
                    scale(sx_ref),
                    scale(sy_ref),
                    scale(sz_ref),
                    sx_ref,
                    sy_ref,
                    sz_ref,
                )
            };

        if [half_x, half_y, half_z].into_iter().any(|w| !w.is_normal()) {
            return Err(FxTriangleError::InvalidInput(
                "spatial grid cannot resolve volatility",
            ));
        }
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
            DiagonalLookupTable::build(&x_grid, &y_grid, &z_grid, diag_sx, diag_sy, diag_sz);

        let dt = expiry / nt as f64;
        let times: Vec<f64> = (0..=nt)
            .map(|m| if m == nt { expiry } else { m as f64 * dt })
            .collect();

        if times.windows(2).any(|p| p[0] >= p[1]) {
            return Err(FxTriangleError::InvalidInput(
                "time grid cannot resolve expiry",
            ));
        }

        // Exact-martingale initial Dirac (or 2-node moment-matched) cell-mass distribution at (0, 0).
        let mut q = vec![T::zero(); n2];
        let seed_1d = |grid: &[f64]| -> [(usize, f64); 2] {
            let n = grid.len();
            let hi = grid.partition_point(|&v| v < 0.0).clamp(1, n - 1);
            if grid[hi] == 0. {
                [(hi, 1.0), (hi, 0.0)]
            } else if grid[hi - 1] == 0. {
                [(hi - 1, 1.0), (hi - 1, 0.0)]
            } else {
                let (ea, eb) = (grid[hi - 1].exp_m1(), grid[hi].exp_m1());
                let w_lo = eb / (eb - ea);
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
            let sx = interpolate(&sig_x_slices[0], ix_p, wx_p);
            let sy = interpolate(&sig_y_slices[0], iy_p, wy_p);
            let raw = implied_corr(sx, sy, sig_z_slices[0][k]);
            let (clamped, _) = smooth_clamp_correlation(raw, cfg.rho_max);
            rho_raw0.push(raw);
            rho_loc0.push(clamped);
        }
        rho_raw_slices.push(rho_raw0);
        rho_loc_slices.push(rho_loc0);

        let delta_clamp = 0.04_f64.min(0.1 * cfg.rho_max);
        let soft_threshold = cfg.rho_max - delta_clamp;
        let (sx0_v, sy0_v, sz0_v) = (sx_0.val(), sy_0.val(), sz_0.val());
        let atm_lo = (sx0_v - sy0_v).abs();
        let atm_hi = sx0_v + sy0_v;
        let atm_rho = implied_corr(sx0_v, sy0_v, sz0_v);
        let (atm_clamped, _) = smooth_clamp_correlation(atm_rho, cfg.rho_max);
        let atm_is_clamped = atm_rho.abs() > soft_threshold;
        let atm_lo_viol = (atm_lo - sz0_v).max(0.0);
        let atm_hi_viol = (sz0_v - atm_hi).max(0.0);
        let atm_violated =
            atm_rho.abs() > 1.0 + 1e-12 || atm_lo_viol > 1e-12 || atm_hi_viol > 1e-12;
        let mut diag_acc = ArbDiagAccumulator {
            density_floor: cfg.diagnostic_density_floor,
            soft_threshold,
            min_raw: atm_rho,
            max_raw: atm_rho,
            min_clamped: atm_clamped,
            max_clamped: atm_clamped,
            clamp_activated: atm_is_clamped,
            clamped_nodes: usize::from(atm_is_clamped),
            total_active_nodes: 1,
            clamped_mass: if atm_is_clamped { 1.0 } else { 0.0 },
            total_active_mass: 1.0,
            triangle_violated: atm_violated,
            max_lo_viol: atm_lo_viol,
            max_hi_viol: atm_hi_viol,
            worst_time: atm_violated.then_some(0.0),
            worst_z: atm_violated.then_some(0.0),
        };
        for r in &rho_loc_slices[0] {
            let rv = r.val();
            diag_acc.min_clamped = diag_acc.min_clamped.min(rv);
            diag_acc.max_clamped = diag_acc.max_clamped.max(rv);
        }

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
        let mut sig_x_s = vec![T::zero(); nx];
        let mut sig_y_s = vec![T::zero(); ny];
        let mut rho_s = vec![T::zero(); nz];
        let mut max_cons_err = 0.0_f64;

        // March in t/T with widths σ√T. Keep quoted market slices annualized.
        for m in 1..=nt {
            let h = (times[m] - times[m - 1]) / expiry;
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
                        let w0 = 1.0 - w1;
                        for i in 0..nx {
                            sig_x_s[i] = sig_x_slices[0][i] * w0 + sig_x_slices[1][i] * w1;
                        }
                        for j in 0..ny {
                            sig_y_s[j] = sig_y_slices[0][j] * w0 + sig_y_slices[1][j] * w1;
                        }
                        for k in 0..nz {
                            rho_s[k] = rho_prev[k] * w0 + rho_loc_curr[k] * w1;
                        }
                        let mut ops = FpTriangleStepOps {
                            sqrt_t,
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
                        adi.step_in_place_with_theta(&mut q_sub, h_sub, 1.0, true, &mut ops);
                    }
                    q_next.copy_from_slice(&q_sub);
                    project_gyongy_local_corr(
                        &q_next,
                        nx,
                        ny,
                        &dx,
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
                        sqrt_t,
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
                    adi.step_into_with_theta(
                        &q,
                        &mut q_next,
                        h,
                        FX_TRIANGLE_HV_THETA,
                        false,
                        &mut ops,
                    );
                    project_gyongy_local_corr(
                        &q_next,
                        nx,
                        ny,
                        &dx,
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
            let (m0, mx, my) = moment_check(&q, &exp_x, &exp_y, |&q| q);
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

        let (m0, mx, my) = moment_check(&q, &exp_x, &exp_y, |&q| q);
        if q.iter().any(|v| !v.all_lanes_finite())
            || rho_loc_slices
                .iter()
                .chain(&rho_raw_slices)
                .flatten()
                .any(|v| !v.all_lanes_finite())
            || ![m0, mx, my].iter().all(|v| v.all_lanes_finite())
        {
            return Err(FxTriangleError::NonFiniteOutput);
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
            min_raw_corr: diag_acc.min_raw,
            max_raw_corr: diag_acc.max_raw,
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
            for (i, &x) in cal.x_grid.iter().enumerate() {
                let pay = intrinsic(TerminalLeg::new(fwd_x, x).gap(kx), is_call);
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
            for (j, &y) in cal.y_grid.iter().enumerate() {
                let pay = intrinsic(TerminalLeg::new(fwd_y, y).gap(ky), is_call);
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
            for (i, &x) in cal.x_grid.iter().enumerate() {
                let a = TerminalLeg::new(fwd_z, x);
                let row = i * ny;
                for (j, &y) in cal.y_grid.iter().enumerate() {
                    let b = TerminalLeg::new(kz, y);
                    let pay = intrinsic(a.weighted(T::one(), b, -T::one(), T::zero()), is_call);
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

        if leg_x_prices_c0
            .iter()
            .chain(&leg_y_prices_c0)
            .chain(&cross_z_prices_c2)
            .any(|v| !v.all_lanes_finite())
        {
            return Err(FxTriangleError::NonFiniteOutput);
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
