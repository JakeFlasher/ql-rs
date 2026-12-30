//! 3D `(x_d, x_f, y_S)` Hundsdorfer-Verwer ADI PDE solver for:
//! 1. Issuer-Callable, FX-KO & TARN-Capped PRDC Notes (`CallableTarnPrdcSpec<T>`),
//! 2. Constant-Notional & MtM FX-Resetting Cross-Currency Bermudan Swaptions (`XccyBermudanSwaptionSpec<T>`).
//!
//! Solves in domestic-curve-discounted forward value $U(t, x_d, x_f, y_S) = P_d(0, t) V(t, x_d, x_f, y_S)$
//! so deterministic curve instantaneous forwards cancel identically from the PDE.

use crate::TargetRedemptionStyle;
use crate::xccy_prdc_3f::model::{XccyHybrid3fModel, XccyMarketCurves, XccyPrdc3fError};
use crate::xccy_prdc_3f::{
    CallableTarnPrdcSpec, PrdcCouponPeriod, PrdcKnockoutTiming, PrdcPath, PrecomputedSwapCurve,
    XccyBermudanSwaptionSpec, XccyNotionalSpec, constant_domestic_leg_pv_at,
    constant_foreign_leg_pv_at, constant_xccy_swap_pv_at, final_coupon,
    mtm_domestic_reset_entry_adj, mtm_domestic_reset_period_pv_at, mtm_foreign_reset_entry_adj,
    mtm_foreign_reset_period_pv_at,
};
use ql_ad::{Real, TapeScope};

/// Classical 2D L-stable Hundsdorfer-Verwer parameter $\theta = 1 - 1/\sqrt{2}$.
pub const HV_THETA_2D_L_STABLE: f64 = 1.0 - std::f64::consts::FRAC_1_SQRT_2;

/// Default 3D Hundsdorfer-Verwer parameter ($\theta = 0.5$, unconditionally stable in 3D
/// across the full PSD $3\times 3$ correlation cone with Rannacher startup).
pub const HV_THETA_3D_DEFAULT: f64 = 0.5;

/// Configuration for the 3D `(x_d, x_f, y_S)` Hundsdorfer-Verwer ADI PDE solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adi3dConfig {
    /// Grid nodes along domestic state $x_d$ (minimum 3; odd places 0.0 on a grid node).
    pub n_dom: usize,
    /// Grid nodes along foreign state $x_f$ (minimum 3; collapses to 1 when $\sigma_f \equiv 0$).
    pub n_for: usize,
    /// Grid nodes along detrended log-FX $y_S = \ln(S/F(0,t))$ (minimum 5).
    pub n_fx: usize,
    /// Number of auxiliary accumulated-coupon slices $u_a \in [0, 1]$ when TARN is active (minimum 2).
    pub n_tarn: usize,
    /// Time steps per schedule interval (minimum 1).
    pub steps_per_period: usize,
    /// Number of Rannacher implicit-Euler half-step pairs applied after each terminal / event date.
    pub rannacher_steps: usize,
    /// Hundsdorfer-Verwer splitting parameter $\theta \in [1 - 1/\sqrt{2}, 1]$ (default `0.5`).
    pub theta: f64,
    /// Spatial half-width in standard deviations for IR axes $(x_d, x_f)$.
    pub std_devs_ir: f64,
    /// Spatial half-width in standard deviations for log-FX axis $y_S$.
    pub std_devs_fx: f64,
    /// Sinh grid concentration around origin (smaller = denser near 0; default `0.55`).
    pub sinh_concentration: f64,
    /// Optional explicit spatial half-widths `[half_dom, half_for, half_fx]`.
    /// When `None` (default), bounds are auto-sized from model volatilities.
    /// Pinning fixed bounds eliminates mesh-stretching bias when comparing AD against
    /// finite-difference volatility/correlation Greeks on coarse grids.
    pub fixed_half_widths: Option<[f64; 3]>,
    /// Checked cap on total spatial (times TARN) grid nodes before allocation.
    pub max_grid_nodes: usize,
    /// Checked cap on total `(nodes * time_steps)` PDE work before allocation.
    pub max_total_work: usize,
}

impl Default for Adi3dConfig {
    fn default() -> Self {
        Self {
            n_dom: 11,
            n_for: 11,
            n_fx: 35,
            n_tarn: 17,
            steps_per_period: 6,
            rannacher_steps: 2,
            theta: HV_THETA_3D_DEFAULT,
            std_devs_ir: 5.0,
            std_devs_fx: 5.5,
            sinh_concentration: 0.55,
            fixed_half_widths: None,
            max_grid_nodes: 300_000,
            max_total_work: 60_000_000,
        }
    }
}

impl Adi3dConfig {
    fn validate(&self) -> Result<(), XccyPrdc3fError> {
        if self.n_dom < 3 || self.n_for < 3 || self.n_fx < 5 || self.n_tarn < 2 {
            return Err(XccyPrdc3fError::InvalidInput(
                "3D ADI requires n_dom >= 3, n_for >= 3, n_fx >= 5, n_tarn >= 2",
            ));
        }
        if self.steps_per_period < 1 {
            return Err(XccyPrdc3fError::InvalidInput(
                "3D ADI requires steps_per_period >= 1",
            ));
        }
        if !self.theta.is_finite() || self.theta < HV_THETA_2D_L_STABLE - 1e-12 || self.theta > 1.0
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "3D ADI theta must lie in [1 - 1/sqrt(2), 1]",
            ));
        }
        if !self.std_devs_ir.is_finite()
            || !self.std_devs_fx.is_finite()
            || !self.sinh_concentration.is_finite()
            || self.std_devs_ir <= 0.0
            || self.std_devs_fx <= 0.0
            || !(1e-2..=1e4).contains(&self.sinh_concentration)
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "3D ADI grid widths must be positive and sinh_concentration must lie in [1e-2, 1e4]",
            ));
        }
        if let Some(hw) = self.fixed_half_widths
            && hw.iter().any(|&x| !x.is_finite() || x <= 0.0)
        {
            return Err(XccyPrdc3fError::InvalidInput(
                "3D ADI fixed_half_widths entries must be finite and strictly positive",
            ));
        }
        if self.max_grid_nodes == 0 || self.max_total_work == 0 {
            return Err(XccyPrdc3fError::InvalidInput(
                "3D ADI max_grid_nodes and max_total_work must be positive",
            ));
        }
        Ok(())
    }
}

/// Valuation report returned by the 3D HV-ADI PDE solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adi3dReport<T: Real = f64> {
    /// Present value in domestic currency at $(t=0, x_d=0, x_f=0, y_S=0)$.
    pub npv: T,
    /// Grid finite-difference spot FX delta $\partial V / \partial S_0$ at origin.
    pub spot_delta: T,
    /// Grid finite-difference spot FX gamma $\partial^2 V / \partial S_0^2$ at origin.
    pub spot_gamma: T,
    /// Effective spatial grid dimensions `[n_dom, n_for, n_fx]`.
    pub grid_dims: [usize; 3],
    /// Total backward ADI time steps executed (including Rannacher half-steps).
    pub time_steps: usize,
}

// =============================================================================
// 1D Grid, Tridiagonal Operator, and Reusable 3D HV-ADI Workspace
// =============================================================================

/// Check dimensions before constructing any axes, then charge each time
/// segment to the remaining step budget before expanding its substeps.
fn grid_budget<T: Real>(
    model: &XccyHybrid3fModel<T>,
    n_slices: usize,
    cfg: &Adi3dConfig,
) -> Result<(usize, usize), XccyPrdc3fError> {
    let nd = if model.sigma_dom.is_identically_zero() {
        1
    } else {
        cfg.n_dom
    };
    let nf = if model.sigma_for.is_identically_zero() {
        1
    } else {
        cfg.n_for
    };
    let ns = cfg.n_fx;
    let spatial = nd.checked_mul(nf).and_then(|v| v.checked_mul(ns)).ok_or(
        XccyPrdc3fError::GridLimitExceeded("3D spatial grid dimensions overflow"),
    )?;
    let total_nodes = spatial
        .checked_mul(n_slices)
        .ok_or(XccyPrdc3fError::GridLimitExceeded(
            "3D + auxiliary slice node count overflows",
        ))?;
    if total_nodes > cfg.max_grid_nodes {
        return Err(XccyPrdc3fError::GridLimitExceeded(
            "total 3D grid nodes exceed max_grid_nodes",
        ));
    }
    let budget = cfg.max_total_work / total_nodes;
    if budget == 0 {
        return Err(XccyPrdc3fError::GridLimitExceeded(
            "3D ADI total node-step work exceeds max_total_work",
        ));
    }
    std::alloc::Layout::array::<T>(total_nodes).map_err(|_| {
        XccyPrdc3fError::GridLimitExceeded("3D grid allocation exceeds memory layout")
    })?;
    Ok((spatial, budget))
}

/// Symmetric sinh-clustered 1D grid centered at `0.0` spanning `[-half_width, +half_width]`.
fn build_centered_grid(n: usize, half_width: f64, concentration: f64) -> Vec<f64> {
    if n <= 1 {
        return vec![0.0];
    }
    let alpha = (1.0 / concentration).asinh();
    let inv_sinh = 1.0 / alpha.sinh();
    let mut g = Vec::with_capacity(n);
    for i in 0..n {
        let xi = 2.0 * (i as f64) / ((n - 1) as f64) - 1.0;
        let val = if 2 * i + 1 == n {
            0.0
        } else {
            half_width * (alpha * xi).sinh() * inv_sinh
        };
        g.push(val);
    }
    g
}

/// Dual-cell intervals $[y_L, y_R]$ surrounding each node of a strictly increasing 1D grid.
fn dual_cell_bounds(nodes: &[f64]) -> Vec<(f64, f64)> {
    let n = nodes.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![(nodes[0], nodes[0])];
    }
    let mut out = Vec::with_capacity(n);
    out.push((nodes[0], 0.5 * (nodes[0] + nodes[1])));
    for i in 1..n - 1 {
        out.push((
            0.5 * (nodes[i - 1] + nodes[i]),
            0.5 * (nodes[i] + nodes[i + 1]),
        ));
    }
    out.push((0.5 * (nodes[n - 2] + nodes[n - 1]), nodes[n - 1]));
    out
}

/// Precomputed 2nd-order central first-derivative stencil weights on a 1D non-uniform grid.
#[derive(Clone, Debug)]
struct AxisFirstDeriv {
    wm: Vec<f64>,
    w0: Vec<f64>,
    wp: Vec<f64>,
}

impl AxisFirstDeriv {
    fn new(nodes: &[f64]) -> Self {
        let n = nodes.len();
        let mut wm = vec![0.0; n];
        let mut w0 = vec![0.0; n];
        let mut wp = vec![0.0; n];
        for i in 1..n.saturating_sub(1) {
            let hm = nodes[i] - nodes[i - 1];
            let hp = nodes[i + 1] - nodes[i];
            let hs = hm + hp;
            wm[i] = -hp / (hm * hs);
            w0[i] = (hp - hm) / (hm * hp);
            wp[i] = hm / (hp * hs);
        }
        Self { wm, w0, wp }
    }
}

#[derive(Clone, Debug)]
struct TridiagOp1D<T: Real> {
    lower: Vec<T>,
    diag: Vec<T>,
    upper: Vec<T>,
}

impl<T: Real> TridiagOp1D<T> {
    fn new(n: usize) -> Self {
        Self {
            lower: vec![T::zero(); n],
            diag: vec![T::zero(); n],
            upper: vec![T::zero(); n],
        }
    }

    #[inline]
    fn solve_implicit_strided(
        &self,
        rhs: &[T],
        out: &mut [T],
        offset: usize,
        stride: usize,
        s: f64,
        c_scratch: &mut [T],
    ) {
        let n = self.diag.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            let d0 = T::one() - self.diag[0] * s;
            out[offset] = rhs[offset] / d0;
            return;
        }
        let d0 = T::one() - self.diag[0] * s;
        c_scratch[0] = (-self.upper[0] * s) / d0;
        out[offset] = rhs[offset] / d0;
        for i in 1..n {
            let p = offset + i * stride;
            let a_i = -self.lower[i] * s;
            let b_i = T::one() - self.diag[i] * s;
            let c_i = if i + 1 < n {
                -self.upper[i] * s
            } else {
                T::zero()
            };
            let den = b_i - a_i * c_scratch[i - 1];
            c_scratch[i] = c_i / den;
            out[p] = (rhs[p] - a_i * out[p - stride]) / den;
        }
        for i in (0..n - 1).rev() {
            let p = offset + i * stride;
            out[p] -= c_scratch[i] * out[p + stride];
        }
    }
}

/// Builds a 1D backward operator $\mu \partial_x + \frac{1}{2} v \partial_{xx} + c$ with
/// exact 2nd-order central differencing in the diffusion regime ($v \ge |\mu| h$) and
/// M-matrix-safe automatic upwinding when Péclet $> 1$ (including $v = 0$).
#[allow(clippy::too_many_arguments)]
fn build_1d_backward_op<T: Real>(
    nodes: &[f64],
    mu_at: impl Fn(usize) -> T,
    var_at: impl Fn(usize) -> T,
    react_at: impl Fn(usize) -> T,
    is_spot_axis: bool,
    spot_lin_drift: T,
    theta_h_guard: f64,
    op: &mut TridiagOp1D<T>,
) {
    let n = nodes.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        op.lower[0] = T::zero();
        op.upper[0] = T::zero();
        op.diag[0] = react_at(0);
        return;
    }

    // Interior nodes: exact 2nd-order central when M-matrix-safe, automatic minimal upwinding otherwise.
    for i in 1..n - 1 {
        let hm = nodes[i] - nodes[i - 1];
        let hp = nodes[i + 1] - nodes[i];
        let hs = hm + hp;
        let m = mu_at(i);
        let v = var_at(i);
        let v_eff = if m.val() >= 0.0 {
            let req = m * hp;
            if v.val() < req.val() { req } else { v }
        } else {
            let req = -m * hm;
            if v.val() < req.val() { req } else { v }
        };
        let lo = (v_eff - m * hp) / (hm * hs);
        let up = (v_eff + m * hm) / (hp * hs);
        op.lower[i] = lo;
        op.upper[i] = up;
        op.diag[i] = -(lo + up) + react_at(i);
    }

    // Lower boundary i = 0.
    let h0 = nodes[1] - nodes[0];
    op.lower[0] = T::zero();
    if is_spot_axis {
        // Affine-in-spot BC: d2U/dS2 = 0 => d2U/dy2 = dU/dy, cancelling -0.5*sigma^2.
        let m0 = spot_lin_drift;
        if m0.val() >= 0.0 {
            let up = m0 / h0.exp_m1();
            op.upper[0] = up;
            op.diag[0] = -up + react_at(0);
        } else {
            op.upper[0] = T::zero();
            op.diag[0] = react_at(0);
        }
    } else {
        // Zero-gamma / inward-drift BC on IR axis.
        let m0 = mu_at(0);
        if m0.val() >= 0.0 {
            let up = m0 / h0;
            op.upper[0] = up;
            op.diag[0] = -up + react_at(0);
        } else {
            op.upper[0] = T::zero();
            op.diag[0] = react_at(0);
        }
    }

    // Upper boundary i = n - 1.
    let hn = nodes[n - 1] - nodes[n - 2];
    op.upper[n - 1] = T::zero();
    if is_spot_axis {
        // Exact affine-in-spot one-sided derivative dU/dy = (U_{n-1} - U_{n-2}) / (1 - exp(-hn)).
        let mn = spot_lin_drift;
        let denom = -(-hn).exp_m1();
        if mn.val() <= 0.0 {
            let lo = -mn / denom;
            op.lower[n - 1] = lo;
            op.diag[n - 1] = -lo + react_at(n - 1);
        } else {
            // Outward drift at high spot: keep affine-in-spot stencil when strictly diagonally dominant.
            let rate = mn / denom;
            let cap = if theta_h_guard > 0.0 {
                0.25 / theta_h_guard
            } else {
                f64::INFINITY
            };
            let eff_rate = if rate.val() <= cap {
                rate
            } else {
                T::from_f64(cap)
            };
            op.lower[n - 1] = -eff_rate;
            op.diag[n - 1] = eff_rate + react_at(n - 1);
        }
    } else {
        let mn = mu_at(n - 1);
        if mn.val() <= 0.0 {
            let lo = -mn / hn;
            op.lower[n - 1] = lo;
            op.diag[n - 1] = -lo + react_at(n - 1);
        } else {
            op.lower[n - 1] = T::zero();
            op.diag[n - 1] = react_at(n - 1);
        }
    }
}

struct Grid3D {
    xd: Vec<f64>,
    xf: Vec<f64>,
    ys: Vec<f64>,
    ys_cells: Vec<(f64, f64)>,
    dd: AxisFirstDeriv,
    df: AxisFirstDeriv,
    ds: AxisFirstDeriv,
}

impl Grid3D {
    fn build<T: Real>(
        model: &XccyHybrid3fModel<T>,
        cap_t: f64,
        cfg: &Adi3dConfig,
    ) -> Result<Self, XccyPrdc3fError> {
        let xd = if model.sigma_dom.is_identically_zero() {
            vec![0.0]
        } else {
            let half_d = if let Some(hw) = cfg.fixed_half_widths {
                hw[0]
            } else {
                let var_d = XccyHybrid3fModel::state_variance(model.a_dom, &model.sigma_dom, cap_t)
                    .val()
                    .max(
                        XccyHybrid3fModel::state_variance(
                            model.a_dom,
                            &model.sigma_dom,
                            0.5 * cap_t,
                        )
                        .val(),
                    );
                cfg.std_devs_ir * var_d.sqrt().max(1e-4)
            };
            build_centered_grid(cfg.n_dom, half_d, cfg.sinh_concentration)
        };
        let xf = if model.sigma_for.is_identically_zero() {
            vec![0.0]
        } else {
            let half_f = if let Some(hw) = cfg.fixed_half_widths {
                hw[1]
            } else {
                let var_f = XccyHybrid3fModel::state_variance(model.a_for, &model.sigma_for, cap_t)
                    .val()
                    .max(
                        XccyHybrid3fModel::state_variance(
                            model.a_for,
                            &model.sigma_for,
                            0.5 * cap_t,
                        )
                        .val(),
                    );
                let std_f = var_f.sqrt().max(1e-4);
                let quanto_pad = model.rho_for_fx.val().abs()
                    * model.sigma_for.max_val()
                    * model.sigma_fx.max_val()
                    * XccyHybrid3fModel::hw_b(model.a_for.val(), cap_t);
                cfg.std_devs_ir * std_f + 2.0 * quanto_pad
            };
            build_centered_grid(cfg.n_for, half_f, cfg.sinh_concentration)
        };
        let ys = {
            let half_s = if let Some(hw) = cfg.fixed_half_widths {
                hw[2]
            } else {
                let var_s = model.total_forward_fx_variance(cap_t).val().max(0.0);
                let skew_pad = if model.fx_skew.is_flat() { 1.0 } else { 1.15 };
                cfg.std_devs_fx * (var_s.sqrt() * skew_pad).max(0.05)
            };
            build_centered_grid(cfg.n_fx, half_s, cfg.sinh_concentration)
        };
        for axis in [&xd, &xf, &ys] {
            if axis.iter().any(|v| !v.is_finite()) || axis.windows(2).any(|w| w[1] <= w[0]) {
                return Err(XccyPrdc3fError::InvalidInput(
                    "degenerate non-monotonic 3D ADI spatial grid",
                ));
            }
        }
        let ys_cells = dual_cell_bounds(&ys);
        let dd = AxisFirstDeriv::new(&xd);
        let df = AxisFirstDeriv::new(&xf);
        let ds = AxisFirstDeriv::new(&ys);
        Ok(Self {
            xd,
            xf,
            ys,
            ys_cells,
            dd,
            df,
            ds,
        })
    }

    #[inline]
    fn dims(&self) -> (usize, usize, usize) {
        (self.xd.len(), self.xf.len(), self.ys.len())
    }

    #[inline]
    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.xf.len() + j) * self.ys.len() + k
    }
}

/// Time-step-local 3D operators $(\mathcal{A}_0, \mathcal{A}_1, \mathcal{A}_2, \mathcal{A}_3)$
/// built once per time step and reusable across all auxiliary slices (TARN / dual swap grids).
struct StepOperators3D<T: Real> {
    op_d: TridiagOp1D<T>,
    /// One 1D foreign-axis operator per FX node $k$ (captures state-dependent quanto drift).
    ops_f: Vec<TridiagOp1D<T>>,
    /// One 1D FX-axis operator per $(i_d, j_f)$ pair (`i * nf + j`).
    ops_s: Vec<TridiagOp1D<T>>,
    /// Cross-derivative diffusion coefficients at midpoint time.
    c_df: T,
    c_ds: Vec<T>,
    c_fs: Vec<T>,
}

impl<T: Real> StepOperators3D<T> {
    fn new(nd: usize, nf: usize, ns: usize) -> Self {
        Self {
            op_d: TridiagOp1D::new(nd),
            ops_f: (0..ns).map(|_| TridiagOp1D::new(nf)).collect(),
            ops_s: (0..nd * nf).map(|_| TridiagOp1D::new(ns)).collect(),
            c_df: T::zero(),
            c_ds: vec![T::zero(); ns],
            c_fs: vec![T::zero(); ns],
        }
    }

    fn assemble(
        &mut self,
        grid: &Grid3D,
        model: &XccyHybrid3fModel<T>,
        curves: &XccyMarketCurves<'_, T>,
        t_mid: f64,
        theta_h_guard: f64,
    ) -> Result<(), XccyPrdc3fError> {
        let (nd, nf, ns) = grid.dims();
        let sd = model.sigma_dom.value_at(t_mid);
        let sf = model.sigma_for.value_at(t_mid);
        let vd = sd * sd;
        let vf = sf * sf;
        let phi_d = XccyHybrid3fModel::convexity_drift(model.a_dom, &model.sigma_dom, t_mid);
        let phi_f = XccyHybrid3fModel::convexity_drift(model.a_for, &model.sigma_for, t_mid);
        let fwd_mid = model.forward_fx(curves, t_mid)?;

        let mut sig_s = Vec::with_capacity(ns);
        let mut vs = Vec::with_capacity(ns);
        for &yk in &grid.ys {
            let spot = fwd_mid * yk.exp();
            let s_loc = model.local_fx_vol(t_mid, spot, fwd_mid);
            sig_s.push(s_loc);
            vs.push(s_loc * s_loc);
        }

        // Cross-derivative coefficients: rho_ij * sigma_i * sigma_j.
        self.c_df = model.rho_dom_for * sd * sf;
        for k in 0..ns {
            self.c_ds[k] = model.rho_dom_fx * sd * sig_s[k];
            self.c_fs[k] = model.rho_for_fx * sf * sig_s[k];
        }

        // Axis 1 (x_d): drift -a_d x_d, diffusion sigma_d^2, reaction -(x_d + phi_d).
        build_1d_backward_op(
            &grid.xd,
            |i| -model.a_dom * grid.xd[i],
            |_| vd,
            |i| -(T::from_f64(grid.xd[i]) + phi_d),
            false,
            T::zero(),
            theta_h_guard,
            &mut self.op_d,
        );

        // Axis 2 (x_f): drift -a_f x_f - rho_{f,S} sigma_f sigma_S(t, S), diffusion sigma_f^2.
        for k in 0..ns {
            let quanto_shift = -self.c_fs[k];
            build_1d_backward_op(
                &grid.xf,
                |j| -model.a_for * grid.xf[j] + quanto_shift,
                |_| vf,
                |_| T::zero(),
                false,
                T::zero(),
                theta_h_guard,
                &mut self.ops_f[k],
            );
        }

        // Axis 3 (y_S): drift (x_d - x_f + phi_d - phi_f - 0.5*sigma_S^2), diffusion sigma_S^2.
        for i in 0..nd {
            let xd_i = T::from_f64(grid.xd[i]);
            for j in 0..nf {
                let lin_drift = xd_i - T::from_f64(grid.xf[j]) + phi_d - phi_f;
                build_1d_backward_op(
                    &grid.ys,
                    |k| lin_drift - vs[k] * 0.5,
                    |k| vs[k],
                    |_| T::zero(),
                    true,
                    lin_drift,
                    theta_h_guard,
                    &mut self.ops_s[i * nf + j],
                );
            }
        }
        Ok(())
    }
}

/// Reusable scratch buffers for 3D Douglas (Rannacher) / Hundsdorfer-Verwer ADI time steps.
struct AdiWorkspace3D<T: Real> {
    a0: Vec<T>,
    a1: Vec<T>,
    a2: Vec<T>,
    a3: Vec<T>,
    b0: Vec<T>,
    b1: Vec<T>,
    b2: Vec<T>,
    b3: Vec<T>,
    y0: Vec<T>,
    y1: Vec<T>,
    y2: Vec<T>,
    y3: Vec<T>,
    rhs: Vec<T>,
    deriv_d: Vec<T>,
    deriv_f: Vec<T>,
    thomas_c: Vec<T>,
}

impl<T: Real> AdiWorkspace3D<T> {
    fn new(nd: usize, nf: usize, ns: usize) -> Self {
        let n = nd * nf * ns;
        let max_dim = nd.max(nf).max(ns);
        Self {
            a0: vec![T::zero(); n],
            a1: vec![T::zero(); n],
            a2: vec![T::zero(); n],
            a3: vec![T::zero(); n],
            b0: vec![T::zero(); n],
            b1: vec![T::zero(); n],
            b2: vec![T::zero(); n],
            b3: vec![T::zero(); n],
            y0: vec![T::zero(); n],
            y1: vec![T::zero(); n],
            y2: vec![T::zero(); n],
            y3: vec![T::zero(); n],
            rhs: vec![T::zero(); n],
            deriv_d: vec![T::zero(); n],
            deriv_f: vec![T::zero(); n],
            thomas_c: vec![T::zero(); max_dim],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_all(
        grid: &Grid3D,
        ops: &StepOperators3D<T>,
        u: &[T],
        deriv_d: &mut [T],
        deriv_f: &mut [T],
        out_a0: &mut [T],
        out_a1: &mut [T],
        out_a2: &mut [T],
        out_a3: &mut [T],
    ) {
        let (nd, nf, ns) = grid.dims();
        let stride_d = nf * ns;
        let stride_f = ns;

        // Apply A1 along x_d.
        if nd == 1 {
            let d0 = ops.op_d.diag[0];
            for p in 0..u.len() {
                out_a1[p] = d0 * u[p];
            }
        } else {
            for j in 0..nf {
                for k in 0..ns {
                    let base = j * ns + k;
                    out_a1[base] =
                        ops.op_d.diag[0] * u[base] + ops.op_d.upper[0] * u[base + stride_d];
                    for i in 1..nd - 1 {
                        let p = base + i * stride_d;
                        out_a1[p] = ops.op_d.lower[i] * u[p - stride_d]
                            + ops.op_d.diag[i] * u[p]
                            + ops.op_d.upper[i] * u[p + stride_d];
                    }
                    let last = base + (nd - 1) * stride_d;
                    out_a1[last] = ops.op_d.lower[nd - 1] * u[last - stride_d]
                        + ops.op_d.diag[nd - 1] * u[last];
                }
            }
        }

        // Apply A2 along x_f.
        if nf == 1 {
            for i in 0..nd {
                let row = i * stride_d;
                for k in 0..ns {
                    out_a2[row + k] = ops.ops_f[k].diag[0] * u[row + k];
                }
            }
        } else {
            for i in 0..nd {
                let i_base = i * stride_d;
                for (k, op) in ops.ops_f.iter().enumerate() {
                    let p0 = i_base + k;
                    out_a2[p0] = op.diag[0] * u[p0] + op.upper[0] * u[p0 + stride_f];
                    for j in 1..nf - 1 {
                        let p = i_base + j * stride_f + k;
                        out_a2[p] = op.lower[j] * u[p - stride_f]
                            + op.diag[j] * u[p]
                            + op.upper[j] * u[p + stride_f];
                    }
                    let pl = i_base + (nf - 1) * stride_f + k;
                    out_a2[pl] = op.lower[nf - 1] * u[pl - stride_f] + op.diag[nf - 1] * u[pl];
                }
            }
        }

        // Apply A3 along y_S (stride 1).
        for i in 0..nd {
            for j in 0..nf {
                let op = &ops.ops_s[i * nf + j];
                let base = (i * nf + j) * ns;
                if ns == 1 {
                    out_a3[base] = op.diag[0] * u[base];
                } else {
                    out_a3[base] = op.diag[0] * u[base] + op.upper[0] * u[base + 1];
                    for k in 1..ns - 1 {
                        let p = base + k;
                        out_a3[p] =
                            op.lower[k] * u[p - 1] + op.diag[k] * u[p] + op.upper[k] * u[p + 1];
                    }
                    let pl = base + ns - 1;
                    out_a3[pl] = op.lower[ns - 1] * u[pl - 1] + op.diag[ns - 1] * u[pl];
                }
            }
        }

        // Apply A0 (factored 2nd-order central mixed cross-derivatives, zero on outer faces).
        out_a0.fill(T::zero());
        let has_d = nd >= 3;
        let has_f = nf >= 3;
        let has_s = ns >= 3;
        let active_df =
            has_d && has_f && (ops.c_df.val() != 0.0 || ops.c_df.has_nonzero_derivative_lanes());
        let active_ds = has_d
            && has_s
            && ops
                .c_ds
                .iter()
                .any(|c| c.val() != 0.0 || c.has_nonzero_derivative_lanes());
        let active_fs = has_f
            && has_s
            && ops
                .c_fs
                .iter()
                .any(|c| c.val() != 0.0 || c.has_nonzero_derivative_lanes());

        if active_df || active_ds {
            for i in 1..nd - 1 {
                let (wm, w0, wp) = (grid.dd.wm[i], grid.dd.w0[i], grid.dd.wp[i]);
                let i_base = i * stride_d;
                for jk in 0..stride_d {
                    let p = i_base + jk;
                    deriv_d[p] = u[p - stride_d] * wm + u[p] * w0 + u[p + stride_d] * wp;
                }
            }
            if active_df {
                for i in 1..nd - 1 {
                    let i_base = i * stride_d;
                    for j in 1..nf - 1 {
                        let (wm, w0, wp) = (grid.df.wm[j], grid.df.w0[j], grid.df.wp[j]);
                        let ij_base = i_base + j * stride_f;
                        for k in 0..ns {
                            let p = ij_base + k;
                            let d2 = deriv_d[p - stride_f] * wm
                                + deriv_d[p] * w0
                                + deriv_d[p + stride_f] * wp;
                            out_a0[p] += ops.c_df * d2;
                        }
                    }
                }
            }
            if active_ds {
                for i in 1..nd - 1 {
                    let i_base = i * stride_d;
                    for j in 0..nf {
                        let ij_base = i_base + j * stride_f;
                        for k in 1..ns - 1 {
                            let (wm, w0, wp) = (grid.ds.wm[k], grid.ds.w0[k], grid.ds.wp[k]);
                            let p = ij_base + k;
                            let d2 = deriv_d[p - 1] * wm + deriv_d[p] * w0 + deriv_d[p + 1] * wp;
                            out_a0[p] += ops.c_ds[k] * d2;
                        }
                    }
                }
            }
        }
        if active_fs {
            for i in 0..nd {
                let i_base = i * stride_d;
                for j in 1..nf - 1 {
                    let (wm, w0, wp) = (grid.df.wm[j], grid.df.w0[j], grid.df.wp[j]);
                    let ij_base = i_base + j * stride_f;
                    for k in 0..ns {
                        let p = ij_base + k;
                        deriv_f[p] = u[p - stride_f] * wm + u[p] * w0 + u[p + stride_f] * wp;
                    }
                }
            }
            for i in 0..nd {
                let i_base = i * stride_d;
                for j in 1..nf - 1 {
                    let ij_base = i_base + j * stride_f;
                    for k in 1..ns - 1 {
                        let (wm, w0, wp) = (grid.ds.wm[k], grid.ds.w0[k], grid.ds.wp[k]);
                        let p = ij_base + k;
                        let d2 = deriv_f[p - 1] * wm + deriv_f[p] * w0 + deriv_f[p + 1] * wp;
                        out_a0[p] += ops.c_fs[k] * d2;
                    }
                }
            }
        }
    }

    fn sweep_1(
        grid: &Grid3D,
        ops: &StepOperators3D<T>,
        rhs: &[T],
        out: &mut [T],
        s: f64,
        c_scratch: &mut [T],
    ) {
        let (_, nf, ns) = grid.dims();
        let stride_d = nf * ns;
        for j in 0..nf {
            for k in 0..ns {
                ops.op_d
                    .solve_implicit_strided(rhs, out, j * ns + k, stride_d, s, c_scratch);
            }
        }
    }

    fn sweep_2(
        grid: &Grid3D,
        ops: &StepOperators3D<T>,
        rhs: &[T],
        out: &mut [T],
        s: f64,
        c_scratch: &mut [T],
    ) {
        let (nd, nf, ns) = grid.dims();
        let stride_d = nf * ns;
        for i in 0..nd {
            let i_base = i * stride_d;
            for (k, op) in ops.ops_f.iter().enumerate() {
                op.solve_implicit_strided(rhs, out, i_base + k, ns, s, c_scratch);
            }
        }
    }

    fn sweep_3(
        grid: &Grid3D,
        ops: &StepOperators3D<T>,
        rhs: &[T],
        out: &mut [T],
        s: f64,
        c_scratch: &mut [T],
    ) {
        let (nd, nf, ns) = grid.dims();
        for i in 0..nd {
            for j in 0..nf {
                let offset = (i * nf + j) * ns;
                ops.ops_s[i * nf + j].solve_implicit_strided(rhs, out, offset, 1, s, c_scratch);
            }
        }
    }

    /// Advances a 3D state grid `u` in-place by backward time step `h`.
    fn step_in_place(
        &mut self,
        grid: &Grid3D,
        ops: &StepOperators3D<T>,
        u: &mut [T],
        h: f64,
        theta: f64,
        is_rann: bool,
    ) {
        let n = u.len();
        let th_h = if is_rann { h } else { theta * h };

        Self::apply_all(
            grid,
            ops,
            u,
            &mut self.deriv_d,
            &mut self.deriv_f,
            &mut self.a0,
            &mut self.a1,
            &mut self.a2,
            &mut self.a3,
        );
        for p in 0..n {
            self.y0[p] = u[p] + (self.a0[p] + self.a1[p] + self.a2[p] + self.a3[p]) * h;
            self.rhs[p] = self.y0[p] - self.a1[p] * th_h;
        }
        Self::sweep_1(grid, ops, &self.rhs, &mut self.y1, th_h, &mut self.thomas_c);
        for p in 0..n {
            self.rhs[p] = self.y1[p] - self.a2[p] * th_h;
        }
        Self::sweep_2(grid, ops, &self.rhs, &mut self.y2, th_h, &mut self.thomas_c);
        for p in 0..n {
            self.rhs[p] = self.y2[p] - self.a3[p] * th_h;
        }
        if is_rann {
            Self::sweep_3(grid, ops, &self.rhs, u, th_h, &mut self.thomas_c);
            return;
        }
        Self::sweep_3(grid, ops, &self.rhs, &mut self.y3, th_h, &mut self.thomas_c);

        // Hundsdorfer-Verwer corrector stage (mu = 0.5).
        Self::apply_all(
            grid,
            ops,
            &self.y3,
            &mut self.deriv_d,
            &mut self.deriv_f,
            &mut self.b0,
            &mut self.b1,
            &mut self.b2,
            &mut self.b3,
        );
        for p in 0..n {
            let dl = (self.b0[p] - self.a0[p])
                + (self.b1[p] - self.a1[p])
                + (self.b2[p] - self.a2[p])
                + (self.b3[p] - self.a3[p]);
            self.rhs[p] = self.y0[p] + dl * (0.5 * h) - self.b1[p] * th_h;
        }
        Self::sweep_1(grid, ops, &self.rhs, &mut self.y1, th_h, &mut self.thomas_c);
        for p in 0..n {
            self.rhs[p] = self.y1[p] - self.b2[p] * th_h;
        }
        Self::sweep_2(grid, ops, &self.rhs, &mut self.y2, th_h, &mut self.thomas_c);
        for p in 0..n {
            self.rhs[p] = self.y2[p] - self.b3[p] * th_h;
        }
        Self::sweep_3(grid, ops, &self.rhs, u, th_h, &mut self.thomas_c);
    }
}

/// Collects all positive piecewise volatility / local-vol time knots from the 3F model.
fn collect_model_vol_knots<T: Real>(model: &XccyHybrid3fModel<T>) -> Vec<f64> {
    let mut knots = Vec::new();
    knots.extend_from_slice(&model.sigma_dom.times);
    knots.extend_from_slice(&model.sigma_for.times);
    knots.extend_from_slice(&model.sigma_fx.times);
    if let super::FxSkewSpec::LocalVolGrid { ref times, .. } = model.fx_skew {
        knots.extend_from_slice(times);
    }
    knots.retain(|t| t.is_finite() && *t > 0.0);
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    knots
}

/// Builds backward step sub-intervals `(t_lo, t_hi, is_rann)` on `[t_start, t_end]`,
/// partitioning at all interior model volatility knots and applying Rannacher half-steps
/// immediately following `t_end` (going backward).
fn build_backward_substeps(
    t_start: f64,
    t_end: f64,
    ref_period_dt: f64,
    cfg: &Adi3dConfig,
    vol_knots: &[f64],
    budget: &mut usize,
) -> Result<Vec<(f64, f64, bool)>, XccyPrdc3fError> {
    let steps_per_period = cfg.steps_per_period;
    let pts = super::model::sub_knots(&[vol_knots], t_start, t_end);
    let ref_dt = ref_period_dt.max(1e-6);
    let mut substeps = Vec::new();
    let mut rann_remaining = cfg.rannacher_steps;

    // Walk sub-intervals backward from t_end down to t_start.
    for seg in pts.windows(2).rev() {
        let (seg_lo, seg_hi) = (seg[0], seg[1]);
        let seg_dt = seg_hi - seg_lo;
        let n_seg = if pts.len() == 2 && seg_dt <= ref_dt * (1.0 + 1e-9) {
            steps_per_period
        } else {
            ((seg_dt / ref_dt) * steps_per_period as f64)
                .ceil()
                .max(1.0) as usize
        };
        *budget = budget
            .checked_sub(n_seg)
            .and_then(|b| b.checked_sub(n_seg.min(rann_remaining)))
            .ok_or(XccyPrdc3fError::GridLimitExceeded(
                "3D ADI total node-step work exceeds max_total_work",
            ))?;
        let h = seg_dt / (n_seg as f64);
        let mut t_hi = seg_hi;
        for s in 0..n_seg {
            let t_lo = if s + 1 == n_seg {
                seg_lo
            } else {
                seg_hi - (s + 1) as f64 * h
            };
            if t_lo >= t_hi {
                continue;
            }
            if rann_remaining > 0 {
                let t_mid = 0.5 * (t_lo + t_hi);
                if t_mid > t_lo && t_mid < t_hi {
                    substeps.push((t_mid, t_hi, true));
                    substeps.push((t_lo, t_mid, true));
                } else {
                    substeps.push((t_lo, t_hi, true));
                }
                rann_remaining -= 1;
            } else {
                substeps.push((t_lo, t_hi, false));
            }
            t_hi = t_lo;
        }
    }
    Ok(substeps)
}

/// Evaluates origin value, spot delta, and spot gamma from a 3D grid at $(x_d = 0, x_f = 0, y_S = 0)$.
fn extract_origin_greeks<T: Real>(grid: &Grid3D, u: &[T], spot_fx: T) -> (T, T, T) {
    let (_, _, ns) = grid.dims();
    let interp_axis = |nodes: &[f64]| -> (usize, usize, f64) {
        if nodes.len() == 1 {
            return (0, 0, 0.0);
        }
        let p = nodes.partition_point(|&v| v < 0.0);
        if p == 0 {
            (0, 0, 0.0)
        } else if p >= nodes.len() {
            (nodes.len() - 1, nodes.len() - 1, 0.0)
        } else if nodes[p].abs() < 1e-15 {
            (p, p, 0.0)
        } else {
            let i0 = p - 1;
            let w = (0.0 - nodes[i0]) / (nodes[p] - nodes[i0]);
            (i0, p, w)
        }
    };
    let (id0, id1, wd) = interp_axis(&grid.xd);
    let (if0, if1, wf) = interp_axis(&grid.xf);
    let (is0, is1, ws) = interp_axis(&grid.ys);

    let slice_y = |k: usize| -> T {
        let v00 = u[grid.idx(id0, if0, k)];
        let v01 = u[grid.idx(id0, if1, k)];
        let v10 = u[grid.idx(id1, if0, k)];
        let v11 = u[grid.idx(id1, if1, k)];
        let r0 = v00 + (v01 - v00) * wf;
        let r1 = v10 + (v11 - v10) * wf;
        r0 + (r1 - r0) * wd
    };

    let val = {
        let a = slice_y(is0);
        let b = slice_y(is1);
        a + (b - a) * ws
    };
    if ns < 3 {
        return (val, T::zero(), T::zero());
    }
    let stencil_at_zero = |ic: usize| -> (T, T) {
        let hm = grid.ys[ic] - grid.ys[ic - 1];
        let hp = grid.ys[ic + 1] - grid.ys[ic];
        let hs = hm + hp;
        let um = slice_y(ic - 1);
        let u0 = slice_y(ic);
        let up = slice_y(ic + 1);
        let du_ic = um * (-hp / (hm * hs)) + u0 * ((hp - hm) / (hm * hp)) + up * (hm / (hp * hs));
        let d2u = um * (2.0 / (hm * hs)) - u0 * (2.0 / (hm * hp)) + up * (2.0 / (hp * hs));
        // Taylor-shift first derivative from grid.ys[ic] to exact origin y = 0.0.
        let du_0 = du_ic - d2u * grid.ys[ic];
        (du_0, d2u)
    };
    let (du_dy, d2u_dy2) = if is0 == is1 {
        stencil_at_zero(is0.clamp(1, ns - 2))
    } else {
        let c0 = is0.clamp(1, ns - 2);
        let c1 = is1.clamp(1, ns - 2);
        let (d0, g0) = stencil_at_zero(c0);
        let (d1, g1) = stencil_at_zero(c1);
        (d0 * (1.0 - ws) + d1 * ws, g0 * (1.0 - ws) + g1 * ws)
    };
    let delta = du_dy / spot_fx;
    let gamma = (d2u_dy2 - du_dy) / (spot_fx * spot_fx);
    (val, delta, gamma)
}

// =============================================================================
// Sub-Cell Breakpoint Integration for PRDC Coupons, FX-KO, and TARN
// =============================================================================

/// No spatial averaging at zero volatility. Between triggers each discounted
/// cashflow is affine in spot with the contracted reference FX held fixed.
fn deterministic_prdc<T: Real>(
    model: &XccyHybrid3fModel<T>,
    curves: &XccyMarketCurves<'_, T>,
    spec: &CallableTarnPrdcSpec<T>,
    funding_offset: T,
) -> Result<Adi3dReport<T>, XccyPrdc3fError> {
    type Jet1<T> = ql_ad::Jet1<T>;
    let c = Jet1::constant;
    let reference = c(spec.effective_reference_fx(model.spot_fx));
    let mut path = PrdcPath::new(spec, c);
    let mut events = Vec::with_capacity(spec.periods.len());
    for (k, p) in spec.periods.iter().enumerate() {
        let f = model.forward_fx(curves, p.payment_time)?;
        let spot = Jet1 {
            v: f,
            dv: f / model.spot_fx,
        };
        let (coupon, redeem) = path.observe(spec, k, spot, reference, c);
        let df_n = curves.domestic_df(p.payment_time)? * spec.notional;
        let mut cash = coupon - c(spec.funding_spread() * p.accrual_factor);
        if redeem {
            cash += c(T::from_f64(spec.principal_redemption_fraction()));
        }
        events.push((
            cash * c(df_n),
            p.call_price.filter(|_| !redeem).map(|px| c(px * df_n)),
        ));
        if redeem {
            break;
        }
    }
    let mut pv = Jet1::zero();
    for (cash, call) in events.into_iter().rev() {
        if let Some(px) = call {
            pv = pv.min_val(px);
        }
        pv += cash;
    }
    pv -= c(funding_offset);
    if !pv.all_lanes_finite() {
        return Err(XccyPrdc3fError::NonFiniteOutput);
    }
    Ok(Adi3dReport {
        npv: pv.v,
        spot_delta: pv.dv,
        spot_gamma: T::zero(),
        grid_dims: [1; 3],
        time_steps: 0,
    })
}

/// Exact 2-point Gauss-Legendre sub-cell quadrature over `[y_l, y_r]` split at exact
/// analytical breakpoints (floor, cap, FX-KO, TARN trigger) for smooth AD and 2nd-order convergence.
#[allow(clippy::too_many_arguments)]
fn eval_prdc_cell_update<T: Real>(
    y_l: f64,
    y_r: f64,
    y_pt: f64,
    period: &PrdcCouponPeriod<T>,
    spec: &CallableTarnPrdcSpec<T>,
    spot_fx_0: T,
    fwd_p: T,
    pd_p: T,
    has_continuation: bool,
    tarn_state: Option<(usize, usize, f64, T, TargetRedemptionStyle)>,
    cont_at_u: impl Fn(T) -> T,
) -> T {
    let par_frac = spec.principal_redemption_fraction();
    let par_u = pd_p * spec.notional * par_frac;
    let spread_u = pd_p * spec.notional * (spec.funding_spread() * period.accrual_factor);
    let notional_pd = pd_p * spec.notional;

    let eval_point = |y: T, y_c: f64| -> T {
        let spot = fwd_p * y.exp();
        let spot_c = fwd_p.val() * y_c.exp();
        let hit_ko = period
            .fx_knockout_barrier
            .is_some_and(|b| spot_c >= b.val());
        if hit_ko && spec.knockout_timing == PrdcKnockoutTiming::PreCoupon {
            return par_u - spread_u;
        }
        let cpn = period.coupon(spot, spot_fx_0, std::convert::identity);
        if let Some((m, n_a, u_m, c_target, style)) = tarn_state {
            let room = c_target * (1.0 - u_m);
            let triggered = if m + 1 == n_a {
                // Limiting R -> 0+ slice: triggers whenever positive coupon is paid.
                cpn.val() > 0.
            } else {
                cpn.val() >= room.val()
            };
            if triggered {
                let final_cpn = final_coupon(style, cpn, room);
                return notional_pd * final_cpn - spread_u + par_u;
            }
            if hit_ko && spec.knockout_timing == PrdcKnockoutTiming::PostCoupon {
                return notional_pd * cpn - spread_u + par_u;
            }
            if !has_continuation {
                return notional_pd * cpn - spread_u + par_u;
            }
            let u_next = (T::from_f64(u_m) + cpn / c_target)
                .max_val(T::zero())
                .min_val(T::one());
            return notional_pd * cpn - spread_u + cont_at_u(u_next);
        }
        // Non-TARN PRDC.
        if hit_ko && spec.knockout_timing == PrdcKnockoutTiming::PostCoupon {
            return notional_pd * cpn - spread_u + par_u;
        }
        if !has_continuation {
            return notional_pd * cpn - spread_u + par_u;
        }
        notional_pd * cpn - spread_u + cont_at_u(T::zero())
    };

    if y_r <= y_l + 1e-15 {
        return eval_point(T::from_f64(y_pt), y_pt);
    }

    // Collect exact analytical breakpoints inside (y_l, y_r) in <T: Real> so AD tracks moving strikes/barriers.
    let mut pts = [T::zero(); 8];
    let mut n_pts = 1usize;
    pts[0] = T::from_f64(y_l);
    let mut push_spot_bp = |s_bp: T| {
        if s_bp.val() > 0.0 && n_pts < 7 {
            let y_bp = (s_bp / fwd_p).ln();
            if y_bp.val() > y_l + 1e-14 && y_bp.val() < y_r - 1e-14 {
                pts[n_pts] = y_bp;
                n_pts += 1;
            }
        }
    };
    if period.foreign_gearing.val() > 0. {
        let s_flr =
            spot_fx_0 * ((period.domestic_gearing + period.coupon_floor) / period.foreign_gearing);
        let s_cap =
            spot_fx_0 * ((period.domestic_gearing + period.coupon_cap) / period.foreign_gearing);
        push_spot_bp(s_flr);
        push_spot_bp(s_cap);
        if let Some((_, _, u_m, c_target, _)) = tarn_state {
            let rate_trig = (c_target * (1.0 - u_m)) / period.accrual_factor;
            if rate_trig.val() >= period.coupon_floor.val()
                && rate_trig.val() <= period.coupon_cap.val()
            {
                let s_tarn =
                    spot_fx_0 * ((period.domestic_gearing + rate_trig) / period.foreign_gearing);
                push_spot_bp(s_tarn);
            }
        }
    }
    if let Some(ko) = period.fx_knockout_barrier {
        push_spot_bp(ko);
    }
    pts[n_pts] = T::from_f64(y_r);
    n_pts += 1;

    // Insertion sort breakpoints by primal value.
    for i in 1..n_pts {
        let key = pts[i];
        let mut q = i;
        while q > 0 && pts[q - 1].val() > key.val() {
            pts[q] = pts[q - 1];
            q -= 1;
        }
        pts[q] = key;
    }

    const GL_HALF_OFF: f64 = 0.288_675_134_594_812_9; // 1 / (2 * sqrt(3))
    let inv_w = 1.0 / (y_r - y_l);
    let mut acc = T::zero();
    for q in 0..n_pts - 1 {
        let (a_y, b_y) = (pts[q], pts[q + 1]);
        let sub_w = b_y - a_y;
        if sub_w.val() <= 1e-15 * (y_r - y_l) {
            continue;
        }
        let frac = sub_w * inv_w;
        let mid = (a_y + b_y) * 0.5;
        let off = sub_w * GL_HALF_OFF;
        let y_c = mid.val();
        let v_lo = eval_point(mid - off, y_c);
        let v_hi = eval_point(mid + off, y_c);
        acc += (v_lo + v_hi) * (frac * 0.5);
    }
    acc
}

// =============================================================================
// Public Checked 3D HV-ADI Pricer: Callable / FX-KO / TARN PRDC
// =============================================================================

/// Prices an Issuer-Callable, FX-KO & TARN-Capped PRDC note or swap under the 3-factor
/// cross-currency hybrid model using the 3D `(x_d, x_f, y_S)` Hundsdorfer-Verwer ADI PDE solver.
pub fn try_price_callable_tarn_prdc_adi_3d<T: Real>(
    model: &XccyHybrid3fModel<T>,
    curves: &XccyMarketCurves<'_, T>,
    spec: &CallableTarnPrdcSpec<T>,
    cfg: &Adi3dConfig,
) -> Result<Adi3dReport<T>, XccyPrdc3fError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        cfg.validate()?;

        let cap_t = spec.periods.last().unwrap().payment_time;
        // Pre-validate curves at t=0 and all period payment times.
        curves.domestic_df(0.0)?;
        curves.foreign_csa_df(0.0)?;
        for p in &spec.periods {
            curves.domestic_df(p.payment_time)?;
            curves.foreign_csa_df(p.payment_time)?;
        }

        // Immediate TARN knock-out if already accumulated >= target_cap.
        let funding_offset = spec.funding_initial_offset_with_curves(curves)?;
        if let Some(npv) = spec.immediate_tarn_ko_npv(funding_offset)? {
            return Ok(Adi3dReport {
                npv,
                spot_delta: T::zero(),
                spot_gamma: T::zero(),
                grid_dims: [1, 1, 1],
                time_steps: 0,
            });
        }

        let n_a = if spec.tarn.is_some() { cfg.n_tarn } else { 1 };
        let (spatial, mut budget) = grid_budget(model, n_a, cfg)?;

        let vol_knots = collect_model_vol_knots(model);
        let n_periods = spec.periods.len();
        let mut period_substeps: Vec<Vec<(f64, f64, bool)>> = Vec::with_capacity(n_periods);
        let mut check_times = Vec::with_capacity(n_periods * 4);
        for p_idx in 0..n_periods {
            let t_pay = spec.periods[p_idx].payment_time;
            let t_prev = if p_idx == 0 {
                0.0
            } else {
                spec.periods[p_idx - 1].payment_time
            };
            let ref_dt = (t_pay - t_prev).max(1e-6);
            let subs =
                build_backward_substeps(t_prev, t_pay, ref_dt, cfg, &vol_knots, &mut budget)?;
            check_times.push(t_pay);
            for &(t_lo, t_hi, _) in &subs {
                check_times.push(0.5 * (t_lo + t_hi));
            }
            period_substeps.push(subs);
        }
        model.validate_skew_on_times(curves, &check_times)?;

        if model.sigma_dom.is_identically_zero()
            && model.sigma_for.is_identically_zero()
            && model.sigma_fx.is_identically_zero()
        {
            return deterministic_prdc(model, curves, spec, funding_offset);
        }
        let grid = Grid3D::build(model, cap_t, cfg)?;
        let (nd, nf, ns) = grid.dims();
        let mut slices: Vec<Vec<T>> = (0..n_a).map(|_| vec![T::zero(); spatial]).collect();
        let mut slices_next: Vec<Vec<T>> = (0..n_a).map(|_| vec![T::zero(); spatial]).collect();
        let mut ops = StepOperators3D::new(nd, nf, ns);
        let mut ws = AdiWorkspace3D::new(nd, nf, ns);
        let mut total_steps = 0usize;

        let u_grid_a: Vec<f64> = if n_a > 1 {
            (0..n_a).map(|m| m as f64 / (n_a - 1) as f64).collect()
        } else {
            vec![0.0]
        };

        for p_idx in (0..n_periods).rev() {
            let period = &spec.periods[p_idx];
            let t_pay = period.payment_time;
            let fwd_p = model.forward_fx(curves, t_pay)?;
            let pd_p = curves.domestic_df(t_pay)?;
            let has_cont = p_idx + 1 < n_periods;

            // Apply issuer Bermudan call on continuation slices before paying coupon p_idx.
            if has_cont && let Some(call_px) = period.call_price {
                let call_u = pd_p * spec.notional * call_px;
                for slice in &mut slices {
                    for val in slice.iter_mut() {
                        *val = val.min_val(call_u);
                    }
                }
            }

            // Apply coupon, FX-KO, and TARN jump across all slices at t_pay.
            for m in 0..n_a {
                let tarn_state = spec
                    .tarn
                    .map(|t| (m, n_a, u_grid_a[m], t.target_cap, t.redemption_style));
                for i in 0..nd {
                    for j in 0..nf {
                        for k in 0..ns {
                            let idx = grid.idx(i, j, k);
                            let (y_l, y_r) = grid.ys_cells[k];
                            let y_pt = grid.ys[k];
                            let v_new = eval_prdc_cell_update(
                                y_l,
                                y_r,
                                y_pt,
                                period,
                                spec,
                                spec.effective_reference_fx(model.spot_fx),
                                fwd_p,
                                pd_p,
                                has_cont,
                                tarn_state,
                                |u_next| {
                                    if n_a == 1 {
                                        slices[0][idx]
                                    } else {
                                        let pos = u_next * ((n_a - 1) as f64);
                                        let pv = pos.val();
                                        if pv <= 0.0 {
                                            slices[0][idx]
                                        } else if pv >= (n_a - 1) as f64 {
                                            slices[n_a - 1][idx]
                                        } else {
                                            let m0 = (pv.floor() as usize).min(n_a - 2);
                                            let w = pos - (m0 as f64);
                                            slices[m0][idx]
                                                + (slices[m0 + 1][idx] - slices[m0][idx]) * w
                                        }
                                    }
                                },
                            );
                            slices_next[m][idx] = v_new;
                        }
                    }
                }
            }
            std::mem::swap(&mut slices, &mut slices_next);

            // Step backward from t_pay to previous payment date (or 0.0), respecting all vol knots.
            for &(t_lo, t_hi, is_rann) in &period_substeps[p_idx] {
                let h = t_hi - t_lo;
                let t_mid = (0.5 * (t_lo + t_hi)).max(t_lo.next_up());
                let th_h = if is_rann { h } else { cfg.theta * h };
                ops.assemble(&grid, model, curves, t_mid, th_h)?;
                for slice in &mut slices {
                    ws.step_in_place(&grid, &ops, slice, h, cfg.theta, is_rann);
                }
                total_steps += 1;
            }
        }

        // Interpolate final t=0 value at initial_accumulated / target_cap if TARN is active.
        let (raw_npv, spot_delta, spot_gamma) = if let Some(tarn) = spec.tarn {
            let u0 = (tarn.initial_accumulated / tarn.target_cap)
                .max_val(T::zero())
                .min_val(T::one());
            let pos = u0 * ((n_a - 1) as f64);
            let pv = pos.val();
            if pv <= 0.0 {
                extract_origin_greeks(&grid, &slices[0], model.spot_fx)
            } else if pv >= (n_a - 1) as f64 {
                extract_origin_greeks(&grid, &slices[n_a - 1], model.spot_fx)
            } else {
                let m0 = (pv.floor() as usize).min(n_a - 2);
                let w = pos - (m0 as f64);
                let (v0, d0, g0) = extract_origin_greeks(&grid, &slices[m0], model.spot_fx);
                let (v1, d1, g1) = extract_origin_greeks(&grid, &slices[m0 + 1], model.spot_fx);
                (v0 + (v1 - v0) * w, d0 + (d1 - d0) * w, g0 + (g1 - g0) * w)
            }
        } else {
            extract_origin_greeks(&grid, &slices[0], model.spot_fx)
        };

        let npv = raw_npv - funding_offset;
        if ![npv, spot_delta, spot_gamma]
            .iter()
            .all(|x| x.all_lanes_finite())
        {
            return Err(XccyPrdc3fError::NonFiniteOutput);
        }
        Ok(Adi3dReport {
            npv,
            spot_delta,
            spot_gamma,
            grid_dims: [nd, nf, ns],
            time_steps: total_steps,
        })
    })
}

// =============================================================================
// Public Checked 3D HV-ADI Pricer: Constant-Notional & MtM XCCY Bermudan Swaption
// =============================================================================

/// Prices a Constant-Notional or MtM FX-Resetting Cross-Currency Bermudan Swaption
/// under the 3-factor cross-currency hybrid model using the 3D `(x_d, x_f, y_S)` HV-ADI PDE solver.
///
/// For `Constant` notionals, the underlying swap exercise value is evaluated analytically on the
/// 3D grid at each exercise date. For `MtmForeignReset` / `MtmDomesticReset`, the constant-notional
/// leg is evaluated analytically while the FX-resetting leg is simultaneously propagated backward on
/// a companion 3D grid `u_mtm` sharing the exact same HV-ADI operators, capturing exact 3F quanto
/// convexity and arbitrary FX skew.
pub fn try_price_xccy_bermudan_swaption_adi_3d<T: Real>(
    model: &XccyHybrid3fModel<T>,
    curves: &XccyMarketCurves<'_, T>,
    spec: &XccyBermudanSwaptionSpec<T>,
    cfg: &Adi3dConfig,
) -> Result<Adi3dReport<T>, XccyPrdc3fError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;
        cfg.validate()?;

        let pre = PrecomputedSwapCurve::build(spec, model, curves)?;
        let is_mtm = !matches!(spec.notional, XccyNotionalSpec::Constant { .. });
        // Anchor spatial domain to the underlying swap's final period start so a Bermudan
        // swaption and every embedded European sub-option share the exact same 3D mesh.
        let pde_horizon = spec.last_period_start_time().max(1e-6);
        let n_grids = if is_mtm { 2 } else { 1 };
        let (spatial, mut budget) = grid_budget(model, n_grids, cfg)?;
        let vol_knots = collect_model_vol_knots(model);

        // Build lookup table for exercise dates.
        let m_periods = spec.periods.len();
        let mut is_exercise = vec![false; m_periods];
        for &idx in &spec.exercise_period_indices {
            is_exercise[idx] = true;
        }
        let dir_sign = spec.direction.sign();

        let mut event_indices: Vec<usize> = if is_mtm {
            (0..m_periods).collect()
        } else {
            spec.exercise_period_indices.clone()
        };
        event_indices.sort_unstable();
        event_indices.dedup();

        // Reference typical period duration so long forward-start [0, t_first] intervals
        // refine proportionally rather than coarsening to a single macro period.
        let ref_period_dt = spec
            .periods
            .iter()
            .map(|p| p.end_time - p.start_time)
            .fold(f64::INFINITY, f64::min)
            .clamp(0.05, 1.0);

        // Precompute exact backward substep lists across all macro intervals and verify work cap.
        let mut interval_substeps: Vec<Vec<(f64, f64, bool)>> =
            Vec::with_capacity(event_indices.len());
        let mut check_times = Vec::new();
        for w in event_indices.windows(2) {
            let t_lo_ev = spec.periods[w[0]].start_time;
            let t_hi_ev = spec.periods[w[1]].start_time;
            let subs = build_backward_substeps(
                t_lo_ev,
                t_hi_ev,
                (t_hi_ev - t_lo_ev).min(ref_period_dt).max(1e-6),
                cfg,
                &vol_knots,
                &mut budget,
            )?;
            for &(a, b, _) in &subs {
                check_times.push(0.5 * (a + b));
            }
            interval_substeps.push(subs);
        }
        let t_first_ev = spec.periods[event_indices[0]].start_time;
        let pre_first_substeps = if t_first_ev > 0. {
            let subs = build_backward_substeps(
                0.0,
                t_first_ev,
                ref_period_dt,
                cfg,
                &vol_knots,
                &mut budget,
            )?;
            for &(a, b, _) in &subs {
                check_times.push(0.5 * (a + b));
            }
            subs
        } else {
            Vec::new()
        };
        for p in &spec.periods {
            check_times.push(p.start_time);
            check_times.push(p.end_time);
        }
        model.validate_skew_on_times(curves, &check_times)?;

        let grid = Grid3D::build(model, pde_horizon, cfg)?;
        let (nd, nf, ns) = grid.dims();
        let mut u_opt = vec![T::zero(); spatial];
        let mut u_mtm = if is_mtm {
            vec![T::zero(); spatial]
        } else {
            Vec::new()
        };
        let mut ops = StepOperators3D::new(nd, nf, ns);
        let mut ws = AdiWorkspace3D::new(nd, nf, ns);
        let mut total_steps = 0usize;

        let mut opt_active = false;

        for (ev_pos, &k) in event_indices.iter().enumerate().rev() {
            let t_k = spec.periods[k].start_time;

            // Step backward from next event time to t_k using precomputed vol-knot-aligned substeps.
            if ev_pos < interval_substeps.len() {
                for &(t_lo, t_hi, is_rann) in &interval_substeps[ev_pos] {
                    let h = t_hi - t_lo;
                    let t_mid = (0.5 * (t_lo + t_hi)).max(t_lo.next_up());
                    let th_h = if is_rann { h } else { cfg.theta * h };
                    ops.assemble(&grid, model, curves, t_mid, th_h)?;
                    if opt_active {
                        ws.step_in_place(&grid, &ops, &mut u_opt, h, cfg.theta, is_rann);
                    }
                    if is_mtm {
                        ws.step_in_place(&grid, &ops, &mut u_mtm, h, cfg.theta, is_rann);
                    }
                    total_steps += 1;
                }
            }
            let _ = t_k;

            let pd_k = pre.pd0[k];
            let fwd_k = model.spot_fx * pre.pf_csa0[k] / pd_k;

            // Accumulate interior MtM period-k cashflow onto u_mtm at t_k.
            if is_mtm {
                match spec.notional {
                    XccyNotionalSpec::MtmForeignReset { domestic_notional } => {
                        for (j, &xf_v) in grid.xf.iter().enumerate() {
                            let xf_j = T::from_f64(xf_v);
                            let cf_u = pd_k
                                * mtm_foreign_reset_period_pv_at(
                                    spec,
                                    model,
                                    &pre,
                                    k,
                                    domestic_notional,
                                    xf_j,
                                );
                            for i in 0..nd {
                                let base = (i * nf + j) * ns;
                                for k_s in 0..ns {
                                    u_mtm[base + k_s] += cf_u;
                                }
                            }
                        }
                    }
                    XccyNotionalSpec::MtmDomesticReset { foreign_notional } => {
                        for i in 0..nd {
                            let xd_i = T::from_f64(grid.xd[i]);
                            for k_s in 0..ns {
                                let spot = fwd_k * grid.ys[k_s].exp();
                                let cf_u = pd_k
                                    * mtm_domestic_reset_period_pv_at(
                                        spec,
                                        model,
                                        &pre,
                                        k,
                                        foreign_notional,
                                        xd_i,
                                        spot,
                                    );
                                for j in 0..nf {
                                    let idx = grid.idx(i, j, k_s);
                                    u_mtm[idx] += cf_u;
                                }
                            }
                        }
                    }
                    XccyNotionalSpec::Constant { .. } => {}
                }
            }

            // Apply Bermudan exercise condition at t_k.
            if is_exercise[k] {
                for i in 0..nd {
                    let xd_i = T::from_f64(grid.xd[i]);
                    for j in 0..nf {
                        let xf_j = T::from_f64(grid.xf[j]);
                        for k_s in 0..ns {
                            let idx = grid.idx(i, j, k_s);
                            let spot = fwd_k * grid.ys[k_s].exp();
                            let swap_u = match spec.notional {
                                XccyNotionalSpec::Constant { .. } => {
                                    pd_k * constant_xccy_swap_pv_at(
                                        spec, model, &pre, k, xd_i, xf_j, spot,
                                    )
                                }
                                XccyNotionalSpec::MtmForeignReset { domestic_notional } => {
                                    let v_dom_u = pd_k
                                        * constant_domestic_leg_pv_at(
                                            spec,
                                            model,
                                            &pre,
                                            k,
                                            domestic_notional,
                                            xd_i,
                                        );
                                    let adj_for_u =
                                        pd_k * mtm_foreign_reset_entry_adj(spec, domestic_notional);
                                    v_dom_u - (u_mtm[idx] + adj_for_u)
                                }
                                XccyNotionalSpec::MtmDomesticReset { foreign_notional } => {
                                    let v_for_u = pd_k
                                        * constant_foreign_leg_pv_at(
                                            spec,
                                            model,
                                            &pre,
                                            k,
                                            foreign_notional,
                                            xf_j,
                                            spot,
                                        );
                                    let adj_dom_u = pd_k
                                        * mtm_domestic_reset_entry_adj(
                                            spec,
                                            foreign_notional,
                                            spot,
                                        );
                                    (u_mtm[idx] + adj_dom_u) - v_for_u
                                }
                            };
                            let ex_u = swap_u * dir_sign;
                            u_opt[idx] = if opt_active {
                                u_opt[idx].max_val(ex_u)
                            } else {
                                ex_u.max_val(T::zero())
                            };
                        }
                    }
                }
                opt_active = true;
            }
        }

        // Propagate from the earliest event time down to t = 0.0.
        for &(t_lo, t_hi, is_rann) in &pre_first_substeps {
            let h = t_hi - t_lo;
            let t_mid = (0.5 * (t_lo + t_hi)).max(t_lo.next_up());
            let th_h = if is_rann { h } else { cfg.theta * h };
            ops.assemble(&grid, model, curves, t_mid, th_h)?;
            ws.step_in_place(&grid, &ops, &mut u_opt, h, cfg.theta, is_rann);
            total_steps += 1;
        }

        let (npv, spot_delta, spot_gamma) = extract_origin_greeks(&grid, &u_opt, model.spot_fx);
        if ![npv, spot_delta, spot_gamma]
            .iter()
            .all(|x| x.all_lanes_finite())
        {
            return Err(XccyPrdc3fError::NonFiniteOutput);
        }
        Ok(Adi3dReport {
            npv,
            spot_delta,
            spot_gamma,
            grid_dims: [nd, nf, ns],
            time_steps: total_steps,
        })
    })
}
