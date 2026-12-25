//! Generic `<T: Real>` 2D ADI Fokker-Planck FX Heston-SLV calibration, Dupire
//! FX delta-smile adapters, sticky-delta diagnostics, and 3D `(x, v, A)` FX TARF
//! ADI/PDE engine with companion Heston-SLV Quadratic-Exponential Monte Carlo.

use crate::{
    DatedFxDeltaSurface, FxSmileQuote, FxVannaVolgaSmile, TargetRedemptionStyle,
    garman_kohlhagen_price, garman_kohlhagen_spot_delta, garman_kohlhagen_vega,
};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::ou_moments::decay_ratio;
use ql_mc::PhiloxRng;
use ql_mc::ql_pde::{RiskNeutralDensity, SinhGrid1D, SquareRootCirRnd};
use thiserror::Error;

/// Hundsdorfer-Verwer ADI splitting parameter $\theta = 1 - \frac{\sqrt{2}}{2}$.
const HV_THETA: f64 = 1.0 - 0.5 * std::f64::consts::SQRT_2;

/// Error type for FX Heston-SLV Fokker-Planck calibration, vanilla pricing, and 3D TARF ADI.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum FxSlvAdiError {
    #[error("invalid FX SLV/TARF input: {0}")]
    InvalidInput(&'static str),
    #[error("FX SLV calibration failed: {0}")]
    CalibrationFailed(&'static str),
    #[error("non-finite FX SLV/TARF output")]
    NonFiniteOutput,
}

// =============================================================================
// Generic <T: Real> 1D Tridiagonal, Finite-Volume, 2D HV ADI, and PCHIP Tools
// =============================================================================

/// Checked allocation guard rejecting overflowing or unrepresentable grid sizes before allocation.
pub(crate) fn checked_grid_cells<T>(dims: &[usize]) -> Result<usize, FxSlvAdiError> {
    let mut total = 1usize;
    for &d in dims {
        total = total.checked_mul(d).ok_or(FxSlvAdiError::InvalidInput(
            "FX SLV/TARF grid dimensions overflow",
        ))?;
    }
    std::alloc::Layout::array::<T>(total)
        .map_err(|_| FxSlvAdiError::InvalidInput("FX SLV/TARF grid dimensions exceed layout"))?;
    Ok(total)
}

#[derive(Clone, Debug)]
pub(crate) struct TridiagOp1D<T: Real> {
    pub(crate) lower: Vec<T>,
    pub(crate) diag: Vec<T>,
    pub(crate) upper: Vec<T>,
}

impl<T: Real> TridiagOp1D<T> {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            lower: vec![T::zero(); n],
            diag: vec![T::zero(); n],
            upper: vec![T::zero(); n],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.lower.fill(T::zero());
        self.diag.fill(T::zero());
        self.upper.fill(T::zero());
    }

    pub(crate) fn apply_into(&self, u: &[T], out: &mut [T]) {
        let n = self.diag.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            out[0] = self.diag[0] * u[0];
            return;
        }
        out[0] = self.diag[0] * u[0] + self.upper[0] * u[1];
        for i in 1..n - 1 {
            out[i] = self.lower[i] * u[i - 1] + self.diag[i] * u[i] + self.upper[i] * u[i + 1];
        }
        out[n - 1] = self.lower[n - 1] * u[n - 2] + self.diag[n - 1] * u[n - 1];
    }

    /// Solve $(I - s A) x = \text{rhs}$ via Thomas elimination.
    pub(crate) fn solve_implicit(&self, rhs: &[T], s: f64, out: &mut [T], c_scratch: &mut [T]) {
        let n = self.diag.len();
        if n == 0 {
            return;
        }
        let d0 = T::one() - self.diag[0] * s;
        c_scratch[0] = if n > 1 {
            (-self.upper[0] * s) / d0
        } else {
            T::zero()
        };
        out[0] = rhs[0] / d0;
        for i in 1..n {
            let a_i = -self.lower[i] * s;
            let b_i = T::one() - self.diag[i] * s;
            let c_i = if i + 1 < n {
                -self.upper[i] * s
            } else {
                T::zero()
            };
            let den = b_i - a_i * c_scratch[i - 1];
            c_scratch[i] = c_i / den;
            out[i] = (rhs[i] - a_i * out[i - 1]) / den;
        }
        for i in (0..n.saturating_sub(1)).rev() {
            out[i] -= c_scratch[i] * out[i + 1];
        }
    }
}

pub(crate) trait AdiOps2D<T: Real> {
    fn apply(&mut self, is_corr: bool, u: &[T], a0: &mut [T], a1: &mut [T], a2: &mut [T]);
    fn sweep_1(&mut self, rhs: &[T], out: &mut [T], s: f64);
    fn sweep_2(&mut self, rhs: &[T], out: &mut [T], s: f64);
}

/// Reusable scratch buffers for 2D Douglas (Rannacher) / Hundsdorfer-Verwer ADI steps.
pub(crate) struct AdiWorkspace2D<T: Real> {
    a0: Vec<T>,
    a1: Vec<T>,
    a2: Vec<T>,
    a0_y2: Vec<T>,
    a1_y2: Vec<T>,
    a2_y2: Vec<T>,
    y0: Vec<T>,
    tmp: Vec<T>,
    y1: Vec<T>,
    y2: Vec<T>,
}

impl<T: Real> AdiWorkspace2D<T> {
    pub(crate) fn new(n2: usize) -> Self {
        Self {
            a0: vec![T::zero(); n2],
            a1: vec![T::zero(); n2],
            a2: vec![T::zero(); n2],
            a0_y2: vec![T::zero(); n2],
            a1_y2: vec![T::zero(); n2],
            a2_y2: vec![T::zero(); n2],
            y0: vec![T::zero(); n2],
            tmp: vec![T::zero(); n2],
            y1: vec![T::zero(); n2],
            y2: vec![T::zero(); n2],
        }
    }

    fn predictor(&mut self, u: &[T], h: f64, th_h: f64, ops: &mut impl AdiOps2D<T>) {
        ops.apply(false, u, &mut self.a0, &mut self.a1, &mut self.a2);
        for k in 0..u.len() {
            self.y0[k] = u[k] + (self.a0[k] + self.a1[k] + self.a2[k]) * h;
            self.tmp[k] = self.y0[k] - self.a1[k] * th_h;
        }
        ops.sweep_1(&self.tmp, &mut self.y1, th_h);
        for k in 0..u.len() {
            self.tmp[k] = self.y1[k] - self.a2[k] * th_h;
        }
        ops.sweep_2(&self.tmp, &mut self.y2, th_h);
    }

    fn corrector(
        &mut self,
        u_out: &mut [T],
        h: f64,
        th_h: f64,
        is_rann: bool,
        ops: &mut impl AdiOps2D<T>,
    ) {
        if is_rann {
            u_out.copy_from_slice(&self.y2);
            return;
        }
        ops.apply(
            true,
            &self.y2,
            &mut self.a0_y2,
            &mut self.a1_y2,
            &mut self.a2_y2,
        );
        for k in 0..u_out.len() {
            let dl = (self.a0_y2[k] - self.a0[k])
                + (self.a1_y2[k] - self.a1[k])
                + (self.a2_y2[k] - self.a2[k]);
            self.tmp[k] = self.y0[k] + dl * (0.5 * h) - self.a1_y2[k] * th_h;
        }
        ops.sweep_1(&self.tmp, &mut self.y1, th_h);
        for k in 0..u_out.len() {
            self.tmp[k] = self.y1[k] - self.a2_y2[k] * th_h;
        }
        ops.sweep_2(&self.tmp, u_out, th_h);
    }

    pub(crate) fn step_into_with_theta(
        &mut self,
        u_in: &[T],
        u_out: &mut [T],
        h: f64,
        theta: f64,
        is_rann: bool,
        ops: &mut impl AdiOps2D<T>,
    ) {
        let th_h = if is_rann { h } else { theta * h };
        self.predictor(u_in, h, th_h, ops);
        self.corrector(u_out, h, th_h, is_rann, ops);
    }

    pub(crate) fn step_in_place_with_theta(
        &mut self,
        u: &mut [T],
        h: f64,
        theta: f64,
        is_rann: bool,
        ops: &mut impl AdiOps2D<T>,
    ) {
        let th_h = if is_rann { h } else { theta * h };
        self.predictor(u, h, th_h, ops);
        self.corrector(u, h, th_h, is_rann, ops);
    }

    fn step_into(
        &mut self,
        u_in: &[T],
        u_out: &mut [T],
        h: f64,
        is_rann: bool,
        ops: &mut impl AdiOps2D<T>,
    ) {
        self.step_into_with_theta(u_in, u_out, h, HV_THETA, is_rann, ops);
    }

    fn step_in_place(&mut self, u: &mut [T], h: f64, is_rann: bool, ops: &mut impl AdiOps2D<T>) {
        self.step_in_place_with_theta(u, h, HV_THETA, is_rann, ops);
    }
}

/// Smooth `<T: Real>` Scharfetter-Gummel Bernoulli flux coefficient $v B(2 h \mu / v)$
/// where $B(z) = z / (e^z - 1)$, handling both $z \to 0$ and $v \to 0^+$.
#[inline]
fn v_bernoulli_peclet<T: Real>(v: T, two_h_mu: T) -> T {
    let v_pos = if v.val() > 0.0 { v } else { T::zero() };
    if v_pos.val() <= 1e-18 * two_h_mu.val().abs().max(1.0) {
        return if two_h_mu.val() < 0.0 {
            -two_h_mu
        } else {
            T::zero()
        };
    }
    let z = two_h_mu / v_pos;
    let zv = z.val();
    if zv.abs() < 1e-3 {
        let z2 = z * z;
        let z4 = z2 * z2;
        v_pos * (T::one() - z * 0.5 + z2 / 12.0 - z4 / 720.0 + (z4 * z2) / 30240.0)
    } else if zv > 40.0 {
        two_h_mu * (-z).exp()
    } else if zv < -40.0 {
        -two_h_mu
    } else {
        two_h_mu / z.exp_m1()
    }
}

pub(crate) fn dual_cell_widths(nodes: &[f64]) -> Vec<f64> {
    let n = nodes.len();
    let mut dx = vec![0.0; n];
    if n < 2 {
        if n == 1 {
            dx[0] = 1.0;
        }
        return dx;
    }
    dx[0] = 0.5 * (nodes[1] - nodes[0]);
    for i in 1..n - 1 {
        dx[i] = 0.5 * (nodes[i + 1] - nodes[i - 1]);
    }
    dx[n - 1] = 0.5 * (nodes[n - 1] - nodes[n - 2]);
    dx
}

/// Conservative 1D Scharfetter-Gummel / Chang-Cooper Fokker-Planck operator
/// $\partial_t p = -\partial_y(\mu p) + \frac{1}{2}\partial_{yy}(D p)$ with zero-flux boundaries.
/// Preserves $\sum_i \Delta y_i A_{ik} \equiv 0$ and M-matrix positivity identically.
fn build_conservative_fp_1d<T: Real>(
    nodes: &[f64],
    dy: &[T],
    drift: &[T],
    diff: &[T],
    op: &mut TridiagOp1D<T>,
) {
    op.lower.fill(T::zero());
    op.diag.fill(T::zero());
    op.upper.fill(T::zero());
    for i in 0..nodes.len() - 1 {
        let h = nodes[i + 1] - nodes[i];
        let (inv_2h, two_h) = (0.5 / h, 2.0 * h);
        let f_l = v_bernoulli_peclet(diff[i], -drift[i] * two_h) * inv_2h;
        let f_r = v_bernoulli_peclet(diff[i + 1], drift[i + 1] * two_h) * inv_2h;
        let (inv_i, inv_ip1) = (T::one() / dy[i], T::one() / dy[i + 1]);
        op.diag[i] -= f_l * inv_i;
        op.upper[i] += f_r * inv_i;
        op.lower[i + 1] += f_l * inv_ip1;
        op.diag[i + 1] -= f_r * inv_ip1;
    }
}

#[inline]
fn nearest_interior_index(nodes: &[f64], x: f64) -> usize {
    let n = nodes.len();
    let p = nodes.partition_point(|&nd| nd < x);
    let idx = if p == 0 {
        1
    } else if p >= n {
        n - 2
    } else if (x - nodes[p - 1]) <= (nodes[p] - x) {
        p - 1
    } else {
        p
    };
    idx.clamp(1, n - 2)
}

#[inline]
fn lagrange_quad_weights<T: Real>(nodes: &[f64], ix: usize, x: T) -> ([T; 3], [T; 3], [f64; 3]) {
    let (xm, x0, xp) = (nodes[ix - 1], nodes[ix], nodes[ix + 1]);
    let (dm, d0, dp) = (
        (xm - x0) * (xm - xp),
        (x0 - xm) * (x0 - xp),
        (xp - xm) * (xp - x0),
    );
    let (dxm, dx0, dxp) = (x - xm, x - x0, x - xp);
    (
        [(dx0 * dxp) / dm, (dxm * dxp) / d0, (dxm * dx0) / dp],
        [(dx0 + dxp) / dm, (dxm + dxp) / d0, (dxm + dx0) / dp],
        [2.0 / dm, 2.0 / d0, 2.0 / dp],
    )
}

fn interp_quadratic_1d_derivs<T: Real>(nodes: &[f64], u: &[T], x: T) -> (T, T, T) {
    let ix = nearest_interior_index(nodes, x.val());
    let (l, dl, d2l) = lagrange_quad_weights(nodes, ix, x);
    let (um, u0, up) = (u[ix - 1], u[ix], u[ix + 1]);
    (
        l[0] * um + l[1] * u0 + l[2] * up,
        dl[0] * um + dl[1] * u0 + dl[2] * up,
        um * d2l[0] + u0 * d2l[1] + up * d2l[2],
    )
}

fn interp_quadratic_2d_with_derivs<T: Real>(
    x_nodes: &[f64],
    y_nodes: &[f64],
    u: &[T],
    x: T,
    y: T,
) -> (T, T, T, T) {
    let ny = y_nodes.len();
    let ix = nearest_interior_index(x_nodes, x.val());
    let (lx, dlx, d2lx) = lagrange_quad_weights(x_nodes, ix, x);
    let eval_row = |jj: usize| -> (T, T, T) {
        let (um, u0, up) = (
            u[(ix - 1) * ny + jj],
            u[ix * ny + jj],
            u[(ix + 1) * ny + jj],
        );
        (
            lx[0] * um + lx[1] * u0 + lx[2] * up,
            dlx[0] * um + dlx[1] * u0 + dlx[2] * up,
            um * d2lx[0] + u0 * d2lx[1] + up * d2lx[2],
        )
    };
    if ny < 3 {
        let r0 = eval_row(0);
        if ny == 1 {
            return (r0.0, r0.1, r0.2, T::zero());
        }
        let r1 = eval_row(1);
        let dy = y_nodes[1] - y_nodes[0];
        let wy = ((y - y_nodes[0]) / dy).max_val(T::zero()).min_val(T::one());
        let om = T::one() - wy;
        return (
            om * r0.0 + wy * r1.0,
            om * r0.1 + wy * r1.1,
            om * r0.2 + wy * r1.2,
            (r1.0 - r0.0) / dy,
        );
    }
    let jy = nearest_interior_index(y_nodes, y.val());
    let (ly, dly, _) = lagrange_quad_weights(y_nodes, jy, y);
    let (rm, r0, rp) = (eval_row(jy - 1), eval_row(jy), eval_row(jy + 1));
    (
        ly[0] * rm.0 + ly[1] * r0.0 + ly[2] * rp.0,
        ly[0] * rm.1 + ly[1] * r0.1 + ly[2] * rp.1,
        ly[0] * rm.2 + ly[1] * r0.2 + ly[2] * rp.2,
        dly[0] * rm.0 + dly[1] * r0.0 + dly[2] * rp.0,
    )
}

/// Shape-preserving Fritsch-Carlson / Kruger-Hyman monotone cubic Hermite (PCHIP) slopes
/// on a uniform normalized grid $u_k = k / (n - 1)$ in unit-interval coordinates.
fn pchip_uniform_slopes<T: Real>(y: &[T], s_buf: &mut [T], m_out: &mut [T]) {
    let n = y.len();
    if n < 2 {
        if n == 1 {
            m_out[0] = T::zero();
        }
        return;
    }
    if n == 2 {
        let s0 = y[1] - y[0];
        m_out[0] = s0;
        m_out[1] = s0;
        return;
    }
    for k in 0..n - 1 {
        s_buf[k] = y[k + 1] - y[k];
    }
    for k in 1..n - 1 {
        let (a, b) = (s_buf[k - 1], s_buf[k]);
        if (a.val() > 0.0 && b.val() > 0.0) || (a.val() < 0.0 && b.val() < 0.0) {
            let (small, large) = if a.val().abs() <= b.val().abs() {
                (a, b)
            } else {
                (b, a)
            };
            m_out[k] = small / ((T::one() + small / large) * 0.5);
        } else {
            m_out[k] = T::zero();
        }
    }
    let clamp_end = |raw: T, sec: T| -> T {
        if sec.val() == 0.0 || raw.val() * sec.val() <= 0.0 {
            T::zero()
        } else if raw.val().abs() > 3.0 * sec.val().abs() {
            sec * 3.0
        } else {
            raw
        }
    };
    m_out[0] = clamp_end(s_buf[0] * 1.5 - m_out[1] * 0.5, s_buf[0]);
    m_out[n - 1] = clamp_end(s_buf[n - 2] * 1.5 - m_out[n - 2] * 0.5, s_buf[n - 2]);
}

#[inline]
fn eval_pchip_uniform<T: Real>(y: &[T], m: &[T], u_query: T) -> T {
    let n = y.len();
    if n == 0 {
        return T::zero();
    }
    if n == 1
        || u_query.val() < 0.0
        || (u_query.val() == 0.0 && !u_query.has_nonzero_derivative_lanes())
    {
        return y[0];
    }
    if u_query.val() > 1.0 || (u_query.val() == 1.0 && !u_query.has_nonzero_derivative_lanes()) {
        return y[n - 1];
    }
    let scaled = u_query * (n - 1) as f64;
    let k = (scaled.val().floor() as usize).min(n - 2);
    let t = scaled - k as f64;
    let (t2, omt) = (t * t, T::one() - t);
    let omt2 = omt * omt;
    (T::one() + t * 2.0) * omt2 * y[k]
        + t * omt2 * m[k]
        + t2 * (T::from_f64(3.0) - t * 2.0) * y[k + 1]
        + t2 * (t - T::one()) * m[k + 1]
}

// =============================================================================
// FX Dupire Local-Volatility Adapters (Gatheral Log-Moneyness Total Variance)
// =============================================================================

/// Generic `<T: Real>` local-volatility oracle $\sigma_{\text{Dupire}}(t, S)$.
pub trait FxLocalVolSource<T: Real> {
    fn local_vol(&self, t: f64, spot_level: T) -> Result<T, FxSlvAdiError>;
}

impl<T: Real, F> FxLocalVolSource<T> for F
where
    F: Fn(f64, T) -> Result<T, FxSlvAdiError>,
{
    fn local_vol(&self, t: f64, spot_level: T) -> Result<T, FxSlvAdiError> {
        self(t, spot_level)
    }
}

/// Gatheral (2006, Eq. 1.10) log-moneyness total-variance Dupire local volatility:
/// $$\sigma_{\text{Dupire}}^2(t, y) = \frac{\partial_t w}{(1 - \frac{y}{2w}\partial_y w)^2 - \frac{1}{4}(\frac{1}{4} + \frac{1}{w})(\partial_y w)^2 + \frac{1}{2}\partial_{yy} w}.$$
pub fn try_gatheral_dupire_local_vol<T: Real>(
    t: f64,
    y: T,
    w: T,
    dw_dt: T,
    dw_dy: T,
    d2w_dy2: T,
) -> Result<T, FxSlvAdiError> {
    TapeScope::rollback_on_err(|| {
        if !t.is_finite()
            || t <= 0.0
            || ![y, w, dw_dt, dw_dy, d2w_dy2]
                .iter()
                .all(|v| v.all_lanes_finite())
            || w.val() <= 0.0
        {
            return Err(FxSlvAdiError::InvalidInput(
                "Gatheral Dupire requires finite t > 0, w > 0",
            ));
        }
        let inv_w = T::one() / w;
        let term1 = T::one() - y * dw_dy * inv_w * 0.5;
        let term2 = (T::from_f64(0.25) + inv_w) * (dw_dy * dw_dy) * 0.25;
        let denom = (term1 * term1 - term2 + d2w_dy2 * 0.5).max_val(T::from_f64(0.05));
        let num = dw_dt.max_val((w / t) * 0.05).max_val(T::from_f64(1e-8));
        let lv = (num / denom).sqrt();
        if !lv.all_lanes_finite() || lv.val() <= 0.0 {
            return Err(FxSlvAdiError::NonFiniteOutput);
        }
        Ok(lv)
    })
}

pub(crate) fn gatheral_fd_dupire_with_w0<T: Real>(
    t_eff: f64,
    y: T,
    w0: T,
    dy: f64,
    w_fn: impl Fn(f64, T) -> Result<T, FxSlvAdiError>,
) -> Result<T, FxSlvAdiError> {
    let (wp, wm) = (w_fn(t_eff, y + dy)?, w_fn(t_eff, y - dy)?);
    let dw_dy = (wp - wm) / (2.0 * dy);
    let d2w_dy2 = (wp - w0 * 2.0 + wm) / (dy * dy);
    let dt = (0.2 * t_eff).min(5e-3);
    let dw_dt = if t_eff > 1.5e-3 {
        (w_fn(t_eff + dt, y)? - w_fn(t_eff - dt, y)?) / (2.0 * dt)
    } else {
        (w_fn(t_eff + dt, y)? - w0) / dt
    };
    try_gatheral_dupire_local_vol(t_eff, y, w0, dw_dt, dw_dy, d2w_dy2)
}

pub(crate) fn gatheral_fd_dupire<T: Real>(
    t_eff: f64,
    y: T,
    dy: f64,
    w_fn: impl Fn(f64, T) -> Result<T, FxSlvAdiError>,
) -> Result<T, FxSlvAdiError> {
    let w0 = w_fn(t_eff, y)?;
    gatheral_fd_dupire_with_w0(t_eff, y, w0, dy, w_fn)
}

/// FX Dupire local-volatility adapter built from a term structure of FX delta-smile quotes
/// (`FxSmileQuote` / `FxVannaVolgaSmile`) via Gatheral's log-moneyness total-variance formula.
#[derive(Clone, Debug)]
pub struct FxVannaVolgaDupireSurface<T: Real = f64> {
    pub spot: T,
    pub r_dom: T,
    pub r_for: T,
    tenors: Vec<f64>,
    quotes: Vec<FxSmileQuote<T>>,
}

impl<T: Real> FxVannaVolgaDupireSurface<T> {
    pub fn try_from_flat_quote(
        spot: T,
        r_dom: T,
        r_for: T,
        quote: FxSmileQuote<T>,
    ) -> Result<Self, FxSlvAdiError> {
        Self::try_from_quotes(spot, r_dom, r_for, vec![(1.0, quote)])
    }

    pub fn try_from_smile(smile: FxVannaVolgaSmile<T>) -> Result<Self, FxSlvAdiError> {
        if !smile.expiry.all_lanes_finite() || smile.expiry.val() <= 0.0 {
            return Err(FxSlvAdiError::InvalidInput(
                "FX smile expiry must be finite and positive",
            ));
        }
        Self::try_from_quotes(
            smile.spot,
            smile.r_dom,
            smile.r_for,
            vec![(smile.expiry.val(), smile.quote)],
        )
    }

    pub fn try_from_quotes(
        spot: T,
        r_dom: T,
        r_for: T,
        tenor_quotes: Vec<(f64, FxSmileQuote<T>)>,
    ) -> Result<Self, FxSlvAdiError> {
        TapeScope::rollback_on_err(|| {
            if ![spot, r_dom, r_for].iter().all(|x| x.all_lanes_finite())
                || spot.val() <= 0.0
                || tenor_quotes.is_empty()
            {
                return Err(FxSlvAdiError::InvalidInput(
                    "invalid FX smile surface inputs",
                ));
            }
            let (mut tenors, mut quotes) = (
                Vec::with_capacity(tenor_quotes.len()),
                Vec::with_capacity(tenor_quotes.len()),
            );
            for (idx, (t, q)) in tenor_quotes.into_iter().enumerate() {
                if !t.is_finite()
                    || t <= 0.0
                    || (idx > 0 && t <= tenors[idx - 1])
                    || ![q.atm_vol, q.rr_25d, q.bf_25d]
                        .iter()
                        .all(|x| x.all_lanes_finite())
                    || q.atm_vol.val() <= 0.0
                    || q.vol_25d_put().val() <= 0.0
                    || q.vol_25d_call().val() <= 0.0
                {
                    return Err(FxSlvAdiError::InvalidInput(
                        "invalid tenor or FX smile quote",
                    ));
                }
                tenors.push(t);
                quotes.push(q);
            }
            Ok(Self {
                spot,
                r_dom,
                r_for,
                tenors,
                quotes,
            })
        })
    }

    fn interpolated_quote(&self, t: f64) -> Result<FxSmileQuote<T>, FxSlvAdiError> {
        let m = self.tenors.len();
        if m == 1 || t <= self.tenors[0] {
            return Ok(self.quotes[0]);
        }
        if t >= self.tenors[m - 1] {
            return Ok(self.quotes[m - 1]);
        }
        let hi = self.tenors.partition_point(|&ti| ti < t).min(m - 1);
        let (t0, t1) = (self.tenors[hi - 1], self.tenors[hi]);
        let alpha = (t - t0) / (t1 - t0);
        let interp = |v0: T, v1: T| -> Result<T, FxSlvAdiError> {
            let w = v0 * v0 * t0 + (v1 * v1 * t1 - v0 * v0 * t0) * alpha;
            if w.val() <= 0.0 || !w.all_lanes_finite() {
                return Err(FxSlvAdiError::CalibrationFailed("negative total variance"));
            }
            Ok((w / t).sqrt())
        };
        let (q0, q1) = (self.quotes[hi - 1], self.quotes[hi]);
        let (sp, sa, sc) = (
            interp(q0.vol_25d_put(), q1.vol_25d_put())?,
            interp(q0.atm_vol, q1.atm_vol)?,
            interp(q0.vol_25d_call(), q1.vol_25d_call())?,
        );
        Ok(FxSmileQuote {
            atm_vol: sa,
            rr_25d: sc - sp,
            bf_25d: (sc + sp) * 0.5 - sa,
        })
    }

    /// Implied volatility at log-forward moneyness $y = \ln(K/F(t))$ with $C^2$ wing damping.
    pub fn implied_vol_at_log_moneyness(&self, t: f64, y: T) -> Result<T, FxSlvAdiError> {
        let t_eff = t.max(1e-3);
        let quote = self.interpolated_quote(t_eff)?;
        let fwd = self.spot * ((self.r_dom - self.r_for) * t_eff).exp();
        let smile =
            FxVannaVolgaSmile::new(self.spot, self.r_dom, self.r_for, T::from_f64(t_eff), quote);
        let sig_st = quote.atm_vol * t_eff.sqrt();
        let (y_in, y_cap) = (sig_st * 1.6, sig_st * 2.4);
        let abs_y = y.abs();
        let y_eff = if abs_y.val() <= y_in.val() {
            y
        } else {
            let span = y_cap - y_in;
            let mag = y_in + span * ((abs_y - y_in) / span).tanh();
            if y.val() >= 0.0 { mag } else { -mag }
        };
        let vol = smile
            .implied_vol(fwd * y_eff.exp())
            .max_val(T::from_f64(1e-4));
        vol.all_lanes_finite()
            .then_some(vol)
            .ok_or(FxSlvAdiError::NonFiniteOutput)
    }

    pub fn implied_vol(&self, t: f64, strike: T) -> Result<T, FxSlvAdiError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(FxSlvAdiError::InvalidInput("invalid maturity or strike"));
            }
            let t_eff = t.max(1e-3);
            let fwd = self.spot * ((self.r_dom - self.r_for) * t_eff).exp();
            self.implied_vol_at_log_moneyness(t_eff, (strike / fwd).ln())
        })
    }

    pub fn dupire_local_vol(&self, t: f64, spot_level: T) -> Result<T, FxSlvAdiError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || t < 0.0
                || !spot_level.all_lanes_finite()
                || spot_level.val() <= 0.0
            {
                return Err(FxSlvAdiError::InvalidInput("invalid (t, S) for FX Dupire"));
            }
            let t_eff = t.max(1e-3);
            let fwd = self.spot * ((self.r_dom - self.r_for) * t_eff).exp();
            let quote = self.interpolated_quote(t_eff)?;
            let dy = (0.04 * quote.atm_vol.val() * t_eff.sqrt()).clamp(5e-3, 0.08);
            gatheral_fd_dupire(t_eff, (spot_level / fwd).ln(), dy, |tt, yy| {
                let s = self.implied_vol_at_log_moneyness(tt, yy)?;
                Ok(s * s * tt)
            })
        })
    }
}

impl<T: Real> FxLocalVolSource<T> for FxVannaVolgaDupireSurface<T> {
    fn local_vol(&self, t: f64, spot_level: T) -> Result<T, FxSlvAdiError> {
        self.dupire_local_vol(t, spot_level)
    }
}

/// FX Dupire local-volatility adapter wrapping a [`DatedFxDeltaSurface`] and funding curves.
pub struct DatedFxDeltaDupireAdapter<
    'a,
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
> {
    surface: &'a DatedFxDeltaSurface<T>,
    spot: T,
    domestic: &'a D,
    foreign: &'a F,
}

impl<'a, T: Real, D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>
    DatedFxDeltaDupireAdapter<'a, T, D, F>
{
    pub fn try_new(
        surface: &'a DatedFxDeltaSurface<T>,
        spot: T,
        domestic: &'a D,
        foreign: &'a F,
    ) -> Result<Self, FxSlvAdiError> {
        if !spot.all_lanes_finite() || spot.val() <= 0.0 {
            return Err(FxSlvAdiError::InvalidInput(
                "DatedFxDeltaDupireAdapter requires spot > 0",
            ));
        }
        Ok(Self {
            surface,
            spot,
            domestic,
            foreign,
        })
    }

    fn forward(&self, t: f64) -> Result<T, FxSlvAdiError> {
        let (dd, df) = (
            self.domestic.discount_factor(t),
            self.foreign.discount_factor(t),
        );
        if !dd.all_lanes_finite() || !df.all_lanes_finite() || dd.val() <= 0.0 || df.val() <= 0.0 {
            return Err(FxSlvAdiError::InvalidInput(
                "invalid funding discount factor",
            ));
        }
        Ok(self.spot * (df / dd))
    }

    pub fn implied_vol(&self, t: f64, strike: T) -> Result<T, FxSlvAdiError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(FxSlvAdiError::InvalidInput("invalid (t, strike) query"));
            }
            self.surface
                .volatility_at_time(
                    t.max(1e-3),
                    Some(strike),
                    self.spot,
                    self.domestic,
                    self.foreign,
                    true,
                )
                .map_err(|_| FxSlvAdiError::CalibrationFailed("dated FX smile query failed"))
        })
    }

    pub fn dupire_local_vol(&self, t: f64, spot_level: T) -> Result<T, FxSlvAdiError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || t < 0.0
                || !spot_level.all_lanes_finite()
                || spot_level.val() <= 0.0
            {
                return Err(FxSlvAdiError::InvalidInput(
                    "invalid (t, S) for dated FX Dupire",
                ));
            }
            let t_eff = t.max(1e-3);
            let y = (spot_level / self.forward(t_eff)?).ln();
            let w_fn = |tt: f64, yy: T| -> Result<T, FxSlvAdiError> {
                let k = self.forward(tt)? * yy.exp();
                let vol = self
                    .surface
                    .volatility_at_time(tt, Some(k), self.spot, self.domestic, self.foreign, true)
                    .map_err(|_| FxSlvAdiError::CalibrationFailed("dated FX smile query failed"))?;
                Ok(vol * vol * tt)
            };
            let w0 = w_fn(t_eff, y)?;
            gatheral_fd_dupire_with_w0(
                t_eff,
                y,
                w0,
                (0.04 * w0.val().max(1e-6).sqrt()).clamp(5e-3, 0.08),
                w_fn,
            )
        })
    }
}

impl<T: Real, D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>
    FxLocalVolSource<T> for DatedFxDeltaDupireAdapter<'_, T, D, F>
{
    fn local_vol(&self, t: f64, spot_level: T) -> Result<T, FxSlvAdiError> {
        self.dupire_local_vol(t, spot_level)
    }
}

// =============================================================================
// 2D ADI Fokker-Planck FX Heston-SLV Calibration & Vanilla Repricing
// =============================================================================

/// FX Heston-SLV dynamics under domestic risk-neutral measure $\mathbb{Q}_d$:
/// $$dS_t = (r_d - r_f) S_t\,dt + L(S_t, t)\sqrt{v_t}\,S_t\,dW_t^S,$$
/// $$dv_t = \kappa(\theta - v_t)\,dt + \eta_{\text{mix}}\xi\sqrt{v_t}\,dW_t^v, \quad d\langle W^S, W^v\rangle_t = \rho\,dt.$$
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxSlvHestonParams<T: Real = f64> {
    pub spot: T,
    pub r_dom: T,
    pub r_for: T,
    pub v0: T,
    pub kappa: T,
    pub theta: T,
    pub vol_of_vol: T,
    pub rho: T,
    pub mixing_factor: T,
}

impl<T: Real> Default for FxSlvHestonParams<T> {
    fn default() -> Self {
        Self {
            spot: T::from_f64(1.10),
            r_dom: T::from_f64(0.03),
            r_for: T::from_f64(0.01),
            v0: T::from_f64(0.01),
            kappa: T::from_f64(1.5),
            theta: T::from_f64(0.01),
            vol_of_vol: T::from_f64(0.35),
            rho: T::from_f64(-0.35),
            mixing_factor: T::one(),
        }
    }
}

fn validate_slv_params<T: Real>(p: &FxSlvHestonParams<T>) -> Result<(), FxSlvAdiError> {
    let vals = [
        p.spot,
        p.r_dom,
        p.r_for,
        p.v0,
        p.kappa,
        p.theta,
        p.vol_of_vol,
        p.rho,
        p.mixing_factor,
    ];
    if !vals.iter().all(|x| x.all_lanes_finite())
        || p.spot.val() <= 0.0
        || p.v0.val() <= 0.0
        || p.kappa.val() <= 0.0
        || p.theta.val() <= 0.0
        || p.vol_of_vol.val() < 0.0
        || p.rho.val().abs() >= 1.0
        || !(0.0..=1.0).contains(&p.mixing_factor.val())
    {
        return Err(FxSlvAdiError::InvalidInput(
            "invalid FX Heston-SLV parameters",
        ));
    }
    Ok(())
}

/// Grid and scheme settings for 2D Fokker-Planck FX Heston-SLV calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxSlvAdiCalibrationConfig {
    pub nx: usize,
    pub nv: usize,
    pub nt: usize,
    pub rannacher_steps: usize,
    pub predictor_corrector_steps: usize,
    pub leverage_prob_eps: f64,
}

impl Default for FxSlvAdiCalibrationConfig {
    fn default() -> Self {
        Self {
            nx: 81,
            nv: 41,
            nt: 50,
            rannacher_steps: 2,
            predictor_corrector_steps: 2,
            leverage_prob_eps: 1e-4,
        }
    }
}

/// Calibrated FX Heston-SLV leverage surface $L(t, S)$ and forward Fokker-Planck diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct FxSlvAdiCalibration<T: Real = f64> {
    pub params: FxSlvHestonParams<T>,
    pub expiry: f64,
    pub times: Vec<f64>,
    pub log_spot_grid: Vec<f64>,
    pub spot_grid: Vec<f64>,
    pub dx: Vec<f64>,
    pub z_grid: Vec<f64>,
    pub dz: Vec<f64>,
    pub v_grid: Vec<f64>,
    pub leverage_slices: Vec<Vec<T>>,
    pub terminal_density_xz: Vec<T>,
    pub marginal_log_spot_density: Vec<T>,
    pub conditional_variance_terminal: Vec<T>,
    pub slice_masses: Vec<T>,
    pub slice_variance_means: Vec<T>,
    pub slice_cir_means: Vec<T>,
    pub total_mass: T,
}

impl<T: Real> FxSlvAdiCalibration<T> {
    #[inline]
    fn time_bracket(&self, t: f64) -> (usize, f64) {
        let nt = self.times.len();
        let tc = t.clamp(self.times[0], self.times[nt - 1]);
        let it = self
            .times
            .partition_point(|&ti| ti <= tc)
            .saturating_sub(1)
            .min(nt.saturating_sub(2));
        let wt = if nt > 1 && self.times[it + 1] > self.times[it] {
            ((tc - self.times[it]) / (self.times[it + 1] - self.times[it])).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (it, wt)
    }

    /// Bilinear interpolation of calibrated leverage $L(t, S)$ in $(t, \ln S)$ with flat clamping.
    pub fn leverage(&self, t: f64, spot_level: f64) -> T {
        let (nx, nt) = (self.log_spot_grid.len(), self.times.len());
        if nx == 0 || nt == 0 {
            return T::one();
        }
        let x = spot_level.max(1e-12).ln();
        let ix = self
            .log_spot_grid
            .partition_point(|&xi| xi <= x)
            .saturating_sub(1)
            .min(nx.saturating_sub(2));
        let wx = if nx > 1 && self.log_spot_grid[ix + 1] > self.log_spot_grid[ix] {
            ((x - self.log_spot_grid[ix]) / (self.log_spot_grid[ix + 1] - self.log_spot_grid[ix]))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (it, wt) = self.time_bracket(t);
        let eval_slice = |s: usize| {
            if nx > 1 {
                self.leverage_slices[s][ix] * (1.0 - wx) + self.leverage_slices[s][ix + 1] * wx
            } else {
                self.leverage_slices[s][0]
            }
        };
        let l0 = eval_slice(it);
        if nt == 1 {
            l0
        } else {
            l0 * (1.0 - wt) + eval_slice(it + 1) * wt
        }
    }

    /// Bilinear interpolation of calibrated leverage $L(t, S)$ in $(t, \ln S)$ with live `<T: Real>` spot sensitivity.
    pub fn leverage_real(&self, t: f64, spot_level: T) -> T {
        let (nx, nt) = (self.log_spot_grid.len(), self.times.len());
        if nx == 0 || nt == 0 {
            return T::one();
        }
        let x = spot_level.max_val(T::from_f64(1e-12)).ln();
        let ix = self
            .log_spot_grid
            .partition_point(|&xi| xi <= x.val())
            .saturating_sub(1)
            .min(nx.saturating_sub(2));
        let wx = if nx > 1 && self.log_spot_grid[ix + 1] > self.log_spot_grid[ix] {
            let x_lo = self.log_spot_grid[ix];
            let x_hi = self.log_spot_grid[ix + 1];
            if x.val() < x_lo {
                T::zero()
            } else if x.val() > x_hi {
                T::one()
            } else {
                (x - x_lo) / (x_hi - x_lo)
            }
        } else {
            T::zero()
        };
        let (it, wt) = self.time_bracket(t);
        let eval_slice = |s: usize| {
            if nx > 1 {
                self.leverage_slices[s][ix] * (T::one() - wx) + self.leverage_slices[s][ix + 1] * wx
            } else {
                self.leverage_slices[s][0]
            }
        };
        let l0 = eval_slice(it);
        if nt == 1 {
            l0
        } else {
            l0 * (1.0 - wt) + eval_slice(it + 1) * wt
        }
    }

    pub fn min_terminal_density(&self) -> f64 {
        self.terminal_density_xz
            .iter()
            .map(|p| p.val())
            .fold(f64::INFINITY, f64::min)
    }

    pub fn effective_vol(&self, t: f64, spot_level: f64, variance: T) -> T {
        self.leverage(t, spot_level) * variance.max_val(T::zero()).sqrt()
    }
}

fn validate_calibration<T: Real>(cal: &FxSlvAdiCalibration<T>) -> Result<(), FxSlvAdiError> {
    validate_slv_params(&cal.params)?;
    if !cal.expiry.is_finite() || cal.expiry <= 0.0 {
        return Err(FxSlvAdiError::InvalidInput(
            "calibration expiry must be finite and positive",
        ));
    }
    let (nt, nx, nv) = (cal.times.len(), cal.log_spot_grid.len(), cal.v_grid.len());
    if nt < 2 || nx < 2 || nv < 2 {
        return Err(FxSlvAdiError::InvalidInput(
            "calibration grids must contain at least 2 nodes",
        ));
    }
    if !cal.times.iter().all(|t| t.is_finite()) || !cal.times.windows(2).all(|w| w[1] > w[0]) {
        return Err(FxSlvAdiError::InvalidInput(
            "calibration times must be finite and strictly increasing",
        ));
    }
    if !cal.log_spot_grid.iter().all(|x| x.is_finite())
        || !cal.log_spot_grid.windows(2).all(|w| w[1] > w[0])
    {
        return Err(FxSlvAdiError::InvalidInput(
            "calibration log-spot grid must be finite and strictly increasing",
        ));
    }
    if !cal.v_grid.iter().all(|v| v.is_finite() && *v > 0.0)
        || !cal.v_grid.windows(2).all(|w| w[1] > w[0])
    {
        return Err(FxSlvAdiError::InvalidInput(
            "calibration variance grid must be positive and strictly increasing",
        ));
    }
    if cal.leverage_slices.len() != nt
        || cal
            .leverage_slices
            .iter()
            .any(|s| s.len() != nx || s.iter().any(|l| !l.all_lanes_finite() || l.val() <= 0.0))
    {
        return Err(FxSlvAdiError::InvalidInput(
            "calibration leverage slices have invalid shape or non-positive values",
        ));
    }
    Ok(())
}

struct FpMesh<T: Real> {
    x: Vec<f64>,
    spot: Vec<f64>,
    dx: Vec<f64>,
    dx_t: Vec<T>,
    z: Vec<f64>,
    dz: Vec<T>,
    v: Vec<f64>,
}

struct FpSlvStepOps<'a, T: Real> {
    mesh: &'a FpMesh<T>,
    params: &'a FxSlvHestonParams<T>,
    mixed_xi: T,
    lev_stage0: &'a [T],
    lev_curr: &'a [T],
    op_x: &'a mut TridiagOp1D<T>,
    op_z: &'a mut TridiagOp1D<T>,
    drift: &'a mut [T],
    diff: &'a mut [T],
    col_in: &'a mut [T],
    col_out: &'a mut [T],
    c_sc: &'a mut [T],
}

impl<T: Real> AdiOps2D<T> for FpSlvStepOps<'_, T> {
    fn apply(&mut self, is_corr: bool, p: &[T], a0: &mut [T], a1: &mut [T], a2: &mut [T]) {
        let (nx, nv) = (self.mesh.x.len(), self.mesh.z.len());
        let lev = if is_corr {
            self.lev_curr
        } else {
            self.lev_stage0
        };
        a0.fill(T::zero());
        a1.fill(T::zero());
        a2.fill(T::zero());
        let carry = self.params.r_dom - self.params.r_for;
        for (j, &vj) in self.mesh.v.iter().enumerate() {
            for i in 0..nx {
                let l2v = lev[i] * lev[i] * vj;
                self.diff[i] = l2v;
                self.drift[i] = carry - l2v * 0.5;
                self.col_in[i] = p[i * nv + j];
            }
            build_conservative_fp_1d(
                &self.mesh.x,
                &self.mesh.dx_t,
                &self.drift[..nx],
                &self.diff[..nx],
                self.op_x,
            );
            self.op_x.apply_into(self.col_in, self.col_out);
            for i in 0..nx {
                a1[i * nv + j] = self.col_out[i];
            }
        }
        let xi2 = self.mixed_xi * self.mixed_xi;
        let kt_m_half = self.params.kappa * self.params.theta - xi2 * 0.5;
        for (j, &vj) in self.mesh.v.iter().enumerate() {
            let inv_v = 1.0 / vj;
            self.drift[j] = kt_m_half * inv_v - self.params.kappa;
            self.diff[j] = xi2 * inv_v;
        }
        build_conservative_fp_1d(
            &self.mesh.z,
            &self.mesh.dz,
            &self.drift[..nv],
            &self.diff[..nv],
            self.op_z,
        );
        for i in 0..nx {
            self.op_z
                .apply_into(&p[i * nv..(i + 1) * nv], &mut a2[i * nv..(i + 1) * nv]);
        }
        let corr = self.params.rho * self.mixed_xi * 0.25;
        if corr.val().abs() > 0.0 || corr.has_nonzero_derivative_lanes() {
            for i in 0..nx - 1 {
                let (li, li1) = (lev[i], lev[i + 1]);
                let (ix0, ix1) = (1.0 / self.mesh.dx[i], 1.0 / self.mesh.dx[i + 1]);
                for j in 0..nv - 1 {
                    let phi = corr
                        * (li * p[i * nv + j]
                            + li1 * p[(i + 1) * nv + j]
                            + li * p[i * nv + j + 1]
                            + li1 * p[(i + 1) * nv + j + 1]);
                    let (iz0, iz1) = (T::one() / self.mesh.dz[j], T::one() / self.mesh.dz[j + 1]);
                    a0[i * nv + j] += phi * iz0 * ix0;
                    a0[(i + 1) * nv + j] -= phi * iz0 * ix1;
                    a0[i * nv + j + 1] -= phi * iz1 * ix0;
                    a0[(i + 1) * nv + j + 1] += phi * iz1 * ix1;
                }
            }
        }
    }

    fn sweep_1(&mut self, rhs: &[T], out: &mut [T], s: f64) {
        let (nx, nv) = (self.mesh.x.len(), self.mesh.v.len());
        let carry = self.params.r_dom - self.params.r_for;
        for (j, &vj) in self.mesh.v.iter().enumerate() {
            for i in 0..nx {
                let l2v = self.lev_curr[i] * self.lev_curr[i] * vj;
                self.diff[i] = l2v;
                self.drift[i] = carry - l2v * 0.5;
                self.col_in[i] = rhs[i * nv + j];
            }
            build_conservative_fp_1d(
                &self.mesh.x,
                &self.mesh.dx_t,
                &self.drift[..nx],
                &self.diff[..nx],
                self.op_x,
            );
            self.op_x
                .solve_implicit(self.col_in, s, self.col_out, &mut self.c_sc[..nx]);
            for i in 0..nx {
                out[i * nv + j] = self.col_out[i];
            }
        }
    }

    fn sweep_2(&mut self, rhs: &[T], out: &mut [T], s: f64) {
        let (nx, nv) = (self.mesh.x.len(), self.mesh.z.len());
        let xi2 = self.mixed_xi * self.mixed_xi;
        let kt_m_half = self.params.kappa * self.params.theta - xi2 * 0.5;
        for (j, &vj) in self.mesh.v.iter().enumerate() {
            let inv_v = 1.0 / vj;
            self.drift[j] = kt_m_half * inv_v - self.params.kappa;
            self.diff[j] = xi2 * inv_v;
        }
        build_conservative_fp_1d(
            &self.mesh.z,
            &self.mesh.dz,
            &self.drift[..nv],
            &self.diff[..nv],
            self.op_z,
        );
        for i in 0..nx {
            self.op_z.solve_implicit(
                &rhs[i * nv..(i + 1) * nv],
                s,
                &mut out[i * nv..(i + 1) * nv],
                &mut self.c_sc[..nv],
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_leverage<T: Real, LV: FxLocalVolSource<T>>(
    p: &[T],
    mesh: &FpMesh<T>,
    t: f64,
    exact_ev: T,
    prob_eps: f64,
    local_vol: &LV,
    lev_out: &mut [T],
    cond_out: &mut [T],
    marg_out: &mut [T],
) -> Result<(T, T), FxSlvAdiError> {
    let (nx, nv) = (mesh.spot.len(), mesh.v.len());
    let (mut disc_ev, mut disc_mass) = (T::zero(), T::zero());
    for (i, &dxi) in mesh.dx.iter().enumerate() {
        for (j, (&dzj, &vj)) in mesh.dz.iter().zip(mesh.v.iter()).enumerate() {
            let w = p[i * nv + j].max_val(T::zero()) * dzj * dxi;
            disc_mass += w;
            disc_ev += w * vj;
        }
    }
    let raw_ev = if disc_mass.val() > 1e-12 {
        disc_ev / disc_mass
    } else {
        exact_ev
    };
    let v_corr = if disc_ev.val() > 1e-18 && disc_mass.val() > 1e-12 && exact_ev.val() > 0.0 {
        (exact_ev / raw_ev)
            .max_val(T::from_f64(0.5))
            .min_val(T::from_f64(2.0))
    } else {
        T::one()
    };

    let (mut cum, mut lo_v, mut hi_v, mut found_lo) = (0.0, 0usize, nx - 1, false);
    for i in 0..nx {
        let (mut p_int, mut vp_int) = (T::zero(), T::zero());
        for (j, (&dzj, &vj)) in mesh.dz.iter().zip(mesh.v.iter()).enumerate() {
            let w = p[i * nv + j].max_val(T::zero()) * dzj;
            p_int += w;
            vp_int += w * vj;
        }
        marg_out[i] = p_int;
        let prev = cum;
        cum += p_int.val() * mesh.dx[i];
        if !found_lo && cum >= prob_eps {
            lo_v = i;
            found_lo = true;
        }
        if prev <= 1.0 - prob_eps {
            hi_v = i;
        }
        cond_out[i] = if p_int.val() > 1e-18 && vp_int.val() > 0.0 {
            v_corr * (vp_int / p_int)
        } else {
            exact_ev
        };
    }
    if lo_v > hi_v {
        (lo_v, hi_v) = (nx / 2, nx / 2);
    }
    // Clamp conditional variance in the far wings BEFORE dividing local_vol by sqrt(cond_v)
    // so Dupire wing curvature is preserved and L_eta -> L_0 continuously as mixing_factor -> 0+.
    let (c_lo, c_hi) = (cond_out[lo_v], cond_out[hi_v]);
    cond_out[..lo_v].fill(c_lo);
    cond_out[hi_v + 1..].fill(c_hi);
    for i in 0..nx {
        let lv = local_vol
            .local_vol(t, T::from_f64(mesh.spot[i]))?
            .max_val(T::from_f64(1e-6));
        lev_out[i] = (lv / cond_out[i].max_val(T::from_f64(1e-12)).sqrt())
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(50.0));
    }
    Ok((disc_mass, raw_ev))
}

fn cir_variance_bounds(
    v0: f64,
    kappa: f64,
    theta: f64,
    xi: f64,
    expiry: f64,
    pure_lv: bool,
) -> (f64, f64) {
    if pure_lv {
        let lo = (v0.min(theta) * 0.5).max(1e-6);
        return (lo, (v0.max(theta) * 2.0).max(lo * 4.0));
    }
    let xi_v = xi.max(1e-6);
    let exp_kt = (-kappa * expiry).exp();
    let mean_v = theta + (v0 - theta) * exp_kt;
    let one_m_e = -(-kappa * expiry).exp_m1();
    let sd_v = ((xi_v * xi_v / kappa) * one_m_e * (v0 * exp_kt + 0.5 * theta * one_m_e))
        .max(0.0)
        .sqrt();
    let (q_lo, q_hi) = if xi_v >= 1e-3
        && let Ok(cir) = SquareRootCirRnd::new(v0, kappa, theta, xi_v)
    {
        let (lo, hi) = (cir.invcdf(1e-6, expiry), cir.invcdf(1.0 - 1e-6, expiry));
        (
            if lo.is_finite() && lo > 0.0 {
                lo
            } else {
                (mean_v - 6.0 * sd_v).max(1e-6)
            },
            if hi.is_finite() && hi > 0.0 {
                hi
            } else {
                mean_v + 8.0 * sd_v
            },
        )
    } else {
        (
            (mean_v - 6.0 * sd_v).max(v0.min(theta) * 0.25),
            (mean_v + 8.0 * sd_v).max(v0.max(theta) * 2.0),
        )
    };
    let v_min = v0.min(theta).min(mean_v).max(1e-6);
    let v_peak = v0.max(theta).max(mean_v).max(1e-6);
    let spread = (sd_v / v_peak).min(1.0);
    let v_hi = (q_hi * (1.0 + 0.5 * spread))
        .max(v_peak * (1.0 + 7.0 * spread) + 1e-5)
        .max(if spread > 0.25 {
            0.35
        } else {
            v_peak * (1.0 + 1e-4)
        });
    let v_lo_floor = (v_min * (1.0 - 0.9999 * spread)).max(1e-7);
    let v_lo_cap = (v_min * (1.0 - 1e-4)).min((v_hi * 0.99).max(1e-7));
    let v_lo = q_lo.min(v_lo_floor).clamp(1e-7, v_lo_cap.max(1e-7));
    (v_lo, v_hi)
}

/// Calibrate the FX Heston-SLV leverage surface $L(t, S) = \sigma_{\text{Dupire}}(t, S) / \sqrt{c_v(t)\mathbb{E}[v_t \mid S_t = S]}$
/// via 2D conservative Fokker-Planck Hundsdorfer-Verwer ADI in $(x = \ln S, z = \ln v)$.
pub fn try_calibrate_fx_slv_adi<T: Real, LV: FxLocalVolSource<T>>(
    params: &FxSlvHestonParams<T>,
    expiry: f64,
    local_vol: &LV,
    cfg: &FxSlvAdiCalibrationConfig,
) -> Result<FxSlvAdiCalibration<T>, FxSlvAdiError> {
    TapeScope::rollback_on_err(|| {
        validate_slv_params(params)?;
        if !expiry.is_finite()
            || expiry <= 0.0
            || !cfg.leverage_prob_eps.is_finite()
            || cfg.leverage_prob_eps <= 0.0
            || cfg.leverage_prob_eps >= 0.49
            || cfg.nx < 15
            || cfg.nv < 7
            || cfg.nt < 4
        {
            return Err(FxSlvAdiError::InvalidInput(
                "invalid FX SLV calibration configuration",
            ));
        }

        let (nx, nv, nt) = (cfg.nx, cfg.nv, cfg.nt);
        let n2 = checked_grid_cells::<T>(&[nx, nv])?;
        let total_time_slots = cfg
            .rannacher_steps
            .checked_add(2)
            .and_then(|r| nt.checked_add(r))
            .ok_or(FxSlvAdiError::InvalidInput("FX SLV time grid overflow"))?;
        checked_grid_cells::<T>(&[nx, total_time_slots])?;
        let mixed_xi = params.mixing_factor * params.vol_of_vol;
        let pure_lv = mixed_xi.val() == 0.0 && !mixed_xi.has_nonzero_derivative_lanes();
        let lv0 = local_vol.local_vol(0.0, params.spot)?;
        if !lv0.all_lanes_finite() || lv0.val() <= 0.0 {
            return Err(FxSlvAdiError::InvalidInput(
                "non-positive local vol at spot",
            ));
        }

        let (x0_v, v0_v, k_v, th_v) = (
            params.spot.val().ln(),
            params.v0.val(),
            params.kappa.val(),
            params.theta.val(),
        );
        let carry_pad =
            (((params.r_dom.val() - params.r_for.val()) * expiry).abs() - 0.15).max(0.0);
        let v_ref = v0_v.max(th_v).max(lv0.val() * lv0.val());
        let half_x = (6.5 * v_ref.sqrt() * expiry.sqrt() + carry_pad).max(0.65);
        let x_nodes = SinhGrid1D::new(
            nx,
            x0_v - half_x,
            x0_v + half_x,
            x0_v,
            (0.18 * v_ref.sqrt() * expiry.sqrt()).max(0.05),
        )
        .nodes;
        let spot_nodes: Vec<f64> = x_nodes.iter().map(|&x| x.exp()).collect();
        let dx = dual_cell_widths(&x_nodes);
        let dx_t: Vec<T> = dx.iter().map(|&w| T::from_f64(w)).collect();

        let (v_lo, v_hi) = cir_variance_bounds(v0_v, k_v, th_v, mixed_xi.val(), expiry, pure_lv);
        let z0_v = v0_v.ln();
        let z_nodes = SinhGrid1D::new(
            nv,
            v_lo.ln(),
            v_hi.ln(),
            z0_v,
            (0.15 * (v_hi.ln() - v_lo.ln())).max(0.5),
        )
        .nodes;
        let mut dz: Vec<T> = dual_cell_widths(&z_nodes)
            .into_iter()
            .map(T::from_f64)
            .collect();
        if !pure_lv && mixed_xi.val() > 1e-12 {
            // Exact semi-infinite left-tail capacity \int_{-\infty}^{z_0} e^{\alpha(z-z_0)} dz = 1/\alpha
            // kept live in `T` so AD tangents w.r.t. (kappa, theta, vol_of_vol, mixing_factor) are preserved.
            let alpha = (params.kappa * params.theta * 2.0) / (mixed_xi * mixed_xi);
            if alpha.val() > 0.0 && alpha.all_lanes_finite() {
                dz[0] += (T::one() / alpha).min_val(T::from_f64(50.0));
            }
        }
        let v_nodes: Vec<f64> = z_nodes.iter().map(|&z| z.exp()).collect();
        let mesh = FpMesh {
            x: x_nodes,
            spot: spot_nodes,
            dx,
            dx_t,
            z: z_nodes,
            dz,
            v: v_nodes,
        };

        let l0 = (lv0 / params.v0.sqrt())
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(50.0));
        let dx0 = mesh.dx[mesh.x.partition_point(|&xi| xi < x0_v).clamp(1, nx - 2)];
        let dz0 = mesh.dz[mesh.z.partition_point(|&zj| zj < z0_v).clamp(1, nv - 2)].val();
        let dt_base = expiry / nt as f64;
        let t1_x = 1.6 * (dx0 / (l0.val() * v0_v.sqrt()).max(1e-4)).powi(2);
        let t1_z = if pure_lv {
            0.0
        } else {
            1.6 * (dz0 / (mixed_xi.val().max(1e-4) / v0_v.sqrt()).max(1e-4)).powi(2)
        };
        let t1 = t1_x.max(t1_z).clamp(2e-4 * expiry, 0.35 * dt_base);

        let rann = cfg.rannacher_steps;
        let mut times = Vec::with_capacity(total_time_slots);
        times.extend([0.0, t1]);
        if rann == 0 {
            if dt_base > t1 + 1e-12 && dt_base < expiry {
                times.push(dt_base);
            }
        } else {
            for s_idx in 1..=rann {
                let ts = t1 + (s_idx as f64 / rann as f64) * (dt_base - t1);
                if ts > *times.last().unwrap() + 1e-12 && ts < expiry {
                    times.push(ts);
                }
            }
        }
        for m in 2..=nt {
            let tm = if m == nt { expiry } else { m as f64 * dt_base };
            if tm > *times.last().unwrap() + 1e-12 {
                times.push(tm);
            }
        }

        let exact_ev =
            |t_val: f64| params.theta + (params.v0 - params.theta) * (-params.kappa * t_val).exp();
        if pure_lv {
            return calibrate_pure_local_vol_fp(
                params, expiry, local_vol, times, mesh, dx0, rann, exact_ev,
            );
        }

        // Short-time correlated bivariate Gaussian initialization at t1 in (x, z = ln v).
        let mut p = vec![T::zero(); n2];
        let carry = params.r_dom - params.r_for;
        let mean_x1 = params.spot.ln() + (carry - l0 * l0 * params.v0 * 0.5) * t1;
        let xi2 = mixed_xi * mixed_xi;
        let mean_z1 = params.v0.ln()
            + ((params.kappa * params.theta - xi2 * 0.5) / params.v0 - params.kappa) * t1;
        let raw_sd_x1 = l0 * (params.v0 * t1).sqrt();
        let raw_sd_z1 = mixed_xi * (T::from_f64(t1) / params.v0).sqrt();
        let sd_x1 = raw_sd_x1.max_val(T::from_f64(0.9 * dx0));
        let sd_z1 = raw_sd_z1.max_val(T::from_f64(0.9 * dz0));
        // Preserve exact physical covariance Cov(X, Z) = rho * raw_sd_x1 * raw_sd_z1 when
        // grid-resolution padding floors sd_x1 or sd_z1 (restoring smooth mixing_factor -> 0+ limit).
        let rho_eff = params.rho * (raw_sd_x1 / sd_x1) * (raw_sd_z1 / sd_z1);
        let om_rho2 = (T::one() - rho_eff * rho_eff).max_val(T::from_f64(1e-4));
        let mut init_mass = T::zero();
        for (i, (&xi, &dxi)) in mesh.x.iter().zip(mesh.dx.iter()).enumerate() {
            let ux = (T::from_f64(xi) - mean_x1) / sd_x1;
            for (j, (&zj, &dzj)) in mesh.z.iter().zip(mesh.dz.iter()).enumerate() {
                let uz = (T::from_f64(zj) - mean_z1) / sd_z1;
                let q = (ux * ux - rho_eff * ux * uz * 2.0 + uz * uz) / (om_rho2 * 2.0);
                let val = if q.val() > 700.0 {
                    T::zero()
                } else {
                    (-q).exp()
                };
                p[i * nv + j] = val;
                init_mass += val * dzj * dxi;
            }
        }
        if !(init_mass.val() > 0.0 && init_mass.all_lanes_finite()) {
            return Err(FxSlvAdiError::CalibrationFailed(
                "Gaussian initialization failed",
            ));
        }
        let inv_init = T::one() / init_mass;
        for val in &mut p {
            *val *= inv_init;
        }

        let mut leverage_slices = Vec::with_capacity(times.len());
        let (mut slice_masses, mut slice_variance_means, mut slice_cir_means) = (
            Vec::with_capacity(times.len() - 1),
            Vec::with_capacity(times.len() - 1),
            Vec::with_capacity(times.len() - 1),
        );
        let inv_sqrt_v0 = T::one() / params.v0.sqrt();
        let mut lev0 = Vec::with_capacity(nx);
        for &s in &mesh.spot {
            let lv_i = local_vol
                .local_vol(0.0, T::from_f64(s))?
                .max_val(T::from_f64(1e-6));
            lev0.push(
                (lv_i * inv_sqrt_v0)
                    .max_val(T::from_f64(0.01))
                    .min_val(T::from_f64(50.0)),
            );
        }
        leverage_slices.push(lev0);

        let (mut lev_curr, mut lev_mid) = (vec![l0; nx], vec![l0; nx]);
        let (mut cond_var, mut marg_x) = (vec![params.v0; nx], vec![T::zero(); nx]);
        let cir_t1 = exact_ev(t1);
        let (m1, ev1) = compute_leverage(
            &p,
            &mesh,
            t1,
            cir_t1,
            cfg.leverage_prob_eps,
            local_vol,
            &mut lev_curr,
            &mut cond_var,
            &mut marg_x,
        )?;
        leverage_slices.push(lev_curr.clone());
        slice_masses.push(m1);
        slice_variance_means.push(ev1);
        slice_cir_means.push(cir_t1);

        let mut adi = AdiWorkspace2D::new(n2);
        let mut pn = vec![T::zero(); n2];
        let n_max = nx.max(nv);
        let (mut op_x, mut op_z) = (TridiagOp1D::new(nx), TridiagOp1D::new(nv));
        let (mut drift, mut diff) = (vec![T::zero(); n_max], vec![T::zero(); n_max]);
        let (mut col_in, mut col_out, mut c_sc) = (
            vec![T::zero(); nx],
            vec![T::zero(); nx],
            vec![T::zero(); n_max],
        );
        let pc_iters = cfg.predictor_corrector_steps.max(1);

        for m in 2..times.len() {
            let (t_prev, t_curr) = (times[m - 1], times[m]);
            let h = t_curr - t_prev;
            let lev_prev = &leverage_slices[m - 1];
            pn.copy_from_slice(&p);

            for pc in 0..pc_iters {
                let t_probe = if pc == 0 {
                    0.5 * (t_prev + t_curr)
                } else {
                    t_curr
                };
                compute_leverage(
                    &pn,
                    &mesh,
                    t_probe,
                    exact_ev(t_probe),
                    cfg.leverage_prob_eps,
                    local_vol,
                    &mut lev_curr,
                    &mut cond_var,
                    &mut marg_x,
                )?;
                for i in 0..nx {
                    lev_mid[i] = (lev_prev[i] + lev_curr[i]) * 0.5;
                }
                let use_rann = m < 2 + rann;
                let mut step_ops = FpSlvStepOps {
                    mesh: &mesh,
                    params,
                    mixed_xi,
                    lev_stage0: if use_rann { &lev_mid } else { lev_prev },
                    lev_curr: &lev_curr,
                    op_x: &mut op_x,
                    op_z: &mut op_z,
                    drift: &mut drift,
                    diff: &mut diff,
                    col_in: &mut col_in,
                    col_out: &mut col_out,
                    c_sc: &mut c_sc,
                };
                adi.step_into(&p, &mut pn, h, use_rann, &mut step_ops);
            }

            let mut raw_mass = T::zero();
            let mut mass = T::zero();
            for (i, &dxi) in mesh.dx.iter().enumerate() {
                for (j, &dzj) in mesh.dz.iter().enumerate() {
                    let idx = i * nv + j;
                    raw_mass += pn[idx] * dzj * dxi;
                    let val = pn[idx].max_val(T::zero());
                    pn[idx] = val;
                    mass += val * dzj * dxi;
                }
            }
            if !(mass.val() > 0.0 && mass.all_lanes_finite() && raw_mass.all_lanes_finite()) {
                return Err(FxSlvAdiError::CalibrationFailed(
                    "Fokker-Planck mass collapsed",
                ));
            }
            let inv_m = T::one() / mass;
            for val in &mut pn {
                *val *= inv_m;
            }
            let cir_curr = exact_ev(t_curr);
            let (_sm, raw_ev) = compute_leverage(
                &pn,
                &mesh,
                t_curr,
                cir_curr,
                cfg.leverage_prob_eps,
                local_vol,
                &mut lev_curr,
                &mut cond_var,
                &mut marg_x,
            )?;
            p.copy_from_slice(&pn);
            leverage_slices.push(lev_curr.clone());
            // Record pre-clipping conservative ADI mass so slice_masses reports genuine conservation.
            slice_masses.push(raw_mass);
            slice_variance_means.push(raw_ev);
            slice_cir_means.push(cir_curr);
        }

        let mut total_mass = T::zero();
        for (i, &dxi) in mesh.dx.iter().enumerate() {
            for (j, &dzj) in mesh.dz.iter().enumerate() {
                total_mass += p[i * nv + j] * dzj * dxi;
            }
        }
        if !total_mass.all_lanes_finite()
            || p.iter().any(|x| !x.all_lanes_finite())
            || leverage_slices
                .iter()
                .flatten()
                .any(|x| !x.all_lanes_finite())
        {
            return Err(FxSlvAdiError::NonFiniteOutput);
        }
        let dz_f64: Vec<f64> = mesh.dz.iter().map(|d| d.val()).collect();
        Ok(FxSlvAdiCalibration {
            params: *params,
            expiry,
            times,
            log_spot_grid: mesh.x,
            spot_grid: mesh.spot,
            dx: mesh.dx,
            z_grid: mesh.z,
            dz: dz_f64,
            v_grid: mesh.v,
            leverage_slices,
            terminal_density_xz: p,
            marginal_log_spot_density: marg_x,
            conditional_variance_terminal: cond_var,
            slice_masses,
            slice_variance_means,
            slice_cir_means,
            total_mass,
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn calibrate_pure_local_vol_fp<T: Real, LV: FxLocalVolSource<T>>(
    params: &FxSlvHestonParams<T>,
    expiry: f64,
    local_vol: &LV,
    times: Vec<f64>,
    mesh: FpMesh<T>,
    dx0: f64,
    rann: usize,
    exact_ev: impl Fn(f64) -> T,
) -> Result<FxSlvAdiCalibration<T>, FxSlvAdiError> {
    let (nx, nv) = (mesh.x.len(), mesh.z.len());
    let carry = params.r_dom - params.r_for;
    let eval_lv = |t_val: f64, ev: T| -> Result<(Vec<T>, Vec<T>), FxSlvAdiError> {
        let inv_s = T::one() / ev.max_val(T::from_f64(1e-12)).sqrt();
        let (mut lv, mut lev) = (Vec::with_capacity(nx), Vec::with_capacity(nx));
        for &s in &mesh.spot {
            let sig = local_vol
                .local_vol(t_val, T::from_f64(s))?
                .max_val(T::from_f64(1e-6));
            lv.push(sig);
            lev.push(sig * inv_s);
        }
        Ok((lv, lev))
    };

    let mut leverage_slices = Vec::with_capacity(times.len());
    let (mut slice_masses, mut slice_variance_means, mut slice_cir_means) = (
        Vec::with_capacity(times.len() - 1),
        Vec::with_capacity(times.len() - 1),
        Vec::with_capacity(times.len() - 1),
    );
    leverage_slices.push(eval_lv(0.0, params.v0)?.1);
    let (t1, ev1) = (times[1], exact_ev(times[1]));
    let (mut lv_prev, lev1) = eval_lv(t1, ev1)?;
    leverage_slices.push(lev1);

    let sig0 = local_vol
        .local_vol(0.0, params.spot)?
        .max_val(T::from_f64(1e-6));
    let mean_x1 = params.spot.ln() + (carry - sig0 * sig0 * 0.5) * t1;
    let sd_x1 = (sig0 * t1.sqrt()).max_val(T::from_f64(0.9 * dx0));
    let mut px = vec![T::zero(); nx];
    let mut m_init = T::zero();
    for (i, (&xi, &dxi)) in mesh.x.iter().zip(mesh.dx.iter()).enumerate() {
        let u = (T::from_f64(xi) - mean_x1) / sd_x1;
        let q = u * u * 0.5;
        px[i] = if q.val() > 700.0 {
            T::zero()
        } else {
            (-q).exp()
        };
        m_init += px[i] * dxi;
    }
    if !(m_init.val() > 0.0 && m_init.all_lanes_finite()) {
        return Err(FxSlvAdiError::CalibrationFailed(
            "Fokker-Planck mass collapsed",
        ));
    }
    let inv_m = T::one() / m_init;
    for val in &mut px {
        *val *= inv_m;
    }
    slice_masses.push(T::one());
    slice_variance_means.push(ev1);
    slice_cir_means.push(ev1);

    let (mut op_prev, mut op_curr) = (TridiagOp1D::new(nx), TridiagOp1D::new(nx));
    let (mut drift, mut diff) = (vec![T::zero(); nx], vec![T::zero(); nx]);
    let (mut a_px, mut rhs, mut px_next, mut c_sc) = (
        vec![T::zero(); nx],
        vec![T::zero(); nx],
        vec![T::zero(); nx],
        vec![T::zero(); nx],
    );

    for m in 2..times.len() {
        let h = times[m] - times[m - 1];
        let ev_curr = exact_ev(times[m]);
        let (lv_curr, lev_curr) = eval_lv(times[m], ev_curr)?;
        for (i, &sig) in lv_prev.iter().enumerate() {
            let d = sig * sig;
            (diff[i], drift[i]) = (d, carry - d * 0.5);
        }
        build_conservative_fp_1d(&mesh.x, &mesh.dx_t, &drift, &diff, &mut op_prev);
        for (i, &sig) in lv_curr.iter().enumerate() {
            let d = sig * sig;
            (diff[i], drift[i]) = (d, carry - d * 0.5);
        }
        build_conservative_fp_1d(&mesh.x, &mesh.dx_t, &drift, &diff, &mut op_curr);
        if m < 2 + rann {
            op_curr.solve_implicit(&px, h, &mut px_next, &mut c_sc);
        } else {
            op_prev.apply_into(&px, &mut a_px);
            for i in 0..nx {
                rhs[i] = px[i] + a_px[i] * (0.5 * h);
            }
            op_curr.solve_implicit(&rhs, 0.5 * h, &mut px_next, &mut c_sc);
        }
        let mut raw_mass = T::zero();
        let mut mass = T::zero();
        for (i, &dxi) in mesh.dx.iter().enumerate() {
            raw_mass += px_next[i] * dxi;
            px_next[i] = px_next[i].max_val(T::zero());
            mass += px_next[i] * dxi;
        }
        if !(mass.val() > 0.0 && mass.all_lanes_finite() && raw_mass.all_lanes_finite()) {
            return Err(FxSlvAdiError::CalibrationFailed(
                "Fokker-Planck mass collapsed",
            ));
        }
        let inv = T::one() / mass;
        for val in &mut px_next {
            *val *= inv;
        }
        px.copy_from_slice(&px_next);
        lv_prev = lv_curr;
        leverage_slices.push(lev_curr);
        slice_masses.push(raw_mass);
        slice_variance_means.push(ev_curr);
        slice_cir_means.push(ev_curr);
    }

    let ev_term = exact_ev(expiry);
    let j0 = mesh
        .v
        .partition_point(|&vj| vj <= ev_term.val())
        .saturating_sub(1)
        .min(nv - 2);
    let w1 = ((ev_term - mesh.v[j0]) / (mesh.v[j0 + 1] - mesh.v[j0]))
        .max_val(T::zero())
        .min_val(T::one());
    let w0 = T::one() - w1;
    let mut terminal_density_xz = vec![T::zero(); nx * nv];
    let mut total_mass = T::zero();
    for (i, &dxi) in mesh.dx.iter().enumerate() {
        let (p0, p1) = (px[i] * w0 / mesh.dz[j0], px[i] * w1 / mesh.dz[j0 + 1]);
        terminal_density_xz[i * nv + j0] = p0;
        terminal_density_xz[i * nv + j0 + 1] = p1;
        total_mass += (p0 * mesh.dz[j0] + p1 * mesh.dz[j0 + 1]) * dxi;
    }
    if !total_mass.all_lanes_finite()
        || terminal_density_xz.iter().any(|x| !x.all_lanes_finite())
        || leverage_slices
            .iter()
            .flatten()
            .any(|x| !x.all_lanes_finite())
    {
        return Err(FxSlvAdiError::NonFiniteOutput);
    }
    let dz_f64: Vec<f64> = mesh.dz.iter().map(|d| d.val()).collect();
    Ok(FxSlvAdiCalibration {
        params: *params,
        expiry,
        times,
        log_spot_grid: mesh.x,
        spot_grid: mesh.spot,
        dx: mesh.dx,
        z_grid: mesh.z,
        dz: dz_f64,
        v_grid: mesh.v,
        leverage_slices,
        terminal_density_xz,
        marginal_log_spot_density: px,
        conditional_variance_terminal: vec![ev_term; nx],
        slice_masses,
        slice_variance_means,
        slice_cir_means,
        total_mass,
    })
}

// =============================================================================
// Shared Backward 2D Heston-SLV / 1D Local-Vol ADI Stepper
// =============================================================================

#[derive(Clone, Copy)]
enum BwdXBoundary<T: Real> {
    Dirichlet(T),
    FreeZeroGamma,
}

#[inline]
fn sinh_upwind_stencil<T: Real>(
    g: &SinhGrid1D,
    i: usize,
    mu: T,
    diff: T,
    reaction: T,
) -> (T, T, T) {
    let lo_c = mu * g.first_minus[i] + diff * g.second_minus[i];
    let up_c = mu * g.first_plus[i] + diff * g.second_plus[i];
    if lo_c.val() >= 0.0 && up_c.val() >= 0.0 {
        let diag_c = mu * g.first_zero[i] + diff * g.second_zero[i] - reaction;
        (lo_c, diag_c, up_c)
    } else if mu.val() >= 0.0 {
        let inv_hp = 1.0 / (g.nodes[i + 1] - g.nodes[i]);
        let lo = diff * g.second_minus[i];
        let up = diff * g.second_plus[i] + mu * inv_hp;
        let diag = diff * g.second_zero[i] - mu * inv_hp - reaction;
        (lo, diag, up)
    } else {
        let inv_hm = 1.0 / (g.nodes[i] - g.nodes[i - 1]);
        let lo = diff * g.second_minus[i] - mu * inv_hm;
        let up = diff * g.second_plus[i];
        let diag = diff * g.second_zero[i] + mu * inv_hm - reaction;
        (lo, diag, up)
    }
}

fn set_x_boundary_rows<T: Real>(
    op: &mut TridiagOp1D<T>,
    bc: (BwdXBoundary<T>, BwdXBoundary<T>),
    carry: T,
    r_kill: T,
    s_ratio_lo: f64,
    s_ratio_hi: f64,
) {
    let last = op.diag.len() - 1;
    match bc.0 {
        BwdXBoundary::Dirichlet(_) => {
            (op.lower[0], op.diag[0], op.upper[0]) = (T::zero(), T::zero(), T::zero())
        }
        BwdXBoundary::FreeZeroGamma => {
            if carry.val() >= 0.0 {
                let c = carry * s_ratio_lo;
                (op.lower[0], op.diag[0], op.upper[0]) = (T::zero(), -c - r_kill, c);
            } else {
                // M-matrix-safe outflow closure at S_min << K: dV/dtau = -r_dom * V.
                (op.lower[0], op.diag[0], op.upper[0]) = (T::zero(), -r_kill, T::zero());
            }
        }
    }
    match bc.1 {
        BwdXBoundary::Dirichlet(_) => {
            (op.lower[last], op.diag[last], op.upper[last]) = (T::zero(), T::zero(), T::zero())
        }
        BwdXBoundary::FreeZeroGamma => {
            if carry.val() <= 0.0 {
                let c = carry * s_ratio_hi;
                (op.lower[last], op.diag[last], op.upper[last]) = (-c, c - r_kill, T::zero());
            } else {
                // O(1) asymptotic closure at S_max >> K: (a1 + a2)[last] = (carry - r_dom) * V = -r_for * V.
                (op.lower[last], op.diag[last], op.upper[last]) =
                    (T::zero(), carry - r_kill, T::zero());
            }
        }
    }
}

struct BwdSlvStepOps<'a, T: Real> {
    xg: &'a SinhGrid1D,
    vg: &'a SinhGrid1D,
    r_dom: T,
    carry: T,
    rho_xi: T,
    s_ratio_lo: f64,
    s_ratio_hi: f64,
    bc: (BwdXBoundary<T>, BwdXBoundary<T>),
    lev_phys: &'a [T],
    lev_next: &'a [T],
    op_v: &'a TridiagOp1D<T>,
    op_x: &'a mut TridiagOp1D<T>,
    col_rhs: &'a mut [T],
    col_sol: &'a mut [T],
    c_sc: &'a mut [T],
}

impl<T: Real> AdiOps2D<T> for BwdSlvStepOps<'_, T> {
    fn apply(&mut self, is_corr: bool, u: &[T], a0: &mut [T], a1: &mut [T], a2: &mut [T]) {
        let (nx, nv) = (self.xg.nodes.len(), self.vg.nodes.len());
        let lev = if is_corr {
            self.lev_next
        } else {
            self.lev_phys
        };
        let half_r = self.r_dom * 0.5;
        a0.fill(T::zero());
        a1.fill(T::zero());
        a2.fill(T::zero());
        if matches!(self.bc.0, BwdXBoundary::FreeZeroGamma) {
            if self.carry.val() >= 0.0 {
                let c = self.carry * self.s_ratio_lo;
                for j in 0..nv {
                    a1[j] = c * (u[nv + j] - u[j]) - half_r * u[j];
                }
            } else {
                for j in 0..nv {
                    a1[j] = -half_r * u[j];
                }
            }
            self.op_v.apply_into(&u[0..nv], &mut a2[0..nv]);
        }
        if matches!(self.bc.1, BwdXBoundary::FreeZeroGamma) {
            let (base, prev) = ((nx - 1) * nv, (nx - 2) * nv);
            if self.carry.val() <= 0.0 {
                let c = self.carry * self.s_ratio_hi;
                for j in 0..nv {
                    a1[base + j] = c * (u[base + j] - u[prev + j]) - half_r * u[base + j];
                }
            } else {
                let diag_hi = self.carry - half_r;
                for j in 0..nv {
                    a1[base + j] = diag_hi * u[base + j];
                }
            }
            self.op_v
                .apply_into(&u[base..base + nv], &mut a2[base..base + nv]);
        }
        let has_cross = self.rho_xi.val().abs() > 0.0 || self.rho_xi.has_nonzero_derivative_lanes();
        for i in 1..nx - 1 {
            let (l_i, l2, row) = (lev[i], lev[i] * lev[i], i * nv);
            let xa = [
                self.xg.first_minus[i],
                self.xg.first_zero[i],
                self.xg.first_plus[i],
            ];
            self.op_v
                .apply_into(&u[row..row + nv], &mut a2[row..row + nv]);
            for (j, &v) in self.vg.nodes.iter().enumerate() {
                let (id, hv) = (row + j, l2 * (0.5 * v));
                let mu = self.carry - hv;
                let (lo_x, diag_x, up_x) = sinh_upwind_stencil(self.xg, i, mu, hv, half_r);
                a1[id] = lo_x * u[(i - 1) * nv + j] + diag_x * u[id] + up_x * u[(i + 1) * nv + j];
                if has_cross && j > 0 && j < nv - 1 {
                    let va = [
                        self.vg.first_minus[j],
                        self.vg.first_zero[j],
                        self.vg.first_plus[j],
                    ];
                    let mut acc = T::zero();
                    for (di, &wx) in xa.iter().enumerate() {
                        let rdi = (i + di - 1) * nv;
                        for (dj, &wv) in va.iter().enumerate() {
                            acc += u[rdi + j + dj - 1] * (wx * wv);
                        }
                    }
                    a0[id] = self.rho_xi * l_i * v * acc;
                }
            }
        }
    }

    fn sweep_1(&mut self, rhs: &[T], out: &mut [T], s: f64) {
        let (nx, nv, half_r) = (self.xg.nodes.len(), self.vg.nodes.len(), self.r_dom * 0.5);
        set_x_boundary_rows(
            self.op_x,
            self.bc,
            self.carry,
            half_r,
            self.s_ratio_lo,
            self.s_ratio_hi,
        );
        for (j, &v) in self.vg.nodes.iter().enumerate() {
            self.col_rhs[0] = match self.bc.0 {
                BwdXBoundary::Dirichlet(val) => val,
                BwdXBoundary::FreeZeroGamma => rhs[j],
            };
            for i in 1..nx - 1 {
                let hv = self.lev_next[i] * self.lev_next[i] * (0.5 * v);
                let mu = self.carry - hv;
                let (lo_x, diag_x, up_x) = sinh_upwind_stencil(self.xg, i, mu, hv, half_r);
                self.op_x.lower[i] = lo_x;
                self.op_x.diag[i] = diag_x;
                self.op_x.upper[i] = up_x;
                self.col_rhs[i] = rhs[i * nv + j];
            }
            self.col_rhs[nx - 1] = match self.bc.1 {
                BwdXBoundary::Dirichlet(val) => val,
                BwdXBoundary::FreeZeroGamma => rhs[(nx - 1) * nv + j],
            };
            self.op_x
                .solve_implicit(self.col_rhs, s, self.col_sol, &mut self.c_sc[..nx]);
            for i in 0..nx {
                out[i * nv + j] = self.col_sol[i];
            }
        }
    }

    fn sweep_2(&mut self, rhs: &[T], out: &mut [T], s: f64) {
        let (nx, nv) = (self.xg.nodes.len(), self.vg.nodes.len());
        let i0 = match self.bc.0 {
            BwdXBoundary::Dirichlet(val) => {
                out[0..nv].fill(val);
                1
            }
            BwdXBoundary::FreeZeroGamma => 0,
        };
        let i1 = match self.bc.1 {
            BwdXBoundary::Dirichlet(val) => {
                out[(nx - 1) * nv..nx * nv].fill(val);
                nx - 1
            }
            BwdXBoundary::FreeZeroGamma => nx,
        };
        for i in i0..i1 {
            self.op_v.solve_implicit(
                &rhs[i * nv..(i + 1) * nv],
                s,
                &mut out[i * nv..(i + 1) * nv],
                &mut self.c_sc[..nv],
            );
        }
    }
}

struct BwdSlvStepper<T: Real> {
    xg: SinhGrid1D,
    spot_nodes: Vec<f64>,
    vg: SinhGrid1D,
    pure_lv: bool,
    r_dom: T,
    r_for: T,
    kappa: T,
    theta: T,
    mixed_xi: T,
    rho: T,
    op_x: TridiagOp1D<T>,
    op_x_phys: TridiagOp1D<T>,
    op_v: TridiagOp1D<T>,
    adi: AdiWorkspace2D<T>,
    lev_phys: Vec<T>,
    lev_next: Vec<T>,
    ev_phys_1d: Vec<T>,
    ev_next_1d: Vec<T>,
    col_rhs: Vec<T>,
    col_sol: Vec<T>,
    lu_1d: Vec<T>,
    c_scratch: Vec<T>,
}

impl<T: Real> BwdSlvStepper<T> {
    fn new(cal: &FxSlvAdiCalibration<T>, eval_v0: T, xg: SinhGrid1D, nv_in: usize) -> Self {
        let p = &cal.params;
        let mixed_xi = p.mixing_factor * p.vol_of_vol;
        let pure_lv = mixed_xi.val() == 0.0 && !mixed_xi.has_nonzero_derivative_lanes();
        let (nx, nv) = (xg.nodes.len(), if pure_lv { 1 } else { nv_in });
        let spot_nodes: Vec<f64> = xg.nodes.iter().map(|&x| x.exp()).collect();
        let cal_v0 = p.v0.val();
        let vg = if pure_lv {
            SinhGrid1D::new(3, 0.0, 1.0, 0.5, 0.5)
        } else {
            let v_max = (*cal.v_grid.last().unwrap())
                .max(cal_v0 * 6.0)
                .max(eval_v0.val() * 2.0)
                .max(0.35);
            SinhGrid1D::new(nv, 0.0, v_max, cal_v0.max(0.01), (0.12 * cal_v0).max(0.005))
        };
        let mut op_v = TridiagOp1D::new(nv);
        if !pure_lv {
            build_bwd_op_v(&vg, p.r_dom, p.kappa, p.theta, mixed_xi, &mut op_v);
        }
        Self {
            xg,
            spot_nodes,
            vg,
            pure_lv,
            r_dom: p.r_dom,
            r_for: p.r_for,
            kappa: p.kappa,
            theta: p.theta,
            mixed_xi,
            rho: p.rho,
            op_x: TridiagOp1D::new(nx),
            op_x_phys: TridiagOp1D::new(nx),
            op_v,
            adi: AdiWorkspace2D::new(if pure_lv { 0 } else { nx * nv }),
            lev_phys: vec![T::one(); nx],
            lev_next: vec![T::one(); nx],
            ev_phys_1d: vec![T::zero(); nx],
            ev_next_1d: vec![T::zero(); nx],
            col_rhs: vec![T::zero(); nx],
            col_sol: vec![T::zero(); nx],
            lu_1d: vec![T::zero(); nx],
            c_scratch: vec![T::zero(); nx.max(nv)],
        }
    }

    fn nv(&self) -> usize {
        if self.pure_lv { 1 } else { self.vg.nodes.len() }
    }

    fn prepare_time_step(
        &mut self,
        cal: &FxSlvAdiCalibration<T>,
        eval_v0: T,
        t_phys: f64,
        t_next: f64,
    ) {
        for (i, &s) in self.spot_nodes.iter().enumerate() {
            self.lev_phys[i] = cal.leverage(t_phys, s);
            self.lev_next[i] = cal.leverage(t_next, s);
        }
        if self.pure_lv {
            let vp = self.theta + (eval_v0 - self.theta) * (-self.kappa * t_phys).exp();
            let vn = self.theta + (eval_v0 - self.theta) * (-self.kappa * t_next).exp();
            for i in 0..self.spot_nodes.len() {
                self.ev_phys_1d[i] = self.lev_phys[i] * self.lev_phys[i] * vp;
                self.ev_next_1d[i] = self.lev_next[i] * self.lev_next[i] * vn;
            }
        }
    }

    fn step_plane(
        &mut self,
        u: &mut [T],
        h: f64,
        is_rann: bool,
        bc: (BwdXBoundary<T>, BwdXBoundary<T>),
    ) {
        let nx = self.xg.nodes.len();
        let carry = self.r_dom - self.r_for;
        let s_lo = self.spot_nodes[0] / (self.spot_nodes[1] - self.spot_nodes[0]);
        let s_hi = self.spot_nodes[nx - 1] / (self.spot_nodes[nx - 1] - self.spot_nodes[nx - 2]);

        if self.pure_lv {
            let build_1d = |ev: &[T], op: &mut TridiagOp1D<T>| {
                set_x_boundary_rows(op, bc, carry, self.r_dom, s_lo, s_hi);
                for i in 1..nx - 1 {
                    let hv = ev[i] * 0.5;
                    let mu = carry - hv;
                    let (lo_x, diag_x, up_x) = sinh_upwind_stencil(&self.xg, i, mu, hv, self.r_dom);
                    op.lower[i] = lo_x;
                    op.diag[i] = diag_x;
                    op.upper[i] = up_x;
                }
            };
            build_1d(&self.ev_next_1d, &mut self.op_x);
            if is_rann {
                self.col_rhs.copy_from_slice(u);
            } else {
                build_1d(&self.ev_phys_1d, &mut self.op_x_phys);
                self.op_x_phys.apply_into(u, &mut self.lu_1d);
                for i in 0..nx {
                    self.col_rhs[i] = u[i] + self.lu_1d[i] * (0.5 * h);
                }
            }
            if let BwdXBoundary::Dirichlet(v) = bc.0 {
                self.col_rhs[0] = v;
            }
            if let BwdXBoundary::Dirichlet(v) = bc.1 {
                self.col_rhs[nx - 1] = v;
            }
            self.op_x.solve_implicit(
                &self.col_rhs,
                if is_rann { h } else { 0.5 * h },
                u,
                &mut self.c_scratch[..nx],
            );
            if let BwdXBoundary::Dirichlet(v) = bc.0 {
                u[0] = v;
            }
            if let BwdXBoundary::Dirichlet(v) = bc.1 {
                u[nx - 1] = v;
            }
            return;
        }

        let mut ops = BwdSlvStepOps {
            xg: &self.xg,
            vg: &self.vg,
            r_dom: self.r_dom,
            carry,
            rho_xi: self.rho * self.mixed_xi,
            s_ratio_lo: s_lo,
            s_ratio_hi: s_hi,
            bc,
            lev_phys: &self.lev_phys,
            lev_next: &self.lev_next,
            op_v: &self.op_v,
            op_x: &mut self.op_x,
            col_rhs: &mut self.col_rhs,
            col_sol: &mut self.col_sol,
            c_sc: &mut self.c_scratch,
        };
        self.adi.step_in_place(u, h, is_rann, &mut ops);
    }

    fn read_plane(&self, plane: &[T], eval_spot: T, eval_v0: T) -> (T, T, T, T) {
        if self.pure_lv {
            let (v, d1, d2) = interp_quadratic_1d_derivs(&self.xg.nodes, plane, eval_spot.ln());
            (v, d1, d2, T::zero())
        } else {
            interp_quadratic_2d_with_derivs(
                &self.xg.nodes,
                &self.vg.nodes,
                plane,
                eval_spot.ln(),
                eval_v0,
            )
        }
    }
}

fn build_bwd_op_v<T: Real>(
    vg: &SinhGrid1D,
    r_dom: T,
    kappa: T,
    theta: T,
    mixed_xi: T,
    op_v: &mut TridiagOp1D<T>,
) {
    let (nv, half_r, half_xi2) = (vg.nodes.len(), r_dom * 0.5, mixed_xi * mixed_xi * 0.5);
    let (dv0, mu0) = (vg.nodes[1] - vg.nodes[0], kappa * (theta - vg.nodes[0]));
    op_v.lower[0] = T::zero();
    (op_v.diag[0], op_v.upper[0]) = if mu0.val() >= 0.0 {
        (-mu0 / dv0 - half_r, mu0 / dv0)
    } else {
        (-half_r, T::zero())
    };
    for j in 1..nv - 1 {
        let (v, mu_v) = (vg.nodes[j], kappa * (theta - vg.nodes[j]));
        (op_v.lower[j], op_v.diag[j], op_v.upper[j]) =
            sinh_upwind_stencil(vg, j, mu_v, half_xi2 * v, half_r);
    }
    let (dvm, mu_top) = (
        vg.nodes[nv - 1] - vg.nodes[nv - 2],
        kappa * (theta - vg.nodes[nv - 1]),
    );
    (op_v.lower[nv - 1], op_v.diag[nv - 1], op_v.upper[nv - 1]) = if mu_top.val() < 0.0 {
        (-mu_top / dvm, mu_top / dvm - half_r, T::zero())
    } else {
        (T::zero(), -half_r, T::zero())
    };
}

/// Grid settings for the backward 2D SLV ADI vanilla pricer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FxSlvVanillaAdiConfig {
    pub nx: usize,
    pub nv: usize,
    pub nt: usize,
}

impl Default for FxSlvVanillaAdiConfig {
    fn default() -> Self {
        Self {
            nx: 91,
            nv: 41,
            nt: 50,
        }
    }
}

/// Vanilla FX valuation and PDE/AD Greeks from the backward 2D SLV ADI pricer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxSlvVanillaAdiReport<T: Real = f64> {
    pub price: T,
    pub delta: T,
    pub gamma: T,
    pub dv0: T,
    pub min_var_delta: T,
}

pub fn try_price_fx_slv_vanilla_adi<T: Real>(
    cal: &FxSlvAdiCalibration<T>,
    strike: T,
    expiry: f64,
    is_call: bool,
    cfg: &FxSlvVanillaAdiConfig,
) -> Result<FxSlvVanillaAdiReport<T>, FxSlvAdiError> {
    try_price_fx_slv_vanilla_adi_at(
        cal,
        cal.params.spot,
        cal.params.v0,
        strike,
        expiry,
        is_call,
        cfg,
    )
}

pub fn try_price_fx_slv_vanilla_adi_at<T: Real>(
    cal: &FxSlvAdiCalibration<T>,
    eval_spot: T,
    eval_v0: T,
    strike: T,
    expiry: f64,
    is_call: bool,
    cfg: &FxSlvVanillaAdiConfig,
) -> Result<FxSlvVanillaAdiReport<T>, FxSlvAdiError> {
    TapeScope::rollback_on_err(|| {
        validate_calibration(cal)?;
        if ![eval_spot, eval_v0, strike]
            .iter()
            .all(|x| x.all_lanes_finite())
            || eval_spot.val() <= 0.0
            || eval_v0.val() <= 0.0
            || strike.val() <= 0.0
            || !expiry.is_finite()
            || expiry < 0.0
            || expiry > cal.expiry * (1.0 + 1e-8)
            || cfg.nx < 11
            || cfg.nv < 7
            || cfg.nt < 2
        {
            return Err(FxSlvAdiError::InvalidInput(
                "invalid FX SLV vanilla ADI inputs",
            ));
        }
        checked_grid_cells::<T>(&[cfg.nx, cfg.nv])?;
        if expiry == 0.0 {
            let intrinsic = if is_call {
                (eval_spot - strike).max_val(T::zero())
            } else {
                (strike - eval_spot).max_val(T::zero())
            };
            let delta = if is_call {
                if eval_spot.val() > strike.val() {
                    T::one()
                } else {
                    T::zero()
                }
            } else if eval_spot.val() < strike.val() {
                -T::one()
            } else {
                T::zero()
            };
            return Ok(FxSlvVanillaAdiReport {
                price: intrinsic,
                delta,
                gamma: T::zero(),
                dv0: T::zero(),
                min_var_delta: delta,
            });
        }

        let p = &cal.params;
        let (cal_x0, strike_x, eval_x) =
            (p.spot.val().ln(), strike.val().ln(), eval_spot.val().ln());
        let span_x = (*cal.log_spot_grid.last().unwrap() - cal.log_spot_grid[0]) * 0.5;
        let x_min = cal_x0.min(eval_x.min(strike_x) + 0.25) - span_x;
        let x_max = cal_x0.max(eval_x.max(strike_x) - 0.25) + span_x;
        let focus_x = if (strike_x - cal_x0).abs() <= 0.35 {
            cal_x0
        } else {
            strike_x
        };
        let xg = SinhGrid1D::new(
            cfg.nx,
            x_min,
            x_max,
            focus_x.clamp(x_min + 1e-4, x_max - 1e-4),
            0.20,
        );

        let mut stepper = BwdSlvStepper::new(cal, eval_v0, xg, cfg.nv);
        let (nx, nv) = (cfg.nx, stepper.nv());
        let mut u = vec![T::zero(); nx * nv];
        for i in 0..nx {
            let s = stepper.spot_nodes[i];
            let pay = if i == 0 || i == nx - 1 {
                if is_call {
                    (T::from_f64(s) - strike).max_val(T::zero())
                } else {
                    (strike - T::from_f64(s)).max_val(T::zero())
                }
            } else {
                let h_s = (s - stepper.spot_nodes[i - 1])
                    .min(stepper.spot_nodes[i + 1] - s)
                    .max(f64::MIN_POSITIVE);
                let (sl, sr) = (s - 0.5 * h_s, s + 0.5 * h_s);
                if is_call {
                    if strike.val() <= sl {
                        T::from_f64(s) - strike
                    } else if strike.val() >= sr {
                        T::zero()
                    } else {
                        let d = T::from_f64(sr) - strike;
                        d * d / (2.0 * h_s)
                    }
                } else if strike.val() >= sr {
                    strike - T::from_f64(s)
                } else if strike.val() <= sl {
                    T::zero()
                } else {
                    let d = strike - T::from_f64(sl);
                    d * d / (2.0 * h_s)
                }
            };
            u[i * nv..(i + 1) * nv].fill(pay);
        }

        let dt = expiry / cfg.nt as f64;
        let mut t_phys = expiry;
        for step_idx in 0..=cfg.nt {
            let (h, is_rann) = if step_idx < 2 {
                (0.5 * dt, true)
            } else {
                (dt, false)
            };
            let t_next = (t_phys - h).max(0.0);
            let tau = expiry - t_next;
            let (df_d, df_f) = ((-p.r_dom * tau).exp(), (-p.r_for * tau).exp());
            let bc = (
                BwdXBoundary::Dirichlet(if is_call {
                    T::zero()
                } else {
                    (strike * df_d - df_f * stepper.spot_nodes[0]).max_val(T::zero())
                }),
                BwdXBoundary::Dirichlet(if is_call {
                    (df_f * stepper.spot_nodes[nx - 1] - strike * df_d).max_val(T::zero())
                } else {
                    T::zero()
                }),
            );
            stepper.prepare_time_step(cal, eval_v0, t_phys, t_next);
            stepper.step_plane(&mut u, h, is_rann, bc);
            t_phys = t_next;
        }

        let (price, dv_dx, d2v_dx2, dv0) = stepper.read_plane(&u, eval_spot, eval_v0);
        let delta = dv_dx / eval_spot;
        let gamma = (d2v_dx2 - dv_dx) / (eval_spot * eval_spot);
        let l_spot = cal.leverage_real(0.0, eval_spot).max_val(T::from_f64(1e-6));
        let min_var_delta =
            delta + (p.rho * p.mixing_factor * p.vol_of_vol / (l_spot * eval_spot)) * dv0;
        if ![price, delta, gamma, dv0, min_var_delta]
            .iter()
            .all(|x| x.all_lanes_finite())
        {
            return Err(FxSlvAdiError::NonFiniteOutput);
        }
        Ok(FxSlvVanillaAdiReport {
            price,
            delta,
            gamma,
            dv0,
            min_var_delta,
        })
    })
}

/// Sticky-delta vs Heston-SLV dynamical vanilla delta diagnostic at a single mixing factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxSlvStickyDeltaDiagnostic<T: Real = f64> {
    pub mixing_factor: T,
    pub slv_price: T,
    pub market_price: T,
    pub bs_spot_delta: T,
    pub sticky_delta_spot_delta: T,
    pub slv_spot_delta: T,
    pub slv_min_var_delta: T,
    pub slv_dv0: T,
    pub smile_spot_slope: T,
}

/// Run sticky-delta vs SLV dynamical vanilla delta diagnostics across $\eta_{\text{mix}} \in [0, 1]$.
pub fn try_diagnose_fx_slv_sticky_delta<T: Real>(
    smile: &FxVannaVolgaSmile<T>,
    base_params: &FxSlvHestonParams<T>,
    strike: T,
    mixing_factors: &[T],
    cal_cfg: &FxSlvAdiCalibrationConfig,
    pricer_cfg: &FxSlvVanillaAdiConfig,
) -> Result<Vec<FxSlvStickyDeltaDiagnostic<T>>, FxSlvAdiError> {
    TapeScope::rollback_on_err(|| {
        if mixing_factors.is_empty()
            || !strike.all_lanes_finite()
            || strike.val() <= 0.0
            || !smile.expiry.all_lanes_finite()
            || smile.expiry.val() <= 0.0
        {
            return Err(FxSlvAdiError::InvalidInput(
                "invalid sticky-delta diagnostic inputs",
            ));
        }
        let dupire = FxVannaVolgaDupireSurface::try_from_smile(*smile)?;
        let (sig_k, dsig_dk) = smile.implied_vol_and_strike_slope(strike);
        let mkt_price = garman_kohlhagen_price(
            smile.spot,
            strike,
            sig_k,
            smile.expiry,
            smile.r_dom,
            smile.r_for,
            true,
        );
        let bs_delta = garman_kohlhagen_spot_delta(
            smile.spot,
            strike,
            sig_k,
            smile.expiry,
            smile.r_dom,
            smile.r_for,
            true,
        );
        let bs_vega = garman_kohlhagen_vega(
            smile.spot,
            strike,
            sig_k,
            smile.expiry,
            smile.r_dom,
            smile.r_for,
        );
        let smile_spot_slope = -(strike / smile.spot) * dsig_dk;
        let sticky_delta = bs_delta + bs_vega * smile_spot_slope;

        let mut out = Vec::with_capacity(mixing_factors.len());
        for &eta in mixing_factors {
            if !eta.all_lanes_finite() || !(0.0..=1.0).contains(&eta.val()) {
                return Err(FxSlvAdiError::InvalidInput(
                    "mixing_factor must be in [0, 1]",
                ));
            }
            let p_eta = FxSlvHestonParams {
                spot: smile.spot,
                r_dom: smile.r_dom,
                r_for: smile.r_for,
                mixing_factor: eta,
                ..*base_params
            };
            let cal = try_calibrate_fx_slv_adi(&p_eta, smile.expiry.val(), &dupire, cal_cfg)?;
            let rep =
                try_price_fx_slv_vanilla_adi(&cal, strike, smile.expiry.val(), true, pricer_cfg)?;
            out.push(FxSlvStickyDeltaDiagnostic {
                mixing_factor: eta,
                slv_price: rep.price,
                market_price: mkt_price,
                bs_spot_delta: bs_delta,
                sticky_delta_spot_delta: sticky_delta,
                slv_spot_delta: rep.delta,
                slv_min_var_delta: rep.min_var_delta,
                slv_dv0: rep.dv0,
                smile_spot_slope,
            });
        }
        Ok(out)
    })
}

// =============================================================================
// Companion Heston-SLV Quadratic-Exponential (QE) Monte Carlo Engine
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FxSlvMcConfig {
    pub n_paths: usize,
    pub steps_per_year: usize,
    pub seed: u64,
}

impl Default for FxSlvMcConfig {
    fn default() -> Self {
        Self {
            n_paths: 40_000,
            steps_per_year: 100,
            seed: 42,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxSlvMcEstimate {
    pub price: f64,
    pub std_error: f64,
}

#[derive(Clone, Copy)]
struct QeStepParams {
    carry: f64,
    kappa: f64,
    theta: f64,
    mixed_xi: f64,
    rho: f64,
    rho_compl: f64,
}

impl QeStepParams {
    fn from_slv(p: &FxSlvHestonParams<f64>) -> Self {
        Self {
            carry: p.r_dom - p.r_for,
            kappa: p.kappa,
            theta: p.theta,
            mixed_xi: p.mixing_factor * p.vol_of_vol,
            rho: p.rho,
            rho_compl: (1.0 - p.rho * p.rho).max(0.0).sqrt(),
        }
    }

    #[inline]
    fn evolve(self, x0: f64, v0: f64, l0: f64, dt: f64, z_v: f64, z_p: f64) -> (f64, f64, f64) {
        let v0_pos = v0.max(0.0);
        let kdt = self.kappa * dt;
        let ex = (-kdt).exp();
        let one_m_e = -(-kdt).exp_m1();
        let dec = decay_ratio(kdt);
        let dk = dt * dec;
        let m = (self.theta + (v0_pos - self.theta) * ex).max(0.0);
        let v_det = (self.theta * dt + (v0_pos - self.theta) * dk).max(0.0);
        let vf = (dk * (v0_pos * ex + 0.5 * self.theta * one_m_e)).max(0.0);
        let l2 = l0 * l0;

        if self.mixed_xi <= 0.0 || m <= 1e-30 || vf <= 1e-30 {
            let ev = (v_det * l2).max(0.0);
            return (
                x0 + self.carry * dt - 0.5 * ev
                    + ev.sqrt() * (self.rho * z_v + self.rho_compl * z_p),
                m,
                ev,
            );
        }

        let xi = self.mixed_xi;
        let s_m_hat = vf.sqrt() / m;
        let psi = (xi * s_m_hat).powi(2);
        let c_kappa = dec / decay_ratio(2.0 * kdt);
        let sig_a = self.rho * l0 * c_kappa - 0.25 * self.rho * self.rho * l2 * dt * xi;

        let (vn, dv_over_xi, sig_a_eff, log_mgf) = if psi <= 1.5 {
            let tmp = 2.0 - psi;
            let denom_r = (tmp + (2.0 * tmp).sqrt()).sqrt();
            let r_hat = s_m_hat / denom_r;
            let r = xi * r_hat;
            let inv_1pr2 = 1.0 / (1.0 + r * r);
            let u = 1.0 + r * z_v;
            let vn = (m * inv_1pr2) * u * u;
            let dv_over_xi =
                (m * inv_1pr2) * (r_hat * (2.0 * z_v) + xi * r_hat * r_hat * (z_v * z_v - 1.0));
            let a_hat = m * r_hat * r_hat * inv_1pr2;
            let pole_denom = 2.0 * a_hat * xi;
            let sig_a_eff = if pole_denom > 1e-18 {
                sig_a.min(0.85 / pole_denom)
            } else {
                sig_a
            };
            let a_a = a_hat * xi * sig_a_eff;
            let rat =
                (2.0 * m * a_hat * sig_a_eff * sig_a_eff - 2.0 * a_a * a_a) / (1.0 - 2.0 * a_a);
            let two_aa = 2.0 * a_a;
            let log_rem = if two_aa.abs() < 1e-2 {
                let mut pow = two_aa * two_aa;
                let mut sum = pow * 0.25;
                for n in 3..=10 {
                    pow *= two_aa;
                    sum += pow / (2.0 * n as f64);
                }
                sum
            } else {
                -0.5 * (-two_aa).ln_1p() - a_a
            };
            (vn, dv_over_xi, sig_a_eff, rat + log_rem)
        } else {
            let omp = 2.0 / (psi + 1.0);
            let beta = omp / m;
            let u_tail = Real::norm_cdf(-z_v);
            let vn = if u_tail >= omp {
                0.0
            } else {
                (omp / u_tail.max(f64::MIN_POSITIVE)).ln() / beta
            };
            let dv_over_xi = (vn - m) / xi;
            let sig_a_eff = sig_a.min(0.85 * xi * beta);
            let r_beta = (sig_a_eff / xi) / beta;
            let log_mgf = (omp * r_beta / (1.0 - r_beta)).ln_1p() - omp * r_beta;
            (vn, dv_over_xi, sig_a_eff, log_mgf)
        };

        let v_bar = (v_det + 0.5 * dt * (vn - m)).max(0.0);
        let ev_orth = (1.0 - self.rho * self.rho).max(0.0) * l2 * v_bar;
        let x1 = x0 + self.carry * dt - log_mgf - 0.5 * ev_orth
            + sig_a_eff * dv_over_xi
            + ev_orth.sqrt() * z_p;
        (x1, vn, l2 * v_bar)
    }
}

/// Odd-path-aware antithetic pairing reducer returning `(means, primary_std_error)`.
fn antithetic_mc_moments<const K: usize>(
    n_paths: usize,
    mut eval: impl FnMut(u64, f64) -> [f64; K],
) -> ([f64; K], f64) {
    let (mut sums, mut sum_sq, mut count) = ([0.0; K], 0.0, 0usize);
    for pair in 0..n_paths.div_ceil(2) {
        let a = eval(pair as u64, 1.0);
        let s = if 2 * pair + 1 < n_paths {
            let b = eval(pair as u64, -1.0);
            std::array::from_fn(|k| 0.5 * (a[k] + b[k]))
        } else {
            a
        };
        for k in 0..K {
            sums[k] += s[k];
        }
        sum_sq += s[0] * s[0];
        count += 1;
    }
    let inv = 1.0 / count as f64;
    let means = std::array::from_fn(|k| sums[k] * inv);
    let var = if count > 1 {
        ((sum_sq - count as f64 * means[0] * means[0]) / (count - 1) as f64).max(0.0)
    } else {
        0.0
    };
    (means, (var * inv).sqrt())
}

/// Companion Heston-SLV QE Monte Carlo pricer for a European FX vanilla option.
pub fn try_price_fx_slv_vanilla_mc(
    cal: &FxSlvAdiCalibration<f64>,
    strike: f64,
    expiry: f64,
    is_call: bool,
    cfg: &FxSlvMcConfig,
) -> Result<FxSlvMcEstimate, FxSlvAdiError> {
    validate_calibration(cal)?;
    if !strike.is_finite()
        || strike <= 0.0
        || !expiry.is_finite()
        || expiry < 0.0
        || expiry > cal.expiry * (1.0 + 1e-8)
        || cfg.n_paths == 0
        || cfg.steps_per_year == 0
    {
        return Err(FxSlvAdiError::InvalidInput(
            "invalid inputs for FX SLV vanilla MC",
        ));
    }
    if expiry == 0.0 {
        let px = if is_call {
            (cal.params.spot - strike).max(0.0)
        } else {
            (strike - cal.params.spot).max(0.0)
        };
        return Ok(FxSlvMcEstimate {
            price: px,
            std_error: 0.0,
        });
    }
    let qe = QeStepParams::from_slv(&cal.params);
    let n_steps = ((expiry * cfg.steps_per_year as f64).ceil() as usize).max(4);
    let (dt, df, x0, v0) = (
        expiry / n_steps as f64,
        (-cal.params.r_dom * expiry).exp(),
        cal.params.spot.ln(),
        cal.params.v0,
    );
    let rng = PhiloxRng::new(cfg.seed);

    let ([mean], std_error) = antithetic_mc_moments(cfg.n_paths, |pair, sign| {
        let (mut x, mut v) = (x0, v0);
        for step in 0..n_steps {
            let (t, z) = (step as f64 * dt, rng.normal4(pair, step as u32));
            (x, v, _) = qe.evolve(x, v, cal.leverage(t, x.exp()), dt, sign * z[0], sign * z[1]);
        }
        let pay = df
            * if is_call {
                (x.exp() - strike).max(0.0)
            } else {
                (strike - x.exp()).max(0.0)
            };
        [pay]
    });
    if !mean.is_finite() || !std_error.is_finite() {
        return Err(FxSlvAdiError::NonFiniteOutput);
    }
    Ok(FxSlvMcEstimate {
        price: mean,
        std_error,
    })
}

// =============================================================================
// 3D (x, v, A) FX TARF PDE/ADI Engine & Companion SLV QE-MC Pricer
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxTarfDirection {
    Bullish,
    Bearish,
}

impl FxTarfDirection {
    #[inline]
    fn sign(self) -> f64 {
        match self {
            Self::Bullish => 1.0,
            Self::Bearish => -1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxTarfBarrierMonitoring {
    DiscreteAtFixings,
    Continuous,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxTarfSpotBarrier<T: Real = f64> {
    pub level: T,
    pub is_up_and_out: bool,
    pub monitoring: FxTarfBarrierMonitoring,
}

/// Complete specification of a path-dependent FX TARF contract.
#[derive(Clone, Debug, PartialEq)]
pub struct FxSlvTarfSpec<T: Real = f64> {
    pub notional: T,
    pub strike: T,
    pub target_cap: T,
    pub initial_accumulated_gain: T,
    pub direction: FxTarfDirection,
    pub upside_leverage: T,
    pub downside_leverage: T,
    pub fixing_cap: Option<T>,
    pub fixing_floor: Option<T>,
    pub spot_barrier: Option<FxTarfSpotBarrier<T>>,
    pub fixing_times: Vec<f64>,
    pub settlement_times: Vec<f64>,
    pub redemption_style: TargetRedemptionStyle,
    pub smoothing_eps: f64,
}

impl<T: Real> Default for FxSlvTarfSpec<T> {
    fn default() -> Self {
        Self {
            notional: T::from_f64(1.0),
            strike: T::from_f64(1.10),
            target_cap: T::from_f64(0.08),
            initial_accumulated_gain: T::zero(),
            direction: FxTarfDirection::Bullish,
            upside_leverage: T::one(),
            downside_leverage: T::from_f64(2.0),
            fixing_cap: None,
            fixing_floor: None,
            spot_barrier: None,
            fixing_times: vec![0.25, 0.50, 0.75, 1.00],
            settlement_times: Vec::new(),
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FxSlvTarfAdiConfig {
    pub nx: usize,
    pub nv: usize,
    pub na: usize,
    pub steps_per_fixing: usize,
    pub rannacher_steps: usize,
}

impl Default for FxSlvTarfAdiConfig {
    fn default() -> Self {
        Self {
            nx: 61,
            nv: 21,
            na: 17,
            steps_per_fixing: 8,
            rannacher_steps: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxSlvTarfAdiReport<T: Real = f64> {
    pub npv: T,
    pub delta: T,
    pub gamma: T,
    pub dv0: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxSlvTarfMcReport {
    pub npv: f64,
    pub std_error: f64,
    pub expected_knockout_time: f64,
    pub expected_accumulated_gain: f64,
    pub target_knockout_probability: f64,
    pub barrier_knockout_probability: f64,
}

fn validate_tarf_spec<T: Real>(
    spec: &FxSlvTarfSpec<T>,
    max_expiry: f64,
) -> Result<Vec<f64>, FxSlvAdiError> {
    let ok = [
        spec.notional,
        spec.strike,
        spec.target_cap,
        spec.initial_accumulated_gain,
        spec.upside_leverage,
        spec.downside_leverage,
    ]
    .iter()
    .all(|x| x.all_lanes_finite());
    if !ok
        || !spec.smoothing_eps.is_finite()
        || spec.smoothing_eps < 0.0
        || spec.notional.val() < 0.0
        || spec.strike.val() <= 0.0
        || spec.target_cap.val() <= 0.0
        || spec.initial_accumulated_gain.val() < 0.0
        || spec.upside_leverage.val() < 0.0
        || spec.downside_leverage.val() < 0.0
        || spec
            .fixing_cap
            .is_some_and(|c| !c.all_lanes_finite() || c.val() < 0.0)
        || spec
            .fixing_floor
            .is_some_and(|f| !f.all_lanes_finite() || f.val() > 0.0)
        || spec
            .spot_barrier
            .is_some_and(|b| !b.level.all_lanes_finite() || b.level.val() <= 0.0)
        || spec.fixing_times.is_empty()
        || spec
            .fixing_times
            .iter()
            .any(|&t| !t.is_finite() || t <= 0.0)
        || spec.fixing_times.windows(2).any(|w| w[1] <= w[0])
        || *spec.fixing_times.last().unwrap() > max_expiry * (1.0 + 1e-8)
    {
        return Err(FxSlvAdiError::InvalidInput("invalid FX TARF specification"));
    }
    if spec.settlement_times.is_empty() {
        return Ok(spec.fixing_times.clone());
    }
    if spec.settlement_times.len() != spec.fixing_times.len()
        || spec.settlement_times.iter().any(|&t| !t.is_finite())
        || spec
            .fixing_times
            .iter()
            .zip(spec.settlement_times.iter())
            .any(|(&tf, &ts)| ts < tf - 1e-12)
    {
        return Err(FxSlvAdiError::InvalidInput(
            "invalid FX TARF settlement_times",
        ));
    }
    Ok(spec.settlement_times.clone())
}

#[derive(Clone, Copy)]
struct JumpQuadNode<T: Real> {
    weight: T,
    u_next: T,
}

#[derive(Clone)]
struct PlaneJumpPlan<T: Real> {
    coupon: T,
    cont_count: usize,
    cont_nodes: [JumpQuadNode<T>; 12],
}

impl<T: Real> PlaneJumpPlan<T> {
    fn zero() -> Self {
        Self {
            coupon: T::zero(),
            cont_count: 0,
            cont_nodes: [JumpQuadNode {
                weight: T::zero(),
                u_next: T::zero(),
            }; 12],
        }
    }
}

fn build_plane_jump_plan<T: Real>(
    cell: (f64, f64, f64),
    u_a: f64,
    is_limit_slice: bool,
    spec: &FxSlvTarfSpec<T>,
    notional_df_lag: T,
    has_cont: bool,
    out: &mut PlaneJumpPlan<T>,
) {
    let (s_l, s_r, s_pt) = cell;
    out.coupon = T::zero();
    out.cont_count = 0;
    let (omega, r_a, eps) = (
        spec.direction.sign(),
        spec.target_cap * (1.0 - u_a),
        spec.smoothing_eps,
    );
    let disc_bar = spec
        .spot_barrier
        .filter(|b| b.monitoring == FxTarfBarrierMonitoring::DiscreteAtFixings);

    let eval_at = |s: T, s_c: f64, w_q: T, plan: &mut PlaneJumpPlan<T>| {
        let w_bar = if let Some(b) = disc_bar {
            if eps == 0.0 {
                if if b.is_up_and_out {
                    s_c >= b.level.val()
                } else {
                    s_c <= b.level.val()
                } {
                    return;
                }
                T::one()
            } else if b.is_up_and_out {
                (b.level - s).smooth_heaviside_c2(T::zero(), eps)
            } else {
                (s - b.level).smooth_heaviside_c2(T::zero(), eps)
            }
        } else {
            T::one()
        };
        if w_bar.val() <= 0.0 && !w_bar.has_nonzero_derivative_lanes() {
            return;
        }
        let u_c = omega * (s_c - spec.strike.val());
        let (gain, loss, g_c) = if u_c >= 0.0 {
            let (rg, rgv) = (
                spec.upside_leverage * ((s - spec.strike) * omega),
                spec.upside_leverage.val() * u_c,
            );
            if let Some(cap) = spec.fixing_cap
                && rgv >= cap.val()
            {
                (cap, T::zero(), cap.val())
            } else {
                (rg, T::zero(), rgv)
            }
        } else {
            let (rl, rlv) = (
                spec.downside_leverage * ((spec.strike - s) * omega),
                spec.downside_leverage.val() * (-u_c),
            );
            if let Some(flr) = spec.fixing_floor
                && rlv >= -flr.val()
            {
                (T::zero(), -flr, 0.0)
            } else {
                (T::zero(), rl, 0.0)
            }
        };
        let w_eff = w_q * w_bar;
        let ko_cf = match spec.redemption_style {
            TargetRedemptionStyle::ExactCap => r_a,
            TargetRedemptionStyle::FullCoupon => gain,
            TargetRedemptionStyle::ZeroKnockout => T::zero(),
        };
        let mut push_cont = |w_c: T| {
            if has_cont && plan.cont_count < 12 {
                let u_next = (T::from_f64(u_a) + gain / spec.target_cap)
                    .max_val(T::zero())
                    .min_val(T::one());
                plan.cont_nodes[plan.cont_count] = JumpQuadNode {
                    weight: w_c,
                    u_next,
                };
                plan.cont_count += 1;
            }
        };
        if eps == 0.0 {
            let is_ko = if is_limit_slice {
                // Alive left-limit slice u_a = 1^- (R_a -> 0+): KO iff strictly positive gain;
                // zero-gain OTM fixings pay -loss and continue on slice na - 1.
                g_c > 0.0
            } else {
                g_c >= r_a.val()
            };
            if is_ko {
                plan.coupon += w_eff * (notional_df_lag * ko_cf);
            } else {
                plan.coupon += w_eff * (notional_df_lag * (gain - loss));
                push_cont(w_eff);
            }
        } else {
            let w_surv = if spec.upside_leverage.val() == 0.0
                || spec.fixing_cap.is_some_and(|c| c.val() < r_a.val())
            {
                T::one()
            } else {
                // Evaluate target-KO smoothness on the unfloored signed directional gain
                // (capped only above by fixing_cap) so downside fixings never falsely knock out
                // when remaining target room r_a < smoothing_eps.
                let raw_signed = spec.upside_leverage * ((s - spec.strike) * omega);
                let capped_signed = if let Some(cap) = spec.fixing_cap
                    && raw_signed.val() >= cap.val()
                {
                    cap
                } else {
                    raw_signed
                };
                (r_a - capped_signed).smooth_heaviside_c2(T::zero(), eps)
            };
            plan.coupon +=
                w_eff * notional_df_lag * (w_surv * (gain - loss) + (T::one() - w_surv) * ko_cf);
            if w_surv.val() > 0.0 || w_surv.has_nonzero_derivative_lanes() {
                push_cont(w_eff * w_surv);
            }
        }
    };

    if s_r <= s_l {
        eval_at(T::from_f64(s_pt), s_pt, T::one(), out);
        return;
    }
    let mut pts = [T::zero(); 7];
    let mut n_pts = 1usize;
    pts[0] = T::from_f64(s_l);
    let mut push_bp = |bp: T| {
        if bp.val() > s_l && bp.val() < s_r && n_pts < 6 {
            pts[n_pts] = bp;
            n_pts += 1;
        }
    };
    push_bp(spec.strike);
    if spec.upside_leverage.val() > 1e-14 {
        if let Some(cap) = spec.fixing_cap {
            push_bp(spec.strike + (cap / spec.upside_leverage) * omega);
        }
        if spec.fixing_cap.is_none_or(|c| c.val() >= r_a.val()) {
            push_bp(spec.strike + (r_a / spec.upside_leverage) * omega);
        }
    }
    if spec.downside_leverage.val() > 1e-14
        && let Some(flr) = spec.fixing_floor
    {
        push_bp(spec.strike + (flr / spec.downside_leverage) * omega);
    }
    if let Some(b) = disc_bar {
        push_bp(b.level);
    }
    pts[n_pts] = T::from_f64(s_r);
    n_pts += 1;

    for i in 1..n_pts {
        let key = pts[i];
        let mut q = i;
        while q > 0 && pts[q - 1].val() > key.val() {
            pts[q] = pts[q - 1];
            q -= 1;
        }
        pts[q] = key;
    }

    const GL_HALF_OFF: f64 = 0.288_675_134_594_812_9;
    let inv_w = 1.0 / (s_r - s_l);
    for q in 0..n_pts - 1 {
        let (a_s, b_s) = (pts[q], pts[q + 1]);
        let sub_w = b_s - a_s;
        if sub_w.val() <= 1e-15 * (s_r - s_l) {
            continue;
        }
        let (frac, mid, off) = (sub_w * inv_w, (a_s + b_s) * 0.5, sub_w * GL_HALF_OFF);
        let s_c = mid.val();
        eval_at(mid - off, s_c, frac * 0.5, out);
        eval_at(mid + off, s_c, frac * 0.5, out);
    }
}

/// Price a path-dependent FX TARF via the 3D `(x, v, A)` Heston-SLV Hundsdorfer-Verwer ADI engine.
pub fn try_price_fx_slv_tarf_adi<T: Real>(
    cal: &FxSlvAdiCalibration<T>,
    spec: &FxSlvTarfSpec<T>,
    cfg: &FxSlvTarfAdiConfig,
) -> Result<FxSlvTarfAdiReport<T>, FxSlvAdiError> {
    try_price_fx_slv_tarf_adi_at(cal, cal.params.spot, cal.params.v0, spec, cfg)
}

/// Price a path-dependent FX TARF via the 3D `(x, v, A)` Heston-SLV ADI engine at explicit live
/// `(eval_spot, eval_v0)` holding the calibrated leverage surface fixed.
pub fn try_price_fx_slv_tarf_adi_at<T: Real>(
    cal: &FxSlvAdiCalibration<T>,
    eval_spot: T,
    eval_v0: T,
    spec: &FxSlvTarfSpec<T>,
    cfg: &FxSlvTarfAdiConfig,
) -> Result<FxSlvTarfAdiReport<T>, FxSlvAdiError> {
    TapeScope::rollback_on_err(|| {
        validate_calibration(cal)?;
        if !eval_spot.all_lanes_finite()
            || !eval_v0.all_lanes_finite()
            || eval_spot.val() <= 0.0
            || eval_v0.val() <= 0.0
            || cfg.nx < 11
            || cfg.nv < 7
            || cfg.na < 2
            || cfg.steps_per_fixing < 2
        {
            return Err(FxSlvAdiError::InvalidInput("invalid 3D TARF ADI inputs"));
        }
        if cfg
            .steps_per_fixing
            .checked_add(cfg.rannacher_steps)
            .and_then(|s| s.checked_mul(spec.fixing_times.len().max(1)))
            .is_none_or(|s| s > 100_000)
        {
            return Err(FxSlvAdiError::InvalidInput(
                "3D TARF ADI step count overflow",
            ));
        }
        checked_grid_cells::<T>(&[cfg.nx, cfg.nv, cfg.na])?;
        let settle_times = validate_tarf_spec(spec, cal.expiry)?;

        let zero_rep = FxSlvTarfAdiReport {
            npv: T::zero(),
            delta: T::zero(),
            gamma: T::zero(),
            dv0: T::zero(),
        };
        if spec.initial_accumulated_gain.val() >= spec.target_cap.val() {
            return Ok(zero_rep);
        }
        let cont_bar = spec
            .spot_barrier
            .filter(|b| b.monitoring == FxTarfBarrierMonitoring::Continuous);
        if let Some(b) = cont_bar {
            let eps = 1e-12 * b.level.val().max(1.0);
            if (b.is_up_and_out && eval_spot.val() >= b.level.val() - eps)
                || (!b.is_up_and_out && eval_spot.val() <= b.level.val() + eps)
            {
                return Ok(zero_rep);
            }
        }

        let p = &cal.params;
        let (cal_x0, eval_x, strike_x) = (
            p.spot.val().ln(),
            eval_spot.val().ln(),
            spec.strike.val().ln(),
        );
        let span_x = (*cal.log_spot_grid.last().unwrap() - cal.log_spot_grid[0]) * 0.5;
        let focus_x = if (strike_x - cal_x0).abs() <= 0.35 {
            cal_x0
        } else {
            0.5 * (cal_x0 + strike_x)
        };
        let (x_lo_def, x_hi_def) = (
            cal_x0.min(eval_x.min(strike_x) + 0.25) - span_x,
            cal_x0.max(eval_x.max(strike_x) - 0.25) + span_x,
        );
        let (x_min, x_max, lower_dir, upper_dir) = match cont_bar {
            Some(b) if b.is_up_and_out => (x_lo_def, b.level.val().ln(), false, true),
            Some(b) => (b.level.val().ln(), x_hi_def, true, false),
            None => (x_lo_def, x_hi_def, false, false),
        };
        if x_min >= x_max {
            return Err(FxSlvAdiError::InvalidInput(
                "invalid continuous barrier domain",
            ));
        }
        let xg = SinhGrid1D::new(
            cfg.nx,
            x_min,
            x_max,
            focus_x.clamp(x_min + 1e-4, x_max - 1e-4),
            0.20,
        );
        let mut stepper = BwdSlvStepper::new(cal, eval_v0, xg, cfg.nv);
        let (nx, nv, na) = (cfg.nx, stepper.nv(), cfg.na);

        let (mut cell_l, mut cell_r) = (vec![0.0; nx], vec![0.0; nx]);
        (cell_l[0], cell_r[0]) = (stepper.spot_nodes[0], stepper.spot_nodes[0]);
        for i in 1..nx - 1 {
            let s = stepper.spot_nodes[i];
            let h_s = (s - stepper.spot_nodes[i - 1])
                .min(stepper.spot_nodes[i + 1] - s)
                .max(f64::MIN_POSITIVE);
            cell_l[i] = s - 0.5 * h_s;
            cell_r[i] = s + 0.5 * h_s;
        }
        (cell_l[nx - 1], cell_r[nx - 1]) = (stepper.spot_nodes[nx - 1], stepper.spot_nodes[nx - 1]);

        let bc = (
            if lower_dir {
                BwdXBoundary::Dirichlet(T::zero())
            } else {
                BwdXBoundary::FreeZeroGamma
            },
            if upper_dir {
                BwdXBoundary::Dirichlet(T::zero())
            } else {
                BwdXBoundary::FreeZeroGamma
            },
        );
        let u_grid: Vec<f64> = (0..na).map(|a| a as f64 / (na - 1) as f64).collect();
        let mut planes: Vec<Vec<T>> = vec![vec![T::zero(); nx * nv]; na];
        let mut jump_plans: Vec<PlaneJumpPlan<T>> = vec![PlaneJumpPlan::zero(); na];
        let (mut y_buf, mut s_buf, mut m_buf) = (
            vec![T::zero(); na],
            vec![T::zero(); na],
            vec![T::zero(); na],
        );
        let mut new_a = vec![T::zero(); na];

        let (n_fix, rann_count) = (spec.fixing_times.len(), cfg.rannacher_steps);
        for m in (0..n_fix).rev() {
            let (t_fix, t_settle, has_cont) =
                (spec.fixing_times[m], settle_times[m], m + 1 < n_fix);
            let notional_df_lag = spec.notional * (-p.r_dom * (t_settle - t_fix)).exp();

            for i in 0..nx {
                if (lower_dir && i == 0) || (upper_dir && i == nx - 1) {
                    for plane in &mut planes {
                        plane[i * nv..(i + 1) * nv].fill(T::zero());
                    }
                    continue;
                }
                for a in 0..na {
                    build_plane_jump_plan(
                        (cell_l[i], cell_r[i], stepper.spot_nodes[i]),
                        u_grid[a],
                        a + 1 == na,
                        spec,
                        notional_df_lag,
                        has_cont,
                        &mut jump_plans[a],
                    );
                }
                if !has_cont {
                    for (plane, plan) in planes.iter_mut().zip(jump_plans.iter()) {
                        plane[i * nv..(i + 1) * nv].fill(plan.coupon);
                    }
                } else {
                    for j in 0..nv {
                        let idx = i * nv + j;
                        for (a, plane) in planes.iter().enumerate() {
                            y_buf[a] = plane[idx];
                        }
                        pchip_uniform_slopes(&y_buf, &mut s_buf, &mut m_buf);
                        for (a, plan) in jump_plans.iter().enumerate() {
                            let mut val = plan.coupon;
                            for node in &plan.cont_nodes[..plan.cont_count] {
                                val +=
                                    node.weight * eval_pchip_uniform(&y_buf, &m_buf, node.u_next);
                            }
                            new_a[a] = val;
                        }
                        for (plane, &val) in planes.iter_mut().zip(new_a.iter()) {
                            plane[idx] = val;
                        }
                    }
                }
            }

            let t_lo = if m == 0 {
                0.0
            } else {
                spec.fixing_times[m - 1]
            };
            let span = t_fix - t_lo;
            if span <= 0.0 {
                continue;
            }
            let n_steps = cfg.steps_per_fixing.max(2);
            let dt = span / n_steps as f64;
            let mut t_phys = t_fix;
            let loop_steps = if rann_count == 0 {
                n_steps
            } else {
                n_steps - 1 + rann_count
            };
            for step_idx in 0..loop_steps {
                let (h, is_rann) = if step_idx < rann_count {
                    (dt / rann_count as f64, true)
                } else {
                    (dt, false)
                };
                let t_next = (t_phys - h).max(t_lo);
                stepper.prepare_time_step(cal, eval_v0, t_phys, t_next);
                for plane in &mut planes {
                    stepper.step_plane(plane, h, is_rann, bc);
                }
                t_phys = t_next;
            }
        }

        let (npv, dv_dx, d2v_dx2, dv0) = if spec.initial_accumulated_gain.val() == 0.0
            && !spec.initial_accumulated_gain.has_nonzero_derivative_lanes()
        {
            stepper.read_plane(&planes[0], eval_spot, eval_v0)
        } else {
            let (mut vals, mut d1s, mut d2s, mut dv0s) = (
                vec![T::zero(); na],
                vec![T::zero(); na],
                vec![T::zero(); na],
                vec![T::zero(); na],
            );
            for (a, plane) in planes.iter().enumerate() {
                (vals[a], d1s[a], d2s[a], dv0s[a]) = stepper.read_plane(plane, eval_spot, eval_v0);
            }
            let u_init = (spec.initial_accumulated_gain / spec.target_cap)
                .max_val(T::zero())
                .min_val(T::one());
            let mut interp_a = |arr: &[T]| {
                pchip_uniform_slopes(arr, &mut s_buf, &mut m_buf);
                eval_pchip_uniform(arr, &m_buf, u_init)
            };
            (
                interp_a(&vals),
                interp_a(&d1s),
                interp_a(&d2s),
                interp_a(&dv0s),
            )
        };

        let (delta, gamma) = (
            dv_dx / eval_spot,
            (d2v_dx2 - dv_dx) / (eval_spot * eval_spot),
        );
        if ![npv, delta, gamma, dv0]
            .iter()
            .all(|x| x.all_lanes_finite())
        {
            return Err(FxSlvAdiError::NonFiniteOutput);
        }
        Ok(FxSlvTarfAdiReport {
            npv,
            delta,
            gamma,
            dv0,
        })
    })
}

/// Companion Heston-SLV Quadratic-Exponential Monte Carlo pricer for an FX TARF.
pub fn try_price_fx_slv_tarf_mc(
    cal: &FxSlvAdiCalibration<f64>,
    spec: &FxSlvTarfSpec<f64>,
    cfg: &FxSlvMcConfig,
) -> Result<FxSlvTarfMcReport, FxSlvAdiError> {
    validate_calibration(cal)?;
    if cfg.n_paths == 0 || cfg.steps_per_year == 0 {
        return Err(FxSlvAdiError::InvalidInput(
            "FX SLV TARF MC requires n_paths, steps_per_year > 0",
        ));
    }
    let settle_times = validate_tarf_spec(spec, cal.expiry)?;
    if spec.initial_accumulated_gain >= spec.target_cap {
        return Ok(FxSlvTarfMcReport {
            npv: 0.0,
            std_error: 0.0,
            expected_knockout_time: 0.0,
            expected_accumulated_gain: spec.initial_accumulated_gain,
            target_knockout_probability: 1.0,
            barrier_knockout_probability: 0.0,
        });
    }
    let cont_bar = spec
        .spot_barrier
        .filter(|b| b.monitoring == FxTarfBarrierMonitoring::Continuous);
    if let Some(b) = cont_bar {
        let eps = 1e-12 * b.level.max(1.0);
        if (b.is_up_and_out && cal.params.spot >= b.level - eps)
            || (!b.is_up_and_out && cal.params.spot <= b.level + eps)
        {
            return Ok(FxSlvTarfMcReport {
                npv: 0.0,
                std_error: 0.0,
                expected_knockout_time: 0.0,
                expected_accumulated_gain: spec.initial_accumulated_gain,
                target_knockout_probability: 0.0,
                barrier_knockout_probability: 1.0,
            });
        }
    }

    let (mut sub_times, mut fixing_step_idx, mut prev_t) =
        (Vec::new(), Vec::with_capacity(spec.fixing_times.len()), 0.0);
    for &t_fix in &spec.fixing_times {
        let n_sub = (((t_fix - prev_t) * cfg.steps_per_year as f64).ceil() as usize).max(2);
        let dt = (t_fix - prev_t) / n_sub as f64;
        for k in 1..n_sub {
            sub_times.push(prev_t + k as f64 * dt);
        }
        sub_times.push(t_fix);
        fixing_step_idx.push(sub_times.len() - 1);
        prev_t = t_fix;
    }

    let qe = QeStepParams::from_slv(&cal.params);
    let (x0, v0, omega) = (cal.params.spot.ln(), cal.params.v0, spec.direction.sign());
    let df_settle: Vec<f64> = settle_times
        .iter()
        .map(|&ts| (-cal.params.r_dom * ts).exp())
        .collect();
    let disc_bar = spec
        .spot_barrier
        .filter(|b| b.monitoring == FxTarfBarrierMonitoring::DiscreteAtFixings);
    let (log_cont_h, last_t) = (
        cont_bar.map(|b| b.level.ln()),
        *spec.fixing_times.last().unwrap(),
    );

    let simulate_single = |rng: &PhiloxRng, pair: u64, sign: f64| -> [f64; 5] {
        let (mut x, mut v, mut acc, mut pv) = (x0, v0, spec.initial_accumulated_gain, 0.0);
        let (mut ko_t, mut tko, mut bko, mut next_fix, mut t_prev) =
            (last_t, 0.0, 0.0, 0usize, 0.0);
        for (step, &t_curr) in sub_times.iter().enumerate() {
            let (dt, z, x_prev) = (t_curr - t_prev, rng.normal4(pair, step as u32), x);
            let ev_dt;
            (x, v, ev_dt) = qe.evolve(
                x,
                v,
                cal.leverage(t_prev, x.exp()),
                dt,
                sign * z[0],
                sign * z[1],
            );
            if let (Some(b), Some(ln_h)) = (cont_bar, log_cont_h) {
                let hit = if b.is_up_and_out {
                    x >= ln_h
                } else {
                    x <= ln_h
                } || (ev_dt > 1e-16
                    && Real::norm_cdf(sign * z[2])
                        < (-2.0 * (ln_h - x_prev) * (ln_h - x) / ev_dt).exp());
                if hit {
                    (ko_t, bko) = (0.5 * (t_prev + t_curr), 1.0);
                    break;
                }
            }
            if next_fix < fixing_step_idx.len() && step == fixing_step_idx[next_fix] {
                let s_fix = x.exp();
                if let Some(b) = disc_bar
                    && if b.is_up_and_out {
                        s_fix >= b.level
                    } else {
                        s_fix <= b.level
                    }
                {
                    (ko_t, bko) = (t_curr, 1.0);
                    break;
                }
                let u = omega * (s_fix - spec.strike);
                let mut gain = if u > 0.0 {
                    spec.upside_leverage * u
                } else {
                    0.0
                };
                if let Some(c) = spec.fixing_cap {
                    gain = gain.min(c);
                }
                let mut loss = if u < 0.0 {
                    spec.downside_leverage * (-u)
                } else {
                    0.0
                };
                if let Some(f) = spec.fixing_floor {
                    loss = loss.min(-f);
                }
                let (room, df) = (spec.target_cap - acc, df_settle[next_fix]);
                if gain < room {
                    pv += spec.notional * df * (gain - loss);
                    acc += gain;
                } else {
                    let cf = match spec.redemption_style {
                        TargetRedemptionStyle::ExactCap => room,
                        TargetRedemptionStyle::FullCoupon => gain,
                        TargetRedemptionStyle::ZeroKnockout => 0.0,
                    };
                    pv += spec.notional * df * cf;
                    acc += cf;
                    (ko_t, tko) = (t_curr, 1.0);
                    break;
                }
                next_fix += 1;
            }
            t_prev = t_curr;
        }
        [pv, ko_t, acc, tko, bko]
    };

    let rng = PhiloxRng::new(cfg.seed);
    let (means, std_error) =
        antithetic_mc_moments(cfg.n_paths, |pair, sign| simulate_single(&rng, pair, sign));
    let report = FxSlvTarfMcReport {
        npv: means[0],
        std_error,
        expected_knockout_time: means[1],
        expected_accumulated_gain: means[2],
        target_knockout_probability: means[3],
        barrier_knockout_probability: means[4],
    };
    if ![
        report.npv,
        report.std_error,
        report.expected_knockout_time,
        report.expected_accumulated_gain,
        report.target_knockout_probability,
        report.barrier_knockout_probability,
    ]
    .iter()
    .all(|x| x.is_finite())
    {
        return Err(FxSlvAdiError::NonFiniteOutput);
    }
    Ok(report)
}
