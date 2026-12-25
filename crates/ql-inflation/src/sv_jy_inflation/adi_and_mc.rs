//! HV-ADI PDE Rollback (`<T: Real>`), 1D-IFT OAS/OAD/OAC, Positivity-Preserving 6-State
//! Smooth-QE Monte Carlo, Compounded & Periodic LPI Pension Swaps, and 2-Pass Out-of-Sample LSMC
//! for the exact affine SV-JY hybrid inflation–rates model.

use super::{
    SvJyComplex, SvJyFourierConfig, SvJyInflationError, SvJyModel, SvJyResult, SvJyRiccatiConfig,
    all_finite, ensure, integrate_sv_jy_riccati_window, nonneg_finite, pos_finite,
};
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_math::{brent_solve, solve_tridiagonal};

pub use super::mc_lsmc::*;

const MAX_2D_NODES: usize = 100_000;
const MAX_3D_NODES: usize = 250_000;
const MAX_TIME_STEPS: usize = 4_000;

/// Configuration for 2D / 3D Hundsdorfer–Verwer ADI PDE pricing with Rannacher damping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyAdiConfig {
    /// Nominal-rate grid nodes (3D PDEs; odd recommended so $x_n = 0$ is exact).
    pub n_x: usize,
    /// Log-CPI / log-forward / real-rate grid nodes (odd recommended so $0$ is exact).
    pub n_y: usize,
    /// CIR variance grid nodes starting from $V = 0$.
    pub n_v: usize,
    /// Time steps per year between consecutive event/coupon dates.
    pub steps_per_year: usize,
    /// Number of implicit Rannacher damping half-steps after each payoff/exercise kink.
    pub rannacher_steps: usize,
    /// HV splitting parameter $\theta \in [1 - 1/\sqrt{2}, 1]$ (`0.5` unconditionally stable in 3D).
    pub theta: f64,
    /// Optional smooth-min/max width $\varepsilon \ge 0$ (`0.0` = exact hard exercise).
    pub smooth_exercise_eps: f64,
    /// Spatial sinh stretching intensity on rate/CPI axes.
    pub stretch_xy: f64,
    /// Spatial sinh stretching intensity on the variance axis.
    pub stretch_v: f64,
    /// Optional fixed domain half-widths `(x_half_width, y_half_width, v_max)` for PDE grid
    /// invariance across finite-difference bumps (when `None`, chosen automatically).
    pub fixed_domain: Option<(f64, f64, f64)>,
}

impl Default for SvJyAdiConfig {
    fn default() -> Self {
        Self {
            n_x: 15,
            n_y: 35,
            n_v: 15,
            steps_per_year: 16,
            rannacher_steps: 2,
            theta: 0.5,
            smooth_exercise_eps: 0.0,
            stretch_xy: 1.5,
            stretch_v: 2.0,
            fixed_domain: None,
        }
    }
}

impl SvJyAdiConfig {
    pub fn default_2d() -> Self {
        Self {
            n_x: 5,
            n_y: 65,
            n_v: 25,
            steps_per_year: 20,
            rannacher_steps: 2,
            theta: 1.0 - std::f64::consts::FRAC_1_SQRT_2,
            smooth_exercise_eps: 0.0,
            stretch_xy: 1.6,
            stretch_v: 2.0,
            fixed_domain: None,
        }
    }

    fn validate_2d(&self, t_horizon: f64) -> SvJyResult<()> {
        let min_theta = 1.0 - std::f64::consts::FRAC_1_SQRT_2 - 1e-12;
        ensure(
            self.n_y >= 5
                && self.n_v >= 5
                && self.n_y.saturating_mul(self.n_v) <= MAX_2D_NODES
                && self.steps_per_year >= 1
                && self.theta.is_finite()
                && self.theta >= min_theta
                && self.theta <= 1.0
                && self.smooth_exercise_eps.is_finite()
                && self.smooth_exercise_eps >= 0.0
                && self.stretch_xy.is_finite()
                && self.stretch_xy >= 0.0
                && self.stretch_v.is_finite()
                && self.stretch_v >= 0.0
                && ((t_horizon * self.steps_per_year as f64).ceil() as usize) <= MAX_TIME_STEPS,
            SvJyInflationError::InvalidGridConfig("2D HV-ADI grid or time budget out of bounds"),
        )
    }

    fn validate_3d(&self, t_horizon: f64) -> SvJyResult<()> {
        ensure(
            self.n_x >= 5
                && self.n_y >= 5
                && self.n_v >= 5
                && self.n_x.saturating_mul(self.n_y).saturating_mul(self.n_v) <= MAX_3D_NODES
                && self.steps_per_year >= 1
                && self.theta.is_finite()
                && self.theta >= 0.5 - 1e-12
                && self.theta <= 1.0
                && self.smooth_exercise_eps.is_finite()
                && self.smooth_exercise_eps >= 0.0
                && self.stretch_xy.is_finite()
                && self.stretch_xy >= 0.0
                && self.stretch_v.is_finite()
                && self.stretch_v >= 0.0
                && ((t_horizon * self.steps_per_year as f64).ceil() as usize) <= MAX_TIME_STEPS,
            SvJyInflationError::InvalidGridConfig("3D HV-ADI grid or time budget out of bounds"),
        )
    }
}

#[inline]
fn smax<T: Real>(a: T, b: T, eps: f64) -> T {
    if eps <= 0.0 {
        a.max_val(b)
    } else {
        let d = a - b;
        (a + b + (d * d + eps * eps).sqrt()) * 0.5
    }
}

#[inline]
fn smin<T: Real>(a: T, b: T, eps: f64) -> T {
    if eps <= 0.0 {
        a.min_val(b)
    } else {
        let d = a - b;
        (a + b - (d * d + eps * eps).sqrt()) * 0.5
    }
}

/// Smooth-min value and `(w_a, d2_w)` weights for exact 1st & 2nd OAS jets:
/// `min_eps(a, b)` has `d/ds = w_a a' + (1-w_a) b'` and `d^2/ds^2 = w_a a'' + (1-w_a) b'' - cur * (a'-b')^2`.
#[inline]
fn smin_with_weights<T: Real>(a: T, b: T, eps: f64) -> (T, T, T) {
    if eps <= 0.0 {
        if a.val() <= b.val() {
            (a, T::one(), T::zero())
        } else {
            (b, T::zero(), T::zero())
        }
    } else {
        let d = a - b;
        let r = (d * d + eps * eps).sqrt();
        let val = (a + b - r) * 0.5;
        let w_a = (T::one() - d / r) * 0.5;
        let cur = T::from_f64(0.5 * eps * eps) / (r * r * r);
        (val, w_a, cur)
    }
}

#[inline]
fn smax_with_weights<T: Real>(a: T, b: T, eps: f64) -> (T, T, T) {
    if eps <= 0.0 {
        if a.val() >= b.val() {
            (a, T::one(), T::zero())
        } else {
            (b, T::zero(), T::zero())
        }
    } else {
        let d = a - b;
        let r = (d * d + eps * eps).sqrt();
        let val = (a + b + r) * 0.5;
        let w_a = (T::one() + d / r) * 0.5;
        let cur = T::from_f64(0.5 * eps * eps) / (r * r * r);
        (val, w_a, cur)
    }
}

fn build_symmetric_sinh_grid(n: usize, center: f64, half_width: f64, alpha: f64) -> Vec<f64> {
    let hw = half_width.max(1e-4);
    let mut nodes = Vec::with_capacity(n);
    for i in 0..n {
        let xi = -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
        let mapped = if alpha <= 1e-6 {
            xi
        } else {
            (alpha * xi).sinh() / alpha.sinh()
        };
        nodes.push(center + hw * mapped);
    }
    if n % 2 == 1 {
        nodes[n / 2] = center;
    }
    nodes
}

fn build_variance_sinh_grid(n: usize, v_max: f64, alpha: f64) -> Vec<f64> {
    let vmax = v_max.max(1.0);
    let mut nodes = Vec::with_capacity(n);
    if alpha <= 1e-6 {
        for i in 0..n {
            nodes.push(vmax * (i as f64) / ((n - 1) as f64));
        }
    } else {
        let scale = vmax / alpha.sinh();
        for i in 0..n {
            let s = (i as f64) / ((n - 1) as f64);
            nodes.push(scale * (alpha * s).sinh());
        }
        nodes[0] = 0.0;
        nodes[n - 1] = vmax;
    }
    nodes
}

/// Non-uniform 1D finite-difference stencils on interior index `i in 1..n-1`.
#[inline]
fn fd1_central_weights(nodes: &[f64], i: usize) -> (f64, f64, f64) {
    let hm = nodes[i] - nodes[i - 1];
    let hp = nodes[i + 1] - nodes[i];
    let sum = hm + hp;
    (-hp / (hm * sum), (hp - hm) / (hm * hp), hm / (hp * sum))
}

#[inline]
fn fd2_central_weights(nodes: &[f64], i: usize) -> (f64, f64, f64) {
    let hm = nodes[i] - nodes[i - 1];
    let hp = nodes[i + 1] - nodes[i];
    let sum = hm + hp;
    (2.0 / (hm * sum), -2.0 / (hm * hp), 2.0 / (hp * sum))
}

/// Build 1D convection-diffusion-reaction stencil `(c_prev, c_curr, c_next)` at index `i`
/// with Péclet-safe upwind fallback and homogeneous Neumann outflow clamping on outward
/// boundary drift so `(I - theta dt A)` is unconditionally an M-matrix.
#[inline]
fn stencil_1d<T: Real>(nodes: &[f64], i: usize, drift: T, diff: T, reaction: T) -> (T, T, T) {
    let n = nodes.len();
    if i == 0 {
        let hp = nodes[1] - nodes[0];
        let d0 = if drift.val() > 0.0 { drift } else { T::zero() };
        return (T::zero(), -d0 / hp + reaction, d0 / hp);
    }
    if i == n - 1 {
        let hm = nodes[n - 1] - nodes[n - 2];
        let dn = if drift.val() < 0.0 { drift } else { T::zero() };
        return (-dn / hm, dn / hm + reaction, T::zero());
    }
    let hm = nodes[i] - nodes[i - 1];
    let hp = nodes[i + 1] - nodes[i];
    let (d2_m, d2_0, d2_p) = fd2_central_weights(nodes, i);
    let (d1_m, d1_0, d1_p) = fd1_central_weights(nodes, i);

    let mu_v = drift.val();
    let diff_v = diff.val();
    // Use central difference when off-diagonals stay non-negative; upwind otherwise.
    let central_m = diff_v * d2_m + mu_v * d1_m;
    let central_p = diff_v * d2_p + mu_v * d1_p;
    if central_m >= -1e-14 && central_p >= -1e-14 && diff_v > 0.0 {
        (
            diff * d2_m + drift * d1_m,
            diff * d2_0 + drift * d1_0 + reaction,
            diff * d2_p + drift * d1_p,
        )
    } else if mu_v >= 0.0 {
        (
            diff * d2_m,
            diff * d2_0 - drift / hp + reaction,
            diff * d2_p + drift / hp,
        )
    } else {
        (
            diff * d2_m - drift / hm,
            diff * d2_0 + drift / hm + reaction,
            diff * d2_p,
        )
    }
}

/// Evaluate 1D Lagrange interpolation (quadratic interior, linear at boundaries) at live `x: T`.
fn interp_1d_live<T: Real>(nodes: &[f64], vals: &[T], x: T) -> T {
    let n = nodes.len();
    let xv = x.val();
    if n == 1 {
        return vals[0];
    }
    if xv <= nodes[0] {
        let h = nodes[1] - nodes[0];
        let w = (x - nodes[0]) / h;
        return vals[0] + (vals[1] - vals[0]) * w;
    }
    if xv >= nodes[n - 1] {
        let h = nodes[n - 1] - nodes[n - 2];
        let w = (x - nodes[n - 2]) / h;
        return vals[n - 2] + (vals[n - 1] - vals[n - 2]) * w;
    }
    let hi = nodes.partition_point(|&nd| nd <= xv).clamp(1, n - 1);
    let lo = hi - 1;
    // Choose 3-point quadratic stencil when interior and well-conditioned.
    if n >= 3 {
        let i0 = if lo == 0 {
            0
        } else if hi == n - 1 {
            n - 3
        } else if (xv - nodes[lo]).abs() <= (nodes[hi] - xv).abs() {
            lo - 1
        } else {
            lo
        };
        let (x0, x1, x2) = (nodes[i0], nodes[i0 + 1], nodes[i0 + 2]);
        let l0 = ((x - x1) * (x - x2)) / ((x0 - x1) * (x0 - x2));
        let l1 = ((x - x0) * (x - x2)) / ((x1 - x0) * (x1 - x2));
        let l2 = ((x - x0) * (x - x1)) / ((x2 - x0) * (x2 - x1));
        vals[i0] * l0 + vals[i0 + 1] * l1 + vals[i0 + 2] * l2
    } else {
        let w = (x - nodes[lo]) / (nodes[hi] - nodes[lo]);
        vals[lo] * (T::one() - w) + vals[hi] * w
    }
}

/// Build time grid covering `[0.0, t_max]` and including all sorted `event_times` and model
/// vol breakpoints, returning `(times, is_rannacher_step)`.
fn build_time_grid(
    t_max: f64,
    event_times: &[f64],
    breakpoints: &[f64],
    steps_per_year: usize,
    rannacher_steps: usize,
) -> SvJyResult<(Vec<f64>, Vec<bool>)> {
    let mut anchors = vec![0.0, t_max];
    for &t in event_times {
        if t > 1e-12 && t < t_max - 1e-12 {
            anchors.push(t);
        }
    }
    for &bp in breakpoints {
        if bp > 1e-12 && bp < t_max - 1e-12 {
            anchors.push(bp);
        }
    }
    anchors.sort_by(f64::total_cmp);
    anchors.dedup_by(|a, b| (*a - *b).abs() <= 1e-11);

    let is_event = |t: f64| {
        (t - t_max).abs() <= 1e-11 || event_times.iter().any(|&et| (et - t).abs() <= 1e-11)
    };

    let mut times = vec![0.0];
    let mut ran_flags = Vec::new();
    for seg in anchors.windows(2) {
        let (ta, tb) = (seg[0], seg[1]);
        let dt_seg = tb - ta;
        if dt_seg <= 1e-12 {
            continue;
        }
        let n_sub = ((dt_seg * steps_per_year as f64).ceil() as usize).max(1);
        let h = dt_seg / (n_sub as f64);
        let do_ran = rannacher_steps > 0 && is_event(tb);
        // Sub-steps forward from ta to tb; the last step before tb is split into 2 half-steps if do_ran.
        for k in 1..n_sub {
            times.push(ta + (k as f64) * h);
            ran_flags.push(false);
        }
        if do_ran {
            let t_prev = ta + ((n_sub - 1) as f64) * h;
            let n_ran = rannacher_steps.max(2);
            for r in 1..=n_ran {
                times.push(t_prev + h * (r as f64) / (n_ran as f64));
                ran_flags.push(true);
            }
        } else {
            times.push(tb);
            ran_flags.push(false);
        }
    }
    ensure(
        times.len() <= MAX_TIME_STEPS + 1,
        SvJyInflationError::InvalidGridConfig("time step count exceeded MAX_TIME_STEPS"),
    )?;
    Ok((times, ran_flags))
}

// ============================================================================
// 1. 2D (z, V) HV-ADI PDE Engine: Bermudan ZCIIS Swaption (Exact Reduction!)
// ============================================================================

/// Bermudan Zero-Coupon Inflation Swap (ZCIIS) swaption specification.
///
/// At any exercise date $t_k \in \text{exercise\_times}$ ($0 < t_1 < \dots < t_M \le T_m$),
/// the holder may enter a spot-base ZCIIS maturing at $T_m$ paying
/// $N \bigl(I(T_m)/I_{\mathrm{base}} - K_R\bigr)$ (if `is_payer = true`, receiving inflation)
/// or its negative (if `is_payer = false`).
#[derive(Clone, Debug, PartialEq)]
pub struct SvJyBermudanZciisSwaption<T: Real = f64> {
    pub notional: T,
    pub strike_ratio: T,
    pub exercise_times: Vec<f64>,
    pub maturity_time: f64,
    pub discount_factor_tm: T,
    pub forward_cpi_ratio_tm: T,
    pub is_payer: bool,
}

impl<T: Real> SvJyBermudanZciisSwaption<T> {
    pub fn validate(&self) -> SvJyResult<()> {
        ensure(
            pos_finite(self.notional)
                && pos_finite(self.strike_ratio)
                && pos_finite(self.discount_factor_tm)
                && pos_finite(self.forward_cpi_ratio_tm)
                && self.maturity_time.is_finite()
                && self.maturity_time > 0.0
                && !self.exercise_times.is_empty(),
            SvJyInflationError::InvalidParameters("invalid Bermudan ZCIIS swaption terms"),
        )?;
        for (i, &t) in self.exercise_times.iter().enumerate() {
            ensure(
                t.is_finite()
                    && t > 0.0
                    && t <= self.maturity_time + 1e-12
                    && (i == 0 || t > self.exercise_times[i - 1] + 1e-12),
                SvJyInflationError::InvalidDates,
            )?;
        }
        Ok(())
    }
}

/// Exact 2D `(z, V)` Hundsdorfer–Verwer ADI PDE pricer for [`SvJyBermudanZciisSwaption`].
///
/// Exploits the exact $\mathbb{Q}_n^{T_m}$ reduction of the 6-state SV-JY model to the 2D
/// Markovian system $(z_t = \ln(F_I(t, T_m)/F_I(0, T_m)), V_t)$, so a single-date Bermudan
/// ZCIIS swaption converges directly to the exact Riccati–COS / Riccati–Lewis European price.
pub fn price_bermudan_zciis_swaption_adi<T: Real>(
    model: &SvJyModel<T>,
    swaption: &SvJyBermudanZciisSwaption<T>,
    cfg: &SvJyAdiConfig,
) -> SvJyResult<T> {
    TapeScope::rollback_on_err(|| {
        swaption.validate()?;
        let t_last = *swaption.exercise_times.last().unwrap();
        cfg.validate_2d(t_last)?;
        let p = model.params();

        let (z_half, v_max) = if let Some((_, y_hw, vm)) = cfg.fixed_domain {
            ensure(
                y_hw.is_finite() && y_hw > 0.0 && vm.is_finite() && vm > p.v0.val(),
                SvJyInflationError::InvalidGridConfig("invalid fixed_domain bounds"),
            )?;
            (y_hw, vm)
        } else {
            let (_, c2) = model.primal_cumulants(
                t_last,
                0.0,
                swaption.maturity_time,
                swaption.maturity_time,
                SvJyRiccatiConfig::default(),
            )?;
            let sigma_z = c2.sqrt().max(0.02);
            let z_strike = (swaption.strike_ratio.val() / swaption.forward_cpi_ratio_tm.val()).ln();
            let zh = (6.0 * sigma_z).max(z_strike.abs() + 4.0 * sigma_z).min(4.0);
            let v_mean = p.v0.val().max(p.theta_v.val());
            let v_std = if p.xi_v.val() > 0.0 {
                p.xi_v.val() * (v_mean * t_last.min(10.0) / (2.0 * p.kappa_v.val().max(0.1))).sqrt()
            } else {
                0.0
            };
            let vm = (v_mean + 7.0 * v_std).max(3.0 * v_mean).max(2.0);
            (zh, vm)
        };
        let z_nodes = build_symmetric_sinh_grid(cfg.n_y, 0.0, z_half, cfg.stretch_xy);
        let v_nodes = build_variance_sinh_grid(cfg.n_v, v_max, cfg.stretch_v);

        let (ny, nv) = (z_nodes.len(), v_nodes.len());
        let n_tot = ny * nv;
        let idx = |iy: usize, iv: usize| iv * ny + iy;

        let (times, ran_flags) = build_time_grid(
            t_last,
            &swaption.exercise_times,
            model.merged_breakpoints(),
            cfg.steps_per_year,
            cfg.rannacher_steps,
        )?;

        let exercise_payoff = |iy: usize| -> T {
            let fwd = swaption.forward_cpi_ratio_tm * T::from_f64(z_nodes[iy]).exp();
            let raw = if swaption.is_payer {
                swaption.notional * (fwd - swaption.strike_ratio)
            } else {
                swaption.notional * (swaption.strike_ratio - fwd)
            };
            smax(raw, T::zero(), cfg.smooth_exercise_eps)
        };

        let mut u = vec![T::zero(); n_tot];
        for iv in 0..nv {
            for iy in 0..ny {
                u[idx(iy, iv)] = exercise_payoff(iy);
            }
        }

        // Precompute cross-derivative 1st-diff weights on interior nodes.
        let mut wz_cross = vec![(0.0, 0.0, 0.0); ny];
        for (iy, slot) in wz_cross.iter_mut().enumerate().take(ny - 1).skip(1) {
            *slot = fd1_central_weights(&z_nodes, iy);
        }
        let mut wv_cross = vec![(0.0, 0.0, 0.0); nv];
        for (iv, slot) in wv_cross.iter_mut().enumerate().take(nv - 1).skip(1) {
            *slot = fd1_central_weights(&v_nodes, iv);
        }

        // Scratch buffers for 2D HV-ADI.
        let mut y0 = vec![T::zero(); n_tot];
        let mut y1 = vec![T::zero(); n_tot];
        let mut y2 = vec![T::zero(); n_tot];
        let mut lu = vec![T::zero(); n_tot];
        let mut ly = vec![T::zero(); n_tot];
        let max_dim = ny.max(nv);
        let (mut lo_b, mut dg_b, mut up_b, mut rhs_b, mut out_b, mut scr_b) = (
            vec![T::zero(); max_dim],
            vec![T::zero(); max_dim],
            vec![T::zero(); max_dim],
            vec![T::zero(); max_dim],
            vec![T::zero(); max_dim],
            vec![T::zero(); max_dim],
        );

        let eval_2d_ops =
            |t_mid: f64, src: &[T], dst_l: &mut [T], az: &mut [(T, T, T)], av: &mut [(T, T, T)]| {
                let (var_f, cov_fv, kv_tilde) =
                    model.forward_cpi_diffusion(t_mid, swaption.maturity_time);
                let xi = p.xi_v;
                let xi2 = xi * xi;
                let cross_c = xi * cov_fv;
                let kv_th = p.kappa_v * p.theta_v;

                for iv in 0..nv {
                    let v = v_nodes[iv];
                    let drift_z = var_f * (-0.5 * v);
                    let diff_z = var_f * (0.5 * v);
                    for iy in 0..ny {
                        az[idx(iy, iv)] = stencil_1d(&z_nodes, iy, drift_z, diff_z, T::zero());
                    }
                }
                for iv in 0..nv {
                    let v = v_nodes[iv];
                    let drift_v = kv_th - kv_tilde * v;
                    let diff_v = xi2 * (0.5 * v);
                    av[iv] = stencil_1d(&v_nodes, iv, drift_v, diff_v, T::zero());
                }

                for iv in 0..nv {
                    let v = v_nodes[iv];
                    let (vm, v0c, vp) = av[iv];
                    for iy in 0..ny {
                        let k = idx(iy, iv);
                        let (zm, z0c, zp) = az[k];
                        let mut val = z0c * src[k];
                        if iy > 0 {
                            val += zm * src[k - 1];
                        }
                        if iy + 1 < ny {
                            val += zp * src[k + 1];
                        }
                        val += v0c * src[k];
                        if iv > 0 {
                            val += vm * src[idx(iy, iv - 1)];
                        }
                        if iv + 1 < nv {
                            val += vp * src[idx(iy, iv + 1)];
                        }
                        if iy > 0 && iy + 1 < ny && iv > 0 && iv + 1 < nv && v > 0.0 {
                            let (azm, az0, azp) = wz_cross[iy];
                            let (avm, av0, avp) = wv_cross[iv];
                            let dz_m = src[idx(iy - 1, iv - 1)] * azm
                                + src[idx(iy, iv - 1)] * az0
                                + src[idx(iy + 1, iv - 1)] * azp;
                            let dz_0 = src[idx(iy - 1, iv)] * azm
                                + src[idx(iy, iv)] * az0
                                + src[idx(iy + 1, iv)] * azp;
                            let dz_p = src[idx(iy - 1, iv + 1)] * azm
                                + src[idx(iy, iv + 1)] * az0
                                + src[idx(iy + 1, iv + 1)] * azp;
                            let mixed = dz_m * avm + dz_0 * av0 + dz_p * avp;
                            val += mixed * (cross_c * v);
                        }
                        dst_l[k] = val;
                    }
                }
            };

        let mut az = vec![(T::zero(), T::zero(), T::zero()); n_tot];
        let mut av = vec![(T::zero(), T::zero(), T::zero()); nv];

        for step in (0..times.len() - 1).rev() {
            let dt = times[step + 1] - times[step];
            let t_mid = 0.5 * (times[step] + times[step + 1]);
            let is_ran = ran_flags[step];
            let th = if is_ran { 1.0 } else { cfg.theta };
            let th_dt = th * dt;

            eval_2d_ops(t_mid, &u, &mut lu, &mut az, &mut av);
            for k in 0..n_tot {
                y0[k] = u[k] + lu[k] * dt;
            }

            // Stage 1: Z-sweep (I - th dt Az) Y1 = Y0 - th dt Az U
            for iv in 0..nv {
                for iy in 0..ny {
                    let k = idx(iy, iv);
                    let (zm, z0c, zp) = az[k];
                    let mut az_u = z0c * u[k];
                    if iy > 0 {
                        az_u += zm * u[k - 1];
                    }
                    if iy + 1 < ny {
                        az_u += zp * u[k + 1];
                    }
                    rhs_b[iy] = y0[k] - az_u * th_dt;
                    dg_b[iy] = T::one() - z0c * th_dt;
                    if iy > 0 {
                        lo_b[iy - 1] = -zm * th_dt;
                    }
                    if iy + 1 < ny {
                        up_b[iy] = -zp * th_dt;
                    }
                }
                solve_tridiagonal(
                    &lo_b[..ny - 1],
                    &dg_b[..ny],
                    &up_b[..ny - 1],
                    &rhs_b[..ny],
                    &mut out_b[..ny],
                    &mut scr_b[..ny],
                );
                for iy in 0..ny {
                    y1[idx(iy, iv)] = out_b[iy];
                }
            }

            // Stage 2: V-sweep (I - th dt Av) Y2 = Y1 - th dt Av U
            for iy in 0..ny {
                for iv in 0..nv {
                    let k = idx(iy, iv);
                    let (vm, v0c, vp) = av[iv];
                    let mut av_u = v0c * u[k];
                    if iv > 0 {
                        av_u += vm * u[idx(iy, iv - 1)];
                    }
                    if iv + 1 < nv {
                        av_u += vp * u[idx(iy, iv + 1)];
                    }
                    rhs_b[iv] = y1[k] - av_u * th_dt;
                    dg_b[iv] = T::one() - v0c * th_dt;
                    if iv > 0 {
                        lo_b[iv - 1] = -vm * th_dt;
                    }
                    if iv + 1 < nv {
                        up_b[iv] = -vp * th_dt;
                    }
                }
                solve_tridiagonal(
                    &lo_b[..nv - 1],
                    &dg_b[..nv],
                    &up_b[..nv - 1],
                    &rhs_b[..nv],
                    &mut out_b[..nv],
                    &mut scr_b[..nv],
                );
                for iv in 0..nv {
                    y2[idx(iy, iv)] = out_b[iv];
                }
            }

            if is_ran {
                u.copy_from_slice(&y2);
            } else {
                // Hundsdorfer–Verwer corrector stage (mu = 0.5).
                eval_2d_ops(t_mid, &y2, &mut ly, &mut az, &mut av);
                for k in 0..n_tot {
                    y0[k] += (ly[k] - lu[k]) * (0.5 * dt);
                }
                for iv in 0..nv {
                    for iy in 0..ny {
                        let k = idx(iy, iv);
                        let (zm, z0c, zp) = az[k];
                        let mut az_y = z0c * y2[k];
                        if iy > 0 {
                            az_y += zm * y2[k - 1];
                        }
                        if iy + 1 < ny {
                            az_y += zp * y2[k + 1];
                        }
                        rhs_b[iy] = y0[k] - az_y * th_dt;
                        dg_b[iy] = T::one() - z0c * th_dt;
                        if iy > 0 {
                            lo_b[iy - 1] = -zm * th_dt;
                        }
                        if iy + 1 < ny {
                            up_b[iy] = -zp * th_dt;
                        }
                    }
                    solve_tridiagonal(
                        &lo_b[..ny - 1],
                        &dg_b[..ny],
                        &up_b[..ny - 1],
                        &rhs_b[..ny],
                        &mut out_b[..ny],
                        &mut scr_b[..ny],
                    );
                    for iy in 0..ny {
                        y1[idx(iy, iv)] = out_b[iy];
                    }
                }
                for iy in 0..ny {
                    for iv in 0..nv {
                        let k = idx(iy, iv);
                        let (vm, v0c, vp) = av[iv];
                        let mut av_y = v0c * y2[k];
                        if iv > 0 {
                            av_y += vm * y2[idx(iy, iv - 1)];
                        }
                        if iv + 1 < nv {
                            av_y += vp * y2[idx(iy, iv + 1)];
                        }
                        rhs_b[iv] = y1[k] - av_y * th_dt;
                        dg_b[iv] = T::one() - v0c * th_dt;
                        if iv > 0 {
                            lo_b[iv - 1] = -vm * th_dt;
                        }
                        if iv + 1 < nv {
                            up_b[iv] = -vp * th_dt;
                        }
                    }
                    solve_tridiagonal(
                        &lo_b[..nv - 1],
                        &dg_b[..nv],
                        &up_b[..nv - 1],
                        &rhs_b[..nv],
                        &mut out_b[..nv],
                        &mut scr_b[..nv],
                    );
                    for iv in 0..nv {
                        u[idx(iy, iv)] = out_b[iv];
                    }
                }
            }

            // Apply earlier Bermudan exercise if times[step] is an exercise date.
            let t_now = times[step];
            if step > 0
                && swaption
                    .exercise_times
                    .iter()
                    .any(|&et| (et - t_now).abs() <= 1e-11)
            {
                for iv in 0..nv {
                    for iy in 0..ny {
                        let k = idx(iy, iv);
                        u[k] = smax(u[k], exercise_payoff(iy), cfg.smooth_exercise_eps);
                    }
                }
            }
        }

        // Interpolate at z = 0 and live v0: T.
        let mut slice_v = Vec::with_capacity(nv);
        for iv in 0..nv {
            let row = &u[iv * ny..(iv + 1) * ny];
            slice_v.push(interp_1d_live(&z_nodes, row, T::zero()));
        }
        let price = swaption.discount_factor_tm * interp_1d_live(&v_nodes, &slice_v, p.v0);
        ensure(
            price.all_lanes_finite(),
            SvJyInflationError::NumericalFailure("non-finite 2D HV-ADI Bermudan ZCIIS price"),
        )?;
        Ok(price)
    })
}

// ============================================================================
// Shared 3D HV-ADI Step Engine (Used by Bermudan YYIIS & Callable Linkers)
// ============================================================================

struct Adi3dAxes {
    x: Vec<f64>,
    y: Vec<f64>,
    v: Vec<f64>,
    wx_c: Vec<(f64, f64, f64)>,
    wy_c: Vec<(f64, f64, f64)>,
    wv_c: Vec<(f64, f64, f64)>,
}

impl Adi3dAxes {
    fn new(x: Vec<f64>, y: Vec<f64>, v: Vec<f64>) -> Self {
        let mut wx_c = vec![(0.0, 0.0, 0.0); x.len()];
        for (i, slot) in wx_c.iter_mut().enumerate().take(x.len() - 1).skip(1) {
            *slot = fd1_central_weights(&x, i);
        }
        let mut wy_c = vec![(0.0, 0.0, 0.0); y.len()];
        for (i, slot) in wy_c.iter_mut().enumerate().take(y.len() - 1).skip(1) {
            *slot = fd1_central_weights(&y, i);
        }
        let mut wv_c = vec![(0.0, 0.0, 0.0); v.len()];
        for (i, slot) in wv_c.iter_mut().enumerate().take(v.len() - 1).skip(1) {
            *slot = fd1_central_weights(&v, i);
        }
        Self {
            x,
            y,
            v,
            wx_c,
            wy_c,
            wv_c,
        }
    }

    #[inline]
    fn idx(&self, ix: usize, iy: usize, iv: usize) -> usize {
        (iv * self.y.len() + iy) * self.x.len() + ix
    }

    #[inline]
    fn n_tot(&self) -> usize {
        self.x.len() * self.y.len() * self.v.len()
    }

    fn eval_at_origin<T: Real>(&self, u: &[T], v0: T) -> T {
        let (nx, ny, nv) = (self.x.len(), self.y.len(), self.v.len());
        let mut v_slice = Vec::with_capacity(nv);
        let mut y_slice = vec![T::zero(); ny];
        for iv in 0..nv {
            for (iy, ys) in y_slice.iter_mut().enumerate() {
                let row_start = (iv * ny + iy) * nx;
                *ys = interp_1d_live(&self.x, &u[row_start..row_start + nx], T::zero());
            }
            v_slice.push(interp_1d_live(&self.y, &y_slice, T::zero()));
        }
        interp_1d_live(&self.v, &v_slice, v0)
    }
}

/// Instantaneous 3D operator coefficients evaluated at `t_mid`.
struct Adi3dCoeffs<T: Real> {
    /// X drift = `drift_x0 + drift_x_x * x` (linear in `x`), X diff = `diff_x_v * v`, reaction = `-x`.
    drift_x0: T,
    drift_x_x: T,
    diff_x_v: T,
    /// Y drift = `drift_y0 + drift_y_x * x + drift_y_y * y + drift_y_v * v`, Y diff = `diff_y_v * v`.
    drift_y0: T,
    drift_y_x: T,
    drift_y_y: T,
    drift_y_v: T,
    diff_y_v: T,
    /// V drift = `drift_v0 + drift_v_v * v`, V diff = `diff_v_v * v`.
    drift_v0: T,
    drift_v_v: T,
    diff_v_v: T,
    /// Mixed derivative coefficients multiplying `v`: `c_xy * v * d_xy`, `c_xv * v * d_xv`, `c_yv * v * d_yv`.
    c_xy_v: T,
    c_xv_v: T,
    c_yv_v: T,
}

struct Adi3dScratch<T: Real> {
    y0: Vec<T>,
    y1: Vec<T>,
    y2: Vec<T>,
    y3: Vec<T>,
    lu: Vec<T>,
    ly: Vec<T>,
    lo: Vec<T>,
    dg: Vec<T>,
    up: Vec<T>,
    rhs: Vec<T>,
    out: Vec<T>,
    scr: Vec<T>,
}

impl<T: Real> Adi3dScratch<T> {
    fn new(axes: &Adi3dAxes) -> Self {
        let n_tot = axes.n_tot();
        let m = axes.x.len().max(axes.y.len()).max(axes.v.len());
        Self {
            y0: vec![T::zero(); n_tot],
            y1: vec![T::zero(); n_tot],
            y2: vec![T::zero(); n_tot],
            y3: vec![T::zero(); n_tot],
            lu: vec![T::zero(); n_tot],
            ly: vec![T::zero(); n_tot],
            lo: vec![T::zero(); m],
            dg: vec![T::zero(); m],
            up: vec![T::zero(); m],
            rhs: vec![T::zero(); m],
            out: vec![T::zero(); m],
            scr: vec![T::zero(); m],
        }
    }
}

fn eval_3d_operator<T: Real>(axes: &Adi3dAxes, c: &Adi3dCoeffs<T>, src: &[T], dst: &mut [T]) {
    let (nx, ny, nv) = (axes.x.len(), axes.y.len(), axes.v.len());
    let has_xy = c.c_xy_v.val().abs() > 0.0 || c.c_xy_v.has_nonzero_derivative_lanes();
    let has_xv = c.c_xv_v.val().abs() > 0.0 || c.c_xv_v.has_nonzero_derivative_lanes();
    let has_yv = c.c_yv_v.val().abs() > 0.0 || c.c_yv_v.has_nonzero_derivative_lanes();

    for iv in 0..nv {
        let v = axes.v[iv];
        let (vm, v0c, vp) = stencil_1d(
            &axes.v,
            iv,
            c.drift_v0 + c.drift_v_v * v,
            c.diff_v_v * v,
            T::zero(),
        );
        for iy in 0..ny {
            let yv = axes.y[iy];
            for ix in 0..nx {
                let xv = axes.x[ix];
                let k = axes.idx(ix, iy, iv);
                let (xm, x0c, xp) = stencil_1d(
                    &axes.x,
                    ix,
                    c.drift_x0 + c.drift_x_x * xv,
                    c.diff_x_v * v,
                    T::from_f64(-xv),
                );
                let (ym, y0c, yp) = stencil_1d(
                    &axes.y,
                    iy,
                    c.drift_y0 + c.drift_y_x * xv + c.drift_y_y * yv + c.drift_y_v * v,
                    c.diff_y_v * v,
                    T::zero(),
                );
                let mut val = (x0c + y0c + v0c) * src[k];
                if ix > 0 {
                    val += xm * src[k - 1];
                }
                if ix + 1 < nx {
                    val += xp * src[k + 1];
                }
                if iy > 0 {
                    val += ym * src[axes.idx(ix, iy - 1, iv)];
                }
                if iy + 1 < ny {
                    val += yp * src[axes.idx(ix, iy + 1, iv)];
                }
                if iv > 0 {
                    val += vm * src[axes.idx(ix, iy, iv - 1)];
                }
                if iv + 1 < nv {
                    val += vp * src[axes.idx(ix, iy, iv + 1)];
                }

                if v > 0.0 {
                    if has_xy && ix > 0 && ix + 1 < nx && iy > 0 && iy + 1 < ny {
                        let (axm, ax0, axp) = axes.wx_c[ix];
                        let (aym, ay0, ayp) = axes.wy_c[iy];
                        let dx_m = src[axes.idx(ix - 1, iy - 1, iv)] * axm
                            + src[axes.idx(ix, iy - 1, iv)] * ax0
                            + src[axes.idx(ix + 1, iy - 1, iv)] * axp;
                        let dx_0 = src[axes.idx(ix - 1, iy, iv)] * axm
                            + src[axes.idx(ix, iy, iv)] * ax0
                            + src[axes.idx(ix + 1, iy, iv)] * axp;
                        let dx_p = src[axes.idx(ix - 1, iy + 1, iv)] * axm
                            + src[axes.idx(ix, iy + 1, iv)] * ax0
                            + src[axes.idx(ix + 1, iy + 1, iv)] * axp;
                        val += (dx_m * aym + dx_0 * ay0 + dx_p * ayp) * (c.c_xy_v * v);
                    }
                    if has_xv && ix > 0 && ix + 1 < nx && iv > 0 && iv + 1 < nv {
                        let (axm, ax0, axp) = axes.wx_c[ix];
                        let (avm, av0, avp) = axes.wv_c[iv];
                        let dx_m = src[axes.idx(ix - 1, iy, iv - 1)] * axm
                            + src[axes.idx(ix, iy, iv - 1)] * ax0
                            + src[axes.idx(ix + 1, iy, iv - 1)] * axp;
                        let dx_0 = src[axes.idx(ix - 1, iy, iv)] * axm
                            + src[axes.idx(ix, iy, iv)] * ax0
                            + src[axes.idx(ix + 1, iy, iv)] * axp;
                        let dx_p = src[axes.idx(ix - 1, iy, iv + 1)] * axm
                            + src[axes.idx(ix, iy, iv + 1)] * ax0
                            + src[axes.idx(ix + 1, iy, iv + 1)] * axp;
                        val += (dx_m * avm + dx_0 * av0 + dx_p * avp) * (c.c_xv_v * v);
                    }
                    if has_yv && iy > 0 && iy + 1 < ny && iv > 0 && iv + 1 < nv {
                        let (aym, ay0, ayp) = axes.wy_c[iy];
                        let (avm, av0, avp) = axes.wv_c[iv];
                        let dy_m = src[axes.idx(ix, iy - 1, iv - 1)] * aym
                            + src[axes.idx(ix, iy, iv - 1)] * ay0
                            + src[axes.idx(ix, iy + 1, iv - 1)] * ayp;
                        let dy_0 = src[axes.idx(ix, iy - 1, iv)] * aym
                            + src[axes.idx(ix, iy, iv)] * ay0
                            + src[axes.idx(ix, iy + 1, iv)] * ayp;
                        let dy_p = src[axes.idx(ix, iy - 1, iv + 1)] * aym
                            + src[axes.idx(ix, iy, iv + 1)] * ay0
                            + src[axes.idx(ix, iy + 1, iv + 1)] * ayp;
                        val += (dy_m * avm + dy_0 * av0 + dy_p * avp) * (c.c_yv_v * v);
                    }
                }
                dst[k] = val;
            }
        }
    }
}

fn solve_3d_sweeps<T: Real>(
    axes: &Adi3dAxes,
    c: &Adi3dCoeffs<T>,
    th_dt: f64,
    base: &[T],
    rhs0: &[T],
    out_final: &mut [T],
    scr: &mut Adi3dScratch<T>,
) {
    let (nx, ny, nv) = (axes.x.len(), axes.y.len(), axes.v.len());
    // Sweep 1: X-lines (I - th_dt Ax) Y1 = rhs0 - th_dt Ax base
    for iv in 0..nv {
        let v = axes.v[iv];
        for iy in 0..ny {
            for ix in 0..nx {
                let xv = axes.x[ix];
                let k = axes.idx(ix, iy, iv);
                let (xm, x0c, xp) = stencil_1d(
                    &axes.x,
                    ix,
                    c.drift_x0 + c.drift_x_x * xv,
                    c.diff_x_v * v,
                    T::from_f64(-xv),
                );
                let mut ax_b = x0c * base[k];
                if ix > 0 {
                    ax_b += xm * base[k - 1];
                }
                if ix + 1 < nx {
                    ax_b += xp * base[k + 1];
                }
                scr.rhs[ix] = rhs0[k] - ax_b * th_dt;
                scr.dg[ix] = T::one() - x0c * th_dt;
                if ix > 0 {
                    scr.lo[ix - 1] = -xm * th_dt;
                }
                if ix + 1 < nx {
                    scr.up[ix] = -xp * th_dt;
                }
            }
            solve_tridiagonal(
                &scr.lo[..nx - 1],
                &scr.dg[..nx],
                &scr.up[..nx - 1],
                &scr.rhs[..nx],
                &mut scr.out[..nx],
                &mut scr.scr[..nx],
            );
            for ix in 0..nx {
                scr.y1[axes.idx(ix, iy, iv)] = scr.out[ix];
            }
        }
    }

    // Sweep 2: Y-lines (I - th_dt Ay) Y2 = Y1 - th_dt Ay base
    for iv in 0..nv {
        let v = axes.v[iv];
        for ix in 0..nx {
            let xv = axes.x[ix];
            for iy in 0..ny {
                let yv = axes.y[iy];
                let k = axes.idx(ix, iy, iv);
                let (ym, y0c, yp) = stencil_1d(
                    &axes.y,
                    iy,
                    c.drift_y0 + c.drift_y_x * xv + c.drift_y_y * yv + c.drift_y_v * v,
                    c.diff_y_v * v,
                    T::zero(),
                );
                let mut ay_b = y0c * base[k];
                if iy > 0 {
                    ay_b += ym * base[axes.idx(ix, iy - 1, iv)];
                }
                if iy + 1 < ny {
                    ay_b += yp * base[axes.idx(ix, iy + 1, iv)];
                }
                scr.rhs[iy] = scr.y1[k] - ay_b * th_dt;
                scr.dg[iy] = T::one() - y0c * th_dt;
                if iy > 0 {
                    scr.lo[iy - 1] = -ym * th_dt;
                }
                if iy + 1 < ny {
                    scr.up[iy] = -yp * th_dt;
                }
            }
            solve_tridiagonal(
                &scr.lo[..ny - 1],
                &scr.dg[..ny],
                &scr.up[..ny - 1],
                &scr.rhs[..ny],
                &mut scr.out[..ny],
                &mut scr.scr[..ny],
            );
            for iy in 0..ny {
                scr.y2[axes.idx(ix, iy, iv)] = scr.out[iy];
            }
        }
    }

    // Sweep 3: V-lines (I - th_dt Av) out = Y2 - th_dt Av base
    for iy in 0..ny {
        for ix in 0..nx {
            for iv in 0..nv {
                let v = axes.v[iv];
                let k = axes.idx(ix, iy, iv);
                let (vm, v0c, vp) = stencil_1d(
                    &axes.v,
                    iv,
                    c.drift_v0 + c.drift_v_v * v,
                    c.diff_v_v * v,
                    T::zero(),
                );
                let mut av_b = v0c * base[k];
                if iv > 0 {
                    av_b += vm * base[axes.idx(ix, iy, iv - 1)];
                }
                if iv + 1 < nv {
                    av_b += vp * base[axes.idx(ix, iy, iv + 1)];
                }
                scr.rhs[iv] = scr.y2[k] - av_b * th_dt;
                scr.dg[iv] = T::one() - v0c * th_dt;
                if iv > 0 {
                    scr.lo[iv - 1] = -vm * th_dt;
                }
                if iv + 1 < nv {
                    scr.up[iv] = -vp * th_dt;
                }
            }
            solve_tridiagonal(
                &scr.lo[..nv - 1],
                &scr.dg[..nv],
                &scr.up[..nv - 1],
                &scr.rhs[..nv],
                &mut scr.out[..nv],
                &mut scr.scr[..nv],
            );
            for iv in 0..nv {
                out_final[axes.idx(ix, iy, iv)] = scr.out[iv];
            }
        }
    }
}

fn step_3d_hv_adi<T: Real>(
    axes: &Adi3dAxes,
    c: &Adi3dCoeffs<T>,
    dt: f64,
    theta: f64,
    is_rannacher: bool,
    u: &mut [T],
    scr: &mut Adi3dScratch<T>,
) {
    let n_tot = axes.n_tot();
    let th = if is_rannacher { 1.0 } else { theta };
    let th_dt = th * dt;
    eval_3d_operator(axes, c, u, &mut scr.lu);
    for k in 0..n_tot {
        scr.y0[k] = u[k] + scr.lu[k] * dt;
    }
    let mut pred = std::mem::take(&mut scr.y3);
    let rhs0 = std::mem::take(&mut scr.y0);
    solve_3d_sweeps(axes, c, th_dt, u, &rhs0, &mut pred, scr);
    scr.y0 = rhs0;
    if is_rannacher {
        u.copy_from_slice(&pred);
        scr.y3 = pred;
        return;
    }
    eval_3d_operator(axes, c, &pred, &mut scr.ly);
    for k in 0..n_tot {
        scr.y0[k] += (scr.ly[k] - scr.lu[k]) * (0.5 * dt);
    }
    let rhs_corr = std::mem::take(&mut scr.y0);
    solve_3d_sweeps(axes, c, th_dt, &pred, &rhs_corr, u, scr);
    scr.y0 = rhs_corr;
    scr.y3 = pred;
}

// ============================================================================
// 2. 3D (x_n, x_r, V) HV-ADI PDE Engine: Bermudan YYIIS Swaption
// ============================================================================

/// Bermudan Year-on-Year Inflation Swap (YYIIS) swaption specification.
///
/// Underlying swap covers annual/periodic intervals $[T_j, T_{j+1}]$ for $j = 0 \dots m-1$,
/// paying $N \tau_j (I(T_{j+1})/I(T_j) - 1 - K)$ at $T_{j+1}$.
/// `exercise_period_indices` lists indices $k \in \{0 \dots m-1\}$ with $T_k > 0$ at which the
/// holder may exercise into the remaining periods $j = k \dots m-1$.
#[derive(Clone, Debug, PartialEq)]
pub struct SvJyBermudanYyiisSwaption<T: Real = f64> {
    pub notional: T,
    pub fixed_rate: T,
    /// Period schedule dates $T_0 < T_1 < \dots < T_m$ in years (length $m + 1$).
    pub period_times: Vec<f64>,
    /// Indices $k$ into `period_times` with $T_k > 0$ and $k < m$.
    pub exercise_period_indices: Vec<usize>,
    /// Nominal zero-coupon discount factors $P_n(0, T_j)$ for $j = 0 \dots m$.
    pub nominal_discounts: Vec<T>,
    /// Forward CPI ratios $I_{\mathrm{fwd}}(0, T_j) / I_0$ for $j = 0 \dots m$.
    pub forward_cpi_ratios: Vec<T>,
    /// `true` receives YoY inflation and pays `fixed_rate`.
    pub is_payer: bool,
}

impl<T: Real> SvJyBermudanYyiisSwaption<T> {
    pub fn validate(&self) -> SvJyResult<()> {
        let m_plus_1 = self.period_times.len();
        ensure(
            m_plus_1 >= 2
                && self.nominal_discounts.len() == m_plus_1
                && self.forward_cpi_ratios.len() == m_plus_1
                && pos_finite(self.notional)
                && self.fixed_rate.all_lanes_finite()
                && !self.exercise_period_indices.is_empty(),
            SvJyInflationError::InvalidParameters("invalid Bermudan YYIIS swaption terms"),
        )?;
        for j in 0..m_plus_1 {
            ensure(
                self.period_times[j].is_finite()
                    && self.period_times[j] >= 0.0
                    && (j == 0 || self.period_times[j] > self.period_times[j - 1] + 1e-12)
                    && pos_finite(self.nominal_discounts[j])
                    && pos_finite(self.forward_cpi_ratios[j]),
                SvJyInflationError::InvalidDates,
            )?;
        }
        for (pos, &k) in self.exercise_period_indices.iter().enumerate() {
            ensure(
                k < m_plus_1 - 1
                    && self.period_times[k] > 0.0
                    && (pos == 0 || k > self.exercise_period_indices[pos - 1]),
                SvJyInflationError::InvalidDates,
            )?;
        }
        Ok(())
    }
}

/// Precomputed affine convexity coefficients $(\psi_0^{(j)}(T_k), \psi_V^{(j)}(T_k))$ for
/// $P_n(T_k, T_{j+1})\mathbb{E}_{T_k}^{\mathbb{Q}_n^{T_{j+1}}}[I(T_{j+1})/I(T_j)]
/// = P_n(T_k, T_j)\frac{P_r(T_k, T_{j+1})}{P_r(T_k, T_j)} e^{\psi_0^{(j)}(T_k) + \psi_V^{(j)}(T_k) V(T_k)}$
/// across all exercise dates $T_k$.
pub(crate) fn precompute_yyiis_convexity<T: Real>(
    model: &SvJyModel<T>,
    swaption: &SvJyBermudanYyiisSwaption<T>,
    riccati_cfg: SvJyRiccatiConfig,
) -> SvJyResult<Vec<Vec<(T, T)>>> {
    let m = swaption.period_times.len() - 1;
    let mut table = Vec::with_capacity(swaption.exercise_period_indices.len());
    for &k in &swaption.exercise_period_indices {
        let tk = swaption.period_times[k];
        let mut row = Vec::with_capacity(m - k);
        for j in k..m {
            let tj = swaption.period_times[j];
            let tj1 = swaption.period_times[j + 1];
            if j == k {
                row.push((T::zero(), T::zero()));
            } else {
                // Backward from T_j to T_k under Q_n^{T_{j+1}} (t1 = T_j, t2 = T_{j+1}, t_pay = T_{j+1}, w = 1).
                let res = integrate_sv_jy_riccati_window(
                    model,
                    tk,
                    tj,
                    tj,
                    tj1,
                    tj1,
                    SvJyComplex::one(),
                    riccati_cfg,
                )?;
                row.push((res.psi_0.re, res.psi_v.re));
            }
        }
        table.push(row);
    }
    Ok(table)
}

/// Exact affine time-$T_k$ YYIIS swap value at state $(x_n, y_n, x_r, y_r, V)$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn yyiis_swap_value_at<T: Real>(
    model: &SvJyModel<T>,
    swaption: &SvJyBermudanYyiisSwaption<T>,
    k_idx: usize,
    conv_row: &[(T, T)],
    x_n: T,
    y_n: T,
    x_r: T,
    y_r: T,
    v: T,
) -> SvJyResult<T> {
    let m = swaption.period_times.len() - 1;
    let tk = swaption.period_times[k_idx];
    let p0_k = swaption.nominal_discounts[k_idx];
    let pr0_k = p0_k * swaption.forward_cpi_ratios[k_idx];
    let one_plus_k = T::one() + swaption.fixed_rate;
    let mut acc = T::zero();
    for (offset, j) in (k_idx..m).enumerate() {
        let tj = swaption.period_times[j];
        let tj1 = swaption.period_times[j + 1];
        let tau = tj1 - tj;
        let pn_j =
            model.nominal_bond_price(tk, tj, p0_k, swaption.nominal_discounts[j], x_n, y_n)?;
        let pn_j1 =
            model.nominal_bond_price(tk, tj1, p0_k, swaption.nominal_discounts[j + 1], x_n, y_n)?;
        let pr0_j = swaption.nominal_discounts[j] * swaption.forward_cpi_ratios[j];
        let pr0_j1 = swaption.nominal_discounts[j + 1] * swaption.forward_cpi_ratios[j + 1];
        let pr_j = model.real_bond_price(tk, tj, pr0_k, pr0_j, x_r, y_r)?;
        let pr_j1 = model.real_bond_price(tk, tj1, pr0_k, pr0_j1, x_r, y_r)?;
        let (psi0, psiv) = conv_row[offset];
        let conv = (psi0 + psiv * v).exp();
        let yoy_pv = pn_j * (pr_j1 / pr_j) * conv - one_plus_k * pn_j1;
        acc += yoy_pv * tau;
    }
    let signed = if swaption.is_payer { acc } else { -acc };
    Ok(swaption.notional * signed)
}

/// 3D `(x_n, x_r, V)` Hundsdorfer–Verwer ADI PDE pricer for [`SvJyBermudanYyiisSwaption`].
pub fn price_bermudan_yyiis_swaption_adi<T: Real>(
    model: &SvJyModel<T>,
    swaption: &SvJyBermudanYyiisSwaption<T>,
    cfg: &SvJyAdiConfig,
) -> SvJyResult<T> {
    TapeScope::rollback_on_err(|| {
        swaption.validate()?;
        let last_k = *swaption.exercise_period_indices.last().unwrap();
        let t_last = swaption.period_times[last_k];
        cfg.validate_3d(t_last)?;

        let p = model.params();
        let ex_times: Vec<f64> = swaption
            .exercise_period_indices
            .iter()
            .map(|&k| swaption.period_times[k])
            .collect();
        let conv_table = precompute_yyiis_convexity(model, swaption, SvJyRiccatiConfig::default())?;

        let (x_hw, xr_hw, v_max) = if let Some((xh, yh, vm)) = cfg.fixed_domain {
            ensure(
                xh.is_finite()
                    && xh > 0.0
                    && yh.is_finite()
                    && yh > 0.0
                    && vm.is_finite()
                    && vm > p.v0.val(),
                SvJyInflationError::InvalidGridConfig("invalid fixed_domain bounds"),
            )?;
            (xh, yh, vm)
        } else {
            let v_scale = p.v0.val().max(p.theta_v.val()).sqrt();
            let sn_max = p
                .sigma_n
                .sigmas
                .iter()
                .map(|s| s.val())
                .fold(0.0_f64, f64::max);
            let sr_max = p
                .sigma_r
                .sigmas
                .iter()
                .map(|s| s.val())
                .fold(0.0_f64, f64::max);
            let xh = (5.5 * sn_max * v_scale * t_last.sqrt()).max(0.03);
            let xrh = (5.5 * sr_max * v_scale * t_last.sqrt()).max(0.03);
            let v_mean = p.v0.val().max(p.theta_v.val());
            let v_std = if p.xi_v.val() > 0.0 {
                p.xi_v.val() * (v_mean * t_last.min(10.0) / (2.0 * p.kappa_v.val().max(0.1))).sqrt()
            } else {
                0.0
            };
            let vm = (v_mean + 6.5 * v_std).max(3.0 * v_mean).max(2.0);
            (xh, xrh, vm)
        };

        let axes = Adi3dAxes::new(
            build_symmetric_sinh_grid(cfg.n_x, 0.0, x_hw, cfg.stretch_xy),
            build_symmetric_sinh_grid(cfg.n_y, 0.0, xr_hw, cfg.stretch_xy),
            build_variance_sinh_grid(cfg.n_v, v_max, cfg.stretch_v),
        );
        let (times, ran_flags) = build_time_grid(
            t_last,
            &ex_times,
            model.merged_breakpoints(),
            cfg.steps_per_year,
            cfg.rannacher_steps,
        )?;

        let eval_ex_grid = |ex_pos: usize, dst: &mut [T], merge_max: bool| -> SvJyResult<()> {
            let k_idx = swaption.exercise_period_indices[ex_pos];
            let tk = swaption.period_times[k_idx];
            let p0_k = swaption.nominal_discounts[k_idx];
            let yn_bar = model.mean_cheyette_y(true, tk);
            let yr_bar = model.mean_cheyette_y(false, tk);
            for iv in 0..axes.v.len() {
                let vv = T::from_f64(axes.v[iv]);
                for iy in 0..axes.y.len() {
                    let xr = T::from_f64(axes.y[iy]);
                    for ix in 0..axes.x.len() {
                        let xn = T::from_f64(axes.x[ix]);
                        let swap_val = yyiis_swap_value_at(
                            model,
                            swaption,
                            k_idx,
                            &conv_table[ex_pos],
                            xn,
                            yn_bar,
                            xr,
                            yr_bar,
                            vv,
                        )?;
                        let deflated = p0_k * smax(swap_val, T::zero(), cfg.smooth_exercise_eps);
                        let id = axes.idx(ix, iy, iv);
                        dst[id] = if merge_max {
                            smax(dst[id], deflated, cfg.smooth_exercise_eps)
                        } else {
                            deflated
                        };
                    }
                }
            }
            Ok(())
        };

        let mut u = vec![T::zero(); axes.n_tot()];
        eval_ex_grid(swaption.exercise_period_indices.len() - 1, &mut u, false)?;
        let mut scr = Adi3dScratch::new(&axes);

        for step in (0..times.len() - 1).rev() {
            let dt = times[step + 1] - times[step];
            let t_mid = 0.5 * (times[step] + times[step + 1]);
            let sn = p.sigma_n.at(t_mid);
            let sr = p.sigma_r.at(t_mid);
            let si = p.sigma_i.at(t_mid);
            let coeffs = Adi3dCoeffs {
                drift_x0: model.mean_cheyette_y(true, t_mid),
                drift_x_x: -p.kappa_n,
                diff_x_v: sn * sn * 0.5,
                drift_y0: model.mean_cheyette_y(false, t_mid),
                drift_y_x: T::zero(),
                drift_y_y: -p.kappa_r,
                drift_y_v: -p.corr.rho_ri * sr * si,
                diff_y_v: sr * sr * 0.5,
                drift_v0: p.kappa_v * p.theta_v,
                drift_v_v: -p.kappa_v,
                diff_v_v: p.xi_v * p.xi_v * 0.5,
                c_xy_v: p.corr.rho_nr * sn * sr,
                c_xv_v: p.corr.rho_nv * sn * p.xi_v,
                c_yv_v: p.corr.rho_rv * sr * p.xi_v,
            };
            step_3d_hv_adi(
                &axes,
                &coeffs,
                dt,
                cfg.theta,
                ran_flags[step],
                &mut u,
                &mut scr,
            );
            let t_now = times[step];
            if step > 0
                && let Some(pos) = ex_times.iter().position(|&et| (et - t_now).abs() <= 1e-11)
            {
                eval_ex_grid(pos, &mut u, true)?;
            }
        }

        let price = axes.eval_at_origin(&u, p.v0);
        ensure(
            price.all_lanes_finite(),
            SvJyInflationError::NumericalFailure("non-finite 3D HV-ADI Bermudan YYIIS price"),
        )?;
        Ok(price)
    })
}

// ============================================================================
// 3. 3D (x_n, y_tilde_I, V) HV-ADI PDE: Callable/Putable Floored Linker + OAS
// ============================================================================

/// Whether a Bermudan call/put strike on an inflation-linked bond is quoted in nominal
/// currency units or indexed to CPI ($K_{\mathrm{real}} \cdot I(t)/I_{\mathrm{base}}$).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvJyLinkerStrikeType {
    Nominal,
    Real,
}

/// Real inflation-indexed coupon on a [`SvJyCallableFlooredLinker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyLinkerCoupon<T: Real = f64> {
    pub payment_time: f64,
    pub accrual_fraction: f64,
    pub real_coupon_rate: T,
    pub discount_factor: T,
    pub forward_cpi_ratio: T,
}

/// Bermudan call or put exercise event on a [`SvJyCallableFlooredLinker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyLinkerExerciseEvent<T: Real = f64> {
    pub time: f64,
    /// `true` = issuer call ($\min(V, K)$), `false` = holder put ($\max(V, K)$).
    pub is_call: bool,
    pub strike_type: SvJyLinkerStrikeType,
    /// Clean strike price in bond notional currency (or real par units if `Real`).
    pub strike_price: T,
    /// Accrued interest in the same units as `strike_price` (added to obtain dirty strike).
    pub accrued_interest: T,
    pub discount_factor: T,
    pub forward_cpi_ratio: T,
}

/// Callable / Putable Floored Inflation-Linked Bond (TIPS / OATi) specification.
///
/// Pays real coupons $N c_j \tau_j I(T_j)/I_{\mathrm{base}}$, terminal floored principal
/// $N \max(K_{\mathrm{floor}}, I(T_M)/I_{\mathrm{base}})$, and optional Bermudan real or
/// nominal call/put events.
#[derive(Clone, Debug, PartialEq)]
pub struct SvJyCallableFlooredLinker<T: Real = f64> {
    pub notional: T,
    pub maturity_time: f64,
    pub maturity_discount_factor: T,
    pub maturity_forward_cpi_ratio: T,
    /// Terminal principal deflation floor ratio (typically `1.0` for 0% TIPS/OATi floor).
    pub deflation_floor_ratio: T,
    pub accrued_at_valuation: T,
    pub coupons: Vec<SvJyLinkerCoupon<T>>,
    pub events: Vec<SvJyLinkerExerciseEvent<T>>,
}

impl<T: Real> SvJyCallableFlooredLinker<T> {
    pub fn validate(&self) -> SvJyResult<()> {
        ensure(
            pos_finite(self.notional)
                && self.maturity_time.is_finite()
                && self.maturity_time > 0.0
                && pos_finite(self.maturity_discount_factor)
                && pos_finite(self.maturity_forward_cpi_ratio)
                && nonneg_finite(self.deflation_floor_ratio)
                && self.accrued_at_valuation.all_lanes_finite(),
            SvJyInflationError::InvalidParameters("invalid callable floored linker terms"),
        )?;
        for c in &self.coupons {
            ensure(
                c.payment_time.is_finite()
                    && c.payment_time > 0.0
                    && c.payment_time <= self.maturity_time + 1e-12
                    && c.accrual_fraction.is_finite()
                    && c.accrual_fraction > 0.0
                    && c.real_coupon_rate.all_lanes_finite()
                    && pos_finite(c.discount_factor)
                    && pos_finite(c.forward_cpi_ratio),
                SvJyInflationError::InvalidParameters("invalid linker coupon"),
            )?;
        }
        for e in &self.events {
            ensure(
                e.time.is_finite()
                    && e.time > 0.0
                    && e.time < self.maturity_time - 1e-11
                    && pos_finite(e.strike_price)
                    && e.accrued_interest.all_lanes_finite()
                    && pos_finite(e.discount_factor)
                    && pos_finite(e.forward_cpi_ratio),
                SvJyInflationError::InvalidParameters("invalid linker call/put event"),
            )?;
        }
        for i in 0..self.events.len() {
            let ei = &self.events[i];
            for ej in &self.events[(i + 1)..] {
                if (ei.time - ej.time).abs() <= 1e-11 {
                    ensure(
                        ei.is_call != ej.is_call,
                        SvJyInflationError::InvalidParameters(
                            "duplicate linker call/put event at the same exercise time",
                        ),
                    )?;
                    let (call_ev, put_ev) = if ei.is_call { (ei, ej) } else { (ej, ei) };
                    if call_ev.strike_type == put_ev.strike_type {
                        let call_dirty = (call_ev.strike_price + call_ev.accrued_interest).val();
                        let put_dirty = (put_ev.strike_price + put_ev.accrued_interest).val();
                        ensure(
                            put_ev.strike_price.val() <= call_ev.strike_price.val()
                                && put_dirty <= call_dirty,
                            SvJyInflationError::InvalidParameters(
                                "simultaneous linker put_strike must be <= call_strike",
                            ),
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn map_scalars<U: Real>(&self, mut f: impl FnMut(T) -> U) -> SvJyCallableFlooredLinker<U> {
        SvJyCallableFlooredLinker {
            notional: f(self.notional),
            maturity_time: self.maturity_time,
            maturity_discount_factor: f(self.maturity_discount_factor),
            maturity_forward_cpi_ratio: f(self.maturity_forward_cpi_ratio),
            deflation_floor_ratio: f(self.deflation_floor_ratio),
            accrued_at_valuation: f(self.accrued_at_valuation),
            coupons: self
                .coupons
                .iter()
                .map(|c| SvJyLinkerCoupon {
                    payment_time: c.payment_time,
                    accrual_fraction: c.accrual_fraction,
                    real_coupon_rate: f(c.real_coupon_rate),
                    discount_factor: f(c.discount_factor),
                    forward_cpi_ratio: f(c.forward_cpi_ratio),
                })
                .collect(),
            events: self
                .events
                .iter()
                .map(|e| SvJyLinkerExerciseEvent {
                    time: e.time,
                    is_call: e.is_call,
                    strike_type: e.strike_type,
                    strike_price: f(e.strike_price),
                    accrued_interest: f(e.accrued_interest),
                    discount_factor: f(e.discount_factor),
                    forward_cpi_ratio: f(e.forward_cpi_ratio),
                })
                .collect(),
        }
    }

    /// Return a bullet (non-callable, non-putable) copy of this floored inflation-linked bond.
    pub fn as_bullet(&self) -> Self {
        let mut out = self.clone();
        out.events.clear();
        out
    }
}

/// Valuation breakdown for a [`SvJyCallableFlooredLinker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyLinkerValuation<T: Real = f64> {
    pub dirty_npv: T,
    pub clean_npv: T,
    pub bullet_dirty_npv: T,
    pub embedded_option_value: T,
    pub deflation_floor_npv: T,
}

/// 1D-IFT Option-Adjusted Spread (OAS), Duration (OAD), and Convexity (OAC) report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyLinkerOasReport<T: Real = f64> {
    pub oas: T,
    pub oad: T,
    pub oac: T,
    pub dirty_npv: T,
    pub clean_npv: T,
    pub dv_ds: T,
    pub d2v_ds2: T,
}

/// Internal 3D `(x_n, y_tilde_I, V)` PDE solver returning `(dirty, d_dirty/ds, d^2_dirty/ds^2)`.
fn solve_linker_3d_adi_jets<T: Real>(
    model: &SvJyModel<T>,
    linker: &SvJyCallableFlooredLinker<T>,
    oas: T,
    cfg: &SvJyAdiConfig,
    compute_jets: bool,
) -> SvJyResult<(T, T, T)> {
    linker.validate()?;
    ensure(
        oas.all_lanes_finite(),
        SvJyInflationError::InvalidParameters("non-finite OAS spread"),
    )?;
    let t_mat = linker.maturity_time;
    cfg.validate_3d(t_mat)?;

    let p = model.params();
    let (x_hw, y_hw, v_max) = if let Some((xh, yh, vm)) = cfg.fixed_domain {
        ensure(
            xh.is_finite()
                && xh > 0.0
                && yh.is_finite()
                && yh > 0.0
                && vm.is_finite()
                && vm > p.v0.val(),
            SvJyInflationError::InvalidGridConfig("invalid fixed_domain bounds"),
        )?;
        (xh, yh, vm)
    } else {
        let (_, c2_cpi) =
            model.primal_cumulants(t_mat, 0.0, t_mat, t_mat, SvJyRiccatiConfig::default())?;
        let v_scale = p.v0.val().max(p.theta_v.val()).sqrt();
        let sn_max = p
            .sigma_n
            .sigmas
            .iter()
            .map(|s| s.val())
            .fold(0.0_f64, f64::max);
        let xh = (5.5 * sn_max * v_scale * t_mat.sqrt()).max(0.03);
        let yh = (5.5 * c2_cpi.sqrt()).clamp(0.20, 4.0);
        let v_mean = p.v0.val().max(p.theta_v.val());
        let v_std = if p.xi_v.val() > 0.0 {
            p.xi_v.val() * (v_mean * t_mat.min(10.0) / (2.0 * p.kappa_v.val().max(0.1))).sqrt()
        } else {
            0.0
        };
        let vm = (v_mean + 6.5 * v_std).max(3.0 * v_mean).max(2.0);
        (xh, yh, vm)
    };

    let axes = Adi3dAxes::new(
        build_symmetric_sinh_grid(cfg.n_x, 0.0, x_hw, cfg.stretch_xy),
        build_symmetric_sinh_grid(cfg.n_y, 0.0, y_hw, cfg.stretch_xy),
        build_variance_sinh_grid(cfg.n_v, v_max, cfg.stretch_v),
    );
    let mut special_times: Vec<f64> = linker.coupons.iter().map(|c| c.payment_time).collect();
    special_times.extend(linker.events.iter().map(|e| e.time));
    let (times, ran_flags) = build_time_grid(
        t_mat,
        &special_times,
        model.merged_breakpoints(),
        cfg.steps_per_year,
        cfg.rannacher_steps,
    )?;

    let n_tot = axes.n_tot();
    let mut u = vec![T::zero(); n_tot];
    let mut du = if compute_jets {
        vec![T::zero(); n_tot]
    } else {
        Vec::new()
    };
    let mut d2u = if compute_jets {
        vec![T::zero(); n_tot]
    } else {
        Vec::new()
    };

    // Terminal floored principal + any coupon paid at maturity.
    let exp_s_m = (-oas * t_mat).exp();
    let df_m = linker.maturity_discount_factor * exp_s_m;
    let eps = cfg.smooth_exercise_eps;
    for iy in 0..axes.y.len() {
        let ey = T::from_f64(axes.y[iy]).exp();
        let ratio = linker.maturity_forward_cpi_ratio * ey;
        let princ = if linker.deflation_floor_ratio.val() > 0.0 {
            linker.notional * smax(ratio, linker.deflation_floor_ratio, eps)
        } else {
            linker.notional * ratio
        };
        let mut cash = df_m * princ;
        for c in &linker.coupons {
            if (c.payment_time - t_mat).abs() <= 1e-11 {
                cash += (c.discount_factor * exp_s_m)
                    * linker.notional
                    * c.real_coupon_rate
                    * c.accrual_fraction
                    * (c.forward_cpi_ratio * ey);
            }
        }
        let d_cash = -cash * t_mat;
        let d2_cash = cash * (t_mat * t_mat);
        for iv in 0..axes.v.len() {
            for ix in 0..axes.x.len() {
                let k = axes.idx(ix, iy, iv);
                u[k] = cash;
                if compute_jets {
                    du[k] = d_cash;
                    d2u[k] = d2_cash;
                }
            }
        }
    }

    let mut scr = Adi3dScratch::new(&axes);
    for step in (0..times.len() - 1).rev() {
        let dt = times[step + 1] - times[step];
        let t_mid = 0.5 * (times[step] + times[step + 1]);
        let sn = p.sigma_n.at(t_mid);
        let sr = p.sigma_r.at(t_mid);
        let si = p.sigma_i.at(t_mid);
        let gr = model.g_real(t_mid, t_mat);
        let ar = sr * gr;
        // Exact reduced y_tilde_I = y_I - G_r(t, T_M) x_r - 0.5 G_r^2 y_r diffusion:
        let sig_tilde_sq = si * si - ar * si * p.corr.rho_ri * 2.0 + ar * ar;
        let sig_tilde_sq = if sig_tilde_sq.val() <= 0.0 {
            T::zero()
        } else {
            sig_tilde_sq
        };
        let cov_n_yt = sn * (si * p.corr.rho_ni - ar * p.corr.rho_nr);
        let cov_yt_v = p.xi_v * (si * p.corr.rho_iv - ar * p.corr.rho_rv);

        let coeffs = Adi3dCoeffs {
            drift_x0: model.mean_cheyette_y(true, t_mid),
            drift_x_x: -p.kappa_n,
            diff_x_v: sn * sn * 0.5,
            drift_y0: T::zero(),
            drift_y_x: T::one(),
            drift_y_y: T::zero(),
            drift_y_v: -sig_tilde_sq * 0.5,
            diff_y_v: sig_tilde_sq * 0.5,
            drift_v0: p.kappa_v * p.theta_v,
            drift_v_v: -p.kappa_v,
            diff_v_v: p.xi_v * p.xi_v * 0.5,
            c_xy_v: cov_n_yt,
            c_xv_v: p.corr.rho_nv * sn * p.xi_v,
            c_yv_v: cov_yt_v,
        };

        step_3d_hv_adi(
            &axes,
            &coeffs,
            dt,
            cfg.theta,
            ran_flags[step],
            &mut u,
            &mut scr,
        );
        if compute_jets {
            step_3d_hv_adi(
                &axes,
                &coeffs,
                dt,
                cfg.theta,
                ran_flags[step],
                &mut du,
                &mut scr,
            );
            step_3d_hv_adi(
                &axes,
                &coeffs,
                dt,
                cfg.theta,
                ran_flags[step],
                &mut d2u,
                &mut scr,
            );
        }

        let t_now = times[step];
        if step == 0 {
            continue;
        }

        // Apply Bermudan call/put exercise at t_now (ex-coupon, before adding coupon at t_now).
        for ev in &linker.events {
            if (ev.time - t_now).abs() > 1e-11 {
                continue;
            }
            let exp_s = (-oas * t_now).exp();
            let scale_df = ev.discount_factor * exp_s;
            let base_strike = ev.strike_price + ev.accrued_interest;
            for iy in 0..axes.y.len() {
                let k_val = match ev.strike_type {
                    SvJyLinkerStrikeType::Nominal => scale_df * base_strike,
                    SvJyLinkerStrikeType::Real => {
                        scale_df
                            * base_strike
                            * (ev.forward_cpi_ratio * T::from_f64(axes.y[iy]).exp())
                    }
                };
                let dk = -k_val * t_now;
                let d2k = k_val * (t_now * t_now);
                for iv in 0..axes.v.len() {
                    for ix in 0..axes.x.len() {
                        let id = axes.idx(ix, iy, iv);
                        if compute_jets {
                            let (nv, wa, cur) = if ev.is_call {
                                smin_with_weights(u[id], k_val, eps)
                            } else {
                                smax_with_weights(u[id], k_val, eps)
                            };
                            let wb = T::one() - wa;
                            let diff_d = du[id] - dk;
                            let ndu = wa * du[id] + wb * dk;
                            let nd2u = if ev.is_call {
                                wa * d2u[id] + wb * d2k - cur * diff_d * diff_d
                            } else {
                                wa * d2u[id] + wb * d2k + cur * diff_d * diff_d
                            };
                            u[id] = nv;
                            du[id] = ndu;
                            d2u[id] = nd2u;
                        } else {
                            u[id] = if ev.is_call {
                                smin(u[id], k_val, eps)
                            } else {
                                smax(u[id], k_val, eps)
                            };
                        }
                    }
                }
            }
        }

        // Add any intermediate real coupon paid at t_now.
        for c in &linker.coupons {
            if (c.payment_time - t_now).abs() > 1e-11 {
                continue;
            }
            let exp_s = (-oas * t_now).exp();
            let cf_base = (c.discount_factor * exp_s)
                * linker.notional
                * c.real_coupon_rate
                * c.accrual_fraction
                * c.forward_cpi_ratio;
            for iy in 0..axes.y.len() {
                let cf = cf_base * T::from_f64(axes.y[iy]).exp();
                let dcf = -cf * t_now;
                let d2cf = cf * (t_now * t_now);
                for iv in 0..axes.v.len() {
                    for ix in 0..axes.x.len() {
                        let id = axes.idx(ix, iy, iv);
                        u[id] += cf;
                        if compute_jets {
                            du[id] += dcf;
                            d2u[id] += d2cf;
                        }
                    }
                }
            }
        }
    }

    let dirty = axes.eval_at_origin(&u, p.v0);
    let d1 = if compute_jets {
        axes.eval_at_origin(&du, p.v0)
    } else {
        T::zero()
    };
    let d2 = if compute_jets {
        axes.eval_at_origin(&d2u, p.v0)
    } else {
        T::zero()
    };
    ensure(
        all_finite(&[dirty, d1, d2]),
        SvJyInflationError::NumericalFailure("non-finite 3D HV-ADI linker valuation"),
    )?;
    Ok((dirty, d1, d2))
}

/// Price a [`SvJyCallableFlooredLinker`] (bullet, callable, putable, or callable+putable) via
/// the 3D `(x_n, y_tilde_I, V)` HV-ADI PDE solver with exact Fourier deflation-floor breakdown.
pub fn price_callable_floored_linker_adi<T: Real>(
    model: &SvJyModel<T>,
    linker: &SvJyCallableFlooredLinker<T>,
    oas: T,
    cfg: &SvJyAdiConfig,
) -> SvJyResult<SvJyLinkerValuation<T>> {
    TapeScope::rollback_on_err(|| {
        let (dirty_npv, _, _) = solve_linker_3d_adi_jets(model, linker, oas, cfg, false)?;
        let bullet_dirty_npv = if linker.events.is_empty() {
            dirty_npv
        } else {
            solve_linker_3d_adi_jets(model, &linker.as_bullet(), oas, cfg, false)?.0
        };
        let df_m_oas = linker.maturity_discount_factor * (-oas * linker.maturity_time).exp();
        let deflation_floor_npv = if linker.deflation_floor_ratio.val() > 0.0 {
            model
                .price_deflation_floor(
                    linker.notional,
                    df_m_oas,
                    linker.maturity_time,
                    linker.maturity_time,
                    linker.maturity_forward_cpi_ratio,
                    linker.deflation_floor_ratio,
                    SvJyFourierConfig::default(),
                )?
                .npv
        } else {
            T::zero()
        };
        Ok(SvJyLinkerValuation {
            dirty_npv,
            clean_npv: dirty_npv - linker.accrued_at_valuation,
            bullet_dirty_npv,
            embedded_option_value: dirty_npv - bullet_dirty_npv,
            deflation_floor_npv,
        })
    })
}

/// Solve Option-Adjusted Spread (`OAS`), Option-Adjusted Duration (`OAD`), and Option-Adjusted
/// Convexity (`OAC`) for a [`SvJyCallableFlooredLinker`] via bracketed Brent + exact 1D-IFT lift
/// through [`ql_ad::try_ift_lift_1d`].
pub fn solve_callable_floored_linker_oas<T: Real>(
    model: &SvJyModel<T>,
    linker: &SvJyCallableFlooredLinker<T>,
    target_dirty_price: T,
    cfg: &SvJyAdiConfig,
) -> SvJyResult<SvJyLinkerOasReport<T>> {
    TapeScope::rollback_on_err(|| {
        linker.validate()?;
        ensure(
            pos_finite(target_dirty_price),
            SvJyInflationError::InvalidParameters("target_dirty_price must be > 0"),
        )?;
        let m0 = model.map_scalars(Real::val);
        let l0 = linker.map_scalars(Real::val);
        let tgt0 = target_dirty_price.val();

        let eval_f64 = |s: f64| -> f64 {
            solve_linker_3d_adi_jets(&m0, &l0, s, cfg, false)
                .map(|(v, _, _)| v - tgt0)
                .unwrap_or(f64::NAN)
        };
        let (mut lo, mut hi) = (-0.15_f64, 0.15_f64);
        let mut flo = eval_f64(lo);
        let mut fhi = eval_f64(hi);
        for _ in 0..8 {
            if flo.is_finite() && fhi.is_finite() && flo * fhi <= 0.0 {
                break;
            }
            lo = (lo * 2.0).max(-1.0);
            hi = (hi * 2.0).min(2.0);
            flo = eval_f64(lo);
            fhi = eval_f64(hi);
        }
        ensure(
            flo.is_finite() && fhi.is_finite() && flo * fhi <= 0.0,
            SvJyInflationError::OasSolveFailed,
        )?;
        let mut s_star = brent_solve(eval_f64, lo, hi, 1e-13, 120)
            .map_err(|_| SvJyInflationError::OasSolveFailed)?;
        // One Newton polish on primal using exact PDE dV/ds.
        for _ in 0..3 {
            let (v, dv, _) = solve_linker_3d_adi_jets(&m0, &l0, s_star, cfg, true)?;
            let r = v - tgt0;
            if r.abs() <= 1e-12 * tgt0.max(1.0) || dv.abs() <= 1e-18 {
                break;
            }
            let cand = s_star - r / dv;
            if cand.is_finite() && cand >= lo && cand <= hi {
                s_star = cand;
            } else {
                break;
            }
        }

        // Single live <T: Real> pass at s_star gives residual, live slope f_x: T, and exact primal f_xx.
        let (v_star, dv_star, d2v_star) =
            solve_linker_3d_adi_jets(model, linker, T::from_f64(s_star), cfg, true)?;
        let oas = try_ift_lift_1d(
            s_star,
            |_| v_star - target_dirty_price,
            dv_star,
            d2v_star.val(),
        )?;

        // Evaluate final live (dirty, dV/ds, d^2V/ds^2) at lifted oas: T.
        let (dirty_npv, dv_ds, d2v_ds2) = solve_linker_3d_adi_jets(model, linker, oas, cfg, true)?;
        let oad = -dv_ds / dirty_npv;
        let oac = d2v_ds2 / dirty_npv;
        ensure(
            all_finite(&[oas, oad, oac, dirty_npv, dv_ds, d2v_ds2]),
            SvJyInflationError::NumericalFailure("non-finite 1D-IFT OAS/OAD/OAC"),
        )?;
        Ok(SvJyLinkerOasReport {
            oas,
            oad,
            oac,
            dirty_npv,
            clean_npv: dirty_npv - linker.accrued_at_valuation,
            dv_ds,
            d2v_ds2,
        })
    })
}
