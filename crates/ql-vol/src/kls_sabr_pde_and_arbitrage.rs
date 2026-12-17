//! Kienitz–Lawson–Swayne Shifted-SABR 1D PDE Density and Carr–Madan Static-Arbitrage Checkers.
//!
//! - [`KlsSabrPdeDensity`]: Conservative 1D effective-forward Fokker–Planck PDE solver for shifted
//!   SABR ($\beta \in [0, 1]$, $\nu \ge 0$, $|\rho| < 1$, $F_0 + s > 0$) with absorbing boundaries
//!   $(P_L, P_R)$ at $[F_{\min}, F_{\max}]$ ($F_{\min} \ge -s$), Rannacher Euler startup, and
//!   two-stage $L$-stable Lawson–Swayne DIRK time stepping ($\theta = 1 - \sqrt{2}/2$).
//! - [`CarrMadanMarginalProbability`] & [`CarrMadanSurface`]: Static call-spread, butterfly, and
//!   calendar-spread arbitrage diagnostics following Carr & Madan (2005) and ORE.

use crate::bachelier::{bachelier_price, lift_bachelier_otm_vol};
use crate::black::{black76_undiscounted, lift_black_otm_vol};
use ql_ad::{Real, TapeScope};
use ql_math::solve_tridiagonal;
use thiserror::Error;

const LAWSON_SWAYNE_THETA: f64 = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
const LAWSON_SWAYNE_C2: f64 = std::f64::consts::SQRT_2 + 1.0;
const LAWSON_SWAYNE_C1: f64 = -std::f64::consts::SQRT_2;
const LOG_DOMAIN_CAP: f64 = 25.0;
const EXP_DRIFT_CLAMP: f64 = 50.0;
const CARR_MADAN_TOL: f64 = 1e-10;

// ============================================================================
// Smooth AD-Safe Elementary Helper Functions
// ============================================================================

/// Computes $(e^x - 1) / x$ smoothly across $x = 0$.
#[inline]
fn exprel<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.05 {
        let mut p = T::one();
        for k in (2..=17).rev() {
            p = T::one() + x * p / k as f64;
        }
        p
    } else {
        x.exp_m1() / x
    }
}

/// Computes $\ln(1 + x) / x$ smoothly across $x = 0$ (requires $1 + x > 0$).
#[inline]
fn ln1prel<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.05 {
        let mut p = T::from_f64(-1.0 / 16.0);
        for k in (1..16).rev() {
            let c = if k % 2 == 0 { -1.0 } else { 1.0 } / k as f64;
            p = x * p + c;
        }
        p
    } else {
        x.ln_1p() / x
    }
}

/// Computes $\sinh(x) / x$ smoothly across $x = 0$.
#[inline]
fn sinh_over_x<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.05 {
        let x2 = x * x;
        let mut p = T::one();
        for k in (1..=8).rev() {
            p = T::one() + x2 * p / ((2 * k) as f64 * (2 * k + 1) as f64);
        }
        p
    } else {
        x.sinh() / x
    }
}

/// Computes $(\cosh(x) - 1) / x = 2 \sinh^2(x/2) / x$ smoothly across $x = 0$.
#[inline]
fn coshm1_over_x<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.05 {
        let x2 = x * x;
        let mut p = T::one();
        for k in (1..=8).rev() {
            p = T::one() + x2 * p / ((2 * k + 1) as f64 * (2 * k + 2) as f64);
        }
        x * p * 0.5
    } else {
        let s = (x * 0.5).sinh();
        (s * s * 2.0) / x
    }
}

/// Computes $\frac{1}{\zeta}\ln\!\left(\frac{\sqrt{1 + 2\rho\zeta + \zeta^2} + \zeta + \rho}{1 + \rho}\right)$
/// smoothly across $\zeta = 0$ via $\sum_{n=0}^{16} \frac{P_n(-\rho)}{n + 1}\zeta^n$.
#[inline]
fn sabr_z_over_zeta<T: Real>(zeta: T, rho: T) -> T {
    if zeta.val().abs() <= 0.05 {
        let nr = -rho;
        let mut coeffs = [T::one(); 17];
        let (mut prev, mut curr) = (T::one(), nr);
        coeffs[1] = nr * 0.5;
        for (n, slot) in coeffs.iter_mut().enumerate().skip(2) {
            let next = (nr * curr * (2 * n - 1) as f64 - prev * (n - 1) as f64) / n as f64;
            *slot = next / (n + 1) as f64;
            (prev, curr) = (curr, next);
        }
        let mut p = coeffs[16];
        for &c in coeffs[..16].iter().rev() {
            p = p * zeta + c;
        }
        p
    } else {
        let num = zeta * (zeta + rho * 2.0);
        let d = (T::one() + num).sqrt();
        let dm1 = num / (d + 1.0);
        let nu_z = if (zeta + rho).val() >= 0.0 {
            ((dm1 + zeta) / (T::one() + rho)).ln_1p()
        } else {
            -((dm1 - zeta) / (T::one() - rho)).ln_1p()
        };
        nu_z / zeta
    }
}

// ============================================================================
// Part 1: Kienitz–Lawson–Swayne Shifted-SABR PDE Density
// ============================================================================

/// Error returned by [`KlsSabrPdeDensity`] construction and implied-volatility inversion.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum KlsSabrError {
    #[error("invalid KLS SABR parameters: {0}")]
    InvalidInput(&'static str),
    #[error("implied volatility inversion failed")]
    ImpliedVolFailed,
}

/// Parameters for the Kienitz–Lawson–Swayne shifted-SABR PDE density model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlsSabrParams<T: Real = f64> {
    pub forward: T,
    pub expiry: T,
    pub alpha: T,
    pub beta: T,
    pub rho: T,
    pub nu: T,
    pub shift: T,
}

impl<T: Real> KlsSabrParams<T> {
    /// Validates domain constraints without recording any AD tape operations.
    pub fn validate(&self) -> Result<(), KlsSabrError> {
        let fields = [
            self.forward,
            self.expiry,
            self.alpha,
            self.beta,
            self.rho,
            self.nu,
            self.shift,
        ];
        if !fields.iter().all(Real::all_lanes_finite) {
            return Err(KlsSabrError::InvalidInput(
                "all KLS SABR parameters and derivative lanes must be finite",
            ));
        }
        if self.forward.val() + self.shift.val() <= 0.0 {
            return Err(KlsSabrError::InvalidInput(
                "shifted forward (forward + shift) must be strictly positive",
            ));
        }
        if self.expiry.val() <= 0.0 || self.alpha.val() <= 0.0 {
            return Err(KlsSabrError::InvalidInput(
                "expiry and alpha must be strictly positive",
            ));
        }
        if !(0.0..=1.0).contains(&self.beta.val()) {
            return Err(KlsSabrError::InvalidInput("beta must lie in [0, 1]"));
        }
        if self.rho.val().abs() >= 1.0 || self.nu.val() < 0.0 {
            return Err(KlsSabrError::InvalidInput(
                "rho must lie in (-1, 1) and nu must be non-negative",
            ));
        }
        Ok(())
    }
}

/// Spatial and temporal discretization configuration for [`KlsSabrPdeDensity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlsSabrGridConfig {
    /// Total $z$-grid count including 2 boundary ghost slots (interior cells $= z_{\text{steps}} - 2$, default `102`).
    pub z_steps: usize,
    /// Number of two-stage Lawson–Swayne time steps after 4 Rannacher Euler substeps (default `40`).
    pub t_steps: usize,
    /// Half-width of the initial $z$-domain in standard deviations (default `5.0`).
    pub n_std_dev: f64,
}

impl Default for KlsSabrGridConfig {
    fn default() -> Self {
        Self {
            z_steps: 102,
            t_steps: 40,
            n_std_dev: 5.0,
        }
    }
}

impl KlsSabrGridConfig {
    pub fn validate(&self) -> Result<(), KlsSabrError> {
        if self.z_steps < 5
            || self.t_steps == 0
            || !self.n_std_dev.is_finite()
            || self.n_std_dev <= 0.0
        {
            return Err(KlsSabrError::InvalidInput(
                "grid requires z_steps >= 5, t_steps >= 1, and finite n_std_dev > 0",
            ));
        }
        Ok(())
    }
}

#[inline]
fn y_of_f_raw<T: Real>(params: &KlsSabrParams<T>, f: T) -> T {
    let (f0_s, f_s, omb) = (
        params.forward + params.shift,
        f + params.shift,
        T::one() - params.beta,
    );
    if f_s.val() <= 0.0 {
        if omb.val() <= 0.0 {
            return T::from_f64(f64::NEG_INFINITY);
        }
        return -f0_s.pow(omb) / omb;
    }
    let r = (f - params.forward) / f0_s;
    let u = if r.val().abs() <= 0.5 {
        r.ln_1p()
    } else {
        (f_s / f0_s).ln()
    };
    f0_s.pow(omb) * u * exprel(omb * u)
}

#[inline]
fn f_of_y_raw<T: Real>(params: &KlsSabrParams<T>, y: T) -> T {
    let (f0_s, omb) = (params.forward + params.shift, T::one() - params.beta);
    let v = y / f0_s.pow(omb);
    let a = omb * v;
    if a.val() <= -1.0 {
        return -params.shift;
    }
    f0_s * (v * ln1prel(a)).exp() - params.shift
}

#[inline]
fn z_of_y_raw<T: Real>(params: &KlsSabrParams<T>, y: T) -> T {
    if !y.val().is_finite() {
        return y;
    }
    let y_over_alpha = y / params.alpha;
    y_over_alpha * sabr_z_over_zeta(params.nu * y_over_alpha, params.rho)
}

#[inline]
fn y_of_z_raw<T: Real>(params: &KlsSabrParams<T>, z: T) -> T {
    let w = params.nu * z;
    params.alpha * z * (sinh_over_x(w) + params.rho * coshm1_over_x(w))
}

#[inline]
fn gamma_of_f_raw<T: Real>(params: &KlsSabrParams<T>, f: T, f0_s: T, f0_s_pow_bm1: T) -> T {
    let r = (f - params.forward) / f0_s;
    let u = if r.val().abs() <= 0.5 {
        r.ln_1p()
    } else {
        ((f + params.shift) / f0_s).ln()
    };
    let u_over_r = if r.val().abs() <= 0.05 {
        ln1prel(r)
    } else {
        u / r
    };
    params.beta * f0_s_pow_bm1 * u_over_r * exprel(params.beta * u)
}

/// Kienitz–Lawson–Swayne 1D effective-forward PDE density for shifted SABR.
///
/// Guarantees $Q_j \ge 0$, $P_L, P_R \ge 0$, unit mass $\sum_j Q_j + P_L + P_R = 1$,
/// discrete martingale expectation $\sum_j F_j Q_j + F_{\min} P_L + F_{\max} P_R = F_0$,
/// and exact discrete put-call parity across positive and shifted-negative strikes.
#[derive(Debug, Clone)]
pub struct KlsSabrPdeDensity<T: Real = f64> {
    params: KlsSabrParams<T>,
    config: KlsSabrGridConfig,
    z_min: T,
    z_max: T,
    z_step: T,
    f_min: T,
    f_max: T,
    grid_strikes: Vec<T>,
    cell_edges: Vec<T>,
    prob_masses: Vec<T>,
    p_left: T,
    p_right: T,
    cdf_edges: Vec<T>,
    total_prob: T,
    num_forward: T,
}

impl<T: Real> KlsSabrPdeDensity<T> {
    /// Builds a KLS shifted-SABR PDE density with default [`KlsSabrGridConfig`].
    pub fn new(params: KlsSabrParams<T>) -> Result<Self, KlsSabrError> {
        Self::try_new(params, KlsSabrGridConfig::default())
    }

    /// Builds a KLS shifted-SABR PDE density, rolling back active `ArenaTape` ops on `Err`.
    pub fn try_new(
        params: KlsSabrParams<T>,
        config: KlsSabrGridConfig,
    ) -> Result<Self, KlsSabrError> {
        TapeScope::rollback_on_err(|| Self::try_new_inner(params, config))
    }

    fn try_new_inner(
        params: KlsSabrParams<T>,
        config: KlsSabrGridConfig,
    ) -> Result<Self, KlsSabrError> {
        params.validate()?;
        config.validate()?;

        let m = config.z_steps - 2;
        let f0_s = params.forward + params.shift;
        let z_sym = params.expiry.sqrt() * config.n_std_dev;

        // 1. Construct z-domain respecting F_min >= -s and guarding exponential overflow/underflow.
        let z_floor = if params.beta.val() <= 0.95 {
            z_of_y_raw(&params, y_of_f_raw(&params, -params.shift))
        } else {
            z_of_y_raw(
                &params,
                y_of_f_raw(&params, f0_s * (-LOG_DOMAIN_CAP).exp() - params.shift),
            )
        };
        let lower_clamped = z_floor.val() > -z_sym.val();
        let z_min = if lower_clamped { z_floor } else { -z_sym };

        let z_cap = z_of_y_raw(
            &params,
            y_of_f_raw(&params, f0_s * LOG_DOMAIN_CAP.exp() - params.shift),
        );
        let z_max_init = if z_cap.val() < z_sym.val() {
            z_cap
        } else {
            z_sym
        };
        if !(z_min.val() < 0.0 && z_max_init.val() > 0.0) {
            return Err(KlsSabrError::InvalidInput(
                "degenerate z-domain around forward",
            ));
        }

        // Align interior cell center k0 identically onto z = 0 (F_{k0} = F_0).
        let h0_val = (z_max_init.val() - z_min.val()) / (m as f64);
        let mut z_centers = Vec::with_capacity(m);
        let (k0, z_step, z_max) = if -z_min.val() >= 0.5 * h0_val {
            let mut k0 = ((-z_min.val() / h0_val) - 0.5)
                .round()
                .clamp(0.0, (m - 1) as f64) as usize;
            if z_min.val() + (m as f64) * (-z_min.val() / (k0 as f64 + 0.5)) > z_cap.val() {
                k0 = ((-z_min.val() / h0_val) - 0.5)
                    .ceil()
                    .clamp(0.0, (m - 1) as f64) as usize;
            }
            let h = -z_min / (k0 as f64 + 0.5);
            for k in 0..m {
                z_centers.push(if k == k0 {
                    T::zero()
                } else {
                    z_min + h * (k as f64 + 0.5)
                });
            }
            (k0, h, z_min + h * (m as f64))
        } else {
            let h = z_max_init / (m as f64 - 0.5);
            z_centers.push(T::zero());
            for k in 1..m {
                z_centers.push(h * (k as f64));
            }
            (0usize, h, z_max_init)
        };

        // 2. Map z-grid to strictly increasing F-grid and dual cell edges.
        let f_min = if params.beta.val() <= 0.95 && lower_clamped {
            -params.shift
        } else {
            f_of_y_raw(&params, y_of_z_raw(&params, z_min))
        };
        let f_max = f_of_y_raw(&params, y_of_z_raw(&params, z_max));

        let mut y_int = Vec::with_capacity(m);
        let mut f_int = Vec::with_capacity(m);
        for (k, &zk) in z_centers.iter().enumerate() {
            if k == k0 {
                y_int.push(T::zero());
                f_int.push(params.forward);
            } else {
                let yk = y_of_z_raw(&params, zk);
                y_int.push(yk);
                f_int.push(f_of_y_raw(&params, yk));
            }
        }
        if !f_min.all_lanes_finite()
            || !f_max.all_lanes_finite()
            || f_int[0].val() <= f_min.val()
            || f_max.val() <= f_int[m - 1].val()
            || f_int
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() + params.shift.val() <= 0.0)
            || f_int.windows(2).any(|w| w[1].val() <= w[0].val())
        {
            return Err(KlsSabrError::InvalidInput(
                "grid collapsed or became non-finite",
            ));
        }

        // Ghost spacings delta[0] = 2(F_0 - F_min), delta[k] = F_k - F_{k-1}, delta[m] = 2(F_max - F_{m-1}).
        let mut delta = Vec::with_capacity(m + 1);
        let mut cell_edges = Vec::with_capacity(m + 1);
        delta.push((f_int[0] - f_min) * 2.0);
        cell_edges.push(f_min);
        for k in 1..m {
            delta.push(f_int[k] - f_int[k - 1]);
            cell_edges.push((f_int[k - 1] + f_int[k]) * 0.5);
        }
        delta.push((f_max - f_int[m - 1]) * 2.0);
        cell_edges.push(f_max);

        // 3. Spatial diffusion factors C_k^2 / h_k and exponential drift rates rho * nu * alpha * Gamma_k.
        let alpha2 = params.alpha * params.alpha;
        let two_rho_alpha_nu = params.rho * params.alpha * params.nu * 2.0;
        let nu2 = params.nu * params.nu;
        let f0_s_pow_bm1 = f0_s.pow(params.beta - T::one());

        let mut base_a = Vec::with_capacity(m);
        let mut drift_rate = Vec::with_capacity(m);
        for k in 0..m {
            let yk = y_int[k];
            let width = (delta[k] + delta[k + 1]) * 0.5;
            let vol_sq = alpha2 + two_rho_alpha_nu * yk + nu2 * yk * yk;
            let a_k = (vol_sq * (f_int[k] + params.shift).pow(params.beta * 2.0)) / width;
            if !a_k.all_lanes_finite() || a_k.val() <= 0.0 {
                return Err(KlsSabrError::InvalidInput(
                    "non-positive or non-finite diffusion",
                ));
            }
            base_a.push(a_k);
            let gk = gamma_of_f_raw(&params, f_int[k], f0_s, f0_s_pow_bm1);
            let total_arg = (params.rho * params.nu * params.alpha * gk * params.expiry)
                .max_val(T::from_f64(-EXP_DRIFT_CLAMP))
                .min_val(T::from_f64(EXP_DRIFT_CLAMP));
            drift_rate.push(total_arg / params.expiry);
        }

        // 4. Time stepping: 4 Rannacher Euler substeps + t_steps two-stage L-stable Lawson–Swayne steps.
        let dt_main = params.expiry / (config.t_steps as f64 + 1.0);
        let dt_ran = dt_main * 0.25;
        let dt_ls1 = dt_main * LAWSON_SWAYNE_THETA;
        let dt_ls2 = dt_main * (1.0 - 2.0 * LAWSON_SWAYNE_THETA);

        let em_ran: Vec<T> = drift_rate.iter().map(|&r| (r * dt_ran).exp()).collect();
        let em_ls1: Vec<T> = drift_rate.iter().map(|&r| (r * dt_ls1).exp()).collect();
        let em_ls2: Vec<T> = drift_rate.iter().map(|&r| (r * dt_ls2).exp()).collect();

        let mut em = vec![T::one(); m];
        let mut q = vec![T::zero(); m];
        q[k0] = T::one();
        let (mut p_left, mut p_right) = (T::zero(), T::zero());

        let mut lower = vec![T::zero(); m - 1];
        let mut diag = vec![T::one(); m];
        let mut upper = vec![T::zero(); m - 1];
        let mut q1 = vec![T::zero(); m];
        let mut q2 = vec![T::zero(); m];
        let mut scratch = vec![T::zero(); m];

        let mut solve_stage = |step_dt: T, em_cur: &[T], q_in: &[T], q_out: &mut [T]| -> (T, T) {
            for k in 0..m {
                let ak = base_a[k] * em_cur[k];
                let inv_dl = if k == 0 {
                    T::one() / delta[0]
                } else {
                    T::from_f64(0.5) / delta[k]
                };
                let inv_dr = if k == m - 1 {
                    T::one() / delta[m]
                } else {
                    T::from_f64(0.5) / delta[k + 1]
                };
                diag[k] = T::one() + step_dt * ak * (inv_dl + inv_dr);
                if k > 0 {
                    lower[k - 1] =
                        -step_dt * (base_a[k - 1] * em_cur[k - 1]) * (T::from_f64(0.5) / delta[k]);
                }
                if k + 1 < m {
                    upper[k] = -step_dt
                        * (base_a[k + 1] * em_cur[k + 1])
                        * (T::from_f64(0.5) / delta[k + 1]);
                }
            }
            solve_tridiagonal(&lower, &diag, &upper, q_in, q_out, &mut scratch);
            (
                (base_a[0] * em_cur[0] / delta[0]) * q_out[0],
                (base_a[m - 1] * em_cur[m - 1] / delta[m]) * q_out[m - 1],
            )
        };

        for _ in 0..4 {
            for k in 0..m {
                em[k] *= em_ran[k];
            }
            let (fl, fr) = solve_stage(dt_ran, &em, &q, &mut q1);
            p_left += dt_ran * fl;
            p_right += dt_ran * fr;
            q.copy_from_slice(&q1);
        }

        for _ in 0..config.t_steps {
            for k in 0..m {
                em[k] *= em_ls1[k];
            }
            let (fl1, fr1) = solve_stage(dt_ls1, &em, &q, &mut q1);
            for k in 0..m {
                em[k] *= em_ls1[k];
            }
            let (fl2, fr2) = solve_stage(dt_ls1, &em, &q1, &mut q2);
            for k in 0..m {
                q[k] = q2[k] * LAWSON_SWAYNE_C2 + q1[k] * LAWSON_SWAYNE_C1;
                em[k] *= em_ls2[k];
            }
            // Cancellation-free Lawson–Swayne boundary flux accumulation.
            p_left += dt_ls1 * (fl1 + fl2 * LAWSON_SWAYNE_C2);
            p_right += dt_ls1 * (fr1 + fr2 * LAWSON_SWAYNE_C2);
        }

        for qk in &mut q {
            if qk.val() < 0.0 {
                *qk = if !qk.has_nonzero_derivative_lanes() || qk.val() < -1e-14 {
                    T::zero()
                } else {
                    qk.max_val(T::zero())
                };
            }
        }
        p_left = p_left.max_val(T::zero()).min_val(T::one());
        p_right = p_right.max_val(T::zero()).min_val(T::one());

        // 5. Cumulative probabilities and exact discrete moments.
        let mut cdf_edges = Vec::with_capacity(m + 1);
        let mut cum = p_left;
        cdf_edges.push(cum);
        let mut num_forward = f_min * p_left + f_max * p_right;
        for k in 0..m {
            cum += q[k];
            cdf_edges.push(cum);
            num_forward += f_int[k] * q[k];
        }
        let total_prob = cum + p_right;
        if !p_left.all_lanes_finite()
            || !p_right.all_lanes_finite()
            || !total_prob.all_lanes_finite()
            || !num_forward.all_lanes_finite()
            || q.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(KlsSabrError::InvalidInput(
                "PDE density produced non-finite probability or forward lanes",
            ));
        }

        Ok(Self {
            params,
            config,
            z_min,
            z_max,
            z_step,
            f_min,
            f_max,
            grid_strikes: f_int,
            cell_edges,
            prob_masses: q,
            p_left,
            p_right,
            cdf_edges,
            total_prob,
            num_forward,
        })
    }

    pub fn params(&self) -> &KlsSabrParams<T> {
        &self.params
    }
    pub fn grid_config(&self) -> KlsSabrGridConfig {
        self.config
    }
    pub fn z_min(&self) -> T {
        self.z_min
    }
    pub fn z_max(&self) -> T {
        self.z_max
    }
    pub fn z_step(&self) -> T {
        self.z_step
    }
    pub fn f_min(&self) -> T {
        self.f_min
    }
    pub fn f_max(&self) -> T {
        self.f_max
    }
    pub fn grid_strikes(&self) -> &[T] {
        &self.grid_strikes
    }
    pub fn probability_masses(&self) -> &[T] {
        &self.prob_masses
    }
    pub fn boundary_probs(&self) -> (T, T) {
        (self.p_left, self.p_right)
    }
    pub fn total_probability(&self) -> T {
        self.total_prob
    }
    pub fn numerical_forward(&self) -> T {
        self.num_forward
    }
    pub fn y_of_f(&self, f: T) -> T {
        y_of_f_raw(&self.params, f)
    }
    pub fn f_of_y(&self, y: T) -> T {
        f_of_y_raw(&self.params, y)
    }
    pub fn z_of_y(&self, y: T) -> T {
        z_of_y_raw(&self.params, y)
    }
    pub fn y_of_z(&self, z: T) -> T {
        y_of_z_raw(&self.params, z)
    }
    pub fn z_of_f(&self, f: T) -> T {
        self.z_of_y(self.y_of_f(f))
    }
    pub fn f_of_z(&self, z: T) -> T {
        self.f_of_y(self.y_of_z(z))
    }

    #[inline]
    fn locate_cell(&self, strike_val: f64) -> usize {
        self.cell_edges
            .partition_point(|e| e.val() <= strike_val)
            .saturating_sub(1)
            .min(self.grid_strikes.len() - 1)
    }

    /// Returns `(density(K), upper_tail_mass, partial_call, partial_put)` inside cell `k`
    /// using a moment-exact non-negative linear density (or two-half uniform fallback if
    /// centroid $\mu \notin [1/3, 2/3]$) matching cell mass $Q_k$ and centroid $F_k$ identically.
    fn cell_moments(&self, k: usize, strike: T) -> (T, T, T, T) {
        let (a, b, fk, qk) = (
            self.cell_edges[k],
            self.cell_edges[k + 1],
            self.grid_strikes[k],
            self.prob_masses[k],
        );
        let h = b - a;
        let mu = (fk - a) / h;

        if mu.val() >= 1.0 / 3.0 && mu.val() <= 2.0 / 3.0 {
            let alpha = mu * 6.0 - 3.0;
            let (p0, p1) = (T::one() - alpha, T::one() + alpha);
            let (u, v) = ((strike - a) / h, (b - strike) / h);
            let pu = p0 * v + p1 * u;
            (
                (qk / h) * pu,
                qk * v * (pu + p1) * 0.5,
                (qk * h) * (v * v) * (pu / 6.0 + p1 / 3.0),
                (qk * h) * (u * u) * (p0 / 3.0 + pu / 6.0),
            )
        } else {
            let (left_len, right_len) = (fk - a, b - fk);
            let (q_left, q_right) = ((T::one() - mu) * qk, mu * qk);
            if strike.val() <= fk.val() {
                let (rem_l, span_l) = (fk - strike, strike - a);
                (
                    q_left / left_len,
                    q_left * (rem_l / left_len) + q_right,
                    q_left * (rem_l * rem_l) / (left_len * 2.0)
                        + q_right * ((fk + b) * 0.5 - strike),
                    q_left * (span_l * span_l) / (left_len * 2.0),
                )
            } else {
                let (rem_r, span_r) = (b - strike, strike - fk);
                (
                    q_right / right_len,
                    q_right * (rem_r / right_len),
                    q_right * (rem_r * rem_r) / (right_len * 2.0),
                    q_left * (strike - (a + fk) * 0.5)
                        + q_right * (span_r * span_r) / (right_len * 2.0),
                )
            }
        }
    }

    /// Continuous interior risk-neutral probability density $q(K) \ge 0$ for $K \in (F_{\min}, F_{\max})$.
    pub fn density(&self, strike: T) -> T {
        if strike.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        if strike.val() <= self.f_min.val() || strike.val() >= self.f_max.val() {
            return T::zero();
        }
        self.cell_moments(self.locate_cell(strike.val()), strike)
            .0
            .max_val(T::zero())
    }

    /// Discounted European call price $D \cdot \mathbb{E}[(F_T - K)_+]$.
    pub fn call_price(&self, strike: T, discount: T) -> T {
        if strike.val().is_nan() || discount.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let undisc = if strike.val() <= self.f_min.val() {
            self.num_forward - strike * self.total_prob
        } else if strike.val() >= self.f_max.val() {
            T::zero()
        } else {
            let k = self.locate_cell(strike.val());
            let mut sum = self.cell_moments(k, strike).2 + (self.f_max - strike) * self.p_right;
            for (&fj, &qj) in self.grid_strikes[(k + 1)..]
                .iter()
                .zip(&self.prob_masses[(k + 1)..])
            {
                sum += (fj - strike) * qj;
            }
            sum
        };
        discount * undisc
    }

    /// Discounted European put price $D \cdot \mathbb{E}[(K - F_T)_+]$.
    pub fn put_price(&self, strike: T, discount: T) -> T {
        if strike.val().is_nan() || discount.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let undisc = if strike.val() <= self.f_min.val() {
            T::zero()
        } else if strike.val() >= self.f_max.val() {
            strike * self.total_prob - self.num_forward
        } else {
            let k = self.locate_cell(strike.val());
            let mut sum = (strike - self.f_min) * self.p_left + self.cell_moments(k, strike).3;
            for (&fj, &qj) in self.grid_strikes[..k].iter().zip(&self.prob_masses[..k]) {
                sum += (strike - fj) * qj;
            }
            sum
        };
        discount * undisc
    }

    /// Discounted cash-or-nothing digital call price $D \cdot \mathbb{P}(F_T > K)$.
    pub fn digital_call_price(&self, strike: T, discount: T) -> T {
        if strike.val().is_nan() || discount.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let undisc = if strike.val() < self.f_min.val() {
            self.total_prob
        } else if strike.val() == self.f_min.val() {
            self.total_prob - self.p_left
        } else if strike.val() >= self.f_max.val() {
            T::zero()
        } else {
            let k = self.locate_cell(strike.val());
            let mut sum = self.cell_moments(k, strike).1 + self.p_right;
            for &qj in &self.prob_masses[(k + 1)..] {
                sum += qj;
            }
            sum
        };
        discount * undisc
    }

    fn otm_undiscounted(&self, strike: T) -> (T, bool, T) {
        let fwd = self.num_forward;
        let is_call = strike.val() >= fwd.val();
        let otm = if is_call {
            self.call_price(strike, T::one())
        } else {
            self.put_price(strike, T::one())
        };
        (fwd, is_call, otm)
    }

    /// Implied shifted Black-76 lognormal volatility at strike $K > -s$, with IFT AD lifting.
    pub fn implied_shifted_black_vol(&self, strike: T) -> Result<T, KlsSabrError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(KlsSabrError::InvalidInput("strike must be finite"));
            }
            let (fwd, is_call, otm) = self.otm_undiscounted(strike);
            let k_shifted = strike + self.params.shift;
            if k_shifted.val() <= 0.0 {
                return Err(KlsSabrError::InvalidInput(
                    "shifted strike (strike + shift) must be strictly positive",
                ));
            }
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            lift_black_otm_vol(
                fwd + self.params.shift,
                k_shifted,
                self.params.expiry,
                otm,
                is_call,
                0,
            )
            .map_err(|_| KlsSabrError::ImpliedVolFailed)
        })
    }

    /// Implied Bachelier normal volatility at any finite strike $K$, with IFT AD lifting.
    pub fn implied_bachelier_vol(&self, strike: T) -> Result<T, KlsSabrError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(KlsSabrError::InvalidInput("strike must be finite"));
            }
            let (fwd, is_call, otm) = self.otm_undiscounted(strike);
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            lift_bachelier_otm_vol(fwd, strike, self.params.expiry, otm, is_call, 0)
                .map_err(|_| KlsSabrError::ImpliedVolFailed)
        })
    }

    /// Monotone inverse cumulative distribution function $F^{-1}(p)$ for $p \in [0, 1]$.
    pub fn inverse_cdf(&self, prob: T) -> T {
        if prob.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let m = self.grid_strikes.len();
        if prob.val() <= self.cdf_edges[0].val() {
            return self.f_min;
        }
        if prob.val() >= self.cdf_edges[m].val() {
            return self.f_max;
        }
        let idx = self
            .cdf_edges
            .partition_point(|c| c.val() < prob.val())
            .clamp(1, m);
        let k = idx - 1;
        let w = ((prob - self.cdf_edges[k]) / self.prob_masses[k])
            .max_val(T::zero())
            .min_val(T::one());
        let (a, b, fk) = (
            self.cell_edges[k],
            self.cell_edges[k + 1],
            self.grid_strikes[k],
        );
        let h = b - a;
        let mu = (fk - a) / h;
        if mu.val() >= 1.0 / 3.0 && mu.val() <= 2.0 / 3.0 {
            let alpha = mu * 6.0 - 3.0;
            let p0 = T::one() - alpha;
            let denom = p0 + (p0 * p0 + alpha * w * 4.0).max_val(T::zero()).sqrt();
            let u = if denom.val() > 0.0 {
                (w * 2.0) / denom
            } else {
                w.sqrt()
            };
            a + h * u
        } else {
            let w_left = T::one() - mu;
            if w.val() <= w_left.val() {
                a + (fk - a) * (w / w_left)
            } else {
                fk + (b - fk) * ((w - w_left) / mu)
            }
        }
    }
}

// ============================================================================
// Part 2: Carr–Madan Static-Arbitrage Checkers
// ============================================================================

/// Error returned by [`CarrMadanMarginalProbability`] and [`CarrMadanSurface`].
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum CarrMadanError {
    #[error("invalid Carr-Madan inputs: {0}")]
    InvalidInput(&'static str),
}

/// Volatility quoting convention for Carr–Madan arbitrage checking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarrMadanVolQuoteKind {
    /// Shifted Black-76 lognormal volatility with displacement `shift`.
    ShiftedLognormal { shift: f64 },
    /// Bachelier normal volatility supporting unrestricted positive or negative strikes.
    Normal,
}

impl CarrMadanVolQuoteKind {
    pub const fn lognormal() -> Self {
        Self::ShiftedLognormal { shift: 0.0 }
    }
    pub const fn shifted_lognormal(shift: f64) -> Self {
        Self::ShiftedLognormal { shift }
    }
    pub const fn normal() -> Self {
        Self::Normal
    }
    pub fn shift(self) -> f64 {
        match self {
            Self::ShiftedLognormal { shift } => shift,
            Self::Normal => 0.0,
        }
    }
}

/// Single-maturity Carr–Madan (2005) static-arbitrage diagnostic and discrete risk-neutral density.
#[derive(Debug, Clone, PartialEq)]
pub struct CarrMadanMarginalProbability<T: Real = f64> {
    strikes: Vec<T>,
    forward: T,
    expiry: T,
    call_prices: Vec<T>,
    vol_kind: CarrMadanVolQuoteKind,
    slopes: Vec<T>,
    call_spread_arbitrage: Vec<bool>,
    butterfly_arbitrage: Vec<bool>,
    density: Vec<T>,
    arbitrage_free: bool,
}

impl<T: Real> CarrMadanMarginalProbability<T> {
    /// Evaluates Carr–Madan static-arbitrage conditions from undiscounted European call prices.
    pub fn from_call_prices(
        strikes: Vec<T>,
        forward: T,
        expiry: T,
        call_prices: Vec<T>,
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !forward.all_lanes_finite() || !expiry.all_lanes_finite() || expiry.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "forward and expiry must be finite with expiry > 0",
                ));
            }
            if let CarrMadanVolQuoteKind::ShiftedLognormal { shift } = vol_kind
                && (!shift.is_finite() || forward.val() + shift <= 0.0)
            {
                return Err(CarrMadanError::InvalidInput(
                    "shift must be finite with forward + shift > 0",
                ));
            }
            let m = strikes.len();
            if m < 2 || call_prices.len() != m {
                return Err(CarrMadanError::InvalidInput(
                    "at least two matching strikes and call prices are required",
                ));
            }
            for i in 0..m {
                if !strikes[i].all_lanes_finite() || !call_prices[i].all_lanes_finite() {
                    return Err(CarrMadanError::InvalidInput(
                        "all strikes and call prices must be finite",
                    ));
                }
                if i > 0 && strikes[i].val() <= strikes[i - 1].val() {
                    return Err(CarrMadanError::InvalidInput(
                        "strikes must be strictly increasing",
                    ));
                }
                if let CarrMadanVolQuoteKind::ShiftedLognormal { shift } = vol_kind
                    && strikes[i].val() + shift < -CARR_MADAN_TOL
                {
                    return Err(CarrMadanError::InvalidInput(
                        "all shifted strikes (K + shift) must be non-negative",
                    ));
                }
            }

            let slopes: Vec<T> = (1..m)
                .map(|j| (call_prices[j] - call_prices[j - 1]) / (strikes[j] - strikes[j - 1]))
                .collect();
            let mut call_spread_arbitrage = vec![false; m];
            let mut butterfly_arbitrage = vec![false; m];
            let mut arbitrage_free = true;

            // 1. Static intrinsic bounds: C_i >= max(F - K_i, 0).
            let fwd_v = forward.val();
            let scale = 1.0 + (fwd_v + vol_kind.shift()).abs();
            for i in 0..m {
                if call_prices[i].val()
                    < (fwd_v - strikes[i].val()).max(0.0) - CARR_MADAN_TOL * scale
                {
                    call_spread_arbitrage[i] = true;
                    arbitrage_free = false;
                }
            }

            // 2. Shifted-lognormal anchor at (-shift, F + shift).
            if let CarrMadanVolQuoteKind::ShiftedLognormal { shift } = vol_kind {
                let k0_s = strikes[0].val() + shift;
                if k0_s > 1e-10 * (fwd_v + shift) {
                    let d_left = (call_prices[0].val() - (fwd_v + shift)) / k0_s;
                    if !(-1.0 - CARR_MADAN_TOL..=CARR_MADAN_TOL).contains(&d_left) {
                        call_spread_arbitrage[0] = true;
                        arbitrage_free = false;
                    }
                    if slopes[0].val() < d_left - CARR_MADAN_TOL {
                        butterfly_arbitrage[0] = true;
                        butterfly_arbitrage[1] = true;
                        arbitrage_free = false;
                    }
                } else if (call_prices[0].val() - (fwd_v + shift)).abs() > CARR_MADAN_TOL * scale {
                    call_spread_arbitrage[0] = true;
                    arbitrage_free = false;
                }
            }

            // 3. Call-spread monotonicity (-1 <= d_j <= 0) and butterfly convexity (d_j >= d_{j-1}).
            for (idx, d) in slopes.iter().enumerate() {
                if !(-1.0 - CARR_MADAN_TOL..=CARR_MADAN_TOL).contains(&d.val()) {
                    call_spread_arbitrage[idx] = true;
                    call_spread_arbitrage[idx + 1] = true;
                    arbitrage_free = false;
                }
            }
            for j in 1..slopes.len() {
                if slopes[j].val() < slopes[j - 1].val() - CARR_MADAN_TOL {
                    butterfly_arbitrage[j - 1] = true;
                    butterfly_arbitrage[j] = true;
                    butterfly_arbitrage[j + 1] = true;
                    arbitrage_free = false;
                }
            }

            // 4. Discrete risk-neutral probabilities summing identically to 1.
            let mut density = Vec::with_capacity(m);
            density.push(T::one() + slopes[0]);
            for j in 1..(m - 1) {
                density.push(slopes[j] - slopes[j - 1]);
            }
            density.push(-slopes[m - 2]);

            Ok(Self {
                strikes,
                forward,
                expiry,
                call_prices,
                vol_kind,
                slopes,
                call_spread_arbitrage,
                butterfly_arbitrage,
                density,
                arbitrage_free,
            })
        })
    }

    /// Evaluates Carr–Madan static-arbitrage conditions from implied volatilities.
    pub fn from_implied_vols(
        strikes: Vec<T>,
        forward: T,
        expiry: T,
        implied_vols: &[T],
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !forward.all_lanes_finite() || !expiry.all_lanes_finite() || expiry.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "forward and expiry must be finite with expiry > 0",
                ));
            }
            if strikes.len() < 2 || implied_vols.len() != strikes.len() {
                return Err(CarrMadanError::InvalidInput(
                    "at least two matching strikes and implied vols are required",
                ));
            }
            if implied_vols
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
            {
                return Err(CarrMadanError::InvalidInput(
                    "all implied vols must be finite and non-negative",
                ));
            }
            let call_prices = match vol_kind {
                CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
                    if !shift.is_finite() || forward.val() + shift <= 0.0 {
                        return Err(CarrMadanError::InvalidInput(
                            "shift must be finite with forward + shift > 0",
                        ));
                    }
                    let f_s = forward + shift;
                    strikes
                        .iter()
                        .zip(implied_vols)
                        .map(|(&k, &v)| {
                            if !k.all_lanes_finite() || k.val() + shift < -CARR_MADAN_TOL {
                                return Err(CarrMadanError::InvalidInput(
                                    "all shifted strikes must be non-negative",
                                ));
                            }
                            let k_s = (k + shift).max_val(T::zero());
                            Ok(if k_s.val() == 0.0 {
                                f_s
                            } else {
                                black76_undiscounted(f_s, k_s, v, expiry, true)
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?
                }
                CarrMadanVolQuoteKind::Normal => strikes
                    .iter()
                    .zip(implied_vols)
                    .map(|(&k, &v)| {
                        if !k.all_lanes_finite() {
                            return Err(CarrMadanError::InvalidInput("all strikes must be finite"));
                        }
                        Ok(bachelier_price(forward, k, v, expiry, T::one(), true))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            };
            Self::from_call_prices(strikes, forward, expiry, call_prices, vol_kind)
        })
    }

    pub fn strikes(&self) -> &[T] {
        &self.strikes
    }
    pub fn forward(&self) -> T {
        self.forward
    }
    pub fn expiry(&self) -> T {
        self.expiry
    }
    pub fn call_prices(&self) -> &[T] {
        &self.call_prices
    }
    pub fn vol_kind(&self) -> CarrMadanVolQuoteKind {
        self.vol_kind
    }
    pub fn slopes(&self) -> &[T] {
        &self.slopes
    }
    pub fn arbitrage_free(&self) -> bool {
        self.arbitrage_free
    }
    pub fn call_spread_arbitrage(&self) -> &[bool] {
        &self.call_spread_arbitrage
    }
    pub fn butterfly_arbitrage(&self) -> &[bool] {
        &self.butterfly_arbitrage
    }
    pub fn density(&self) -> &[T] {
        &self.density
    }

    /// Evaluates the arbitrage-consistent piecewise-linear undiscounted call price $C(K)$ on this slice.
    pub fn call_price(&self, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput("strike must be finite"));
            }
            if let CarrMadanVolQuoteKind::ShiftedLognormal { shift } = self.vol_kind
                && strike.val() + shift < -CARR_MADAN_TOL
            {
                return Err(CarrMadanError::InvalidInput(
                    "shifted strike (K + shift) must be non-negative",
                ));
            }
            let m = self.strikes.len();
            let kv = strike.val();
            let price = if kv < self.strikes[0].val() {
                match self.vol_kind {
                    CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
                        let f_s = self.forward + shift;
                        let k0_s = self.strikes[0] + shift;
                        let k_s = (strike + shift).max_val(T::zero());
                        if k0_s.val() > 1e-10 * f_s.val() {
                            f_s + (self.call_prices[0] - f_s) * (k_s / k0_s)
                        } else {
                            f_s
                        }
                    }
                    CarrMadanVolQuoteKind::Normal => {
                        self.call_prices[0] + (self.strikes[0] - strike)
                    }
                }
            } else if kv > self.strikes[m - 1].val() {
                let extrap =
                    self.call_prices[m - 1] + self.slopes[m - 2] * (strike - self.strikes[m - 1]);
                extrap.max_val(T::zero())
            } else {
                let idx = self
                    .strikes
                    .partition_point(|x| x.val() <= kv)
                    .saturating_sub(1)
                    .min(m - 2);
                self.call_prices[idx] + self.slopes[idx] * (strike - self.strikes[idx])
            };
            Ok(price)
        })
    }

    /// Evaluates the implied volatility on this slice at `strike` via exact IFT AD lifting.
    pub fn implied_vol(&self, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            let call = self.call_price(strike)?;
            invert_carr_madan_vol(self.forward, strike, self.expiry, call, self.vol_kind)
        })
    }

    /// Evaluates the discrete strike convexity $C_{KK}(K) = \partial^2 C / \partial K^2$
    /// interpolated across interior Carr–Madan density knots.
    pub fn strike_convexity(&self, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput("strike must be finite"));
            }
            let m = self.strikes.len();
            if m < 3 {
                return Err(CarrMadanError::InvalidInput(
                    "strike_convexity requires at least 3 strikes per slice",
                ));
            }
            let knot_ckk = |j: usize| -> T {
                (self.density[j] * 2.0) / (self.strikes[j + 1] - self.strikes[j - 1])
            };
            let kv = strike.val();
            if m == 3 || kv <= self.strikes[1].val() {
                return Ok(knot_ckk(1));
            }
            if kv >= self.strikes[m - 2].val() {
                return Ok(knot_ckk(m - 2));
            }
            let idx = self.strikes[1..=(m - 2)]
                .partition_point(|x| x.val() <= kv)
                .saturating_sub(1)
                .min(m - 4)
                + 1;
            let c0 = knot_ckk(idx);
            let c1 = knot_ckk(idx + 1);
            let w = (strike - self.strikes[idx]) / (self.strikes[idx + 1] - self.strikes[idx]);
            Ok(c0 + w * (c1 - c0))
        })
    }

    /// Compact summary matching ORE's `arbitrageAsString` (`.` none, `1` call-spread, `2` butterfly, `3` both).
    pub fn arbitrage_summary(&self) -> String {
        self.call_spread_arbitrage
            .iter()
            .zip(&self.butterfly_arbitrage)
            .map(|(&cs, &bf)| arbitrage_code_char(cs, bf, false))
            .collect()
    }
}

#[inline]
fn arbitrage_code_char(call_spread: bool, butterfly: bool, calendar: bool) -> char {
    let code = u8::from(call_spread) + 2 * u8::from(butterfly) + 4 * u8::from(calendar);
    if code == 0 {
        '.'
    } else {
        (b'0' + code) as char
    }
}

#[inline]
fn moneyness_to_strike<T: Real>(moneyness: T, forward: T, vol_kind: CarrMadanVolQuoteKind) -> T {
    match vol_kind {
        CarrMadanVolQuoteKind::ShiftedLognormal { shift } => moneyness * (forward + shift) - shift,
        CarrMadanVolQuoteKind::Normal => forward + moneyness,
    }
}

fn invert_carr_madan_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    call: T,
    vol_kind: CarrMadanVolQuoteKind,
) -> Result<T, CarrMadanError> {
    let (is_call, otm) = if strike.val() >= forward.val() {
        (true, call)
    } else {
        (false, call - (forward - strike))
    };
    match vol_kind {
        CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
            let f_s = forward + shift;
            let k_s = strike + shift;
            if f_s.val() <= 0.0 || k_s.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "shifted forward and strike must be strictly positive for implied vol",
                ));
            }
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            lift_black_otm_vol(f_s, k_s, expiry, otm, is_call, 0)
                .map_err(|_| CarrMadanError::InvalidInput("implied volatility inversion failed"))
        }
        CarrMadanVolQuoteKind::Normal => {
            if otm.val() <= 0.0 {
                return Ok(T::zero());
            }
            lift_bachelier_otm_vol(forward, strike, expiry, otm, is_call, 0)
                .map_err(|_| CarrMadanError::InvalidInput("implied volatility inversion failed"))
        }
    }
}

#[inline]
fn linear_interp_call<T: Real>(strikes: &[T], calls: &[T], k_target: T) -> Option<T> {
    let n = strikes.len();
    let kt = k_target.val();
    if kt < strikes[0].val() - 1e-12 || kt > strikes[n - 1].val() + 1e-12 {
        return None;
    }
    if kt <= strikes[0].val() {
        return Some(calls[0]);
    }
    if kt >= strikes[n - 1].val() {
        return Some(calls[n - 1]);
    }
    let idx = strikes
        .partition_point(|x| x.val() <= kt)
        .saturating_sub(1)
        .min(n - 2);
    let w = (k_target - strikes[idx]) / (strikes[idx + 1] - strikes[idx]);
    Some(calls[idx] + w * (calls[idx + 1] - calls[idx]))
}

/// Multi-maturity Carr–Madan (2005) static-arbitrage surface checker and generic `<T: Real>`
/// call-price / implied-volatility / Dupire local-volatility evaluator.
///
/// Runs [`CarrMadanMarginalProbability`] on every maturity slice $T_0 < \dots < T_{n-1}$ and
/// checks calendar-spread monotonicity along forward-moneyness rays $m = (K + s)/(F(T) + s)$
/// ($C(T_k, K(m))/(F(T_k) + s)$ non-decreasing in $T_k$) or $m = K - F(T)$ for normal quotes.
#[derive(Debug, Clone, PartialEq)]
pub struct CarrMadanSurface<T: Real = f64> {
    expiries: Vec<T>,
    forwards: Vec<T>,
    vol_kind: CarrMadanVolQuoteKind,
    slices: Vec<CarrMadanMarginalProbability<T>>,
    calendar_arbitrage_flags: Vec<Vec<bool>>,
    has_calendar_arbitrage: bool,
    surface_arbitrage_free: bool,
}

impl<T: Real> CarrMadanSurface<T> {
    /// Checks a surface given strictly increasing expiries, forwards, a common strike grid,
    /// and undiscounted call matrix `call_prices[expiry_idx][strike_idx]`.
    pub fn from_call_prices(
        expiries: Vec<T>,
        forwards: Vec<T>,
        strikes: Vec<T>,
        call_prices: Vec<Vec<T>>,
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            Self::build(
                expiries,
                forwards,
                vol_kind,
                false,
                call_prices.len(),
                |k, f, t| {
                    CarrMadanMarginalProbability::from_call_prices(
                        strikes.clone(),
                        f,
                        t,
                        call_prices[k].clone(),
                        vol_kind,
                    )
                },
            )
        })
    }

    /// Checks a surface given strictly increasing expiries, forwards, a common strike grid,
    /// and implied volatility matrix `implied_vols[expiry_idx][strike_idx]`.
    pub fn from_implied_vols(
        expiries: Vec<T>,
        forwards: Vec<T>,
        strikes: Vec<T>,
        implied_vols: &[Vec<T>],
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            Self::build(
                expiries,
                forwards,
                vol_kind,
                false,
                implied_vols.len(),
                |k, f, t| {
                    CarrMadanMarginalProbability::from_implied_vols(
                        strikes.clone(),
                        f,
                        t,
                        &implied_vols[k],
                        vol_kind,
                    )
                },
            )
        })
    }

    /// Checks a surface on forward-moneyness rays $m_0 < \dots < m_{p-1}$ with undiscounted call prices.
    pub fn from_moneyness_call_prices(
        expiries: Vec<T>,
        forwards: Vec<T>,
        moneyness: Vec<T>,
        call_prices: Vec<Vec<T>>,
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            Self::validate_moneyness(&moneyness, vol_kind)?;
            Self::build(
                expiries,
                forwards,
                vol_kind,
                true,
                call_prices.len(),
                |k, f, t| {
                    let strikes = Self::moneyness_to_strikes(&moneyness, f, vol_kind);
                    CarrMadanMarginalProbability::from_call_prices(
                        strikes,
                        f,
                        t,
                        call_prices[k].clone(),
                        vol_kind,
                    )
                },
            )
        })
    }

    /// Checks a surface on forward-moneyness rays $m_0 < \dots < m_{p-1}$ with implied volatilities.
    pub fn from_moneyness_implied_vols(
        expiries: Vec<T>,
        forwards: Vec<T>,
        moneyness: Vec<T>,
        implied_vols: &[Vec<T>],
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<Self, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            Self::validate_moneyness(&moneyness, vol_kind)?;
            Self::build(
                expiries,
                forwards,
                vol_kind,
                true,
                implied_vols.len(),
                |k, f, t| {
                    let strikes = Self::moneyness_to_strikes(&moneyness, f, vol_kind);
                    CarrMadanMarginalProbability::from_implied_vols(
                        strikes,
                        f,
                        t,
                        &implied_vols[k],
                        vol_kind,
                    )
                },
            )
        })
    }

    fn validate_moneyness(
        moneyness: &[T],
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Result<(), CarrMadanError> {
        if moneyness.len() < 2
            || moneyness.iter().any(|m| !m.all_lanes_finite())
            || moneyness.windows(2).any(|w| w[1].val() <= w[0].val())
            || (matches!(vol_kind, CarrMadanVolQuoteKind::ShiftedLognormal { .. })
                && moneyness[0].val() < 0.0)
        {
            return Err(CarrMadanError::InvalidInput(
                "moneyness must have >= 2 strictly increasing finite points (non-negative for shifted lognormal)",
            ));
        }
        Ok(())
    }

    fn moneyness_to_strikes(
        moneyness: &[T],
        forward: T,
        vol_kind: CarrMadanVolQuoteKind,
    ) -> Vec<T> {
        moneyness
            .iter()
            .map(|&m| moneyness_to_strike(m, forward, vol_kind))
            .collect()
    }

    fn build<F>(
        expiries: Vec<T>,
        forwards: Vec<T>,
        vol_kind: CarrMadanVolQuoteKind,
        moneyness_aligned: bool,
        n_rows: usize,
        mut make_slice: F,
    ) -> Result<Self, CarrMadanError>
    where
        F: FnMut(usize, T, T) -> Result<CarrMadanMarginalProbability<T>, CarrMadanError>,
    {
        if expiries.is_empty() || forwards.len() != expiries.len() || n_rows != expiries.len() {
            return Err(CarrMadanError::InvalidInput(
                "expiries, forwards, and matrix rows must be non-empty and match",
            ));
        }
        if expiries
            .iter()
            .any(|t| !t.all_lanes_finite() || t.val() <= 0.0)
            || expiries.windows(2).any(|w| w[1].val() <= w[0].val())
        {
            return Err(CarrMadanError::InvalidInput(
                "expiries must be finite, positive, and strictly increasing",
            ));
        }
        let mut slices = Vec::with_capacity(expiries.len());
        for k in 0..expiries.len() {
            slices.push(make_slice(k, forwards[k], expiries[k])?);
        }

        let mut calendar_arbitrage_flags: Vec<Vec<bool>> = slices
            .iter()
            .map(|s| vec![false; s.strikes().len()])
            .collect();
        let mut has_calendar_arbitrage = false;
        let mut surface_arbitrage_free = slices
            .iter()
            .all(CarrMadanMarginalProbability::arbitrage_free);

        for k in 0..slices.len().saturating_sub(1) {
            let (s1, s2) = (&slices[k], &slices[k + 1]);
            let (f1, f2) = (forwards[k].val(), forwards[k + 1].val());
            let same_ray_grid = moneyness_aligned || (f1 - f2).abs() <= 1e-14 * (1.0 + f1.abs());
            let (denom1, denom2, tol) = match vol_kind {
                CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
                    (f1 + shift, f2 + shift, CARR_MADAN_TOL)
                }
                CarrMadanVolQuoteKind::Normal => {
                    (1.0, 1.0, CARR_MADAN_TOL * (1.0 + f1.abs().max(f2.abs())))
                }
            };
            for i in 0..s1.strikes().len() {
                let m_i = match vol_kind {
                    CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
                        (s1.strikes()[i].val() + shift) / denom1
                    }
                    CarrMadanVolQuoteKind::Normal => s1.strikes()[i].val() - f1,
                };
                let k2_v = moneyness_to_strike(m_i, f2, vol_kind);
                let c1_norm = s1.call_prices()[i].val() / denom1;
                let c2_norm_opt = if same_ray_grid {
                    Some(s2.call_prices()[i].val() / denom2)
                } else {
                    linear_interp_call(s2.strikes(), s2.call_prices(), T::from_f64(k2_v))
                        .map(|c2| c2.val() / denom2)
                };
                if let Some(c2_norm) = c2_norm_opt
                    && c2_norm < c1_norm - tol
                {
                    calendar_arbitrage_flags[k][i] = true;
                    if same_ray_grid {
                        calendar_arbitrage_flags[k + 1][i] = true;
                    } else {
                        let j2 = s2
                            .strikes()
                            .partition_point(|x| x.val() <= k2_v)
                            .saturating_sub(1)
                            .min(s2.strikes().len() - 1);
                        calendar_arbitrage_flags[k + 1][j2] = true;
                        if j2 + 1 < s2.strikes().len() && k2_v > s2.strikes()[j2].val() + 1e-12 {
                            calendar_arbitrage_flags[k + 1][j2 + 1] = true;
                        }
                    }
                    has_calendar_arbitrage = true;
                    surface_arbitrage_free = false;
                }
            }
        }

        Ok(Self {
            expiries,
            forwards,
            vol_kind,
            slices,
            calendar_arbitrage_flags,
            has_calendar_arbitrage,
            surface_arbitrage_free,
        })
    }

    pub fn expiries(&self) -> &[T] {
        &self.expiries
    }
    pub fn forwards(&self) -> &[T] {
        &self.forwards
    }
    pub fn vol_kind(&self) -> CarrMadanVolQuoteKind {
        self.vol_kind
    }
    pub fn slices(&self) -> &[CarrMadanMarginalProbability<T>] {
        &self.slices
    }
    pub fn call_spread_arbitrage_flags(&self) -> Vec<&[bool]> {
        self.slices
            .iter()
            .map(CarrMadanMarginalProbability::call_spread_arbitrage)
            .collect()
    }
    pub fn butterfly_arbitrage_flags(&self) -> Vec<&[bool]> {
        self.slices
            .iter()
            .map(CarrMadanMarginalProbability::butterfly_arbitrage)
            .collect()
    }
    pub fn calendar_arbitrage_flags(&self) -> &[Vec<bool>] {
        &self.calendar_arbitrage_flags
    }
    pub fn has_calendar_arbitrage(&self) -> bool {
        self.has_calendar_arbitrage
    }
    pub fn surface_arbitrage_free(&self) -> bool {
        self.surface_arbitrage_free
    }

    /// Interpolates the forward $F(T)$ linearly across surface maturities (flat outside the grid).
    pub fn forward(&self, expiry: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !expiry.all_lanes_finite() || expiry.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "expiry must be finite and strictly positive",
                ));
            }
            let n = self.expiries.len();
            let tv = expiry.val();
            if n == 1 || tv <= self.expiries[0].val() {
                return Ok(self.forwards[0]);
            }
            if tv >= self.expiries[n - 1].val() {
                return Ok(self.forwards[n - 1]);
            }
            let k = self
                .expiries
                .partition_point(|t| t.val() <= tv)
                .saturating_sub(1)
                .min(n - 2);
            let w = (expiry - self.expiries[k]) / (self.expiries[k + 1] - self.expiries[k]);
            Ok(self.forwards[k] + w * (self.forwards[k + 1] - self.forwards[k]))
        })
    }

    fn slice_norm_call(
        slice: &CarrMadanMarginalProbability<T>,
        moneyness: T,
    ) -> Result<T, CarrMadanError> {
        let k = moneyness_to_strike(moneyness, slice.forward, slice.vol_kind);
        let call = slice.call_price(k)?;
        match slice.vol_kind {
            CarrMadanVolQuoteKind::ShiftedLognormal { shift } => Ok(call / (slice.forward + shift)),
            CarrMadanVolQuoteKind::Normal => Ok(call),
        }
    }

    fn slice_norm_convexity(
        slice: &CarrMadanMarginalProbability<T>,
        moneyness: T,
    ) -> Result<T, CarrMadanError> {
        let k = moneyness_to_strike(moneyness, slice.forward, slice.vol_kind);
        let ckk = slice.strike_convexity(k)?;
        match slice.vol_kind {
            CarrMadanVolQuoteKind::ShiftedLognormal { shift } => Ok((slice.forward + shift) * ckk),
            CarrMadanVolQuoteKind::Normal => Ok(ckk),
        }
    }

    fn moneyness_and_denom(&self, fwd: T, strike: T) -> Result<(T, T), CarrMadanError> {
        match self.vol_kind {
            CarrMadanVolQuoteKind::ShiftedLognormal { shift } => {
                if strike.val() + shift < -CARR_MADAN_TOL || fwd.val() + shift <= 0.0 {
                    return Err(CarrMadanError::InvalidInput(
                        "shifted forward > 0 and shifted strike >= 0 required",
                    ));
                }
                let denom = fwd + shift;
                Ok(((strike + shift) / denom, denom))
            }
            CarrMadanVolQuoteKind::Normal => Ok((strike - fwd, T::one())),
        }
    }

    fn intrinsic_norm(&self, moneyness: T) -> T {
        match self.vol_kind {
            CarrMadanVolQuoteKind::ShiftedLognormal { .. } => {
                (T::one() - moneyness).max_val(T::zero())
            }
            CarrMadanVolQuoteKind::Normal => (-moneyness).max_val(T::zero()),
        }
    }

    /// Evaluates the undiscounted European call price $C(T, K)$ via calendar-consistent
    /// interpolation along forward-moneyness rays. Outside `[expiries[0], expiries[n - 1]]`,
    /// uses static Carr–Madan call-mixture extrapolation (`T < T_0` linearly mixes intrinsic and
    /// slice `0`; `T > T_{n-1}` clamps normalized call value to the last slice).
    pub fn call_price(&self, expiry: T, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput("strike must be finite"));
            }
            let fwd = self.forward(expiry)?;
            let (m, denom) = self.moneyness_and_denom(fwd, strike)?;
            let n = self.expiries.len();
            let tv = expiry.val();
            let c_norm = if tv <= self.expiries[0].val() {
                let c0 = Self::slice_norm_call(&self.slices[0], m)?;
                let intr = self.intrinsic_norm(m);
                let w = expiry / self.expiries[0];
                intr + w * (c0 - intr)
            } else if tv >= self.expiries[n - 1].val() {
                Self::slice_norm_call(&self.slices[n - 1], m)?
            } else {
                let k = self
                    .expiries
                    .partition_point(|t| t.val() <= tv)
                    .saturating_sub(1)
                    .min(n - 2);
                let c0 = Self::slice_norm_call(&self.slices[k], m)?;
                let c1 = Self::slice_norm_call(&self.slices[k + 1], m)?;
                let w = (expiry - self.expiries[k]) / (self.expiries[k + 1] - self.expiries[k]);
                c0 + w * (c1 - c0)
            };
            Ok(denom * c_norm)
        })
    }

    /// Evaluates the implied volatility at `(expiry, strike)` via exact IFT AD lifting.
    pub fn implied_vol(&self, expiry: T, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            let fwd = self.forward(expiry)?;
            let call = self.call_price(expiry, strike)?;
            invert_carr_madan_vol(fwd, strike, expiry, call, self.vol_kind)
        })
    }

    /// Evaluates Dupire local volatility $\sigma_{\text{loc}}(T, K)$ in forward-moneyness coordinates:
    /// $\sigma_{\text{loc}}^2 = \frac{2\,\partial_T \tilde{c}(T, m)}{m^2\,\partial_{mm}\tilde{c}(T, m)}$
    /// for shifted lognormal quotes and $\sigma_{\text{loc}, N}^2 = \frac{2\,\partial_T \tilde{c}(T, m)}{\partial_{mm}\tilde{c}(T, m)}$
    /// for normal quotes.
    pub fn local_vol(&self, expiry: T, strike: T) -> Result<T, CarrMadanError> {
        TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput("strike must be finite"));
            }
            let fwd = self.forward(expiry)?;
            let n = self.expiries.len();
            let tv = expiry.val();
            if tv > self.expiries[n - 1].val() {
                return Err(CarrMadanError::InvalidInput(
                    "local_vol expiry exceeds surface maximum expiry",
                ));
            }
            let (m, _) = self.moneyness_and_denom(fwd, strike)?;
            if matches!(
                self.vol_kind,
                CarrMadanVolQuoteKind::ShiftedLognormal { .. }
            ) && m.val() <= 0.0
            {
                return Err(CarrMadanError::InvalidInput(
                    "shifted strike (K + shift) must be strictly positive for local_vol",
                ));
            }
            let (dt_c, dmm_c) = if n == 1 || tv < self.expiries[0].val() {
                // Under flat short-end implied volatility sigma_0(m) on (0, T_0),
                // evaluate d_T c_norm(T_0, m) analytically from the first slice's
                // implied volatility and pair with unscaled slice-0 convexity dmm0.
                // This avoids O(T^{-1/2}) short-end divergence and recovers exact
                // flat-vol Dupire local volatility for T < T_0 and single-slice surfaces.
                let t0 = self.expiries[0];
                let fwd0 = self.forwards[0];
                let k0 = moneyness_to_strike(m, fwd0, self.vol_kind);
                let sigma0 = self.slices[0].implied_vol(k0)?;
                let sqrt_t0 = t0.sqrt();
                let st0 = sigma0 * sqrt_t0;
                let dmm0 = Self::slice_norm_convexity(&self.slices[0], m)?;
                if st0.val() <= 0.0 {
                    (T::zero(), dmm0)
                } else {
                    let dt_c = match self.vol_kind {
                        CarrMadanVolQuoteKind::ShiftedLognormal { .. } => {
                            let d2 = (-m.ln()) / st0 - st0 * 0.5;
                            let phi = ql_math::norm_pdf(d2);
                            (sigma0 * m * phi) / (sqrt_t0 * 2.0)
                        }
                        CarrMadanVolQuoteKind::Normal => {
                            let d = (-m) / st0;
                            let phi = ql_math::norm_pdf(d);
                            (sigma0 * phi) / (sqrt_t0 * 2.0)
                        }
                    };
                    (dt_c, dmm0)
                }
            } else {
                let k = self
                    .expiries
                    .partition_point(|t| t.val() <= tv)
                    .saturating_sub(1)
                    .min(n - 2);
                let c0 = Self::slice_norm_call(&self.slices[k], m)?;
                let c1 = Self::slice_norm_call(&self.slices[k + 1], m)?;
                let dt_c = (c1 - c0) / (self.expiries[k + 1] - self.expiries[k]);
                let dmm0 = Self::slice_norm_convexity(&self.slices[k], m)?;
                let dmm1 = Self::slice_norm_convexity(&self.slices[k + 1], m)?;
                let w = (expiry - self.expiries[k]) / (self.expiries[k + 1] - self.expiries[k]);
                (dt_c, dmm0 + w * (dmm1 - dmm0))
            };
            if dt_c.val() < 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "negative calendar derivative in local_vol",
                ));
            }
            if dmm_c.val() <= 0.0 {
                return Err(CarrMadanError::InvalidInput(
                    "non-positive strike convexity in local_vol",
                ));
            }
            if dt_c.val() == 0.0 && !dt_c.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            let loc_var = match self.vol_kind {
                CarrMadanVolQuoteKind::ShiftedLognormal { .. } => (dt_c * 2.0) / (m * m * dmm_c),
                CarrMadanVolQuoteKind::Normal => (dt_c * 2.0) / dmm_c,
            };
            let loc_vol = loc_var.sqrt();
            if !loc_vol.all_lanes_finite() {
                return Err(CarrMadanError::InvalidInput(
                    "non-finite local volatility encountered",
                ));
            }
            Ok(loc_vol)
        })
    }

    /// Multi-line summary matching ORE's `arbitrageAsString` (1=call-spread, 2=butterfly, 4=calendar).
    pub fn arbitrage_summary(&self) -> String {
        let mut out = String::new();
        for (slice, cal_row) in self.slices.iter().zip(&self.calendar_arbitrage_flags) {
            for ((&cs, &bf), &cal) in slice
                .call_spread_arbitrage()
                .iter()
                .zip(slice.butterfly_arbitrage())
                .zip(cal_row)
            {
                out.push(arbitrage_code_char(cs, bf, cal));
            }
            out.push('\n');
        }
        out
    }
}
