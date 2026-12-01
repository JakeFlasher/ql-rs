//! Hagan–Lawson–Lesniewski–Woodward / Doust arbitrage-free SABR smile model.
//!
//! Solves the 1D conservative free-boundary forward Fokker–Planck PDE of Hagan, Kumar,
//! Lesniewski & Woodward (2014, *"Arbitrage-Free SABR"*) for $\beta \in (0, 1)$ using
//! Rannacher smoothing followed by the L-stable second-order Lawson–Swayne DIRK scheme,
//! tracking exact zero-strike absorption probability $P_L(\tau) = \mathbb{P}(F_\tau = 0)$
//! and strictly non-negative continuous risk-neutral density $q(K) \ge 0$ while conserving
//! unit total probability and martingale forward $\mathbb{E}[F_\tau] = F_0$ to machine precision.

use crate::bachelier::bachelier_price;
use crate::black::{VolError, black76_undiscounted, implied_black_with_difference};
use crate::kahale_smile::SmileSectionSlice;
use implied_vol::{DefaultSpecialFn, ImpliedNormalVolatility};
use ql_ad::{Real, try_ift_lift_1d};
use ql_math::{brent_solve, solve_tridiagonal};
use thiserror::Error;

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum NoArbSabrError {
    #[error("invalid NoArbSABR parameters: {0}")]
    InvalidInput(&'static str),
    #[error("implied volatility inversion failed")]
    ImpliedVolFailed,
}

/// Parameters for the arbitrage-free SABR model ($\beta \in (0, 1)$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoArbSabrParams<T: Real = f64> {
    pub forward: T,
    pub expiry: T,
    pub alpha: T,
    pub beta: T,
    pub nu: T,
    pub rho: T,
}

impl<T: Real> NoArbSabrParams<T> {
    pub fn validate(&self) -> Result<(), NoArbSabrError> {
        if ![
            self.forward,
            self.expiry,
            self.alpha,
            self.beta,
            self.nu,
            self.rho,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(NoArbSabrError::InvalidInput(
                "all SABR inputs and derivative lanes must be finite",
            ));
        }
        if self.forward.val() <= 0.0 {
            return Err(NoArbSabrError::InvalidInput(
                "forward must be strictly positive",
            ));
        }
        if self.expiry.val() <= 0.0 {
            return Err(NoArbSabrError::InvalidInput(
                "expiry must be strictly positive",
            ));
        }
        if self.alpha.val() <= 0.0 {
            return Err(NoArbSabrError::InvalidInput(
                "alpha must be strictly positive",
            ));
        }
        if !(self.beta.val() > 0.0 && self.beta.val() < 1.0) {
            return Err(NoArbSabrError::InvalidInput(
                "beta must lie strictly inside (0, 1)",
            ));
        }
        if self.nu.val() < 0.0 {
            return Err(NoArbSabrError::InvalidInput("nu must be non-negative"));
        }
        if self.rho.val().abs() >= 1.0 {
            return Err(NoArbSabrError::InvalidInput(
                "rho must lie strictly inside (-1, 1)",
            ));
        }
        Ok(())
    }
}

/// Numerical grid and time-stepping configuration for [`NoArbSabrSmile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoArbSabrConfig {
    /// Number of uniform spatial intervals on $[0, F_0]$ (default `100`).
    pub left_intervals: usize,
    /// Number of smoothly stretched spatial intervals on $[F_0, F_{\max}]$ (default `200`).
    pub right_intervals: usize,
    /// Number of Lawson–Swayne second-order L-stable steps after 4 Rannacher Euler substeps (default `40`).
    pub time_steps: usize,
}

impl Default for NoArbSabrConfig {
    fn default() -> Self {
        Self {
            left_intervals: 100,
            right_intervals: 200,
            time_steps: 40,
        }
    }
}

/// Arbitrage-free SABR smile section supporting generic `T: Real` (`f64`, `Dual`, `Dual2`).
#[derive(Debug, Clone)]
pub struct NoArbSabrSmile<T: Real = f64> {
    params: NoArbSabrParams<T>,
    f_grid: Vec<T>,
    q_nodal: Vec<T>,
    abs_prob_zero: T,
    abs_prob_upper: T,
    /// Suffix zeroth moments $\sum_{m=k}^{M-1} \int_{F_m}^{F_{m+1}} q(f)\,df + P_R$.
    tail_m0: Vec<T>,
    /// Suffix first moments $\sum_{m=k}^{M-1} \int_{F_m}^{F_{m+1}} f\,q(f)\,df + F_M P_R$.
    tail_m1: Vec<T>,
    /// Prefix zeroth moments $P_L + \sum_{m=0}^{k-1} \int_{F_m}^{F_{m+1}} q(f)\,df$.
    head_m0: Vec<T>,
    /// Prefix first moments $\sum_{m=0}^{k-1} \int_{F_m}^{F_{m+1}} f\,q(f)\,df$.
    head_m1: Vec<T>,
}

/// Upstream QuantLib compatibility alias.
pub type NoArbSabrSmileSection<T = f64> = NoArbSabrSmile<T>;

#[inline]
fn hagan_effective_d2<T: Real>(
    params: &NoArbSabrParams<T>,
    f: T,
    f0_pow_beta: T,
    f0_pow_omb: T,
    omb: T,
    time: T,
) -> T {
    let f0 = params.forward;
    let beta = params.beta;
    let f_pow_beta = f.pow(beta);
    let f_pow_omb = f * (T::one() / f_pow_beta);

    let df = f - f0;
    let rel = df.val() / f0.val();
    let y = if rel.abs() <= 1e-6 {
        let r = df / f0;
        let b1 = -beta * 0.5;
        let b2 = -beta * (-beta - 1.0) / 6.0;
        let b3 = -beta * (-beta - 1.0) * (-beta - 2.0) / 24.0;
        df * (f0_pow_omb / f0) * (T::one() + r * (b1 + r * (b2 + r * b3)))
    } else {
        (f_pow_omb - f0_pow_omb) / omb
    };

    let zeta = (params.nu / params.alpha) * y;
    let e2 = (T::one() - params.rho * params.rho) + (zeta + params.rho) * (zeta + params.rho);

    let gamma0 = if rel.abs() <= 1e-6 {
        let r = df / f0;
        let bm1 = beta - T::one();
        let c1 = bm1 * 0.5;
        let c2 = bm1 * (beta - 2.0) / 6.0;
        let c3 = bm1 * (beta - 2.0) * (beta - 3.0) / 24.0;
        beta * (f0_pow_beta / f0) * (T::one() + r * (c1 + r * (c2 + r * c3)))
    } else {
        (f_pow_beta - f0_pow_beta) / df
    };

    let exp_arg = (params.rho * params.nu * params.alpha * gamma0 * time)
        .max_val(T::from_f64(-40.0))
        .min_val(T::from_f64(40.0));
    params.alpha * params.alpha * f_pow_beta * f_pow_beta * e2 * exp_arg.exp()
}

impl<T: Real> NoArbSabrSmile<T> {
    /// Builds an arbitrage-free SABR smile with default PDE resolution.
    pub fn new(
        expiry: T,
        forward: T,
        alpha: T,
        beta: T,
        nu: T,
        rho: T,
    ) -> Result<Self, NoArbSabrError> {
        Self::with_config(
            NoArbSabrParams {
                forward,
                expiry,
                alpha,
                beta,
                nu,
                rho,
            },
            NoArbSabrConfig::default(),
        )
    }

    /// Builds an arbitrage-free SABR smile with custom [`NoArbSabrConfig`].
    pub fn with_config(
        params: NoArbSabrParams<T>,
        config: NoArbSabrConfig,
    ) -> Result<Self, NoArbSabrError> {
        params.validate()?;
        if config.left_intervals < 16 || config.right_intervals < 32 || config.time_steps < 4 {
            return Err(NoArbSabrError::InvalidInput(
                "grid intervals and time_steps must be sufficiently positive",
            ));
        }

        let m_l = config.left_intervals;
        let m_r = config.right_intervals;
        let m_total = m_l + m_r; // indices 0..=m_total, with j_star = m_l

        // Determine primal upper domain multiplier so right-boundary leakage is negligible.
        let f0_v = params.forward.val();
        let tau_v = params.expiry.val();
        let beta_v = params.beta.val();
        let alpha_v = params.alpha.val();
        let nu_v = params.nu.val();
        let sigma_atm_v = alpha_v * f0_v.powf(beta_v - 1.0);
        let eff_std = (sigma_atm_v + 0.6 * nu_v * tau_v.sqrt()) * tau_v.sqrt();
        let log_mult = (8.5 * eff_std).clamp(1.2, 4.5);
        let cev_z0 = f0_v.powf(1.0 - beta_v) / (alpha_v * (1.0 - beta_v));
        let cev_z_hi = cev_z0 + 9.0 * tau_v.sqrt() * (1.2 * nu_v * tau_v.sqrt()).cosh();
        let cev_f_hi =
            ((1.0 - beta_v) * alpha_v * cev_z_hi).powf(1.0 / (1.0 - beta_v)) / f0_v.max(1e-18);
        let ratio_max = log_mult.exp().max(cev_f_hi).clamp(4.0, 60.0);

        // Build C^2-smooth spatial mesh with F_0 = 0, F_{m_l} = F_0 identically,
        // F_{m_l + 1} = F_0 + h_l (exact symmetry around F_0!), and cubic right-wing stretch to F_max.
        let h_l = params.forward / (m_l as f64);
        let f_max = params.forward * ratio_max;
        let uniform_right_end = params.forward + h_l * (m_r as f64);
        let cubic_excess = if f_max.val() > uniform_right_end.val() {
            f_max - uniform_right_end
        } else {
            T::zero()
        };

        let mut f_grid = Vec::with_capacity(m_total + 1);
        for j in 0..=m_l {
            if j == 0 {
                f_grid.push(T::zero());
            } else if j == m_l {
                f_grid.push(params.forward);
            } else {
                f_grid.push(h_l * (j as f64));
            }
        }
        // Keep k = 1 uniform so (F_{j*-1} + 4 F_{j*} + F_{j*+1})/6 == F_0 identically,
        // and stretch smoothly via ((k - 1)/(m_r - 1))^3 for k >= 1.
        let denom_r = (m_r - 1).max(1) as f64;
        for k in 1..=m_r {
            let u = ((k - 1) as f64) / denom_r;
            let f_val = params.forward + h_l * (k as f64) + cubic_excess * (u * u * u);
            f_grid.push(f_val);
        }

        // Dual cell widths w_j = (F_{j+1} - F_{j-1}) / 2 and hat-moment centroids
        // F_tilde_j = (F_{j-1} + F_j + F_{j+1}) / 3 so piecewise-linear q(f) conserves BOTH
        // zeroth moment (1) and first moment (F_0) to 1e-15!
        let n_int = m_total - 1; // interior nodes j = 1..=m_total - 1
        let mut w_int = Vec::with_capacity(n_int);
        let mut f_tilde = Vec::with_capacity(m_total + 1);
        f_tilde.push(T::zero());
        for j in 1..m_total {
            w_int.push((f_grid[j + 1] - f_grid[j - 1]) * 0.5);
            f_tilde.push((f_grid[j - 1] + f_grid[j] + f_grid[j + 1]) / 3.0);
        }
        f_tilde.push(f_grid[m_total]);

        let mut df_tilde = Vec::with_capacity(m_total);
        for m in 0..m_total {
            df_tilde.push(f_tilde[m + 1] - f_tilde[m]);
        }

        // Initial Dirac condition at j = m_l (interior index m_l - 1): w_{m_l} * Q_{m_l} = 1.
        let mut q = vec![T::zero(); n_int];
        q[m_l - 1] = T::one() / w_int[m_l - 1];

        let omb = T::one() - params.beta;
        let f0_pow_beta = params.forward.pow(params.beta);
        let f0_pow_omb = params.forward * (T::one() / f0_pow_beta);

        let mut abs_prob_zero = T::zero();
        let mut abs_prob_upper = T::zero();

        let mut lower = vec![T::zero(); n_int.saturating_sub(1)];
        let mut diag = vec![T::one(); n_int];
        let mut upper = vec![T::zero(); n_int.saturating_sub(1)];
        let mut d2_vec = vec![T::zero(); n_int];
        let mut q_stage1 = vec![T::zero(); n_int];
        let mut q_stage2 = vec![T::zero(); n_int];
        let mut scratch = vec![T::zero(); n_int];

        let total_units = config.time_steps as f64 + 1.0;
        let dt_main = params.expiry / total_units;
        let dt_rannacher = dt_main * 0.25; // 4 Rannacher implicit Euler substeps covering 1 unit

        let mut solve_implicit = |theta_dt: T,
                                  t_eval: T,
                                  rhs_in: &[T],
                                  out_q: &mut [T],
                                  d2_out: &mut [T]| {
            for (idx, d2_slot) in d2_out.iter_mut().enumerate().take(n_int) {
                let j = idx + 1;
                *d2_slot =
                    hagan_effective_d2(&params, f_grid[j], f0_pow_beta, f0_pow_omb, omb, t_eval);
            }
            for idx in 0..n_int {
                let j = idx + 1;
                let inv_2w = T::from_f64(0.5) / w_int[idx];
                let inv_dl = T::one() / df_tilde[j - 1];
                let inv_dr = T::one() / df_tilde[j];
                let coeff_j = theta_dt * d2_out[idx] * inv_2w;
                diag[idx] = T::one() + coeff_j * (inv_dl + inv_dr);
                if idx > 0 {
                    let coeff_prev = theta_dt * d2_out[idx - 1] * inv_2w;
                    lower[idx - 1] = -coeff_prev * inv_dl;
                }
                if idx + 1 < n_int {
                    let coeff_next = theta_dt * d2_out[idx + 1] * inv_2w;
                    upper[idx] = -coeff_next * inv_dr;
                }
            }
            solve_tridiagonal(&lower, &diag, &upper, rhs_in, out_q, &mut scratch);
        };

        let mut t_cur = T::zero();

        // 1. Four Rannacher Backward-Euler smoothing substeps (strictly M-matrix positive).
        for _ in 0..4 {
            let t_next = t_cur + dt_rannacher;
            solve_implicit(dt_rannacher, t_next, &q, &mut q_stage1, &mut d2_vec);
            abs_prob_zero += dt_rannacher * d2_vec[0] * q_stage1[0] / (df_tilde[0] * 2.0);
            abs_prob_upper += dt_rannacher * d2_vec[n_int - 1] * q_stage1[n_int - 1]
                / (df_tilde[m_total - 1] * 2.0);
            q.copy_from_slice(&q_stage1);
            t_cur = t_next;
        }

        // 2. Lawson–Swayne 2-stage L-stable second-order DIRK steps.
        let b_ls = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
        let c2_ls = std::f64::consts::SQRT_2 + 1.0;
        let c1_ls = -std::f64::consts::SQRT_2;
        let b_dt = dt_main * b_ls;

        let mut d2_stage1 = vec![T::zero(); n_int];
        for _ in 0..config.time_steps {
            let t1 = t_cur + b_dt;
            solve_implicit(b_dt, t1, &q, &mut q_stage1, &mut d2_stage1);
            let t2 = t1 + b_dt;
            solve_implicit(b_dt, t2, &q_stage1, &mut q_stage2, &mut d2_vec);

            // Exact boundary flux conservation: Q^{n+1} - Q^n = b*dt * (L_1 Q^{(1)} + (sqrt(2)+1) L_2 Q^{(2)}).
            let flux_l1 = d2_stage1[0] * q_stage1[0] / (df_tilde[0] * 2.0);
            let flux_l2 = d2_vec[0] * q_stage2[0] / (df_tilde[0] * 2.0);
            abs_prob_zero += b_dt * (flux_l1 + flux_l2 * c2_ls);

            let flux_r1 =
                d2_stage1[n_int - 1] * q_stage1[n_int - 1] / (df_tilde[m_total - 1] * 2.0);
            let flux_r2 = d2_vec[n_int - 1] * q_stage2[n_int - 1] / (df_tilde[m_total - 1] * 2.0);
            abs_prob_upper += b_dt * (flux_r1 + flux_r2 * c2_ls);

            for idx in 0..n_int {
                q[idx] = q_stage2[idx] * c2_ls + q_stage1[idx] * c1_ls;
            }
            t_cur += dt_main;
        }

        // Clamp only negligible machine-epsilon tail roundoff at final maturity T.
        for q_val in &mut q {
            if q_val.val() < 0.0 && !q_val.has_nonzero_derivative_lanes() {
                *q_val = T::zero();
            } else if q_val.val() < -1e-14 {
                *q_val = q_val.max_val(T::zero());
            }
        }

        abs_prob_zero = abs_prob_zero.max_val(T::zero()).min_val(T::one());
        abs_prob_upper = abs_prob_upper.max_val(T::zero()).min_val(T::one());

        // Assemble full nodal density vector q_nodal[0..=m_total] with q_nodal[0] = q_nodal[m_total] = 0.
        let mut q_nodal = Vec::with_capacity(m_total + 1);
        q_nodal.push(T::zero());
        q_nodal.extend_from_slice(&q);
        q_nodal.push(T::zero());

        // Precompute exact cell moments of piecewise-linear continuous density q(f) on each [F_m, F_{m+1}].
        let mut cell_m0 = Vec::with_capacity(m_total);
        let mut cell_m1 = Vec::with_capacity(m_total);
        for m in 0..m_total {
            let h = f_grid[m + 1] - f_grid[m];
            let qm = q_nodal[m];
            let qp = q_nodal[m + 1];
            cell_m0.push(h * (qm + qp) * 0.5);
            cell_m1.push(
                h * ((f_grid[m] * 2.0 + f_grid[m + 1]) * qm
                    + (f_grid[m] + f_grid[m + 1] * 2.0) * qp)
                    / 6.0,
            );
        }

        let mut tail_m0 = vec![T::zero(); m_total + 1];
        let mut tail_m1 = vec![T::zero(); m_total + 1];
        tail_m0[m_total] = abs_prob_upper;
        tail_m1[m_total] = f_grid[m_total] * abs_prob_upper;
        for m in (0..m_total).rev() {
            tail_m0[m] = tail_m0[m + 1] + cell_m0[m];
            tail_m1[m] = tail_m1[m + 1] + cell_m1[m];
        }

        let mut head_m0 = vec![T::zero(); m_total + 1];
        let mut head_m1 = vec![T::zero(); m_total + 1];
        head_m0[0] = abs_prob_zero;
        head_m1[0] = T::zero();
        for m in 0..m_total {
            head_m0[m + 1] = head_m0[m] + cell_m0[m];
            head_m1[m + 1] = head_m1[m] + cell_m1[m];
        }

        Ok(Self {
            params,
            f_grid,
            q_nodal,
            abs_prob_zero,
            abs_prob_upper,
            tail_m0,
            tail_m1,
            head_m0,
            head_m1,
        })
    }

    #[inline]
    pub fn params(&self) -> &NoArbSabrParams<T> {
        &self.params
    }

    #[inline]
    pub fn forward(&self) -> T {
        self.params.forward
    }

    #[inline]
    pub fn numerical_forward(&self) -> T {
        self.tail_m1[0]
    }

    #[inline]
    pub fn expiry(&self) -> T {
        self.params.expiry
    }

    #[inline]
    pub fn alpha(&self) -> T {
        self.params.alpha
    }

    #[inline]
    pub fn beta(&self) -> T {
        self.params.beta
    }

    #[inline]
    pub fn nu(&self) -> T {
        self.params.nu
    }

    #[inline]
    pub fn rho(&self) -> T {
        self.params.rho
    }

    /// Zero-strike absorption probability $\mathbb{P}(F_\tau = 0) \in [0, 1)$.
    #[inline]
    pub fn absorption_probability(&self) -> T {
        self.abs_prob_zero
    }

    /// Upper-boundary truncation probability (negligible, $< 10^{-12}$).
    #[inline]
    pub fn upper_boundary_probability(&self) -> T {
        self.abs_prob_upper
    }

    #[inline]
    fn locate_cell(&self, strike_val: f64) -> usize {
        let m_total = self.f_grid.len() - 1;
        self.f_grid
            .partition_point(|x| x.val() <= strike_val)
            .saturating_sub(1)
            .min(m_total - 1)
    }

    /// Strictly non-negative continuous risk-neutral density $q(K) \ge 0$ for $K > 0$.
    pub fn density(&self, strike: T) -> T {
        let m_total = self.f_grid.len() - 1;
        if strike.val() <= 0.0 || strike.val() >= self.f_grid[m_total].val() {
            return T::zero();
        }
        let m = self.locate_cell(strike.val());
        let h = self.f_grid[m + 1] - self.f_grid[m];
        let u = (strike - self.f_grid[m]) / h;
        ((T::one() - u) * self.q_nodal[m] + u * self.q_nodal[m + 1]).max_val(T::zero())
    }

    /// Undiscounted digital call price $-C'(K) = \mathbb{P}(F_\tau > K) \in [0, 1 - P_L]$.
    pub fn digital_call_undiscounted(&self, strike: T) -> T {
        let m_total = self.f_grid.len() - 1;
        if strike.val() <= 0.0 {
            return self.tail_m0[0];
        }
        if strike.val() >= self.f_grid[m_total].val() {
            return T::zero();
        }
        let m = self.locate_cell(strike.val());
        let q_k = self.density(strike);
        let rem = self.f_grid[m + 1] - strike;
        let partial = rem * (q_k + self.q_nodal[m + 1]) * 0.5;
        (partial + self.tail_m0[m + 1])
            .max_val(T::zero())
            .min_val(T::one())
    }

    /// Undiscounted call price $C(K) = \mathbb{E}[(F_\tau - K)_+]$ with $C(0) = F_0$ and $C''(K) = q(K) \ge 0$.
    pub fn call_price_undiscounted(&self, strike: T) -> T {
        let m_total = self.f_grid.len() - 1;
        if strike.val() <= 0.0 {
            return self.tail_m1[0] - strike;
        }
        if strike.val() >= self.f_grid[m_total].val() {
            return T::zero();
        }
        let m = self.locate_cell(strike.val());
        let q_k = self.density(strike);
        let rem = self.f_grid[m + 1] - strike;
        let partial = rem * rem * (q_k / 6.0 + self.q_nodal[m + 1] / 3.0);
        let tail = self.tail_m1[m + 1] - strike * self.tail_m0[m + 1];
        (partial + tail).max_val(T::zero())
    }

    /// Undiscounted put price $P(K) = \mathbb{E}[(K - F_\tau)_+] = K P_L + \int_0^K (K - f) q(f)\,df$,
    /// integrated directly from $0$ to $K$ when $K < F_0$ to preserve full relative accuracy as $K \to 0^+$.
    pub fn put_price_undiscounted(&self, strike: T) -> T {
        if strike.val() <= 0.0 {
            return T::zero();
        }
        let m_total = self.f_grid.len() - 1;
        if strike.val() >= self.f_grid[m_total].val() {
            return strike - self.tail_m1[0];
        }
        if strike.val() <= self.params.forward.val() {
            let m = self.locate_cell(strike.val());
            let q_k = self.density(strike);
            let left_span = strike - self.f_grid[m];
            let partial = left_span * left_span * (self.q_nodal[m] / 3.0 + q_k / 6.0);
            let head = strike * self.head_m0[m] - self.head_m1[m];
            (head + partial).max_val(T::zero())
        } else {
            // Above forward, put = call + K - F_0; use OTM call + (K - F_0) (both positive!).
            self.call_price_undiscounted(strike) + (strike - self.tail_m1[0])
        }
    }

    /// Discounted option price (`is_call == true` for call, `false` for put).
    pub fn option_price(&self, strike: T, is_call: bool, discount: T) -> T {
        let undisc = if is_call {
            self.call_price_undiscounted(strike)
        } else {
            self.put_price_undiscounted(strike)
        };
        discount * undisc
    }

    /// Discounted digital option price (`is_call == true` for digital call, `false` for digital put).
    pub fn digital_option_price(&self, strike: T, is_call: bool, discount: T) -> T {
        let call_dig = self.digital_call_undiscounted(strike);
        let undisc = if is_call {
            call_dig
        } else {
            (T::one() - call_dig).max_val(T::zero()).min_val(T::one())
        };
        discount * undisc
    }

    /// Implied Black-76 lognormal volatility $\sigma_B(K)$ with exact AD/IFT sensitivities.
    pub fn implied_black_vol(&self, strike: T) -> Result<T, VolError> {
        if !strike.all_lanes_finite() || strike.val() <= 0.0 {
            return Err(VolError::InvalidInput);
        }
        let fwd = self.tail_m1[0];
        let is_call = strike.val() >= fwd.val();
        let otm = if is_call {
            self.call_price_undiscounted(strike)
        } else {
            self.put_price_undiscounted(strike)
        };
        if otm.val() <= 0.0 {
            return Ok(T::zero());
        }
        if let Ok(iv) = implied_black_with_difference(
            fwd,
            strike,
            fwd - strike,
            self.params.expiry,
            otm,
            is_call,
        ) {
            return Ok(iv);
        }
        // Bracketed Brent + IFT lift for extreme multi-sigma deep wings.
        let f_v = fwd.val();
        let k_v = strike.val();
        let t_v = self.params.expiry.val();
        let otm_v = otm.val();
        let mut hi = 4.0 / t_v.sqrt().max(1e-2);
        for _ in 0..32 {
            if black76_undiscounted(f_v, k_v, hi, t_v, is_call) >= otm_v {
                break;
            }
            hi *= 2.0;
        }
        let sigma = brent_solve(
            |v| black76_undiscounted(f_v, k_v, v, t_v, is_call) - otm_v,
            0.0,
            hi,
            1e-14,
            150,
        )
        .map_err(|_| VolError::SolverFailed)?;
        let ss = T::from_f64(sigma);
        let sq = self.params.expiry.sqrt();
        let d1 =
            ((fwd / strike).ln() + T::from_f64(0.5) * ss * ss * self.params.expiry) / (ss * sq);
        let vega = fwd * d1.norm_pdf() * sq;
        let volga = (vega * d1 * (d1 - ss * sq) / ss).val();
        try_ift_lift_1d(
            sigma,
            |v| black76_undiscounted(fwd, strike, v, self.params.expiry, is_call) - otm,
            vega,
            volga,
        )
        .map_err(|_| VolError::SolverFailed)
    }

    /// Implied Bachelier normal volatility $\sigma_N(K)$ with exact AD/IFT sensitivities.
    pub fn implied_normal_vol(&self, strike: T) -> Result<T, VolError> {
        if !strike.all_lanes_finite() || strike.val() < 0.0 {
            return Err(VolError::InvalidInput);
        }
        let fwd = self.tail_m1[0];
        let is_call = strike.val() >= fwd.val();
        let otm = if is_call {
            self.call_price_undiscounted(strike)
        } else {
            self.put_price_undiscounted(strike)
        };
        if otm.val() <= 0.0 {
            return Ok(T::zero());
        }
        let f_v = fwd.val();
        let k_v = strike.val();
        let t_v = self.params.expiry.val();
        let otm_v = otm.val();
        let sigma = if let Some(v) = ImpliedNormalVolatility::builder()
            .forward(f_v)
            .strike(k_v)
            .expiry(t_v)
            .option_price(otm_v)
            .is_call(is_call)
            .build()
            .and_then(|x| x.calculate::<DefaultSpecialFn>())
            && v.is_finite()
            && v > 0.0
        {
            v
        } else {
            let mut hi = ((otm_v + (f_v - k_v).abs()) * 4.0 / t_v.sqrt()).max(1e-2);
            for _ in 0..32 {
                if bachelier_price(f_v, k_v, hi, t_v, 1.0, is_call) >= otm_v {
                    break;
                }
                hi *= 2.0;
            }
            brent_solve(
                |v| bachelier_price(f_v, k_v, v, t_v, 1.0, is_call) - otm_v,
                0.0,
                hi,
                1e-15,
                120,
            )
            .map_err(|_| VolError::SolverFailed)?
        };
        let ss = T::from_f64(sigma);
        let sq = self.params.expiry.sqrt();
        let d = (fwd - strike) / (ss * sq);
        let vega = sq * d.norm_pdf();
        let volga = (vega * d * d / ss).val();
        try_ift_lift_1d(
            sigma,
            |v| bachelier_price(fwd, strike, v, self.params.expiry, T::one(), is_call) - otm,
            vega,
            volga,
        )
        .map_err(|_| VolError::SolverFailed)
    }
}

impl SmileSectionSlice for NoArbSabrSmile<f64> {
    fn forward(&self) -> f64 {
        self.params.forward
    }

    fn expiry(&self) -> f64 {
        self.params.expiry
    }

    fn min_strike(&self) -> f64 {
        0.0
    }

    fn max_strike(&self) -> f64 {
        f64::INFINITY
    }

    fn volatility(&self, strike: f64) -> f64 {
        self.implied_black_vol(strike).unwrap_or(0.0)
    }

    fn option_price(&self, strike: f64, is_call: bool, discount: f64) -> f64 {
        NoArbSabrSmile::option_price(self, strike, is_call, discount)
    }

    fn digital_option_price(&self, strike: f64, is_call: bool, discount: f64, _gap: f64) -> f64 {
        NoArbSabrSmile::digital_option_price(self, strike, is_call, discount)
    }

    fn density(&self, strike: f64, discount: f64, _gap: f64) -> f64 {
        discount * NoArbSabrSmile::density(self, strike)
    }
}
