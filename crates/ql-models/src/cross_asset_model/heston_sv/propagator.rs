//! Exact Gaussian `LGM1F` + $C^2$-quintic Andersen–QE CIR variance + Broadie–Kaya
//! conditional orthogonal log-spot step propagator (`CrossAssetHestonPropagator<T>`)
//! under the domestic `LGM1F` numeraire measure $\mathbb{Q}^{N_0}$.

use super::{
    CamEqComponent, CamFxComponent, CamResult, CrossAssetHestonModel, avg_piecewise_sq, cfin,
    cnneg, cpos, passive_zero, req, smooth_quintic, smooth_softplus, smooth_sqrt_pos,
    smooth_upper_bound,
};
use crate::cross_asset_model::{
    CrossAssetCurveProvider, CrossAssetError, integrate_piecewise_1d, pivoted_cholesky_psd,
};
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature::gauss_legendre;

#[inline]
fn neg_log_norm_cdf<T: Real>(x: T) -> T {
    if x.val() >= -25.0 {
        return -x.norm_cdf().ln();
    }
    let ax = -x;
    T::from_f64(0.5) * ax * ax + (ax * std::f64::consts::TAU.sqrt()).ln()
        - (-(T::one() / (ax * ax))).ln_1p()
}

/// Evaluates the positivity-preserving $C^2$-quintic-blended Andersen–QE CIR variance step
/// `(v_next, (v_next - m) / sigma_v)` from conditional mean `m > 0`, vol-of-vol `sigma_v >= 0`,
/// variance factor `vf >= 0` (`s^2 = sigma_v^2 * vf`), and standard normal `z`.
///
/// The quadratic branch algebraically factors out `sigma_v`, keeping `(v_next - m) / sigma_v`
/// smooth ($C^\infty$) across `sigma_v = 0` for `f64`, `Dual`, `Dual2`, and `TapeVar`.
fn qe_variance_step_centered<T: Real>(m: T, sigma_v: T, vf: T, z: T) -> (T, T) {
    if passive_zero(sigma_v) {
        let v_next = m.max_val(T::zero());
        let dv_over_sig = if vf.val() > 1e-30 {
            vf.sqrt() * z
        } else {
            T::zero()
        };
        return (v_next, dv_over_sig);
    }
    if m.val() <= 1e-30 {
        return (T::zero(), T::zero());
    }
    if vf.val() <= 1e-30 {
        return (m.max_val(T::zero()), T::zero());
    }
    let sqrt_vf = vf.sqrt();
    let s_m_hat = sqrt_vf / m;
    let sm = sigma_v * s_m_hat;
    let psi = sm * sm;

    let quad = || {
        let tmp = T::from_f64(2.0) - psi;
        let denom_r = (tmp + (tmp * 2.0).sqrt()).sqrt();
        let r_hat = s_m_hat / denom_r;
        let r = sigma_v * r_hat;
        let inv_1pr2 = T::one() / (T::one() + r * r);
        let u = T::one() + r * z;
        let v_next = (m * inv_1pr2) * u * u;
        let dv_over_sig =
            (m * inv_1pr2) * (r_hat * z * 2.0 + sigma_v * r_hat * r_hat * (z * z - T::one()));
        (v_next, dv_over_sig)
    };

    let exp_b = || {
        let omp = T::from_f64(2.0) / (psi + T::one());
        let v_next = (m / omp) * smooth_softplus(omp.ln() + neg_log_norm_cdf(-z), 1e-3);
        let dv_over_sig = (v_next - m) / sigma_v;
        (v_next, dv_over_sig)
    };

    if psi.val() <= 1.2 {
        quad()
    } else if psi.val() >= 1.8 {
        exp_b()
    } else {
        let w = smooth_quintic(psi, 1.2, 1.8);
        let (vq, dq) = quad();
        let (ve, de) = exp_b();
        (vq * (T::one() - w) + ve * w, dq * (T::one() - w) + de * w)
    }
}

/// Exact Andersen (2008) Proposition 5 martingale-preserving log-MGF
/// $\ln \mathbb{E}[\exp(A_{\mathrm{eff}} (v_{\mathrm{next}} - m))]$ together with the
/// smoothly pole-saturated coupling `sig_a_eff = sigma_v * A_eff` for the $C^2$-quintic-blended
/// QE distribution with mean `m` and variance `sigma_v^2 * vf`.
///
/// Smoothly saturates `sig_a` strictly below the active QE exponential-moment pole
/// ($2 a A \le 0.85$ and $A m / (1 - p) \le 0.85$, Andersen 2008 §3.2.4) using a $C^2$ quartic
/// ramp (exact identity on all normal steps with `sig_a <= 0.765 * pole`) and returns
/// `(log_mgf, sig_a_eff)` so the caller's `dy_sv` remains strictly martingale-preserving and
/// $C^2$-differentiable even on extreme coarse-step positive-correlation grids.
fn qe_centered_log_mgf_capped<T: Real>(m: T, sigma_v: T, vf: T, sig_a: T) -> (T, T) {
    if passive_zero(sigma_v) {
        return (sig_a * sig_a * vf.max_val(T::zero()) * 0.5, sig_a);
    }
    if m.val() <= 1e-30 || vf.val() <= 1e-30 {
        return (T::zero(), sig_a);
    }
    let sqrt_vf = vf.sqrt();
    let s_m_hat = sqrt_vf / m;
    let sm = sigma_v * s_m_hat;
    let psi = sm * sm;

    // Smooth C^2 upper saturation of sig_a strictly below the QE exponential-moment pole.
    // Since exp_pole < quad_pole for all psi in (0, 1.8], blending quad_pole -> exp_pole
    // across psi in [0.8, 1.2] guarantees both 1 - 2*a*A >= 0.15 (psi <= 1.8) and
    // 1 - A*m/(1-p) >= 0.15 (psi >= 1.2) everywhere.
    let sig_a_eff = if sigma_v.val() > 1e-18 {
        let exp_pole = sigma_v * (T::from_f64(2.0) / (psi + T::one())) / m;
        let cap_opt = if psi.val() >= 1.2 {
            Some(exp_pole * 0.85)
        } else {
            let tmp = T::from_f64(2.0) - psi;
            let denom_r = (tmp + (tmp * 2.0).sqrt()).sqrt();
            let r_hat = s_m_hat / denom_r;
            let r = sigma_v * r_hat;
            let a_hat = m * r_hat * r_hat / (T::one() + r * r);
            let denom_q = a_hat * sigma_v * 2.0;
            if denom_q.val() > 1e-18 {
                let quad_pole = T::one() / denom_q;
                if psi.val() <= 0.8 {
                    Some(quad_pole * 0.85)
                } else {
                    let w_c = smooth_quintic(psi, 0.8, 1.2);
                    Some((quad_pole * (T::one() - w_c) + exp_pole * w_c) * 0.85)
                }
            } else {
                None
            }
        };
        if let Some(cap) = cap_opt {
            let delta = (0.1 * cap.val()).max(1e-12);
            smooth_upper_bound(sig_a, cap, delta)
        } else {
            sig_a
        }
    } else {
        sig_a
    };

    let quad_mgf = || {
        let tmp = T::from_f64(2.0) - psi;
        let denom_r = (tmp + (tmp * 2.0).sqrt()).sqrt();
        let r_hat = s_m_hat / denom_r;
        let r = sigma_v * r_hat;
        let inv_1pr2 = T::one() / (T::one() + r * r);
        // a = m * r^2 / (1 + r^2) = sigma_v^2 * a_hat
        let a_hat = m * r_hat * r_hat * inv_1pr2;
        // a * A = a_hat * sigma_v * (sigma_v * A)
        let a_a = a_hat * sigma_v * sig_a_eff;
        let one_m_2aa = T::one() - a_a * 2.0;
        // 2 * m * a * A^2 = 2 * m * a_hat * (sigma_v * A)^2
        let two_m_a_a2 = m * a_hat * sig_a_eff * sig_a_eff * 2.0;
        let rat = (two_m_a_a2 - a_a * a_a * 2.0) / one_m_2aa;
        // -0.5 * ln(1 - 2*a_a) - a_a, cancellation-free for |2*a_a| < 1e-2.
        let two_aa = a_a * 2.0;
        let log_rem = if two_aa.val().abs() < 1e-2 {
            let mut pow = two_aa * two_aa;
            let mut sum = pow * 0.25;
            for n in 3..=10 {
                pow *= two_aa;
                sum += pow / (2.0 * n as f64);
            }
            sum
        } else {
            -(-two_aa).ln_1p() * 0.5 - a_a
        };
        rat + log_rem
    };

    let exp_mgf = || {
        let omp = T::from_f64(2.0) / (psi + T::one());
        let a_val = sig_a_eff / sigma_v;
        let am_over_omp = a_val * m / omp;
        let denom = T::one() - am_over_omp;
        let arg = T::one() - omp + omp / denom;
        arg.ln() - a_val * m
    };

    let log_mgf = if psi.val() <= 1.2 {
        quad_mgf()
    } else if psi.val() >= 1.8 {
        exp_mgf()
    } else {
        let w = smooth_quintic(psi, 1.2, 1.8);
        quad_mgf() * (T::one() - w) + exp_mgf() * w
    };
    (log_mgf, sig_a_eff)
}

/// Precomputed CIR transition coefficients for one Heston component on $[t_k, t_{k+1}]$.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CirStepCoeffs<T: Real> {
    kappa: T,
    theta: T,
    sigma_v: T,
    rho_spot_var: T,
    e_kdt: T,
    one_m_e: T,
    dec_dt: T,
    c_kappa: T,
    eta_rms: T,
    eta_rms_sq: T,
    /// Precomputed domestic-numeraire $\mathbb{Q}^{N_0}$ variance Girsanov weights `(w0, w1)` for
    /// $\rho_{z_0, v} \int_s^t e^{-\kappa(t-u)} H_0(u)\alpha_0(u)\,du$.
    gir_dom_w0: T,
    gir_dom_w1: T,
}

impl<T: Real> CirStepCoeffs<T> {
    fn step_variance_and_sv_log_increment(
        &self,
        dt: f64,
        v_s: T,
        z_spot: T,
        z_var: T,
        extra_gir_w0: T,
        extra_gir_w1: T,
    ) -> (T, T, T) {
        let m0 = v_s * self.e_kdt + self.theta * self.one_m_e;
        let v_det_int = self.theta * dt + (v_s - self.theta) * self.dec_dt;
        let vf = self.dec_dt * (v_s * self.e_kdt + self.theta * (self.one_m_e * 0.5));

        let gw0 = self.gir_dom_w0 + extra_gir_w0;
        let gw1 = self.gir_dom_w1 + extra_gir_w1;

        let has_gir = gw0.val() != 0.0
            || gw1.val() != 0.0
            || gw0.has_nonzero_derivative_lanes()
            || gw1.has_nonzero_derivative_lanes();

        let (m_corr, v_next, dv_centered_over_sig) = if !has_gir {
            let (vn, dv) = qe_variance_step_centered(m0, self.sigma_v, vf, z_var);
            (m0, vn, dv)
        } else {
            let eps_m = (1e-4 * m0.val().max(1e-8)).max(1e-12);
            let sv_s = smooth_sqrt_pos(v_s);
            // Predictor:
            let delta_pred = self.sigma_v * (gw0 + gw1) * sv_s;
            let m_pred = smooth_softplus(m0 + delta_pred - 1e-14, eps_m) + 1e-14;
            let (v_pred, _) = qe_variance_step_centered(m_pred, self.sigma_v, vf, z_var);
            // Corrector:
            let sv_pred = smooth_sqrt_pos(v_pred);
            let delta_corr = self.sigma_v * (gw0 * sv_s + gw1 * sv_pred);
            let m_corr = smooth_softplus(m0 + delta_corr - 1e-14, eps_m) + 1e-14;
            let (vn, dv) = qe_variance_step_centered(m_corr, self.sigma_v, vf, z_var);
            (m_corr, vn, dv)
        };

        // Guaranteed >= 0 integrated variance: exact at sigma_v = 0, O(dt^2) accurate for sigma_v > 0.
        let v_bar_raw = v_det_int + (v_next - m0) * (0.5 * dt);
        let v_bar = v_bar_raw.max_val(T::zero());

        // Broadie-Kaya / Andersen-QE martingale-preserving conditional orthogonal log-spot increment:
        // E[exp(dy_sv) | v_s] == 1 identically.
        let rho = self.rho_spot_var;
        let sig_a = rho * self.eta_rms * self.c_kappa
            - rho * rho * self.eta_rms_sq * (0.25 * dt) * self.sigma_v;
        let (log_mgf, sig_a_eff) = qe_centered_log_mgf_capped(m_corr, self.sigma_v, vf, sig_a);
        let one_m_rho2 = T::one() - rho * rho;
        let z_orth = z_spot - rho * z_var;
        let sqrt_v_bar = smooth_sqrt_pos(v_bar);

        let dy_sv = -log_mgf - one_m_rho2 * self.eta_rms_sq * v_bar * 0.5
            + sig_a_eff * dv_centered_over_sig
            + self.eta_rms * sqrt_v_bar * z_orth;

        (v_next, v_bar, dy_sv)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum FxStepKernel<T: Real> {
    Bs {
        /// Gauss index of exact $\int_s^t \sigma_{x,j}(u)\,dW_{x,j}(u)$.
        gauss_fx_idx: usize,
        /// Exact deterministic FX drift over $[s, t]$ (carry - 0.5*var + conv0 - convi + cross).
        drift: T,
        /// Exact foreign IR drift $\int_s^t \gamma_{j+1}(u)\,du$.
        foreign_ir_drift: T,
    },
    Heston {
        var_state_idx: usize,
        gauss_spot_idx: usize,
        gauss_var_idx: usize,
        cir: CirStepCoeffs<T>,
        /// Carry + IR convexity - $\int_s^t (H_c(t) - H_c(u)) \gamma_c^{\mathrm{IR}}(u)\,du$.
        base_drift: T,
        /// Pure IR foreign drift $\int_s^t \gamma_c^{\mathrm{IR}}(u)\,du$.
        foreign_ir_pure_drift: T,
        /// Weights for $-\rho_{z_c, x_j} \int_s^t \alpha_c(u)\eta_j(u)\sqrt{v_j(u)}\,du$ in $z_c$.
        zc_fx_w0: T,
        zc_fx_w1: T,
        /// Weights for $\int_s^t [\rho_{z_0, x_j} H_0(u)\alpha_0(u) + \rho_{z_c, x_j}(H_c(t)-H_c(u))\alpha_c(u)]\eta_j(u)\sqrt{v_j(u)}\,du$.
        spot_cross_w0: T,
        spot_cross_w1: T,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum EqStepKernel<T: Real> {
    Bs {
        currency_idx: usize,
        gauss_eq_idx: usize,
        /// Deterministic drift (carry - 0.5*var + conv_c + IR & BS-FX cross).
        base_drift: T,
        /// When currency > 0 has Heston FX: weights multiplying $(\sqrt{v_{\mathrm{FX}}(s)}, \sqrt{v_{\mathrm{FX}}(t)})$
        /// for $-\rho_{z_c, x}\int(H_c(t)-H_c(u))\alpha_c\eta_{\mathrm{FX}}\,du - \rho_{x, s}\int\sigma_s\eta_{\mathrm{FX}}\,du$.
        for_heston_fx_w0: T,
        for_heston_fx_w1: T,
    },
    Heston {
        currency_idx: usize,
        var_state_idx: usize,
        gauss_spot_idx: usize,
        gauss_var_idx: usize,
        cir: CirStepCoeffs<T>,
        /// Carry + conv_c + pure foreign IR integral (plus BS FX foreign IR term when FX is BS).
        base_drift: T,
        /// Domestic-numeraire log-spot cross drift weights for $\rho_{z_0, s_k}\int H_0\alpha_0\eta_k\sqrt{v_k}\,du$
        /// (plus BS-FX quanto $-\rho_{x, s_k}\int \sigma_{\mathrm{FX}}\eta_k\sqrt{v_k}\,du$ when FX is BS).
        spot_lin_w0: T,
        spot_lin_w1: T,
        /// When currency > 0 has Heston FX: foreign IR drift weights multiplying $(\sqrt{v_{\mathrm{FX}}(s)}, \sqrt{v_{\mathrm{FX}}(t)})$.
        for_ir_fx_w0: T,
        for_ir_fx_w1: T,
        /// When currency > 0 has Heston FX: quanto variance Girsanov weights multiplying $(\sqrt{v_{\mathrm{FX}}(s)}, \sqrt{v_{\mathrm{FX}}(t)})$
        /// for $-\rho_{x, v_{\mathrm{EQ}}}\int e^{-\kappa_k(t-u)}\eta_{\mathrm{FX}}(u)\,du$.
        gir_fx_w0: T,
        gir_fx_w1: T,
        /// When currency > 0 has Heston FX: quanto log-spot drift $-\rho_{x, s_k}\int \eta_{\mathrm{FX}}(u)\eta_k(u)\,du / \Delta t$.
        quanto_heston_coeff: T,
    },
}

/// Precomputed single-step transition kernel on $[t_k, t_{k+1}]$ for [`CrossAssetHestonPropagator`].
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetHestonStep<T: Real = f64> {
    pub t_start: f64,
    pub t_end: f64,
    pub dt: f64,
    pub state_dim: usize,
    pub gauss_dim: usize,
    pub active_rank: usize,
    /// Row-major `gauss_dim x gauss_dim` exact Gaussian step covariance $C_k$.
    pub gauss_covariance: Vec<T>,
    /// Row-major `gauss_dim x gauss_dim` pivoted Cholesky factor $L_k$ ($L_k L_k^\top = C_k$).
    pub gauss_diffusion_sqrt: Vec<T>,
    num_currencies: usize,
    dh_ir: Vec<T>,
    fx_spot_state_indices: Vec<usize>,
    eq_spot_state_indices: Vec<usize>,
    fx_kernels: Vec<FxStepKernel<T>>,
    eq_kernels: Vec<EqStepKernel<T>>,
}

impl<T: Real> CrossAssetHestonStep<T> {
    /// Advances `current_state` over $[t_k, t_{k+1}]$ into `next_state` using `normal_draws`
    /// (length must be at least `active_rank`).
    pub fn advance(&self, current_state: &[T], normal_draws: &[T], next_state: &mut [T]) {
        assert_eq!(current_state.len(), self.state_dim);
        assert_eq!(next_state.len(), self.state_dim);
        assert!(normal_draws.len() >= self.active_rank);

        let g_dim = self.gauss_dim;
        let cols = self.active_rank.min(normal_draws.len());
        let mut g = vec![T::zero(); g_dim];
        for (r, slot) in g.iter_mut().enumerate().take(g_dim) {
            let row_off = r * g_dim;
            let mut acc = T::zero();
            for (c, &zc) in normal_draws.iter().enumerate().take(cols) {
                acc += self.gauss_diffusion_sqrt[row_off + c] * zc;
            }
            *slot = acc;
        }

        let n_ccy = self.num_currencies;
        // Layout of g:
        // [0..n_ccy]: G_{z, c} = int_s^t alpha_c(u) dW_{z_c}(u)
        // [n_ccy..2*n_ccy]: G_{I, c} = int_s^t (H_c(t) - H_c(u)) alpha_c(u) dW_{z_c}(u)
        // [2*n_ccy..]: FX & EQ spot/var Gaussians

        // 1. Domestic IR (exact Gaussian martingale under Q^{N_0}):
        let z0_s = current_state[0];
        next_state[0] = z0_s + g[0];
        let g_i0 = g[n_ccy];

        // 2. FX variances, foreign IR states, and FX log-spots:
        let mut fx_v_next_and_vbar: Vec<Option<(T, T, T)>> =
            Vec::with_capacity(self.fx_kernels.len());
        for (j, fk) in self.fx_kernels.iter().enumerate() {
            let ccy = j + 1;
            let x_idx = self.fx_spot_state_indices[j];
            let zc_s = current_state[ccy];
            let x_s = current_state[x_idx];
            let g_zc = g[ccy];
            let g_ic = g[n_ccy + ccy];

            match fk {
                FxStepKernel::Bs {
                    gauss_fx_idx,
                    drift,
                    foreign_ir_drift,
                } => {
                    next_state[ccy] = zc_s + *foreign_ir_drift + g_zc;
                    next_state[x_idx] =
                        x_s + self.dh_ir[0] * z0_s - self.dh_ir[ccy] * zc_s + *drift + g_i0 - g_ic
                            + g[*gauss_fx_idx];
                    fx_v_next_and_vbar.push(None);
                }
                FxStepKernel::Heston {
                    var_state_idx,
                    gauss_spot_idx,
                    gauss_var_idx,
                    cir,
                    base_drift,
                    foreign_ir_pure_drift,
                    zc_fx_w0,
                    zc_fx_w1,
                    spot_cross_w0,
                    spot_cross_w1,
                } => {
                    let v_s = current_state[*var_state_idx];
                    let (v_next, v_bar, dy_sv) = cir.step_variance_and_sv_log_increment(
                        self.dt,
                        v_s,
                        g[*gauss_spot_idx],
                        g[*gauss_var_idx],
                        T::zero(),
                        T::zero(),
                    );
                    next_state[*var_state_idx] = v_next;
                    let sv_s = smooth_sqrt_pos(v_s);
                    let sv_t = smooth_sqrt_pos(v_next);

                    next_state[ccy] =
                        zc_s + *foreign_ir_pure_drift + *zc_fx_w0 * sv_s + *zc_fx_w1 * sv_t + g_zc;

                    let cross_drift = *spot_cross_w0 * sv_s + *spot_cross_w1 * sv_t;
                    next_state[x_idx] = x_s + self.dh_ir[0] * z0_s - self.dh_ir[ccy] * zc_s
                        + *base_drift
                        + cross_drift
                        + g_i0
                        - g_ic
                        + dy_sv;

                    fx_v_next_and_vbar.push(Some((sv_s, sv_t, v_bar)));
                }
            }
        }

        // 3. Equity variances and equity log-spots (domestic or foreign, BS or Heston FX quanto):
        for (k, ek) in self.eq_kernels.iter().enumerate() {
            let s_idx = self.eq_spot_state_indices[k];
            let s_s = current_state[s_idx];
            match ek {
                EqStepKernel::Bs {
                    currency_idx,
                    gauss_eq_idx,
                    base_drift,
                    for_heston_fx_w0,
                    for_heston_fx_w1,
                } => {
                    let c = *currency_idx;
                    let zc_s = current_state[c];
                    let g_ic = g[n_ccy + c];
                    let fx_shift = if c > 0 {
                        if let Some((sv_fx_s, sv_fx_t, _)) = fx_v_next_and_vbar[c - 1] {
                            *for_heston_fx_w0 * sv_fx_s + *for_heston_fx_w1 * sv_fx_t
                        } else {
                            T::zero()
                        }
                    } else {
                        T::zero()
                    };
                    next_state[s_idx] = s_s
                        + self.dh_ir[c] * zc_s
                        + *base_drift
                        + fx_shift
                        + g_ic
                        + g[*gauss_eq_idx];
                }
                EqStepKernel::Heston {
                    currency_idx,
                    var_state_idx,
                    gauss_spot_idx,
                    gauss_var_idx,
                    cir,
                    base_drift,
                    spot_lin_w0,
                    spot_lin_w1,
                    for_ir_fx_w0,
                    for_ir_fx_w1,
                    gir_fx_w0,
                    gir_fx_w1,
                    quanto_heston_coeff,
                } => {
                    let c = *currency_idx;
                    let zc_s = current_state[c];
                    let g_ic = g[n_ccy + c];
                    let v_s = current_state[*var_state_idx];

                    let (extra_gir0, extra_gir1, fx_ir_shift, fx_vbar_opt) = if c > 0 {
                        if let Some((sv_fx_s, sv_fx_t, v_bar_fx)) = fx_v_next_and_vbar[c - 1] {
                            (
                                *gir_fx_w0 * sv_fx_s,
                                *gir_fx_w1 * sv_fx_t,
                                *for_ir_fx_w0 * sv_fx_s + *for_ir_fx_w1 * sv_fx_t,
                                Some((sv_fx_s, sv_fx_t, v_bar_fx)),
                            )
                        } else {
                            (T::zero(), T::zero(), T::zero(), None)
                        }
                    } else {
                        (T::zero(), T::zero(), T::zero(), None)
                    };

                    let (v_next, v_bar_eq, dy_sv) = cir.step_variance_and_sv_log_increment(
                        self.dt,
                        v_s,
                        g[*gauss_spot_idx],
                        g[*gauss_var_idx],
                        extra_gir0,
                        extra_gir1,
                    );
                    next_state[*var_state_idx] = v_next;

                    let sv_eq_s = smooth_sqrt_pos(v_s);
                    let sv_eq_t = smooth_sqrt_pos(v_next);
                    let lin_drift = *spot_lin_w0 * sv_eq_s + *spot_lin_w1 * sv_eq_t;
                    let quanto_heston_drift = if let Some((_, _, v_bar_fx)) = fx_vbar_opt {
                        // Exact step cross-variation matching for composite martingale preservation:
                        *quanto_heston_coeff * smooth_sqrt_pos(v_bar_fx * v_bar_eq)
                    } else {
                        T::zero()
                    };

                    next_state[s_idx] = s_s
                        + self.dh_ir[c] * zc_s
                        + *base_drift
                        + fx_ir_shift
                        + lin_drift
                        + quanto_heston_drift
                        + g_ic
                        + dy_sv;
                }
            }
        }
    }

    /// Checked single-step transition validating slice lengths, finiteness, and variance non-negativity.
    pub fn try_advance(
        &self,
        current_state: &[T],
        normal_draws: &[T],
        next_state: &mut [T],
    ) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            req(
                current_state.len() == self.state_dim && next_state.len() == self.state_dim,
                CrossAssetError::ParameterLengthMismatch("state slice length must equal state_dim"),
            )?;
            req(
                normal_draws.len() >= self.active_rank,
                CrossAssetError::ParameterLengthMismatch(
                    "normal_draws.len() must be at least active_rank",
                ),
            )?;
            for &x in current_state {
                cfin(x, "current_state entry")?;
            }
            for &z in &normal_draws[..self.active_rank] {
                cfin(z, "normal draw")?;
            }
            for fk in &self.fx_kernels {
                if let FxStepKernel::Heston { var_state_idx, .. } = fk {
                    cnneg(current_state[*var_state_idx], "FX CIR variance >= 0")?;
                }
            }
            for ek in &self.eq_kernels {
                if let EqStepKernel::Heston { var_state_idx, .. } = ek {
                    cnneg(current_state[*var_state_idx], "EQ CIR variance >= 0")?;
                }
            }
            self.advance(current_state, normal_draws, next_state);
            for &x in next_state.iter() {
                cfin(x, "propagated next_state entry")?;
            }
            Ok(())
        })
    }

    /// Allocating convenience wrapper around [`Self::advance`].
    pub fn advance_vec(&self, current_state: &[T], normal_draws: &[T]) -> Vec<T> {
        let mut next = vec![T::zero(); self.state_dim];
        self.advance(current_state, normal_draws, &mut next);
        next
    }
}

/// Multi-step path propagator for [`CrossAssetHestonModel`] over a simulation time grid
/// $0 \le t_0 < t_1 < \dots < t_N$ under the domestic `LGM1F` numeraire $\mathbb{Q}^{N_0}$.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetHestonPropagator<T: Real = f64> {
    grid: Vec<f64>,
    state_dim: usize,
    gauss_dim: usize,
    initial_state: Vec<T>,
    steps: Vec<CrossAssetHestonStep<T>>,
}

impl<T: Real> CrossAssetHestonPropagator<T> {
    /// Precomputes exact Gaussian IR kernels, pivoted Cholesky factors, and predictor–corrector
    /// Heston transition weights across `grid` ($0 \le t_0 < t_1 < \dots < t_N$).
    pub fn try_new(
        model: &CrossAssetHestonModel<T>,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        grid: &[f64],
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                curves.num_ir_curves() == model.num_currencies(),
                CrossAssetError::ComponentCountMismatch(
                    "curves.num_ir_curves() must equal model.num_currencies()",
                ),
            )?;
            req(
                grid.len() >= 2,
                CrossAssetError::InvalidTimeWindow(
                    "simulation grid requires at least two time points",
                ),
            )?;
            req(
                !grid.iter().any(|&t| !t.is_finite() || t < 0.0)
                    && !grid.windows(2).any(|w| w[1] <= w[0]),
                CrossAssetError::InvalidTimeWindow(
                    "simulation grid times must be finite, non-negative, and strictly increasing",
                ),
            )?;

            let state_dim = model.state_dim();
            let gauss_dim = state_dim + model.num_currencies();
            let knots = model.collect_all_knots();
            let rate = model.max_rate_scale();
            let mut steps = Vec::with_capacity(grid.len() - 1);
            for w in grid.windows(2) {
                steps.push(build_heston_step(model, curves, w[0], w[1], &knots, rate)?);
            }
            let initial_state = model.initial_state();
            for &x in &initial_state {
                cfin(x, "initial state")?;
            }
            Ok(Self {
                grid: grid.to_vec(),
                state_dim,
                gauss_dim,
                initial_state,
                steps,
            })
        })
    }

    #[inline]
    pub fn grid(&self) -> &[f64] {
        &self.grid
    }
    #[inline]
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }
    #[inline]
    pub fn gauss_dim(&self) -> usize {
        self.gauss_dim
    }
    #[inline]
    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }
    #[inline]
    pub fn initial_state(&self) -> &[T] {
        &self.initial_state
    }
    #[inline]
    pub fn step(&self, step_idx: usize) -> &CrossAssetHestonStep<T> {
        &self.steps[step_idx]
    }
    #[inline]
    pub fn steps(&self) -> &[CrossAssetHestonStep<T>] {
        &self.steps
    }

    /// Advances a single step `step_idx` in place.
    #[inline]
    pub fn advance_step(
        &self,
        step_idx: usize,
        current_state: &[T],
        normal_draws: &[T],
        next_state: &mut [T],
    ) {
        self.steps[step_idx].advance(current_state, normal_draws, next_state);
    }

    /// Propagates a full path `[X(t_0), X(t_1), ..., X(t_N)]` across `grid`.
    pub fn propagate_path(&self, step_normals: &[Vec<T>]) -> CamResult<Vec<Vec<T>>> {
        TapeScope::rollback_on_err(|| {
            req(
                step_normals.len() == self.steps.len(),
                CrossAssetError::ParameterLengthMismatch(
                    "step_normals.len() must equal num_steps()",
                ),
            )?;
            let mut path = Vec::with_capacity(self.steps.len() + 1);
            path.push(self.initial_state.clone());
            for (k, step) in self.steps.iter().enumerate() {
                let mut next = vec![T::zero(); self.state_dim];
                step.try_advance(&path[k], &step_normals[k], &mut next)?;
                path.push(next);
            }
            Ok(path)
        })
    }

    /// Propagates from `initial_state` to $X(t_N)$ using a flat slice of length `num_steps() * gauss_dim()`.
    pub fn propagate_terminal(&self, flat_normals: &[T]) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            let g_dim = self.gauss_dim;
            req(
                flat_normals.len() == self.steps.len() * g_dim,
                CrossAssetError::ParameterLengthMismatch(
                    "flat_normals.len() must equal num_steps() * gauss_dim()",
                ),
            )?;
            let mut curr = self.initial_state.clone();
            let mut next = vec![T::zero(); self.state_dim];
            for (k, step) in self.steps.iter().enumerate() {
                let draws = &flat_normals[(k * g_dim)..((k + 1) * g_dim)];
                step.try_advance(&curr, draws, &mut next)?;
                std::mem::swap(&mut curr, &mut next);
            }
            Ok(curr)
        })
    }
}

/// Integrates a function `f(u)` against trapezoidal weights `(t - u)/dt` and `(u - s)/dt` over `[s, t]`.
fn integrate_trap_pair<T: Real>(
    s: f64,
    t: f64,
    knots: &[f64],
    rate: f64,
    mut f: impl FnMut(f64) -> T,
) -> (T, T) {
    let dt = t - s;
    if dt <= 0.0 {
        return (T::zero(), T::zero());
    }
    let inv_dt = 1.0 / dt;
    let w0 = integrate_piecewise_1d(s, t, knots, rate, |u| f(u) * ((t - u) * inv_dt));
    let w1 = integrate_piecewise_1d(s, t, knots, rate, |u| f(u) * ((u - s) * inv_dt));
    (w0, w1)
}

fn build_heston_step<T: Real>(
    model: &CrossAssetHestonModel<T>,
    curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
    s: f64,
    t: f64,
    knots: &[f64],
    rate: f64,
) -> CamResult<CrossAssetHestonStep<T>> {
    let dt = t - s;
    let inv_sqrt_dt = 1.0 / dt.sqrt();
    let n_ccy = model.num_currencies();
    let state_dim = model.state_dim();
    let gauss_dim = state_dim + n_ccy;

    // Assign Gaussian indices for all non-IR factors (starting at 2 * n_ccy):
    // Order mirrors CrossAssetHestonModel factor order after IR:
    // FX spots, active FX vars, EQ spots, active EQ vars.
    let gauss_fx_spot = |j: usize| -> usize { 2 * n_ccy + (model.fx_spot_factor_idx(j) - n_ccy) };
    let gauss_fx_var =
        |j: usize| -> Option<usize> { model.fx_var_factor_idx(j).map(|f| 2 * n_ccy + (f - n_ccy)) };
    let gauss_eq_spot = |k: usize| -> usize { 2 * n_ccy + (model.eq_spot_factor_idx(k) - n_ccy) };
    let gauss_eq_var =
        |k: usize| -> Option<usize> { model.eq_var_factor_idx(k).map(|f| 2 * n_ccy + (f - n_ccy)) };

    // 1. Exact Gaussian step covariance matrix C_k = int_s^t K(u) * Corr * K(u)^T du:
    // Every Gaussian row depends on exactly ONE Brownian motion factor!
    let mut cov = vec![T::zero(); gauss_dim * gauss_dim];
    let h_ir_t: Vec<T> = (0..n_ccy).map(|c| model.ir[c].h(t)).collect();
    let rule = gauss_legendre(16);
    let gl_nodes = rule.nodes();
    let gl_weights = rule.weights();

    let mut bounds = Vec::with_capacity(knots.len() + 2);
    bounds.push(s);
    for &k in knots {
        if k > s + 1e-13 && k < t - 1e-13 && k - *bounds.last().unwrap() > 1e-13 {
            bounds.push(k);
        }
    }
    bounds.push(t);

    let mut row_factor = vec![0_usize; gauss_dim];
    for c in 0..n_ccy {
        row_factor[c] = model.ir_factor_idx(c);
        row_factor[n_ccy + c] = model.ir_factor_idx(c);
    }
    for j in 0..model.fx.len() {
        row_factor[gauss_fx_spot(j)] = model.fx_spot_factor_idx(j);
        if let Some(gf) = gauss_fx_var(j) {
            row_factor[gf] = model.fx_var_factor_idx(j).unwrap();
        }
    }
    for k in 0..model.eq.len() {
        row_factor[gauss_eq_spot(k)] = model.eq_spot_factor_idx(k);
        if let Some(ge) = gauss_eq_var(k) {
            row_factor[ge] = model.eq_var_factor_idx(k).unwrap();
        }
    }

    let mut loads = vec![T::zero(); gauss_dim];
    for pair in bounds.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let span = b - a;
        if span <= 0.0 {
            continue;
        }
        let n_sub = ((span * rate).ceil() as usize).clamp(1, 64);
        let sub_dt = span / (n_sub as f64);
        for s_idx in 0..n_sub {
            let sa = a + (s_idx as f64) * sub_dt;
            let sb = if s_idx + 1 == n_sub { b } else { sa + sub_dt };
            let mid = 0.5 * (sa + sb);
            let half = 0.5 * (sb - sa);
            for (&qx, &qw) in gl_nodes.iter().zip(gl_weights.iter()) {
                let u = mid + half * qx;
                let w_eff = half * qw;

                for c in 0..n_ccy {
                    let ac = model.ir[c].alpha(u);
                    loads[c] = ac;
                    loads[n_ccy + c] = (h_ir_t[c] - model.ir[c].h(u)) * ac;
                }
                for (j, fx_c) in model.fx.iter().enumerate() {
                    match fx_c {
                        CamFxComponent::Bs(bs) => {
                            loads[gauss_fx_spot(j)] = bs.sigma(u);
                        }
                        CamFxComponent::Heston(_) => {
                            loads[gauss_fx_spot(j)] = T::from_f64(inv_sqrt_dt);
                            loads[gauss_fx_var(j).unwrap()] = T::from_f64(inv_sqrt_dt);
                        }
                    }
                }
                for (k, eq_c) in model.eq.iter().enumerate() {
                    match eq_c {
                        CamEqComponent::Bs(bs) => {
                            loads[gauss_eq_spot(k)] = bs.sigma(u);
                        }
                        CamEqComponent::Heston(_) => {
                            loads[gauss_eq_spot(k)] = T::from_f64(inv_sqrt_dt);
                            loads[gauss_eq_var(k).unwrap()] = T::from_f64(inv_sqrt_dt);
                        }
                    }
                }

                for r1 in 0..gauss_dim {
                    let l1 = loads[r1];
                    let f1 = row_factor[r1];
                    for r2 in r1..gauss_dim {
                        let f2 = row_factor[r2];
                        let contrib = l1 * loads[r2] * model.corr[f1][f2] * w_eff;
                        cov[r1 * gauss_dim + r2] += contrib;
                    }
                }
            }
        }
    }
    for r1 in 0..gauss_dim {
        for r2 in (r1 + 1)..gauss_dim {
            cov[r2 * gauss_dim + r1] = cov[r1 * gauss_dim + r2];
        }
    }
    let (gauss_diffusion_sqrt, active_rank) = pivoted_cholesky_psd(&cov, gauss_dim)?;

    // 2. Deterministic IR convexity and pure IR foreign drifts:
    let dh_ir: Vec<T> = (0..n_ccy)
        .map(|c| model.ir[c].h(t) - model.ir[c].h(s))
        .collect();

    let ir_convexity_half = |ccy: usize| -> T {
        let hc_s = model.ir[ccy].h(s);
        let hc_t = model.ir[ccy].h(t);
        let zc_s = model.ir[ccy].zeta(s);
        let base = (hc_t - hc_s) * (hc_t + hc_s) * zc_s;
        let rem = integrate_piecewise_1d(s, t, knots, rate, |u| {
            let hc_u = model.ir[ccy].h(u);
            let ac_u = model.ir[ccy].alpha(u);
            (hc_t - hc_u) * (hc_t + hc_u) * ac_u * ac_u
        });
        (base + rem) * 0.5
    };
    let conv_ir: Vec<T> = (0..n_ccy).map(ir_convexity_half).collect();

    let gamma_ir_only = |ccy: usize, u: f64| -> T {
        if ccy == 0 {
            return T::zero();
        }
        let h0 = model.ir[0].h(u);
        let a0 = model.ir[0].alpha(u);
        let hi = model.ir[ccy].h(u);
        let ai = model.ir[ccy].alpha(u);
        let rho_0i = model.corr[model.ir_factor_idx(0)][model.ir_factor_idx(ccy)];
        -hi * ai * ai + rho_0i * h0 * a0 * ai
    };

    let p0_s = cpos(curves.ir_discount_factor(0, s), "domestic P_0(0, s)")?;
    let p0_t = cpos(curves.ir_discount_factor(0, t), "domestic P_0(0, t)")?;

    // 3. Build FX step kernels:
    let mut fx_kernels = Vec::with_capacity(model.fx.len());
    let mut fx_spot_state_indices = Vec::with_capacity(model.fx.len());
    for (j, fx_c) in model.fx.iter().enumerate() {
        let ccy = j + 1;
        fx_spot_state_indices.push(model.fx_spot_state_idx(j));
        let pi_s = cpos(curves.ir_discount_factor(ccy, s), "foreign P_i(0, s)")?;
        let pi_t = cpos(curves.ir_discount_factor(ccy, t), "foreign P_i(0, t)")?;
        let carry = ((p0_s / p0_t) * (pi_t / pi_s)).ln();
        let hi_t = model.ir[ccy].h(t);
        let f_z0 = model.ir_factor_idx(0);
        let f_zc = model.ir_factor_idx(ccy);
        let f_x = model.fx_spot_factor_idx(j);
        let rho_z0_x = model.corr[f_z0][f_x];
        let rho_zc_x = model.corr[f_zc][f_x];

        match fx_c {
            CamFxComponent::Bs(bs) => {
                let foreign_ir_drift = integrate_piecewise_1d(s, t, knots, rate, |u| {
                    gamma_ir_only(ccy, u) - rho_zc_x * model.ir[ccy].alpha(u) * bs.sigma(u)
                });
                let fx_var_half = (bs.variance(t) - bs.variance(s)) * 0.5;
                let cross_int = integrate_piecewise_1d(s, t, knots, rate, |u| {
                    let sx = bs.sigma(u);
                    let gamma_full = gamma_ir_only(ccy, u) - rho_zc_x * model.ir[ccy].alpha(u) * sx;
                    rho_z0_x * model.ir[0].h(u) * model.ir[0].alpha(u) * sx
                        - (hi_t - model.ir[ccy].h(u)) * gamma_full
                });
                fx_kernels.push(FxStepKernel::Bs {
                    gauss_fx_idx: gauss_fx_spot(j),
                    drift: carry - fx_var_half + conv_ir[0] - conv_ir[ccy] + cross_int,
                    foreign_ir_drift,
                });
            }
            CamFxComponent::Heston(h) => {
                let f_v = model.fx_var_factor_idx(j).unwrap();
                let rho_xv = model.corr[f_x][f_v];
                let rho_z0_v = model.corr[f_z0][f_v];
                let kappa = h.kappa();
                let k_dt = kappa * dt;
                let e_kdt = (-k_dt).exp();
                let one_m_e = -(-k_dt).exp_m1();
                let dec = decay_ratio(k_dt);
                let c_kappa = dec / decay_ratio(k_dt * 2.0);
                let eta_rms_sq = avg_piecewise_sq(h.knot_times(), h.vol_scales(), s, t);
                let eta_rms = smooth_sqrt_pos(eta_rms_sq);

                let (gir_dom_w0, gir_dom_w1) = integrate_trap_pair(s, t, knots, rate, |u| {
                    (-kappa * (t - u)).exp() * rho_z0_v * model.ir[0].h(u) * model.ir[0].alpha(u)
                });

                let foreign_ir_pure_drift =
                    integrate_piecewise_1d(s, t, knots, rate, |u| gamma_ir_only(ccy, u));
                let for_ir_int = integrate_piecewise_1d(s, t, knots, rate, |u| {
                    (hi_t - model.ir[ccy].h(u)) * gamma_ir_only(ccy, u)
                });

                let (zc_fx_w0, zc_fx_w1) = integrate_trap_pair(s, t, knots, rate, |u| {
                    -rho_zc_x * model.ir[ccy].alpha(u) * h.vol_scale(u)
                });
                let (spot_cross_w0, spot_cross_w1) = integrate_trap_pair(s, t, knots, rate, |u| {
                    let dom_term = rho_z0_x * model.ir[0].h(u) * model.ir[0].alpha(u);
                    let for_term = rho_zc_x * (hi_t - model.ir[ccy].h(u)) * model.ir[ccy].alpha(u);
                    (dom_term + for_term) * h.vol_scale(u)
                });

                fx_kernels.push(FxStepKernel::Heston {
                    var_state_idx: model.fx_var_state_idx(j).unwrap(),
                    gauss_spot_idx: gauss_fx_spot(j),
                    gauss_var_idx: gauss_fx_var(j).unwrap(),
                    cir: CirStepCoeffs {
                        kappa,
                        theta: h.theta(),
                        sigma_v: h.sigma_v(),
                        rho_spot_var: rho_xv,
                        e_kdt,
                        one_m_e,
                        dec_dt: dec * dt,
                        c_kappa,
                        eta_rms,
                        eta_rms_sq,
                        gir_dom_w0,
                        gir_dom_w1,
                    },
                    base_drift: carry + conv_ir[0] - conv_ir[ccy] - for_ir_int,
                    foreign_ir_pure_drift,
                    zc_fx_w0,
                    zc_fx_w1,
                    spot_cross_w0,
                    spot_cross_w1,
                });
            }
        }
    }

    // 4. Build Equity step kernels:
    let mut eq_kernels = Vec::with_capacity(model.eq.len());
    let mut eq_spot_state_indices = Vec::with_capacity(model.eq.len());
    for (k, eq_c) in model.eq.iter().enumerate() {
        let c = eq_c.currency_idx();
        eq_spot_state_indices.push(model.eq_spot_state_idx(k));
        let pc_s = cpos(curves.ir_discount_factor(c, s), "equity ccy P_c(0, s)")?;
        let pc_t = cpos(curves.ir_discount_factor(c, t), "equity ccy P_c(0, t)")?;
        let q_s = cpos(eq_c.dividend_discount(s), "equity Q(0, s)")?;
        let q_t = cpos(eq_c.dividend_discount(t), "equity Q(0, t)")?;
        let carry = ((q_t / q_s) * (pc_s / pc_t)).ln();
        let hc_t = model.ir[c].h(t);

        let f_z0 = model.ir_factor_idx(0);
        let f_zc = model.ir_factor_idx(c);
        let f_s = model.eq_spot_factor_idx(k);
        let rho_z0_s = model.corr[f_z0][f_s];

        let pure_for_ir_int = if c > 0 {
            integrate_piecewise_1d(s, t, knots, rate, |u| {
                (hc_t - model.ir[c].h(u)) * gamma_ir_only(c, u)
            })
        } else {
            T::zero()
        };

        match eq_c {
            CamEqComponent::Bs(bs) => {
                let eq_var_half = (bs.variance(t) - bs.variance(s)) * 0.5;
                let dom_cross = integrate_piecewise_1d(s, t, knots, rate, |u| {
                    rho_z0_s * model.ir[0].h(u) * model.ir[0].alpha(u) * bs.sigma(u)
                });
                let (for_bs_extra, for_heston_fx_w0, for_heston_fx_w1) = if c == 0 {
                    (T::zero(), T::zero(), T::zero())
                } else {
                    let fx_idx = c - 1;
                    let f_x = model.fx_spot_factor_idx(fx_idx);
                    let rho_zc_x = model.corr[f_zc][f_x];
                    let rho_x_s = model.corr[f_x][f_s];
                    match &model.fx[fx_idx] {
                        CamFxComponent::Bs(fx_bs) => {
                            let extra = integrate_piecewise_1d(s, t, knots, rate, |u| {
                                let sx = fx_bs.sigma(u);
                                -rho_x_s * sx * bs.sigma(u)
                                    - rho_zc_x
                                        * (hc_t - model.ir[c].h(u))
                                        * model.ir[c].alpha(u)
                                        * sx
                            });
                            (extra, T::zero(), T::zero())
                        }
                        CamFxComponent::Heston(fx_h) => {
                            let (w0, w1) = integrate_trap_pair(s, t, knots, rate, |u| {
                                let ef = fx_h.vol_scale(u);
                                (-rho_x_s * bs.sigma(u)
                                    - rho_zc_x * (hc_t - model.ir[c].h(u)) * model.ir[c].alpha(u))
                                    * ef
                            });
                            (T::zero(), w0, w1)
                        }
                    }
                };
                eq_kernels.push(EqStepKernel::Bs {
                    currency_idx: c,
                    gauss_eq_idx: gauss_eq_spot(k),
                    base_drift: carry - eq_var_half
                        + conv_ir[c]
                        + pure_for_ir_int
                        + dom_cross
                        + for_bs_extra,
                    for_heston_fx_w0,
                    for_heston_fx_w1,
                });
            }
            CamEqComponent::Heston(h) => {
                let f_v = model.eq_var_factor_idx(k).unwrap();
                let rho_sv = model.corr[f_s][f_v];
                let rho_z0_v = model.corr[f_z0][f_v];
                let kappa = h.kappa();
                let k_dt = kappa * dt;
                let e_kdt = (-k_dt).exp();
                let one_m_e = -(-k_dt).exp_m1();
                let dec = decay_ratio(k_dt);
                let c_kappa = dec / decay_ratio(k_dt * 2.0);
                let eta_rms_sq = avg_piecewise_sq(h.knot_times(), h.vol_scales(), s, t);
                let eta_rms = smooth_sqrt_pos(eta_rms_sq);

                let (mut gir_dom_w0, mut gir_dom_w1) =
                    integrate_trap_pair(s, t, knots, rate, |u| {
                        (-kappa * (t - u)).exp()
                            * rho_z0_v
                            * model.ir[0].h(u)
                            * model.ir[0].alpha(u)
                    });
                let (mut spot_lin_w0, mut spot_lin_w1) =
                    integrate_trap_pair(s, t, knots, rate, |u| {
                        rho_z0_s * model.ir[0].h(u) * model.ir[0].alpha(u) * h.vol_scale(u)
                    });

                let mut base_drift = carry + conv_ir[c] + pure_for_ir_int;
                let mut for_ir_fx_w0 = T::zero();
                let mut for_ir_fx_w1 = T::zero();
                let mut gir_fx_w0 = T::zero();
                let mut gir_fx_w1 = T::zero();
                let mut quanto_heston_coeff = T::zero();

                if c > 0 {
                    let fx_idx = c - 1;
                    let f_x = model.fx_spot_factor_idx(fx_idx);
                    let rho_zc_x = model.corr[f_zc][f_x];
                    let rho_x_s = model.corr[f_x][f_s];
                    let rho_x_v = model.corr[f_x][f_v];
                    match &model.fx[fx_idx] {
                        CamFxComponent::Bs(fx_bs) => {
                            // Deterministic FX vol folds directly into base_drift, gir_dom, and spot_lin:
                            base_drift -= integrate_piecewise_1d(s, t, knots, rate, |u| {
                                rho_zc_x
                                    * (hc_t - model.ir[c].h(u))
                                    * model.ir[c].alpha(u)
                                    * fx_bs.sigma(u)
                            });
                            let (gq0, gq1) = integrate_trap_pair(s, t, knots, rate, |u| {
                                -(-kappa * (t - u)).exp() * rho_x_v * fx_bs.sigma(u)
                            });
                            gir_dom_w0 += gq0;
                            gir_dom_w1 += gq1;
                            let (sq0, sq1) = integrate_trap_pair(s, t, knots, rate, |u| {
                                -rho_x_s * fx_bs.sigma(u) * h.vol_scale(u)
                            });
                            spot_lin_w0 += sq0;
                            spot_lin_w1 += sq1;
                        }
                        CamFxComponent::Heston(fx_h) => {
                            let (irw0, irw1) = integrate_trap_pair(s, t, knots, rate, |u| {
                                -rho_zc_x
                                    * (hc_t - model.ir[c].h(u))
                                    * model.ir[c].alpha(u)
                                    * fx_h.vol_scale(u)
                            });
                            for_ir_fx_w0 = irw0;
                            for_ir_fx_w1 = irw1;
                            let (gw0, gw1) = integrate_trap_pair(s, t, knots, rate, |u| {
                                -(-kappa * (t - u)).exp() * rho_x_v * fx_h.vol_scale(u)
                            });
                            gir_fx_w0 = gw0;
                            gir_fx_w1 = gw1;
                            let avg_eta_prod = integrate_piecewise_1d(s, t, knots, rate, |u| {
                                fx_h.vol_scale(u) * h.vol_scale(u)
                            }) / dt;
                            quanto_heston_coeff = -rho_x_s * avg_eta_prod;
                        }
                    }
                }

                eq_kernels.push(EqStepKernel::Heston {
                    currency_idx: c,
                    var_state_idx: model.eq_var_state_idx(k).unwrap(),
                    gauss_spot_idx: gauss_eq_spot(k),
                    gauss_var_idx: gauss_eq_var(k).unwrap(),
                    cir: CirStepCoeffs {
                        kappa,
                        theta: h.theta(),
                        sigma_v: h.sigma_v(),
                        rho_spot_var: rho_sv,
                        e_kdt,
                        one_m_e,
                        dec_dt: dec * dt,
                        c_kappa,
                        eta_rms,
                        eta_rms_sq,
                        gir_dom_w0,
                        gir_dom_w1,
                    },
                    base_drift,
                    spot_lin_w0,
                    spot_lin_w1,
                    for_ir_fx_w0,
                    for_ir_fx_w1,
                    gir_fx_w0,
                    gir_fx_w1,
                    quanto_heston_coeff,
                });
            }
        }
    }

    Ok(CrossAssetHestonStep {
        t_start: s,
        t_end: t,
        dt,
        state_dim,
        gauss_dim,
        active_rank,
        gauss_covariance: cov,
        gauss_diffusion_sqrt,
        num_currencies: n_ccy,
        dh_ir,
        fx_spot_state_indices,
        eq_spot_state_indices,
        fx_kernels,
        eq_kernels,
    })
}
