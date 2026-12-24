//! Analytical Grzelak–Oosterlee (2011, 2012) hybrid affine-Riccati pricing engines
//! (`AnalyticCcLgmFxHestonEngine`, `AnalyticCrossAssetLgmEqHestonEngine`) and state-conditional
//! implied smiles (`CamImpliedFxHestonSmile`, `CamImpliedEqHestonSmile`).

use super::{
    CamFxComponent, CamResult, CrossAssetHestonModel, EqHestonComponent, FxHestonComponent,
    bounded_quanto_lin_and_const, cfin, cir_mean_variance, cnneg, cpos, cwin, decay_ratio_exact,
    eval_go_sqrt_v_exact, grzelak_oosterlee_sqrt_v_params, passive_zero, req, smooth_quintic,
    smooth_sqrt_pos, sqrt_v_pair_covariance,
};
use crate::contour_and_certified_cos::{
    CertifiedCosConfig, CertifiedCosDiagnostics, ComplexUnitLogCharFunc,
    try_certified_cos_price_strip,
};
use crate::cross_asset_model::implied_ts_and_lgm_eq::{
    CamImpliedYieldCurve, CrossAssetLgmEqPayoffMode,
};
use crate::cross_asset_model::lgm1f::{IrLgm1fParametrization, merge_sorted_knots};
use crate::cross_asset_model::{
    CrossAssetCurveProvider, CrossAssetError, integrate_piecewise_1d, ir_rate_scale,
    validate_correlation_matrix,
};
use crate::ptd_heston_and_asian::{PtdHestonPiece, ptd_riccati_forcing_step};
use crate::{Complex, HestonParams, ModelsError};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::quadrature::gauss_legendre;
use ql_vol::{black76_undiscounted, implied_black_vol};

pub(super) const DEFAULT_SLABS: usize = 16;

/// Default certified COS configuration for hybrid cross-asset Heston engines
/// (tight $10^{-13}$ tolerances for $< 10^{-11}$ limiting-case parity and smooth `Dual2` FD).
pub fn default_cam_heston_cos_config() -> CertifiedCosConfig {
    CertifiedCosConfig {
        eps_trunc: 1e-13,
        eps_series: 1e-13,
        moment_order: 8,
        smoothness_order_s: 12,
        max_terms: 4096,
    }
}

/// Evaluates exact CIR mean variance and Grzelak–Oosterlee $\mathbb{E}[\sqrt{v_\tau}]$
/// for general (possibly measure-shifted, zero, or negative) mean reversion `kappa_base`
/// and unshifted constant drift `kappa_theta >= 0`.
fn cir_mean_and_go_sqrt_v_general<T: Real>(
    v_start: T,
    kappa_base: T,
    kappa_theta: T,
    sigma_v: T,
    unshifted_go: Option<((T, T, T), T)>,
    u_rel: f64,
) -> (T, T) {
    if u_rel <= 0.0 {
        let v0 = v_start.max_val(T::zero());
        return (v0, v0.sqrt());
    }
    let k_tau = kappa_base * u_rel;
    let e = (-k_tau).exp();
    let d_dt = decay_ratio_exact(k_tau) * u_rel;
    let v_bar = (v_start * e + kappa_theta * d_dt).max_val(T::zero());
    if let Some((abc, orig_theta)) = unshifted_go {
        let lam = eval_go_sqrt_v_exact(v_start, kappa_base, orig_theta, sigma_v, abc, u_rel);
        return (v_bar, lam);
    }
    if kappa_base.val() > 1e-8 {
        let theta_eff = kappa_theta / kappa_base;
        let abc = grzelak_oosterlee_sqrt_v_params(v_start, kappa_base, theta_eff, sigma_v);
        let lam = eval_go_sqrt_v_exact(v_start, kappa_base, theta_eff, sigma_v, abc, u_rel);
        return (v_bar, lam);
    }
    if v_bar.val() <= 1e-18 {
        return (v_bar, T::zero());
    }
    let var_tau = (sigma_v * sigma_v) * d_dt * (v_start * e + kappa_theta * (d_dt * 0.5));
    let lam = (v_bar / (T::one() + var_tau / (v_bar * v_bar * 4.0))).sqrt();
    (v_bar, lam)
}

// =============================================================================
// 1. Small-Sigma-Safe General Affine Riccati Step & Hybrid Characteristic Function
// =============================================================================

/// Exact $O(\sigma_v^2)$ perturbation Riccati step for
/// $D'(s) = -\tfrac{1}{2}\psi_{\mathrm{eff}} - (\kappa_{\mathrm{eff}} - j_1\sigma_v) D + \tfrac{1}{2}\sigma_v^2 D^2$,
/// $C'(s) = \kappa\theta D$, smooth ($C^\infty$) across both $\sigma_v = 0$ and $\kappa_{\mathrm{eff}} = 0$.
#[allow(clippy::too_many_arguments)]
fn general_small_sigma_riccati_step<T: Real>(
    kappa_eff: T,
    kappa_theta: T,
    sigma_v: T,
    j1: Complex<T>,
    psi_eff: Complex<T>,
    tau: T,
    d_prev: Complex<T>,
) -> (Complex<T>, Complex<T>) {
    let kt = kappa_eff * tau;
    let half = T::from_f64(0.5);
    let b0 = -psi_eff * half;
    let sig2 = sigma_v * sigma_v;

    if kt.val().abs() < 0.5 {
        const TERMS: usize = 25;
        let mut a = [Complex::zero(); TERMS];
        let mut c = [Complex::zero(); TERMS];
        let mut e = [Complex::zero(); TERMS];

        a[0] = d_prev;
        a[1] = (b0 - a[0] * kappa_eff) * tau;
        for n in 1..(TERMS - 1) {
            a[n + 1] = -a[n] * (kt / T::from_f64((n + 1) as f64));
        }

        for n in 0..(TERMS - 1) {
            let scale = tau / T::from_f64((n + 1) as f64);
            c[n + 1] = (j1 * a[n] - c[n] * kappa_eff) * scale;
            let mut sq = Complex::zero();
            for m in 0..=n {
                sq = sq + a[m] * a[n - m];
            }
            e[n + 1] = (j1 * c[n] + sq * half - e[n] * kappa_eff) * scale;
        }

        let mut d_new = Complex::zero();
        let mut integral = Complex::zero();
        for n in 0..TERMS {
            let coeff = a[n] + c[n] * sigma_v + e[n] * sig2;
            d_new = d_new + coeff;
            integral = integral + coeff / T::from_f64((n + 1) as f64);
        }
        return (d_new, integral * (kappa_theta * tau));
    }

    let k = kappa_eff;
    let inv_k = T::one() / k;
    let inv_k2 = inv_k * inv_k;
    let inv_k3 = inv_k2 * inv_k;
    let e_m = (-kt).exp();
    let e_m2 = e_m * e_m;
    let one_m_e = -(-kt).exp_m1();
    let int_e = one_m_e * inv_k;
    let int_se = (T::one() - (T::one() + kt) * e_m) * inv_k2;
    let int_s2e = (T::one() - (T::one() + kt + kt * kt * 0.5) * e_m) * (inv_k3 * 2.0);
    let int_e_m_e2 = (T::from_f64(0.5) - e_m + e_m2 * 0.5) * inv_k;

    let c0 = b0 * inv_k;
    let a0 = d_prev - c0;

    let d0_tau = c0 + a0 * e_m;
    let int_d0 = c0 * tau + a0 * int_e;

    let d1_tau = j1 * (c0 * int_e + a0 * (tau * e_m));
    let int_d1 = j1 * (c0 * (tau - int_e) * inv_k + a0 * int_se);

    let j1_sq = j1 * j1;
    let p0 = j1_sq * c0 * inv_k + c0 * c0 * half;
    let p1 = -j1_sq * c0 * inv_k + c0 * a0;
    let p2 = j1_sq * a0;
    let p3 = a0 * a0 * half;

    let d2_tau =
        p0 * int_e + p1 * (tau * e_m) + p2 * (tau * tau * e_m * 0.5) + p3 * ((e_m - e_m2) * inv_k);
    let int_d2 = p0 * ((tau - int_e) * inv_k)
        + p1 * int_se
        + p2 * (int_s2e * 0.5)
        + p3 * (int_e_m_e2 * inv_k);

    let d_new = d0_tau + d1_tau * sigma_v + d2_tau * sig2;
    let c_inc = (int_d0 + int_d1 * sigma_v + int_d2 * sig2) * kappa_theta;
    (d_new, c_inc)
}

/// Single piecewise-constant Riccati slab for one stochastic variance factor over duration `dt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct HybridRiccatiSlab<T: Real> {
    pub(super) dt: f64,
    /// Effective mean reversion $\kappa_{\mathrm{eff}}(u) = \kappa + \sigma_v \mu_v(u)\bar{\Lambda}(u)/\bar{v}(u)$.
    pub(super) kappa_eff: T,
    /// Unshifted constant variance drift $\kappa \theta \ge 0$.
    pub(super) kappa_theta: T,
    /// Effective squared volatility scale $\eta_{\mathrm{eff}}(u)^2 \ge 0$.
    pub(super) eta_eff_sq: T,
    /// Effective spot-variance coupling $\rho_{\mathrm{eff}}(u)\,\eta_{\mathrm{eff}}(u)$ with $|\rho_{\mathrm{eff}}| \le 1$.
    pub(super) rho_eta_eff: T,
    /// Optional quanto linear tangent coefficient $q_{\mathrm{lin}}(u) = \eta_k(u) \bar{q}_{s_k}(u) / \bar{\Lambda}_k(u)$
    /// entering $\psi_{\mathrm{eff}} = \eta_{\mathrm{eff}}^2 (z^2 + i z) + i z \, q_{\mathrm{lin}}$ (`Quanto` mode).
    pub(super) quanto_lin: T,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct HybridSvFactor<T: Real> {
    pub(super) v_start: T,
    pub(super) kappa: T,
    pub(super) theta: T,
    pub(super) sigma_v: T,
    /// Effective time-averaged parameters for certified COS Markov cumulant bounds.
    pub(super) cumulant_heston: HestonParams<T>,
    /// Fast exact single-slab pure Heston flag (when `slabs.len() == 1` and `quanto_lin == 0`).
    pub(super) pure_single_heston: Option<HestonParams<T>>,
    pub(super) slabs: Vec<HybridRiccatiSlab<T>>,
}

impl<T: Real> HybridSvFactor<T> {
    fn ln_cf(&self, z: Complex<T>, expiry: T, time_scale: Option<T>) -> Complex<T> {
        if let Some(ref h) = self.pure_single_heston {
            return h.ln_char_func_unit_forward(z, expiry);
        }
        let i = Complex::i();
        let psi_base = z * z + i * z;
        let iz = i * z;
        let sig_abs = self.sigma_v.val().abs();
        let z_norm = z.re.val().hypot(z.im.val());

        let mut d: Complex<T> = Complex::zero();
        let mut c: Complex<T> = Complex::zero();
        for slab in self.slabs.iter().rev() {
            let tau_t = match time_scale {
                Some(s) => s * slab.dt,
                None => T::from_f64(slab.dt),
            };
            let psi_eff = psi_base * slab.eta_eff_sq + iz * slab.quanto_lin;
            let d_norm = d.re.val().hypot(d.im.val());
            let (d_new, c_inc) = if sig_abs == 0.0
                || (sig_abs < 1e-11 && sig_abs * (z_norm + d_norm.sqrt()) <= 1e-2)
                || (!self.sigma_v.has_nonzero_derivative_lanes()
                    && sig_abs <= 1e-6
                    && sig_abs * (z_norm + d_norm.sqrt()) <= 1e-2)
            {
                general_small_sigma_riccati_step(
                    slab.kappa_eff,
                    slab.kappa_theta,
                    self.sigma_v,
                    iz * slab.rho_eta_eff,
                    psi_eff,
                    tau_t,
                    d,
                )
            } else {
                // ptd_riccati_forcing_step uses piece.kappa * piece.theta as the constant drift
                // multiplying int D; pass kappa = 1.0, theta = slab.kappa_theta to avoid any
                // division by slab.kappa_eff (preserving smoothness at kappa_eff == 0).
                let xi =
                    Complex::from_real(slab.kappa_eff) - iz * (slab.rho_eta_eff * self.sigma_v);
                let piece = PtdHestonPiece {
                    kappa: T::one(),
                    theta: slab.kappa_theta,
                    sigma_v: self.sigma_v,
                    rho: T::zero(),
                };
                ptd_riccati_forcing_step(&piece, tau_t, psi_eff, xi, d)
            };
            d = d_new;
            c = c + c_inc;
        }
        d * self.v_start + c
    }
}

/// Branch-cut-free unit-forward Grzelak–Oosterlee hybrid affine-Riccati characteristic function
/// $\Phi(z) = \mathbb{E}[\exp(i z \ln(F_T / F_{\mathrm{eff}}))]$ implementing
/// [`ComplexUnitLogCharFunc`], satisfying $\Phi(0) = \Phi(-i) = 1$ identically.
#[derive(Clone, Debug, PartialEq)]
pub struct CamHybridHestonCharFunc<T: Real = f64> {
    pub(super) tau: f64,
    pub(super) factors: Vec<HybridSvFactor<T>>,
    pub(super) gauss_var_addon: T,
    /// Log martingale shift $\ln\widetilde{\Phi}(-i)$ subtracted as $-i z \cdot \mathrm{quanto\_log\_shift}$
    /// in `Quanto` mode so $\Phi(0) = \Phi(-i) = 1$ holds identically.
    pub(super) quanto_log_shift: T,
    /// Passive Gaussian total variance when every SV factor has `passive_zero(sigma_v)`.
    pub(super) passive_gaussian_var: Option<T>,
}

impl<T: Real> CamHybridHestonCharFunc<T> {
    #[inline]
    pub fn tau(&self) -> f64 {
        self.tau
    }

    #[inline]
    pub fn gauss_var_addon(&self) -> T {
        self.gauss_var_addon
    }

    #[inline]
    fn expiry_scale(&self, expiry: T) -> Option<T> {
        if self.tau > 0.0
            && ((expiry.val() - self.tau).abs() > 1e-14 || expiry.has_nonzero_derivative_lanes())
        {
            Some(expiry / T::from_f64(self.tau))
        } else {
            None
        }
    }

    /// Raw unnormalized log-CF $\ln \widetilde{\Phi}(z)$ prior to quanto forward centering.
    pub(super) fn ln_cf_raw(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        let scale = self.expiry_scale(expiry);
        let i = Complex::i();
        let psi = z * z + i * z;
        let gvar = match scale {
            Some(s) => self.gauss_var_addon * s,
            None => self.gauss_var_addon,
        };
        let mut acc = -psi * (gvar * 0.5);
        for f in &self.factors {
            acc = acc + f.ln_cf(z, expiry, scale);
        }
        acc
    }

    /// Evaluates the exact primal log-CF at complex frequency `z` for `expiry = self.tau`.
    pub fn eval_ln_char_func(&self, z: Complex<T>) -> Complex<T> {
        self.ln_char_func_unit_forward(z, T::from_f64(self.tau))
    }

    /// Evaluates the unit-forward characteristic function $\Phi(z)$ at `expiry = self.tau`.
    pub fn eval_char_func(&self, z: Complex<T>) -> Complex<T> {
        self.eval_ln_char_func(z).exp()
    }
}

impl<T: Real> ComplexUnitLogCharFunc<T> for CamHybridHestonCharFunc<T> {
    fn has_valid_parameters(&self) -> bool {
        self.tau.is_finite()
            && self.tau >= 0.0
            && self.gauss_var_addon.all_lanes_finite()
            && self.gauss_var_addon.val() >= -1e-14
            && self.quanto_log_shift.all_lanes_finite()
    }

    fn gaussian_total_variance(&self, expiry: T) -> Option<T> {
        self.passive_gaussian_var
            .map(|v| match self.expiry_scale(expiry) {
                Some(s) => v * s,
                None => v,
            })
    }

    fn ln_char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        if expiry.val() <= 0.0 {
            return Complex::zero();
        }
        let raw = self.ln_cf_raw(z, expiry);
        if passive_zero(self.quanto_log_shift) {
            raw
        } else if self.expiry_scale(expiry).is_some() {
            let q_shift = self
                .ln_cf_raw(Complex::new(T::zero(), -T::one()), expiry)
                .re;
            raw - Complex::i() * z * q_shift
        } else {
            raw - Complex::i() * z * self.quanto_log_shift
        }
    }

    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8] {
        let mut c = [T::zero(); 8];
        for f in &self.factors {
            let fc = f.cumulant_heston.log_return_cumulants_8(expiry);
            for k in 0..8 {
                c[k] += fc[k];
            }
        }
        c[0] -= self.gauss_var_addon * 0.5;
        c[1] += self.gauss_var_addon;
        c
    }

    fn control_variate_variance(&self, expiry: T) -> T {
        let tau = expiry.max_val(T::from_f64(1e-12));
        let mut tot = self.gauss_var_addon;
        for f in &self.factors {
            tot += f.cumulant_heston.average_variance(tau) * tau;
        }
        (tot / tau).max_val(T::from_f64(1e-8))
    }
}

/// Prices a strip of European options using [`try_certified_cos_price_strip`] with smooth
/// passive-Gaussian exact Black76 shortcut and automatic Lewis control-variate fallback if
/// an extreme parameter point exceeds `cos_config.max_terms`.
#[allow(clippy::too_many_arguments)]
pub(super) fn price_strip_from_hybrid_cf<T: Real>(
    cf: &CamHybridHestonCharFunc<T>,
    eff_fwd: T,
    df: T,
    strikes: &[T],
    is_call: bool,
    cos_config: &CertifiedCosConfig,
    strict_certified: bool,
) -> CamResult<(Vec<T>, Option<CertifiedCosDiagnostics>)> {
    if strikes.is_empty() {
        return Ok((Vec::new(), None));
    }
    let tau = cf.tau();
    if tau <= 0.0 {
        let out = strikes
            .iter()
            .map(|&k| {
                let gap = if is_call { eff_fwd - k } else { k - eff_fwd };
                df * gap.max_val(T::zero())
            })
            .collect();
        return Ok((out, None));
    }

    // Exact passive-Gaussian shortcut: matches AnalyticCcLgmFxOptionEngine and
    // AnalyticCrossAssetLgmEqEngine to < 1e-14 while preserving active sigma_v = 0 AD lanes.
    if let Some(tot_var) = cf.passive_gaussian_var {
        let tau_t = T::from_f64(tau);
        let vol = if tot_var.val() > 0.0 {
            (tot_var / tau_t).sqrt()
        } else {
            T::zero()
        };
        let mut out = Vec::with_capacity(strikes.len());
        for &k in strikes {
            let p = df * black76_undiscounted(eff_fwd, k, vol, tau_t, is_call);
            out.push(cfin(p, "passive-Gaussian hybrid option price")?);
        }
        return Ok((out, None));
    }

    // Scale certified tolerances by 1 / df_0 because try_certified_cos_price_strip runs undiscounted.
    let df_scale = df.val().max(1e-12);
    let scaled_cfg = CertifiedCosConfig {
        eps_trunc: cos_config.eps_trunc / df_scale,
        eps_series: cos_config.eps_series / df_scale,
        ..*cos_config
    };

    let tau_t = T::from_f64(tau);
    match try_certified_cos_price_strip(
        cf,
        eff_fwd,
        strikes,
        T::zero(),
        T::zero(),
        tau_t,
        is_call,
        &scaled_cfg,
    ) {
        Ok((undisc, diag)) => {
            let mut out = Vec::with_capacity(undisc.len());
            for p in undisc {
                out.push(cfin(df * p, "certified COS hybrid option price")?);
            }
            Ok((out, Some(diag)))
        }
        Err(ModelsError::CertifiedBoundExceeded { .. }) if !strict_certified => {
            // Smooth Lewis / Andersen–Piterbarg control-variate quadrature fallback.
            let prices = price_strip_lewis_cv(cf, eff_fwd, df, strikes, is_call)?;
            Ok((prices, None))
        }
        Err(_) => Err(CrossAssetError::NonFiniteInput(
            "certified COS hybrid pricing failed or exceeded max_terms",
        )),
    }
}

/// Andersen–Piterbarg / Lewis control-variate Gauss–Legendre strip pricer along `z = u - i/2`.
fn price_strip_lewis_cv<T: Real>(
    cf: &CamHybridHestonCharFunc<T>,
    eff_fwd: T,
    df: T,
    strikes: &[T],
    is_call: bool,
) -> CamResult<Vec<T>> {
    let tau = cf.tau();
    let tau_t = T::from_f64(tau);
    let mean_var = (cf.control_variate_variance(tau_t) * tau_t).max_val(T::from_f64(1e-12));
    let bs_vol = (mean_var / tau_t).sqrt();
    let rule = gauss_legendre(144);
    let scale = 12.0 / mean_var.val().sqrt().max(0.05);

    // Precompute frequency evaluations shared across all strikes.
    let mut nodes_eval = Vec::with_capacity(rule.nodes().len());
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
        let one_minus = 1.0 - node;
        if one_minus <= 1e-15 {
            continue;
        }
        let u_val = scale * (1.0 + node) / one_minus;
        let jac = 2.0 * scale / (one_minus * one_minus);
        let u = T::from_f64(u_val);
        let z = Complex::new(u, T::from_f64(-0.5));
        let u2_qtr = u_val * u_val + 0.25;
        let phi_bs = (-mean_var * (0.5 * u2_qtr)).exp();
        let phi_hyb = cf.eval_char_func(z);
        let diff = Complex::from_real(phi_bs) - phi_hyb;
        let coeff = diff * T::from_f64(weight * jac / u2_qtr);
        nodes_eval.push((u, coeff));
    }

    let mut out = Vec::with_capacity(strikes.len());
    for &k in strikes {
        let bs_call = df * black76_undiscounted(eff_fwd, k, bs_vol, tau_t, true);
        let log_fk = (eff_fwd / k).ln();
        let mut integral = T::zero();
        for &(u, coeff) in &nodes_eval {
            let phase = Complex::new(T::zero(), u * log_fk).exp();
            integral += (phase * coeff).re;
        }
        let call = bs_call + (eff_fwd * k).sqrt() * df * (integral * std::f64::consts::FRAC_1_PI);
        let price = if is_call {
            call
        } else {
            call - df * (eff_fwd - k)
        };
        out.push(cfin(price, "Lewis CV hybrid option price")?);
    }
    Ok(out)
}

/// Builds subdivision panels on `[t0, expiry]` respecting `knots` with target panel count `n_target`.
pub(super) fn build_slab_panels(
    t0: f64,
    expiry: f64,
    knots: &[f64],
    n_target: usize,
) -> Vec<(f64, f64)> {
    if expiry <= t0 {
        return Vec::new();
    }
    let mut bounds = Vec::with_capacity(knots.len() + 2);
    bounds.push(t0);
    for &k in knots {
        if k > t0 + 1e-13 && k < expiry - 1e-13 && k - *bounds.last().unwrap() > 1e-13 {
            bounds.push(k);
        }
    }
    bounds.push(expiry);

    let total_dt = expiry - t0;
    let target_step = total_dt / (n_target.max(1) as f64);
    let mut panels = Vec::with_capacity(n_target + bounds.len());
    for pair in bounds.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let span = b - a;
        if span <= 1e-15 {
            continue;
        }
        let n_sub = ((span / target_step).ceil() as usize).clamp(1, 32);
        let h = span / (n_sub as f64);
        for s in 0..n_sub {
            let sa = a + (s as f64) * h;
            let sb = if s + 1 == n_sub { b } else { sa + h };
            panels.push((sa, sb));
        }
    }
    panels
}

/// Builds a single-SV hybrid characteristic function over `[t0, expiry]` from panel callbacks
/// providing `(eta(u), v_g(u), b_gx(u), b_gv(u), mu_v(u), q_s(u))` where:
/// - `eta(u)`: SV volatility scale $\eta(u) \ge 0$,
/// - `v_g(u)`: Gaussian variance density $\langle dM_{\mathrm{G}}, dM_{\mathrm{G}}\rangle/dt \ge 0$,
/// - `b_gx(u)`: Gaussian–spot covariance density $\langle dM_{\mathrm{G}}, dW_y\rangle/dt$,
/// - `b_gv(u)`: Gaussian–variance covariance density $\langle dM_{\mathrm{G}}, dW_v\rangle/dt$,
/// - `mu_v(u)`: variance $\mathbb{Q}^T$ Girsanov drift factor entering $-\sigma_v\mu_v(u)\sqrt{v}$,
/// - `q_s(u)`: optional `Quanto` drift factor entering $-\eta(u) q_s(u)\sqrt{v}$ (zero for FX/Native/Composite).
#[allow(clippy::too_many_arguments)]
fn build_single_sv_hybrid_cf<T: Real>(
    t0: f64,
    expiry: f64,
    v_start: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    rho_yv: T,
    knots: &[f64],
    rate: f64,
    is_pure_constant_heston: bool,
    has_quanto_drift: bool,
    mut eval_at: impl FnMut(f64) -> (T, T, T, T, T, T),
) -> CamResult<(CamHybridHestonCharFunc<T>, T)> {
    let tau = expiry - t0;
    if tau <= 0.0 {
        return Ok((
            CamHybridHestonCharFunc {
                tau: 0.0,
                factors: Vec::new(),
                gauss_var_addon: T::zero(),
                quanto_log_shift: T::zero(),
                passive_gaussian_var: Some(T::zero()),
            },
            T::zero(),
        ));
    }

    if is_pure_constant_heston && !has_quanto_drift {
        let hp = HestonParams {
            v0: v_start,
            kappa,
            theta,
            sigma_v,
            rho: rho_yv,
        };
        let passive_gaussian_var = if passive_zero(sigma_v) {
            let tau_t = T::from_f64(tau);
            Some((hp.average_variance(tau_t) * tau_t).max_val(T::zero()))
        } else {
            None
        };
        let factor = HybridSvFactor {
            v_start,
            kappa,
            theta,
            sigma_v,
            cumulant_heston: hp,
            pure_single_heston: Some(hp),
            slabs: Vec::new(),
        };
        return Ok((
            CamHybridHestonCharFunc {
                tau,
                factors: vec![factor],
                gauss_var_addon: T::zero(),
                quanto_log_shift: T::zero(),
                passive_gaussian_var,
            },
            T::zero(),
        ));
    }

    let go_abc = grzelak_oosterlee_sqrt_v_params(v_start, kappa, theta, sigma_v);
    let panels = build_slab_panels(t0, expiry, knots, DEFAULT_SLABS);
    let mut slabs = Vec::with_capacity(panels.len());
    let mut total_gauss_var = T::zero();
    let mut total_eta_eff_sq_dt = T::zero();
    let mut total_rho_eta_dt = T::zero();
    let mut total_passive_var = T::zero();
    let mut quanto_const_integral = T::zero();

    // 4-point Gauss-Legendre on each sub-panel for < 1e-15 accuracy in slab averages:
    const GL4_X: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_26,
        0.339_981_043_584_856_26,
        0.861_136_311_594_052_6,
    ];
    const GL4_W_HALF: [f64; 4] = [
        0.173_927_422_568_726_93,
        0.326_072_577_431_273_07,
        0.326_072_577_431_273_07,
        0.173_927_422_568_726_93,
    ];

    for (a, b) in panels {
        let dt = b - a;
        let mid = 0.5 * (a + b);
        let half = 0.5 * dt;

        // Average all instantaneous densities across the sub-panel via 4-point GL:
        let (
            mut eta_sq_avg,
            mut eta_avg,
            mut vg_avg,
            mut bgx_avg,
            mut bgv_avg,
            mut muv_avg,
            mut qs_avg,
        ) = (
            T::zero(),
            T::zero(),
            T::zero(),
            T::zero(),
            T::zero(),
            T::zero(),
            T::zero(),
        );
        for (&qx, &qw) in GL4_X.iter().zip(&GL4_W_HALF) {
            let u = mid + half * qx;
            let (eta, vg, bgx, bgv, muv, qs) = eval_at(u);
            eta_sq_avg += eta * eta * qw;
            eta_avg += eta * qw;
            vg_avg += vg * qw;
            bgx_avg += bgx * qw;
            bgv_avg += bgv * qw;
            muv_avg += muv * qw;
            qs_avg += qs * qw;
        }

        let u_rel = mid - t0;
        let v_bar_0 = cir_mean_variance(v_start, kappa, theta, u_rel);
        let lam_0 = eval_go_sqrt_v_exact(v_start, kappa, theta, sigma_v, go_abc, u_rel);

        // Apply Q^T variance Girsanov drift correction consistently to both v_bar and lam:
        let (v_bar, lam) = if (muv_avg.val() != 0.0 || muv_avg.has_nonzero_derivative_lanes())
            && (sigma_v.val() != 0.0 || sigma_v.has_nonzero_derivative_lanes())
            && u_rel > 0.0
        {
            let shift_v = -sigma_v * muv_avg * lam_0 * (decay_ratio_exact(kappa * u_rel) * u_rel);
            let vb_raw = v_bar_0 + shift_v;
            let vb = if vb_raw.val() > 1e-18 {
                vb_raw
            } else {
                v_bar_0
            };
            let lam2_raw = lam_0 * lam_0 + shift_v;
            let lm = if lam2_raw.val() > 1e-18 {
                lam2_raw.sqrt()
            } else {
                lam_0
            };
            (vb, lm)
        } else {
            (v_bar_0, lam_0)
        };

        let s_sv = eta_sq_avg * v_bar;
        let v_hyb = vg_avg + eta_avg * bgx_avg * lam * 2.0;
        let v_tot = (s_sv + v_hyb).max_val(T::zero());

        total_passive_var += (s_sv + v_hyb) * dt;

        // First-order Tangent Grzelak-Oosterlee split: linearizing sqrt(v) ~ 0.5*lam + 0.5*(lam/v_bar)*v
        // yields eta_tan^2 * v_bar + v_tan == v_tot identically and matches d(sigma_tot^2)/dv at v = v_bar.
        // Disjoint C^2 quintic blends enforce eta_eff_sq >= 0 and v_gauss >= 0 while conserving v_tot.
        let (eta_eff_sq, v_gauss) = if v_bar.val() <= 1e-16 || v_tot.val() <= 1e-16 {
            (eta_sq_avg, v_hyb.max_val(T::zero()))
        } else {
            let s_tan = eta_sq_avg * v_bar + eta_avg * bgx_avg * lam;
            let v_tan = vg_avg + eta_avg * bgx_avg * lam;
            let eps_s = 0.05 * v_tot.val();
            let w_v = smooth_quintic(-v_tan, -eps_s, 0.0);
            let w_e = smooth_quintic(-s_tan, -eps_s, 0.0);
            let s_eff = s_tan * (T::one() - w_v - w_e) + v_tot * w_v;
            let v_g = v_tan * (T::one() - w_v - w_e) + v_tot * w_e;
            ((s_eff / v_bar).max_val(T::zero()), v_g.max_val(T::zero()))
        };

        // Exact instantaneous spot-variance covariance matching d<ln F, v>/dt = sigma_v * rho_eta_eff * v_bar,
        // bounded strictly by |rho_eta_eff| <= 0.999 * sqrt(eta_eff_sq) for Riccati admissibility:
        let eta_eff = smooth_sqrt_pos(eta_eff_sq);
        let rho_eta_eff = if v_bar.val() > 1e-18 && eta_eff.val() > 1e-14 {
            let raw = rho_yv * eta_avg + bgv_avg * (lam / v_bar);
            let cap = eta_eff * 0.999;
            raw.max_val(-cap).min_val(cap)
        } else {
            rho_yv * eta_eff
        };

        let kappa_eff = if v_bar.val() > 1e-16 {
            kappa + sigma_v * muv_avg * (lam / v_bar)
        } else {
            kappa
        };

        // Optional Quanto tangent expansion sqrt(v) ~ 0.5 * lam + v / (2 * lam), smoothly
        // lower-bounded so sigma_v^2 * quanto_lin >= -0.5 * (kappa_eff - rho_eta_eff * sigma_v)^2
        // (preventing finite-time Riccati poles at z = -i) with exact mean drift conservation:
        let quanto_lin = if has_quanto_drift {
            let (q_lin, c0_rate) =
                bounded_quanto_lin_and_const(eta_avg, qs_avg, lam, kappa_eff, rho_eta_eff, sigma_v);
            quanto_const_integral += c0_rate * dt;
            q_lin
        } else {
            T::zero()
        };

        total_gauss_var += v_gauss * dt;
        total_eta_eff_sq_dt += eta_eff_sq * dt;
        total_rho_eta_dt += rho_eta_eff * dt;

        slabs.push(HybridRiccatiSlab {
            dt,
            kappa_eff,
            kappa_theta: kappa * theta,
            eta_eff_sq,
            rho_eta_eff,
            quanto_lin,
        });
    }

    // Exact passive-Gaussian total variance matched to the exact slab Riccati limit as sigma_v -> 0+:
    // For constant v0 == theta this equals the exact 16-pt GL integral to < 1e-14, and for v0 != theta
    // using the exact Riccati integral of eta_eff_sq * v_det(u) + total_gauss_var eliminates any jump
    // at sigma_v = 0 so Dual/Dual2 central FD matches machine-accurately.
    let passive_gaussian_var = if passive_zero(sigma_v) {
        let mut tot = total_gauss_var;
        let mut v_cur = v_start;
        for slab in &slabs {
            let k_dt = kappa * slab.dt;
            let v_int = theta * slab.dt + (v_cur - theta) * (decay_ratio_exact(k_dt) * slab.dt);
            tot += slab.eta_eff_sq * v_int;
            v_cur = cir_mean_variance(v_cur, kappa, theta, slab.dt);
        }
        let _ = (rate, total_passive_var);
        Some(tot.max_val(T::zero()))
    } else {
        let _ = total_passive_var;
        None
    };

    // Build effective HestonParams for certified COS cumulant estimation:
    let avg_eta2 = (total_eta_eff_sq_dt / tau).max_val(T::zero());
    let avg_eta = smooth_sqrt_pos(avg_eta2);
    let avg_rho = if avg_eta.val() > 1e-12 {
        (total_rho_eta_dt / (avg_eta * tau))
            .max_val(T::from_f64(-0.999))
            .min_val(T::from_f64(0.999))
    } else {
        rho_yv
    };
    let cumulant_heston = HestonParams {
        v0: v_start * avg_eta2,
        kappa,
        theta: theta * avg_eta2,
        sigma_v: sigma_v * avg_eta,
        rho: avg_rho,
    };

    let factor = HybridSvFactor {
        v_start,
        kappa,
        theta,
        sigma_v,
        cumulant_heston,
        pure_single_heston: None,
        slabs,
    };

    let mut cf = CamHybridHestonCharFunc {
        tau,
        factors: vec![factor],
        gauss_var_addon: total_gauss_var.max_val(T::zero()),
        quanto_log_shift: T::zero(),
        passive_gaussian_var,
    };

    // In Quanto mode, normalize by exact ln(Phi_raw(-i)) so Phi(0) == Phi(-i) == 1 identically,
    // and return the total quanto log-forward adjustment.
    let quanto_log_total = if has_quanto_drift {
        let ln_neg_i = cf.ln_cf_raw(Complex::new(T::zero(), -T::one()), T::from_f64(tau));
        cf.quanto_log_shift = ln_neg_i.re;
        ln_neg_i.re - quanto_const_integral
    } else {
        T::zero()
    };

    Ok((cf, quanto_log_total))
}

// =============================================================================
// 2. Analytic Cross-Currency LGM FX Heston Engine (`AnalyticCcLgmFxHestonEngine`)
// =============================================================================

/// Analytical Grzelak–Oosterlee hybrid European FX option engine under coupled domestic `LGM1F`,
/// foreign `LGM1F`, and Heston stochastic FX volatility (`FxHestonComponent`).
///
/// Reduces to `< 1e-11` vs [`CosHestonEngine`](crate::CosHestonEngine) as $\alpha_0, \alpha_c \to 0$
/// and to `< 1e-11` vs [`AnalyticCcLgmFxOptionEngine`](crate::cross_asset_model::AnalyticCcLgmFxOptionEngine)
/// as $\sigma_v \to 0$ with $v_0 = \theta = \sigma^2$.
#[derive(Clone, Copy, Debug)]
pub struct AnalyticCcLgmFxHestonEngine<'a, T: Real = f64> {
    pub ir_dom: &'a IrLgm1fParametrization<T>,
    pub ir_for: &'a IrLgm1fParametrization<T>,
    pub fx: &'a FxHestonComponent<T>,
    pub rho_dom_for: T,
    pub rho_dom_fx: T,
    pub rho_for_fx: T,
    pub rho_fx_var: T,
    pub rho_dom_var: T,
    pub rho_for_var: T,
    pub cos_config: CertifiedCosConfig,
}

impl<'a, T: Real> AnalyticCcLgmFxHestonEngine<'a, T> {
    /// Constructs a validated coupled domestic-LGM / foreign-LGM / FX-Heston option engine
    /// checking PSD correlation over `(z_0, z_c, x_j, v_fx_j)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        ir_dom: &'a IrLgm1fParametrization<T>,
        ir_for: &'a IrLgm1fParametrization<T>,
        fx: &'a FxHestonComponent<T>,
        rho_dom_for: T,
        rho_dom_fx: T,
        rho_for_fx: T,
        rho_fx_var: T,
        rho_dom_var: T,
        rho_for_var: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            let o = T::one();
            let corr4 = vec![
                vec![o, rho_dom_for, rho_dom_fx, rho_dom_var],
                vec![rho_dom_for, o, rho_for_fx, rho_for_var],
                vec![rho_dom_fx, rho_for_fx, o, rho_fx_var],
                vec![rho_dom_var, rho_for_var, rho_fx_var, o],
            ];
            validate_correlation_matrix(&corr4, 4)?;
            Ok(Self {
                ir_dom,
                ir_for,
                fx,
                rho_dom_for,
                rho_dom_fx,
                rho_for_fx,
                rho_fx_var,
                rho_dom_var,
                rho_for_var,
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    /// Extracts the coupled FX-Heston engine for foreign FX index `fx_idx` from a [`CrossAssetHestonModel`].
    pub fn from_model(model: &'a CrossAssetHestonModel<T>, fx_idx: usize) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                fx_idx < model.fx.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: fx_idx,
                    count: model.fx.len(),
                },
            )?;
            let fx =
                model.fx[fx_idx]
                    .as_heston()
                    .ok_or(CrossAssetError::ComponentCountMismatch(
                        "AnalyticCcLgmFxHestonEngine requires fx[fx_idx] to be FxHestonComponent",
                    ))?;
            let ccy = fx_idx + 1;
            let f0 = model.ir_factor_idx(0);
            let fc = model.ir_factor_idx(ccy);
            let fx_f = model.fx_spot_factor_idx(fx_idx);
            let fv_f = model.fx_var_factor_idx(fx_idx).unwrap();
            Ok(Self {
                ir_dom: &model.ir[0],
                ir_for: &model.ir[ccy],
                fx,
                rho_dom_for: model.corr[f0][fc],
                rho_dom_fx: model.corr[f0][fx_f],
                rho_for_fx: model.corr[fc][fx_f],
                rho_fx_var: model.corr[fx_f][fv_f],
                rho_dom_var: model.corr[f0][fv_f],
                rho_for_var: model.corr[fc][fv_f],
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    pub(super) fn from_validated_model(
        model: &'a CrossAssetHestonModel<T>,
        fx_idx: usize,
        cos_config: CertifiedCosConfig,
    ) -> Self {
        let fx = model.fx[fx_idx]
            .as_heston()
            .expect("validated FxHestonComponent");
        let ccy = fx_idx + 1;
        let f0 = model.ir_factor_idx(0);
        let fc = model.ir_factor_idx(ccy);
        let fx_f = model.fx_spot_factor_idx(fx_idx);
        let fv_f = model.fx_var_factor_idx(fx_idx).unwrap();
        Self {
            ir_dom: &model.ir[0],
            ir_for: &model.ir[ccy],
            fx,
            rho_dom_for: model.corr[f0][fc],
            rho_dom_fx: model.corr[f0][fx_f],
            rho_for_fx: model.corr[fc][fx_f],
            rho_fx_var: model.corr[fx_f][fv_f],
            rho_dom_var: model.corr[f0][fv_f],
            rho_for_var: model.corr[fc][fv_f],
            cos_config,
        }
    }

    pub fn with_cos_config(mut self, cos_config: CertifiedCosConfig) -> Self {
        self.cos_config = cos_config;
        self
    }

    /// Builds the conditional unit-forward Grzelak–Oosterlee hybrid characteristic function
    /// over `[t0, expiry]` starting from conditional FX variance `v_t0 >= 0`.
    pub fn hybrid_char_func(
        &self,
        t0: f64,
        expiry: f64,
        v_t0: T,
    ) -> CamResult<CamHybridHestonCharFunc<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, expiry, false, "FX Heston requires 0 <= t0 <= expiry")?;
            cnneg(v_t0, "conditional FX variance v_t0 >= 0")?;

            let ir_zero = passive_zero(self.ir_dom.zeta(expiry) - self.ir_dom.zeta(t0))
                && passive_zero(self.ir_for.zeta(expiry) - self.ir_for.zeta(t0));
            let is_pure = ir_zero && self.fx.has_unit_vol_scale();

            let knots = merge_sorted_knots(
                &merge_sorted_knots(self.ir_dom.knot_times(), self.ir_for.knot_times()),
                self.fx.knot_times(),
            );
            let rate = ir_rate_scale(self.ir_dom).max(ir_rate_scale(self.ir_for));
            let h0_t = self.ir_dom.h(expiry);
            let hc_t = self.ir_for.h(expiry);

            let (cf, _) = build_single_sv_hybrid_cf(
                t0,
                expiry,
                v_t0,
                self.fx.kappa(),
                self.fx.theta(),
                self.fx.sigma_v(),
                self.rho_fx_var,
                &knots,
                rate,
                is_pure,
                false,
                |u| {
                    let g0 = (h0_t - self.ir_dom.h(u)) * self.ir_dom.alpha(u);
                    let gc = (hc_t - self.ir_for.h(u)) * self.ir_for.alpha(u);
                    let vg = g0 * g0 + gc * gc - self.rho_dom_for * g0 * gc * 2.0;
                    let bgx = self.rho_dom_fx * g0 - self.rho_for_fx * gc;
                    let bgv = self.rho_dom_var * g0 - self.rho_for_var * gc;
                    let muv = self.rho_dom_var * g0;
                    (self.fx.vol_scale(u), vg, bgx, bgv, muv, T::zero())
                },
            )?;
            Ok(cf)
        })
    }

    /// Evaluates the unit-forward characteristic function $\Phi(z; t_0, T)$ at complex frequency `z`.
    pub fn char_func_unit_forward(
        &self,
        z: Complex<T>,
        t0: f64,
        expiry: f64,
        v_t0: T,
    ) -> CamResult<Complex<T>> {
        TapeScope::rollback_on_err(|| {
            cfin(z.re, "CF frequency z.re")?;
            cfin(z.im, "CF frequency z.im")?;
            let cf = self.hybrid_char_func(t0, expiry, v_t0)?;
            let out = cf.eval_char_func(z);
            cfin(out.re, "FX Heston CF re")?;
            cfin(out.im, "FX Heston CF im")?;
            Ok(out)
        })
    }

    /// Conditional domestic-currency present value strip for European FX options at horizon `t0`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_strip_conditional(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        t0: f64,
        expiry: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
        v_fx: T,
        strikes: &[T],
        is_call: bool,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "FX Heston option requires 0 <= t0 <= expiry",
            )?;
            cfin(z_dom, "z_dom")?;
            cfin(z_for, "z_for")?;
            cfin(log_fx_spot, "log_fx_spot")?;
            cnneg(v_fx, "v_fx >= 0")?;
            for &k in strikes {
                cpos(k, "FX option strike > 0")?;
            }
            let pd = CamImpliedYieldCurve::try_new(self.ir_dom, dom_curve, t0, z_dom)?
                .discount_bond(expiry)?;
            let pf = CamImpliedYieldCurve::try_new(self.ir_for, for_curve, t0, z_for)?
                .discount_bond(expiry)?;
            let spot = cpos(log_fx_spot.exp(), "FX spot > 0")?;
            let fwd = cpos(spot * pf / pd, "FX forward > 0")?;
            let cf = self.hybrid_char_func(t0, expiry, v_fx)?;
            Ok(
                price_strip_from_hybrid_cf(
                    &cf,
                    fwd,
                    pd,
                    strikes,
                    is_call,
                    &self.cos_config,
                    false,
                )?
                .0,
            )
        })
    }

    /// Conditional domestic-currency present value of a single European FX option at horizon `t0`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_conditional(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        t0: f64,
        expiry: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
        v_fx: T,
        strike: T,
        is_call: bool,
    ) -> CamResult<T> {
        Ok(self.price_strip_conditional(
            dom_curve,
            for_curve,
            t0,
            expiry,
            z_dom,
            z_for,
            log_fx_spot,
            v_fx,
            &[strike],
            is_call,
        )?[0])
    }

    /// Domestic-currency present value strip at $t_0 = 0$.
    pub fn price_strip(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        expiry: f64,
        strikes: &[T],
        is_call: bool,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            self.price_strip_conditional(
                dom_curve,
                for_curve,
                0.0,
                expiry,
                T::zero(),
                T::zero(),
                self.fx.spot0().ln(),
                self.fx.v0(),
                strikes,
                is_call,
            )
        })
    }

    /// Certified COS strip pricing at $t_0 = 0$ returning prices and [`CertifiedCosDiagnostics`].
    pub fn price_strip_certified_cos(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        expiry: f64,
        strikes: &[T],
        is_call: bool,
    ) -> CamResult<(Vec<T>, Option<CertifiedCosDiagnostics>)> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, expiry, false, "FX Heston option requires expiry >= 0")?;
            for &k in strikes {
                cpos(k, "FX option strike > 0")?;
            }
            let pd = cpos(dom_curve.discount_factor(expiry), "dom DF > 0")?;
            let pf = cpos(for_curve.discount_factor(expiry), "for DF > 0")?;
            let fwd = cpos(self.fx.spot0() * pf / pd, "FX forward > 0")?;
            let cf = self.hybrid_char_func(0.0, expiry, self.fx.v0())?;
            price_strip_from_hybrid_cf(&cf, fwd, pd, strikes, is_call, &self.cos_config, true)
        })
    }

    /// Domestic-currency present value of a single European FX option at $t_0 = 0$.
    pub fn price(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        expiry: f64,
        strike: T,
        is_call: bool,
    ) -> CamResult<T> {
        Ok(self.price_strip(dom_curve, for_curve, expiry, &[strike], is_call)?[0])
    }

    /// Black76 implied volatility at $t_0 = 0$ for `strike` and `expiry > 0`.
    pub fn implied_black_vol(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        expiry: f64,
        strike: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, expiry, true, "FX implied vol requires expiry > 0")?;
            cpos(strike, "FX strike > 0")?;
            let pd = cpos(dom_curve.discount_factor(expiry), "dom DF > 0")?;
            let pf = cpos(for_curve.discount_factor(expiry), "for DF > 0")?;
            let fwd = cpos(self.fx.spot0() * pf / pd, "FX forward > 0")?;
            let is_call = strike.val() >= fwd.val();
            let pv = self.price(dom_curve, for_curve, expiry, strike, is_call)?;
            implied_black_vol(fwd, strike, T::from_f64(expiry), pv / pd, is_call).map_err(|_| {
                CrossAssetError::CalibrationFailed {
                    step: 0,
                    reason: "FX Heston implied Black vol inversion failed",
                }
            })
        })
    }
}

// =============================================================================
// 3. Analytic Cross-Asset LGM Equity Heston Engine (`AnalyticCrossAssetLgmEqHestonEngine`)
// =============================================================================

/// Complete valuation breakdown returned by [`AnalyticCrossAssetLgmEqHestonEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossAssetLgmEqHestonValuation<T: Real = f64> {
    pub price: T,
    pub effective_forward: T,
    pub discount_factor: T,
    pub implied_vol: T,
    pub quanto_adjustment: T,
}

/// Analytical Grzelak–Oosterlee hybrid European equity option engine under
/// [`CrossAssetHestonModel`], supporting `Native`, `Composite`, and `Quanto` settlement modes
/// (including foreign equities quantoed or composited against either [`FxBsComponent`](super::super::FxBsComponent)
/// or [`FxHestonComponent`]).
#[derive(Clone, Copy, Debug)]
pub struct AnalyticCrossAssetLgmEqHestonEngine<'a, T: Real = f64> {
    model: &'a CrossAssetHestonModel<T>,
    eq_idx: usize,
    settlement_ccy_idx: usize,
    cos_config: CertifiedCosConfig,
}

impl<'a, T: Real> AnalyticCrossAssetLgmEqHestonEngine<'a, T> {
    pub fn try_new(
        model: &'a CrossAssetHestonModel<T>,
        eq_idx: usize,
        settlement_ccy_idx: usize,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                eq_idx < model.eq.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: eq_idx,
                    count: model.eq.len(),
                },
            )?;
            req(
                model.eq[eq_idx].is_heston(),
                CrossAssetError::ComponentCountMismatch(
                    "AnalyticCrossAssetLgmEqHestonEngine requires eq[eq_idx] to be EqHestonComponent",
                ),
            )?;
            req(
                settlement_ccy_idx < model.num_currencies(),
                CrossAssetError::InvalidCurrencyIndex {
                    index: settlement_ccy_idx,
                    count: model.num_currencies(),
                },
            )?;
            Ok(Self {
                model,
                eq_idx,
                settlement_ccy_idx,
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    pub fn try_native(model: &'a CrossAssetHestonModel<T>, eq_idx: usize) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                eq_idx < model.eq.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: eq_idx,
                    count: model.eq.len(),
                },
            )?;
            let c = model.eq[eq_idx].currency_idx();
            Self::try_new(model, eq_idx, c)
        })
    }

    pub(super) fn from_validated(
        model: &'a CrossAssetHestonModel<T>,
        eq_idx: usize,
        settlement_ccy_idx: usize,
        cos_config: CertifiedCosConfig,
    ) -> Self {
        Self {
            model,
            eq_idx,
            settlement_ccy_idx,
            cos_config,
        }
    }

    pub fn with_cos_config(mut self, cos_config: CertifiedCosConfig) -> Self {
        self.cos_config = cos_config;
        self
    }

    #[inline]
    pub fn model(&self) -> &'a CrossAssetHestonModel<T> {
        self.model
    }
    #[inline]
    pub fn eq_idx(&self) -> usize {
        self.eq_idx
    }
    #[inline]
    pub fn equity_ccy_idx(&self) -> usize {
        self.model.eq[self.eq_idx].currency_idx()
    }
    #[inline]
    pub fn settlement_ccy_idx(&self) -> usize {
        self.settlement_ccy_idx
    }

    pub(super) fn eq_heston(&self) -> &'a EqHestonComponent<T> {
        self.model.eq[self.eq_idx]
            .as_heston()
            .expect("validated EqHestonComponent")
    }

    #[inline]
    pub(super) fn sparse_inner(&self, a: &[(usize, T)], b: &[(usize, T)]) -> T {
        let mut acc = T::zero();
        for &(fa, va) in a {
            for &(fb, vb) in b {
                acc += va * self.model.corr[fa][fb] * vb;
            }
        }
        acc
    }

    /// Evaluates the FX volatility proxy $\bar{\sigma}_{\mathrm{FX}, j}(u)$ under $\mathbb{Q}^{T, d}$
    /// (exact $\sigma_{\mathrm{FX}, j}(u)$ for `Bs`; Grzelak–Oosterlee $\eta_j(u)\bar{\Lambda}_j(u)$
    /// for `Heston`), including the exact foreign-settlement $\mathbb{Q}^{B_0}\to\mathbb{Q}^{B_d}\to\mathbb{Q}^{T,d}$
    /// Girsanov variance shift, plus optional `(kappa_eff_fx, sigma_v_fx, f_v_fx, eta_fx(u))` for SV pair covariance.
    pub(super) fn fx_vol_proxy_at(
        &self,
        fx_idx: usize,
        t0: f64,
        expiry: f64,
        u: f64,
        state: &[T],
        go_cache: &[(usize, (T, T, T))],
    ) -> (T, Option<(T, T, usize, T)>) {
        match &self.model.fx[fx_idx] {
            CamFxComponent::Bs(bs) => (bs.sigma(u), None),
            CamFxComponent::Heston(fh) => {
                let v_fx0 = state[self.model.fx_var_state_idx(fx_idx).unwrap()];
                let tau_u = u - t0;
                let d = self.settlement_ccy_idx;
                let f_vf = self.model.fx_var_factor_idx(fx_idx).unwrap();
                let eta_f = fh.vol_scale(u);
                let gd = (self.model.ir[d].h(expiry) - self.model.ir[d].h(u))
                    * self.model.ir[d].alpha(u);
                let rho_zd_vf = self.model.corr[self.model.ir_factor_idx(d)][f_vf];

                if d > 0 && fx_idx == d - 1 {
                    // Self-FX leg under Q^{B_d}: exact affine reversion shift
                    // kappa_for = kappa - rho_{x,v} * sigma_v * eta_f, constant drift kappa * theta.
                    let f_xd = self.model.fx_spot_factor_idx(fx_idx);
                    let rho_xv = self.model.corr[f_xd][f_vf];
                    let kappa_for = fh.kappa() - rho_xv * fh.sigma_v() * eta_f;
                    let (_, lam0) = cir_mean_and_go_sqrt_v_general(
                        v_fx0,
                        kappa_for,
                        fh.kappa() * fh.theta(),
                        fh.sigma_v(),
                        None,
                        tau_u,
                    );
                    let lam = if tau_u > 0.0
                        && (rho_zd_vf.val() != 0.0 || rho_zd_vf.has_nonzero_derivative_lanes())
                        && (fh.sigma_v().val() != 0.0
                            || fh.sigma_v().has_nonzero_derivative_lanes())
                    {
                        let shift = -fh.sigma_v()
                            * rho_zd_vf
                            * gd
                            * lam0
                            * (decay_ratio_exact(kappa_for * tau_u) * tau_u);
                        let l2 = lam0 * lam0 + shift;
                        if l2.val() > 1e-18 { l2.sqrt() } else { lam0 }
                    } else {
                        lam0
                    };
                    (eta_f * lam, Some((kappa_for, fh.sigma_v(), f_vf, eta_f)))
                } else {
                    let abc = go_cache
                        .iter()
                        .find(|&&(j, _)| j == fx_idx)
                        .map(|&(_, abc)| abc)
                        .unwrap_or_else(|| {
                            grzelak_oosterlee_sqrt_v_params(
                                v_fx0,
                                fh.kappa(),
                                fh.theta(),
                                fh.sigma_v(),
                            )
                        });
                    let lam0 = eval_go_sqrt_v_exact(
                        v_fx0,
                        fh.kappa(),
                        fh.theta(),
                        fh.sigma_v(),
                        abc,
                        tau_u,
                    );
                    let mut muv = rho_zd_vf * gd;
                    if d > 0 {
                        let fx_d = d - 1;
                        let f_xd = self.model.fx_spot_factor_idx(fx_d);
                        let (sig_fx_d, _) =
                            self.fx_vol_proxy_at(fx_d, t0, expiry, u, state, go_cache);
                        muv -= self.model.corr[f_xd][f_vf] * sig_fx_d;
                    }
                    let lam = if tau_u > 0.0
                        && (muv.val() != 0.0 || muv.has_nonzero_derivative_lanes())
                        && (fh.sigma_v().val() != 0.0
                            || fh.sigma_v().has_nonzero_derivative_lanes())
                    {
                        let shift = -fh.sigma_v()
                            * muv
                            * lam0
                            * (decay_ratio_exact(fh.kappa() * tau_u) * tau_u);
                        let l2 = lam0 * lam0 + shift;
                        if l2.val() > 1e-18 { l2.sqrt() } else { lam0 }
                    } else {
                        lam0
                    };
                    (eta_f * lam, Some((fh.kappa(), fh.sigma_v(), f_vf, eta_f)))
                }
            }
        }
    }

    /// Builds the conditional unit-forward Grzelak–Oosterlee hybrid characteristic function and
    /// multiplicative quanto forward adjustment $Q_{\mathrm{adj}}$ over `[t0, expiry]`.
    pub fn hybrid_char_func(
        &self,
        t0: f64,
        expiry: f64,
        state: &[T],
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<(CamHybridHestonCharFunc<T>, T)> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, expiry, false, "EQ Heston requires 0 <= t0 <= expiry")?;
            req(
                state.len() == self.model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            if let CrossAssetLgmEqPayoffMode::Quanto { fx_conversion_rate } = mode {
                cpos(fx_conversion_rate, "quanto fx_conversion_rate > 0")?;
            }

            let eq = self.eq_heston();
            let (c, d) = (eq.currency_idx(), self.settlement_ccy_idx);
            let f_s = self.model.eq_spot_factor_idx(self.eq_idx);
            let f_v = self.model.eq_var_factor_idx(self.eq_idx).unwrap();
            let v_eq_0 = cnneg(state[f_v], "conditional EQ variance >= 0")?;
            let rho_sv = self.model.corr[f_s][f_v];

            if expiry <= t0 {
                return Ok((
                    CamHybridHestonCharFunc {
                        tau: 0.0,
                        factors: Vec::new(),
                        gauss_var_addon: T::zero(),
                        quanto_log_shift: T::zero(),
                        passive_gaussian_var: Some(T::zero()),
                    },
                    T::one(),
                ));
            }

            let knots = self.model.collect_all_knots();
            let rate = self.model.max_rate_scale();

            // Precompute GO square-root params for any active Heston FX legs.
            let mut fx_go_cache = Vec::new();
            for &ccy in &[c, d] {
                if ccy > 0 {
                    let fx_idx = ccy - 1;
                    if let CamFxComponent::Heston(fh) = &self.model.fx[fx_idx] {
                        let v_fx0 = cnneg(
                            state[self.model.fx_var_state_idx(fx_idx).unwrap()],
                            "conditional FX variance >= 0",
                        )?;
                        if !fx_go_cache.iter().any(|&(j, _)| j == fx_idx) {
                            fx_go_cache.push((
                                fx_idx,
                                grzelak_oosterlee_sqrt_v_params(
                                    v_fx0,
                                    fh.kappa(),
                                    fh.theta(),
                                    fh.sigma_v(),
                                ),
                            ));
                        }
                    }
                }
            }

            match mode {
                CrossAssetLgmEqPayoffMode::Native => {
                    let ir_c = &self.model.ir[c];
                    let ir_zero = passive_zero(ir_c.zeta(expiry) - ir_c.zeta(t0));
                    let is_pure = ir_zero && eq.has_unit_vol_scale();
                    let hc_t = ir_c.h(expiry);
                    let f_zc = self.model.ir_factor_idx(c);
                    let rho_zc_s = self.model.corr[f_zc][f_s];
                    let rho_zc_v = self.model.corr[f_zc][f_v];

                    let (cf, _) = build_single_sv_hybrid_cf(
                        t0,
                        expiry,
                        v_eq_0,
                        eq.kappa(),
                        eq.theta(),
                        eq.sigma_v(),
                        rho_sv,
                        &knots,
                        rate,
                        is_pure,
                        false,
                        |u| {
                            let gc = (hc_t - ir_c.h(u)) * ir_c.alpha(u);
                            (
                                eq.vol_scale(u),
                                gc * gc,
                                rho_zc_s * gc,
                                rho_zc_v * gc,
                                rho_zc_v * gc,
                                T::zero(),
                            )
                        },
                    )?;
                    Ok((cf, T::one()))
                }

                CrossAssetLgmEqPayoffMode::Quanto { .. } => {
                    if c == d {
                        return self.hybrid_char_func(
                            t0,
                            expiry,
                            state,
                            CrossAssetLgmEqPayoffMode::Native,
                        );
                    }
                    let ir_c = &self.model.ir[c];
                    let ir_d = &self.model.ir[d];
                    let hc_t = ir_c.h(expiry);
                    let hd_t = ir_d.h(expiry);
                    let f_zc = self.model.ir_factor_idx(c);
                    let f_zd = self.model.ir_factor_idx(d);
                    let rho_zc_s = self.model.corr[f_zc][f_s];
                    let rho_zc_v = self.model.corr[f_zc][f_v];
                    let rho_zd_v = self.model.corr[f_zd][f_v];
                    let rho_zd_s = self.model.corr[f_zd][f_s];
                    let rho_zc_zd = self.model.corr[f_zc][f_zd];

                    // Deterministic IR-to-FX quanto drift integral -int g_c(u) * q_{z_c}(u) du
                    // and SV covariance correction for Cov(sqrt(v_eq), sqrt(v_fx)):
                    let extra_quanto_log = integrate_piecewise_1d(t0, expiry, &knots, rate, |u| {
                        let gc = (hc_t - ir_c.h(u)) * ir_c.alpha(u);
                        let gd = (hd_t - ir_d.h(u)) * ir_d.alpha(u);
                        let mut q_zc = rho_zc_zd * gd - gc;
                        let mut cov_term = T::zero();
                        let tau_u = u - t0;
                        if c > 0 {
                            let fx_c = c - 1;
                            let f_xc = self.model.fx_spot_factor_idx(fx_c);
                            let (sig_fx, sv_info) =
                                self.fx_vol_proxy_at(fx_c, t0, expiry, u, state, &fx_go_cache);
                            q_zc += self.model.corr[f_zc][f_xc] * sig_fx;
                            if let Some((kf, svf, f_vf, eta_f)) = sv_info {
                                let rho_vv = self.model.corr[f_v][f_vf];
                                cov_term += self.model.corr[f_s][f_xc]
                                    * eq.vol_scale(u)
                                    * eta_f
                                    * sqrt_v_pair_covariance(
                                        eq.kappa(),
                                        eq.sigma_v(),
                                        kf,
                                        svf,
                                        rho_vv,
                                        tau_u,
                                    );
                            }
                        }
                        if d > 0 {
                            let fx_d = d - 1;
                            let f_xd = self.model.fx_spot_factor_idx(fx_d);
                            let (sig_fx, sv_info) =
                                self.fx_vol_proxy_at(fx_d, t0, expiry, u, state, &fx_go_cache);
                            q_zc -= self.model.corr[f_zc][f_xd] * sig_fx;
                            if let Some((kf, svf, f_vf, eta_f)) = sv_info {
                                let rho_vv = self.model.corr[f_v][f_vf];
                                cov_term -= self.model.corr[f_s][f_xd]
                                    * eq.vol_scale(u)
                                    * eta_f
                                    * sqrt_v_pair_covariance(
                                        eq.kappa(),
                                        eq.sigma_v(),
                                        kf,
                                        svf,
                                        rho_vv,
                                        tau_u,
                                    );
                            }
                        }
                        -(gc * q_zc + cov_term)
                    });

                    let (cf, sv_quanto_log) = build_single_sv_hybrid_cf(
                        t0,
                        expiry,
                        v_eq_0,
                        eq.kappa(),
                        eq.theta(),
                        eq.sigma_v(),
                        rho_sv,
                        &knots,
                        rate,
                        false,
                        true,
                        |u| {
                            let gc = (hc_t - ir_c.h(u)) * ir_c.alpha(u);
                            let gd = (hd_t - ir_d.h(u)) * ir_d.alpha(u);
                            let mut q_s = rho_zd_s * gd - rho_zc_s * gc;
                            let mut mu_v = rho_zd_v * gd;
                            if c > 0 {
                                let fx_c = c - 1;
                                let f_xc = self.model.fx_spot_factor_idx(fx_c);
                                let (sig_fx, _) =
                                    self.fx_vol_proxy_at(fx_c, t0, expiry, u, state, &fx_go_cache);
                                q_s += self.model.corr[f_s][f_xc] * sig_fx;
                                mu_v += self.model.corr[f_v][f_xc] * sig_fx;
                            }
                            if d > 0 {
                                let fx_d = d - 1;
                                let f_xd = self.model.fx_spot_factor_idx(fx_d);
                                let (sig_fx, _) =
                                    self.fx_vol_proxy_at(fx_d, t0, expiry, u, state, &fx_go_cache);
                                q_s -= self.model.corr[f_s][f_xd] * sig_fx;
                                mu_v -= self.model.corr[f_v][f_xd] * sig_fx;
                            }
                            (
                                eq.vol_scale(u),
                                gc * gc,
                                rho_zc_s * gc,
                                rho_zc_v * gc,
                                mu_v,
                                q_s,
                            )
                        },
                    )?;
                    let q_adj = cpos((sv_quanto_log + extra_quanto_log).exp(), "quanto adj > 0")?;
                    Ok((cf, q_adj))
                }

                CrossAssetLgmEqPayoffMode::Composite => {
                    if c == d {
                        return self.hybrid_char_func(
                            t0,
                            expiry,
                            state,
                            CrossAssetLgmEqPayoffMode::Native,
                        );
                    }
                    let has_heston_fx_c = c > 0 && self.model.fx[c - 1].is_heston();
                    let has_heston_fx_d = d > 0 && self.model.fx[d - 1].is_heston();
                    if !has_heston_fx_c && !has_heston_fx_d {
                        // Single-SV Composite (EqHeston + Bs FX + LGM1F settlement IR):
                        let ir_d = &self.model.ir[d];
                        let hd_t = ir_d.h(expiry);
                        let f_zd = self.model.ir_factor_idx(d);
                        let (cf, _) = build_single_sv_hybrid_cf(
                            t0,
                            expiry,
                            v_eq_0,
                            eq.kappa(),
                            eq.theta(),
                            eq.sigma_v(),
                            rho_sv,
                            &knots,
                            rate,
                            false,
                            false,
                            |u| {
                                let gd = (hd_t - ir_d.h(u)) * ir_d.alpha(u);
                                let mut g_loads = [(0usize, T::zero()); 3];
                                g_loads[0] = (f_zd, gd);
                                let mut g_len = 1;
                                if c > 0 {
                                    let fx_c = c - 1;
                                    g_loads[g_len] = (
                                        self.model.fx_spot_factor_idx(fx_c),
                                        self.model.fx[fx_c].as_bs().unwrap().sigma(u),
                                    );
                                    g_len += 1;
                                }
                                if d > 0 {
                                    let fx_d = d - 1;
                                    g_loads[g_len] = (
                                        self.model.fx_spot_factor_idx(fx_d),
                                        -self.model.fx[fx_d].as_bs().unwrap().sigma(u),
                                    );
                                    g_len += 1;
                                }
                                let vg = self.sparse_inner(&g_loads[..g_len], &g_loads[..g_len]);
                                let bgx = self.sparse_inner(&g_loads[..g_len], &[(f_s, T::one())]);
                                let bgv = self.sparse_inner(&g_loads[..g_len], &[(f_v, T::one())]);
                                (eq.vol_scale(u), vg, bgx, bgv, bgv, T::zero())
                            },
                        )?;
                        Ok((cf, T::one()))
                    } else {
                        // Multi-SV Composite (EqHeston + 1 or 2 Heston FX legs + settlement IR):
                        let cf = self.build_multi_sv_composite_cf(
                            t0,
                            expiry,
                            state,
                            &knots,
                            rate,
                            &fx_go_cache,
                        )?;
                        Ok((cf, T::one()))
                    }
                }
            }
        })
    }

    /// Multi-factor Grzelak–Oosterlee affine characteristic function for `Composite` mode when
    /// equity `eq_idx` and one or both FX legs (`c - 1`, `d - 1`) have Heston stochastic volatility.
    fn build_multi_sv_composite_cf(
        &self,
        t0: f64,
        expiry: f64,
        state: &[T],
        knots: &[f64],
        rate: f64,
        fx_go_cache: &[(usize, (T, T, T))],
    ) -> CamResult<CamHybridHestonCharFunc<T>> {
        let tau = expiry - t0;
        let eq = self.eq_heston();
        let (c, d) = (eq.currency_idx(), self.settlement_ccy_idx);
        let ir_d = &self.model.ir[d];
        let hd_t = ir_d.h(expiry);
        let f_zd = self.model.ir_factor_idx(d);

        // Descriptor for each active SV leg (up to 3: EQ, FX_c, FX_d).
        struct SvLeg<'b, U: Real> {
            sign: f64,
            fx_idx: Option<usize>,
            f_spot: usize,
            f_var: usize,
            v_start: U,
            kappa: U,
            theta: U,
            sigma_v: U,
            go_abc: (U, U, U),
            scale_times: &'b [f64],
            vol_scales: &'b [U],
        }
        impl<U: Real> SvLeg<'_, U> {
            #[inline]
            fn eta(&self, u: f64) -> U {
                crate::cross_asset_model::lgm1f::eval_piecewise_at(
                    self.scale_times,
                    self.vol_scales,
                    u.max(0.0),
                )
            }
        }

        let mut legs: Vec<SvLeg<'a, T>> = Vec::with_capacity(3);
        let f_s = self.model.eq_spot_factor_idx(self.eq_idx);
        let f_veq = self.model.eq_var_factor_idx(self.eq_idx).unwrap();
        let v_eq0 = state[f_veq];
        legs.push(SvLeg {
            sign: 1.0,
            fx_idx: None,
            f_spot: f_s,
            f_var: f_veq,
            v_start: v_eq0,
            kappa: eq.kappa(),
            theta: eq.theta(),
            sigma_v: eq.sigma_v(),
            go_abc: grzelak_oosterlee_sqrt_v_params(v_eq0, eq.kappa(), eq.theta(), eq.sigma_v()),
            scale_times: eq.knot_times(),
            vol_scales: eq.vol_scales(),
        });
        for &(ccy, sign) in &[(c, 1.0_f64), (d, -1.0_f64)] {
            if ccy > 0 {
                let fx_idx = ccy - 1;
                if let CamFxComponent::Heston(fh) = &self.model.fx[fx_idx] {
                    let f_vf = self.model.fx_var_factor_idx(fx_idx).unwrap();
                    let abc = fx_go_cache.iter().find(|&&(j, _)| j == fx_idx).unwrap().1;
                    legs.push(SvLeg {
                        sign,
                        fx_idx: Some(fx_idx),
                        f_spot: self.model.fx_spot_factor_idx(fx_idx),
                        f_var: f_vf,
                        v_start: state[f_vf],
                        kappa: fh.kappa(),
                        theta: fh.theta(),
                        sigma_v: fh.sigma_v(),
                        go_abc: abc,
                        scale_times: fh.knot_times(),
                        vol_scales: fh.vol_scales(),
                    });
                }
            }
        }

        const GL4_X: [f64; 4] = [
            -0.861_136_311_594_052_6,
            -0.339_981_043_584_856_26,
            0.339_981_043_584_856_26,
            0.861_136_311_594_052_6,
        ];
        const GL4_W_HALF: [f64; 4] = [
            0.173_927_422_568_726_93,
            0.326_072_577_431_273_07,
            0.326_072_577_431_273_07,
            0.173_927_422_568_726_93,
        ];

        let n_sv = legs.len();
        let panels = build_slab_panels(t0, expiry, knots, DEFAULT_SLABS);
        let mut factor_slabs: Vec<Vec<HybridRiccatiSlab<T>>> =
            vec![Vec::with_capacity(panels.len()); n_sv];
        let mut eta_eff_sq_acc = vec![T::zero(); n_sv];
        let mut rho_eta_acc = vec![T::zero(); n_sv];
        let mut kappa_base_acc = vec![T::zero(); n_sv];
        let mut vv_num_acc = T::zero();
        let mut vv_den_acc = T::zero();
        let mut total_gauss_var = T::zero();

        for (a, b) in panels {
            let dt = b - a;
            let mid = 0.5 * (a + b);
            let half = 0.5 * dt;
            let u_rel = mid - t0;

            // 4-point Gauss-Legendre averages across the sub-panel for < 1e-15 integration accuracy:
            let mut gd_avg = T::zero();
            let mut vg_avg = T::zero();
            let mut sig_fx_c_avg = T::zero();
            let mut sig_fx_d_avg = T::zero();
            let mut eta_avg = vec![T::zero(); n_sv];
            let mut eta_sq_avg = vec![T::zero(); n_sv];
            let mut eta_pq_avg = vec![vec![T::zero(); n_sv]; n_sv];
            let mut bgx_avg = vec![T::zero(); n_sv];
            let mut bgv_avg = vec![T::zero(); n_sv];

            for (&qx, &qw) in GL4_X.iter().zip(&GL4_W_HALF) {
                let u = mid + half * qx;
                let gd = (hd_t - ir_d.h(u)) * ir_d.alpha(u);
                gd_avg += gd * qw;
                let mut g_loads = [(0usize, T::zero()); 3];
                g_loads[0] = (f_zd, gd);
                let mut g_len = 1;
                if c > 0
                    && let CamFxComponent::Bs(bs) = &self.model.fx[c - 1]
                {
                    g_loads[g_len] = (self.model.fx_spot_factor_idx(c - 1), bs.sigma(u));
                    g_len += 1;
                }
                if d > 0
                    && let CamFxComponent::Bs(bs) = &self.model.fx[d - 1]
                {
                    g_loads[g_len] = (self.model.fx_spot_factor_idx(d - 1), -bs.sigma(u));
                    g_len += 1;
                }
                vg_avg += self.sparse_inner(&g_loads[..g_len], &g_loads[..g_len]) * qw;
                if c > 0 {
                    let (sf, _) = self.fx_vol_proxy_at(c - 1, t0, expiry, u, state, fx_go_cache);
                    sig_fx_c_avg += sf * qw;
                }
                if d > 0 {
                    let (sf, _) = self.fx_vol_proxy_at(d - 1, t0, expiry, u, state, fx_go_cache);
                    sig_fx_d_avg += sf * qw;
                }
                let mut et_u = [T::zero(); 3];
                for p in 0..n_sv {
                    let et = legs[p].eta(u);
                    et_u[p] = et;
                    eta_avg[p] += et * qw;
                    eta_sq_avg[p] += et * et * qw;
                    bgx_avg[p] +=
                        self.sparse_inner(&g_loads[..g_len], &[(legs[p].f_spot, T::one())]) * qw;
                    bgv_avg[p] +=
                        self.sparse_inner(&g_loads[..g_len], &[(legs[p].f_var, T::one())]) * qw;
                }
                for p in 0..n_sv {
                    for q in (p + 1)..n_sv {
                        eta_pq_avg[p][q] += et_u[p] * et_u[q] * qw;
                    }
                }
            }

            // Compute Q^{T, d} Girsanov-shifted mean reversion, muv, v_bar, and lam for every SV leg:
            let mut kappa_bases = Vec::with_capacity(n_sv);
            let mut muvs = Vec::with_capacity(n_sv);
            let mut v_bars = Vec::with_capacity(n_sv);
            let mut lams = Vec::with_capacity(n_sv);
            let mut s_sv = T::zero();
            for (p, leg) in legs.iter().enumerate() {
                let (kappa_base_p, muv_p, unshifted_go) = if leg.fx_idx.is_none() {
                    // Equity leg (CIR variance defined under Q^{B_c}):
                    let mut muv = self.model.corr[f_zd][leg.f_var] * gd_avg;
                    if c > 0 {
                        muv += self.model.corr[self.model.fx_spot_factor_idx(c - 1)][leg.f_var]
                            * sig_fx_c_avg;
                    }
                    if d > 0 {
                        muv -= self.model.corr[self.model.fx_spot_factor_idx(d - 1)][leg.f_var]
                            * sig_fx_d_avg;
                    }
                    (leg.kappa, muv, Some((leg.go_abc, leg.theta)))
                } else if d > 0 && leg.fx_idx == Some(d - 1) {
                    // Settlement currency's own FX Heston leg (defined under Q^{B_0}):
                    // Q^{B_0} -> Q^{B_d} gives exact affine reversion shift kappa - rho_{x,v}*sigma_v*eta.
                    let rho_xv = self.model.corr[leg.f_spot][leg.f_var];
                    let kappa_for = leg.kappa - rho_xv * leg.sigma_v * eta_avg[p];
                    let muv = self.model.corr[f_zd][leg.f_var] * gd_avg;
                    (kappa_for, muv, None)
                } else {
                    // Cross-currency FX Heston leg (c - 1 != d - 1, defined under Q^{B_0}):
                    let mut muv = self.model.corr[f_zd][leg.f_var] * gd_avg;
                    if d > 0 {
                        muv -= self.model.corr[self.model.fx_spot_factor_idx(d - 1)][leg.f_var]
                            * sig_fx_d_avg;
                    }
                    (leg.kappa, muv, Some((leg.go_abc, leg.theta)))
                };

                let (vb0, lm0) = cir_mean_and_go_sqrt_v_general(
                    leg.v_start,
                    kappa_base_p,
                    leg.kappa * leg.theta,
                    leg.sigma_v,
                    unshifted_go,
                    u_rel,
                );
                let (vb, lm) = if (muv_p.val() != 0.0 || muv_p.has_nonzero_derivative_lanes())
                    && (leg.sigma_v.val() != 0.0 || leg.sigma_v.has_nonzero_derivative_lanes())
                    && u_rel > 0.0
                {
                    let shift_v = -leg.sigma_v
                        * muv_p
                        * lm0
                        * (decay_ratio_exact(kappa_base_p * u_rel) * u_rel);
                    let vb_raw = vb0 + shift_v;
                    let vb = if vb_raw.val() > 1e-18 { vb_raw } else { vb0 };
                    let l2 = lm0 * lm0 + shift_v;
                    let lm = if l2.val() > 1e-18 { l2.sqrt() } else { lm0 };
                    (vb, lm)
                } else {
                    (vb0, lm0)
                };

                s_sv += eta_sq_avg[p] * vb;
                kappa_bases.push(kappa_base_p);
                muvs.push(muv_p);
                v_bars.push(vb);
                lams.push(lm);
                kappa_base_acc[p] += kappa_base_p * dt;
            }

            // Separate degree-1 SV-SV cross-variance (100% SV-scaling for both signs) from
            // degree-1/2 SV-Gaussian cross-variance (50/50 SV/Gaussian tangent split):
            let mut v_ir_cross = T::zero();
            let mut v_sv_cross = T::zero();
            for p in 0..n_sv {
                v_ir_cross += eta_avg[p] * bgx_avg[p] * lams[p] * (2.0 * legs[p].sign);
                for q in (p + 1)..n_sv {
                    let rho_pq = self.model.corr[legs[p].f_spot][legs[q].f_spot];
                    let rho_vv = self.model.corr[legs[p].f_var][legs[q].f_var];
                    let e_sqrt_prod = lams[p] * lams[q]
                        + sqrt_v_pair_covariance(
                            kappa_bases[p],
                            legs[p].sigma_v,
                            kappa_bases[q],
                            legs[q].sigma_v,
                            rho_vv,
                            u_rel,
                        );
                    v_sv_cross += rho_pq
                        * eta_pq_avg[p][q]
                        * e_sqrt_prod
                        * (2.0 * legs[p].sign * legs[q].sign);
                }
            }

            let tot_var_inst = (s_sv + v_sv_cross + v_ir_cross + vg_avg).max_val(T::zero());
            let (lam_scale, v_gauss) = if s_sv.val() <= 1e-16 || tot_var_inst.val() <= 1e-16 {
                (
                    T::one(),
                    (v_sv_cross + v_ir_cross + vg_avg).max_val(T::zero()),
                )
            } else {
                let s_tan = s_sv + v_sv_cross + v_ir_cross * 0.5;
                let v_tan = vg_avg + v_ir_cross * 0.5;
                let eps_s = (0.05 * tot_var_inst.val()).max(1e-12);
                let w_v = smooth_quintic(-v_tan, -eps_s, 0.0);
                let w_e = smooth_quintic(-s_tan, -eps_s, 0.0);
                let s_eff = s_tan * (T::one() - w_v - w_e) + tot_var_inst * w_v;
                let v_g = v_tan * (T::one() - w_v - w_e) + tot_var_inst * w_e;
                ((s_eff / s_sv).max_val(T::zero()), v_g.max_val(T::zero()))
            };
            total_gauss_var += v_gauss * dt;

            // Variance-of-variance matching weights for correlated CIR factors (rho_{v_p, v_q} != 0):
            let mut eta_eff_sqs = Vec::with_capacity(n_sv);
            for p in 0..n_sv {
                let e2 = (eta_sq_avg[p] * lam_scale).max_val(T::zero());
                eta_eff_sqs.push(e2);
                let diag = e2 * e2 * legs[p].sigma_v * legs[p].sigma_v * v_bars[p];
                vv_den_acc += diag * dt;
                vv_num_acc += diag * dt;
            }
            for p in 0..n_sv {
                for q in (p + 1)..n_sv {
                    let rho_vv = self.model.corr[legs[p].f_var][legs[q].f_var];
                    let e_sqrt_prod = lams[p] * lams[q]
                        + sqrt_v_pair_covariance(
                            kappa_bases[p],
                            legs[p].sigma_v,
                            kappa_bases[q],
                            legs[q].sigma_v,
                            rho_vv,
                            u_rel,
                        );
                    let cross = rho_vv
                        * eta_eff_sqs[p]
                        * eta_eff_sqs[q]
                        * legs[p].sigma_v
                        * legs[q].sigma_v
                        * e_sqrt_prod
                        * 2.0;
                    vv_num_acc += cross * dt;
                }
            }

            for p in 0..n_sv {
                let leg = &legs[p];
                let eta_eff_sq = eta_eff_sqs[p];
                let eta_eff = smooth_sqrt_pos(eta_eff_sq);
                // Exact total covariance of composite log-forward with dW_{v_p},
                // matching d<ln F_comp, v_p>/dt = sigma_{v,p} * rho_eta_eff * v_bar_p
                // bounded cleanly by |rho_eff| <= 0.999 for guaranteed Riccati stability:
                let bgv = bgv_avg[p];
                let mut cov_x_vp = T::zero();
                for q in 0..n_sv {
                    let rho_yq_vp = self.model.corr[legs[q].f_spot][leg.f_var];
                    if q == p {
                        cov_x_vp += rho_yq_vp * eta_avg[q] * v_bars[p] * legs[q].sign;
                    } else {
                        let rho_vv = self.model.corr[legs[q].f_var][leg.f_var];
                        let e_prod = lams[q] * lams[p]
                            + sqrt_v_pair_covariance(
                                kappa_bases[q],
                                legs[q].sigma_v,
                                kappa_bases[p],
                                leg.sigma_v,
                                rho_vv,
                                u_rel,
                            );
                        cov_x_vp += rho_yq_vp * eta_avg[q] * e_prod * legs[q].sign;
                    }
                }
                let rho_eta_eff = if v_bars[p].val() > 1e-18 {
                    let raw = (cov_x_vp + bgv * lams[p]) / v_bars[p];
                    let cap = eta_eff * 0.999;
                    raw.max_val(-cap).min_val(cap)
                } else {
                    self.model.corr[leg.f_spot][leg.f_var] * leg.sign * eta_eff
                };

                let kappa_eff = if v_bars[p].val() > 1e-16 {
                    kappa_bases[p] + leg.sigma_v * muvs[p] * (lams[p] / v_bars[p])
                } else {
                    kappa_bases[p]
                };

                eta_eff_sq_acc[p] += eta_eff_sq * dt;
                rho_eta_acc[p] += rho_eta_eff * dt;

                factor_slabs[p].push(HybridRiccatiSlab {
                    dt,
                    kappa_eff,
                    kappa_theta: leg.kappa * leg.theta,
                    eta_eff_sq,
                    rho_eta_eff,
                    quanto_lin: T::zero(),
                });
            }
        }

        // Apply PSD variance-of-variance scaling factor m_vv matching correlated CIR variance dispersion:
        let m_vv = if vv_den_acc.val() > 1e-18 && vv_num_acc.val() > 1e-18 {
            (vv_num_acc / vv_den_acc).sqrt()
        } else {
            T::one()
        };

        let all_passive_zero = legs.iter().all(|l| passive_zero(l.sigma_v));
        let passive_gaussian_var = if all_passive_zero {
            let exact_tot = integrate_piecewise_1d(t0, expiry, knots, rate, |u| {
                let mut loads = [(0usize, T::zero()); 4];
                let mut len = 0;
                loads[len] = (f_zd, (hd_t - ir_d.h(u)) * ir_d.alpha(u));
                len += 1;
                let v_eq = cir_mean_variance(v_eq0, eq.kappa(), eq.theta(), u - t0);
                loads[len] = (f_s, eq.vol_scale(u) * smooth_sqrt_pos(v_eq));
                len += 1;
                for &(ccy, sign) in &[(c, 1.0_f64), (d, -1.0_f64)] {
                    if ccy > 0 {
                        let fx_idx = ccy - 1;
                        let sig = match &self.model.fx[fx_idx] {
                            CamFxComponent::Bs(bs) => bs.sigma(u),
                            CamFxComponent::Heston(fh) => {
                                let vf0 = state[self.model.fx_var_state_idx(fx_idx).unwrap()];
                                let vf = cir_mean_variance(vf0, fh.kappa(), fh.theta(), u - t0);
                                fh.vol_scale(u) * smooth_sqrt_pos(vf)
                            }
                        };
                        loads[len] = (self.model.fx_spot_factor_idx(fx_idx), sig * sign);
                        len += 1;
                    }
                }
                self.sparse_inner(&loads[..len], &loads[..len])
            });
            Some(exact_tot.max_val(T::zero()))
        } else {
            None
        };

        let mut factors = Vec::with_capacity(n_sv);
        for (p, leg) in legs.iter().enumerate() {
            let avg_eta2 = (eta_eff_sq_acc[p] / tau).max_val(T::zero());
            let avg_eta = smooth_sqrt_pos(avg_eta2);
            let avg_rho = if avg_eta.val() > 1e-12 {
                (rho_eta_acc[p] / (avg_eta * tau))
                    .max_val(T::from_f64(-0.999))
                    .min_val(T::from_f64(0.999))
            } else {
                self.model.corr[leg.f_spot][leg.f_var] * leg.sign
            };
            let sigma_v_eff = leg.sigma_v * m_vv;
            // Preserve exact spot-vol covariance rho_eta * sigma_v under m_vv scaling:
            if (m_vv.val() - 1.0).abs() > 1e-14 || m_vv.has_nonzero_derivative_lanes() {
                for slab in &mut factor_slabs[p] {
                    let cap = smooth_sqrt_pos(slab.eta_eff_sq) * 0.999;
                    slab.rho_eta_eff = (slab.rho_eta_eff / m_vv).max_val(-cap).min_val(cap);
                }
            }
            let avg_k = kappa_base_acc[p] / tau;
            let (cum_kappa, cum_theta) = if avg_k.val() > 1e-6 {
                (avg_k, (leg.kappa * leg.theta / avg_k) * avg_eta2)
            } else {
                (leg.kappa, leg.theta * avg_eta2)
            };
            factors.push(HybridSvFactor {
                v_start: leg.v_start,
                kappa: leg.kappa,
                theta: leg.theta,
                sigma_v: sigma_v_eff,
                cumulant_heston: HestonParams {
                    v0: leg.v_start * avg_eta2,
                    kappa: cum_kappa,
                    theta: cum_theta,
                    sigma_v: sigma_v_eff * avg_eta,
                    rho: (avg_rho / m_vv)
                        .max_val(T::from_f64(-0.999))
                        .min_val(T::from_f64(0.999)),
                },
                pure_single_heston: None,
                slabs: std::mem::take(&mut factor_slabs[p]),
            });
        }

        Ok(CamHybridHestonCharFunc {
            tau,
            factors,
            gauss_var_addon: total_gauss_var.max_val(T::zero()),
            quanto_log_shift: T::zero(),
            passive_gaussian_var,
        })
    }

    pub(super) fn instantaneous_vol_for_mode(
        &self,
        t0: f64,
        state: &[T],
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> T {
        let eq = self.eq_heston();
        let (c, d) = (eq.currency_idx(), self.settlement_ccy_idx);
        let sig_s =
            eq.instantaneous_vol(t0, state[self.model.eq_var_state_idx(self.eq_idx).unwrap()]);
        if !matches!(mode, CrossAssetLgmEqPayoffMode::Composite) || c == d {
            return sig_s;
        }
        let mut loads = [(0usize, T::zero()); 3];
        loads[0] = (self.model.eq_spot_factor_idx(self.eq_idx), sig_s);
        let mut len = 1;
        if c > 0 {
            let fx_c = c - 1;
            loads[len] = (
                self.model.fx_spot_factor_idx(fx_c),
                self.model.fx_instantaneous_vol(fx_c, t0, state),
            );
            len += 1;
        }
        if d > 0 {
            let fx_d = d - 1;
            loads[len] = (
                self.model.fx_spot_factor_idx(fx_d),
                -self.model.fx_instantaneous_vol(fx_d, t0, state),
            );
            len += 1;
        }
        self.sparse_inner(&loads[..len], &loads[..len])
            .max_val(T::zero())
            .sqrt()
    }

    pub(super) fn fx_spot_c_to_d(&self, state: &[T]) -> CamResult<T> {
        let (c, d) = (self.equity_ccy_idx(), self.settlement_ccy_idx);
        if c == d {
            return Ok(T::one());
        }
        let mut log_fx = T::zero();
        if c > 0 {
            log_fx += cfin(state[self.model.fx_spot_state_idx(c - 1)], "eq-ccy log FX")?;
        }
        if d > 0 {
            log_fx -= cfin(
                state[self.model.fx_spot_state_idx(d - 1)],
                "settle-ccy log FX",
            )?;
        }
        cpos(log_fx.exp(), "FX spot > 0")
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_and_df_setup(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<(CamHybridHestonCharFunc<T>, T, T, T, T)> {
        cwin(
            t0,
            expiry,
            false,
            "EQ Heston option requires 0 <= t0 <= expiry",
        )?;
        req(
            curves.num_ir_curves() == self.model.num_currencies(),
            CrossAssetError::ComponentCountMismatch("curves count must equal num_currencies"),
        )?;
        req(
            state.len() == self.model.state_dim(),
            CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
        )?;
        let eq = self.eq_heston();
        let (c, d, dt) = (eq.currency_idx(), self.settlement_ccy_idx, expiry - t0);
        let spot_eq = cpos(
            state[self.model.eq_spot_state_idx(self.eq_idx)].exp(),
            "equity spot > 0",
        )?;
        let z_c = cfin(state[self.model.ir_state_idx(c)], "eq-ccy IR state")?;
        let z_d = cfin(state[self.model.ir_state_idx(d)], "settle-ccy IR state")?;
        let fx_spot = self.fx_spot_c_to_d(state)?;

        let cond_df = |ccy: usize, zc: T| -> CamResult<T> {
            let pt = cpos(curves.ir_discount_factor(ccy, t0), "P(0, t0) > 0")?;
            let pm = cpos(curves.ir_discount_factor(ccy, expiry), "P(0, T) > 0")?;
            if dt == 0.0 {
                return Ok(T::one());
            }
            let ir = &self.model.ir[ccy];
            let (ht, hm) = (ir.h(t0), ir.h(expiry));
            let dh = hm - ht;
            cpos(
                (pm / pt) * (-dh * zc - dh * (hm + ht) * ir.zeta(t0) * 0.5).exp(),
                "conditional discount factor > 0",
            )
        };

        let p_c = cond_df(c, z_c)?;
        let p_d = if d == c { p_c } else { cond_df(d, z_d)? };
        let q_fwd = cpos(eq.dividend_discount(expiry), "Q(0, T) > 0")?
            / cpos(eq.dividend_discount(t0), "Q(0, t0) > 0")?;

        let (cf, q_adj) = self.hybrid_char_func(t0, expiry, state, mode)?;
        let (eff_fwd, df, scale) = match mode {
            CrossAssetLgmEqPayoffMode::Native => (spot_eq * q_fwd / p_c, p_c, fx_spot),
            CrossAssetLgmEqPayoffMode::Composite => {
                (fx_spot * spot_eq * q_fwd / p_d, p_d, T::one())
            }
            CrossAssetLgmEqPayoffMode::Quanto { fx_conversion_rate } => {
                cpos(fx_conversion_rate, "quanto fx_conversion_rate > 0")?;
                ((spot_eq * q_fwd / p_c) * q_adj, p_d, fx_conversion_rate)
            }
        };
        cpos(eff_fwd, "effective equity forward > 0")?;
        Ok((cf, eff_fwd, df, q_adj, scale))
    }

    /// Conditional strip pricing on `[t0, expiry]` given full CAM state vector `state`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_strip_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strikes: &[T],
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            for &k in strikes {
                cpos(k, "equity option strike > 0")?;
            }
            let (cf, eff_fwd, df, _, scale) =
                self.forward_and_df_setup(curves, t0, expiry, state, mode)?;
            let (raw, _) = price_strip_from_hybrid_cf(
                &cf,
                eff_fwd,
                df,
                strikes,
                is_call,
                &self.cos_config,
                false,
            )?;
            Ok(raw.into_iter().map(|p| scale * p).collect())
        })
    }

    /// Strip pricing at $t_0 = 0$.
    pub fn price_strip(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strikes: &[T],
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            let x0 = self.model.initial_state();
            self.price_strip_conditional(curves, 0.0, expiry, &x0, strikes, is_call, mode)
        })
    }

    /// Certified COS strip pricing at $t_0 = 0$ returning prices and diagnostics.
    pub fn price_strip_certified_cos(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strikes: &[T],
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<(Vec<T>, Option<CertifiedCosDiagnostics>)> {
        TapeScope::rollback_on_err(|| {
            for &k in strikes {
                cpos(k, "equity option strike > 0")?;
            }
            let x0 = self.model.initial_state();
            let (cf, eff_fwd, df, _, scale) =
                self.forward_and_df_setup(curves, 0.0, expiry, &x0, mode)?;
            let (raw, diag) = price_strip_from_hybrid_cf(
                &cf,
                eff_fwd,
                df,
                strikes,
                is_call,
                &self.cos_config,
                true,
            )?;
            Ok((raw.into_iter().map(|p| scale * p).collect(), diag))
        })
    }

    /// Full conditional valuation breakdown on `[t0, expiry]`.
    #[allow(clippy::too_many_arguments)]
    pub fn valuation_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmEqHestonValuation<T>> {
        TapeScope::rollback_on_err(|| {
            cpos(strike, "equity option strike > 0")?;
            let (cf, eff_fwd, df, q_adj, scale) =
                self.forward_and_df_setup(curves, t0, expiry, state, mode)?;
            let dt = expiry - t0;
            let (raw_prices, _) = price_strip_from_hybrid_cf(
                &cf,
                eff_fwd,
                df,
                &[strike],
                is_call,
                &self.cos_config,
                false,
            )?;
            let price = cfin(scale * raw_prices[0], "equity option price")?;
            let implied_vol = if dt <= 0.0 {
                self.instantaneous_vol_for_mode(t0, state, mode)
            } else {
                let otm_call = strike.val() >= eff_fwd.val();
                let otm_undisc = if otm_call == is_call {
                    raw_prices[0] / df
                } else if otm_call {
                    raw_prices[0] / df + (eff_fwd - strike)
                } else {
                    raw_prices[0] / df - (eff_fwd - strike)
                };
                if otm_undisc.val() <= 0.0 {
                    T::zero()
                } else {
                    implied_black_vol(eff_fwd, strike, T::from_f64(dt), otm_undisc, otm_call)
                        .unwrap_or_else(|_| T::zero())
                }
            };
            Ok(CrossAssetLgmEqHestonValuation {
                price,
                effective_forward: eff_fwd,
                discount_factor: df,
                implied_vol,
                quanto_adjustment: q_adj,
            })
        })
    }

    pub fn valuation(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmEqHestonValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let x0 = self.model.initial_state();
            self.valuation_conditional(curves, 0.0, expiry, &x0, strike, is_call, mode)
        })
    }

    pub fn price(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let x0 = self.model.initial_state();
            Ok(
                self.price_strip_conditional(curves, 0.0, expiry, &x0, &[strike], is_call, mode)?
                    [0],
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        Ok(self.price_strip_conditional(curves, t0, expiry, state, &[strike], is_call, mode)?[0])
    }
}

// =============================================================================
// 4. State-Conditional Implied Smiles (`CamImpliedFxHestonSmile`, `CamImpliedEqHestonSmile`)
// =============================================================================

/// State-conditional FX Heston implied volatility smile evaluator at horizon `t >= 0`
/// and conditional state `(z_dom, z_for, log_fx_spot, v_fx)`.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedFxHestonSmile<'a, T: Real = f64> {
    model: &'a CrossAssetHestonModel<T>,
    fx_idx: usize,
    horizon: f64,
    z_dom: T,
    z_for: T,
    log_fx_spot: T,
    v_fx: T,
    cos_config: CertifiedCosConfig,
}

impl<'a, T: Real> CamImpliedFxHestonSmile<'a, T> {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        model: &'a CrossAssetHestonModel<T>,
        fx_idx: usize,
        horizon: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
        v_fx: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                fx_idx < model.fx.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: fx_idx,
                    count: model.fx.len(),
                },
            )?;
            req(
                model.fx[fx_idx].is_heston(),
                CrossAssetError::ComponentCountMismatch(
                    "CamImpliedFxHestonSmile requires FxHestonComponent",
                ),
            )?;
            cwin(0.0, horizon, false, "FX smile horizon must be >= 0")?;
            cfin(z_dom, "z_dom")?;
            cfin(z_for, "z_for")?;
            cfin(log_fx_spot, "log_fx_spot")?;
            cnneg(v_fx, "v_fx >= 0")?;
            Ok(Self {
                model,
                fx_idx,
                horizon,
                z_dom,
                z_for,
                log_fx_spot,
                v_fx,
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    pub fn try_from_state(
        model: &'a CrossAssetHestonModel<T>,
        fx_idx: usize,
        horizon: f64,
        state: &[T],
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                state.len() == model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            req(
                fx_idx < model.fx.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: fx_idx,
                    count: model.fx.len(),
                },
            )?;
            let v_idx =
                model
                    .fx_var_state_idx(fx_idx)
                    .ok_or(CrossAssetError::ComponentCountMismatch(
                        "CamImpliedFxHestonSmile requires FxHestonComponent",
                    ))?;
            Self::try_new(
                model,
                fx_idx,
                horizon,
                state[model.ir_state_idx(0)],
                state[model.ir_state_idx(fx_idx + 1)],
                state[model.fx_spot_state_idx(fx_idx)],
                state[v_idx],
            )
        })
    }

    pub fn move_state(
        &mut self,
        horizon: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
        v_fx: T,
    ) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "FX smile horizon must be >= 0")?;
            cfin(z_dom, "z_dom")?;
            cfin(z_for, "z_for")?;
            cfin(log_fx_spot, "log_fx_spot")?;
            cnneg(v_fx, "v_fx >= 0")?;
            self.horizon = horizon;
            self.z_dom = z_dom;
            self.z_for = z_for;
            self.log_fx_spot = log_fx_spot;
            self.v_fx = v_fx;
            Ok(())
        })
    }

    pub fn with_cos_config(mut self, cos_config: CertifiedCosConfig) -> Self {
        self.cos_config = cos_config;
        self
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn fx_idx(&self) -> usize {
        self.fx_idx
    }
    #[inline]
    pub fn spot(&self) -> T {
        self.log_fx_spot.exp()
    }
    #[inline]
    pub fn variance(&self) -> T {
        self.v_fx
    }
    #[inline]
    pub fn spot_vol(&self) -> T {
        self.model.fx[self.fx_idx]
            .as_heston()
            .unwrap()
            .instantaneous_vol(self.horizon, self.v_fx)
    }

    pub fn conditional_forward(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let pd = CamImpliedYieldCurve::try_new(
                &self.model.ir[0],
                dom_curve,
                self.horizon,
                self.z_dom,
            )?
            .discount_bond(maturity)?;
            let pf = CamImpliedYieldCurve::try_new(
                &self.model.ir[self.fx_idx + 1],
                for_curve,
                self.horizon,
                self.z_for,
            )?
            .discount_bond(maturity)?;
            cpos(
                self.log_fx_spot.exp() * pf / pd,
                "conditional FX forward > 0",
            )
        })
    }

    pub fn option_price_strip(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        strikes: &[T],
        is_call: bool,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            let eng = AnalyticCcLgmFxHestonEngine::from_validated_model(
                self.model,
                self.fx_idx,
                self.cos_config,
            );
            eng.price_strip_conditional(
                dom_curve,
                for_curve,
                self.horizon,
                maturity,
                self.z_dom,
                self.z_for,
                self.log_fx_spot,
                self.v_fx,
                strikes,
                is_call,
            )
        })
    }

    pub fn option_price(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        strike: T,
        is_call: bool,
    ) -> CamResult<T> {
        Ok(self.option_price_strip(dom_curve, for_curve, maturity, &[strike], is_call)?[0])
    }

    /// Conditional Black76 implied volatility strip at `maturity >= horizon` (smooth at `maturity == horizon`).
    pub fn implied_vol_strip(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        strikes: &[T],
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "FX smile requires 0 <= t <= T",
            )?;
            for &k in strikes {
                cpos(k, "FX strike > 0")?;
            }
            if strikes.is_empty() {
                return Ok(Vec::new());
            }
            let dt = maturity - self.horizon;
            if dt <= 1e-14 {
                return Ok(vec![self.spot_vol(); strikes.len()]);
            }
            let pd = CamImpliedYieldCurve::try_new(
                &self.model.ir[0],
                dom_curve,
                self.horizon,
                self.z_dom,
            )?
            .discount_bond(maturity)?;
            let fwd = self.conditional_forward(dom_curve, for_curve, maturity)?;
            let eng = AnalyticCcLgmFxHestonEngine::from_validated_model(
                self.model,
                self.fx_idx,
                self.cos_config,
            );
            let call_prices = eng.price_strip_conditional(
                dom_curve,
                for_curve,
                self.horizon,
                maturity,
                self.z_dom,
                self.z_for,
                self.log_fx_spot,
                self.v_fx,
                strikes,
                true,
            )?;
            let dt_t = T::from_f64(dt);
            let mut vols = Vec::with_capacity(strikes.len());
            for (&k, &call_pv) in strikes.iter().zip(&call_prices) {
                let is_call = k.val() >= fwd.val();
                let undisc = if is_call {
                    call_pv / pd
                } else {
                    call_pv / pd - (fwd - k)
                };
                let v = implied_black_vol(fwd, k, dt_t, undisc, is_call).map_err(|_| {
                    CrossAssetError::CalibrationFailed {
                        step: 0,
                        reason: "FX smile implied Black vol inversion failed",
                    }
                })?;
                vols.push(cfin(v, "FX smile implied vol")?);
            }
            Ok(vols)
        })
    }

    pub fn implied_vol(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        strike: T,
    ) -> CamResult<T> {
        Ok(self.implied_vol_strip(dom_curve, for_curve, maturity, &[strike])?[0])
    }
}

/// State-conditional Equity Heston implied volatility smile evaluator at horizon `t >= 0`
/// and full CAM state vector `state`, across `Native`, `Composite`, and `Quanto` modes.
#[derive(Clone, Debug)]
pub struct CamImpliedEqHestonSmile<'a, T: Real = f64> {
    model: &'a CrossAssetHestonModel<T>,
    eq_idx: usize,
    settlement_ccy_idx: usize,
    horizon: f64,
    state: Vec<T>,
    cos_config: CertifiedCosConfig,
}

impl<'a, T: Real> CamImpliedEqHestonSmile<'a, T> {
    pub fn try_new(
        model: &'a CrossAssetHestonModel<T>,
        eq_idx: usize,
        settlement_ccy_idx: usize,
        horizon: f64,
        state: Vec<T>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            AnalyticCrossAssetLgmEqHestonEngine::try_new(model, eq_idx, settlement_ccy_idx)?;
            cwin(0.0, horizon, false, "EQ smile horizon must be >= 0")?;
            req(
                state.len() == model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            for &x in &state {
                cfin(x, "CAM state entry")?;
            }
            cnneg(
                state[model.eq_var_state_idx(eq_idx).unwrap()],
                "EQ variance >= 0",
            )?;
            for fx_idx in 0..model.fx.len() {
                if let Some(v_idx) = model.fx_var_state_idx(fx_idx) {
                    cnneg(state[v_idx], "FX variance >= 0")?;
                }
            }
            Ok(Self {
                model,
                eq_idx,
                settlement_ccy_idx,
                horizon,
                state,
                cos_config: default_cam_heston_cos_config(),
            })
        })
    }

    pub fn try_native(
        model: &'a CrossAssetHestonModel<T>,
        eq_idx: usize,
        horizon: f64,
        state: Vec<T>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                eq_idx < model.eq.len(),
                CrossAssetError::InvalidComponentIndex {
                    index: eq_idx,
                    count: model.eq.len(),
                },
            )?;
            let c = model.eq[eq_idx].currency_idx();
            Self::try_new(model, eq_idx, c, horizon, state)
        })
    }

    pub fn move_state(&mut self, horizon: f64, state: Vec<T>) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "EQ smile horizon must be >= 0")?;
            req(
                state.len() == self.model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            for &x in &state {
                cfin(x, "CAM state entry")?;
            }
            cnneg(
                state[self.model.eq_var_state_idx(self.eq_idx).unwrap()],
                "EQ variance >= 0",
            )?;
            for fx_idx in 0..self.model.fx.len() {
                if let Some(v_idx) = self.model.fx_var_state_idx(fx_idx) {
                    cnneg(state[v_idx], "FX variance >= 0")?;
                }
            }
            self.horizon = horizon;
            self.state = state;
            Ok(())
        })
    }

    pub fn with_cos_config(mut self, cos_config: CertifiedCosConfig) -> Self {
        self.cos_config = cos_config;
        self
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn eq_idx(&self) -> usize {
        self.eq_idx
    }
    #[inline]
    pub fn settlement_ccy_idx(&self) -> usize {
        self.settlement_ccy_idx
    }
    #[inline]
    pub fn spot(&self) -> T {
        self.model.eq_spot(self.eq_idx, &self.state)
    }
    #[inline]
    pub fn variance(&self) -> T {
        self.state[self.model.eq_var_state_idx(self.eq_idx).unwrap()]
    }
    #[inline]
    pub fn spot_vol(&self) -> T {
        self.model.eq[self.eq_idx]
            .as_heston()
            .unwrap()
            .instantaneous_vol(self.horizon, self.variance())
    }

    pub fn option_price_strip(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        maturity: f64,
        strikes: &[T],
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            let eng = AnalyticCrossAssetLgmEqHestonEngine::from_validated(
                self.model,
                self.eq_idx,
                self.settlement_ccy_idx,
                self.cos_config,
            );
            eng.price_strip_conditional(
                curves,
                self.horizon,
                maturity,
                &self.state,
                strikes,
                is_call,
                mode,
            )
        })
    }

    pub fn option_price(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        maturity: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        Ok(self.option_price_strip(curves, maturity, &[strike], is_call, mode)?[0])
    }

    pub fn implied_vol_strip(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        maturity: f64,
        strikes: &[T],
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "EQ smile requires 0 <= t <= T",
            )?;
            for &k in strikes {
                cpos(k, "equity strike > 0")?;
            }
            if strikes.is_empty() {
                return Ok(Vec::new());
            }
            let dt = maturity - self.horizon;
            let eng = AnalyticCrossAssetLgmEqHestonEngine::from_validated(
                self.model,
                self.eq_idx,
                self.settlement_ccy_idx,
                self.cos_config,
            );
            if dt <= 1e-14 {
                return Ok(vec![
                    eng.instantaneous_vol_for_mode(
                        self.horizon,
                        &self.state,
                        mode
                    );
                    strikes.len()
                ]);
            }
            let (cf, eff_fwd, df, _, _) =
                eng.forward_and_df_setup(curves, self.horizon, maturity, &self.state, mode)?;
            let (call_prices, _) = price_strip_from_hybrid_cf(
                &cf,
                eff_fwd,
                df,
                strikes,
                true,
                &self.cos_config,
                false,
            )?;
            let dt_t = T::from_f64(dt);
            let mut vols = Vec::with_capacity(strikes.len());
            for (&k, &call_pv) in strikes.iter().zip(&call_prices) {
                let is_call = k.val() >= eff_fwd.val();
                let undisc = if is_call {
                    call_pv / df
                } else {
                    call_pv / df - (eff_fwd - k)
                };
                let v = implied_black_vol(eff_fwd, k, dt_t, undisc, is_call).map_err(|_| {
                    CrossAssetError::CalibrationFailed {
                        step: 0,
                        reason: "EQ smile implied Black vol inversion failed",
                    }
                })?;
                vols.push(cfin(v, "EQ smile implied vol")?);
            }
            Ok(vols)
        })
    }

    pub fn implied_vol(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        maturity: f64,
        strike: T,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        Ok(self.implied_vol_strip(curves, maturity, &[strike], mode)?[0])
    }
}
