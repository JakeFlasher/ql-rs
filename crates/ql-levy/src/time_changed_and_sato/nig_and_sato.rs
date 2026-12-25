//! Normal Inverse Gaussian (`NIG`), Self-Decomposable Sato Additive Processes (`SatoProcess`),
//! Moment-Certified Lévy COS Pricing (Junike–Pankrashkin 2022) with 8-Lane `F64x8` SIMD, and
//! Multi-Period Inhomogeneous Sato `PROJ` Exotic Engines (`BPROJ`, `APROJ`, Forward-Start/Cliquet).

use super::{
    Cx, GL5_UNIT_NODES, GL5_UNIT_WEIGHTS, LevySimdCharExponent, SimdCx, TimeChangedSatoError,
    accumulate_onesided_cubic_quadrature, build_gl5_cubic_quadrature_nodes_and_masses,
    clipped_return_cf_from_betas, cubic_bspline_exp_moment, cubic_clipped_vanilla_inner_product,
    dual_cubic_symbol, eval_cubic_bspline, integrate_cliquet_sum_cf, levy_unit_raw_cumulants,
    nufft_type1_pos_i, proj_cumulant_half_width, project_cubic_from_cf, simd_sin_cos, softplus,
};
use crate::fft::radix2_fft_in_place;
use crate::{
    LevyModel, ProjAsianReport, ProjAsianSpec, ProjConservationDiagnostics,
    build_proj_toeplitz_circulant_symbol,
};
use core::simd::prelude::SimdFloat;
use ql_ad::{F64x8, Real, SimdReal};
use ql_instruments::OptionType;

// ============================================================================
// 1. Normal Inverse Gaussian (NIG) — Barndorff-Nielsen (1997)
// ============================================================================

/// Normal Inverse Gaussian (NIG) exponential Lévy model with optional Brownian diffusion overlay
/// $(\alpha, \beta, \delta, \sigma)$ (Barndorff-Nielsen 1997).
///
/// The uncompensated unit-time characteristic exponent is evaluated in rationalized,
/// cancellation-free form:
/// $$\psi_{\mathrm{NIG}}(u - i\eta) = -\frac{1}{2}\sigma^2(u - i\eta)^2
///   + \frac{\delta(iu + \eta)(2\beta + \eta + iu)}{\sqrt{\alpha^2 - \beta^2} + \sqrt{\alpha^2 - (\beta + \eta + iu)^2}}.$$
///
/// Certified martingale domain: $\alpha > \max(|\beta|, |\beta + 1|)$, $\delta \ge 0$, $\sigma \ge 0$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalInverseGaussian<T: Real = f64> {
    /// Tail steepness $\alpha > \max(|\beta|, |\beta + 1|)$.
    pub alpha: T,
    /// Skewness / asymmetry $\beta \in (-\alpha, \alpha - 1)$.
    pub beta: T,
    /// Scale parameter $\delta \ge 0$.
    pub delta: T,
    /// Optional Brownian diffusion volatility overlay $\sigma \ge 0$.
    pub sigma: T,
}

impl<T: Real> NormalInverseGaussian<T> {
    /// Construct a `NormalInverseGaussian` process with parameters $(\alpha, \beta, \delta, \sigma)$.
    pub fn new(alpha: T, beta: T, delta: T, sigma: T) -> Self {
        Self {
            alpha,
            beta,
            delta,
            sigma,
        }
    }

    /// Construct a pure-jump `NormalInverseGaussian` process ($\sigma = 0$).
    pub fn pure_jump(alpha: T, beta: T, delta: T) -> Self {
        Self {
            alpha,
            beta,
            delta,
            sigma: T::zero(),
        }
    }

    /// Validate finite parameters and certified martingale domain $\alpha > \max(|\beta|, |\beta + 1|)$.
    pub fn validate_martingale_domain(&self) -> Result<(), &'static str> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [self.alpha, self.beta, self.delta, self.sigma]
                .iter()
                .any(|x| !x.all_lanes_finite())
            {
                return Err("NIG parameters must be finite");
            }
            let (a, b) = (self.alpha.val(), self.beta.val());
            if a <= 0.0 || self.delta.val() < 0.0 || self.sigma.val() < 0.0 {
                return Err("NIG requires alpha > 0, delta >= 0, and sigma >= 0");
            }
            if a <= b.abs().max((b + 1.0).abs()) {
                return Err("NIG martingale requires alpha > max(|beta|, |beta + 1|)");
            }
            Ok(())
        })
    }

    pub(crate) fn raw_unit_cumulants_unchecked(&self) -> (T, T, T, T) {
        let gamma = ((self.alpha - self.beta) * (self.alpha + self.beta)).sqrt();
        let r_a = self.alpha / gamma;
        let r_b = self.beta / gamma;
        let r_a2 = r_a * r_a;
        let r_b2 = r_b * r_b;
        let d_g1 = self.delta / gamma;
        let d_g2 = d_g1 / gamma;
        let d_g3 = d_g2 / gamma;
        (
            self.delta * r_b,
            self.sigma * self.sigma + d_g1 * r_a2,
            d_g2 * r_a2 * r_b * 3.0,
            d_g3 * r_a2 * (r_a2 + r_b2 * 4.0) * 3.0,
        )
    }

    /// Checked exact analytical cumulants $(c_1, c_2, c_3, c_4)$ of $\ln(S_T/S_0)$ at horizon `expiry`.
    pub fn cumulants_4(
        &self,
        rate: T,
        div_yield: T,
        expiry: T,
    ) -> Result<(T, T, T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_martingale_domain()?;
            if [rate, div_yield, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || expiry.val() < 0.0
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "rate, div_yield must be finite and expiry >= 0",
                ));
            }
            let om = self.martingale_compensator();
            let (k1, k2, k3, k4) = self.raw_unit_cumulants_unchecked();
            Ok((
                (rate - div_yield + om + k1) * expiry,
                k2 * expiry,
                k3 * expiry,
                k4 * expiry,
            ))
        })
    }
}

impl NormalInverseGaussian<f64> {
    #[inline]
    pub(crate) fn char_exponent_simd_impl(&self, u: F64x8) -> (F64x8, F64x8) {
        let (a, b) = (self.alpha, self.beta);
        let g0_sq = F64x8::splat((a - b) * (a + b));
        let g0 = F64x8::splat(((a - b) * (a + b)).sqrt());
        let u2 = u * u;
        let rad = SimdCx::new(g0_sq + u2, F64x8::splat(-2.0 * b) * u).sqrt();
        let denom = SimdCx::new(g0 + rad.re, rad.im);
        let num = SimdCx::new(
            F64x8::splat(-self.delta) * u2,
            F64x8::splat(2.0 * self.delta * b) * u,
        );
        let ratio = num.div(denom);
        (
            F64x8::splat(-0.5 * self.sigma * self.sigma) * u2 + ratio.re,
            ratio.im,
        )
    }
}

impl<T: Real> LevyModel<T> for NormalInverseGaussian<T> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.validate_martingale_domain()?;
        Ok(Some(
            beta.is_finite() && (self.beta.val() + beta).abs() < self.alpha.val(),
        ))
    }

    fn gaussian_diffusion_vol(&self) -> Option<T> {
        (self.delta.val() == 0.0 && !self.delta.has_nonzero_derivative_lanes())
            .then_some(self.sigma)
    }

    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid NIG martingale domain");
        let a0 = ((self.alpha - self.beta) * (self.alpha + self.beta)).sqrt();
        let bp1 = self.beta + T::one();
        let a1 = ((self.alpha - bp1) * (self.alpha + bp1)).sqrt();
        let nig_m1 = self.delta * (self.beta * 2.0 + T::one()) / (a0 + a1);
        -self.sigma * self.sigma * 0.5 - nig_m1
    }

    fn char_exponent(&self, u: T) -> (T, T) {
        self.char_exponent_shifted(u, T::zero())
    }

    fn char_exponent_shifted(&self, u: T, eta: T) -> (T, T) {
        let sig2 = self.sigma * self.sigma;
        let diff_re = sig2 * (eta * eta - u * u) * 0.5;
        let diff_im = sig2 * u * eta;
        let g0 = ((self.alpha - self.beta) * (self.alpha + self.beta)).sqrt();
        let p = self.beta + eta;
        let rad = Cx::new((self.alpha - p) * (self.alpha + p) + u * u, -(p * u * 2.0)).sqrt();
        let denom = Cx::new(g0 + rad.re, rad.im);
        let num = Cx::new(eta, u)
            .mul(Cx::new(self.beta * 2.0 + eta, u))
            .scale(self.delta);
        let nig = num.div(denom);
        (diff_re + nig.re, diff_im + nig.im)
    }

    fn cumulants(&self, rate: T, div_yield: T, expiry: T) -> (T, T, T) {
        let om = self.martingale_compensator();
        let (k1, k2, _, k4) = self.raw_unit_cumulants_unchecked();
        (
            (rate - div_yield + om + k1) * expiry,
            k2 * expiry,
            k4 * expiry,
        )
    }
}

// ============================================================================
// 2. Self-Decomposable Sato Additive Process — Carr–Geman–Madan–Yor (2007)
// ============================================================================

/// Self-decomposable Sato additive process (`SatoSSD`) with marginal scaling law
/// $X_T \stackrel{d}{=} T^\gamma X_1$ (Carr, Geman, Madan & Yor 2007).
///
/// Risk-neutral log-return:
/// $$\ln\left(\frac{S_T}{S_0}\right) = (r - q)T + \Omega(T) + X_T, \qquad
///   \ln\Phi_{X_T}(u) = \psi_{X_1}(T^\gamma u), \qquad
///   \Omega(T) = -\psi_{X_1}(-i T^\gamma).$$
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SatoProcess<T: Real = f64, L = NormalInverseGaussian<T>> {
    /// Unit-time self-decomposable base law $X_1$.
    pub base: L,
    /// Self-similarity scaling exponent $\gamma > 0$.
    pub gamma: T,
}

/// NIG-Sato (`NIGSSD`).
pub type NigSato<T = f64> = SatoProcess<T, NormalInverseGaussian<T>>;
/// VG-Sato (`VGSSD`).
pub type VgSato<T = f64> = SatoProcess<T, crate::VarianceGamma<T>>;
/// CGMY-Sato (`CGMYSSD`).
pub type CgmySato<T = f64> = SatoProcess<T, crate::CgmyProcess<T>>;

impl<T: Real, L: LevyModel<T>> SatoProcess<T, L> {
    /// Construct a Sato additive process from unit-time law `base` and scaling exponent `gamma > 0`.
    pub fn new(base: L, gamma: T) -> Self {
        Self { base, gamma }
    }

    #[inline]
    pub(crate) fn time_scale(&self, t: T) -> T {
        if t.val() <= 0.0 && !t.has_nonzero_derivative_lanes() {
            T::zero()
        } else {
            t.pow(self.gamma)
        }
    }

    /// Certify $\gamma > 0$, $T \ge 0$, and $T^\gamma$ strictly inside `L::exponential_moment_is_finite`.
    pub fn validate_at_expiry(&self, expiry: T) -> Result<(), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !self.gamma.all_lanes_finite() || self.gamma.val() <= 0.0 {
                return Err(TimeChangedSatoError::InvalidModel(
                    "Sato process requires finite gamma > 0",
                ));
            }
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(TimeChangedSatoError::InvalidInput(
                    "Sato expiry must be finite and >= 0",
                ));
            }
            if self.base.exponential_moment_is_finite(0.0)? == Some(false) {
                return Err(TimeChangedSatoError::InvalidModel(
                    "invalid Sato base Levy model",
                ));
            }
            if expiry.val() > 0.0 {
                let s = expiry.val().powf(self.gamma.val());
                if !s.is_finite() {
                    return Err(TimeChangedSatoError::NumericalFailure(
                        "Sato time scale T^gamma overflowed",
                    ));
                }
                match self.base.exponential_moment_is_finite(s)? {
                    Some(true) => {}
                    Some(false) | None => {
                        return Err(TimeChangedSatoError::MomentStripViolated(
                            "Sato T^gamma lies outside the base model's certified moment strip",
                        ));
                    }
                }
            }
            Ok(())
        })
    }

    /// Exact additive martingale drift $\Omega(T) = -\psi_{X_1}(-i T^\gamma)$ inside the certified strip.
    pub fn martingale_drift_omega(&self, expiry: T) -> Result<T, TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_at_expiry(expiry)?;
            if expiry.val() == 0.0 && !expiry.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            let omega = -self
                .base
                .char_exponent_shifted(T::zero(), self.time_scale(expiry))
                .0;
            if !omega.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite Sato martingale drift Omega(T)",
                ));
            }
            Ok(omega)
        })
    }

    /// Shifted marginal log-CF $\ln \Phi_{\ln(S_T/S_0)}(u - i\eta)$ at expiry $T$.
    pub fn marginal_log_cf_shifted(
        &self,
        u: T,
        eta: T,
        rate: T,
        div_yield: T,
        expiry: T,
    ) -> Result<(T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_at_expiry(expiry)?;
            if [u, eta, rate, div_yield]
                .iter()
                .any(|x| !x.all_lanes_finite())
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "Sato log-CF inputs must be finite",
                ));
            }
            if expiry.val() == 0.0 && !expiry.has_nonzero_derivative_lanes() {
                return Ok((T::zero(), T::zero()));
            }
            let s = self.time_scale(expiry);
            if eta.val() != 0.0
                && self
                    .base
                    .exponential_moment_is_finite(eta.val() * s.val())?
                    != Some(true)
            {
                return Err(TimeChangedSatoError::MomentStripViolated(
                    "shifted Sato contour eta * T^gamma lies outside base moment strip",
                ));
            }
            let omega = -self.base.char_exponent_shifted(T::zero(), s).0;
            let drift = (rate - div_yield) * expiry + omega;
            let (psi_re, psi_im) = self.base.char_exponent_shifted(s * u, s * eta);
            let (re, im) = (eta * drift + psi_re, u * drift + psi_im);
            if !re.all_lanes_finite() || !im.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite Sato marginal log-CF",
                ));
            }
            Ok((re, im))
        })
    }

    /// Risk-neutral marginal characteristic function $\Phi_{\ln(S_T/S_0)}(u)$.
    pub fn marginal_cf(
        &self,
        u: T,
        rate: T,
        div_yield: T,
        expiry: T,
    ) -> Result<(T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (re, im) = self.marginal_log_cf_shifted(u, T::zero(), rate, div_yield, expiry)?;
            let val = Cx::new(re, im).exp();
            if !val.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite Sato marginal CF",
                ));
            }
            Ok((val.re, val.im))
        })
    }

    /// Exact inhomogeneous independent increment log-CF $\ln\Phi_{\Delta \ln S}^{\mathrm{Sato}}(u)$
    /// over $[t_{\text{start}}, t_{\text{end}}]$.
    pub fn increment_log_cf(
        &self,
        u: T,
        rate: T,
        div_yield: T,
        t_start: T,
        t_end: T,
    ) -> Result<(T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [u, rate, div_yield, t_start, t_end]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || t_start.val() < 0.0
                || t_end.val() < t_start.val()
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "Sato increment requires 0 <= t_start <= t_end and finite inputs",
                ));
            }
            self.validate_at_expiry(t_end)?;
            if t_end.val() == t_start.val()
                && !t_start.has_nonzero_derivative_lanes()
                && !t_end.has_nonzero_derivative_lanes()
            {
                return Ok((T::zero(), T::zero()));
            }
            let s_end = self.time_scale(t_end);
            let omega_end = -self.base.char_exponent_shifted(T::zero(), s_end).0;
            let (psi_end_re, psi_end_im) = self.base.char_exponent(s_end * u);
            let (omega_start, psi_start_re, psi_start_im) =
                if t_start.val() == 0.0 && !t_start.has_nonzero_derivative_lanes() {
                    (T::zero(), T::zero(), T::zero())
                } else {
                    let s_start = self.time_scale(t_start);
                    let om0 = -self.base.char_exponent_shifted(T::zero(), s_start).0;
                    let (p0r, p0i) = self.base.char_exponent(s_start * u);
                    (om0, p0r, p0i)
                };
            let drift = (rate - div_yield) * (t_end - t_start) + (omega_end - omega_start);
            let (re, im) = (
                psi_end_re - psi_start_re,
                u * drift + (psi_end_im - psi_start_im),
            );
            if !re.all_lanes_finite() || !im.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite Sato increment log-CF",
                ));
            }
            Ok((re, im))
        })
    }

    /// Exact inhomogeneous independent increment CF $\Phi_{\Delta \ln S}^{\mathrm{Sato}}(u)$.
    pub fn increment_cf(
        &self,
        u: T,
        rate: T,
        div_yield: T,
        t_start: T,
        t_end: T,
    ) -> Result<(T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (re, im) = self.increment_log_cf(u, rate, div_yield, t_start, t_end)?;
            let val = Cx::new(re, im).exp();
            if !val.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite Sato increment CF",
                ));
            }
            Ok((val.re, val.im))
        })
    }

    /// Exact marginal cumulants $(c_1, c_2, c_3, c_4)$ of $\ln(S_T/S_0)$ under the Sato process.
    pub fn cumulants(
        &self,
        rate: T,
        div_yield: T,
        expiry: T,
    ) -> Result<(T, T, T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_at_expiry(expiry)?;
            if !rate.all_lanes_finite() || !div_yield.all_lanes_finite() {
                return Err(TimeChangedSatoError::InvalidInput(
                    "rate and div_yield must be finite",
                ));
            }
            if expiry.val() == 0.0 && !expiry.has_nonzero_derivative_lanes() {
                return Ok((T::zero(), T::zero(), T::zero(), T::zero()));
            }
            let (k1, k2, k3, k4) = levy_unit_raw_cumulants(&self.base)?;
            let s = self.time_scale(expiry);
            let s2 = s * s;
            let omega = -self.base.char_exponent_shifted(T::zero(), s).0;
            let out = (
                (rate - div_yield) * expiry + omega + s * k1,
                s2 * k2,
                s2 * s * k3,
                s2 * s2 * k4,
            );
            if ![out.0, out.1, out.2, out.3]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite Sato marginal cumulants",
                ));
            }
            Ok(out)
        })
    }

    /// Exact cumulants $(c_1, c_2, c_3, c_4)$ of the independent Sato increment over $[t_{\text{start}}, t_{\text{end}}]$.
    pub fn increment_cumulants(
        &self,
        rate: T,
        div_yield: T,
        t_start: T,
        t_end: T,
    ) -> Result<(T, T, T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [rate, div_yield, t_start, t_end]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || t_start.val() < 0.0
                || t_end.val() < t_start.val()
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "Sato increment requires 0 <= t_start <= t_end",
                ));
            }
            let (e1, e2, e3, e4) = self.cumulants(rate, div_yield, t_end)?;
            if t_start.val() == 0.0 && !t_start.has_nonzero_derivative_lanes() {
                return Ok((e1, e2, e3, e4));
            }
            let (s1, s2, s3, s4) = self.cumulants(rate, div_yield, t_start)?;
            Ok((e1 - s1, e2 - s2, e3 - s3, e4 - s4))
        })
    }
}

impl<L: LevyModel<f64>> SatoProcess<f64, L> {
    #[inline]
    pub(crate) fn marginal_cf_simd(
        &self,
        u: F64x8,
        rate: f64,
        div_yield: f64,
        expiry: f64,
        omega_t: f64,
        t_gamma: f64,
    ) -> (F64x8, F64x8) {
        let (re_psi, im_psi) = self.base.char_exponent_simd(F64x8::splat(t_gamma) * u);
        let drift = (rate - div_yield) * expiry + omega_t;
        let amp = <F64x8 as SimdReal>::exp(re_psi);
        let (s, c) = simd_sin_cos(im_psi + F64x8::splat(drift) * u);
        (amp * c, amp * s)
    }
}

// ============================================================================
// 3. Moment-Certified Lévy COS (Junike–Pankrashkin 2022) & 8-Lane F64x8 SIMD
// ============================================================================

/// Configuration for Junike–Pankrashkin (2022) moment-certified Lévy / Sato / TCLP COS pricing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentCertifiedCosConfig {
    /// Target tail-truncation tolerance $\epsilon_{\text{tail}} \in (0, 1)$ for the 4th-moment
    /// Markov bound $L_{\text{Markov}} = ((c_4 + 3 c_2^2)/\epsilon_{\text{tail}})^{1/4}$.
    pub tail_tolerance: f64,
    /// Target Fourier-series truncation tolerance $\epsilon_{\text{series}} > 0$ certifying $N$.
    pub series_tolerance: f64,
    /// Minimum COS frequency count (default `128`).
    pub min_terms: usize,
    /// Maximum COS frequency count (default `4096`).
    pub max_terms: usize,
    /// Optional fixed COS frequency count (recommended inside smooth calibration/IFT sweeps).
    pub fixed_terms: Option<usize>,
    /// Floor multiplier on Fang–Oosterlee half-width $\sqrt{c_2 + \sqrt{\max(c_4, 0)}}$ (default `12.0`).
    pub fang_oosterlee_floor_l: f64,
}

impl Default for MomentCertifiedCosConfig {
    fn default() -> Self {
        Self {
            tail_tolerance: 1.0e-5,
            series_tolerance: 1.0e-12,
            min_terms: 128,
            max_terms: 4096,
            fixed_terms: None,
            fang_oosterlee_floor_l: 12.0,
        }
    }
}

impl MomentCertifiedCosConfig {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), TimeChangedSatoError> {
        if !self.tail_tolerance.is_finite()
            || self.tail_tolerance <= 0.0
            || self.tail_tolerance >= 1.0
        {
            return Err(TimeChangedSatoError::InvalidInput(
                "COS tail_tolerance must be in (0, 1)",
            ));
        }
        if !self.series_tolerance.is_finite() || self.series_tolerance <= 0.0 {
            return Err(TimeChangedSatoError::InvalidInput(
                "COS series_tolerance must be positive",
            ));
        }
        if self.min_terms == 0 || self.max_terms < self.min_terms || self.max_terms > 65_536 {
            return Err(TimeChangedSatoError::InvalidInput(
                "COS min_terms..=max_terms must satisfy 1 <= min_terms <= max_terms <= 65536",
            ));
        }
        if let Some(n) = self.fixed_terms
            && !(8..=65_536).contains(&n)
        {
            return Err(TimeChangedSatoError::InvalidInput(
                "COS fixed_terms must be in 8..=65536",
            ));
        }
        if !self.fang_oosterlee_floor_l.is_finite() || self.fang_oosterlee_floor_l <= 0.0 {
            return Err(TimeChangedSatoError::InvalidInput(
                "COS fang_oosterlee_floor_l must be positive",
            ));
        }
        Ok(())
    }
}

/// Certification diagnostics for the Junike–Pankrashkin (2022) COS truncation domain $[a, b]$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentCertifiedCosBounds<T: Real = f64> {
    /// Lower truncation bound $a$.
    pub lower_a: T,
    /// Upper truncation bound $b$.
    pub upper_b: T,
    /// Exact 4th-moment Markov half-width $((c_4 + 3 c_2^2)/\epsilon_{\text{tail}})^{1/4}$.
    pub markov_half_width: T,
    /// Certified half-width applied around the strike union.
    pub certified_half_width: T,
    /// Number of COS terms used.
    pub n_terms: usize,
    /// Terminal CF envelope $|\Phi_T(u_{N-1})|$.
    pub terminal_cf_modulus: f64,
}

/// Output of moment-certified COS pricing across a strike strip.
#[derive(Clone, Debug, PartialEq)]
pub struct MomentCertifiedCosReport<T: Real = f64> {
    /// Option prices matching the input strike slice.
    pub prices: Vec<T>,
    /// Certified truncation bounds and frequency decay diagnostics.
    pub bounds: MomentCertifiedCosBounds<T>,
}

#[inline]
pub(crate) fn certified_cos_half_width<T: Real>(
    c2: T,
    c4: T,
    cfg: &MomentCertifiedCosConfig,
) -> (T, T) {
    let abs_c4 = if c4.val() >= 0.0 { c4 } else { -c4 };
    let markov = ((abs_c4 + c2 * c2 * 3.0) / cfg.tail_tolerance)
        .sqrt()
        .sqrt();
    let fo = if c4.val() > 1e-24 {
        (c2 + c4.sqrt()).sqrt() * cfg.fang_oosterlee_floor_l
    } else {
        c2.sqrt() * cfg.fang_oosterlee_floor_l
    };
    let width = if markov.val() >= fo.val() { markov } else { fo };
    (markov, width)
}

#[inline]
pub(crate) fn cos_coeff_put<T: Real>(a: T, b: T, n: usize, om: T) -> T {
    let c = a;
    let d = b.min_val(T::zero());
    if d.val() <= c.val() {
        return T::zero();
    }
    let angle = om * (d - a);
    let psi = if n == 0 { d - c } else { angle.sin() / om };
    let chi = (d.exp() * (angle.cos() + om * angle.sin()) - c.exp()) / (T::one() + om * om);
    (psi - chi) * 2.0 / (b - a)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cos_price_strip_from_cf<T: Real, F>(
    spot: T,
    strikes: &[T],
    option_type: OptionType,
    option_types: Option<&[OptionType]>,
    rate: T,
    div_yield: T,
    expiry: T,
    cumulants: (T, T, T),
    gaussian_diffusion_vol: Option<T>,
    cfg: &MomentCertifiedCosConfig,
    cf_eval: F,
) -> Result<MomentCertifiedCosReport<T>, TimeChangedSatoError>
where
    F: Fn(T) -> Result<(T, T), TimeChangedSatoError>,
{
    cfg.validate()?;
    if [spot, rate, div_yield, expiry]
        .iter()
        .any(|x| !x.all_lanes_finite())
        || spot.val() <= 0.0
        || expiry.val() < 0.0
        || option_types.is_some_and(|ots| ots.len() != strikes.len())
    {
        return Err(TimeChangedSatoError::InvalidInput(
            "COS requires finite inputs, spot > 0, expiry >= 0, and matching option_types length",
        ));
    }
    for &k in strikes {
        if !k.all_lanes_finite() || k.val() <= 0.0 {
            return Err(TimeChangedSatoError::InvalidInput(
                "COS strikes must be finite and strictly positive",
            ));
        }
    }
    let zero_bounds = MomentCertifiedCosBounds {
        lower_a: T::zero(),
        upper_b: T::zero(),
        markov_half_width: T::zero(),
        certified_half_width: T::zero(),
        n_terms: 0,
        terminal_cf_modulus: 0.0,
    };
    if strikes.is_empty() {
        return Ok(MomentCertifiedCosReport {
            prices: Vec::new(),
            bounds: zero_bounds,
        });
    }
    let ot_at = |idx: usize| option_types.map_or(option_type, |ots| ots[idx]);
    if expiry.val() == 0.0 {
        let prices = strikes
            .iter()
            .enumerate()
            .map(|(idx, &k)| crate::intrinsic_value(spot, k, ot_at(idx)))
            .collect();
        return Ok(MomentCertifiedCosReport {
            prices,
            bounds: zero_bounds,
        });
    }
    let (c1, c2, c4) = cumulants;
    if ![c1, c2, c4].iter().all(|x| x.all_lanes_finite()) || c2.val() < 0.0 {
        return Err(TimeChangedSatoError::InvalidModel("invalid COS cumulants"));
    }
    if c2.val() <= 1e-18 {
        let sigma = gaussian_diffusion_vol.unwrap_or(T::zero());
        let prices = if let Some(ots) = option_types {
            let fwd = spot * ((rate - div_yield) * expiry).exp();
            let df_r = (-rate * expiry).exp();
            if !fwd.all_lanes_finite()
                || !df_r.all_lanes_finite()
                || !sigma.all_lanes_finite()
                || sigma.val() < 0.0
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "invalid zero-variance COS inputs",
                ));
            }
            let mut out = Vec::with_capacity(strikes.len());
            for (&k, &ot) in strikes.iter().zip(ots.iter()) {
                let p = ql_vol::black76_price(fwd, k, sigma, expiry, df_r, ot.is_call());
                if !p.all_lanes_finite() {
                    return Err(TimeChangedSatoError::NumericalFailure(
                        "non-finite zero-variance COS price",
                    ));
                }
                out.push(p);
            }
            out
        } else {
            crate::fft::gaussian_strip(spot, strikes, rate, div_yield, expiry, option_type, sigma)?
        };
        return Ok(MomentCertifiedCosReport {
            prices,
            bounds: zero_bounds,
        });
    }
    let (markov_hw, width) = certified_cos_half_width(c2, c4, cfg);
    let (mut a, mut b) = (T::zero(), T::zero());
    for &k in strikes {
        let center = (spot / k).ln() + c1;
        a = a.min_val(center - width);
        b = b.max_val(center + width);
    }
    let w = b - a;
    if !w.all_lanes_finite() || w.val() <= 1e-15 {
        return Err(TimeChangedSatoError::NumericalFailure(
            "degenerate COS truncation interval",
        ));
    }
    let n_terms = if let Some(fixed) = cfg.fixed_terms {
        fixed
    } else {
        let ratio = (w.val() / (2.0 * width.val())).max(1.0);
        let mut n = ((cfg.min_terms as f64 * ratio).ceil() as usize)
            .max(cfg.min_terms)
            .min(cfg.max_terms);
        while n < cfg.max_terms {
            let u_p = T::from_f64((n - 1) as f64 * std::f64::consts::PI / w.val());
            let (pr, pi) = cf_eval(u_p)?;
            let u_v = u_p.val();
            if pr.val().hypot(pi.val()) * (2.0 / (w.val() * (1.0 + u_v * u_v)))
                <= cfg.series_tolerance
            {
                break;
            }
            n = (n * 2).min(cfg.max_terms);
        }
        n
    };
    let mut terms = Vec::with_capacity(n_terms);
    let mut last_mod = 0.0_f64;
    for n in 0..n_terms {
        let u = T::from_f64(n as f64 * std::f64::consts::PI) / w;
        let (pr, pi) = cf_eval(u)?;
        if !pr.all_lanes_finite() || !pi.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite COS characteristic function sample",
            ));
        }
        if n + 1 == n_terms {
            last_mod = pr.val().hypot(pi.val());
        }
        let cw = cos_coeff_put(a, b, n, u) * if n == 0 { 0.5 } else { 1.0 };
        terms.push((u, pr * cw, pi * cw));
    }
    let df_r = (-rate * expiry).exp();
    let spot_df_q = spot * (-div_yield * expiry).exp();
    let mut prices = Vec::with_capacity(strikes.len());
    for (idx, &k) in strikes.iter().enumerate() {
        let x0 = (spot / k).ln();
        let delta = T::from_f64(std::f64::consts::PI) * (x0 - a) / w;
        let (d_re, d_im) = (delta.cos(), delta.sin());
        let (mut ph_re, mut ph_im, mut sum) = (T::one(), T::zero(), T::zero());
        for (n, &(u, cr, ci)) in terms.iter().enumerate() {
            if n != 0 {
                if n % 64 == 0 {
                    let phase = u * (x0 - a);
                    ph_re = phase.cos();
                    ph_im = phase.sin();
                } else {
                    let next_re = ph_re * d_re - ph_im * d_im;
                    ph_im = ph_re * d_im + ph_im * d_re;
                    ph_re = next_re;
                }
            }
            sum += cr * ph_re - ci * ph_im;
        }
        let put = k * df_r * sum;
        let price = if ot_at(idx).is_call() {
            put + spot_df_q - k * df_r
        } else {
            put
        };
        if !price.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite COS option price",
            ));
        }
        prices.push(price);
    }
    Ok(MomentCertifiedCosReport {
        prices,
        bounds: MomentCertifiedCosBounds {
            lower_a: a,
            upper_b: b,
            markov_half_width: markov_hw,
            certified_half_width: width,
            n_terms,
            terminal_cf_modulus: last_mod,
        },
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cos_price_strip_simd_f64<F>(
    spot: f64,
    strikes: &[f64],
    option_types: &[OptionType],
    rate: f64,
    div_yield: f64,
    expiry: f64,
    cumulants: (f64, f64, f64),
    cfg: &MomentCertifiedCosConfig,
    cf_simd: F,
) -> Result<(Vec<f64>, MomentCertifiedCosBounds<f64>), TimeChangedSatoError>
where
    F: Fn(F64x8) -> (F64x8, F64x8),
{
    cfg.validate()?;
    if ![spot, rate, div_yield, expiry]
        .iter()
        .all(|x| x.is_finite())
        || spot <= 0.0
        || expiry < 0.0
        || strikes.len() != option_types.len()
    {
        return Err(TimeChangedSatoError::InvalidInput(
            "invalid SIMD COS inputs",
        ));
    }
    for &k in strikes {
        if !k.is_finite() || k <= 0.0 {
            return Err(TimeChangedSatoError::InvalidInput(
                "strikes must be finite and positive",
            ));
        }
    }
    let zero_bounds = MomentCertifiedCosBounds {
        lower_a: 0.0,
        upper_b: 0.0,
        markov_half_width: 0.0,
        certified_half_width: 0.0,
        n_terms: 0,
        terminal_cf_modulus: 0.0,
    };
    if strikes.is_empty() {
        return Ok((Vec::new(), zero_bounds));
    }
    if expiry == 0.0 {
        let prices = strikes
            .iter()
            .zip(option_types.iter())
            .map(|(&k, &ot)| crate::intrinsic_value(spot, k, ot))
            .collect();
        return Ok((prices, zero_bounds));
    }
    let (c1, c2, c4) = cumulants;
    if ![c1, c2, c4].iter().all(|x| x.is_finite()) || c2 < 0.0 {
        return Err(TimeChangedSatoError::InvalidModel(
            "invalid SIMD COS cumulants",
        ));
    }
    if c2 <= 1e-18 {
        let fwd = spot * ((rate - div_yield) * expiry).exp();
        let df_r = (-rate * expiry).exp();
        if !fwd.is_finite() || !df_r.is_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite zero-variance SIMD COS forward or discount",
            ));
        }
        let mut prices = Vec::with_capacity(strikes.len());
        for (&k, &ot) in strikes.iter().zip(option_types.iter()) {
            let p = ql_vol::black76_price(fwd, k, 0.0, expiry, df_r, ot.is_call());
            if !p.is_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite zero-variance SIMD COS price",
                ));
            }
            prices.push(p);
        }
        return Ok((prices, zero_bounds));
    }
    let (markov_hw, width) = certified_cos_half_width(c2, c4, cfg);
    let (mut a, mut b) = (0.0_f64, 0.0_f64);
    for &k in strikes {
        let center = (spot / k).ln() + c1;
        a = a.min(center - width);
        b = b.max(center + width);
    }
    let w = b - a;
    if !w.is_finite() || w <= 1e-15 {
        return Err(TimeChangedSatoError::NumericalFailure(
            "degenerate COS truncation interval",
        ));
    }
    let n_raw = if let Some(fixed) = cfg.fixed_terms {
        fixed
    } else {
        let ratio = (w / (2.0 * width)).max(1.0);
        let mut n = ((cfg.min_terms as f64 * ratio).ceil() as usize)
            .max(cfg.min_terms)
            .min(cfg.max_terms);
        while n < cfg.max_terms {
            let u_p = (n - 1) as f64 * std::f64::consts::PI / w;
            let (pr, pi) = cf_simd(F64x8::splat(u_p));
            if pr.to_array()[0].hypot(pi.to_array()[0]) * (2.0 / (w * (1.0 + u_p * u_p)))
                <= cfg.series_tolerance
            {
                break;
            }
            n = (n * 2).min(cfg.max_terms);
        }
        n
    };
    let n_blocks = n_raw.div_ceil(8);
    let du = std::f64::consts::PI / w;
    let d_cut = b.min(0.0);
    let active_put = d_cut > a;
    let (exp_c, exp_d, d_minus_a, two_over_w) = (a.exp(), d_cut.exp(), d_cut - a, 2.0 / w);

    let mut c_re_blocks = Vec::with_capacity(n_blocks);
    let mut c_im_blocks = Vec::with_capacity(n_blocks);
    let lane_offsets = F64x8::from_array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let mut last_mod = 0.0_f64;

    for blk in 0..n_blocks {
        let base_n = blk * 8;
        let u = (F64x8::splat(base_n as f64) + lane_offsets) * F64x8::splat(du);
        let (pr, pi) = cf_simd(u);
        let coeff = if !active_put {
            F64x8::splat(0.0)
        } else {
            let (sin_a, cos_a) = simd_sin_cos(u * F64x8::splat(d_minus_a));
            let safe_u = if blk == 0 {
                let mut u_arr = u.to_array();
                u_arr[0] = 1.0;
                F64x8::from_array(u_arr)
            } else {
                u
            };
            let mut psi = sin_a / safe_u;
            if blk == 0 {
                let mut p_arr = psi.to_array();
                p_arr[0] = d_minus_a;
                psi = F64x8::from_array(p_arr);
            }
            let chi = (F64x8::splat(exp_d) * (cos_a + u * sin_a) - F64x8::splat(exp_c))
                / (F64x8::splat(1.0) + u * u);
            (psi - chi) * F64x8::splat(two_over_w)
        };
        let mut w_arr = [1.0_f64; 8];
        if blk == 0 {
            w_arr[0] = 0.5;
        }
        if base_n + 8 > n_raw {
            for (lane, slot) in w_arr.iter_mut().enumerate() {
                if base_n + lane >= n_raw {
                    *slot = 0.0;
                }
            }
        }
        if base_n < n_raw && n_raw <= base_n + 8 {
            let lane = n_raw - 1 - base_n;
            last_mod = pr.to_array()[lane].hypot(pi.to_array()[lane]);
        }
        let cw = coeff * F64x8::from_array(w_arr);
        let (cr, ci) = (pr * cw, pi * cw);
        if cr.to_array().iter().any(|x| !x.is_finite())
            || ci.to_array().iter().any(|x| !x.is_finite())
        {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite SIMD COS coefficient",
            ));
        }
        c_re_blocks.push(cr);
        c_im_blocks.push(ci);
    }

    let df_r = (-rate * expiry).exp();
    let spot_df_q = spot * (-div_yield * expiry).exp();
    let mut prices = Vec::with_capacity(strikes.len());
    for (&k, &opt_type) in strikes.iter().zip(option_types.iter()) {
        let delta = du * ((spot / k).ln() - a);
        let (step_sin, step_cos) = (8.0 * delta).sin_cos();
        let (step_re, step_im) = (F64x8::splat(step_cos), F64x8::splat(step_sin));
        let (mut ph_im, mut ph_re) = simd_sin_cos(lane_offsets * F64x8::splat(delta));
        let mut acc = F64x8::splat(0.0);
        for blk in 0..n_blocks {
            if blk != 0 {
                if blk % 8 == 0 {
                    let theta =
                        (F64x8::splat((blk * 8) as f64) + lane_offsets) * F64x8::splat(delta);
                    let (s, c) = simd_sin_cos(theta);
                    ph_re = c;
                    ph_im = s;
                } else {
                    let next_re = ph_re * step_re - ph_im * step_im;
                    ph_im = ph_re * step_im + ph_im * step_re;
                    ph_re = next_re;
                }
            }
            acc += c_re_blocks[blk] * ph_re - c_im_blocks[blk] * ph_im;
        }
        let put = k * df_r * acc.reduce_sum();
        let price = if opt_type.is_call() {
            put + spot_df_q - k * df_r
        } else {
            put
        };
        if !price.is_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite SIMD COS option price",
            ));
        }
        prices.push(price);
    }
    Ok((
        prices,
        MomentCertifiedCosBounds {
            lower_a: a,
            upper_b: b,
            markov_half_width: markov_hw,
            certified_half_width: width,
            n_terms: n_raw,
            terminal_cf_modulus: last_mod,
        },
    ))
}

/// Price European options under any stationary [`LevyModel`] with Junike–Pankrashkin (2022)
/// moment-certified COS bounds.
#[allow(clippy::too_many_arguments)]
pub fn try_cos_levy_certified_price_strip<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    cfg: &MomentCertifiedCosConfig,
) -> Result<MomentCertifiedCosReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if model.exponential_moment_is_finite(1.0)? == Some(false) {
            return Err(TimeChangedSatoError::MomentStripViolated(
                "Levy model lacks finite first exponential stock moment",
            ));
        }
        let comp = model.martingale_compensator();
        let cum = model.cumulants(rate, div_yield, expiry);
        let drift = rate - div_yield + comp;
        cos_price_strip_from_cf(
            spot,
            strikes,
            option_type,
            None,
            rate,
            div_yield,
            expiry,
            cum,
            model.gaussian_diffusion_vol(),
            cfg,
            |u| {
                let (re, im) = model.char_exponent(u);
                let amp = (re * expiry).exp();
                let ph = (im + u * drift) * expiry;
                Ok((amp * ph.cos(), amp * ph.sin()))
            },
        )
    })
}

/// Price European options under a self-decomposable [`SatoProcess`] via moment-certified COS.
#[allow(clippy::too_many_arguments)]
pub fn try_cos_sato_price_strip<T: Real, L: LevyModel<T>>(
    model: &SatoProcess<T, L>,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    cfg: &MomentCertifiedCosConfig,
) -> Result<MomentCertifiedCosReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        model.validate_at_expiry(expiry)?;
        if expiry.val() == 0.0 {
            return cos_price_strip_from_cf(
                spot,
                strikes,
                option_type,
                None,
                rate,
                div_yield,
                expiry,
                (T::zero(), T::zero(), T::zero()),
                None,
                cfg,
                |_| Ok((T::one(), T::zero())),
            );
        }
        let (c1, c2, _, c4) = model.cumulants(rate, div_yield, expiry)?;
        let s = model.time_scale(expiry);
        let omega = -model.base.char_exponent_shifted(T::zero(), s).0;
        let drift = (rate - div_yield) * expiry + omega;
        let gvol = model
            .base
            .gaussian_diffusion_vol()
            .map(|sig| sig * (s / expiry.sqrt()));
        cos_price_strip_from_cf(
            spot,
            strikes,
            option_type,
            None,
            rate,
            div_yield,
            expiry,
            (c1, c2, c4),
            gvol,
            cfg,
            |u| {
                let (re_psi, im_psi) = model.base.char_exponent(s * u);
                let amp = re_psi.exp();
                let ph = im_psi + u * drift;
                Ok((amp * ph.cos(), amp * ph.sin()))
            },
        )
    })
}

/// Primal 8-lane `F64x8` SIMD moment-certified COS strip pricer for [`SatoProcess`].
#[allow(clippy::too_many_arguments)]
pub fn try_cos_sato_price_strip_simd<L: LevyModel<f64>>(
    model: &SatoProcess<f64, L>,
    spot: f64,
    strikes: &[f64],
    option_types: &[OptionType],
    rate: f64,
    div_yield: f64,
    expiry: f64,
    cfg: &MomentCertifiedCosConfig,
) -> Result<(Vec<f64>, MomentCertifiedCosBounds<f64>), TimeChangedSatoError> {
    model.validate_at_expiry(expiry)?;
    let (c1, c2, _, c4) = model.cumulants(rate, div_yield, expiry)?;
    let t_gamma = expiry.powf(model.gamma);
    let omega_t = -model.base.char_exponent_shifted(0.0, t_gamma).0;
    cos_price_strip_simd_f64(
        spot,
        strikes,
        option_types,
        rate,
        div_yield,
        expiry,
        (c1, c2, c4),
        cfg,
        |u| model.marginal_cf_simd(u, rate, div_yield, expiry, omega_t, t_gamma),
    )
}

// ============================================================================
// 4. Shared Exotic Specs & Multi-Period Inhomogeneous Sato PROJ Exotics
// ============================================================================

/// Discrete barrier contract structure for Sato `BPROJ` and TCLP `CTMC-BPROJ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BarrierBermudanKind<T: Real = f64> {
    /// No barrier (pure discrete European or Bermudan option).
    None,
    /// Discrete Down-and-Out barrier ($S_{t_m} \le H$ knocks out).
    DownAndOut { barrier: T },
    /// Discrete Down-and-In barrier ($S_{t_m} \le H$ knocks in).
    DownAndIn { barrier: T },
    /// Discrete Up-and-Out barrier ($S_{t_m} \ge H$ knocks out).
    UpAndOut { barrier: T },
    /// Discrete Up-and-In barrier ($S_{t_m} \ge H$ knocks in).
    UpAndIn { barrier: T },
}

/// Exercise style for barrier/Bermudan `BPROJ` and `CTMC-BPROJ` engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExerciseStyle {
    /// Exercise only at maturity $T$.
    European,
    /// Bermudan early exercise permitted on all monitoring dates $t_1, \dots, t_M$.
    Bermudan,
}

/// Specification for multi-period discrete barrier and/or Bermudan valuation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarrierBermudanSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub expiry: T,
    pub option_type: OptionType,
    pub barrier_kind: BarrierBermudanKind<T>,
    pub exercise_style: ExerciseStyle,
    pub monitoring_dates: usize,
    pub grid_power: usize,
}

/// Valuation report for [`price_sato_bproj_barrier_bermudan`] and
/// [`super::price_tclp_ctmc_bproj_barrier_bermudan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarrierBermudanReport<T: Real = f64> {
    pub price: T,
    pub grid_spacing: T,
    pub basis_size: usize,
    pub max_step_mass_error: T,
    pub max_step_martingale_error: T,
}

/// Contract payoff structure for forward-start and cliquet (ratchet) valuation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ForwardStartCliquetKind<T: Real = f64> {
    /// Forward-start option fixing strike $\kappa S_{t_{\text{start}}}$ at $t_{\text{start}} \in [0, T)$.
    ForwardStart {
        t_start: T,
        relative_strike: T,
        option_type: OptionType,
        spot_proportional: bool,
    },
    /// Locally/globally capped & floored cliquet paying
    /// $\text{notional}\cdot\min(\max(\sum_{m=1}^M \operatorname{clip}(S_{t_m}/S_{t_{m-1}} - 1, l_f, l_c), g_f), g_c)$.
    Cliquet {
        reset_dates: usize,
        local_floor: T,
        local_cap: T,
        global_floor: T,
        global_cap: Option<T>,
        notional: T,
    },
}

/// Specification for Sato and TCLP forward-start / cliquet valuation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardStartCliquetSpec<T: Real = f64> {
    pub spot: T,
    pub rate: T,
    pub div_yield: T,
    pub expiry: T,
    pub kind: ForwardStartCliquetKind<T>,
    pub grid_power: usize,
}

/// Valuation report for [`price_sato_forward_start_cliquet`] and
/// [`super::price_tclp_forward_start_cliquet`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardStartCliquetReport<T: Real = f64> {
    pub price: T,
    pub basis_size: usize,
    pub prob_mass_error: T,
}

pub(crate) struct ParsedBarrierInfo<T: Real> {
    pub(crate) barrier: T,
    pub(crate) is_down: bool,
    pub(crate) is_knock_in: bool,
}

pub(crate) fn validate_barrier_bermudan_spec<T: Real>(
    spec: &BarrierBermudanSpec<T>,
) -> Result<(usize, Option<ParsedBarrierInfo<T>>), TimeChangedSatoError> {
    if !(5..=14).contains(&spec.grid_power) {
        return Err(TimeChangedSatoError::InvalidInput(
            "grid_power must be in 5..=14",
        ));
    }
    if [
        spec.spot,
        spec.strike,
        spec.rate,
        spec.div_yield,
        spec.expiry,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
        || spec.spot.val() <= 0.0
        || spec.strike.val() <= 0.0
        || spec.expiry.val() <= 0.0
    {
        return Err(TimeChangedSatoError::InvalidInput(
            "spot, strike, expiry must be finite and strictly positive",
        ));
    }
    if spec.monitoring_dates == 0 || spec.monitoring_dates > 10_000 {
        return Err(TimeChangedSatoError::InvalidInput(
            "monitoring_dates must be in 1..=10000",
        ));
    }
    let barrier_info = match spec.barrier_kind {
        BarrierBermudanKind::None => None,
        BarrierBermudanKind::DownAndOut { barrier } => Some(ParsedBarrierInfo {
            barrier,
            is_down: true,
            is_knock_in: false,
        }),
        BarrierBermudanKind::DownAndIn { barrier } => Some(ParsedBarrierInfo {
            barrier,
            is_down: true,
            is_knock_in: true,
        }),
        BarrierBermudanKind::UpAndOut { barrier } => Some(ParsedBarrierInfo {
            barrier,
            is_down: false,
            is_knock_in: false,
        }),
        BarrierBermudanKind::UpAndIn { barrier } => Some(ParsedBarrierInfo {
            barrier,
            is_down: false,
            is_knock_in: true,
        }),
    };
    if let Some(ref info) = barrier_info
        && (!info.barrier.all_lanes_finite() || info.barrier.val() <= 0.0)
    {
        return Err(TimeChangedSatoError::InvalidInput(
            "barrier level must be finite and strictly positive",
        ));
    }
    Ok((1usize << spec.grid_power, barrier_info))
}

pub(crate) fn validate_fwd_cliquet_spec<T: Real>(
    spec: &ForwardStartCliquetSpec<T>,
) -> Result<usize, TimeChangedSatoError> {
    if !(6..=14).contains(&spec.grid_power) {
        return Err(TimeChangedSatoError::InvalidInput(
            "grid_power must be in 6..=14",
        ));
    }
    if [spec.spot, spec.rate, spec.div_yield, spec.expiry]
        .iter()
        .any(|x| !x.all_lanes_finite())
        || spec.spot.val() <= 0.0
        || spec.expiry.val() <= 0.0
    {
        return Err(TimeChangedSatoError::InvalidInput(
            "spot and expiry must be finite and positive",
        ));
    }
    match spec.kind {
        ForwardStartCliquetKind::ForwardStart {
            t_start,
            relative_strike,
            ..
        } => {
            if !t_start.all_lanes_finite()
                || !relative_strike.all_lanes_finite()
                || t_start.val() < 0.0
                || t_start.val() >= spec.expiry.val()
                || relative_strike.val() <= 0.0
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "ForwardStart requires 0 <= t_start < expiry and relative_strike > 0",
                ));
            }
        }
        ForwardStartCliquetKind::Cliquet {
            reset_dates,
            local_floor,
            local_cap,
            global_floor,
            global_cap,
            notional,
        } => {
            if reset_dates == 0 || reset_dates > 10_000 {
                return Err(TimeChangedSatoError::InvalidInput(
                    "Cliquet reset_dates must be in 1..=10000",
                ));
            }
            if [local_floor, local_cap, global_floor, notional]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || local_floor.val() <= -1.0
                || local_cap.val() <= local_floor.val()
                || notional.val() <= 0.0
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "Cliquet requires -1 < local_floor < local_cap and notional > 0",
                ));
            }
            if let Some(gc) = global_cap
                && (!gc.all_lanes_finite() || gc.val() < global_floor.val())
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "Cliquet global_cap must be finite and >= global_floor",
                ));
            }
        }
    }
    Ok(1usize << spec.grid_power)
}

pub(crate) struct AlignedBarrierGrid<T: Real> {
    pub(crate) k_basis: usize,
    pub(crate) n0: usize,
    pub(crate) cap_radius: usize,
    pub(crate) dx: T,
    n_split: usize,
    subgrid_delta_h: Option<T>,
    pub(crate) theta_left_m: Vec<T>,
    pub(crate) theta_right_m: Vec<T>,
}

impl<T: Real> AlignedBarrierGrid<T> {
    pub(crate) fn build(
        spec: &BarrierBermudanSpec<T>,
        k_basis: usize,
        phys_alpha: T,
        barrier_opt: Option<T>,
    ) -> Self {
        let n0 = k_basis / 2;
        let log_k = (spec.strike / spec.spot).ln();
        let h_opt = barrier_opt.map(|b| (b / spec.spot).ln());
        let h_abs = h_opt.map_or(T::zero(), |h| if h.val() >= 0.0 { h } else { -h });
        let log_k_abs = if log_k.val() >= 0.0 { log_k } else { -log_k };
        let alpha = phys_alpha
            .max_val(h_abs * 2.2)
            .max_val(log_k_abs * 2.2)
            .max_val(T::from_f64(0.6));
        let dx0 = alpha * (2.3 / k_basis as f64);
        let (dx, n_h_opt) = if let Some(h) = h_opt {
            let abs_h_val = h.val().abs();
            if abs_h_val >= dx0.val()
                || (abs_h_val > 1e-12 && (n0 as f64) * abs_h_val >= 0.85 * alpha.val())
            {
                let m_h = ((abs_h_val / dx0.val()).floor() as usize)
                    .max(1)
                    .min(k_basis / 3);
                let abs_h = if h.val() >= 0.0 { h } else { -h };
                let n_h = if h.val() >= 0.0 { n0 + m_h } else { n0 - m_h };
                (abs_h / m_h as f64, Some(n_h))
            } else {
                (dx0, None)
            }
        } else {
            (dx0, None)
        };
        let cap_radius = ((k_basis * 3) / 8).max(4).min(n0 - 1);
        let (mut theta_left_m, mut theta_right_m) =
            (vec![T::zero(); k_basis], vec![T::zero(); k_basis]);
        let (neg_big, pos_big) = (T::from_f64(-8.0), T::from_f64(8.0));
        for j in 0..k_basis {
            if j.abs_diff(n0) > cap_radius {
                continue;
            }
            let x_j = dx * ((j as isize - n0 as isize) as f64);
            if let Some(h) = h_opt {
                let u_h = if let Some(nh) = n_h_opt {
                    T::from_f64((nh as isize - j as isize) as f64)
                } else {
                    (h - x_j) / dx
                };
                theta_left_m[j] = cubic_clipped_vanilla_inner_product(
                    spec.spot,
                    spec.strike,
                    x_j,
                    dx,
                    spec.option_type,
                    neg_big,
                    u_h,
                );
                theta_right_m[j] = cubic_clipped_vanilla_inner_product(
                    spec.spot,
                    spec.strike,
                    x_j,
                    dx,
                    spec.option_type,
                    u_h,
                    pos_big,
                );
            } else {
                theta_left_m[j] = cubic_clipped_vanilla_inner_product(
                    spec.spot,
                    spec.strike,
                    x_j,
                    dx,
                    spec.option_type,
                    neg_big,
                    pos_big,
                );
            }
        }
        let n_split = if let Some(h) = h_opt {
            n_h_opt.unwrap_or_else(|| {
                ((n0 as f64 + (h / dx).val()).round() as isize).clamp(3, k_basis as isize - 4)
                    as usize
            })
        } else {
            n0
        };
        let subgrid_delta_h = if let (Some(h), None) = (h_opt, n_h_opt) {
            Some(h / dx - T::from_f64((n_split as isize - n0 as isize) as f64))
        } else {
            None
        };
        Self {
            k_basis,
            n0,
            cap_radius,
            dx,
            n_split,
            subgrid_delta_h,
            theta_left_m,
            theta_right_m,
        }
    }

    pub(crate) fn split_quadrature(&self, v_left: &[T], v_right: &[T]) -> Vec<T> {
        let mut theta = vec![T::zero(); self.k_basis];
        accumulate_onesided_cubic_quadrature(&v_left[..=self.n_split], 0, self.k_basis, &mut theta);
        accumulate_onesided_cubic_quadrature(
            &v_right[self.n_split..],
            self.n_split,
            self.k_basis,
            &mut theta,
        );
        if let Some(delta_h) = self.subgrid_delta_h {
            let j_lo = self.n_split.saturating_sub(3);
            let j_hi = (self.n_split + 3).min(self.k_basis - 1);
            let (mut u_q, mut diff_w) = ([T::zero(); 5], [T::zero(); 5]);
            for q in 0..5 {
                let u = delta_h * GL5_UNIT_NODES[q];
                u_q[q] = u;
                let (u1, u2, u3) = (u + T::one(), u + T::from_f64(2.0), u + T::from_f64(3.0));
                let vl = v_left[self.n_split - 3] * (u * u1 * u2 * (-1.0 / 6.0))
                    + v_left[self.n_split - 2] * (u * u1 * u3 * 0.5)
                    + v_left[self.n_split - 1] * (u * u2 * u3 * (-0.5))
                    + v_left[self.n_split] * (u1 * u2 * u3 * (1.0 / 6.0));
                let (m1, m2, m3) = (u - T::one(), u - T::from_f64(2.0), u - T::from_f64(3.0));
                let vr = v_right[self.n_split] * (m1 * m2 * m3 * (-1.0 / 6.0))
                    + v_right[self.n_split + 1] * (u * m2 * m3 * 0.5)
                    + v_right[self.n_split + 2] * (u * m1 * m3 * (-0.5))
                    + v_right[self.n_split + 3] * (u * m1 * m2 * (1.0 / 6.0));
                diff_w[q] = (vl - vr) * (delta_h * GL5_UNIT_WEIGHTS[q]);
            }
            for (j, slot) in theta.iter_mut().enumerate().take(j_hi + 1).skip(j_lo) {
                let d = T::from_f64((j as isize - self.n_split as isize) as f64);
                let mut corr = T::zero();
                for q in 0..5 {
                    corr += diff_w[q] * eval_cubic_bspline(u_q[q] - d);
                }
                *slot += corr;
            }
        }
        theta
    }

    pub(crate) fn full_quadrature(&self, v: &[T]) -> Vec<T> {
        let mut theta = vec![T::zero(); self.k_basis];
        accumulate_onesided_cubic_quadrature(v, 0, self.k_basis, &mut theta);
        theta
    }

    pub(crate) fn apply_bermudan_exercise(
        &self,
        v: &mut [T],
        spot: T,
        strike: T,
        option_type: OptionType,
    ) {
        for (j, slot) in v.iter_mut().enumerate() {
            if j.abs_diff(self.n0) > self.cap_radius {
                *slot = T::zero();
                continue;
            }
            let s_j = spot * (self.dx * ((j as isize - self.n0 as isize) as f64)).exp();
            *slot = slot.max_val(crate::intrinsic_value(s_j, strike, option_type));
        }
    }

    pub(crate) fn run_bproj_rollback<F>(
        &self,
        spec: &BarrierBermudanSpec<T>,
        barrier_info: Option<&ParsedBarrierInfo<T>>,
        m0: usize,
        s0: usize,
        mut propagate_pair: F,
    ) -> Result<T, TimeChangedSatoError>
    where
        F: FnMut(
            usize,
            &[Vec<T>],
            Option<&[Vec<T>]>,
        ) -> Result<(Vec<Vec<T>>, Option<Vec<Vec<T>>>), TimeChangedSatoError>,
    {
        let m_steps = spec.monitoring_dates;
        let is_berm = spec.exercise_style == ExerciseStyle::Bermudan;
        let zero_vec = vec![T::zero(); self.k_basis];
        match barrier_info {
            None => {
                let (mut states, _) =
                    propagate_pair(m_steps, &vec![self.theta_left_m.clone(); m0], None)?;
                for step in (1..m_steps).rev() {
                    let mut next = Vec::with_capacity(m0);
                    for v_s in &mut states {
                        if is_berm {
                            self.apply_bermudan_exercise(
                                v_s,
                                spec.spot,
                                spec.strike,
                                spec.option_type,
                            );
                        }
                        next.push(self.full_quadrature(v_s));
                    }
                    states = propagate_pair(step, &next, None)?.0;
                }
                Ok(states[s0][self.n0])
            }
            Some(ParsedBarrierInfo {
                is_down,
                is_knock_in: false,
                ..
            }) => {
                let th_m = if *is_down {
                    &self.theta_right_m
                } else {
                    &self.theta_left_m
                };
                let (mut states, _) = propagate_pair(m_steps, &vec![th_m.clone(); m0], None)?;
                for step in (1..m_steps).rev() {
                    let mut next = Vec::with_capacity(m0);
                    for v_s in &mut states {
                        if is_berm {
                            self.apply_bermudan_exercise(
                                v_s,
                                spec.spot,
                                spec.strike,
                                spec.option_type,
                            );
                        }
                        next.push(if *is_down {
                            self.split_quadrature(&zero_vec, v_s)
                        } else {
                            self.split_quadrature(v_s, &zero_vec)
                        });
                    }
                    states = propagate_pair(step, &next, None)?.0;
                }
                Ok(states[s0][self.n0])
            }
            Some(ParsedBarrierInfo {
                is_down,
                is_knock_in: true,
                ..
            }) => {
                let theta_van_m: Vec<T> = self
                    .theta_left_m
                    .iter()
                    .zip(self.theta_right_m.iter())
                    .map(|(&l, &r)| l + r)
                    .collect();
                let th_b = if *is_down {
                    &self.theta_left_m
                } else {
                    &self.theta_right_m
                };
                let (mut v_ki, v_van_opt) = propagate_pair(
                    m_steps,
                    &vec![th_b.clone(); m0],
                    Some(&vec![theta_van_m; m0]),
                )?;
                let mut v_van = v_van_opt.expect("vanilla batch requested");
                for step in (1..m_steps).rev() {
                    if is_berm {
                        for v_s in &mut v_van {
                            self.apply_bermudan_exercise(
                                v_s,
                                spec.spot,
                                spec.strike,
                                spec.option_type,
                            );
                        }
                    }
                    let next_ki: Vec<Vec<T>> = (0..m0)
                        .map(|s| {
                            if *is_down {
                                self.split_quadrature(&v_van[s], &v_ki[s])
                            } else {
                                self.split_quadrature(&v_ki[s], &v_van[s])
                            }
                        })
                        .collect();
                    let next_van_opt = (step > 1).then(|| {
                        v_van
                            .iter()
                            .map(|v_s| self.split_quadrature(v_s, v_s))
                            .collect::<Vec<_>>()
                    });
                    let (ki_out, van_out) =
                        propagate_pair(step, &next_ki, next_van_opt.as_deref())?;
                    v_ki = ki_out;
                    if let Some(vo) = van_out {
                        v_van = vo;
                    }
                }
                Ok(v_ki[s0][self.n0])
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn integrate_forward_start_proj_payoff<T: Real>(
    cf_samples: &[(T, T)],
    x_min: T,
    dx: T,
    spot: T,
    rate: T,
    div_yield: T,
    t_start: T,
    expiry: T,
    relative_strike: T,
    option_type: OptionType,
    spot_proportional: bool,
) -> Result<ForwardStartCliquetReport<T>, TimeChangedSatoError> {
    let k_basis = cf_samples.len() / 2;
    let delta = expiry - t_start;
    let expected_exp = ((rate - div_yield) * delta).exp();
    let (betas, mass_err, _) = project_cubic_from_cf(cf_samples, x_min, dx, expected_exp)?;
    let (neg_big, pos_big) = (T::from_f64(-8.0), T::from_f64(8.0));
    let j_lim = if option_type.is_call() {
        ((k_basis * 7) / 8).max(4).min(k_basis)
    } else {
        k_basis
    };
    let mut sum = T::zero();
    for (j, &b_j) in betas.iter().enumerate().take(j_lim) {
        sum += b_j
            * cubic_clipped_vanilla_inner_product(
                T::one(),
                relative_strike,
                x_min + dx * j as f64,
                dx,
                option_type,
                neg_big,
                pos_big,
            );
    }
    let scale = if spot_proportional {
        spot * (-div_yield * t_start).exp() * (-rate * delta).exp()
    } else {
        spot * (-rate * expiry).exp()
    };
    let price = scale * dx * sum;
    if !price.all_lanes_finite() {
        return Err(TimeChangedSatoError::NumericalFailure(
            "non-finite forward-start PROJ price",
        ));
    }
    Ok(ForwardStartCliquetReport {
        price,
        basis_size: k_basis,
        prob_mass_error: mass_err,
    })
}

/// Price discrete barrier and/or Bermudan options under an inhomogeneous self-decomposable
/// [`SatoProcess`] via cubic B-spline `BPROJ` FFT sweeps in $O(M K \log K)$.
pub fn price_sato_bproj_barrier_bermudan<T: Real, L: LevyModel<T>>(
    model: &SatoProcess<T, L>,
    spec: &BarrierBermudanSpec<T>,
) -> Result<BarrierBermudanReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (k_basis, barrier_info) = validate_barrier_bermudan_spec(spec)?;
        model.validate_at_expiry(spec.expiry)?;
        let m_steps = spec.monitoring_dates;
        let dt = spec.expiry / m_steps as f64;
        let (c1_t, c2_t, _, c4_t) = model.cumulants(spec.rate, spec.div_yield, spec.expiry)?;
        if c2_t.val() <= 1e-18 {
            return Err(TimeChangedSatoError::InvalidModel(
                "Sato BPROJ requires strictly positive variance",
            ));
        }
        let c1_abs = (c1_t * c1_t + T::from_f64(1e-16)).sqrt();
        let width_t = proj_cumulant_half_width(c1_t, c2_t, c4_t)? + c1_abs;
        let grid = AlignedBarrierGrid::build(
            spec,
            k_basis,
            width_t,
            barrier_info.as_ref().map(|b| b.barrier),
        );
        let n_fft = 2 * k_basis;
        let z_min = -grid.dx * (grid.n0 as f64);
        let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / grid.dx;
        let df_dt = (-spec.rate * dt).exp();
        let expected_exp_dt = ((spec.rate - spec.div_yield) * dt).exp();
        let (mut max_mass_err, mut max_mart_err) = (T::zero(), T::zero());

        let build_step_symbol = |step_m: usize,
                                 max_me: &mut T,
                                 max_marte: &mut T|
         -> Result<Vec<(T, T)>, TimeChangedSatoError> {
            let (t0, t1) = (dt * (step_m - 1) as f64, dt * step_m as f64);
            let mut cf_samples = Vec::with_capacity(n_fft);
            for ell in 0..n_fft {
                cf_samples.push(model.increment_cf(
                    d_omega * ell as f64,
                    spec.rate,
                    spec.div_yield,
                    t0,
                    t1,
                )?);
            }
            let (betas, me, marte) =
                project_cubic_from_cf(&cf_samples, z_min, grid.dx, expected_exp_dt)?;
            *max_me = max_me.max_val(me);
            *max_marte = max_marte.max_val(marte);
            let bar_beta: Vec<T> = betas.iter().map(|&b| b * (df_dt * grid.dx)).collect();
            Ok(build_proj_toeplitz_circulant_symbol(&bar_beta))
        };

        let apply_step = |circ_hat: &[(T, T)], theta: &[T]| -> Vec<T> {
            let mut buf = vec![(T::zero(), T::zero()); n_fft];
            for (j, &th) in theta.iter().enumerate() {
                buf[j].0 = th;
            }
            radix2_fft_in_place(&mut buf, false);
            for (b, &h) in buf.iter_mut().zip(circ_hat.iter()) {
                *b = (b.0 * h.0 - b.1 * h.1, b.0 * h.1 + b.1 * h.0);
            }
            radix2_fft_in_place(&mut buf, true);
            let mut out: Vec<T> = buf.into_iter().take(k_basis).map(|(re, _)| re).collect();
            for (j, slot) in out.iter_mut().enumerate() {
                if j.abs_diff(grid.n0) > grid.cap_radius {
                    *slot = T::zero();
                }
            }
            out
        };

        let price = grid.run_bproj_rollback(
            spec,
            barrier_info.as_ref(),
            1,
            0,
            |step, batch_a, batch_b| {
                let sym = build_step_symbol(step, &mut max_mass_err, &mut max_mart_err)?;
                let out_a = vec![apply_step(&sym, &batch_a[0])];
                let out_b = batch_b.map(|b| vec![apply_step(&sym, &b[0])]);
                Ok((out_a, out_b))
            },
        )?;
        if !price.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite Sato BPROJ option price",
            ));
        }
        Ok(BarrierBermudanReport {
            price,
            grid_spacing: grid.dx,
            basis_size: k_basis,
            max_step_mass_error: max_mass_err,
            max_step_martingale_error: max_mart_err,
        })
    })
}

/// Price a discretely monitored arithmetic Asian option under an inhomogeneous self-decomposable
/// [`SatoProcess`] via cubic B-spline `APROJ` accelerated by $O(K \log K)$ Type-1 Gaussian NUFFT
/// (total complexity $O(M K \log K)$).
pub fn price_sato_aproj_arithmetic_asian<T: Real, L: LevyModel<T>>(
    model: &SatoProcess<T, L>,
    spec: &ProjAsianSpec<T>,
) -> Result<ProjAsianReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !(5..=14).contains(&spec.grid_power) {
            return Err(TimeChangedSatoError::InvalidInput(
                "grid_power must be in 5..=14",
            ));
        }
        if [
            spec.spot,
            spec.strike,
            spec.rate,
            spec.div_yield,
            spec.expiry,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || spec.spot.val() <= 0.0
            || spec.strike.val() <= 0.0
            || spec.expiry.val() <= 0.0
        {
            return Err(TimeChangedSatoError::InvalidInput(
                "Asian spot, strike, expiry must be finite and positive",
            ));
        }
        if spec.monitoring_dates == 0 || spec.monitoring_dates > 10_000 {
            return Err(TimeChangedSatoError::InvalidInput(
                "monitoring_dates must be in 1..=10000",
            ));
        }
        model.validate_at_expiry(spec.expiry)?;

        let k_basis = 1usize << spec.grid_power;
        let m_dates = spec.monitoring_dates;
        let dt = spec.expiry / m_dates as f64;
        let (c1_t, c2_t, _, c4_t) = model.cumulants(spec.rate, spec.div_yield, spec.expiry)?;
        if c2_t.val() <= 1e-18 {
            return Err(TimeChangedSatoError::InvalidModel(
                "Sato APROJ requires strictly positive variance",
            ));
        }
        let alpha = proj_cumulant_half_width(c1_t, c2_t, c4_t)?.max_val(T::from_f64(0.6));
        let dx = (alpha * 2.0) / k_basis as f64;
        let half_span = dx * (k_basis as f64 * 0.5);
        let n_fft = 2 * k_basis;
        let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;
        let zeta_weights: Vec<T> = (0..n_fft)
            .map(|ell| {
                dual_cubic_symbol(d_omega * ell as f64 * dx) * if ell == 0 { 0.5 } else { 1.0 }
            })
            .collect();

        let t_m1 = dt * (m_dates - 1) as f64;
        let (c1_last, _, _, _) =
            model.increment_cumulants(spec.rate, spec.div_yield, t_m1, spec.expiry)?;
        let mut phi_step = Vec::with_capacity(n_fft);
        for ell in 0..n_fft {
            phi_step.push(model.increment_cf(
                d_omega * ell as f64,
                spec.rate,
                spec.div_yield,
                t_m1,
                spec.expiry,
            )?);
        }
        let mut x_center = c1_last;
        let mut x_min = x_center - half_span;
        let expected_1 = ((spec.rate - spec.div_yield) * dt).exp();
        let (mut betas, _, _) = project_cubic_from_cf(&phi_step, x_min, dx, expected_1)?;
        let c_pref = T::one() / (dx * k_basis as f64);
        let dx_period = dx * n_fft as f64;

        for step_m in (1..m_dates).rev() {
            let (t_start, t_end) = (dt * (step_m - 1) as f64, dt * step_m as f64);
            let (c1_m, _, _, _) =
                model.increment_cumulants(spec.rate, spec.div_yield, t_start, t_end)?;
            let next_center = c1_m + softplus(x_center);
            let next_x_min = next_center - half_span;
            let (z_pts, masses) = build_gl5_cubic_quadrature_nodes_and_masses(x_min, dx, &betas);
            let y_pts: Vec<T> = z_pts.into_iter().map(softplus).collect();
            let phi_y = nufft_type1_pos_i(&y_pts, &masses, next_x_min, dx_period, n_fft);
            let mut fft_buf = vec![(T::zero(), T::zero()); n_fft];
            for ell in 0..n_fft {
                let (rr, ri) = model.increment_cf(
                    d_omega * ell as f64,
                    spec.rate,
                    spec.div_yield,
                    t_start,
                    t_end,
                )?;
                let (yr, yi) = phi_y[ell];
                let zw = zeta_weights[ell];
                fft_buf[ell] = ((rr * yr - ri * yi) * zw, (rr * yi + ri * yr) * zw);
            }
            radix2_fft_in_place(&mut fft_buf, false);
            betas = fft_buf
                .iter()
                .take(k_basis)
                .map(|&(re, _)| re * c_pref)
                .collect();
            x_center = next_center;
            x_min = next_x_min;
        }

        let (mut mass_sum, mut exp_sum) = (T::zero(), T::zero());
        for (j, &b_j) in betas.iter().enumerate() {
            let z_j = x_min + dx * j as f64;
            mass_sum += b_j;
            if z_j.val() <= 680.0 {
                exp_sum += b_j * z_j.exp();
            }
        }
        let mut exact_e_sum = T::zero();
        for m in 1..=m_dates {
            exact_e_sum += ((spec.rate - spec.div_yield) * dt * m as f64).exp();
        }
        let df_r = (-spec.rate * spec.expiry).exp();
        let (spot_scale, strike_eff) = if spec.include_spot_in_average {
            let s_part = spec.spot / (m_dates + 1) as f64;
            (s_part, spec.strike - s_part)
        } else {
            (spec.spot / m_dates as f64, spec.strike)
        };
        let price = if strike_eff.val() <= 0.0 {
            if spec.option_type.is_call() {
                let e_exp_z = dx * cubic_bspline_exp_moment(dx) * exp_sum;
                df_r * (spot_scale * e_exp_z - strike_eff * (dx * mass_sum))
            } else {
                T::zero()
            }
        } else {
            let (neg_big, pos_big) = (T::from_f64(-8.0), T::from_f64(8.0));
            let j_lim = if spec.option_type.is_call() {
                ((k_basis * 7) / 8).max(4).min(k_basis)
            } else {
                k_basis
            };
            let mut sum = T::zero();
            for (j, &b_j) in betas.iter().enumerate().take(j_lim) {
                sum += b_j
                    * cubic_clipped_vanilla_inner_product(
                        spot_scale,
                        strike_eff,
                        x_min + dx * j as f64,
                        dx,
                        spec.option_type,
                        neg_big,
                        pos_big,
                    );
            }
            df_r * dx * sum
        };
        if !price.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite Sato APROJ option price",
            ));
        }
        Ok(ProjAsianReport {
            price,
            diagnostics: ProjConservationDiagnostics {
                prob_mass_error: (dx * mass_sum - T::one()).abs(),
                martingale_mean_error: (dx * cubic_bspline_exp_moment(dx) * exp_sum / exact_e_sum
                    - T::one())
                .abs(),
                grid_spacing: dx,
                basis_size: k_basis,
            },
        })
    })
}

/// Price a forward-start or multi-period locally/globally capped-floored cliquet option under
/// an inhomogeneous self-decomposable [`SatoProcess`] in $O(M K \log K)$.
pub fn price_sato_forward_start_cliquet<T: Real, L: LevyModel<T>>(
    model: &SatoProcess<T, L>,
    spec: &ForwardStartCliquetSpec<T>,
) -> Result<ForwardStartCliquetReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_basis = validate_fwd_cliquet_spec(spec)?;
        model.validate_at_expiry(spec.expiry)?;
        let n_fft = 2 * k_basis;

        match spec.kind {
            ForwardStartCliquetKind::ForwardStart {
                t_start,
                relative_strike,
                option_type,
                spot_proportional,
            } => {
                let (c1, c2, _, c4) =
                    model.increment_cumulants(spec.rate, spec.div_yield, t_start, spec.expiry)?;
                if c2.val() <= 1e-18 {
                    return Err(TimeChangedSatoError::InvalidModel(
                        "forward-start requires strictly positive forward-period variance",
                    ));
                }
                let alpha = proj_cumulant_half_width(c1, c2, c4)?
                    .max_val(T::from_f64(2.2 * relative_strike.ln().val().abs()))
                    .max_val(T::from_f64(0.6));
                let dx = (alpha * 2.0) / k_basis as f64;
                let x_min = c1 - dx * (k_basis as f64 * 0.5);
                let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;
                let mut cf_samples = Vec::with_capacity(n_fft);
                for ell in 0..n_fft {
                    cf_samples.push(model.increment_cf(
                        d_omega * ell as f64,
                        spec.rate,
                        spec.div_yield,
                        t_start,
                        spec.expiry,
                    )?);
                }
                integrate_forward_start_proj_payoff(
                    &cf_samples,
                    x_min,
                    dx,
                    spec.spot,
                    spec.rate,
                    spec.div_yield,
                    t_start,
                    spec.expiry,
                    relative_strike,
                    option_type,
                    spot_proportional,
                )
            }
            ForwardStartCliquetKind::Cliquet {
                reset_dates,
                local_floor,
                local_cap,
                global_floor,
                global_cap,
                notional,
            } => {
                let dt = spec.expiry / reset_dates as f64;
                let span_sum = (local_cap - local_floor) * reset_dates as f64;
                let pad = span_sum * 0.35 + T::from_f64(0.15);
                let s_min = local_floor * reset_dates as f64 - pad;
                let ds = (local_cap * reset_dates as f64 + pad - s_min) / k_basis as f64;
                let ds_period = ds * n_fft as f64;
                let d_xi = T::from_f64(std::f64::consts::TAU / n_fft as f64) / ds;

                let mut cf_total = vec![(T::one(), T::zero()); n_fft];
                let expected_exp_dt = ((spec.rate - spec.div_yield) * dt).exp();
                let x_lim = local_floor
                    .ln_1p()
                    .val()
                    .abs()
                    .max(local_cap.ln_1p().val().abs());
                for m in 1..=reset_dates {
                    let (t0, t1) = (dt * (m - 1) as f64, dt * m as f64);
                    let (c1, c2, _, c4) =
                        model.increment_cumulants(spec.rate, spec.div_yield, t0, t1)?;
                    if c2.val() <= 1e-18 {
                        return Err(TimeChangedSatoError::InvalidModel(
                            "Sato cliquet requires positive step variance",
                        ));
                    }
                    let alpha = proj_cumulant_half_width(c1, c2, c4)?
                        .max_val(T::from_f64(2.2 * x_lim))
                        .max_val(T::from_f64(0.4));
                    let dx = (alpha * 2.0) / k_basis as f64;
                    let x_min = c1 - dx * (k_basis as f64 * 0.5);
                    let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;
                    let mut cf_r = Vec::with_capacity(n_fft);
                    for ell in 0..n_fft {
                        cf_r.push(model.increment_cf(
                            d_omega * ell as f64,
                            spec.rate,
                            spec.div_yield,
                            t0,
                            t1,
                        )?);
                    }
                    let (betas, _, _) = project_cubic_from_cf(&cf_r, x_min, dx, expected_exp_dt)?;
                    let cf_y = clipped_return_cf_from_betas(
                        &betas,
                        x_min,
                        dx,
                        local_floor,
                        local_cap,
                        d_xi,
                        n_fft,
                        ds_period,
                    );
                    for (tot, &(yr, yi)) in cf_total.iter_mut().zip(cf_y.iter()) {
                        *tot = (tot.0 * yr - tot.1 * yi, tot.0 * yi + tot.1 * yr);
                    }
                }
                let (price, mass_err) = integrate_cliquet_sum_cf(
                    &cf_total,
                    s_min,
                    ds,
                    global_floor,
                    global_cap,
                    notional * (-spec.rate * spec.expiry).exp(),
                )?;
                Ok(ForwardStartCliquetReport {
                    price,
                    basis_size: k_basis,
                    prob_mass_error: mass_err,
                })
            }
        }
    })
}
