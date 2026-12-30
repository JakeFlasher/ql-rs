//! Normal Inverse Gaussian (`NIG`), Self-Decomposable Sato Additive Processes (`SatoProcess`),
//! Moment-Certified Lévy COS Pricing (Junike–Pankrashkin 2022) with 8-Lane `F64x8` SIMD, and
//! Multi-Period Inhomogeneous Sato `PROJ` Exotic Engines (`BPROJ`, `APROJ`, Forward-Start/Cliquet).

use super::{
    Cx, GL5_UNIT_NODES, GL5_UNIT_WEIGHTS, LevySimdCharExponent, SimdCx, TimeChangedSatoError,
    accumulate_onesided_cubic_quadrature, build_gl5_cubic_quadrature_nodes_and_masses,
    cubic_bspline_exp_moment, cubic_clipped_vanilla_inner_product, dual_cubic_symbol,
    eval_cubic_bspline, levy_unit_pricing_cumulants, nufft_type1_pos_i, project_cubic_from_cf,
    simd_sin_cos, softplus,
};
use crate::cos::{forward_log_ratio, prepaid_difference};
use crate::fft::radix2_fft_in_place;
use crate::proj::{
    OccupationContractKind, ProjBarrierSide, ProjOccupationSpec, ProjSplineOrder, ProjectedPut,
    price_proj_occupation,
};
use crate::time_changed_and_sato::PricingExponent;
use crate::{
    BlackScholesLevy, LevyComponent, LevyModel, ProjAsianReport, ProjAsianSpec,
    build_proj_toeplitz_circulant_symbol,
};
use core::simd::prelude::SimdFloat;
use ql_ad::{F64x8, Real, ScaledJetCoeff, SimdReal};
use ql_instruments::OptionType;

// ============================================================================
// 1. Normal Inverse Gaussian (NIG) — Barndorff-Nielsen (1997)
// ============================================================================

// The longest products below have six factors.
fn ordinary_units<T: Real>(values: &[T]) -> bool {
    values
        .iter()
        .all(|v| v.val() == 0. || (1e-45..=1e45).contains(&v.val().abs()))
}

// Keep sigma² z(z-shift) (a+b) step together until the time and frequency
// scales cancel. The stock compensator sets shift to one.
#[cold]
fn scaled_diffusion_increment<T: Real>(s: T, z: Cx<T>, a: T, b: T, step: T, shift: f64) -> Cx<T> {
    let (x, y) = (z.re, z.im);
    let half = ScaledJetCoeff::from_f64(0.5);
    let one = ScaledJetCoeff::from_f64(1.);
    let p = x - shift;
    let q = x - shift * 0.5;
    Cx::new(
        T::sum_products(&[
            (half, [s, s, x, p, a, step]),
            (half, [s, s, x, p, b, step]),
            (-half, [s, s, y, y, a, step]),
            (-half, [s, s, y, y, b, step]),
        ]),
        T::sum_products(&[(one, [s, s, q, y, a, step]), (one, [s, s, q, y, b, step])]),
    )
}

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

    pub(super) fn center_drift(&self) -> bool {
        self.alpha.val() > 128.
    }

    // (alpha^2 - p^2) / alpha^2, without forming either large square.
    fn scaled_gap(&self, p: T) -> T {
        let p = if p.val() < 0. { -p } else { p };
        ((self.alpha - p) / self.alpha) * (T::one() + p / self.alpha)
    }

    // Return the common unit, alpha in that unit, and the scaled radicand.
    // At very high frequencies even (u/alpha)^2 can overflow.
    fn scaled_radicand(&self, z: Cx<T>) -> (T, T, Cx<T>) {
        let (unit, k) = if z.im.val().abs() > self.alpha.val().max(1e150) {
            let unit = T::from_f64(z.im.val().abs());
            (unit, self.alpha / unit)
        } else {
            (self.alpha, T::one())
        };
        let p = self.beta + z.re;
        let w = z.im / unit;
        (
            unit,
            k,
            Cx::new(self.scaled_gap(p) * k * k + w * w, -(p / unit) * w * 2.),
        )
    }

    // delta * step * z² * ratio / unit. Keep the primal unit outside
    // the product and differentiate its relative change.
    #[cold]
    fn jump_product(&self, z: Cx<T>, ratio: Cx<T>, unit: T, step: T) -> Cx<T> {
        let w = ScaledJetCoeff::from_f64(1.) / unit.val();
        let r = ql_math::scaled_math::mul_ratio(T::one(), T::from_f64(unit.val()), unit);
        let d = self.delta;
        let part = |a, b| {
            T::sum_products(&[
                (w, [z.re, z.re, a, d, step, r]),
                (-w, [z.im, z.im, a, d, step, r]),
                (-w * 2., [z.re, z.im, b, d, step, r]),
            ])
        };
        Cx::new(part(ratio.re, ratio.im), part(ratio.im, -ratio.re))
    }

    fn scaled_exponent(&self, u: T, eta: T, centered: bool) -> (T, T) {
        let z = Cx::new(eta, u);
        let wide = !ordinary_units(&[eta, u, self.alpha, self.delta]);
        if self.gaussian_diffusion_vol().is_some() {
            let diff = crate::diffusion_exponent(self.sigma, z);
            return (diff.re, diff.im);
        }
        let b = self.beta / self.alpha;
        let h2 = self.scaled_gap(self.beta);
        let h = h2.sqrt();
        let (unit, k, rad) = self.scaled_radicand(z);
        let root = rad.sqrt();
        let t = Cx::new(eta / unit, u / unit);
        let nig = if centered {
            // Rationalize h - root - b*t/h a second time. This removes
            // the linear jump mean before multiplying by delta.
            let denom = Cx::from_real(h2 * k).sub(t.scale(b)).add(root.scale(h));
            if wide {
                self.jump_product(z, Cx::one().div(denom.scale(h)), unit, T::one())
            } else {
                z.mul(z).div(denom).scale((self.delta / unit) / h)
            }
        } else if wide && root.re.val() > 0. {
            // Write the root as R - i p u, p = (beta + eta) / R.
            // Rationalize the real difference before rounding u² or p u.
            let w = ScaledJetCoeff::from_f64(1.) / unit.val();
            let r = ql_math::scaled_math::mul_ratio(T::one(), T::from_f64(unit.val()), unit);
            let d = self.delta;
            let p = (self.beta + eta) / unit / root.re;
            let inv = r / (h * k + root.re);
            Cx::new(
                T::sum_products(&[
                    (w * 2., [eta, self.beta + eta * 0.5, d, inv]),
                    (-w, [u, u, d, inv * (T::one() + p * p)]),
                ]),
                T::sum_products(&[(w, [u, d, self.beta + eta, r / root.re])]),
            )
        } else {
            let ratio = Cx::from_real(b * k * 2.)
                .add(t)
                .div(Cx::from_real(h * k).add(root));
            z.mul(ratio).scale(self.delta)
        };
        let diff = if wide || !ordinary_units(&[self.sigma]) {
            crate::diffusion_exponent(self.sigma, z)
        } else {
            let v = z.scale(self.sigma);
            v.mul(v).scale(T::from_f64(0.5))
        };
        let psi = nig.add(diff);
        (psi.re, psi.im)
    }

    pub(crate) fn raw_unit_cumulants_unchecked(&self) -> (T, T, T, T) {
        let gamma = if self.center_drift() {
            self.alpha * self.scaled_gap(self.beta).sqrt()
        } else {
            ((self.alpha - self.beta) * (self.alpha + self.beta)).sqrt()
        };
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
            let out = self.log_cumulants(rate, div_yield, expiry);
            if [out.0, out.1, out.2, out.3]
                .iter()
                .any(|x| !x.all_lanes_finite())
            {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite NIG cumulants",
                ));
            }
            Ok(out)
        })
    }

    fn log_cumulants(&self, rate: T, div_yield: T, expiry: T) -> (T, T, T, T) {
        let (k1, k2, k3, k4) = self.raw_unit_cumulants_unchecked();
        let mean = if self.center_drift() {
            rate - div_yield + self.pricing_compensator()
        } else {
            rate - div_yield + self.martingale_compensator() + k1
        };
        (mean * expiry, k2 * expiry, k3 * expiry, k4 * expiry)
    }
}

impl NormalInverseGaussian<f64> {
    #[inline]
    pub(crate) fn char_exponent_simd_impl(&self, u: F64x8) -> (F64x8, F64x8) {
        if u.abs().reduce_max() > 1e150
            || (self.sigma != 0. && !(1e-150..=1e150).contains(&self.sigma))
        {
            return super::scalar_exponents(self, u);
        }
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
    fn centered_increment(&self, u: T, eta: T, a: T, b: T, step: T) -> Option<(T, T)> {
        let z = Cx::new(eta, u);
        let wide = !ordinary_units(&[self.sigma, self.delta, self.alpha, u, eta, a, b, step]);
        let diff = if wide {
            scaled_diffusion_increment(self.sigma, z, a, b, step, 0.)
        } else {
            crate::diffusion_exponent(self.sigma, z).scale(a + b)
        };
        if self.gaussian_diffusion_vol().is_some() {
            let diff = if wide { diff } else { diff.scale(step) };
            return Some((diff.re, diff.im));
        }
        let skew = self.beta / self.alpha;
        let h = self.scaled_gap(self.beta).sqrt();
        // Anchor at the certified upper endpoint. Even when a rounds to b,
        // the change in the radicand can be comparable to its final value.
        let (unit, k, rad) = self.scaled_radicand(z.scale(b));
        let linear = Cx::from_real(skew * k * 2.);
        let change = z
            .scale(step / unit)
            .mul(linear.add(z.scale((a + b) / unit)));
        let endpoint = |s, root| {
            let ratio = linear
                .add(z.scale(s / unit))
                .div(Cx::from_real(h * k).add(root));
            Cx::one().add(ratio.scale(skew / h)).scale(s)
        };
        let (ra, rb) = (rad.add(change).sqrt(), rad.sqrt());
        let (ca, cb) = (endpoint(a, ra), endpoint(b, rb));
        let jumps = ca.add(cb).div(ra.add(rb));
        let psi = if wide {
            self.jump_product(z, jumps, unit, step).add(diff)
        } else {
            z.mul(z)
                .mul(jumps.scale(self.delta / unit))
                .add(diff)
                .scale(step)
        };
        Some((psi.re, psi.im))
    }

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

    fn tilted_real_exponent(&self, u: T, eta: T) -> Option<T> {
        let tilted = Self {
            beta: self.beta + eta,
            ..*self
        };
        Some(tilted.pricing_exponent(u, T::zero()).0)
    }

    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid NIG martingale domain");
        if self.center_drift() {
            return -self.scaled_exponent(T::zero(), T::one(), false).0;
        }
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
        if self.center_drift() || u.val().abs() > 1e150 {
            return self.scaled_exponent(u, eta, false);
        }
        let z = Cx::new(eta, u);
        let diff = crate::diffusion_exponent(self.sigma, z);
        if self.gaussian_diffusion_vol().is_some() {
            return (diff.re, diff.im);
        }
        let g0 = ((self.alpha - self.beta) * (self.alpha + self.beta)).sqrt();
        let p = self.beta + eta;
        let rad = Cx::new((self.alpha - p) * (self.alpha + p) + u * u, -(p * u * 2.0)).sqrt();
        let denom = Cx::new(g0 + rad.re, rad.im);
        let num = z.mul(Cx::new(self.beta * 2.0 + eta, u)).scale(self.delta);
        let nig = num.div(denom);
        (diff.re + nig.re, diff.im + nig.im)
    }

    fn centered_exponent(&self, u: T, eta: T) -> Option<(T, T)> {
        self.center_drift()
            .then(|| self.scaled_exponent(u, eta, true))
    }

    fn cumulants(&self, rate: T, div_yield: T, expiry: T) -> (T, T, T) {
        self.validate_martingale_domain()
            .expect("invalid NIG martingale domain");
        let (c1, c2, _, c4) = self.log_cumulants(rate, div_yield, expiry);
        (c1, c2, c4)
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

    fn close_scales(&self, start: T, end: T) -> Option<(T, T, T)> {
        if start.val() <= 0. || (end.val() - start.val()) * self.gamma.val() > 1e-4 * start.val() {
            return None;
        }
        let b = self.time_scale(end);
        let log_ratio = ql_math::scaled_math::log_ratio(start, end);
        Some((
            self.time_scale(start),
            b,
            -b * (self.gamma * log_ratio).exp_m1(),
        ))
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
            let carry = (rate - div_yield) * expiry;
            let psi = if let Some(sigma) = self.base.gaussian_diffusion_vol()
                && !ordinary_units(&[sigma, u, eta, s])
            {
                scaled_diffusion_increment(sigma, Cx::new(eta, u), T::zero(), s, s, 1.)
            } else {
                let omega = -self.base.pricing_exponent(T::zero(), s).0;
                self.base.compensated_shifted(u, eta, s, omega)
            };
            let (re, im) = (eta * carry + psi.re, u * carry + psi.im);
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
            let close = self.close_scales(t_start, t_end);
            if let Some(sigma) = self.base.gaussian_diffusion_vol()
                && !ordinary_units(&[sigma, u, t_start, t_end])
            {
                let (a, b, step) = close.unwrap_or_else(|| {
                    let (a, b) = (self.time_scale(t_start), self.time_scale(t_end));
                    (a, b, b - a)
                });
                let mut psi =
                    scaled_diffusion_increment(sigma, Cx::new(T::zero(), u), a, b, step, 1.);
                psi.im += u * ((rate - div_yield) * (t_end - t_start));
                if !psi.all_lanes_finite() {
                    return Err(TimeChangedSatoError::NumericalFailure(
                        "non-finite Sato increment log-CF",
                    ));
                }
                return Ok((psi.re, psi.im));
            }
            if let Some((a, b, step)) = close
                && let Some((stock, _)) =
                    self.base
                        .centered_increment(T::zero(), T::one(), a, b, step)
                && let Some((re, im)) = self.base.centered_increment(u, T::zero(), a, b, step)
            {
                let im = im + u * ((rate - div_yield) * (t_end - t_start) - stock);
                if !im.all_lanes_finite() || !re.all_lanes_finite() {
                    return Err(TimeChangedSatoError::NumericalFailure(
                        "non-finite Sato increment log-CF",
                    ));
                }
                return Ok((re, im));
            }
            let s_end = self.time_scale(t_end);
            let omega_end = -self.base.pricing_exponent(T::zero(), s_end).0;
            let (psi_end_re, psi_end_im) = self.base.pricing_exponent(s_end * u, T::zero());
            let (omega_start, psi_start_re, psi_start_im) =
                if t_start.val() == 0.0 && !t_start.has_nonzero_derivative_lanes() {
                    (T::zero(), T::zero(), T::zero())
                } else {
                    let s_start = self.time_scale(t_start);
                    let om0 = -self.base.pricing_exponent(T::zero(), s_start).0;
                    let (p0r, p0i) = self.base.pricing_exponent(s_start * u, T::zero());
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
            let (k1, k2, k3, k4) = levy_unit_pricing_cumulants(&self.base)?;
            let s = self.time_scale(expiry);
            let s2 = s * s;
            let omega = -self.base.pricing_exponent(T::zero(), s).0;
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
            self.validate_at_expiry(t_end)?;
            if let Some((a, b, step)) = self.close_scales(t_start, t_end)
                && let Some((stock, _)) =
                    self.base
                        .centered_increment(T::zero(), T::one(), a, b, step)
            {
                let (_, k2, k3, k4) = levy_unit_pricing_cumulants(&self.base)?;
                let ds2 = step * (a + b);
                let squares = a * a + b * b;
                let out = (
                    (rate - div_yield) * (t_end - t_start) - stock,
                    k2 * ds2,
                    k3 * step * (squares + a * b),
                    k4 * ds2 * squares,
                );
                if [out.0, out.1, out.2, out.3]
                    .iter()
                    .any(|x| !x.all_lanes_finite())
                {
                    return Err(TimeChangedSatoError::NumericalFailure(
                        "non-finite Sato increment cumulants",
                    ));
                }
                return Ok(out);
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
    fn forward_cf_simd(&self, u: F64x8, omega_t: f64, t_gamma: f64) -> (F64x8, F64x8) {
        let (re_psi, im_psi) = self.base.char_exponent_simd(F64x8::splat(t_gamma) * u);
        let amp = <F64x8 as SimdReal>::exp(re_psi);
        let (s, c) = simd_sin_cos(im_psi + F64x8::splat(omega_t) * u);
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
    /// Number of COS terms used. Zero for analytic or conditional evaluation.
    pub n_terms: usize,
    /// Terminal CF envelope $|\Phi_T(u_{N-1})|$, zero when no COS terms are used.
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
    let fo = if c4.val() > 0. {
        (c2 + c4.sqrt()).sqrt() * cfg.fang_oosterlee_floor_l
    } else {
        c2.sqrt() * cfg.fang_oosterlee_floor_l
    };
    let width = if markov.val() >= fo.val() { markov } else { fo };
    (markov, width)
}

// A deterministic time change multiplies intensities by speed. Sato
// multiplies log jumps by scale and uses exactly one unit of business time.
pub(super) fn simple_terminal_law<T: Real>(
    base: &impl LevyModel<T>,
    scale: T,
    speed: T,
    extra: T,
) -> Option<LevyComponent<T>> {
    let volatility = |s: T| {
        let combined = if s.val() == 0. && !s.has_nonzero_derivative_lanes() {
            extra
        } else if extra.val() == 0. && !extra.has_nonzero_derivative_lanes() {
            s
        } else {
            (s * s + extra * extra).sqrt()
        };
        combined * (scale * speed.sqrt())
    };
    if let Some(sigma) = base.gaussian_diffusion_vol() {
        return Some(
            BlackScholesLevy {
                sigma: volatility(sigma),
            }
            .into(),
        );
    }
    let mut law = base.conditional_component()?;
    match &mut law {
        LevyComponent::Merton(m) => {
            m.sigma = volatility(m.sigma);
            m.lambda_j *= speed;
            m.mu_j *= scale;
            m.delta_j *= scale;
        }
        LevyComponent::Kou(m) => {
            m.sigma = volatility(m.sigma);
            m.lambda_j *= speed;
            m.eta1 /= scale;
            m.eta2 /= scale;
        }
        LevyComponent::VarianceGamma(m)
            if speed.val() > 0. && extra.val() == 0. && !extra.has_nonzero_derivative_lanes() =>
        {
            m.sigma = volatility(m.sigma);
            m.nu /= speed;
            if m.theta.val() != 0. || m.theta.has_nonzero_derivative_lanes() {
                return None;
            }
        }
        _ => return None,
    }
    Some(law)
}

enum CosPlan<T: Real> {
    Ready(MomentCertifiedCosReport<T>),
    Series(MomentCertifiedCosBounds<T>),
}

#[allow(clippy::too_many_arguments)]
fn cos_plan<T: Real, F>(
    spot: T,
    strikes: &[T],
    option_type: OptionType,
    option_types: Option<&[OptionType]>,
    rate: T,
    div_yield: T,
    expiry: T,
    cumulants: (T, T, T),
    law: Option<LevyComponent<T>>,
    cfg: &MomentCertifiedCosConfig,
    modulus: F,
) -> Result<CosPlan<T>, TimeChangedSatoError>
where
    F: Fn(f64) -> Result<f64, TimeChangedSatoError>,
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
        return Ok(CosPlan::Ready(MomentCertifiedCosReport {
            prices: Vec::new(),
            bounds: zero_bounds,
        }));
    }
    let ot_at = |idx: usize| option_types.map_or(option_type, |ots| ots[idx]);
    if expiry.val() == 0.0 {
        let prices = strikes
            .iter()
            .enumerate()
            .map(|(idx, &k)| crate::intrinsic_value(spot, k, ot_at(idx)))
            .collect();
        return Ok(CosPlan::Ready(MomentCertifiedCosReport {
            prices,
            bounds: zero_bounds,
        }));
    }
    let (c1, c2, c4) = cumulants;
    if ![c1, c2, c4].iter().all(|x| x.all_lanes_finite()) || c2.val() < 0.0 {
        return Err(TimeChangedSatoError::InvalidModel("invalid COS cumulants"));
    }
    let conditional = |last: f64| {
        let model = law.as_ref()?;
        if let Some(sigma) = model.gaussian_diffusion_vol()
            && (c2.val() <= f64::EPSILON.sqrt() || sigma.val() * expiry.val().sqrt() * last < 6.)
        {
            return Some(crate::fft::gaussian_strip(
                spot, strikes, rate, div_yield, expiry, ot_at, sigma,
            ));
        }
        crate::fft::conditional_jump_strip(
            model, spot, strikes, rate, div_yield, expiry, ot_at, last,
        )
    };
    if c2.val() <= 1e-18 {
        let exact = conditional(0.);
        if c2.val() == 0. || exact.is_some() {
            let prices = exact.unwrap_or_else(|| {
                crate::fft::gaussian_strip(spot, strikes, rate, div_yield, expiry, ot_at, T::zero())
            })?;
            return Ok(CosPlan::Ready(MomentCertifiedCosReport {
                prices,
                bounds: zero_bounds,
            }));
        }
    }
    let (markov_hw, width) = certified_cos_half_width(c2, c4, cfg);
    let carry = (rate - div_yield) * expiry;
    let (mut a, mut b) = (T::zero(), T::zero());
    for &k in strikes {
        let center = forward_log_ratio(spot, k, carry) + c1;
        a = a.min_val(center - width);
        b = b.max_val(center + width);
    }
    let w = b - a;
    if !w.all_lanes_finite() || w.val() <= 0. {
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
            let u = (n - 1) as f64 * std::f64::consts::PI / w.val();
            let envelope = ql_ad::TapeScope::probe(|| modulus(u))?;
            if envelope * (2. / (w.val() * (1. + u * u))) <= cfg.series_tolerance {
                break;
            }
            n = (n * 2).min(cfg.max_terms);
        }
        n
    };
    let mut bounds = MomentCertifiedCosBounds {
        lower_a: a,
        upper_b: b,
        markov_half_width: markov_hw,
        certified_half_width: width,
        n_terms,
        terminal_cf_modulus: 0.,
    };
    if let Some(prices) = conditional((n_terms - 1) as f64 * std::f64::consts::PI / w.val()) {
        bounds.n_terms = 0;
        return Ok(CosPlan::Ready(MomentCertifiedCosReport {
            prices: prices?,
            bounds,
        }));
    }
    Ok(CosPlan::Series(bounds))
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
    law: Option<LevyComponent<T>>,
    cfg: &MomentCertifiedCosConfig,
    cf_eval: F,
) -> Result<MomentCertifiedCosReport<T>, TimeChangedSatoError>
where
    F: Fn(T) -> Result<(T, T), TimeChangedSatoError>,
{
    let mut bounds = match cos_plan(
        spot,
        strikes,
        option_type,
        option_types,
        rate,
        div_yield,
        expiry,
        cumulants,
        law,
        cfg,
        |u| {
            let (re, im) = cf_eval(T::from_f64(u))?;
            Ok(re.val().hypot(im.val()))
        },
    )? {
        CosPlan::Ready(rep) => return Ok(rep),
        CosPlan::Series(b) => b,
    };
    let (a, b, n_terms) = (bounds.lower_a, bounds.upper_b, bounds.n_terms);
    let w = b - a;
    let ot_at = |i: usize| option_types.map_or(option_type, |ots| ots[i]);
    let mut terms = Vec::with_capacity(n_terms);
    let exp_m1 = a.exp_m1();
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
        let cw = crate::cos::coeff_put(a, w, exp_m1, n, u) * if n == 0 { 0.5 } else { 1.0 };
        terms.push((u, pr * cw, pi * cw));
    }
    let carry = (rate - div_yield) * expiry;
    let df_r = crate::fft::discount(rate, expiry);
    let spot_df_q = crate::fft::discount(div_yield, expiry)(spot);
    let mut prices = Vec::with_capacity(strikes.len());
    for (idx, &k) in strikes.iter().enumerate() {
        let x0 = forward_log_ratio(spot, k, carry);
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
        let cash = df_r(k);
        let put = cash * sum;
        let price = if ot_at(idx).is_call() {
            put + prepaid_difference(spot_df_q, cash, x0)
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
    bounds.terminal_cf_modulus = last_mod;
    Ok(MomentCertifiedCosReport { prices, bounds })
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
    law: Option<LevyComponent<f64>>,
    cfg: &MomentCertifiedCosConfig,
    cf_simd: F,
) -> Result<(Vec<f64>, MomentCertifiedCosBounds<f64>), TimeChangedSatoError>
where
    F: Fn(F64x8) -> (F64x8, F64x8),
{
    let mut bounds = match cos_plan(
        spot,
        strikes,
        OptionType::Call,
        Some(option_types),
        rate,
        div_yield,
        expiry,
        cumulants,
        law,
        cfg,
        |u| {
            let (re, im) = cf_simd(F64x8::splat(u));
            Ok(re.to_array()[0].hypot(im.to_array()[0]))
        },
    )? {
        CosPlan::Ready(rep) => return Ok((rep.prices, rep.bounds)),
        CosPlan::Series(b) => b,
    };
    let (a, b, n_raw) = (bounds.lower_a, bounds.upper_b, bounds.n_terms);
    let w = b - a;
    let n_blocks = n_raw.div_ceil(8);
    let du = std::f64::consts::PI / w;
    let exp_m1 = a.exp_m1();

    let mut c_re_blocks = Vec::with_capacity(n_blocks);
    let mut c_im_blocks = Vec::with_capacity(n_blocks);
    let lane_offsets = F64x8::from_array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let mut last_mod = 0.0_f64;

    for blk in 0..n_blocks {
        let base_n = blk * 8;
        let u = (F64x8::splat(base_n as f64) + lane_offsets) * F64x8::splat(du);
        let (pr, pi) = cf_simd(u);
        let coeff = if a >= 0. {
            F64x8::splat(0.)
        } else {
            let (sin_a, cos_a) = simd_sin_cos(u * F64x8::splat(-a));
            let (freq, sin, cos) = (u.to_array(), sin_a.to_array(), cos_a.to_array());
            F64x8::from_array(std::array::from_fn(|i| {
                let v = if base_n + i == 0 {
                    ql_math::cos_put_vk_zero_unscaled(a, exp_m1)
                } else {
                    ql_math::cos_put_vk_phasor_unscaled(exp_m1, freq[i], cos[i], sin[i])
                };
                (v * 2.) / w
            }))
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

    let carry = (rate - div_yield) * expiry;
    let df_r = crate::fft::discount(rate, expiry);
    let spot_df_q = crate::fft::discount(div_yield, expiry)(spot);
    let mut prices = Vec::with_capacity(strikes.len());
    for (&k, &opt_type) in strikes.iter().zip(option_types.iter()) {
        let x0 = forward_log_ratio(spot, k, carry);
        let delta = du * (x0 - a);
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
        let cash = df_r(k);
        let put = cash * acc.reduce_sum();
        let price = if opt_type.is_call() {
            put + prepaid_difference(spot_df_q, cash, x0)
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
    bounds.terminal_cf_modulus = last_mod;
    Ok((prices, bounds))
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
        let comp = model.pricing_compensator();
        let cum = model.cumulants(T::zero(), T::zero(), expiry);
        cos_price_strip_from_cf(
            spot,
            strikes,
            option_type,
            None,
            rate,
            div_yield,
            expiry,
            cum,
            simple_terminal_law(model, T::one(), T::one(), T::zero()),
            cfg,
            |u| {
                let (re, im) = model.pricing_exponent(u, T::zero());
                let amp = (re * expiry).exp();
                let ph = (im + u * comp) * expiry;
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
    cos_sato_mixed(
        model,
        spot,
        strikes,
        rate,
        div_yield,
        expiry,
        option_type,
        None,
        cfg,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cos_sato_mixed<T: Real, L: LevyModel<T>>(
    model: &SatoProcess<T, L>,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    option_types: Option<&[OptionType]>,
    cfg: &MomentCertifiedCosConfig,
) -> Result<MomentCertifiedCosReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        model.validate_at_expiry(expiry)?;
        if expiry.val() == 0.0 {
            return cos_price_strip_from_cf(
                spot,
                strikes,
                option_type,
                option_types,
                rate,
                div_yield,
                expiry,
                (T::zero(), T::zero(), T::zero()),
                None,
                cfg,
                |_| Ok((T::one(), T::zero())),
            );
        }
        let (c1, c2, _, c4) = model.cumulants(T::zero(), T::zero(), expiry)?;
        let s = model.time_scale(expiry);
        let omega = -model.base.pricing_exponent(T::zero(), s).0;
        cos_price_strip_from_cf(
            spot,
            strikes,
            option_type,
            option_types,
            rate,
            div_yield,
            expiry,
            (c1, c2, c4),
            simple_terminal_law(&model.base, s, T::one() / expiry, T::zero()),
            cfg,
            |u| {
                let (re_psi, im_psi) = model.base.pricing_exponent(s * u, T::zero());
                let amp = re_psi.exp();
                let ph = im_psi + u * omega;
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
    let (c1, c2, _, c4) = model.cumulants(0., 0., expiry)?;
    let t_gamma = expiry.powf(model.gamma);
    let omega_t = -model.base.pricing_exponent(0.0, t_gamma).0;
    cos_price_strip_simd_f64(
        spot,
        strikes,
        option_types,
        rate,
        div_yield,
        expiry,
        (c1, c2, c4),
        (expiry > 0.)
            .then(|| simple_terminal_law(&model.base, t_gamma, 1. / expiry, 0.))
            .flatten(),
        cfg,
        |u| model.forward_cf_simd(u, omega_t, t_gamma),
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
        /// True pays in units of spot observed at fixing. False pays
        /// in units of initial spot on the subsequent return.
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

struct SatoSingleStepLevy<'a, T: Real, L: LevyModel<T>> {
    base: &'a L,
    scale: T,
    expiry: T,
}

impl<T: Real, L: LevyModel<T>> LevyModel<T> for SatoSingleStepLevy<'_, T, L> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.base
            .exponential_moment_is_finite(beta * self.scale.val())
    }

    fn gaussian_diffusion_vol(&self) -> Option<T> {
        self.base
            .gaussian_diffusion_vol()
            .map(|s| s * (self.scale / self.expiry.sqrt()))
    }

    fn centered_exponent(&self, u: T, beta: T) -> Option<(T, T)> {
        self.base
            .centered_exponent(self.scale * u, self.scale * beta)
            .map(|(re, im)| (re / self.expiry, im / self.expiry))
    }

    fn martingale_compensator(&self) -> T {
        -self.char_exponent_shifted(T::zero(), T::one()).0
    }

    fn char_exponent(&self, u: T) -> (T, T) {
        let (re, im) = self.base.char_exponent(self.scale * u);
        (re / self.expiry, im / self.expiry)
    }

    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        let (re, im) = self
            .base
            .char_exponent_shifted(self.scale * u, self.scale * beta);
        (re / self.expiry, im / self.expiry)
    }

    fn cumulants(&self, r: T, q: T, tau: T) -> (T, T, T) {
        if let Some(sig) = self.gaussian_diffusion_vol() {
            return BlackScholesLevy { sigma: sig }.cumulants(r, q, tau);
        }
        let (c1_1, k2, k4) = self.base.cumulants(T::zero(), T::zero(), T::one());
        let k1 = c1_1 - self.base.pricing_compensator();
        let om = -self.base.pricing_exponent(T::zero(), self.scale).0;
        let ratio = tau / self.expiry;
        let s2 = self.scale * self.scale;
        (
            (r - q) * tau + (om + self.scale * k1) * ratio,
            (s2 * k2) * ratio,
            (s2 * s2 * k4) * ratio,
        )
    }
}

pub(crate) struct AlignedBarrierGrid<T: Real> {
    pub(crate) k_basis: usize,
    pub(crate) n0: usize,
    pub(crate) cap_radius: usize,
    pub(crate) dx: T,
    pub(crate) moving: bool,
    parity_call: bool,
    reflect: bool,
    scale_0: T,
    strike_0: T,
    r_0: T,
    q_0: T,
    opt_0: OptionType,
    spot_orig: T,
    rate_orig: T,
    div_orig: T,
    barrier_orig: Option<T>,
    h_0: Option<T>,
    is_down_0: Option<bool>,
    m_steps: usize,
    dt: T,
    expiry: T,
    n_h_opt: Option<usize>,
    parity_eu_none: T,
    theta_left_m: Vec<T>,
    theta_right_m: Vec<T>,
    wing_left_m: (T, T),
    wing_right_m: (T, T),
}

impl<T: Real> AlignedBarrierGrid<T> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        spec: &BarrierBermudanSpec<T>,
        barrier_info: Option<&ParsedBarrierInfo<T>>,
        k_basis: usize,
        c1_t: T,
        c2_t: T,
        base_width: T,
        gaussian_base: bool,
        independent_gaussian: bool,
        min_step_sd: f64,
    ) -> Self {
        let n0 = k_basis / 2;
        let cap_radius = ((k_basis * 3) / 8).max(4).min(n0 - 1);
        let is_berm = spec.exercise_style == ExerciseStyle::Bermudan;
        let m_steps = spec.monitoring_dates;
        let dt = spec.expiry / m_steps as f64;
        let log_k_orig = ql_math::scaled_math::log_ratio(spec.strike, spec.spot);
        let h_orig = barrier_info.map(|b| ql_math::scaled_math::log_ratio(b.barrier, spec.spot));
        let limit = -0.25 * f64::EPSILON.ln();

        let nonmoving_grid = |c1: T, h_opt: Option<T>, log_k: T| -> (T, Option<usize>) {
            let c1_abs = (c1 * c1 + c2_t * 1e-4).sqrt();
            let phys_alpha = (base_width + c1_abs).max_val(c1_abs * 2.2);
            let h_abs = h_opt.map_or(T::zero(), |h| if h.val() >= 0.0 { h } else { -h });
            let log_k_abs = if log_k.val() >= 0.0 { log_k } else { -log_k };
            let mut alpha = phys_alpha;
            if h_opt.is_some() && h_abs.val() <= phys_alpha.val() {
                alpha = alpha.max_val(h_abs * 2.2);
            }
            if (h_opt.is_some() || is_berm) && log_k_abs.val() <= phys_alpha.val() {
                alpha = alpha.max_val(log_k_abs * 2.2);
            }
            if !gaussian_base && (h_opt.is_some() || is_berm) {
                alpha = alpha.max_val(T::from_f64(0.6));
            }
            let dx0 = alpha * (2.3 / k_basis as f64);
            if let Some(h) = h_opt {
                let abs_h_val = h.val().abs();
                if abs_h_val <= alpha.val()
                    && (abs_h_val >= dx0.val()
                        || (abs_h_val > 1e-12 && (n0 as f64) * abs_h_val >= 0.85 * alpha.val()))
                {
                    let m_h = ((abs_h_val / dx0.val()).floor() as usize)
                        .max(1)
                        .min(k_basis / 3);
                    let abs_h = if h.val() >= 0.0 { h } else { -h };
                    let n_h = if h.val() >= 0.0 { n0 + m_h } else { n0 - m_h };
                    return (abs_h / m_h as f64, Some(n_h));
                }
            }
            (dx0, None)
        };

        let (dx_cand, n_h_cand) = nonmoving_grid(c1_t, h_orig, log_k_orig);
        let width_moving = if independent_gaussian {
            c2_t.sqrt() * 14.0 + c2_t * 0.5
        } else {
            base_width + c2_t * 0.5
        };
        let dx_moving = width_moving * (2.3 / k_basis as f64);
        let h_or_neg_inf = h_orig.map_or(f64::NEG_INFINITY, |h| h.val());

        // Decide share-measure log-barrier reflection BEFORE moving coordinates so
        // independent Gaussian wide Calls become bounded Puts and moving && parity_call stay disjoint.
        let reflect = independent_gaussian
            && spec.option_type.is_call()
            && (dx_cand.val().max(dx_moving.val()) * (cap_radius + 2) as f64 > limit
                || h_or_neg_inf.max(log_k_orig.val()) > limit);

        let (
            scale_0,
            strike_0,
            r_0,
            q_0,
            opt_0,
            h_0,
            is_down_0,
            log_k_0,
            dx_nonmoving,
            n_h_nonmoving,
        ) = if reflect {
            let c1_ref = c1_t - (spec.rate - spec.div_yield) * spec.expiry * 2.0;
            let h_ref = h_orig.map(|h| -h);
            let log_k_ref = -log_k_orig;
            let (dx_r, nh_r) = nonmoving_grid(c1_ref, h_ref, log_k_ref);
            (
                spec.strike,
                spec.spot,
                spec.div_yield,
                spec.rate,
                OptionType::Put,
                h_ref,
                barrier_info.map(|b| !b.is_down),
                log_k_ref,
                dx_r,
                nh_r,
            )
        } else {
            (
                spec.spot,
                spec.strike,
                spec.rate,
                spec.div_yield,
                spec.option_type,
                h_orig,
                barrier_info.map(|b| b.is_down),
                log_k_orig,
                dx_cand,
                n_h_cand,
            )
        };

        let scale_t = crate::fft::discount(q_0, spec.expiry)(scale_0);
        let strike_t = crate::fft::discount(r_0, spec.expiry)(strike_0);
        let moving = gaussian_base
            && dx_nonmoving.val() > min_step_sd
            && dx_moving.val() < dx_nonmoving.val()
            && !(opt_0.is_call() && dx_moving.val() * (cap_radius + 2) as f64 > limit)
            && scale_t.all_lanes_finite()
            && strike_t.all_lanes_finite()
            && scale_t.val() > 0.0
            && strike_t.val() > 0.0;

        let (dx, n_h_opt) = if moving {
            (dx_moving, None)
        } else {
            (dx_nonmoving, n_h_nonmoving)
        };

        let parity_call = opt_0.is_call() && dx.val() * (cap_radius + 2) as f64 > limit;
        debug_assert!(!(moving && parity_call));

        let (scale_m, strike_m) = if moving {
            (scale_t, strike_t)
        } else {
            (scale_0, strike_0)
        };
        let (rate_cf, div_cf) = if moving {
            (T::zero(), T::zero())
        } else {
            (r_0, q_0)
        };

        let h_m_opt = h_0.map(|h_static| {
            if !moving {
                h_static
            } else {
                let carry = (spec.rate - spec.div_yield) * spec.expiry;
                let gap = forward_log_ratio(spec.spot, barrier_info.unwrap().barrier, carry);
                if reflect { gap } else { -gap }
            }
        });

        let vanilla = (barrier_info.is_none() && !is_berm && !parity_call).then(|| {
            ProjectedPut::new(
                scale_m,
                strike_m,
                opt_0,
                ((rate_cf - div_cf) * spec.expiry).exp(),
                independent_gaussian,
                dx.val() * (cap_radius + 2) as f64,
            )
        });
        let parity_eu_none = vanilla.as_ref().map_or_else(T::zero, |p| {
            if moving {
                p.parity
            } else {
                crate::fft::discount(r_0, spec.expiry)(p.parity)
            }
        });

        let (mut theta_left_m, mut theta_right_m) =
            (vec![T::zero(); k_basis], vec![T::zero(); k_basis]);
        let (mut wing_left_m, mut wing_right_m) = ((T::zero(), T::zero()), (T::zero(), T::zero()));
        let (neg_big, pos_big) = (T::from_f64(-8.0), T::from_f64(8.0));

        if let Some(h_m) = h_m_opt {
            let index = n0 as f64 + (h_m / dx).val();
            if parity_call {
                if index < 3.0 {
                    wing_right_m = (T::one(), T::one());
                    for (j, slot) in theta_right_m
                        .iter_mut()
                        .enumerate()
                        .take(n0 + cap_radius + 1)
                        .skip(n0 - cap_radius)
                    {
                        let x_j = dx * ((j as isize - n0 as isize) as f64);
                        *slot = cubic_clipped_vanilla_inner_product(
                            scale_m,
                            strike_m,
                            x_j,
                            dx,
                            OptionType::Put,
                            neg_big,
                            pos_big,
                        );
                    }
                } else if index > (k_basis - 4) as f64 {
                    wing_left_m = (T::one(), T::one());
                    for (j, slot) in theta_left_m
                        .iter_mut()
                        .enumerate()
                        .take(n0 + cap_radius + 1)
                        .skip(n0 - cap_radius)
                    {
                        let x_j = dx * ((j as isize - n0 as isize) as f64);
                        *slot = cubic_clipped_vanilla_inner_product(
                            scale_m,
                            strike_m,
                            x_j,
                            dx,
                            OptionType::Put,
                            neg_big,
                            pos_big,
                        );
                    }
                } else {
                    wing_right_m = (T::one(), T::one());
                    for j in n0 - cap_radius..=n0 + cap_radius {
                        let x_j = dx * ((j as isize - n0 as isize) as f64);
                        let u_h = if let Some(nh) = n_h_opt {
                            T::from_f64((nh as isize - j as isize) as f64)
                        } else {
                            (h_m - x_j) / dx
                        };
                        let call_l = cubic_clipped_vanilla_inner_product(
                            scale_m,
                            strike_m,
                            x_j,
                            dx,
                            OptionType::Call,
                            neg_big,
                            u_h,
                        );
                        let put_full = cubic_clipped_vanilla_inner_product(
                            scale_m,
                            strike_m,
                            x_j,
                            dx,
                            OptionType::Put,
                            neg_big,
                            pos_big,
                        );
                        theta_left_m[j] = call_l;
                        theta_right_m[j] = put_full - call_l;
                    }
                }
            } else {
                for j in n0 - cap_radius..=n0 + cap_radius {
                    let x_j = dx * ((j as isize - n0 as isize) as f64);
                    let u_h = if let Some(nh) = n_h_opt {
                        T::from_f64((nh as isize - j as isize) as f64)
                    } else {
                        (h_m - x_j) / dx
                    };
                    theta_left_m[j] = cubic_clipped_vanilla_inner_product(
                        scale_m, strike_m, x_j, dx, opt_0, neg_big, u_h,
                    );
                    theta_right_m[j] = cubic_clipped_vanilla_inner_product(
                        scale_m, strike_m, x_j, dx, opt_0, u_h, pos_big,
                    );
                }
            }
        } else if parity_call {
            if !is_berm && log_k_0.val() > dx.val() * (cap_radius + 2) as f64 {
                wing_left_m = (T::zero(), T::zero());
            } else {
                wing_left_m = (T::one(), T::one());
                for (j, slot) in theta_left_m
                    .iter_mut()
                    .enumerate()
                    .take(n0 + cap_radius + 1)
                    .skip(n0 - cap_radius)
                {
                    let x_j = dx * ((j as isize - n0 as isize) as f64);
                    *slot = cubic_clipped_vanilla_inner_product(
                        scale_m,
                        strike_m,
                        x_j,
                        dx,
                        OptionType::Put,
                        neg_big,
                        pos_big,
                    );
                }
            }
        } else if let Some(put) = &vanilla {
            for (j, slot) in theta_left_m
                .iter_mut()
                .enumerate()
                .take(n0 + cap_radius + 1)
                .skip(n0 - cap_radius)
            {
                let x_j = dx * ((j as isize - n0 as isize) as f64);
                *slot = put.coefficient(x_j, dx);
            }
        } else {
            for (j, slot) in theta_left_m
                .iter_mut()
                .enumerate()
                .take(n0 + cap_radius + 1)
                .skip(n0 - cap_radius)
            {
                let x_j = dx * ((j as isize - n0 as isize) as f64);
                *slot = cubic_clipped_vanilla_inner_product(
                    scale_m, strike_m, x_j, dx, opt_0, neg_big, pos_big,
                );
            }
        }

        Self {
            k_basis,
            n0,
            cap_radius,
            dx,
            moving,
            parity_call,
            reflect,
            scale_0,
            strike_0,
            r_0,
            q_0,
            opt_0,
            spot_orig: spec.spot,
            rate_orig: spec.rate,
            div_orig: spec.div_yield,
            barrier_orig: barrier_info.map(|b| b.barrier),
            h_0,
            is_down_0,
            m_steps,
            dt,
            expiry: spec.expiry,
            n_h_opt,
            parity_eu_none,
            theta_left_m,
            theta_right_m,
            wing_left_m,
            wing_right_m,
        }
    }

    pub(crate) fn step_cf_rates(&self) -> (T, T) {
        if self.moving {
            (T::zero(), T::zero())
        } else {
            (self.r_0, self.q_0)
        }
    }

    fn h_at(&self, step: usize) -> T {
        if !self.moving {
            return self.h_0.expect("barrier required");
        }
        let barrier = self.barrier_orig.expect("barrier required");
        let t_m = if step == self.m_steps {
            self.expiry
        } else {
            self.dt * step as f64
        };
        let carry = (self.rate_orig - self.div_orig) * t_m;
        let gap = forward_log_ratio(self.spot_orig, barrier, carry);
        if self.reflect { gap } else { -gap }
    }

    fn scale_strike_at(&self, step: usize) -> (T, T) {
        if self.moving {
            let t_m = if step == self.m_steps {
                self.expiry
            } else {
                self.dt * step as f64
            };
            (
                crate::fft::discount(self.q_0, t_m)(self.scale_0),
                crate::fft::discount(self.r_0, t_m)(self.strike_0),
            )
        } else {
            (self.scale_0, self.strike_0)
        }
    }

    pub(crate) fn split_quadrature(
        &self,
        step: usize,
        v_left: &[T],
        wing_l: (T, T),
        v_right: &[T],
        wing_r: (T, T),
    ) -> (Vec<T>, T, T) {
        let h = self.h_at(step);
        let h_div_dx = h / self.dx;
        let index = self.n0 as f64 + h_div_dx.val();
        if index < 3.0 {
            return (self.full_quadrature(v_right), wing_r.0, wing_r.1);
        }
        if index > (self.k_basis - 4) as f64 {
            return (self.full_quadrature(v_left), wing_l.0, wing_l.1);
        }

        let (n_split, delta_h_opt) = if let Some(nh) = self.n_h_opt {
            (nh, None)
        } else {
            let ns = index.round() as usize;
            let dh = h_div_dx - T::from_f64((ns as isize - self.n0 as isize) as f64);
            let active_dh = (dh.val() != 0.0 || dh.has_nonzero_derivative_lanes()).then_some(dh);
            (ns, active_dh)
        };

        let mut theta = vec![T::zero(); self.k_basis];
        accumulate_onesided_cubic_quadrature(&v_left[..=n_split], 0, self.k_basis, &mut theta);
        accumulate_onesided_cubic_quadrature(
            &v_right[n_split..],
            n_split,
            self.k_basis,
            &mut theta,
        );

        if let Some(delta_h) = delta_h_opt {
            let j_lo = n_split.saturating_sub(3);
            let j_hi = (n_split + 3).min(self.k_basis - 1);
            let (mut u_q, mut diff_w) = ([T::zero(); 5], [T::zero(); 5]);
            for q in 0..5 {
                let u = delta_h * GL5_UNIT_NODES[q];
                u_q[q] = u;
                let (u1, u2, u3) = (u + T::one(), u + T::from_f64(2.0), u + T::from_f64(3.0));
                let vl = v_left[n_split - 3] * (u * u1 * u2 * (-1.0 / 6.0))
                    + v_left[n_split - 2] * (u * u1 * u3 * 0.5)
                    + v_left[n_split - 1] * (u * u2 * u3 * (-0.5))
                    + v_left[n_split] * (u1 * u2 * u3 * (1.0 / 6.0));
                let (m1, m2, m3) = (u - T::one(), u - T::from_f64(2.0), u - T::from_f64(3.0));
                let vr = v_right[n_split] * (m1 * m2 * m3 * (-1.0 / 6.0))
                    + v_right[n_split + 1] * (u * m2 * m3 * 0.5)
                    + v_right[n_split + 2] * (u * m1 * m3 * (-0.5))
                    + v_right[n_split + 3] * (u * m1 * m2 * (1.0 / 6.0));
                diff_w[q] = (vl - vr) * (delta_h * GL5_UNIT_WEIGHTS[q]);
            }
            for (j, slot) in theta.iter_mut().enumerate().take(j_hi + 1).skip(j_lo) {
                let d = T::from_f64((j as isize - n_split as isize) as f64);
                let mut corr = T::zero();
                for q in 0..5 {
                    corr += diff_w[q] * eval_cubic_bspline(u_q[q] - d);
                }
                *slot += corr;
            }
        }

        if self.parity_call {
            let d_alpha = wing_l.0 - wing_r.0;
            let d_beta = wing_l.1 - wing_r.1;
            let da_zero = d_alpha.same_value_and_risk(&T::zero());
            let db_zero = d_beta.same_value_and_risk(&T::zero());
            if !(da_zero && db_zero) {
                const SEG: [(f64, f64); 4] = [(-2.0, -1.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 2.0)];
                let log_scale_0 = self.scale_0.ln();
                let exp_mom = cubic_bspline_exp_moment(self.dx);
                for (j, slot) in theta
                    .iter_mut()
                    .enumerate()
                    .take(self.n0 + self.cap_radius + 1)
                    .skip(self.n0 - self.cap_radius)
                {
                    let pos = (j as isize - self.n0 as isize) as f64;
                    let u_h = if let Some(nh) = self.n_h_opt {
                        T::from_f64((nh as isize - j as isize) as f64)
                    } else {
                        h_div_dx - T::from_f64(pos)
                    };
                    if u_h.val() <= -2.0 {
                        break;
                    }
                    let x_j = self.dx * pos;
                    if u_h.val() >= 2.0 {
                        let term_s = if da_zero {
                            T::zero()
                        } else {
                            d_alpha * (log_scale_0 + x_j).exp() * exp_mom
                        };
                        let term_k = if db_zero {
                            T::zero()
                        } else {
                            d_beta * self.strike_0
                        };
                        *slot += term_s - term_k;
                    } else {
                        let mut cell_total = T::zero();
                        for &(sa, sb) in &SEG {
                            if u_h.val() <= sa {
                                break;
                            }
                            let a = T::from_f64(sa);
                            let b = if u_h.val() < sb { u_h } else { T::from_f64(sb) };
                            let span = b - a;
                            let mut sum = T::zero();
                            for q in 0..5 {
                                let u = a + span * GL5_UNIT_NODES[q];
                                let term_s = if da_zero {
                                    T::zero()
                                } else {
                                    d_alpha * (log_scale_0 + x_j + u * self.dx).exp()
                                };
                                let term_k = if db_zero {
                                    T::zero()
                                } else {
                                    d_beta * self.strike_0
                                };
                                sum +=
                                    (term_s - term_k) * eval_cubic_bspline(u) * GL5_UNIT_WEIGHTS[q];
                            }
                            cell_total += span * sum;
                        }
                        *slot += cell_total;
                    }
                }
            }
        }

        (theta, wing_r.0, wing_r.1)
    }

    pub(crate) fn full_quadrature(&self, v: &[T]) -> Vec<T> {
        let mut theta = vec![T::zero(); self.k_basis];
        accumulate_onesided_cubic_quadrature(v, 0, self.k_basis, &mut theta);
        theta
    }

    fn apply_bermudan_states(
        &self,
        step: usize,
        states: &mut [Vec<T>],
        wing: &mut (T, T),
        up_and_out_cap: bool,
    ) {
        if !self.parity_call {
            let (sc, st) = self.scale_strike_at(step);
            let log_sc = sc.ln();
            let log_st_val = st.val().ln();
            let j_max_cap = if up_and_out_cap {
                let index = self.n0 as f64 + (self.h_at(step) / self.dx).val();
                if index < 3.0 {
                    return;
                }
                if index <= (self.k_basis - 4) as f64 {
                    (index.round() as usize + 3).min(self.k_basis - 1)
                } else {
                    self.k_basis - 1
                }
            } else {
                self.k_basis - 1
            };
            for v_s in states {
                for (j, slot) in v_s.iter_mut().enumerate() {
                    if j.abs_diff(self.n0) > self.cap_radius {
                        *slot = T::zero();
                        continue;
                    }
                    if j > j_max_cap {
                        continue;
                    }
                    let log_sj = log_sc + self.dx * ((j as isize - self.n0 as isize) as f64);
                    if log_sj.val() <= 700.0 {
                        let s_j = log_sj.exp();
                        *slot = slot.max_val(crate::intrinsic_value(s_j, st, self.opt_0));
                    } else if !self.opt_0.is_call() {
                        let intr = if log_st_val > log_sj.val() && log_sj.val() <= 709.0 {
                            st - log_sj.exp()
                        } else {
                            T::zero()
                        };
                        *slot = slot.max_val(intr);
                    }
                }
            }
            return;
        }

        // Parity-call Bermudan early exercise (opt_0 is Call, moving == false):
        if wing.0.same_value_and_risk(&T::zero()) && wing.1.same_value_and_risk(&T::zero()) {
            // Up-and-out branch with zero upper wing: cap exercise at n_split + 3 and log_sj <= 700.
            let index = self.n0 as f64 + (self.h_at(step) / self.dx).val();
            if index < 3.0 {
                return;
            }
            let j_max_cap = if index <= (self.k_basis - 4) as f64 {
                (index.round() as usize + 3).min(self.k_basis - 1)
            } else {
                self.k_basis - 1
            };
            let log_sc = self.scale_0.ln();
            for v_s in states {
                for (j, slot) in v_s.iter_mut().enumerate() {
                    if j.abs_diff(self.n0) > self.cap_radius {
                        *slot = T::zero();
                        continue;
                    }
                    if j > j_max_cap {
                        continue;
                    }
                    let log_sj = log_sc + self.dx * ((j as isize - self.n0 as isize) as f64);
                    if log_sj.val() <= 700.0 {
                        let s_j = log_sj.exp();
                        *slot = slot.max_val((s_j - self.strike_0).max_val(T::zero()));
                    }
                }
            }
            return;
        }

        if wing.0.val() >= 1.0 && wing.1.val() <= 1.0 {
            // Continuation strictly dominates Call intrinsic; skip exercise completely so
            // active q = 0 Dual2 right-wing nodes are never corrupted.
            return;
        }

        let log_sc = self.scale_0.ln();
        let log_st_val = self.strike_0.val().ln();
        if wing.0.val() < 1.0 || (wing.0.val() == 1.0 && wing.1.val() > 1.0) {
            // Case I: intrinsic dominates as x -> +inf; reset wing to (1, 1).
            let (old_alpha, old_beta) = *wing;
            *wing = (T::one(), T::one());
            let alpha_is_one = old_alpha.same_value_and_risk(&T::one());
            let one_m_alpha = T::one() - old_alpha;
            let one_m_beta_k = (T::one() - old_beta) * self.strike_0;
            for v_s in states {
                for (j, slot) in v_s.iter_mut().enumerate() {
                    if j.abs_diff(self.n0) > self.cap_radius {
                        *slot = T::zero();
                        continue;
                    }
                    let log_sj = log_sc + self.dx * ((j as isize - self.n0 as isize) as f64);
                    if log_sj.val() <= 700.0 {
                        let s_j = log_sj.exp();
                        let term_s = if alpha_is_one {
                            T::zero()
                        } else {
                            one_m_alpha * s_j
                        };
                        *slot = (*slot - term_s + one_m_beta_k)
                            .max_val((self.strike_0 - s_j).max_val(T::zero()));
                    } else {
                        *slot = if log_st_val > log_sj.val() && log_sj.val() <= 709.0 {
                            self.strike_0 - log_sj.exp()
                        } else {
                            T::zero()
                        };
                    }
                }
            }
        } else {
            // Case II (alpha > 1 && beta > 1): keep (alpha, beta).
            let alpha_m_one = wing.0 - T::one();
            let beta_m_one_k = (wing.1 - T::one()) * self.strike_0;
            for v_s in states {
                for (j, slot) in v_s.iter_mut().enumerate() {
                    if j.abs_diff(self.n0) > self.cap_radius {
                        *slot = T::zero();
                        continue;
                    }
                    let log_sj = log_sc + self.dx * ((j as isize - self.n0 as isize) as f64);
                    if log_sj.val() <= 700.0 {
                        let s_j = log_sj.exp();
                        let intr_res = (self.strike_0 - s_j).max_val(T::zero()) - alpha_m_one * s_j
                            + beta_m_one_k;
                        *slot = slot.max_val(intr_res);
                    }
                }
            }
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
        let zero_wing = (T::zero(), T::zero());
        let (df_q_dt, df_r_dt) = if self.parity_call {
            ((-self.q_0 * self.dt).exp(), (-self.r_0 * self.dt).exp())
        } else {
            (T::one(), T::one())
        };
        let step_wing = |(a, b): (T, T)| -> (T, T) {
            if self.parity_call {
                (a * df_q_dt, b * df_r_dt)
            } else {
                zero_wing
            }
        };

        match (self.is_down_0, barrier_info.map(|b| b.is_knock_in)) {
            (None, _) => {
                let (mut states, _) =
                    propagate_pair(m_steps, &vec![self.theta_left_m.clone(); m0], None)?;
                let mut wing = step_wing(self.wing_left_m);
                for step in (1..m_steps).rev() {
                    if is_berm {
                        self.apply_bermudan_states(step, &mut states, &mut wing, false);
                    }
                    let next: Vec<Vec<T>> =
                        states.iter().map(|v_s| self.full_quadrature(v_s)).collect();
                    states = propagate_pair(step, &next, None)?.0;
                    wing = step_wing(wing);
                }
                if self.parity_call {
                    Ok(states[s0][self.n0] + wing.0 * self.scale_0 - wing.1 * self.strike_0)
                } else {
                    Ok(states[s0][self.n0] + self.parity_eu_none)
                }
            }
            (Some(is_down), Some(false)) => {
                let (th_m, init_wing) = if is_down {
                    (&self.theta_right_m, self.wing_right_m)
                } else {
                    (&self.theta_left_m, self.wing_left_m)
                };
                let (mut states, _) = propagate_pair(m_steps, &vec![th_m.clone(); m0], None)?;
                let mut wing = step_wing(init_wing);
                for step in (1..m_steps).rev() {
                    if is_berm {
                        self.apply_bermudan_states(step, &mut states, &mut wing, !is_down);
                    }
                    let mut next = Vec::with_capacity(m0);
                    let mut post_wing = wing;
                    for v_s in &states {
                        let (th, w_a, w_b) = if is_down {
                            self.split_quadrature(step, &zero_vec, zero_wing, v_s, wing)
                        } else {
                            self.split_quadrature(step, v_s, wing, &zero_vec, zero_wing)
                        };
                        next.push(th);
                        post_wing = (w_a, w_b);
                    }
                    states = propagate_pair(step, &next, None)?.0;
                    wing = step_wing(post_wing);
                }
                Ok(states[s0][self.n0]
                    + if self.parity_call {
                        wing.0 * self.scale_0 - wing.1 * self.strike_0
                    } else {
                        T::zero()
                    })
            }
            (Some(is_down), Some(true)) => {
                let theta_van_m: Vec<T> = self
                    .theta_left_m
                    .iter()
                    .zip(self.theta_right_m.iter())
                    .map(|(&l, &r)| l + r)
                    .collect();
                let init_wing_van = (
                    self.wing_left_m.0 + self.wing_right_m.0,
                    self.wing_left_m.1 + self.wing_right_m.1,
                );
                let (th_b, init_wing_ki) = if is_down {
                    (&self.theta_left_m, self.wing_left_m)
                } else {
                    (&self.theta_right_m, self.wing_right_m)
                };
                let (mut v_ki, v_van_opt) = propagate_pair(
                    m_steps,
                    &vec![th_b.clone(); m0],
                    Some(&vec![theta_van_m; m0]),
                )?;
                let mut v_van = v_van_opt.expect("vanilla batch requested");
                let mut wing_ki = step_wing(init_wing_ki);
                let mut wing_van = step_wing(init_wing_van);
                for step in (1..m_steps).rev() {
                    if is_berm {
                        self.apply_bermudan_states(step, &mut v_van, &mut wing_van, false);
                    }
                    let mut next_ki = Vec::with_capacity(m0);
                    let mut post_wing_ki = wing_ki;
                    for s in 0..m0 {
                        let (th, w_a, w_b) = if is_down {
                            self.split_quadrature(step, &v_van[s], wing_van, &v_ki[s], wing_ki)
                        } else {
                            self.split_quadrature(step, &v_ki[s], wing_ki, &v_van[s], wing_van)
                        };
                        next_ki.push(th);
                        post_wing_ki = (w_a, w_b);
                    }
                    let next_van_opt = (step > 1).then(|| {
                        v_van
                            .iter()
                            .map(|v_s| self.full_quadrature(v_s))
                            .collect::<Vec<_>>()
                    });
                    let (ki_out, van_out) =
                        propagate_pair(step, &next_ki, next_van_opt.as_deref())?;
                    v_ki = ki_out;
                    wing_ki = step_wing(post_wing_ki);
                    if let Some(vo) = van_out {
                        v_van = vo;
                        wing_van = step_wing(wing_van);
                    }
                }
                Ok(v_ki[s0][self.n0]
                    + if self.parity_call {
                        wing_ki.0 * self.scale_0 - wing_ki.1 * self.strike_0
                    } else {
                        T::zero()
                    })
            }
            (Some(_), None) => unreachable!("barrier metadata consistent"),
        }
    }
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

        let gaussian_vol = model.base.gaussian_diffusion_vol();
        let gaussian_base = gaussian_vol.is_some();
        let base_width = crate::proj::centered_projection_width(c1_t, c2_t, c4_t, 0.)?;

        if spec.exercise_style == ExerciseStyle::European
            && let Some(ref info) = barrier_info
        {
            let c1_abs_val = (c1_t.val() * c1_t.val() + c2_t.val() * 1e-4).sqrt();
            let phys_alpha_val = (base_width.val() + c1_abs_val).max(c1_abs_val * 2.2);
            let h_abs_val =
                ql_math::scaled_math::log_ratio(info.barrier.val(), spec.spot.val()).abs();
            let log_k_abs_val =
                ql_math::scaled_math::log_ratio(spec.strike.val(), spec.spot.val()).abs();
            let reachable_in_proj =
                gaussian_base || (h_abs_val <= phys_alpha_val && log_k_abs_val <= phys_alpha_val);
            if reachable_in_proj {
                let occ_spec = ProjOccupationSpec {
                    spot: spec.spot,
                    strike: spec.strike,
                    barrier: info.barrier,
                    rate: spec.rate,
                    div_yield: spec.div_yield,
                    expiry: spec.expiry,
                    option_type: spec.option_type,
                    barrier_side: if info.is_down {
                        ProjBarrierSide::Down
                    } else {
                        ProjBarrierSide::Up
                    },
                    contract_kind: OccupationContractKind::ResettingParisian {
                        max_breach_steps: 1,
                    },
                    knock_in: info.is_knock_in,
                    monitoring_dates: m_steps,
                    grid_power: spec.grid_power,
                    spline_order: ProjSplineOrder::Cubic,
                };
                if gaussian_base
                    && model.gamma.val() == 0.5
                    && !model.gamma.has_nonzero_derivative_lanes()
                {
                    let rep = price_proj_occupation(&model.base, &occ_spec)?;
                    return Ok(BarrierBermudanReport {
                        price: rep.price,
                        grid_spacing: rep.diagnostics.grid_spacing,
                        basis_size: rep.diagnostics.basis_size,
                        max_step_mass_error: rep.diagnostics.prob_mass_error,
                        max_step_martingale_error: rep.diagnostics.martingale_mean_error,
                    });
                }
                if m_steps == 1 {
                    let adapter = SatoSingleStepLevy {
                        base: &model.base,
                        scale: model.time_scale(spec.expiry),
                        expiry: spec.expiry,
                    };
                    let rep = price_proj_occupation(&adapter, &occ_spec)?;
                    return Ok(BarrierBermudanReport {
                        price: rep.price,
                        grid_spacing: rep.diagnostics.grid_spacing,
                        basis_size: rep.diagnostics.basis_size,
                        max_step_mass_error: rep.diagnostics.prob_mass_error,
                        max_step_martingale_error: rep.diagnostics.martingale_mean_error,
                    });
                }
            }
        }

        let min_step_sd = if let Some(sigma) = gaussian_vol {
            let gamma = model.gamma.val();
            let sd_1 = sigma.val() * dt.val().powf(gamma);
            if m_steps == 1 {
                sd_1
            } else {
                let s_end = spec.expiry.val().powf(gamma);
                let rel_var = -(2.0 * gamma * (-1.0 / m_steps as f64).ln_1p()).exp_m1();
                let sd_m = sigma.val() * s_end * rel_var.max(0.0).sqrt();
                sd_1.min(sd_m)
            }
        } else {
            f64::INFINITY
        };
        let grid = AlignedBarrierGrid::build(
            spec,
            barrier_info.as_ref(),
            k_basis,
            c1_t,
            c2_t,
            base_width,
            gaussian_base,
            gaussian_base,
            min_step_sd,
        );
        let n_fft = 2 * k_basis;
        let z_min = -grid.dx * (grid.n0 as f64);
        let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / grid.dx;
        let (rate_cf, div_cf) = grid.step_cf_rates();
        let df_dt = if grid.moving {
            T::one()
        } else {
            (-rate_cf * dt).exp()
        };
        let expected_exp_dt = if grid.moving {
            T::one()
        } else {
            ((rate_cf - div_cf) * dt).exp()
        };
        if !z_min.all_lanes_finite()
            || !grid.dx.all_lanes_finite()
            || grid.dx.val() <= 0.0
            || !df_dt.all_lanes_finite()
            || !expected_exp_dt.all_lanes_finite()
            || expected_exp_dt.val() <= 0.0
        {
            return Err(TimeChangedSatoError::NumericalFailure(
                "unrepresentable projection grid or discount/drift factor",
            ));
        }
        let (mut max_mass_err, mut max_mart_err) = (T::zero(), T::zero());

        let build_step_symbol = |step_m: usize,
                                 max_me: &mut T,
                                 max_marte: &mut T|
         -> Result<Vec<(T, T)>, TimeChangedSatoError> {
            let t0 = dt * (step_m - 1) as f64;
            let t1 = if step_m == m_steps {
                spec.expiry
            } else {
                dt * step_m as f64
            };
            let mut cf_samples = Vec::with_capacity(n_fft);
            for ell in 0..n_fft {
                cf_samples.push(model.increment_cf(
                    d_omega * ell as f64,
                    rate_cf,
                    div_cf,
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
        if !price.all_lanes_finite()
            || !max_mass_err.all_lanes_finite()
            || !max_mart_err.all_lanes_finite()
        {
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
        let alpha = crate::proj::centered_projection_width(c1_t, c2_t, c4_t, 0.6)?;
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

        crate::proj::finish_arithmetic_projection(
            &betas,
            x_min,
            dx,
            spec,
            None,
            model.base.gaussian_diffusion_vol().is_some(),
        )
        .map_err(Into::into)
    })
}

/// Price a forward-start or multi-period locally/globally capped-floored cliquet option under
/// an inhomogeneous self-decomposable [`SatoProcess`] in $O(M K \log K)$.
/// Prices single-reset and globally unconstrained payoffs from the
/// individual increments. Pure diffusions use exact Black values there.
pub fn price_sato_forward_start_cliquet<T: Real, L: LevyModel<T>>(
    model: &SatoProcess<T, L>,
    spec: &ForwardStartCliquetSpec<T>,
) -> Result<ForwardStartCliquetReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_basis = validate_fwd_cliquet_spec(spec)?;
        model.validate_at_expiry(spec.expiry)?;
        let gaussian = model.base.gaussian_diffusion_vol().is_some();
        super::forward::price_returns(
            spec,
            k_basis,
            gaussian,
            gaussian,
            |a, b, _| model.increment_cumulants(spec.rate, spec.div_yield, a, b),
            |a, b, _| move |u| model.increment_cf(u, spec.rate, spec.div_yield, a, b),
        )
    })
}
