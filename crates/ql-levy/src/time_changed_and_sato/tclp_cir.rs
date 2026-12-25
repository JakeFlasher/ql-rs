//! Carr–Wu (2004) Leveraged Time-Changed Lévy Processes (`TimeChangedLevy<T, L>`) with CIR
//! Stochastic Activity Clock, Branch-Cut-Free Little-Heston-Trap Complex Riccati Laplace
//! Transform, Exact Degree-4 Taylor-Ring (`T[w]/(w^5)`) Cumulant Propagation, Lo–Skindilias
//! `sinh`-Mesh CIR CTMC Generator, and Multi-Period `CTMC-BPROJ` Barrier / Bermudan /
//! Forward-Start / Cliquet Exotic Pricing.

use super::{
    AlignedBarrierGrid, BarrierBermudanReport, BarrierBermudanSpec, Cx, ForwardStartCliquetKind,
    ForwardStartCliquetReport, ForwardStartCliquetSpec, Jet4, LevySimdCharExponent,
    MomentCertifiedCosBounds, MomentCertifiedCosConfig, MomentCertifiedCosReport,
    NormalInverseGaussian, SimdCx, TimeChangedSatoError, asinh_smooth,
    clipped_return_cf_from_betas, cos_price_strip_from_cf, cos_price_strip_simd_f64, cplx_mat_exp,
    cubic_bspline_exp_moment, dual_cubic_symbol, integrate_cliquet_sum_cf,
    integrate_forward_start_proj_payoff, levy_unit_raw_cumulants, proj_cumulant_half_width,
    real_phi1, simd_sin_cos, validate_barrier_bermudan_spec, validate_fwd_cliquet_spec,
};
use crate::fft::radix2_fft_in_place;
use crate::{
    BlackScholesLevy, CgmyProcess, KouJumpDiffusion, LevyModel, VarianceGamma,
    build_proj_toeplitz_circulant_symbol,
};
use core::simd::Select;
use core::simd::prelude::SimdPartialOrd;
use ql_ad::{F64x8, Real, SimdReal};
use ql_instruments::OptionType;

// ============================================================================
// 1. CIR Activity Clock & TimeChangedLevy<T, L>
// ============================================================================

/// Cox–Ingersoll–Ross (CIR) stochastic activity-rate clock parameters:
/// $$dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v, \qquad Y_T = \int_0^T v_s\,ds.$$
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CirClockParams<T: Real = f64> {
    pub v0: T,
    pub kappa: T,
    pub theta: T,
    pub xi: T,
}

impl<T: Real> CirClockParams<T> {
    pub fn new(v0: T, kappa: T, theta: T, xi: T) -> Self {
        Self {
            v0,
            kappa,
            theta,
            xi,
        }
    }

    pub fn validate(&self) -> Result<(), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [self.v0, self.kappa, self.theta, self.xi]
                .iter()
                .any(|x| !x.all_lanes_finite())
            {
                return Err(TimeChangedSatoError::InvalidModel(
                    "CIR clock parameters must be finite",
                ));
            }
            if self.v0.val() <= 0.0
                || self.kappa.val() <= 0.0
                || self.theta.val() <= 0.0
                || self.xi.val() < 0.0
            {
                return Err(TimeChangedSatoError::InvalidModel(
                    "CIR clock requires v0 > 0, kappa > 0, theta > 0, and xi >= 0",
                ));
            }
            Ok(())
        })
    }

    /// Expected integrated business time $\mathbb{E}\[Y_T\] = \theta T + (v_0 - \theta) T \phi_1(\kappa T)$.
    pub fn expected_integrated_clock(&self, expiry: T) -> T {
        let phi1 = real_phi1(self.kappa * expiry);
        self.theta * expiry + (self.v0 - self.theta) * expiry * phi1
    }
}

/// Carr–Wu (2004) leveraged Time-Changed Lévy process (`TCLP`) subordinating any
/// [`LevyModel`] `L` plus an optional correlated Brownian diffusion $(\sigma_{\text{diff}}, \rho)$
/// to a CIR stochastic activity clock $Y_T = \int_0^T v_s\,ds$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeChangedLevy<T: Real = f64, L = NormalInverseGaussian<T>> {
    pub base: L,
    pub clock: CirClockParams<T>,
    pub sigma_diff: T,
    pub rho: T,
}

/// Time-changed CGMY subordinated to a CIR clock (`CGMY-CIR`).
pub type CgmyCir<T = f64> = TimeChangedLevy<T, CgmyProcess<T>>;
/// Time-changed NIG subordinated to a CIR clock (`NIG-CIR`).
pub type NigCir<T = f64> = TimeChangedLevy<T, NormalInverseGaussian<T>>;
/// Time-changed Variance Gamma subordinated to a CIR clock (`VG-CIR`).
pub type VgCir<T = f64> = TimeChangedLevy<T, VarianceGamma<T>>;
/// Time-changed Kou jump-diffusion subordinated to a CIR clock (`Kou-CIR`).
pub type KouCir<T = f64> = TimeChangedLevy<T, KouJumpDiffusion<T>>;

impl<T: Real, L: LevyModel<T>> TimeChangedLevy<T, L> {
    pub fn new(base: L, clock: CirClockParams<T>, sigma_diff: T, rho: T) -> Self {
        Self {
            base,
            clock,
            sigma_diff,
            rho,
        }
    }

    pub fn unleveraged(base: L, clock: CirClockParams<T>) -> Self {
        Self {
            base,
            clock,
            sigma_diff: T::zero(),
            rho: T::zero(),
        }
    }

    pub fn validate_domain(&self) -> Result<(), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.clock.validate()?;
            if !self.sigma_diff.all_lanes_finite() || !self.rho.all_lanes_finite() {
                return Err(TimeChangedSatoError::InvalidModel(
                    "TCLP sigma_diff and rho must be finite",
                ));
            }
            if self.sigma_diff.val() < 0.0 || self.rho.val() <= -1.0 || self.rho.val() >= 1.0 {
                return Err(TimeChangedSatoError::InvalidModel(
                    "TCLP requires sigma_diff >= 0 and |rho| < 1",
                ));
            }
            if self.base.exponential_moment_is_finite(1.0)? == Some(false) {
                return Err(TimeChangedSatoError::MomentStripViolated(
                    "TCLP base Levy process lacks finite first exponential stock moment",
                ));
            }
            if !self.base.martingale_compensator().all_lanes_finite() {
                return Err(TimeChangedSatoError::InvalidModel(
                    "non-finite TCLP base martingale compensator",
                ));
            }
            Ok(())
        })
    }

    /// Closed-form Andersen–Piterbarg (2007) / Keller-Ressel (2011) $u = 0$ CIR moment-explosion
    /// horizon $T^*(\eta)$ when $\Lambda_0(\eta) < 0$; returns `None` when $T^*(\eta) = +\infty$.
    fn cir_moment_explosion_horizon(&self, eta: f64, omega_base: f64) -> Option<f64> {
        let xi = self.clock.xi.val();
        if xi <= 0.0 || eta == 0.0 {
            return None;
        }
        let (psi_re, _) = self.base.char_exponent_shifted(T::zero(), T::from_f64(eta));
        let psi_re_v = psi_re.val();
        if !psi_re_v.is_finite() {
            return Some(0.0);
        }
        let half_sig2 = 0.5 * self.sigma_diff.val() * self.sigma_diff.val();
        let lam0 = half_sig2 * eta * (1.0 - eta) - (psi_re_v + eta * omega_base);
        let scale =
            1.0 + psi_re_v.abs() + (eta * omega_base).abs() + half_sig2 * (eta * eta + eta.abs());
        if lam0 >= -1e-14 * scale {
            return None;
        }
        let k0_star = self.clock.kappa.val() - eta * self.rho.val() * self.sigma_diff.val() * xi;
        let xi2 = xi * xi;
        let delta0 = k0_star * k0_star + 2.0 * xi2 * lam0;
        if delta0 < 0.0 {
            let gamma = (-delta0).sqrt();
            Some((2.0 / gamma) * gamma.atan2(-k0_star))
        } else if k0_star < 0.0 {
            let d0 = delta0.sqrt();
            if d0 <= 1e-6 * (-k0_star) {
                let x = d0 / (-k0_star);
                let x2 = x * x;
                Some((-2.0 / k0_star) * (1.0 + x2 * (1.0 / 3.0 + x2 * (1.0 / 5.0 + x2 / 7.0))))
            } else {
                let s = -k0_star + d0;
                Some(((s * s) / (-2.0 * xi2 * lam0)).ln() / d0)
            }
        } else {
            None
        }
    }

    pub(crate) fn riccati_ab_shifted_unchecked(
        &self,
        u: T,
        eta: T,
        expiry: T,
        omega_base: T,
    ) -> Result<(Cx<T>, Cx<T>), TimeChangedSatoError> {
        if expiry.val() == 0.0 && !expiry.has_nonzero_derivative_lanes() {
            return Ok((Cx::zero(), Cx::zero()));
        }
        let (psi_re, psi_im) = if eta.val() == 0.0 && !eta.has_nonzero_derivative_lanes() {
            self.base.char_exponent(u)
        } else {
            self.base.char_exponent_shifted(u, eta)
        };
        let iz = Cx::new(eta, u);
        let psi_tilde = Cx::new(psi_re, psi_im).add(iz.scale(omega_base));
        let half_sig2 = self.sigma_diff * self.sigma_diff * 0.5;
        let z2_plus_iz = Cx::new(u * u - eta * eta + eta, u * (T::one() - eta * 2.0));
        let lambda = z2_plus_iz.scale(half_sig2).sub(psi_tilde);
        if lambda.re.val() == 0.0
            && lambda.im.val() == 0.0
            && !lambda.re.has_nonzero_derivative_lanes()
            && !lambda.im.has_nonzero_derivative_lanes()
        {
            return Ok((Cx::zero(), Cx::zero()));
        }

        let kstar = Cx::from_real(self.clock.kappa)
            .sub(iz.scale(self.rho * self.sigma_diff * self.clock.xi));
        let xi2 = self.clock.xi * self.clock.xi;
        let disc = kstar.mul(kstar).add(lambda.scale(xi2 * 2.0));
        let t_val = expiry.val();
        if xi2.val() > 1e-12 && disc.abs_val() * t_val * t_val <= 1e-2 {
            // Even power series in z = disc * T^2 / 4 avoids the conical sqrt(0) AD singularity
            // while remaining exact across disc -> 0 and active Dual2 derivatives at T = 0.
            const COSH_M1_COEFFS: [f64; 8] = [
                1.0 / 2.0,
                1.0 / 24.0,
                1.0 / 720.0,
                1.0 / 40_320.0,
                1.0 / 3_628_800.0,
                1.0 / 479_001_600.0,
                1.0 / 87_178_291_200.0,
                1.0 / 20_922_789_888_000.0,
            ];
            const SINHC_M1_COEFFS: [f64; 8] = [
                1.0 / 6.0,
                1.0 / 120.0,
                1.0 / 5_040.0,
                1.0 / 362_880.0,
                1.0 / 39_916_800.0,
                1.0 / 6_227_020_800.0,
                1.0 / 1_307_674_368_000.0,
                1.0 / 355_687_428_096_000.0,
            ];
            let z = disc.scale(expiry * expiry * 0.25);
            let mut c_m1 = Cx::zero();
            for &ck in COSH_M1_COEFFS.iter().rev() {
                c_m1 = z.mul(Cx::from_real(T::from_f64(ck)).add(c_m1));
            }
            let mut s_m1 = Cx::zero();
            for &sk in SINHC_M1_COEFFS.iter().rev() {
                s_m1 = z.mul(Cx::from_real(T::from_f64(sk)).add(s_m1));
            }
            let s0 = Cx::one().add(s_m1);
            let kstar_t = kstar.scale(expiry);
            let q_m1 = c_m1.add(kstar_t.mul(s0).scale(T::from_f64(0.5)));
            let q_even = Cx::one().add(q_m1);
            if q_even.abs_val() <= 1e-30 {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "singular Riccati denominator in TCLP CIR even series",
                ));
            }
            let b_cir = lambda.scale(-expiry).mul(s0).div(q_even);
            let a_inner = if q_m1.abs_val() < 0.05 {
                let mut tail = Cx::zero();
                for m in (2..=20).rev() {
                    let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
                    tail = Cx::from_real(T::from_f64(sign / m as f64)).add(q_m1.mul(tail));
                }
                let num = kstar_t
                    .mul(s_m1)
                    .neg()
                    .sub(c_m1.scale(T::from_f64(2.0)))
                    .add(q_m1.mul(q_m1).mul(tail).scale(T::from_f64(2.0)));
                num.scale(T::one() / xi2)
            } else {
                kstar_t
                    .sub(q_even.ln().scale(T::from_f64(2.0)))
                    .scale(T::one() / xi2)
            };
            let a_cir = a_inner.scale(self.clock.kappa * self.clock.theta);
            if !a_cir.all_lanes_finite() || !b_cir.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite TCLP CIR Riccati coefficients",
                ));
            }
            return Ok((a_cir, b_cir));
        }

        let d = disc.sqrt();
        let dt_cx = d.scale(expiry);
        let phi1_dt = dt_cx.phi1();
        let e_neg = dt_cx.neg().exp();

        let denom = kstar.add(d);
        let d_minus = d.sub(kstar);
        let (a_cir, b_cir) = if denom.abs_val() >= d_minus.abs_val() {
            // Branch 1: |g| = |d - kstar| / |kstar + d| <= 1 guarantees Re(1 - g e^{-dt}) >= 0
            // for all t >= 0 (zero phase winding) and 1 - w = (1 - g e^{-dT}) / (1 - g) is pole-free at d = 0.
            if denom.abs_val() == 0.0 {
                return Ok((Cx::zero(), Cx::zero()));
            }
            let r_minus = lambda.scale(T::from_f64(-2.0)).div(denom);
            let q = r_minus.scale(-expiry * 0.5).mul(phi1_dt);
            let w = q.scale(xi2);
            let one_m_w = Cx::one().sub(w);
            let b_cir = lambda.scale(-expiry).mul(phi1_dt).div(one_m_w);
            let a_inner = if w.abs_val() < 0.05 {
                let lead = r_minus.mul(d).mul(dt_cx.phi2()).scale(expiry * expiry);
                let mut tail = Cx::from_real(T::from_f64(1.0 / 21.0));
                for m in (2..=20).rev() {
                    tail = Cx::from_real(T::from_f64(1.0 / m as f64)).add(w.mul(tail));
                }
                lead.add(q.mul(w).mul(tail).scale(T::from_f64(2.0)))
            } else {
                r_minus
                    .scale(expiry)
                    .sub(one_m_w.ln().scale(T::from_f64(2.0) / xi2))
            };
            (a_inner.scale(self.clock.kappa * self.clock.theta), b_cir)
        } else {
            // Branch 2: |g_+| = |kstar + d| / |d - kstar| < 1; unwrap ln_cont((1 - g_+ e^{dT})/(1 - g_+))
            // continuously across the unit-circle crossing time tau_* = -ln|g_+| / Re(d).
            let neg_g_plus = denom.div(d_minus);
            let g_plus = neg_g_plus.neg();
            let g_plus_abs = g_plus.abs_val().min(1.0);
            let log_r_t = if g_plus_abs > 0.0 {
                g_plus_abs.ln() + d.re.val() * expiry.val()
            } else {
                f64::NEG_INFINITY
            };
            let lam_t_phi1 = lambda.scale(expiry).mul(phi1_dt);
            let corr = lam_t_phi1.scale(xi2).div(d_minus);
            let b_cir = lam_t_phi1.neg().div(e_neg.add(corr));
            let lin = lambda.scale(expiry * 2.0).div(d_minus);
            let a_inner = if log_r_t <= 0.0 && e_neg.abs_val() > 1e-100 {
                let q_neg = lam_t_phi1.div(d_minus).div(e_neg);
                let w_neg = q_neg.scale(xi2);
                if w_neg.abs_val() < 0.05 {
                    let mut series = Cx::from_real(T::from_f64(1.0 / 21.0));
                    for m in (1..=20).rev() {
                        let sign = if m % 2 == 1 { 1.0 } else { -1.0 };
                        series = Cx::from_real(T::from_f64(sign / m as f64)).add(w_neg.mul(series));
                    }
                    lin.sub(q_neg.mul(series).scale(T::from_f64(2.0)))
                } else {
                    let z = neg_g_plus.ln().add(dt_cx);
                    let log_term = Cx::one().add(z.exp()).ln().sub(Cx::one().sub(g_plus).ln());
                    lin.sub(log_term.scale(T::from_f64(2.0) / xi2))
                }
            } else if log_r_t <= 0.0 {
                if g_plus_abs == 0.0 {
                    return Err(TimeChangedSatoError::NumericalFailure(
                        "non-finite TCLP CIR Riccati coefficients",
                    ));
                }
                let z = neg_g_plus.ln().add(dt_cx);
                let log_term = Cx::one().add(z.exp()).ln().sub(Cx::one().sub(g_plus).ln());
                lin.sub(log_term.scale(T::from_f64(2.0) / xi2))
            } else {
                let ln_neg_gp = neg_g_plus.ln();
                let tau_star = (-g_plus_abs.ln() / d.re.val()).clamp(0.0, expiry.val());
                let k_wind =
                    -((ln_neg_gp.im.val() + d.im.val() * tau_star) / std::f64::consts::TAU).round();
                let z = ln_neg_gp.add(dt_cx);
                let log_term = z
                    .add(Cx::new(
                        T::zero(),
                        T::from_f64(std::f64::consts::TAU * k_wind),
                    ))
                    .add(Cx::one().add(z.neg().exp()).ln())
                    .sub(Cx::one().sub(g_plus).ln());
                lin.sub(log_term.scale(T::from_f64(2.0) / xi2))
            };
            (a_inner.scale(self.clock.kappa * self.clock.theta), b_cir)
        };
        if !a_cir.all_lanes_finite() || !b_cir.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite TCLP CIR Riccati coefficients",
            ));
        }
        Ok((a_cir, b_cir))
    }

    /// Shifted log-characteristic function $\ln \Phi_T(u - i\eta; v_0)$.
    pub fn log_char_function_shifted(
        &self,
        u: T,
        eta: T,
        rate: T,
        div_yield: T,
        expiry: T,
    ) -> Result<(T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_domain()?;
            if [u, eta, rate, div_yield, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || expiry.val() < 0.0
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "TCLP log-CF inputs must be finite and expiry >= 0",
                ));
            }
            if eta.val() != 0.0 && self.base.exponential_moment_is_finite(eta.val())? != Some(true)
            {
                return Err(TimeChangedSatoError::MomentStripViolated(
                    "shifted contour eta lies outside base Levy moment strip",
                ));
            }
            let omega_base = self.base.martingale_compensator();
            if eta.val() != 0.0
                && self.clock.xi.val() > 0.0
                && expiry.val() > 0.0
                && let Some(t_star) = self.cir_moment_explosion_horizon(eta.val(), omega_base.val())
                && expiry.val() >= t_star
            {
                return Err(TimeChangedSatoError::MomentStripViolated(
                    "expiry meets or exceeds CIR moment explosion horizon T*(eta)",
                ));
            }
            if expiry.val() == 0.0 && !expiry.has_nonzero_derivative_lanes() {
                return Ok((T::zero(), T::zero()));
            }
            let (a_cir, b_cir) = self.riccati_ab_shifted_unchecked(u, eta, expiry, omega_base)?;
            let carry_t = (rate - div_yield) * expiry;
            let re = eta * carry_t + a_cir.re + b_cir.re * self.clock.v0;
            let im = u * carry_t + a_cir.im + b_cir.im * self.clock.v0;
            if !re.all_lanes_finite() || !im.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite TCLP log-CF",
                ));
            }
            Ok((re, im))
        })
    }

    /// Risk-neutral characteristic function $\Phi_T(u; v_0)$.
    pub fn char_function(
        &self,
        u: T,
        rate: T,
        div_yield: T,
        expiry: T,
    ) -> Result<(T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (re, im) = self.log_char_function_shifted(u, T::zero(), rate, div_yield, expiry)?;
            let val = Cx::new(re, im).exp();
            if !val.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite TCLP characteristic function",
                ));
            }
            Ok((val.re, val.im))
        })
    }

    /// Exact analytical log-return cumulants $(\kappa_1, \kappa_2, \kappa_3, \kappa_4)$ propagated
    /// in the degree-4 Taylor ring `T[w]/(w^5)` through $(A_{\mathrm{CIR}}, B_{\mathrm{CIR}})$.
    pub fn cumulants(
        &self,
        rate: T,
        div_yield: T,
        expiry: T,
    ) -> Result<(T, T, T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_domain()?;
            if [rate, div_yield, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || expiry.val() < 0.0
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "rate, div_yield must be finite and expiry >= 0",
                ));
            }
            if expiry.val() == 0.0 && !expiry.has_nonzero_derivative_lanes() {
                return Ok((T::zero(), T::zero(), T::zero(), T::zero()));
            }
            let omega_l = self.base.martingale_compensator();
            let (k1_l, k2_l, k3_l, k4_l) = levy_unit_raw_cumulants(&self.base)?;
            let sig2 = self.sigma_diff * self.sigma_diff;

            let lambda = Jet4::from_coeffs([
                T::zero(),
                -(omega_l + k1_l) + sig2 * 0.5,
                -(k2_l + sig2) * 0.5,
                -k3_l * (1.0 / 6.0),
                -k4_l * (1.0 / 24.0),
            ]);
            let kstar = Jet4::from_coeffs([
                self.clock.kappa,
                -(self.rho * self.sigma_diff * self.clock.xi),
                T::zero(),
                T::zero(),
                T::zero(),
            ]);
            let xi2 = self.clock.xi * self.clock.xi;
            let d = kstar.mul(kstar).add(lambda.scale(xi2 * 2.0)).sqrt();
            let denom = kstar.add(d);
            let r_minus = lambda.scale(T::from_f64(-2.0)).div(denom);

            let dt_j = d.scale(expiry);
            let (phi1_dt, phi2_dt) = (dt_j.phi1(), dt_j.phi2());
            let one_m_e = dt_j.mul(phi1_dt);
            let e_neg = dt_j.neg().exp();
            let g = r_minus.scale(xi2).div(denom);
            let b_jet = r_minus
                .mul(one_m_e)
                .div(Jet4::constant(T::one()).sub(g.mul(e_neg)));

            let q = r_minus.scale(-expiry * 0.5).mul(phi1_dt);
            let q2 = q.mul(q);
            let q3 = q2.mul(q);
            let q4 = q2.mul(q2);
            let xi4 = xi2 * xi2;
            let lead = r_minus.mul(d).mul(phi2_dt).scale(expiry * expiry);
            let log_rem = q2
                .scale(xi2)
                .add(q3.scale(xi4 * (2.0 / 3.0)))
                .add(q4.scale(xi4 * xi2 * 0.5));
            let a_jet = lead.add(log_rem).scale(self.clock.kappa * self.clock.theta);

            let carry = Jet4::from_coeffs([
                T::zero(),
                (rate - div_yield) * expiry,
                T::zero(),
                T::zero(),
                T::zero(),
            ]);
            let total = carry.add(a_jet).add(b_jet.scale(self.clock.v0));
            if !total.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite TCLP Taylor-jet cumulants",
                ));
            }
            Ok((
                total.c[1],
                total.c[2] * 2.0,
                total.c[3] * 6.0,
                total.c[4] * 24.0,
            ))
        })
    }

    /// Exact analytical forward-start characteristic function over $[t_{\text{start}}, t_{\text{end}}]$
    /// using the exact CIR Laplace transform of $v_{t_1}$ under $\mathbb{Q}$ or $\mathbb{Q}^S$.
    pub fn forward_start_cf(
        &self,
        u: T,
        rate: T,
        div_yield: T,
        t_start: T,
        t_end: T,
        spot_proportional: bool,
    ) -> Result<(T, T), TimeChangedSatoError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_domain()?;
            if [u, rate, div_yield, t_start, t_end]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || t_start.val() < 0.0
                || t_end.val() < t_start.val()
            {
                return Err(TimeChangedSatoError::InvalidInput(
                    "forward-start requires 0 <= t_start <= t_end and finite inputs",
                ));
            }
            let delta = t_end - t_start;
            let omega_base = self.base.martingale_compensator();
            let (a_del, b_del) =
                self.riccati_ab_shifted_unchecked(u, T::zero(), delta, omega_base)?;
            let log_laplace = if t_start.val() == 0.0 && !t_start.has_nonzero_derivative_lanes() {
                b_del.scale(self.clock.v0)
            } else {
                let kappa_eff = if spot_proportional {
                    self.clock.kappa - self.rho * self.sigma_diff * self.clock.xi
                } else {
                    self.clock.kappa
                };
                let kt = kappa_eff * t_start;
                let phi1_kt = real_phi1(kt);
                let exp_neg_kt = (-kt).exp();
                let xi2 = self.clock.xi * self.clock.xi;
                let z = b_del.scale(xi2 * t_start * phi1_kt * 0.5);
                let one_m_z = Cx::one().sub(z);
                let log_factor = if z.abs_val() < 0.05 {
                    let mut sum = Cx::from_real(T::from_f64(1.0 / 20.0));
                    for m in (1..=19).rev() {
                        sum = Cx::from_real(T::from_f64(1.0 / m as f64)).add(z.mul(sum));
                    }
                    sum
                } else {
                    one_m_z.ln().neg().div(z)
                };
                let drift_term = b_del
                    .mul(log_factor)
                    .scale(self.clock.kappa * self.clock.theta * t_start * phi1_kt);
                let init_term = b_del.scale(exp_neg_kt * self.clock.v0).div(one_m_z);
                drift_term.add(init_term)
            };
            let carry_pref = if spot_proportional {
                (rate - div_yield) * t_start
            } else {
                T::zero()
            };
            let out = Cx::new(carry_pref, u * (rate - div_yield) * delta)
                .add(a_del)
                .add(log_laplace)
                .exp();
            if !out.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite TCLP forward-start CF",
                ));
            }
            Ok((out.re, out.im))
        })
    }
}

impl<T: Real> TimeChangedLevy<T, BlackScholesLevy<T>> {
    /// Construct the exact leveraged Heston (1993) stochastic-volatility model as
    /// `TimeChangedLevy<T, BlackScholesLevy<T>>`.
    pub fn heston(v0: T, kappa: T, theta: T, xi: T, rho: T) -> Self {
        Self {
            base: BlackScholesLevy { sigma: T::zero() },
            clock: CirClockParams::new(v0, kappa, theta, xi),
            sigma_diff: T::one(),
            rho,
        }
    }
}

impl<L: LevyModel<f64>> TimeChangedLevy<f64, L> {
    #[inline]
    pub(crate) fn char_function_simd(
        &self,
        u: F64x8,
        rate: f64,
        div_yield: f64,
        expiry: f64,
        omega_base: f64,
    ) -> (F64x8, F64x8) {
        let (psi_re, psi_im) = self.base.char_exponent_simd(u);
        let psi_tilde = SimdCx::new(psi_re, psi_im + u * F64x8::splat(omega_base));
        let half_sig2 = F64x8::splat(0.5 * self.sigma_diff * self.sigma_diff);
        let lambda = SimdCx::new(half_sig2 * u * u, half_sig2 * u).sub(psi_tilde);

        let kstar = SimdCx::new(
            F64x8::splat(self.clock.kappa),
            F64x8::splat(-self.rho * self.sigma_diff * self.clock.xi) * u,
        );
        let xi2 = F64x8::splat(self.clock.xi * self.clock.xi);
        let d = kstar
            .mul(kstar)
            .add(lambda.scale(F64x8::splat(2.0) * xi2))
            .sqrt();
        let denom = kstar.add(d);
        let r_minus = lambda.scale(F64x8::splat(-2.0)).div(denom);

        let t_v = F64x8::splat(expiry);
        let one_m_e = d.scale(t_v).one_minus_exp_neg();
        let e_neg = SimdCx::splat(1.0, 0.0).sub(one_m_e);
        let g = r_minus.scale(xi2).div(denom);
        let one_m_ge = SimdCx::splat(1.0, 0.0).sub(g.mul(e_neg));
        let b_cir = r_minus.mul(one_m_e).div(one_m_ge);

        let q = lambda.mul(one_m_e).div(d.mul(denom));
        let w = q.scale(xi2);
        let small = w.abs().simd_lt(F64x8::splat(0.05));

        let a_inner = if small.all() {
            let mut series = SimdCx::splat(1.0 / 21.0, 0.0);
            for m in (1..=20).rev() {
                series = SimdCx::splat(1.0 / m as f64, 0.0).add(w.mul(series));
            }
            r_minus
                .scale(t_v)
                .add(q.mul(series).scale(F64x8::splat(2.0)))
        } else {
            let log_ratio = one_m_ge.ln().sub(SimdCx::splat(1.0, 0.0).sub(g).ln());
            let safe_xi2 = small.select(F64x8::splat(1.0), xi2);
            let direct = r_minus
                .scale(t_v)
                .sub(log_ratio.scale(F64x8::splat(2.0) / safe_xi2));
            if small.any() {
                let mut series = SimdCx::splat(1.0 / 21.0, 0.0);
                for m in (1..=20).rev() {
                    series = SimdCx::splat(1.0 / m as f64, 0.0).add(w.mul(series));
                }
                SimdCx::select(
                    small,
                    r_minus
                        .scale(t_v)
                        .add(q.mul(series).scale(F64x8::splat(2.0))),
                    direct,
                )
            } else {
                direct
            }
        };
        let a_cir = a_inner.scale(F64x8::splat(self.clock.kappa * self.clock.theta));
        let log_re = a_cir.re + b_cir.re * F64x8::splat(self.clock.v0);
        let log_im = u * F64x8::splat((rate - div_yield) * expiry)
            + a_cir.im
            + b_cir.im * F64x8::splat(self.clock.v0);
        let amp = <F64x8 as SimdReal>::exp(log_re);
        let (s, c) = simd_sin_cos(log_im);
        (amp * c, amp * s)
    }
}

/// Price a strip of European options under [`TimeChangedLevy`] via moment-certified COS.
#[allow(clippy::too_many_arguments)]
pub fn try_cos_tclp_price_strip<T: Real, L: LevyModel<T>>(
    model: &TimeChangedLevy<T, L>,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    cfg: &MomentCertifiedCosConfig,
) -> Result<MomentCertifiedCosReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        model.validate_domain()?;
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
        let omega_base = model.base.martingale_compensator();
        let carry_t = (rate - div_yield) * expiry;
        let gvol = if c2.val() <= 1e-18 {
            model.base.gaussian_diffusion_vol().and_then(|sig_b| {
                let clock_scale = (model.clock.expected_integrated_clock(expiry) / expiry).sqrt();
                if sig_b.val() == 0.0 && !sig_b.has_nonzero_derivative_lanes() {
                    Some(model.sigma_diff * clock_scale)
                } else if model.sigma_diff.val() == 0.0
                    && !model.sigma_diff.has_nonzero_derivative_lanes()
                {
                    Some(sig_b * clock_scale)
                } else {
                    None
                }
            })
        } else {
            None
        };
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
                let (a_cir, b_cir) =
                    model.riccati_ab_shifted_unchecked(u, T::zero(), expiry, omega_base)?;
                let val = Cx::new(
                    a_cir.re + b_cir.re * model.clock.v0,
                    u * carry_t + a_cir.im + b_cir.im * model.clock.v0,
                )
                .exp();
                Ok((val.re, val.im))
            },
        )
    })
}

/// Primal 8-lane `F64x8` SIMD moment-certified COS strip pricer for [`TimeChangedLevy`].
#[allow(clippy::too_many_arguments)]
pub fn try_cos_tclp_price_strip_simd<L: LevyModel<f64>>(
    model: &TimeChangedLevy<f64, L>,
    spot: f64,
    strikes: &[f64],
    option_types: &[OptionType],
    rate: f64,
    div_yield: f64,
    expiry: f64,
    cfg: &MomentCertifiedCosConfig,
) -> Result<(Vec<f64>, MomentCertifiedCosBounds<f64>), TimeChangedSatoError> {
    model.validate_domain()?;
    let (c1, c2, _, c4) = model.cumulants(rate, div_yield, expiry)?;
    let omega_base = model.base.martingale_compensator();
    cos_price_strip_simd_f64(
        spot,
        strikes,
        option_types,
        rate,
        div_yield,
        expiry,
        (c1, c2, c4),
        cfg,
        |u| model.char_function_simd(u, rate, div_yield, expiry, omega_base),
    )
}

// ============================================================================
// 2. Lo–Skindilias Conservative CTMC Generator & TCLP CTMC-BPROJ Exotics
// ============================================================================

pub(crate) fn build_tclp_cir_ctmc_operators<T: Real>(
    clock: &CirClockParams<T>,
    sigma_diff: T,
    rho: T,
    expiry: T,
    variance_states: usize,
) -> (Vec<T>, usize, Vec<T>, Vec<T>) {
    let m0 = variance_states;
    let v_mid = (clock.v0 + clock.theta) * 0.5;
    let dv = clock.v0 - clock.theta;
    let reg_gap = (dv * dv + v_mid * v_mid).sqrt();
    let v_hi_ref = v_mid + reg_gap * 0.25;
    let spread = clock.xi * (v_hi_ref * expiry).sqrt() + reg_gap * 0.5;
    let floor_v = (clock.v0 * clock.theta / v_mid) * 0.02;
    let cand_min = v_mid - spread * 3.0;
    let min_diff = cand_min - floor_v;
    let v_min = (cand_min + floor_v + (min_diff * min_diff + floor_v * floor_v).sqrt()) * 0.5;
    let v_max = v_hi_ref + spread * 4.0;
    let c_sinh = (v_max - v_min) * 0.35;
    let d1 = asinh_smooth((v_min - clock.v0) / c_sinh);
    let d2 = asinh_smooth((v_max - clock.v0) / c_sinh);
    let s0 = (m0 / 2).clamp(1, m0 - 2);

    let mut v_grid = Vec::with_capacity(m0);
    for s in 0..m0 {
        if s == s0 {
            v_grid.push(clock.v0);
        } else if s < s0 {
            let u = d1 * ((s0 - s) as f64 / s0 as f64);
            v_grid.push(clock.v0 + c_sinh * u.sinh());
        } else {
            let u = d2 * ((s - s0) as f64 / (m0 - 1 - s0) as f64);
            v_grid.push(clock.v0 + c_sinh * u.sinh());
        }
    }

    let mut q = vec![T::zero(); m0 * m0];
    let mu_0 = clock.kappa * (clock.theta - v_grid[0]);
    if mu_0.val() > 0.0 {
        let q01 = mu_0 / (v_grid[1] - v_grid[0]);
        q[1] = q01;
        q[0] = -q01;
    }
    let last = m0 - 1;
    let mu_last = clock.kappa * (clock.theta - v_grid[last]);
    if mu_last.val() < 0.0 {
        let q_in = (-mu_last) / (v_grid[last] - v_grid[last - 1]);
        q[last * m0 + last - 1] = q_in;
        q[last * m0 + last] = -q_in;
    }
    let xi2 = clock.xi * clock.xi;
    for s in 1..last {
        let hm = v_grid[s] - v_grid[s - 1];
        let hp = v_grid[s + 1] - v_grid[s];
        let hsum = hm + hp;
        let mu = clock.kappa * (clock.theta - v_grid[s]);
        let sig2 = xi2 * v_grid[s];
        let (pm, mm) = (hp * mu, hm * mu);
        // Smooth C^infinity Lo-Skindilias variance floor: equals max(sig2, hp*mu, -hm*mu) with
        // negligible artificial diffusion when local Peclet |h*mu| < xi^2*v.
        let eps = (sig2 + v_mid * v_mid * 1e-4) * 1e-3 + T::from_f64(1e-14);
        let d_req = pm + mm;
        let req = (pm - mm + (d_req * d_req + eps * eps).sqrt()) * 0.5;
        let d_eff = sig2 - req;
        let sig2_eff = (sig2 + req + (d_eff * d_eff + eps * eps).sqrt()) * 0.5;
        let q_down = (sig2_eff - pm) / (hm * hsum);
        let q_up = (sig2_eff + mm) / (hp * hsum);
        q[s * m0 + (s - 1)] = q_down;
        q[s * m0 + (s + 1)] = q_up;
        q[s * m0 + s] = -(q_down + q_up);
    }

    let mut corr_dv = vec![T::zero(); m0 * m0];
    let rho_sig_xi = rho * sigma_diff * clock.xi;
    let c0 = rho_sig_xi * v_grid[0] / (v_grid[1] - v_grid[0]);
    corr_dv[0] = -c0;
    corr_dv[1] = c0;
    let c_last = rho_sig_xi * v_grid[last] / (v_grid[last] - v_grid[last - 1]);
    corr_dv[last * m0 + last - 1] = -c_last;
    corr_dv[last * m0 + last] = c_last;
    for s in 1..last {
        let (hm, hp) = (v_grid[s] - v_grid[s - 1], v_grid[s + 1] - v_grid[s]);
        let scale = rho_sig_xi * v_grid[s];
        let d_lo = -scale * hp / (hm * (hm + hp));
        let d_hi = scale * hm / (hp * (hm + hp));
        corr_dv[s * m0 + (s - 1)] = d_lo;
        corr_dv[s * m0 + (s + 1)] = d_hi;
        corr_dv[s * m0 + s] = -(d_lo + d_hi);
    }
    (v_grid, s0, q, corr_dv)
}

#[allow(clippy::too_many_arguments)]
fn build_tclp_ctmc_cf_matrix<T: Real, L: LevyModel<T>>(
    model: &TimeChangedLevy<T, L>,
    omega: T,
    eta: T,
    rate: T,
    div_yield: T,
    dt: T,
    omega_base: T,
    v_grid: &[T],
    q_mat: &[T],
    corr_dv: &[T],
) -> Result<Vec<Cx<T>>, TimeChangedSatoError> {
    let m0 = v_grid.len();
    let (psi_re, psi_im) = if eta.val() == 0.0 && !eta.has_nonzero_derivative_lanes() {
        model.base.char_exponent(omega)
    } else {
        model.base.char_exponent_shifted(omega, eta)
    };
    let iz = Cx::new(eta, omega);
    let psi_tilde = Cx::new(psi_re, psi_im).add(iz.scale(omega_base));
    let half_sig2 = model.sigma_diff * model.sigma_diff * 0.5;
    let z2_plus_iz = Cx::new(
        omega * omega - eta * eta + eta,
        omega * (T::one() - eta * 2.0),
    );
    let unit_exp = psi_tilde.sub(z2_plus_iz.scale(half_sig2));
    let exp_mu0 = iz
        .scale((rate - div_yield) * dt)
        .add(unit_exp.scale(v_grid[0] * dt))
        .exp();

    let mut gen_dt = vec![Cx::zero(); m0 * m0];
    for r in 0..m0 {
        for c in 0..m0 {
            let (q_rc, d_rc) = (q_mat[r * m0 + c] * dt, corr_dv[r * m0 + c] * dt);
            gen_dt[r * m0 + c] = Cx::new(q_rc + eta * d_rc, omega * d_rc);
        }
        gen_dt[r * m0 + r] = gen_dt[r * m0 + r].add(unit_exp.scale((v_grid[r] - v_grid[0]) * dt));
    }
    let mut p_mat = cplx_mat_exp(&gen_dt, m0)?;
    for slot in &mut p_mat {
        *slot = slot.mul(exp_mu0);
    }
    Ok(p_mat)
}

/// Price discrete barrier and/or Bermudan options under a leveraged Carr–Wu [`TimeChangedLevy`]
/// via Lo–Skindilias $M_v$-state `sinh` CIR CTMC coupled with cubic B-spline `BPROJ` FFT sweeps
/// in $O(M M_v^2 K \log K)$.
pub fn price_tclp_ctmc_bproj_barrier_bermudan<T: Real, L: LevyModel<T>>(
    model: &TimeChangedLevy<T, L>,
    spec: &BarrierBermudanSpec<T>,
    variance_states: usize,
) -> Result<BarrierBermudanReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (k_basis, barrier_info) = validate_barrier_bermudan_spec(spec)?;
        if !(5..=128).contains(&variance_states) {
            return Err(TimeChangedSatoError::InvalidInput(
                "variance_states must be in 5..=128",
            ));
        }
        model.validate_domain()?;

        let m_steps = spec.monitoring_dates;
        let dt = spec.expiry / m_steps as f64;
        let (c1_t, c2_t, _, c4_t) = model.cumulants(spec.rate, spec.div_yield, spec.expiry)?;
        if c2_t.val() <= 1e-18 {
            return Err(TimeChangedSatoError::InvalidModel(
                "CTMC-BPROJ requires strictly positive variance",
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
        let (v_grid, s0, q_mat, corr_dv) = build_tclp_cir_ctmc_operators(
            &model.clock,
            model.sigma_diff,
            model.rho,
            spec.expiry,
            variance_states,
        );
        let m0 = variance_states;
        let omega_base = model.base.martingale_compensator();
        let n_fft = 2 * k_basis;
        let z_min = -grid.dx * (grid.n0 as f64);
        let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / grid.dx;
        let df_dt = (-spec.rate * dt).exp();
        let expected_exp_dt = ((spec.rate - spec.div_yield) * dt).exp();

        let mut p_mats = Vec::with_capacity(n_fft);
        let mut zeta_weights = Vec::with_capacity(n_fft);
        let mut shift_phases = Vec::with_capacity(n_fft);
        for ell in 0..n_fft {
            let omega = d_omega * ell as f64;
            p_mats.push(build_tclp_ctmc_cf_matrix(
                model,
                omega,
                T::zero(),
                spec.rate,
                spec.div_yield,
                dt,
                omega_base,
                &v_grid,
                &q_mat,
                &corr_dv,
            )?);
            zeta_weights
                .push(dual_cubic_symbol(omega * grid.dx) * if ell == 0 { 0.5 } else { 1.0 });
            let ph = -z_min * omega;
            shift_phases.push((ph.cos(), ph.sin()));
        }
        let c_pref = T::one() / (grid.dx * k_basis as f64);

        let mut circ_hats = vec![vec![Vec::new(); m0]; m0];
        let (mut row_mass, mut row_exp) = (vec![T::zero(); m0], vec![T::zero(); m0]);
        for r in 0..m0 {
            for c in 0..m0 {
                let mut fft_buf = vec![(T::zero(), T::zero()); n_fft];
                for ell in 0..n_fft {
                    let p_rc = p_mats[ell][r * m0 + c];
                    let (sc, ss) = shift_phases[ell];
                    let zw = zeta_weights[ell];
                    fft_buf[ell] = (
                        (p_rc.re * sc - p_rc.im * ss) * zw,
                        (p_rc.re * ss + p_rc.im * sc) * zw,
                    );
                }
                radix2_fft_in_place(&mut fft_buf, false);
                let mut bar_beta = Vec::with_capacity(k_basis);
                for (j, &(re, _)) in fft_buf.iter().take(k_basis).enumerate() {
                    let beta_j = re * c_pref;
                    row_mass[r] += beta_j;
                    let z_j = z_min + grid.dx * j as f64;
                    if z_j.val() <= 680.0 {
                        row_exp[r] += beta_j * z_j.exp();
                    }
                    bar_beta.push(beta_j * (df_dt * grid.dx));
                }
                circ_hats[r][c] = build_proj_toeplitz_circulant_symbol(&bar_beta);
            }
        }
        let (mut max_mass_err, mut max_mart_err) = (T::zero(), T::zero());
        let exp_mom = cubic_bspline_exp_moment(grid.dx);
        for r in 0..m0 {
            max_mass_err = max_mass_err.max_val((grid.dx * row_mass[r] - T::one()).abs());
            max_mart_err = max_mart_err
                .max_val((grid.dx * exp_mom * row_exp[r] / expected_exp_dt - T::one()).abs());
        }

        let propagate_states = |thetas: &[Vec<T>]| -> Vec<Vec<T>> {
            let mut theta_hats = Vec::with_capacity(m0);
            for th in thetas {
                let mut buf = vec![(T::zero(), T::zero()); n_fft];
                for (j, &val) in th.iter().enumerate() {
                    buf[j].0 = val;
                }
                radix2_fft_in_place(&mut buf, false);
                theta_hats.push(buf);
            }
            let mut v_out = Vec::with_capacity(m0);
            for row_hats in &circ_hats {
                let mut acc = vec![(T::zero(), T::zero()); n_fft];
                for (hat_rc, th_c) in row_hats.iter().zip(theta_hats.iter()) {
                    for ell in 0..n_fft {
                        let ((ar, ai), (tr, ti)) = (hat_rc[ell], th_c[ell]);
                        acc[ell].0 += ar * tr - ai * ti;
                        acc[ell].1 += ar * ti + ai * tr;
                    }
                }
                radix2_fft_in_place(&mut acc, true);
                let mut vr: Vec<T> = acc.into_iter().take(k_basis).map(|(re, _)| re).collect();
                for (j, slot) in vr.iter_mut().enumerate() {
                    if j.abs_diff(grid.n0) > grid.cap_radius {
                        *slot = T::zero();
                    }
                }
                v_out.push(vr);
            }
            v_out
        };

        let price = grid.run_bproj_rollback(
            spec,
            barrier_info.as_ref(),
            m0,
            s0,
            |_step, batch_a, batch_b| {
                Ok((propagate_states(batch_a), batch_b.map(propagate_states)))
            },
        )?;
        if !price.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite TCLP CTMC-BPROJ option price",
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

/// Price a forward-start or multi-period locally/globally capped-floored cliquet option under
/// a leveraged Carr–Wu [`TimeChangedLevy`] via $M_v$-state Lo–Skindilias CIR CTMC matrix
/// characteristic functions coupled with cubic B-spline `PROJ` and Type-1 NUFFT
/// in $O(M M_v^2 K \log K)$.
pub fn price_tclp_forward_start_cliquet<T: Real, L: LevyModel<T>>(
    model: &TimeChangedLevy<T, L>,
    spec: &ForwardStartCliquetSpec<T>,
    variance_states: usize,
) -> Result<ForwardStartCliquetReport<T>, TimeChangedSatoError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_basis = validate_fwd_cliquet_spec(spec)?;
        if !(5..=128).contains(&variance_states) {
            return Err(TimeChangedSatoError::InvalidInput(
                "variance_states must be in 5..=128",
            ));
        }
        model.validate_domain()?;
        let n_fft = 2 * k_basis;
        let (v_grid, s0, q_mat, corr_dv) = build_tclp_cir_ctmc_operators(
            &model.clock,
            model.sigma_diff,
            model.rho,
            spec.expiry,
            variance_states,
        );
        let m0 = variance_states;
        let omega_base = model.base.martingale_compensator();

        match spec.kind {
            ForwardStartCliquetKind::ForwardStart {
                t_start,
                relative_strike,
                option_type,
                spot_proportional,
            } => {
                let delta = spec.expiry - t_start;
                let (c1, c2, _, c4) = model.cumulants(spec.rate, spec.div_yield, delta)?;
                if c2.val() <= 1e-18 {
                    return Err(TimeChangedSatoError::InvalidModel(
                        "TCLP forward-start requires strictly positive variance",
                    ));
                }
                let alpha = proj_cumulant_half_width(c1, c2, c4)?
                    .max_val(T::from_f64(2.2 * relative_strike.ln().val().abs()))
                    .max_val(T::from_f64(0.6));
                let dx = (alpha * 2.0) / k_basis as f64;
                let x_min = c1 - dx * (k_basis as f64 * 0.5);
                let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;

                let state_weights: Vec<Cx<T>> =
                    if t_start.val() == 0.0 && !t_start.has_nonzero_derivative_lanes() {
                        (0..m0)
                            .map(|s| if s == s0 { Cx::one() } else { Cx::zero() })
                            .collect()
                    } else {
                        let eta_0 = if spot_proportional {
                            T::one()
                        } else {
                            T::zero()
                        };
                        let p_init = build_tclp_ctmc_cf_matrix(
                            model,
                            T::zero(),
                            eta_0,
                            spec.rate,
                            spec.div_yield,
                            t_start,
                            omega_base,
                            &v_grid,
                            &q_mat,
                            &corr_dv,
                        )?;
                        let inv_carry = if spot_proportional {
                            (-(spec.rate - spec.div_yield) * t_start).exp()
                        } else {
                            T::one()
                        };
                        (0..m0)
                            .map(|c| p_init[s0 * m0 + c].scale(inv_carry))
                            .collect()
                    };

                let mut cf_samples = Vec::with_capacity(n_fft);
                for ell in 0..n_fft {
                    let p_del = build_tclp_ctmc_cf_matrix(
                        model,
                        d_omega * ell as f64,
                        T::zero(),
                        spec.rate,
                        spec.div_yield,
                        delta,
                        omega_base,
                        &v_grid,
                        &q_mat,
                        &corr_dv,
                    )?;
                    let mut sum = Cx::zero();
                    for (r, &wr) in state_weights.iter().enumerate() {
                        let mut row_s = Cx::zero();
                        for c in 0..m0 {
                            row_s = row_s.add(p_del[r * m0 + c]);
                        }
                        sum = sum.add(wr.mul(row_s));
                    }
                    cf_samples.push((sum.re, sum.im));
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
                let (c1_dt, c2_dt, _, c4_dt) = model.cumulants(spec.rate, spec.div_yield, dt)?;
                if c2_dt.val() <= 1e-18 {
                    return Err(TimeChangedSatoError::InvalidModel(
                        "TCLP cliquet requires strictly positive step variance",
                    ));
                }
                let x_lim = local_floor
                    .ln_1p()
                    .val()
                    .abs()
                    .max(local_cap.ln_1p().val().abs());
                let alpha = proj_cumulant_half_width(c1_dt, c2_dt, c4_dt)?
                    .max_val(T::from_f64(2.2 * x_lim))
                    .max_val(T::from_f64(0.45));
                let dx = (alpha * 2.0) / k_basis as f64;
                let x_min = c1_dt - dx * (k_basis as f64 * 0.5);
                let d_omega = T::from_f64(std::f64::consts::TAU / n_fft as f64) / dx;

                let span_sum = (local_cap - local_floor) * reset_dates as f64;
                let pad = span_sum * 0.35 + T::from_f64(0.15);
                let s_min = local_floor * reset_dates as f64 - pad;
                let ds = (local_cap * reset_dates as f64 + pad - s_min) / k_basis as f64;
                let ds_period = ds * n_fft as f64;
                let d_xi = T::from_f64(std::f64::consts::TAU / n_fft as f64) / ds;

                let mut p_mats = Vec::with_capacity(n_fft);
                let mut zeta_weights = Vec::with_capacity(n_fft);
                let mut shift_phases = Vec::with_capacity(n_fft);
                for ell in 0..n_fft {
                    let omega = d_omega * ell as f64;
                    p_mats.push(build_tclp_ctmc_cf_matrix(
                        model,
                        omega,
                        T::zero(),
                        spec.rate,
                        spec.div_yield,
                        dt,
                        omega_base,
                        &v_grid,
                        &q_mat,
                        &corr_dv,
                    )?);
                    zeta_weights
                        .push(dual_cubic_symbol(omega * dx) * if ell == 0 { 0.5 } else { 1.0 });
                    let ph = -x_min * omega;
                    shift_phases.push((ph.cos(), ph.sin()));
                }
                let c_pref = T::one() / (dx * k_basis as f64);

                let mut m_cf = vec![vec![(T::zero(), T::zero()); m0 * m0]; n_fft];
                for r in 0..m0 {
                    for c in 0..m0 {
                        let mut fft_buf = vec![(T::zero(), T::zero()); n_fft];
                        for ell in 0..n_fft {
                            let p_rc = p_mats[ell][r * m0 + c];
                            let (sc, ss) = shift_phases[ell];
                            let zw = zeta_weights[ell];
                            fft_buf[ell] = (
                                (p_rc.re * sc - p_rc.im * ss) * zw,
                                (p_rc.re * ss + p_rc.im * sc) * zw,
                            );
                        }
                        radix2_fft_in_place(&mut fft_buf, false);
                        let betas_rc: Vec<T> = fft_buf
                            .iter()
                            .take(k_basis)
                            .map(|&(re, _)| re * c_pref)
                            .collect();
                        let cf_rc = clipped_return_cf_from_betas(
                            &betas_rc,
                            x_min,
                            dx,
                            local_floor,
                            local_cap,
                            d_xi,
                            n_fft,
                            ds_period,
                        );
                        for ell in 0..n_fft {
                            m_cf[ell][r * m0 + c] = cf_rc[ell];
                        }
                    }
                }

                let mut cf_total = Vec::with_capacity(n_fft);
                for mat in &m_cf {
                    let mut u = vec![(T::one(), T::zero()); m0];
                    let mut next_u = vec![(T::zero(), T::zero()); m0];
                    for _ in 0..reset_dates {
                        for r in 0..m0 {
                            let (mut ar, mut ai) = (T::zero(), T::zero());
                            for c in 0..m0 {
                                let ((mr, mi), (ur, ui)) = (mat[r * m0 + c], u[c]);
                                ar += mr * ur - mi * ui;
                                ai += mr * ui + mi * ur;
                            }
                            next_u[r] = (ar, ai);
                        }
                        core::mem::swap(&mut u, &mut next_u);
                    }
                    cf_total.push(u[s0]);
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
