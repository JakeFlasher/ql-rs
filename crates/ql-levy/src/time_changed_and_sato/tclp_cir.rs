//! Carr–Wu (2004) Leveraged Time-Changed Lévy Processes (`TimeChangedLevy<T, L>`) with CIR
//! Stochastic Activity Clock, Branch-Cut-Free Little-Heston-Trap Complex Riccati Laplace
//! Transform, Exact Degree-4 Taylor-Ring (`T[w]/(w^5)`) Cumulant Propagation, Lo–Skindilias
//! `sinh`-Mesh CIR CTMC Generator, and Multi-Period `CTMC-BPROJ` Barrier / Bermudan /
//! Forward-Start / Cliquet Exotic Pricing.

use super::forward::{ReturnGrid, SumGrid, local_limits, reset_interval};
use super::{
    AlignedBarrierGrid, BarrierBermudanReport, BarrierBermudanSpec, Cx, ExerciseStyle,
    ForwardStartCliquetKind, ForwardStartCliquetReport, ForwardStartCliquetSpec, Jet4,
    LevySimdCharExponent, MomentCertifiedCosBounds, MomentCertifiedCosConfig,
    MomentCertifiedCosReport, NormalInverseGaussian, SimdCx, TimeChangedSatoError,
    cos_price_strip_from_cf, cos_price_strip_simd_f64, cplx_mat_exp, cubic_bspline_exp_moment,
    decay_weights, dual_cubic_symbol, levy_unit_pricing_cumulants, project_cubic_from_cf,
    simd_sin_cos, softplus, validate_barrier_bermudan_spec, validate_fwd_cliquet_spec,
};
use crate::fft::radix2_fft_in_place;
use crate::proj::{
    OccupationContractKind, ProjBarrierSide, ProjOccupationSpec, ProjSplineOrder,
    price_proj_occupation,
};
use crate::time_changed_and_sato::PricingExponent;
use crate::{
    BlackScholesLevy, CgmyProcess, KouJumpDiffusion, LevyModel, VarianceGamma,
    build_proj_toeplitz_circulant_symbol,
};
use core::simd::prelude::SimdPartialOrd;
use ql_ad::{F64x8, Real, ScaledJetCoeff, SimdReal};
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
        let (initial, drift) = decay_weights(self.kappa * expiry);
        (self.v0 * initial + self.theta * drift) * expiry
    }

    // Expand the Riccati ODE directly in time when kappa*T is small.
    // Taking the square root in the closed form would divide successive
    // frequency coefficients by powers of kappa. At kappa = 0 the fourth
    // coefficient of B is a polynomial of degree at most seven in time.
    fn short_time_jets(&self, lambda: Jet4<T>, kstar: Jet4<T>, expiry: T) -> (Jet4<T>, Jet4<T>) {
        let zero = Jet4::constant(T::zero());
        let mut coeff = [zero; 24];
        let half_xi2 = self.xi * self.xi * 0.5;
        coeff[1] = lambda.scale(-expiry);
        for n in 1..coeff.len() - 1 {
            let square = (1..n).fold(zero, |sum, i| sum.add(coeff[i].mul(coeff[n - i])));
            coeff[n + 1] = square
                .scale(half_xi2)
                .sub(kstar.mul(coeff[n]))
                .scale(expiry / (n + 1) as f64);
        }
        let (mut b, mut integral) = (zero, zero);
        for (n, term) in coeff.into_iter().enumerate().skip(1) {
            b = b.add(term);
            integral = integral.add(term.scale(T::from_f64(1. / (n + 1) as f64)));
        }
        (integral.scale(self.kappa * self.theta * expiry), b)
    }
}

// The Laplace transform of activity at the fixing has logarithm
// b * [initial / (1 - z) - drift * log(1 - z) / z], z = scale * b.
// The share measure changes mean reversion only up to the fixing.
#[derive(Clone, Copy)]
struct FixingClock<T: Real> {
    initial: T,
    drift: T,
    scale: T,
}

impl<T: Real> FixingClock<T> {
    fn log_mgf(self, b: Cx<T>) -> Cx<T> {
        let z = b.scale(self.scale);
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
        b.mul(log_factor)
            .scale(self.drift)
            .add(b.scale(self.initial).div(one_m_z))
    }

    fn cumulants(self, b: Jet4<T>) -> Jet4<T> {
        let z = b.scale(self.scale);
        // b has zero constant coefficient, so terms in b*z^4 vanish.
        let mut f = Jet4::constant(self.initial + self.drift * 0.25);
        for m in (1..=3).rev() {
            f = Jet4::constant(self.initial + self.drift / m as f64).add(z.mul(f));
        }
        b.mul(f)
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

    fn stochastic_clock(&self) -> bool {
        self.clock.xi.val() > 0. || self.clock.xi.has_nonzero_derivative_lanes()
    }

    fn narrow_gaussian(&self, c2: T) -> bool {
        self.stochastic_clock()
            && c2.val() <= f64::EPSILON.sqrt()
            && self.base.gaussian_diffusion_vol().is_some()
    }

    fn terminal_law(&self, expiry: T, c2: T) -> Option<crate::LevyComponent<T>> {
        // For a stochastic clock the mean-clock Black price serves only as
        // a control variate, with the correction added after pricing.
        if expiry.val() <= 0. || (self.stochastic_clock() && !self.narrow_gaussian(c2)) {
            return None;
        }
        let speed = self.clock.expected_integrated_clock(expiry) / expiry;
        super::nig_and_sato::simple_terminal_law(&self.base, T::one(), speed, self.sigma_diff)
    }

    /// Closed-form Andersen–Piterbarg (2007) / Keller-Ressel (2011) $u = 0$ CIR moment-explosion
    /// horizon $T^*(\eta)$ when $\Lambda_0(\eta) < 0$; returns `None` when $T^*(\eta) = +\infty$.
    fn cir_moment_explosion_horizon(&self, eta: f64, omega_base: f64) -> Option<f64> {
        let xi = self.clock.xi.val();
        if xi <= 0. || (0.0..=1.0).contains(&eta) {
            return None;
        }
        let half_sig2 = self.sigma_diff.val().powi(2) * 0.5;
        let lam0 = if let Some(sigma) = self.base.gaussian_diffusion_vol() {
            (half_sig2 + 0.5 * sigma.val().powi(2)) * eta * (1. - eta)
        } else {
            let psi = ql_ad::TapeScope::probe(|| {
                self.base
                    .pricing_exponent(T::zero(), T::from_f64(eta))
                    .0
                    .val()
            });
            half_sig2 * eta * (1. - eta) - eta.mul_add(omega_base, psi)
        };
        if !lam0.is_finite() {
            return Some(0.);
        }
        // Any negative lambda admits a finite horizon when kappa* < 0,
        // however close the moment order is to one.
        if lam0 >= 0. {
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
                Some((2. * (s.ln() - xi.ln()) - (-2. * lam0).ln()) / d0)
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
        let iz = Cx::new(eta, u);
        let psi_tilde = self.base.compensated_shifted(u, eta, T::one(), omega_base);
        let half_sig2 = self.sigma_diff * self.sigma_diff * 0.5;
        let z2_plus_iz = Cx::new(u * u + eta * (T::one() - eta), u * (T::one() - eta * 2.0));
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
        self.riccati(lambda, kstar, expiry)
    }

    fn riccati(
        &self,
        lambda: Cx<T>,
        kstar: Cx<T>,
        expiry: T,
    ) -> Result<(Cx<T>, Cx<T>), TimeChangedSatoError> {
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
            // Rationalize d+kappa* before the clock horizon is approached.
            let neg_g_plus = lambda.scale(xi2 * 2.).div(d_minus).div(d_minus);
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
            let omega_base = self.base.pricing_compensator();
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

    /// Andersen–Piterbarg correction to the mean-clock Black price in the
    /// narrow Gaussian limit. Use z = u * width so the ATM right vega is
    /// regular at zero. For independent clocks it is proportional to E[sqrt(I)].
    #[allow(clippy::too_many_arguments)]
    fn narrow_clock_correction(
        &self,
        spot: T,
        strikes: &[T],
        rate: T,
        div: T,
        t: T,
        width: T,
        prices: &mut [T],
    ) -> Result<(), TimeChangedSatoError> {
        if width.val() == 0. && !width.has_nonzero_derivative_lanes() {
            return Ok(());
        }
        let carry = (rate - div) * t;
        let forward = spot * carry.exp();
        let phase: Vec<_> = strikes
            .iter()
            .map(|&k| {
                // Use the same sub-ULP forward gap as the Black control.
                let x = if carry.val().abs() < 1e-8 || !forward.val().is_normal() {
                    crate::cos::forward_log_ratio(spot, k, carry)
                } else {
                    ql_math::scaled_math::log_ratio(forward, k)
                };
                if width.val() == 0. {
                    (x.val() == 0. && !x.has_nonzero_derivative_lanes()).then_some(T::zero())
                } else {
                    (x.val().abs() <= 40. * width.val()).then(|| x / width)
                }
            })
            .collect();
        if phase.iter().all(Option::is_none) {
            return Ok(());
        }
        let mean = self.clock.expected_integrated_clock(t);
        let lever =
            if self.sigma_diff.val() == 0. && !self.sigma_diff.has_nonzero_derivative_lanes() {
                T::zero()
            } else if self
                .base
                .gaussian_diffusion_vol()
                .is_some_and(|s| s.val() == 0. && !s.has_nonzero_derivative_lanes())
            {
                // Cancel the common diffusion scale analytically, including at zero.
                self.rho * self.clock.xi / mean.sqrt()
            } else {
                self.rho * self.clock.xi * (self.sigma_diff / width)
            };
        let eval = |z: f64| {
            let den = width * width * 0.25 + z * z;
            let lambda = Cx::from_real(den * 0.5 / mean);
            let kstar = Cx::new(self.clock.kappa - lever * width * 0.5, -lever * z);
            let (a, b) = self.riccati(lambda, kstar, t)?;
            Ok::<_, TimeChangedSatoError>((den, a.add(b.scale(self.clock.v0))))
        };
        let mut end = 16.;
        while ql_ad::TapeScope::probe(|| eval(end).map(|(_, x)| x.re.val()))? > -40. {
            if end >= 16_384. {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "CIR Fourier tail unresolved",
                ));
            }
            end *= 2.;
        }
        let freq = phase
            .iter()
            .flatten()
            .map(|p| p.val().abs())
            .fold(0., f64::max);
        let nodes = crate::multi_asset_fourier::build_halfline_gl16(end, 0.5, freq, 6, 1024)
            .ok_or(TimeChangedSatoError::NumericalFailure(
                "CIR quadrature work limit",
            ))?;
        let mut correction = vec![T::zero(); prices.len()];
        for (z, w) in nodes {
            let (den, h) = eval(z)?;
            let cv = -den * 0.5;
            let amp = h.re.exp();
            let re = if (cv.val() - h.re.val()).abs() < 0.5 {
                let sine = (h.im * 0.5).sin();
                amp * ((cv - h.re).exp_m1() + sine * sine * 2.)
            } else {
                cv.exp() - amp * h.im.cos()
            };
            let im = amp * h.im.sin();
            for (p, sum) in phase.iter().zip(&mut correction) {
                if let Some(p) = p {
                    let angle = *p * z;
                    *sum += (re * angle.cos() + im * angle.sin()) * w / den;
                }
            }
        }
        let scale = crate::fft::discount(div, t * 0.5)(spot.sqrt()) * width / std::f64::consts::PI;
        let half_df_r = crate::fft::discount(rate, t * 0.5);
        for ((v, k), c) in prices.iter_mut().zip(strikes).zip(correction) {
            *v += scale * half_df_r(k.sqrt()) * c;
            if !v.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite CIR narrow price",
                ));
            }
        }
        Ok(())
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

    fn fixing_clock(&self, start: T, share: bool) -> Option<FixingClock<T>> {
        if start.val() == 0. && !start.has_nonzero_derivative_lanes() {
            return None;
        }
        let k = if share {
            self.clock.kappa - self.rho * self.sigma_diff * self.clock.xi
        } else {
            self.clock.kappa
        };
        let kt = k * start;
        let h = start * decay_weights(kt).0;
        Some(FixingClock {
            initial: self.clock.v0 * (-kt).exp(),
            drift: self.clock.kappa * self.clock.theta * h,
            scale: self.clock.xi * self.clock.xi * h * 0.5,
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
        self.increment_cumulants(rate, div_yield, expiry, None)
    }

    fn increment_cumulants(
        &self,
        rate: T,
        div_yield: T,
        expiry: T,
        clock: Option<FixingClock<T>>,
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
            let omega_l = self.base.pricing_compensator();
            let (k1_l, k2_l, k3_l, k4_l) = levy_unit_pricing_cumulants(&self.base)?;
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
            let (a_jet, b_jet) = if self.clock.kappa.val() * expiry.val() < 0.05 {
                self.clock.short_time_jets(lambda, kstar, expiry)
            } else {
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

                (a_jet, b_jet)
            };

            let carry = Jet4::from_coeffs([
                T::zero(),
                (rate - div_yield) * expiry,
                T::zero(),
                T::zero(),
                T::zero(),
            ]);
            let initial = clock.map_or_else(|| b_jet.scale(self.clock.v0), |c| c.cumulants(b_jet));
            let total = carry.add(a_jet).add(initial);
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
            let carry = rate - div_yield;
            let prefactor = if spot_proportional {
                carry * t_start
            } else {
                T::zero()
            };
            self.increment_cf(
                u,
                carry,
                t_end - t_start,
                self.fixing_clock(t_start, spot_proportional),
                prefactor,
                self.base.pricing_compensator(),
            )
        })
    }

    fn increment_cf(
        &self,
        u: T,
        carry: T,
        delta: T,
        clock: Option<FixingClock<T>>,
        log_prefactor: T,
        omega_base: T,
    ) -> Result<(T, T), TimeChangedSatoError> {
        let (a, b) = self.riccati_ab_shifted_unchecked(u, T::zero(), delta, omega_base)?;
        let log_laplace = clock.map_or_else(|| b.scale(self.clock.v0), |c| c.log_mgf(b));
        let out = Cx::new(log_prefactor, u * carry * delta)
            .add(a)
            .add(log_laplace)
            .exp();
        if !out.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite TCLP forward-start CF",
            ));
        }
        Ok((out.re, out.im))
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
    fn forward_cf_simd(&self, u: F64x8, expiry: f64, omega_base: f64) -> (F64x8, F64x8) {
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
        let (phi1, phi2) = d.scale(t_v).phi1_phi2();
        let q = r_minus.scale(F64x8::splat(-expiry * 0.5)).mul(phi1);
        let w = q.scale(xi2);
        let one_m_w = SimdCx::splat(1., 0.).sub(w);
        let b_cir = lambda.scale(-t_v).mul(phi1).div(one_m_w);

        // Separate the leading term just as in the scalar Riccati step.
        let small = w.abs().simd_lt(F64x8::splat(0.05));
        let mut a_inner = SimdCx::splat(0., 0.);
        if small.any() {
            let lead = r_minus.mul(d).mul(phi2).scale(t_v * t_v);
            let mut tail = SimdCx::splat(1.0 / 21.0, 0.0);
            for m in (2..=20).rev() {
                tail = SimdCx::splat(1.0 / m as f64, 0.0).add(w.mul(tail));
            }
            a_inner = lead.add(q.mul(w).mul(tail).scale(F64x8::splat(2.0)));
        }
        if !small.all() {
            let direct = r_minus
                .scale(t_v)
                .sub(one_m_w.ln().scale(F64x8::splat(2.0) / xi2));
            a_inner = SimdCx::select(small, a_inner, direct);
        }
        let a_cir = a_inner.scale(F64x8::splat(self.clock.kappa * self.clock.theta));
        let log_re = a_cir.re + b_cir.re * F64x8::splat(self.clock.v0);
        let log_im = a_cir.im + b_cir.im * F64x8::splat(self.clock.v0);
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
    cos_tclp_mixed(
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
pub(super) fn cos_tclp_mixed<T: Real, L: LevyModel<T>>(
    model: &TimeChangedLevy<T, L>,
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
        model.validate_domain()?;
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
        let omega_base = model.base.pricing_compensator();
        let law = model.terminal_law(expiry, c2);
        let mut report = cos_price_strip_from_cf(
            spot,
            strikes,
            option_type,
            option_types,
            rate,
            div_yield,
            expiry,
            (c1, c2, c4),
            law,
            cfg,
            |u| {
                let (a_cir, b_cir) =
                    model.riccati_ab_shifted_unchecked(u, T::zero(), expiry, omega_base)?;
                let val = Cx::new(
                    a_cir.re + b_cir.re * model.clock.v0,
                    a_cir.im + b_cir.im * model.clock.v0,
                )
                .exp();
                Ok((val.re, val.im))
            },
        )?;
        if model.stochastic_clock()
            && let Some(sigma) = law.and_then(|m| m.gaussian_diffusion_vol())
        {
            model.narrow_clock_correction(
                spot,
                strikes,
                rate,
                div_yield,
                expiry,
                sigma * expiry.sqrt(),
                &mut report.prices,
            )?;
        }
        Ok(report)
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
    let (c1, c2, _, c4) = model.cumulants(0., 0., expiry)?;
    if expiry > 0. && model.narrow_gaussian(c2) {
        let report = cos_tclp_mixed(
            model,
            spot,
            strikes,
            rate,
            div_yield,
            expiry,
            OptionType::Call,
            Some(option_types),
            cfg,
        )?;
        return Ok((report.prices, report.bounds));
    }
    let omega_base = model.base.pricing_compensator();
    cos_price_strip_simd_f64(
        spot,
        strikes,
        option_types,
        rate,
        div_yield,
        expiry,
        (c1, c2, c4),
        model.terminal_law(expiry, c2),
        cfg,
        |u| model.forward_cf_simd(u, expiry, omega_base),
    )
}

// ============================================================================
// 2. Lo–Skindilias Conservative CTMC Generator & TCLP CTMC-BPROJ Exotics
// ============================================================================

struct ClockedLevy<'a, T: Real, L: LevyModel<T>> {
    base: &'a L,
    speed: T,
    sigma_diff: T,
}

impl<T: Real, L: LevyModel<T>> LevyModel<T> for ClockedLevy<'_, T, L> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.base.exponential_moment_is_finite(beta)
    }

    fn gaussian_diffusion_vol(&self) -> Option<T> {
        self.base.gaussian_diffusion_vol().map(|s| {
            let base_vol = if s.same_value_and_risk(&T::zero()) {
                self.sigma_diff
            } else if self.sigma_diff.same_value_and_risk(&T::zero()) {
                s
            } else {
                ql_math::scaled_math::hypot(s, self.sigma_diff)
            };
            base_vol * self.speed.sqrt()
        })
    }

    fn centered_exponent(&self, u: T, beta: T) -> Option<(T, T)> {
        self.base.centered_exponent(u, beta).map(|(re, im)| {
            let diff = crate::diffusion_exponent(self.sigma_diff, Cx::new(beta, u));
            ((re + diff.re) * self.speed, (im + diff.im) * self.speed)
        })
    }

    fn martingale_compensator(&self) -> T {
        let diff_m1 = crate::diffusion_exponent(self.sigma_diff, Cx::one()).re;
        (self.base.martingale_compensator() - diff_m1) * self.speed
    }

    fn char_exponent(&self, u: T) -> (T, T) {
        let (re, im) = self.base.char_exponent(u);
        let diff = crate::diffusion_exponent(self.sigma_diff, Cx::new(T::zero(), u));
        ((re + diff.re) * self.speed, (im + diff.im) * self.speed)
    }

    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        let (re, im) = self.base.char_exponent_shifted(u, beta);
        let diff = crate::diffusion_exponent(self.sigma_diff, Cx::new(beta, u));
        ((re + diff.re) * self.speed, (im + diff.im) * self.speed)
    }

    fn cumulants(&self, r: T, q: T, tau: T) -> (T, T, T) {
        let (b1, b2, b4) = self.base.cumulants(T::zero(), T::zero(), self.speed * tau);
        let diff_var = T::sum_products(&[(
            ScaledJetCoeff::from_f64(1.),
            [self.sigma_diff, self.sigma_diff, self.speed, tau],
        )]);
        ((r - q) * tau + b1 - diff_var * 0.5, b2 + diff_var, b4)
    }
}

fn cplx_mat_mul_generic<T: Real>(a: &[Cx<T>], b: &[Cx<T>], m: usize) -> Vec<Cx<T>> {
    let mut out = vec![Cx::zero(); m * m];
    for i in 0..m {
        let row_i = i * m;
        for k in 0..m {
            let aik = a[row_i + k];
            if aik.re.val() == 0.0
                && aik.im.val() == 0.0
                && !aik.re.has_nonzero_derivative_lanes()
                && !aik.im.has_nonzero_derivative_lanes()
            {
                continue;
            }
            let row_k = k * m;
            for j in 0..m {
                out[row_i + j] = out[row_i + j].add(aik.mul(b[row_k + j]));
            }
        }
    }
    out
}

fn mat_mul_sparse_soa_f64(
    a: (&[f64], &[f64]),
    b: (&[f64], &[f64]),
    c: (&mut [f64], &mut [f64]),
    b_range: (&[usize], &[usize]),
    m: usize,
    a_thresh: f64,
) {
    let ((ar, ai), (br, bi), (cr, ci), (b_lo, b_hi)) = (a, b, c, b_range);
    cr.fill(0.0);
    ci.fill(0.0);
    for i in 0..m {
        let row_i = i * m;
        for k in 0..m {
            let x = ar[row_i + k];
            let y = ai[row_i + k];
            if x.abs() + y.abs() <= a_thresh {
                continue;
            }
            let lo = b_lo[k];
            let hi = b_hi[k];
            if lo > hi {
                continue;
            }
            let row_k = k * m;
            let c_re = &mut cr[row_i + lo..=row_i + hi];
            let c_im = &mut ci[row_i + lo..=row_i + hi];
            let b_re = &br[row_k + lo..=row_k + hi];
            let b_im = &bi[row_k + lo..=row_k + hi];
            for j in 0..c_re.len() {
                let brj = b_re[j];
                let bij = b_im[j];
                c_re[j] += x * brj - y * bij;
                c_im[j] += x * bij + y * brj;
            }
        }
    }
}

fn compute_row_ranges_f64(
    ar: &[f64],
    ai: &[f64],
    m: usize,
    thresh: f64,
    lo: &mut [usize],
    hi: &mut [usize],
) {
    for i in 0..m {
        let row_i = i * m;
        let mut r_lo = m;
        let mut r_hi = 0usize;
        for j in 0..m {
            if ar[row_i + j].abs() + ai[row_i + j].abs() > thresh {
                if r_lo == m {
                    r_lo = j;
                }
                r_hi = j;
            }
        }
        lo[i] = r_lo;
        hi[i] = r_hi;
    }
}

fn cplx_solve_soa_f64(
    qr: &mut [f64],
    qi: &mut [f64],
    xr: &mut [f64],
    xi: &mut [f64],
    m: usize,
) -> Result<(), TimeChangedSatoError> {
    for col in 0..m {
        let mut pivot_row = col;
        let mut best_mag = qr[col * m + col].hypot(qi[col * m + col]);
        for r in (col + 1)..m {
            let mag = qr[r * m + col].hypot(qi[r * m + col]);
            if mag > best_mag {
                best_mag = mag;
                pivot_row = r;
            }
        }
        if !best_mag.is_finite() || best_mag < 1e-14 {
            return Err(TimeChangedSatoError::NumericalFailure(
                "singular matrix in Pade complex LU solve",
            ));
        }
        if pivot_row != col {
            for j in 0..m {
                qr.swap(col * m + j, pivot_row * m + j);
                qi.swap(col * m + j, pivot_row * m + j);
                xr.swap(col * m + j, pivot_row * m + j);
                xi.swap(col * m + j, pivot_row * m + j);
            }
        }
        let pr = qr[col * m + col];
        let pi = qi[col * m + col];
        let row_c = col * m;
        for r in (col + 1)..m {
            let row_r = r * m;
            let (nr, ni) = (qr[row_r + col], qi[row_r + col]);
            if nr == 0.0 && ni == 0.0 {
                continue;
            }
            let (fr, fi) = if pr.abs() >= pi.abs() {
                let t = pi / pr;
                let d = pr + pi * t;
                ((nr + ni * t) / d, (ni - nr * t) / d)
            } else {
                let t = pr / pi;
                let d = pi + pr * t;
                ((nr * t + ni) / d, (ni * t - nr) / d)
            };
            qr[row_r + col] = 0.0;
            qi[row_r + col] = 0.0;
            for j in (col + 1)..m {
                let (cr, ci) = (qr[row_c + j], qi[row_c + j]);
                if cr != 0.0 || ci != 0.0 {
                    qr[row_r + j] -= fr * cr - fi * ci;
                    qi[row_r + j] -= fr * ci + fi * cr;
                }
            }
            for j in 0..m {
                let (cr, ci) = (xr[row_c + j], xi[row_c + j]);
                if cr != 0.0 || ci != 0.0 {
                    xr[row_r + j] -= fr * cr - fi * ci;
                    xi[row_r + j] -= fr * ci + fi * cr;
                }
            }
        }
    }
    for col in (0..m).rev() {
        let row_c = col * m;
        for k in (col + 1)..m {
            let (ar, ai) = (qr[row_c + k], qi[row_c + k]);
            if ar == 0.0 && ai == 0.0 {
                continue;
            }
            let row_k = k * m;
            for j in 0..m {
                let (kr, ki) = (xr[row_k + j], xi[row_k + j]);
                xr[row_c + j] -= ar * kr - ai * ki;
                xi[row_c + j] -= ar * ki + ai * kr;
            }
        }
        let pr = qr[row_c + col];
        let pi = qi[row_c + col];
        if pr.abs() >= pi.abs() {
            let t = pi / pr;
            let d = pr + pi * t;
            for j in 0..m {
                let (nr, ni) = (xr[row_c + j], xi[row_c + j]);
                xr[row_c + j] = (nr + ni * t) / d;
                xi[row_c + j] = (ni - nr * t) / d;
            }
        } else {
            let t = pr / pi;
            let d = pi + pr * t;
            for j in 0..m {
                let (nr, ni) = (xr[row_c + j], xi[row_c + j]);
                xr[row_c + j] = (nr * t + ni) / d;
                xi[row_c + j] = (ni * t - nr) / d;
            }
        }
    }
    Ok(())
}

/// Higham (2005) scaling-and-squaring diagonal `[13/13]` Padé matrix exponential in `f64` SoA
/// with exact banded/active-row range tracking.
fn cplx_mat_exp_f64(a: &[Cx<f64>], m: usize) -> Result<Vec<Cx<f64>>, TimeChangedSatoError> {
    let n = m * m;
    let mut norm1 = 0.0_f64;
    for j in 0..m {
        let mut col_sum = 0.0_f64;
        for i in 0..m {
            let e = a[i * m + j];
            if !e.re.is_finite() || !e.im.is_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite entry in CTMC matrix exponential",
                ));
            }
            let mag = e.re.hypot(e.im);
            if !mag.is_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite entry in CTMC matrix exponential",
                ));
            }
            col_sum += mag;
        }
        norm1 = norm1.max(col_sum);
    }
    const THETA_13: f64 = 5.371_920_351_148_152;
    let s = if norm1 <= THETA_13 {
        0usize
    } else {
        (norm1 / THETA_13).log2().ceil().max(0.0) as usize
    };
    if s > 64 {
        return Err(TimeChangedSatoError::NumericalFailure(
            "excessive matrix norm in CTMC matrix exponential",
        ));
    }
    let scale = 0.5_f64.powi(s as i32);
    let mut ar = Vec::with_capacity(n);
    let mut ai = Vec::with_capacity(n);
    for e in a {
        ar.push(e.re * scale);
        ai.push(e.im * scale);
    }
    let (mut lo, mut hi) = (vec![0usize; m], vec![0usize; m]);
    let (mut a2r, mut a2i) = (vec![0.0; n], vec![0.0; n]);
    let (mut a4r, mut a4i) = (vec![0.0; n], vec![0.0; n]);
    let (mut a6r, mut a6i) = (vec![0.0; n], vec![0.0; n]);
    compute_row_ranges_f64(&ar, &ai, m, 0.0, &mut lo, &mut hi);
    mat_mul_sparse_soa_f64(
        (&ar, &ai),
        (&ar, &ai),
        (&mut a2r, &mut a2i),
        (&lo, &hi),
        m,
        0.0,
    );
    compute_row_ranges_f64(&a2r, &a2i, m, 0.0, &mut lo, &mut hi);
    mat_mul_sparse_soa_f64(
        (&a2r, &a2i),
        (&a2r, &a2i),
        (&mut a4r, &mut a4i),
        (&lo, &hi),
        m,
        0.0,
    );
    mat_mul_sparse_soa_f64(
        (&a4r, &a4i),
        (&a2r, &a2i),
        (&mut a6r, &mut a6i),
        (&lo, &hi),
        m,
        0.0,
    );

    const B: [f64; 14] = [
        64_764_752_532_480_000.0,
        32_382_376_266_240_000.0,
        7_771_770_303_897_600.0,
        1_187_353_796_428_800.0,
        129_060_195_264_000.0,
        10_559_470_521_600.0,
        670_442_572_800.0,
        33_522_128_640.0,
        1_323_241_920.0,
        40_840_800.0,
        960_960.0,
        16_380.0,
        182.0,
        1.0,
    ];
    let (mut t1r, mut t1i) = (vec![0.0; n], vec![0.0; n]);
    let (mut t2r, mut t2i) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..n {
        t1r[k] = B[13] * a6r[k] + B[11] * a4r[k] + B[9] * a2r[k];
        t1i[k] = B[13] * a6i[k] + B[11] * a4i[k] + B[9] * a2i[k];
    }
    compute_row_ranges_f64(&t1r, &t1i, m, 0.0, &mut lo, &mut hi);
    mat_mul_sparse_soa_f64(
        (&a6r, &a6i),
        (&t1r, &t1i),
        (&mut t2r, &mut t2i),
        (&lo, &hi),
        m,
        0.0,
    );
    for k in 0..n {
        t2r[k] += B[7] * a6r[k] + B[5] * a4r[k] + B[3] * a2r[k];
        t2i[k] += B[7] * a6i[k] + B[5] * a4i[k] + B[3] * a2i[k];
    }
    for d in 0..m {
        t2r[d * m + d] += B[1];
    }
    let (mut ur, mut ui) = (vec![0.0; n], vec![0.0; n]);
    compute_row_ranges_f64(&t2r, &t2i, m, 0.0, &mut lo, &mut hi);
    mat_mul_sparse_soa_f64(
        (&ar, &ai),
        (&t2r, &t2i),
        (&mut ur, &mut ui),
        (&lo, &hi),
        m,
        0.0,
    );

    for k in 0..n {
        t1r[k] = B[12] * a6r[k] + B[10] * a4r[k] + B[8] * a2r[k];
        t1i[k] = B[12] * a6i[k] + B[10] * a4i[k] + B[8] * a2i[k];
    }
    let (mut vr, mut vi) = (vec![0.0; n], vec![0.0; n]);
    compute_row_ranges_f64(&t1r, &t1i, m, 0.0, &mut lo, &mut hi);
    mat_mul_sparse_soa_f64(
        (&a6r, &a6i),
        (&t1r, &t1i),
        (&mut vr, &mut vi),
        (&lo, &hi),
        m,
        0.0,
    );
    for k in 0..n {
        vr[k] += B[6] * a6r[k] + B[4] * a4r[k] + B[2] * a2r[k];
        vi[k] += B[6] * a6i[k] + B[4] * a4i[k] + B[2] * a2i[k];
    }
    for d in 0..m {
        vr[d * m + d] += B[0];
    }

    let (mut qr, mut qi) = (vec![0.0; n], vec![0.0; n]);
    let (mut rr, mut ri) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..n {
        qr[k] = vr[k] - ur[k];
        qi[k] = vi[k] - ui[k];
        rr[k] = vr[k] + ur[k];
        ri[k] = vi[k] + ui[k];
    }
    cplx_solve_soa_f64(&mut qr, &mut qi, &mut rr, &mut ri, m)?;
    let (mut tr, mut ti) = (vec![0.0; n], vec![0.0; n]);
    for _ in 0..s {
        let mut max_entry = 0.0_f64;
        for k in 0..n {
            max_entry = max_entry.max(rr[k].abs() + ri[k].abs());
        }
        let thresh = if max_entry <= 2.0 { 1e-45 } else { 0.0 };
        compute_row_ranges_f64(&rr, &ri, m, thresh, &mut lo, &mut hi);
        mat_mul_sparse_soa_f64(
            (&rr, &ri),
            (&rr, &ri),
            (&mut tr, &mut ti),
            (&lo, &hi),
            m,
            thresh,
        );
        core::mem::swap(&mut rr, &mut tr);
        core::mem::swap(&mut ri, &mut ti);
    }
    Ok(rr
        .into_iter()
        .zip(ri)
        .map(|(re, im)| Cx::new(re, im))
        .collect())
}

fn cplx_mat_mul_f64(a: &[Cx<f64>], b: &[Cx<f64>], m: usize) -> Vec<Cx<f64>> {
    let n = m * m;
    let mut ar = Vec::with_capacity(n);
    let mut ai = Vec::with_capacity(n);
    let mut br = Vec::with_capacity(n);
    let mut bi = Vec::with_capacity(n);
    for e in a {
        ar.push(e.re);
        ai.push(e.im);
    }
    for e in b {
        br.push(e.re);
        bi.push(e.im);
    }
    let (mut lo, mut hi) = (vec![0usize; m], vec![0usize; m]);
    compute_row_ranges_f64(&br, &bi, m, 0.0, &mut lo, &mut hi);
    let (mut cr, mut ci) = (vec![0.0; n], vec![0.0; n]);
    mat_mul_sparse_soa_f64(
        (&ar, &ai),
        (&br, &bi),
        (&mut cr, &mut ci),
        (&lo, &hi),
        m,
        0.0,
    );
    cr.into_iter()
        .zip(ci)
        .map(|(re, im)| Cx::new(re, im))
        .collect()
}

trait CtmcMatOps: Real {
    fn mat_exp(a: &[Cx<Self>], m: usize) -> Result<Vec<Cx<Self>>, TimeChangedSatoError>;
    fn mat_mul(a: &[Cx<Self>], b: &[Cx<Self>], m: usize) -> Vec<Cx<Self>>;
}

impl<T: Real> CtmcMatOps for T {
    default fn mat_exp(a: &[Cx<Self>], m: usize) -> Result<Vec<Cx<Self>>, TimeChangedSatoError> {
        cplx_mat_exp(a, m)
    }

    default fn mat_mul(a: &[Cx<Self>], b: &[Cx<Self>], m: usize) -> Vec<Cx<Self>> {
        cplx_mat_mul_generic(a, b, m)
    }
}

impl CtmcMatOps for f64 {
    fn mat_exp(a: &[Cx<f64>], m: usize) -> Result<Vec<Cx<f64>>, TimeChangedSatoError> {
        cplx_mat_exp_f64(a, m)
    }

    fn mat_mul(a: &[Cx<f64>], b: &[Cx<f64>], m: usize) -> Vec<Cx<f64>> {
        cplx_mat_mul_f64(a, b, m)
    }
}

#[inline]
fn cir_mean_at<T: Real>(v0: T, theta: T, u: T) -> T {
    if u.val() == 0.0 && !u.has_nonzero_derivative_lanes() {
        return v0;
    }
    if u.val() > 746.0 {
        return theta;
    }
    if u.val() <= std::f64::consts::LN_2 {
        (theta - v0).mul_add(-(-u).exp_m1(), v0)
    } else {
        (v0 - theta).mul_add((-u).exp(), theta)
    }
}

/// Overflow- and underflow-free $\bar{v}_T \int_0^h \frac{dt}{m(t)}$ for $m(0) = \text{initial}$.
fn cir_normalized_clock_integral<T: Real>(initial: T, theta: T, kappa: T, h: T, avg_v_t: T) -> T {
    let x = kappa * h;
    if x.val() == 0.0 {
        return ql_math::scaled_math::mul_ratio(h, avg_v_t, initial);
    }
    if x.val() <= 0.5 {
        let log_y_val =
            ql_math::scaled_math::log_ratio(theta.val(), initial.val()) + x.val().exp_m1().ln();
        if log_y_val <= -1.0 {
            let y = ql_math::scaled_math::mul_ratio(x.exp_m1(), theta, initial);
            let lr = ql_math::ou_moments::log_ratio(y);
            return ql_math::scaled_math::mul_ratio(
                h * ql_math::ou_moments::decay_ratio(-x) * lr,
                avg_v_t,
                initial,
            );
        }
    }
    let ln_expm1_x = if x.val() <= 0.5 {
        x.exp_m1().ln()
    } else {
        x + (-(-x).exp_m1()).ln()
    };
    let log_y = ql_math::scaled_math::log_ratio(theta, initial) + ln_expm1_x;
    if log_y.val() > -1.0 {
        let sp = softplus(log_y);
        if (kappa.val() * theta.val()).is_normal() {
            ql_math::scaled_math::mul_ratio(sp, avg_v_t, kappa * theta)
        } else {
            ql_math::scaled_math::mul_ratio(sp / kappa, avg_v_t, theta)
        }
    } else {
        let y = if log_y.val() < -700.0 {
            T::zero()
        } else {
            log_y.exp()
        };
        let lr = ql_math::ou_moments::log_ratio(y);
        if x.val() <= 700.0 {
            ql_math::scaled_math::mul_ratio((x.exp_m1() / kappa) * lr, avg_v_t, initial)
        } else {
            let log_scale =
                ql_math::scaled_math::log_ratio(avg_v_t, initial) + x + (-(-x).exp_m1()).ln();
            (log_scale.exp() / kappa) * lr
        }
    }
}

// Each conditional density uses the same phase and spline factors.
struct ConditionalProjection<T: Real> {
    symbol: Vec<(Cx<T>, T)>,
    scale: T,
}

impl<T: Real> ConditionalProjection<T> {
    fn new(left: T, dx: T, frequency: T, size: usize) -> Self {
        let symbol = (0..size * 2)
            .map(|i| {
                let u = frequency * i as f64;
                let w = dual_cubic_symbol(u * dx) * if i == 0 { 0.5 } else { 1. };
                let phase = -left * u;
                (Cx::new(phase.cos(), phase.sin()), w)
            })
            .collect();
        Self {
            symbol,
            scale: T::one() / (dx * size as f64),
        }
    }

    fn coefficients(
        &self,
        matrices: &[Vec<Cx<T>>],
        pair: usize,
    ) -> Result<Vec<T>, TimeChangedSatoError> {
        let mut buf = matrices
            .iter()
            .zip(&self.symbol)
            .map(|(matrix, &(phase, weight))| {
                let z = matrix[pair].mul(phase);
                (z.re * weight, z.im * weight)
            })
            .collect::<Vec<_>>();
        radix2_fft_in_place(&mut buf, false);
        buf.iter()
            .take(buf.len() / 2)
            .map(|b| {
                let x = b.0 * self.scale;
                if !x.all_lanes_finite() {
                    return Err(TimeChangedSatoError::NumericalFailure(
                        "non-finite CTMC dual B-spline coefficient",
                    ));
                }
                Ok(x)
            })
            .collect()
    }
}

struct CirChain<T: Real> {
    avg_v_t: T,
    z_grid: Vec<T>,
    q_mat: Vec<T>,
    corr_dv: Vec<T>,
    s0: usize,
    flat: bool,
}

impl<T: Real> CirChain<T> {
    fn new<L: LevyModel<T>>(
        model: &TimeChangedLevy<T, L>,
        expiry: T,
        variance_states: usize,
    ) -> Self {
        let flat = model.clock.v0.same_value_and_risk(&model.clock.theta);
        // Stochastic CIR (including active xi = 0): normalize by Z_t = V_t / m(t).
        // Use SmoothMax away from equilibrium to avoid artificial variance bloat, and exact
        // zero-drift diffusion at s0 so active xi = 0 stays invariant at Z_t = 1 with exact jets.
        let avg_v_t = if flat {
            model.clock.v0
        } else {
            ql_math::ou_moments::mean_reverting_average(
                model.clock.v0,
                model.clock.theta,
                model.clock.kappa * expiry,
            )
        };
        let kappa_norm = if flat {
            model.clock.kappa
        } else {
            ql_math::scaled_math::mul_ratio(model.clock.kappa, model.clock.theta, avg_v_t)
        };
        let xi_norm = model.clock.xi / avg_v_t.sqrt();
        let (z_grid, s0, mut q_mat, corr_dv) = crate::proj::build_cir_sinh_ctmc_operators(
            T::one(),
            kappa_norm,
            T::one(),
            xi_norm,
            model.rho * model.sigma_diff * model.clock.xi,
            expiry,
            variance_states,
            crate::proj::CirCtmcFloorMode::SmoothMax,
        );
        let m0 = variance_states;
        {
            let hm = z_grid[s0] - z_grid[s0 - 1];
            let hp = z_grid[s0 + 1] - z_grid[s0];
            let hsum = hm + hp;
            let sig2_s0 = xi_norm * xi_norm;
            let q_down = sig2_s0 / (hm * hsum);
            let q_up = sig2_s0 / (hp * hsum);
            q_mat[s0 * m0 + (s0 - 1)] = q_down;
            q_mat[s0 * m0 + (s0 + 1)] = q_up;
            q_mat[s0 * m0 + s0] = -(q_down + q_up);
        }

        Self {
            avg_v_t,
            z_grid,
            q_mat,
            corr_dv,
            s0,
            flat,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step<L: LevyModel<T>>(
        &self,
        model: &TimeChangedLevy<T, L>,
        omega_base: T,
        carry: T,
        t_a: T,
        t_b: T,
        dt: T,
        d_omega: T,
        n_fft: usize,
    ) -> Result<Vec<Vec<Cx<T>>>, TimeChangedSatoError> {
        let Self {
            z_grid,
            q_mat,
            corr_dv,
            ..
        } = self;
        let m0 = z_grid.len();
        let flat = self.flat;
        let avg_v_t = self.avg_v_t;
        let (total_y, substeps) = if flat {
            (model.clock.v0 * dt, Vec::new())
        } else {
            let m_start = cir_mean_at(model.clock.v0, model.clock.theta, model.clock.kappa * t_a);
            let m_end = cir_mean_at(model.clock.v0, model.clock.theta, model.clock.kappa * t_b);
            let log_jump = ql_math::scaled_math::log_ratio(m_end, m_start).val();
            let knots: Vec<T> = if log_jump.abs() > 1.0 {
                // 4 chronological substeps quadratically graded toward the smaller-mean endpoint
                // so 1/m(t) variation and m(t) step duration stay simultaneously bounded.
                let fracs: [f64; 5] = if log_jump > 0.0 {
                    [0.0, 0.0625, 0.25, 0.5625, 1.0]
                } else {
                    [0.0, 0.4375, 0.75, 0.9375, 1.0]
                };
                fracs
                    .into_iter()
                    .map(|f| if f == 1.0 { t_b } else { t_a + dt * f })
                    .collect()
            } else if log_jump.abs() > 0.25 {
                vec![t_a, t_a + dt * 0.5, t_b]
            } else {
                vec![t_a, t_b]
            };
            let mut total = T::zero();
            let mut subs = Vec::with_capacity(knots.len() - 1);
            for win in knots.windows(2) {
                let t_sub = win[0];
                let h = win[1] - win[0];
                let x = model.clock.kappa * h;
                let initial =
                    cir_mean_at(model.clock.v0, model.clock.theta, model.clock.kappa * t_sub);
                let avg_sub =
                    ql_math::ou_moments::mean_reverting_average(initial, model.clock.theta, x);
                let dy_sub = avg_sub * h;
                total += dy_sub;
                let clock_sub = cir_normalized_clock_integral(
                    initial,
                    model.clock.theta,
                    model.clock.kappa,
                    h,
                    avg_v_t,
                );
                let a = cir_mean_at(initial, model.clock.theta, x * (1.0 / 6.0));
                let b = cir_mean_at(initial, model.clock.theta, x * (5.0 / 6.0));
                let s_ab = a.val().max(b.val());
                let (w_a, w_b) = if s_ab > 0.0 && s_ab.is_finite() {
                    let (a_s, b_s) = (a / s_ab, b / s_ab);
                    let sum_ab = a_s + b_s;
                    (a_s / sum_ab, b_s / sum_ab)
                } else {
                    (T::from_f64(0.5), T::from_f64(0.5))
                };
                subs.push((
                    dy_sub * w_a,
                    clock_sub * w_b,
                    dy_sub * w_b,
                    clock_sub * w_a,
                    h * 0.5,
                ));
            }
            (total, subs)
        };

        let mut p_mats = Vec::with_capacity(n_fft);
        for ell in 0..n_fft {
            let omega = d_omega * ell as f64;
            let psi_tilde = model
                .base
                .compensated_shifted(omega, T::zero(), T::one(), omega_base);
            let diff_re = crate::diffusion_exponent(model.sigma_diff, Cx::new(T::zero(), omega)).re;
            let diff_comp = crate::diffusion_exponent(model.sigma_diff, Cx::one()).re;
            let unit_exp = Cx::new(psi_tilde.re + diff_re, psi_tilde.im - omega * diff_comp);
            let baseline = unit_exp
                .scale(z_grid[0] * total_y)
                .add(Cx::new(T::zero(), omega * carry * dt))
                .exp();

            let stage = |var: T, ds: T, h_corr: T| {
                let mut generator = vec![Cx::zero(); m0 * m0];
                for r in 0..m0 {
                    for c in 0..m0 {
                        let k = r * m0 + c;
                        generator[k] = Cx::new(q_mat[k] * ds, corr_dv[k] * (omega * h_corr));
                    }
                    let delta = unit_exp.scale((z_grid[r] - z_grid[0]) * var);
                    let d = r * m0 + r;
                    generator[d] = generator[d].add(delta);
                }
                T::mat_exp(&generator, m0)
            };

            let mut p_mat = if flat {
                stage(model.clock.v0 * dt, dt, dt)?
            } else {
                let mut acc = Vec::new();
                for (idx, &(ve, dse, vl, dsl, half_h)) in substeps.iter().enumerate() {
                    let early = stage(ve, dse, half_h)?;
                    let late = stage(vl, dsl, half_h)?;
                    let sub_p = T::mat_mul(&early, &late, m0);
                    acc = if idx == 0 {
                        sub_p
                    } else {
                        T::mat_mul(&acc, &sub_p, m0)
                    };
                }
                acc
            };
            for slot in &mut p_mat {
                *slot = slot.mul(baseline);
            }
            p_mats.push(p_mat);
        }

        Ok(p_mats)
    }

    // Apply each conditional matrix to the remaining return transform,
    // starting at the last fixing. Reuse the matrix on stationary clocks.
    #[allow(clippy::too_many_arguments)]
    fn cliquet_cf<L: LevyModel<T>>(
        &self,
        model: &TimeChangedLevy<T, L>,
        omega_base: T,
        carry: T,
        expiry: T,
        (local_floor, local_cap): (T, T),
        grids: &[ReturnGrid<T>],
        sum: &SumGrid<T>,
        k_basis: usize,
    ) -> Result<Vec<(T, T)>, TimeChangedSatoError> {
        let reset_dates = grids.len();
        let n_fft = 2 * k_basis;
        let m0 = self.z_grid.len();
        let mut u = vec![vec![Cx::one(); m0]; n_fft];
        let mut next = vec![Cx::zero(); m0];
        let mut matrices = Vec::new();
        for step in (0..reset_dates).rev() {
            if !self.flat || matrices.is_empty() {
                let grid = &grids[step];
                let (a, b) = reset_interval(expiry, reset_dates, step);
                matrices.clear();
                matrices =
                    self.step(model, omega_base, carry, a, b, b - a, grid.frequency, n_fft)?;
                let projection =
                    ConditionalProjection::new(grid.left, grid.dx, grid.frequency, k_basis);
                for pair in 0..m0 * m0 {
                    let betas = projection.coefficients(&matrices, pair)?;
                    let cf = sum.clipped_cf(grid, &betas, local_floor, local_cap);
                    for (matrix, (re, im)) in matrices.iter_mut().zip(cf) {
                        matrix[pair] = Cx::new(re, im);
                    }
                }
            }
            for (matrix, v) in matrices.iter().zip(&mut u) {
                for (dst, row) in next.iter_mut().zip(matrix.chunks_exact(m0)) {
                    *dst = row
                        .iter()
                        .zip(v.iter())
                        .fold(Cx::zero(), |sum, (&m, &x)| sum.add(m.mul(x)));
                }
                core::mem::swap(v, &mut next);
            }
        }
        let cf_total = u
            .iter()
            .map(|v| (v[self.s0].re, v[self.s0].im))
            .collect::<Vec<_>>();
        Ok(cf_total)
    }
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

        let flat = model.clock.v0.same_value_and_risk(&model.clock.theta);
        let gaussian_vol = model.base.gaussian_diffusion_vol();
        let gaussian_base = gaussian_vol.is_some();
        let stochastic = model.stochastic_clock();
        let base_width = if gaussian_base && stochastic {
            crate::proj::sv_projection_width(c1_t, c2_t, c4_t)?
        } else {
            crate::proj::centered_projection_width(c1_t, c2_t, c4_t, 0.)?
        };

        if spec.exercise_style == ExerciseStyle::European
            && let Some(ref info) = barrier_info
            && !stochastic
            && (flat || m_steps == 1)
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
                let speed = if flat {
                    model.clock.v0
                } else {
                    ql_math::ou_moments::mean_reverting_average(
                        model.clock.v0,
                        model.clock.theta,
                        model.clock.kappa * spec.expiry,
                    )
                };
                let adapter = ClockedLevy {
                    base: &model.base,
                    speed,
                    sigma_diff: model.sigma_diff,
                };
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

        let independent_gaussian = !stochastic && gaussian_base;
        let min_step_sd = if let Some(sigma) = gaussian_vol {
            let base_vol = sigma.val().hypot(model.sigma_diff.val());
            let x_dt = model.clock.kappa.val() * dt.val();
            let dy_1 = ql_math::ou_moments::mean_reverting_average(
                model.clock.v0.val(),
                model.clock.theta.val(),
                x_dt,
            ) * dt.val();
            let min_dy = if m_steps == 1 || flat {
                dy_1
            } else {
                let v_last = cir_mean_at(
                    model.clock.v0.val(),
                    model.clock.theta.val(),
                    model.clock.kappa.val() * (dt.val() * (m_steps - 1) as f64),
                );
                let dy_m = ql_math::ou_moments::mean_reverting_average(
                    v_last,
                    model.clock.theta.val(),
                    x_dt,
                ) * dt.val();
                dy_1.min(dy_m)
            };
            base_vol * min_dy.max(0.0).sqrt()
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
            independent_gaussian,
            min_step_sd,
        );

        let omega_base = model.base.pricing_compensator();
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

        if !stochastic {
            // Deterministic CIR (xi == 0 passive): 1-state exact step-CF rollback without CTMC.
            let build_det_symbol = |delta_y: T,
                                    max_me: &mut T,
                                    max_marte: &mut T|
             -> Result<Vec<(T, T)>, TimeChangedSatoError> {
                let diff_scale = model.sigma_diff * delta_y.sqrt();
                let diff_comp = crate::diffusion_exponent(diff_scale, Cx::one()).re;
                let mut cf_samples = Vec::with_capacity(n_fft);
                for ell in 0..n_fft {
                    let u = d_omega * ell as f64;
                    let psi_base =
                        model
                            .base
                            .compensated_shifted(u, T::zero(), T::one(), omega_base);
                    let diff_re = crate::diffusion_exponent(diff_scale, Cx::new(T::zero(), u)).re;
                    let re = psi_base.re * delta_y + diff_re;
                    let im = psi_base.im * delta_y - u * diff_comp + u * (rate_cf - div_cf) * dt;
                    let amp = re.exp();
                    if !amp.all_lanes_finite() || !im.all_lanes_finite() {
                        return Err(TimeChangedSatoError::NumericalFailure(
                            "non-finite deterministic TCLP step CF",
                        ));
                    }
                    cf_samples.push((amp * im.cos(), amp * im.sin()));
                }
                let (betas, me, marte) =
                    project_cubic_from_cf(&cf_samples, z_min, grid.dx, expected_exp_dt)?;
                *max_me = max_me.max_val(me);
                *max_marte = max_marte.max_val(marte);
                let bar_beta: Vec<T> = betas.iter().map(|&b| b * (df_dt * grid.dx)).collect();
                Ok(build_proj_toeplitz_circulant_symbol(&bar_beta))
            };

            let flat_sym = if flat {
                Some(build_det_symbol(
                    model.clock.v0 * dt,
                    &mut max_mass_err,
                    &mut max_mart_err,
                )?)
            } else {
                None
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
                    let owned_sym;
                    let sym: &[(T, T)] = if let Some(ref fs) = flat_sym {
                        fs
                    } else {
                        let t_prev = dt * (step - 1) as f64;
                        let v_prev = cir_mean_at(
                            model.clock.v0,
                            model.clock.theta,
                            model.clock.kappa * t_prev,
                        );
                        let avg = ql_math::ou_moments::mean_reverting_average(
                            v_prev,
                            model.clock.theta,
                            model.clock.kappa * dt,
                        );
                        owned_sym =
                            build_det_symbol(avg * dt, &mut max_mass_err, &mut max_mart_err)?;
                        &owned_sym
                    };
                    let out_a = vec![apply_step(sym, &batch_a[0])];
                    let out_b = batch_b.map(|b| vec![apply_step(sym, &b[0])]);
                    Ok((out_a, out_b))
                },
            )?;
            if !price.all_lanes_finite()
                || !max_mass_err.all_lanes_finite()
                || !max_mart_err.all_lanes_finite()
            {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite TCLP deterministic BPROJ option price",
                ));
            }
            return Ok(BarrierBermudanReport {
                price,
                grid_spacing: grid.dx,
                basis_size: k_basis,
                max_step_mass_error: max_mass_err,
                max_step_martingale_error: max_mart_err,
            });
        }

        let chain = CirChain::new(model, spec.expiry, variance_states);
        let m0 = variance_states;
        let s0 = chain.s0;
        let projection = ConditionalProjection::new(z_min, grid.dx, d_omega, k_basis);
        let exp_mom = cubic_bspline_exp_moment(grid.dx);
        if !exp_mom.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "unrepresentable CTMC B-spline exponential moment",
            ));
        }

        type CircHatRow<U> = Vec<Vec<(U, U)>>;
        let build_ctmc_step_hats = |step: usize,
                                    max_me: &mut T,
                                    max_marte: &mut T|
         -> Result<Vec<CircHatRow<T>>, TimeChangedSatoError> {
            let t_a = dt * (step - 1) as f64;
            let t_b = if step == m_steps {
                spec.expiry
            } else {
                dt * step as f64
            };
            let p_mats = chain.step(
                model,
                omega_base,
                rate_cf - div_cf,
                t_a,
                t_b,
                dt,
                d_omega,
                n_fft,
            )?;
            let mut circ_hats = vec![vec![Vec::new(); m0]; m0];
            let (mut row_mass, mut row_exp) = (vec![T::zero(); m0], vec![T::zero(); m0]);
            for r in 0..m0 {
                for c in 0..m0 {
                    let mut bar_beta = projection.coefficients(&p_mats, r * m0 + c)?;
                    for (j, beta) in bar_beta.iter_mut().enumerate() {
                        let beta_j = *beta;
                        row_mass[r] += beta_j;
                        let z_j = z_min + grid.dx * j as f64;
                        if z_j.val() <= 680.0 {
                            row_exp[r] += beta_j * z_j.exp();
                        }
                        *beta = beta_j * (df_dt * grid.dx);
                    }
                    circ_hats[r][c] = build_proj_toeplitz_circulant_symbol(&bar_beta);
                }
            }
            for r in 0..m0 {
                *max_me = max_me.max_val((grid.dx * row_mass[r] - T::one()).abs());
                *max_marte = max_marte
                    .max_val((grid.dx * exp_mom * row_exp[r] / expected_exp_dt - T::one()).abs());
            }
            Ok(circ_hats)
        };

        let flat_hats = if flat {
            Some(build_ctmc_step_hats(
                1,
                &mut max_mass_err,
                &mut max_mart_err,
            )?)
        } else {
            None
        };

        let propagate_states = |circ_hats: &[CircHatRow<T>], thetas: &[Vec<T>]| -> Vec<Vec<T>> {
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
            for row_hats in circ_hats {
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
            |step, batch_a, batch_b| {
                let owned_hats;
                let hats = if let Some(ref fh) = flat_hats {
                    fh.as_slice()
                } else {
                    owned_hats = build_ctmc_step_hats(step, &mut max_mass_err, &mut max_mart_err)?;
                    owned_hats.as_slice()
                };
                Ok((
                    propagate_states(hats, batch_a),
                    batch_b.map(|b| propagate_states(hats, b)),
                ))
            },
        )?;
        if !price.all_lanes_finite()
            || !max_mass_err.all_lanes_finite()
            || !max_mart_err.all_lanes_finite()
        {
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

/// Value a forward-start option or cliquet under a CIR activity clock.
/// The affine transform includes the law of activity at each fixing.
/// Only binding global limits spanning several resets need the joint
/// transition matrices. Those use the same normalized chain as barriers.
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
        let diffusion = model.base.gaussian_diffusion_vol().is_some();
        let stochastic = model.stochastic_clock();
        let omega_base = model.base.pricing_compensator();
        let moments = |a: T, b: T, share: bool| {
            model.increment_cumulants(
                spec.rate,
                spec.div_yield,
                b - a,
                model.fixing_clock(a, share),
            )
        };
        if stochastic
            && let ForwardStartCliquetKind::Cliquet {
                reset_dates,
                local_floor,
                local_cap,
                global_floor,
                global_cap,
                notional,
            } = spec.kind
            && local_limits(spec.kind).is_none()
        {
            let chain = CirChain::new(model, spec.expiry, variance_states);
            let grids = (0..reset_dates)
                .map(|step| {
                    let (a, b) = reset_interval(spec.expiry, reset_dates, step);
                    ReturnGrid::new(moments(a, b, false)?, k_basis, diffusion)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let amount = crate::fft::discount(spec.rate, spec.expiry)(notional);
            return SumGrid::price(
                (local_floor, local_cap),
                (global_floor, global_cap),
                amount,
                k_basis,
                &grids,
                |sum| {
                    chain.cliquet_cf(
                        model,
                        omega_base,
                        spec.rate - spec.div_yield,
                        spec.expiry,
                        (local_floor, local_cap),
                        &grids,
                        &sum,
                        k_basis,
                    )
                },
            );
        }
        super::forward::price_returns(
            spec,
            k_basis,
            diffusion,
            diffusion && !stochastic,
            moments,
            |a, b, share| {
                let clock = model.fixing_clock(a, share);
                move |u| {
                    model.increment_cf(
                        u,
                        spec.rate - spec.div_yield,
                        b - a,
                        clock,
                        T::zero(),
                        omega_base,
                    )
                }
            },
        )
    })
}
