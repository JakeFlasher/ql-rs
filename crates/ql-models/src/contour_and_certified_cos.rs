//! Andersen-Lake optimal angled-contour `ExpSinh` Fourier pricing, Junike-Pankrashkin
//! certified forward-centered COS pricing, and Kalicanin Dimitrov Double-Heston
//! almost-exact simulation (`AES`).

use crate::cev_gjr_clv::{ln1p_minus_delta, log_gamma_pdf_real};
use crate::cos::{CosMarket, gaussian_payoff, log_moneyness, passive_zero, zero_variance};
use crate::{BatesParams, Complex, DoubleHestonParams, HestonParams, HestonQeMoments};
use ql_ad::Real;
use ql_math::sample_moments::{AntitheticStats, MonteCarloMoments};
use ql_math::{MathError, PhiloxRng};
use std::fmt;

/// Error type for certified Fourier/COS pricing, simulation, and PDV/mfOU analytics.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelsError {
    /// Financial or numerical input failed validation.
    InvalidInput(&'static str),
    /// Certified COS series term count exceeded the configured `max_terms` cap.
    CertifiedBoundExceeded {
        required_terms: usize,
        max_terms: usize,
        truncation_l: f64,
        series_bound_b: f64,
    },
    /// Root-finding or nonlinear least-squares solver failure.
    SolverFailed(MathError),
    /// Model calibration failure.
    CalibrationFailed(&'static str),
}

impl fmt::Display for ModelsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid model input: {msg}"),
            Self::CertifiedBoundExceeded {
                required_terms,
                max_terms,
                truncation_l,
                series_bound_b,
            } => write!(
                f,
                "certified COS required_terms ({required_terms}) exceeds max_terms ({max_terms}) \
                 at L={truncation_l:.6e}, B={series_bound_b:.6e}"
            ),
            Self::SolverFailed(err) => write!(f, "numerical solver error: {err:?}"),
            Self::CalibrationFailed(msg) => write!(f, "model calibration failed: {msg}"),
        }
    }
}

impl std::error::Error for ModelsError {}

impl From<MathError> for ModelsError {
    fn from(err: MathError) -> Self {
        Self::SolverFailed(err)
    }
}

// ============================================================================
// Degree-8 Truncated Taylor Polynomial Algebra for Exact Cumulants & Moments
// ============================================================================

#[derive(Copy, Clone, Debug)]
pub(crate) struct TaylorPoly<T: Real, const D: usize>(pub(crate) [T; D]);

pub(crate) type TaylorPoly9<T> = TaylorPoly<T, 9>;

impl<T: Real, const D: usize> TaylorPoly<T, D> {
    #[inline]
    pub(crate) fn zero() -> Self {
        Self([T::zero(); D])
    }

    #[inline]
    pub(crate) fn constant(c0: T) -> Self {
        let mut c = [T::zero(); D];
        c[0] = c0;
        Self(c)
    }

    #[inline]
    fn variable() -> Self {
        let mut c = [T::zero(); D];
        c[1] = T::one();
        Self(c)
    }

    #[inline]
    pub(crate) fn scale(self, s: T) -> Self {
        Self(self.0.map(|x| x * s))
    }

    #[inline]
    pub(crate) fn add(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }

    #[inline]
    pub(crate) fn sub(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }

    #[inline]
    pub(crate) fn mul(self, rhs: Self) -> Self {
        let mut out = [T::zero(); D];
        for i in 0..D {
            let a = self.0[i];
            for j in 0..(D - i) {
                out[i + j] += a * rhs.0[j];
            }
        }
        Self(out)
    }

    /// Product `(a0 + a1*w) * rhs` for degree-1 left operands.
    #[inline]
    pub(crate) fn mul_deg1(a0: T, a1: T, rhs: Self) -> Self {
        let mut out = [T::zero(); D];
        if D > 0 {
            out[0] = a0 * rhs.0[0];
        }
        for j in 1..D {
            out[j] = a0 * rhs.0[j] + a1 * rhs.0[j - 1];
        }
        Self(out)
    }

    /// Product `lhs * rhs` where `rhs.0[0] == 0` identically.
    #[inline]
    pub(crate) fn mul_rhs_zero0(self, rhs: Self) -> Self {
        let mut out = [T::zero(); D];
        for i in 0..D.saturating_sub(1) {
            let a = self.0[i];
            for j in 1..(D - i) {
                out[i + j] += a * rhs.0[j];
            }
        }
        Self(out)
    }

    /// Product `lhs * rhs` where both `lhs.0[0] == 0` and `rhs.0[0] == 0`.
    #[inline]
    pub(crate) fn mul_both_zero0(self, rhs: Self) -> Self {
        let mut out = [T::zero(); D];
        for i in 1..D.saturating_sub(1) {
            let a = self.0[i];
            for j in 1..(D - i) {
                out[i + j] += a * rhs.0[j];
            }
        }
        Self(out)
    }

    #[inline]
    pub(super) fn inv(self) -> Self {
        let inv0 = T::one() / self.0[0];
        let mut out = [T::zero(); D];
        out[0] = inv0;
        for m in 1..D {
            let mut acc = T::zero();
            for j in 1..=m {
                acc += self.0[j] * out[m - j];
            }
            out[m] = -acc * inv0;
        }
        Self(out)
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.mul(rhs.inv())
    }

    /// Positive constant term square root `sqrt(P(w))` when `P[0] > 0`.
    #[inline]
    pub(super) fn sqrt_pos(self) -> Self {
        let s0 = self.0[0].sqrt();
        let inv_2s0 = T::from_f64(0.5) / s0;
        let mut out = [T::zero(); D];
        out[0] = s0;
        for m in 1..D {
            let mut conv = T::zero();
            for j in 1..m {
                conv += out[j] * out[m - j];
            }
            out[m] = (self.0[m] - conv) * inv_2s0;
        }
        Self(out)
    }

    /// Exact exponential `exp(P(w))` when `P[0] == 0` via the complete Bell recurrence.
    #[inline]
    pub(super) fn exp_zero(self) -> Self {
        let mut out = [T::zero(); D];
        out[0] = T::one();
        for m in 1..D {
            let mut acc = T::zero();
            for j in 1..=m {
                acc += self.0[j] * out[m - j] * (j as f64);
            }
            out[m] = acc / (m as f64);
        }
        Self(out)
    }

    /// Exact logarithm `ln(1 + P(w))` when `P[0] == 0`.
    #[inline]
    pub(super) fn ln_one_plus_zero(self) -> Self {
        let mut out = [T::zero(); D];
        for m in 1..D {
            let mut acc = T::zero();
            for j in 1..m {
                acc += out[j] * self.0[m - j] * (j as f64);
            }
            out[m] = self.0[m] - acc / (m as f64);
        }
        Self(out)
    }
}

/// Complete Bell-polynomial recurrence mapping cumulants `[kappa_1, ..., kappa_8]`
/// to central even moments `[mu_bar_4, mu_bar_6, mu_bar_8]`.
pub fn bell_central_even_moments_from_cumulants<T: Real>(cumulants: &[T; 8]) -> [T; 3] {
    const BINOM: [[f64; 8]; 8] = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 3.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 4.0, 6.0, 4.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 5.0, 10.0, 10.0, 5.0, 1.0, 0.0, 0.0],
        [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0, 0.0],
        [1.0, 7.0, 21.0, 35.0, 35.0, 21.0, 7.0, 1.0],
    ];
    let mut mu = [T::zero(); 9];
    mu[0] = T::one();
    // Centralize: kappa_bar_1 = 0, kappa_bar_k = kappa_k for k >= 2.
    for m in 2..=8 {
        let mut acc = T::zero();
        for k in 2..=m {
            acc += cumulants[k - 1] * mu[m - k] * BINOM[m - 1][k - 1];
        }
        mu[m] = acc;
    }
    [mu[4], mu[6], mu[8]]
}

fn heston_mgf_log_poly<T: Real, const D: usize>(p: &HestonParams<T>, tau: T) -> TaylorPoly<T, D> {
    if tau.val() <= 0.0 {
        return TaylorPoly::zero();
    }
    let w = TaylorPoly::<T, D>::variable();
    let w2 = w.mul(w);
    // In w = i*z (z = -i*w), -(z^2 + i*z) = w^2 - w.
    let q_neg = w2.sub(w);
    let xi = TaylorPoly::constant(p.kappa).sub(w.scale(p.rho * p.sigma_v));
    let sig2 = p.sigma_v * p.sigma_v;
    let d2 = xi.mul(xi).sub(q_neg.scale(sig2));

    let kt = p.kappa.val() * tau.val();
    if kt >= 0.1 {
        let d = d2.sqrt_pos();
        let r_over_sig2 = q_neg.div(xi.add(d));
        let r = r_over_sig2.scale(sig2);
        let d0 = d.0[0];
        let mut d_rem = d;
        d_rem.0[0] = T::zero();
        let exp_neg_dt = TaylorPoly::exp_zero(d_rem.scale(-tau)).scale((-d0 * tau).exp());
        let exp_m1 = exp_neg_dt.sub(TaylorPoly::constant(T::one()));
        let y = exp_m1.div(d.scale(T::from_f64(2.0)));
        let ry = r.mul(y);
        // Since q_neg[0] == 0, ry[0] == 0 identically, so D-1 powers are exact in R[w]/(w^D).
        let mut log_ratio = TaylorPoly::constant(T::one());
        let mut ry_pow = TaylorPoly::constant(T::one());
        for n in 1..D {
            ry_pow = ry_pow.mul(ry);
            log_ratio = log_ratio.add(ry_pow.scale(T::from_f64(1.0 / (n + 1) as f64)));
        }
        let a = r_over_sig2
            .mul(TaylorPoly::constant(tau).add(y.mul(log_ratio).scale(T::from_f64(2.0))))
            .scale(p.kappa * p.theta);
        let one_minus_ry = TaylorPoly::constant(T::one()).sub(ry);
        let b = TaylorPoly::zero().sub(q_neg).mul(y).div(one_minus_ry);
        return a.add(b.scale(p.v0));
    }

    let b_at = |t_cur: T| -> (TaylorPoly<T, D>, TaylorPoly<T, D>) {
        let z_dt2 = d2.scale(t_cur * t_cur);
        let quarter_z = z_dt2.scale(T::from_f64(0.25));
        let mut sinhc = TaylorPoly::constant(T::one());
        let mut cosh = TaylorPoly::constant(T::one());
        let mut z_pow = TaylorPoly::constant(T::one());
        let mut fact_even = 1.0_f64;
        for m in 1..=18 {
            z_pow = z_pow.mul(quarter_z);
            fact_even *= (2 * m - 1) as f64 * (2 * m) as f64;
            let fact_odd = fact_even * (2 * m + 1) as f64;
            cosh = cosh.add(z_pow.scale(T::from_f64(1.0 / fact_even)));
            sinhc = sinhc.add(z_pow.scale(T::from_f64(1.0 / fact_odd)));
        }
        let psi_minus = sinhc.scale(t_cur);
        let psi_plus = cosh.add(xi.mul(psi_minus).scale(T::from_f64(0.5)));
        let b = q_neg.mul(psi_minus).div(psi_plus.scale(T::from_f64(2.0)));
        (b, psi_plus)
    };

    let (b_tau, psi_plus_tau) = b_at(tau);
    let a_tau = if p.sigma_v.val().abs() > 1e-3 {
        let psi0 = psi_plus_tau.0[0];
        let mut psi_tilde = psi_plus_tau.scale(T::one() / psi0);
        psi_tilde.0[0] = T::zero();
        let ln_psi_tilde = psi_tilde.ln_one_plus_zero();
        let xi_minus_k = TaylorPoly::zero().sub(w.scale(p.rho * p.sigma_v * tau));
        xi_minus_k
            .sub(ln_psi_tilde.scale(T::from_f64(2.0)))
            .scale(p.kappa * p.theta / sig2)
    } else {
        let mut int_b = TaylorPoly::zero();
        for (&gx, &gw) in crate::bergomi::GL8_NODES
            .iter()
            .zip(crate::bergomi::GL8_WEIGHTS.iter())
        {
            let s = tau * (0.5 * (gx + 1.0));
            let (b_s, _) = b_at(s);
            int_b = int_b.add(b_s.scale(tau * (0.5 * gw)));
        }
        int_b.scale(p.kappa * p.theta)
    };

    a_tau.add(b_tau.scale(p.v0))
}

fn heston_mgf_log_poly9<T: Real>(p: &HestonParams<T>, tau: T) -> TaylorPoly9<T> {
    heston_mgf_log_poly::<T, 9>(p, tau)
}

pub(crate) fn poly9_to_cumulants8<T: Real>(poly: TaylorPoly9<T>) -> [T; 8] {
    const FACT: [f64; 8] = [1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0];
    std::array::from_fn(|idx| poly.0[idx + 1] * FACT[idx])
}

/// Exact 4th cumulant $c_4$ of $\ln(S_T / F_T)$ for a single Heston factor, smooth at
/// $\sigma_v = 0$ and $\kappa = 0$ across `f64`, `Dual`, `Dual2`, and `TapeVar`.
pub(crate) fn heston_exact_c4<T: Real>(v0: T, theta: T, sigma_v: T, kappa: T, rho: T, t: T) -> T {
    heston_mgf_log_poly::<T, 5>(
        &HestonParams {
            v0,
            kappa,
            theta,
            sigma_v,
            rho,
        },
        t,
    )
    .0[4]
        * 24.0
}

/// Branch-cut-free unit-forward log-return characteristic function
/// `\phi(z) = E[exp(i * z * ln(S_T / F))]` satisfying `\phi(0) = \phi(-i) = 1`.
pub trait ComplexUnitLogCharFunc<T: Real> {
    /// Validate model inputs before a checked strip evaluates its transform.
    /// Models validated at construction may use the default.
    fn has_valid_parameters(&self) -> bool {
        true
    }

    /// Total variance when log returns and all active sensitivities are
    /// exactly Gaussian. Leave this unset for stochastic variance or jumps.
    fn gaussian_total_variance(&self, _expiry: T) -> Option<T> {
        None
    }

    /// Principal branch-cut-free log characteristic function `\ln \phi(z)`.
    fn ln_char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T>;

    /// Characteristic function `\phi(z) = \exp(\ln \phi(z))`.
    fn char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        self.ln_char_func_unit_forward(z, expiry).exp()
    }

    /// Primal log characteristic function for contour and grid selection.
    fn primal_ln_char_func_unit_forward(&self, z: Complex<f64>, expiry: f64) -> Complex<f64> {
        ql_ad::TapeScope::probe(|| {
            let c =
                self.ln_char_func_unit_forward(Complex::from_f64(z.re, z.im), T::from_f64(expiry));
            Complex::new(c.re.val(), c.im.val())
        })
    }

    /// Directional derivative of `Re ln phi(-i alpha)` for the saddle point.
    /// The default uses a fourth-order central difference.
    fn primal_ln_cf_neg_imag_dual1(&self, alpha: ql_ad::Dual<1>, expiry: f64) -> ql_ad::Dual<1> {
        let h = 1e-6;
        let a0 = alpha.val;
        let v0 = self
            .primal_ln_char_func_unit_forward(Complex::new(0.0, -a0), expiry)
            .re;
        let vp1 = self
            .primal_ln_char_func_unit_forward(Complex::new(0.0, -(a0 + h)), expiry)
            .re;
        let vm1 = self
            .primal_ln_char_func_unit_forward(Complex::new(0.0, -(a0 - h)), expiry)
            .re;
        let vp2 = self
            .primal_ln_char_func_unit_forward(Complex::new(0.0, -(a0 + 2.0 * h)), expiry)
            .re;
        let vm2 = self
            .primal_ln_char_func_unit_forward(Complex::new(0.0, -(a0 - 2.0 * h)), expiry)
            .re;
        let deriv = (-vp2 + 8.0 * vp1 - 8.0 * vm1 + vm2) / (12.0 * h);
        ql_ad::Dual {
            val: v0,
            d: [deriv * alpha.d[0]],
        }
    }

    /// Exact cumulants `[\kappa_1, ..., \kappa_8]` of `\ln(S_T / F)`.
    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8];

    /// Primal cumulants `[\kappa_1, ..., \kappa_8]` for primal grid sizing without AD lanes.
    fn primal_log_return_cumulants_8(&self, expiry: f64) -> [f64; 8] {
        ql_ad::TapeScope::probe(|| {
            self.log_return_cumulants_8(T::from_f64(expiry))
                .map(Real::val)
        })
    }

    /// Control-variate Black-Scholes variance `v_cv` (mean integrated variance per unit time).
    fn control_variate_variance(&self, expiry: T) -> T {
        let c2 = self.log_return_cumulants_8(expiry)[1];
        (c2 / expiry.max_val(T::from_f64(1e-12))).max_val(T::from_f64(1e-8))
    }

    /// Optional primal `(v_int, sigma_eff, rho_eff)` tuple for Andersen-Lake contour angling.
    fn primal_contour_angle_params(&self, _expiry: f64) -> Option<(f64, f64, f64)> {
        None
    }

    /// Exact central even moments `[\bar{\mu}_4, \bar{\mu}_6, \bar{\mu}_8]` of
    /// `X_T - E[X_T]` via the complete Bell-polynomial recurrence on `\ln \phi(u)`.
    fn central_even_moments(&self, expiry: T) -> [T; 3] {
        let cumulants = self.log_return_cumulants_8(expiry);
        bell_central_even_moments_from_cumulants(&cumulants)
    }

    /// Populates `out` with the `n_terms` forward-centered COS density expansion
    /// coefficients `A_k = Re[phi(k * d_eta) * exp(-i * k * d_eta * a_0)]` for
    /// `k = 0..n_terms`.
    fn fill_certified_cos_a_coeffs(
        &self,
        expiry: T,
        d_eta: f64,
        a_0: f64,
        n_terms: usize,
        out: &mut Vec<T>,
    ) {
        fill_certified_cos_a_coeffs_generic(self, expiry, d_eta, a_0, n_terms, out);
    }

    /// Central even moment `\bar{\mu}_{2n}` for `2n` in `{4, 6, 8}`.
    fn central_even_moment(&self, even_order: usize, expiry: T) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !matches!(even_order, 4 | 6 | 8) {
                return Err(ModelsError::InvalidInput(
                    "central_even_moment order must be one of {4, 6, 8}",
                ));
            }
            let [m4, m6, m8] = self.central_even_moments(expiry);
            match even_order {
                4 => Ok(m4),
                6 => Ok(m6),
                8 => Ok(m8),
                _ => unreachable!(),
            }
        })
    }
}

#[inline]
pub(crate) fn step_phasor_32(
    k_idx: usize,
    d_phase: f64,
    step_c: f64,
    step_s: f64,
    ph_c: &mut f64,
    ph_s: &mut f64,
) {
    if k_idx & 31 == 0 {
        let (s_k, c_k) = (k_idx as f64 * d_phase).sin_cos();
        *ph_c = c_k;
        *ph_s = s_k;
    } else {
        let nc = *ph_c * step_c - *ph_s * step_s;
        let ns = *ph_s * step_c + *ph_c * step_s;
        *ph_c = nc;
        *ph_s = ns;
    }
}

#[inline]
pub(crate) fn step_phasor_real_32<T: Real>(
    k_idx: usize,
    d_phase: T,
    step_c: T,
    step_s: T,
    ph_c: &mut T,
    ph_s: &mut T,
) {
    if k_idx == 1 {
        *ph_c = step_c;
        *ph_s = step_s;
    } else if k_idx & 31 == 0 {
        let th = d_phase * (k_idx as f64);
        *ph_c = th.cos();
        *ph_s = th.sin();
    } else {
        let nc = *ph_c * step_c - *ph_s * step_s;
        let ns = *ph_s * step_c + *ph_c * step_s;
        *ph_c = nc;
        *ph_s = ns;
    }
}

pub(crate) fn fill_certified_cos_a_coeffs_generic<
    T: Real,
    M: ComplexUnitLogCharFunc<T> + ?Sized,
>(
    model: &M,
    expiry: T,
    d_eta: f64,
    a_0: f64,
    n_terms: usize,
    out: &mut Vec<T>,
) {
    if n_terms == 0 {
        return;
    }
    let d_phase = -d_eta * a_0;
    let (step_s, step_c) = d_phase.sin_cos();
    out.push(T::one()); // phi(0) == 1 identically.
    let mut ph_c = 1.0_f64;
    let mut ph_s = 0.0_f64;
    for k_idx in 1..n_terms {
        step_phasor_32(k_idx, d_phase, step_c, step_s, &mut ph_c, &mut ph_s);
        let eta_k = k_idx as f64 * d_eta;
        let phi_k = model.char_func_unit_forward(Complex::from_f64(eta_k, 0.0), expiry);
        out.push(phi_k.re * ph_c - phi_k.im * ph_s);
    }
}

impl<T: Real> ComplexUnitLogCharFunc<T> for HestonParams<T> {
    fn has_valid_parameters(&self) -> bool {
        self.is_valid()
    }

    fn gaussian_total_variance(&self, expiry: T) -> Option<T> {
        if zero_variance(self) {
            return Some(T::zero());
        }
        if !passive_zero(self.sigma_v) || !self.is_valid() {
            return None;
        }
        let v = expiry * self.average_variance(expiry);
        (v.val() > 0.).then_some(v)
    }

    fn ln_char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        if expiry.val() <= 0. {
            Complex::zero()
        } else {
            self.log_char_func(z, expiry, Complex::zero())
        }
    }

    fn primal_ln_char_func_unit_forward(&self, z: Complex<f64>, expiry: f64) -> Complex<f64> {
        let p0 = HestonParams {
            v0: self.v0.val(),
            kappa: self.kappa.val(),
            theta: self.theta.val(),
            sigma_v: self.sigma_v.val(),
            rho: self.rho.val(),
        };
        p0.ln_char_func_unit_forward(z, expiry)
    }

    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8] {
        poly9_to_cumulants8(heston_mgf_log_poly9(self, expiry))
    }

    fn primal_log_return_cumulants_8(&self, expiry: f64) -> [f64; 8] {
        let p0 = HestonParams {
            v0: self.v0.val(),
            kappa: self.kappa.val(),
            theta: self.theta.val(),
            sigma_v: self.sigma_v.val(),
            rho: self.rho.val(),
        };
        poly9_to_cumulants8(heston_mgf_log_poly9(&p0, expiry))
    }

    fn control_variate_variance(&self, expiry: T) -> T {
        self.average_variance(expiry).max_val(T::from_f64(1e-8))
    }

    fn primal_contour_angle_params(&self, expiry: f64) -> Option<(f64, f64, f64)> {
        let v_int = (self.v0.val() + self.kappa.val() * self.theta.val() * expiry).max(1e-12);
        let sigma = self.sigma_v.val().abs();
        if sigma > 1e-8 {
            Some((v_int, sigma, self.rho.val()))
        } else {
            None
        }
    }
}

impl<T: Real> ComplexUnitLogCharFunc<T> for DoubleHestonParams<T> {
    fn has_valid_parameters(&self) -> bool {
        self.factor1.is_valid() && self.factor2.is_valid()
    }

    fn gaussian_total_variance(&self, expiry: T) -> Option<T> {
        Some(
            self.factor1.gaussian_total_variance(expiry)?
                + self.factor2.gaussian_total_variance(expiry)?,
        )
    }

    fn ln_char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        self.factor1.ln_char_func_unit_forward(z, expiry)
            + self.factor2.ln_char_func_unit_forward(z, expiry)
    }

    fn primal_ln_char_func_unit_forward(&self, z: Complex<f64>, expiry: f64) -> Complex<f64> {
        self.factor1.primal_ln_char_func_unit_forward(z, expiry)
            + self.factor2.primal_ln_char_func_unit_forward(z, expiry)
    }

    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8] {
        let c1 = self.factor1.log_return_cumulants_8(expiry);
        let c2 = self.factor2.log_return_cumulants_8(expiry);
        std::array::from_fn(|i| c1[i] + c2[i])
    }

    fn primal_log_return_cumulants_8(&self, expiry: f64) -> [f64; 8] {
        let c1 = self.factor1.primal_log_return_cumulants_8(expiry);
        let c2 = self.factor2.primal_log_return_cumulants_8(expiry);
        std::array::from_fn(|i| c1[i] + c2[i])
    }

    fn control_variate_variance(&self, expiry: T) -> T {
        (self.factor1.control_variate_variance(expiry)
            + self.factor2.control_variate_variance(expiry))
        .max_val(T::from_f64(1e-8))
    }

    fn primal_contour_angle_params(&self, expiry: f64) -> Option<(f64, f64, f64)> {
        let v1 = (self.factor1.v0.val()
            + self.factor1.kappa.val() * self.factor1.theta.val() * expiry)
            .max(1e-12);
        let v2 = (self.factor2.v0.val()
            + self.factor2.kappa.val() * self.factor2.theta.val() * expiry)
            .max(1e-12);
        let v_tot = v1 + v2;
        let s1 = self.factor1.sigma_v.val().abs();
        let s2 = self.factor2.sigma_v.val().abs();
        let sig_eff = ((v1 * s1 + v2 * s2) / v_tot).max(0.0);
        let rho_eff = (v1 * self.factor1.rho.val() + v2 * self.factor2.rho.val()) / v_tot;
        if sig_eff > 1e-8 {
            Some((v_tot, sig_eff, rho_eff))
        } else {
            None
        }
    }
}

impl<T: Real> ComplexUnitLogCharFunc<T> for BatesParams<T> {
    fn has_valid_parameters(&self) -> bool {
        self.heston.is_valid()
            && self.lambda.val() >= 0.
            && self.sigma_j.val() >= 0.
            && [self.lambda, self.mu_j, self.sigma_j]
                .iter()
                .all(Real::all_lanes_finite)
    }

    fn gaussian_total_variance(&self, expiry: T) -> Option<T> {
        if (passive_zero(self.lambda) || (passive_zero(self.mu_j) && passive_zero(self.sigma_j)))
            && self.has_valid_parameters()
        {
            self.heston.gaussian_total_variance(expiry)
        } else {
            None
        }
    }

    fn ln_char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        self.heston.ln_char_func_unit_forward(z, expiry)
            + crate::heston::merton_jump_ln_cf(self.mu_j, self.sigma_j, self.lambda * expiry, z)
    }

    fn primal_ln_char_func_unit_forward(&self, z: Complex<f64>, expiry: f64) -> Complex<f64> {
        let b0 = BatesParams {
            heston: HestonParams {
                v0: self.heston.v0.val(),
                kappa: self.heston.kappa.val(),
                theta: self.heston.theta.val(),
                sigma_v: self.heston.sigma_v.val(),
                rho: self.heston.rho.val(),
            },
            lambda: self.lambda.val(),
            mu_j: self.mu_j.val(),
            sigma_j: self.sigma_j.val(),
        };
        b0.ln_char_func_unit_forward(z, expiry)
    }

    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8] {
        let base = poly9_to_cumulants8(heston_mgf_log_poly9(&self.heston, expiry));
        let jumps: [T; 8] =
            crate::heston::merton_jump_cumulants(self.mu_j, self.sigma_j, self.lambda * expiry);
        std::array::from_fn(|i| base[i] + jumps[i])
    }

    fn primal_log_return_cumulants_8(&self, expiry: f64) -> [f64; 8] {
        let b0 = BatesParams {
            heston: HestonParams {
                v0: self.heston.v0.val(),
                kappa: self.heston.kappa.val(),
                theta: self.heston.theta.val(),
                sigma_v: self.heston.sigma_v.val(),
                rho: self.heston.rho.val(),
            },
            lambda: self.lambda.val(),
            mu_j: self.mu_j.val(),
            sigma_j: self.sigma_j.val(),
        };
        b0.log_return_cumulants_8(expiry)
    }

    fn control_variate_variance(&self, expiry: T) -> T {
        let jump_var = crate::heston::merton_jump_variance(self.mu_j, self.sigma_j, self.lambda);
        (self.heston.control_variate_variance(expiry) + jump_var).max_val(T::from_f64(1e-8))
    }

    fn primal_contour_angle_params(&self, expiry: f64) -> Option<(f64, f64, f64)> {
        self.heston.primal_contour_angle_params(expiry)
    }
}

// ============================================================================
// Andersen-Lake Optimal Angled-Contour ExpSinh Strip Pricer
// ============================================================================

/// Configuration for [`price_optimal_contour_strip`] and [`try_price_optimal_contour_strip`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OptimalContourConfig {
    /// Requested `ExpSinh` nodes. The adaptive grid uses 1,025 to 4,097 nodes.
    pub n_quad: usize,
    /// Lower bound for `u(t) = s * exp(pi/2 * sinh(t))`.
    pub t_min: f64,
    /// Upper bound. The default pair `(-4, 3.2)` selects automatic scaling
    /// and an effective upper bound of 1.55.
    pub t_max: f64,
    /// Optional override for contour shift `\alpha` in `z(u) = u(1 + i \tan\gamma) - i\alpha`.
    pub alpha_override: Option<f64>,
    /// Optional override for contour angle tangent `\tan\gamma`.
    pub tan_gamma_override: Option<f64>,
}

impl Default for OptimalContourConfig {
    fn default() -> Self {
        Self {
            n_quad: 129,
            t_min: -4.0,
            t_max: 3.2,
            alpha_override: None,
            tan_gamma_override: None,
        }
    }
}

fn select_primal_alpha_and_tan_gamma<T: Real, M: ComplexUnitLogCharFunc<T>>(
    model: &M,
    expiry_0: f64,
    k_min: f64,
    k_max: f64,
    config: &OptimalContourConfig,
) -> (f64, f64) {
    let k_mid = 0.5 * (k_min + k_max);
    let alpha = if let Some(a) = config.alpha_override {
        a
    } else {
        // Solve the strictly convex saddle-point stationarity equation g'(alpha) = 0 on [0.05, 0.95]
        // where g(alpha) = Re ln phi(-i*alpha) - ln(alpha*(1 - alpha)) - alpha*k_mid.
        let grad = |a: f64| -> f64 {
            let ln_d = model.primal_ln_cf_neg_imag_dual1(ql_ad::Dual::variable(a, 0), expiry_0);
            ln_d.d[0] - 1.0 / a + 1.0 / (1.0 - a) - k_mid
        };
        let mut lo = 0.05_f64;
        let mut hi = 0.95_f64;
        let glo = grad(lo);
        let ghi = grad(hi);
        if !glo.is_finite() || !ghi.is_finite() {
            0.5
        } else if glo >= 0.0 {
            lo
        } else if ghi <= 0.0 {
            hi
        } else {
            for _ in 0..54 {
                let mid = 0.5 * (lo + hi);
                let gm = grad(mid);
                if !gm.is_finite() {
                    break;
                }
                if gm <= 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        }
    };

    let tan_gamma = if let Some(tg) = config.tan_gamma_override {
        tg
    } else if let Some((v_int, sigma, rho)) = model.primal_contour_angle_params(expiry_0) {
        // The large-frequency phase is proportional to k + rho*v_int/sigma.
        // With perfect correlation the horizontal contour can lose all decay,
        // even at the forward. Tilt away from this phase for the whole strip.
        let pivot = -rho * v_int / sigma;
        let slope = (std::f64::consts::PI / 12.).tan();
        if k_max < pivot && (k_max < -1e-6 || rho.abs() == 1.) {
            slope
        } else if k_min > pivot && (k_min > 1e-6 || rho.abs() == 1.) {
            -slope
        } else {
            0.0
        }
    } else {
        0.0
    };

    (alpha, tan_gamma)
}

fn strip_forward_and_discount<T: Real>(
    model: &impl ComplexUnitLogCharFunc<T>,
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
) -> Result<(T, T), ModelsError> {
    if !model.has_valid_parameters() {
        return Err(ModelsError::InvalidInput(
            "invalid characteristic function parameters",
        ));
    }
    if ![spot, rate, div, expiry].iter().all(Real::all_lanes_finite)
        || spot.val() <= 0.0
        || expiry.val() <= 0.0
        || strikes
            .iter()
            .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
    {
        return Err(ModelsError::InvalidInput(
            "positive finite spot, strikes and expiry and finite rates required",
        ));
    }
    let fwd = spot * ((rate - div) * expiry).exp();
    let df = (-rate * expiry).exp();
    if [fwd, df]
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val() <= 0.)
    {
        return Err(ModelsError::InvalidInput(
            "unrepresentable forward or discount factor",
        ));
    }
    Ok((fwd, df))
}

/// Checked Andersen-Lake optimal angled-contour `ExpSinh` European option strip pricer.
///
/// A Black control variate cancels the poles at `0` and `-i`. AD holds the
/// contour and quadrature nodes fixed. Strikes share transform evaluations
/// unless perfect correlation requires individual contour directions.
#[allow(clippy::too_many_arguments)]
pub fn try_price_optimal_contour_strip<T: Real, M: ComplexUnitLogCharFunc<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
    is_call: bool,
    config: &OptimalContourConfig,
) -> Result<Vec<T>, ModelsError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if strikes.is_empty() {
            return Ok(Vec::new());
        }
        if config.n_quad < 8
            || !(config.t_max - config.t_min).is_finite()
            || config.t_max <= config.t_min
            || config.alpha_override.is_some_and(|x| !x.is_finite())
            || config.tan_gamma_override.is_some_and(|x| !x.is_finite())
        {
            return Err(ModelsError::InvalidInput("invalid contour configuration"));
        }
        let (fwd, df_r) = strip_forward_and_discount(model, spot, strikes, rate, div, expiry)?;
        let check = |price: T| {
            price
                .all_lanes_finite()
                .then_some(price)
                .ok_or(ModelsError::InvalidInput(
                    "non-finite contour price or sensitivity",
                ))
        };
        if let Some(price) = gaussian_payoff(model, spot, rate, div, expiry, is_call) {
            return strikes.iter().copied().map(price).map(check).collect();
        }
        let expiry_0 = expiry.val();
        let fwd_0 = fwd.val();

        let mut k_min = log_moneyness(strikes[0].val(), fwd_0);
        let mut k_max = k_min;
        for s in &strikes[1..] {
            let kj = log_moneyness(s.val(), fwd_0);
            k_min = k_min.min(kj);
            k_max = k_max.max(kj);
        }

        let (alpha_0, tan_gamma_0) =
            select_primal_alpha_and_tan_gamma(model, expiry_0, k_min, k_max, config);
        if strikes.len() > 1
            && tan_gamma_0 == 0.
            && config.tan_gamma_override.is_none()
            && model
                .primal_contour_angle_params(expiry_0)
                .is_some_and(|(_, _, rho)| rho.abs() == 1.)
        {
            // Strikes on opposite sides of the phase change need opposite tilts.
            return strikes
                .iter()
                .map(|strike| {
                    try_price_optimal_contour_strip(
                        model,
                        spot,
                        std::slice::from_ref(strike),
                        rate,
                        div,
                        expiry,
                        is_call,
                        config,
                    )
                    .map(|prices| prices[0])
                })
                .collect();
        }

        let v_cv = model.control_variate_variance(expiry);
        let half_vcv_t = v_cv * expiry * 0.5;
        let vol_cv = v_cv.sqrt();
        let half_vcv_t_0 = 0.5 * v_cv.val() * expiry_0;
        let k_abs_max = k_min.abs().max(k_max.abs());

        // Locate the primal frequency horizon `u_hi` where both characteristic functions
        // (including any contour-angle exponential factor) decay below `1e-18`.
        // Quantize `u_hi`, `scale_0`, and `n_q` to powers of two so primal `f64` evaluations are
        // locally smooth (free of integer `ceil()` jumps under small parameter perturbations).
        let raw_base_u = (1.0 / (v_cv.val().max(1e-12) * expiry_0).sqrt()).clamp(1.0, 1e5);
        let base_u = 2.0_f64.powi(raw_base_u.log2().round() as i32);
        let decayed_at = |u: f64| -> bool {
            let z = Complex::new(u, u * tan_gamma_0 - alpha_0);
            let q = z * z + Complex::new(0.0, 1.0) * z;
            let k_gain = (k_min * u * tan_gamma_0).max(k_max * u * tan_gamma_0);
            let damp = -2.0 * (1.0 + u).ln();
            let ln_cv = -half_vcv_t_0 * q.re + k_gain + damp;
            let ln_ph = model.primal_ln_char_func_unit_forward(z, expiry_0).re + k_gain + damp;
            ln_cv < -46.0 && ln_ph < -46.0
        };
        let mut u_hi = base_u * 8.0;
        while u_hi < 1e7 && !(decayed_at(u_hi) && decayed_at(u_hi * 1.35)) {
            u_hi *= 2.0;
        }

        // Keep the lower frequency near zero even for large u_hi, where
        // omitting a small interval can move the price below intrinsic.
        let use_default_window =
            (config.t_min - (-4.0)).abs() < 1e-12 && (config.t_max - 3.2).abs() < 1e-12;
        let (t_lo, t_hi, scale_0) = if use_default_window {
            (config.t_min, 1.55_f64, (u_hi / 8.0).max(0.5))
        } else {
            let raw_s = (0.5 / (0.5 * v_cv.val().max(1e-12) * expiry_0).sqrt()).clamp(0.1, 1e5);
            let s = 2.0_f64.powi(raw_s.log2().round() as i32);
            (config.t_min, config.t_max, s)
        };
        let osc_nodes = (((t_hi - t_lo) * t_hi.cosh() * (scale_0 * 34.5) * k_abs_max * 4.0).ceil()
            as usize)
            .clamp(1024, 4096)
            .next_power_of_two()
            + 1;
        let n_q = config.n_quad.max(osc_nodes).min(4097);
        let h_step = (t_hi - t_lo) / (n_q - 1) as f64;
        let slope_cpx = Complex::<T>::from_f64(1.0, tan_gamma_0);
        let i_cpx = Complex::<T>::i();

        // Evaluate shared characteristic function difference once per active quadrature node.
        let mut shared_nodes = Vec::with_capacity(n_q);
        for q in 0..n_q {
            let t_q = t_lo + h_step * q as f64;
            let sinh_t = t_q.sinh();
            let cosh_t = t_q.cosh();
            let arg = std::f64::consts::FRAC_PI_2 * sinh_t;
            if arg > 680.0 {
                continue;
            }
            let u_q = scale_0 * arg.exp();
            let du_dt = std::f64::consts::FRAC_PI_2 * cosh_t * u_q;
            let weight_q = h_step * du_dt;

            let z_0 = Complex::new(u_q, u_q * tan_gamma_0 - alpha_0);
            let q_0 = z_0 * z_0 + Complex::new(0.0, 1.0) * z_0;
            let ln_cv_0 = -half_vcv_t_0 * q_0.re;
            let ln_phi_0 = model.primal_ln_char_func_unit_forward(z_0, expiry_0).re;
            // On an angled contour the transform can grow while the strike
            // phase decays. Transfer their common real scale before taking exp.
            let gain = (k_min * z_0.im).max(k_max * z_0.im);
            let shift = ln_cv_0.max(ln_phi_0);
            if shift + gain < -680.0 {
                continue;
            }

            let z_t = Complex::from_f64(z_0.re, z_0.im);
            let z_plus_i = z_t + i_cpx;
            let q_t = z_t * z_plus_i;
            let scale = T::from_f64(shift);
            let phi_cv = (-q_t * half_vcv_t - scale).exp();
            let phi_mod = (model.ln_char_func_unit_forward(z_t, expiry) - scale).exp();
            let kernel = (phi_cv - phi_mod) * slope_cpx / q_t * T::from_f64(weight_q);
            shared_nodes.push((z_0.re, z_0.im, shift, kernel));
        }

        if shared_nodes.is_empty() {
            return Err(ModelsError::InvalidInput("empty contour quadrature"));
        }
        let inv_pi = T::from_f64(std::f64::consts::FRAC_1_PI);

        let mut out = Vec::with_capacity(strikes.len());
        for &strike in strikes {
            let bs_cv = ql_vol::black76_price(fwd, strike, vol_cv, expiry, df_r, is_call);
            let k_log = log_moneyness(strike, fwd);
            let mut integral = T::zero();
            let mut correction = T::zero();
            for &(z_re, z_im, shift, kernel) in &shared_nodes {
                // exp(-i * z * k) = exp((z_im - i * z_re) * k)
                let exp_re = (k_log * z_im + shift).exp();
                let phase_arg = -k_log * z_re;
                let phase = Complex::new(exp_re * phase_arg.cos(), exp_re * phase_arg.sin());
                let term = (phase * kernel).re - correction;
                let next = integral + term;
                correction = (next - integral) - term;
                integral = next;
            }
            let price = bs_cv + df_r * strike * inv_pi * integral;
            out.push(check(price)?);
        }
        Ok(out)
    })
}

/// Andersen-Lake optimal angled-contour `ExpSinh` European option strip pricer.
#[allow(clippy::too_many_arguments)]
pub fn price_optimal_contour_strip<T: Real, M: ComplexUnitLogCharFunc<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
    is_call: bool,
    config: &OptimalContourConfig,
) -> Vec<T> {
    try_price_optimal_contour_strip(model, spot, strikes, rate, div, expiry, is_call, config)
        .expect("invalid OptimalContour inputs; use try_price_optimal_contour_strip")
}

// ============================================================================
// Junike-Pankrashkin Certified Forward-Centered COS Strip Pricer
// ============================================================================

/// Configuration for [`try_certified_cos_price_strip`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CertifiedCosConfig {
    /// Target truncation error tolerance `\varepsilon_{trunc} > 0` (default: `5e-9`).
    pub eps_trunc: f64,
    /// Target cosine-series truncation error tolerance `\varepsilon_{series} > 0` (default: `5e-9`).
    pub eps_series: f64,
    /// Central even moment order `2n` in `{4, 6, 8}` for Markov's inequality (default: `8`).
    pub moment_order: usize,
    /// Smoothness order `s >= 1` in `B_{s+1} = (1/pi) \int_0^\infty u^{s+1} |\phi(u)| du` (default: `12`).
    pub smoothness_order_s: usize,
    /// Hard cap on certified cosine terms `N`; returns [`ModelsError::CertifiedBoundExceeded`] if exceeded.
    pub max_terms: usize,
}

impl Default for CertifiedCosConfig {
    fn default() -> Self {
        Self {
            eps_trunc: 5e-9,
            eps_series: 5e-9,
            moment_order: 8,
            smoothness_order_s: 12,
            max_terms: 4096,
        }
    }
}

impl CertifiedCosConfig {
    pub(crate) fn validate(&self) -> Result<(), ModelsError> {
        if !matches!(self.moment_order, 4 | 6 | 8)
            || !self.eps_trunc.is_finite()
            || self.eps_trunc <= 0.0
            || !self.eps_series.is_finite()
            || self.eps_series <= 0.0
            || !(1..=(i32::MAX - 3) as usize).contains(&self.smoothness_order_s)
            || self.max_terms < 2
        {
            return Err(ModelsError::InvalidInput(
                "invalid certified COS configuration",
            ));
        }
        Ok(())
    }
}

/// Certified truncation and series error diagnostics returned by [`try_certified_cos_price_strip`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CertifiedCosDiagnostics {
    /// Certified Markov half-width `L = (2 * K_max * D * \bar{\mu}_{2n} / \varepsilon_{trunc})^{1/(2n)}`.
    pub truncation_l: f64,
    /// Lower truncation endpoint `a = \mu_1 - L`.
    pub a: f64,
    /// Upper truncation endpoint `b = \mu_1 + L`.
    pub b: f64,
    /// Certified number of cosine expansion terms `N`.
    pub n_terms: usize,
    /// Central even moment order `2n` used in Markov's inequality.
    pub moment_order: usize,
    /// Primal value of `\bar{\mu}_{2n}`.
    pub central_moment: f64,
    /// Primal spectral derivative bound `B_{s+1} = (1/pi) \int_0^\infty u^{s+1} |\phi(u)| du`.
    pub series_bound_b: f64,
    /// Certified domain truncation error upper bound.
    pub certified_trunc_error: f64,
    /// Certified series truncation error upper bound at `n_terms`.
    pub certified_series_error: f64,
}

fn compute_primal_series_bound_b<T: Real, M: ComplexUnitLogCharFunc<T>>(
    model: &M,
    expiry_0: f64,
    c2_0: f64,
    s_order: usize,
) -> f64 {
    let scale = (1.0 / c2_0.max(1e-12).sqrt()).clamp(0.1, 1e6);
    let n_q = 129usize;
    let t_min = -4.0_f64;
    let t_max = 3.2_f64;
    let h = (t_max - t_min) / (n_q - 1) as f64;
    let power = (s_order + 1) as i32;
    let mut sum = 0.0_f64;
    for q in 0..n_q {
        let t = t_min + h * q as f64;
        let arg = std::f64::consts::FRAC_PI_2 * t.sinh();
        if arg > 650.0 {
            continue;
        }
        let u = scale * arg.exp();
        let du_dt = std::f64::consts::FRAC_PI_2 * t.cosh() * u;
        let ln_phi = model
            .primal_ln_char_func_unit_forward(Complex::new(u, 0.0), expiry_0)
            .re;
        if ln_phi < -680.0 {
            continue;
        }
        if !ln_phi.is_finite() {
            return f64::INFINITY;
        }
        let log_integrand = (power as f64) * u.ln() + ln_phi;
        if log_integrand > 680.0 {
            return f64::INFINITY;
        }
        sum += h * du_dt * log_integrand.exp();
    }
    sum * std::f64::consts::FRAC_1_PI
}

/// Cancellation-free `exp(-delta) - 1 + delta`, using a smooth alternating Taylor
/// polynomial when `|delta| < 1e-2` so AD jets stay smooth across the threshold.
#[inline]
fn forward_cos_exp_rem<T: Real>(delta: T) -> T {
    if delta.val().abs() < 1e-2 {
        let d2 = delta * delta;
        d2 * (T::from_f64(0.5)
            + delta
                * (-T::from_f64(1.0 / 6.0)
                    + delta
                        * (T::from_f64(1.0 / 24.0)
                            + delta
                                * (-T::from_f64(1.0 / 120.0)
                                    + delta
                                        * (T::from_f64(1.0 / 720.0)
                                            - delta * T::from_f64(1.0 / 5040.0))))))
    } else {
        (-delta).exp() - T::one() + delta
    }
}

/// Junike-Pankrashkin certified forward-centered COS European option strip pricer.
///
/// Certifies `L = (2 * K_max * D * \bar{\mu}_{2n} / \varepsilon_{trunc})^{1/(2n)}` via Markov's
/// inequality and `N` from `B_{s+1} = (1/pi) \int_0^\infty u^{s+1} |\phi(u)| du`, returning
/// [`ModelsError::CertifiedBoundExceeded`] if `N > config.max_terms`. Holds primal `(a, b, N)`
/// fixed during AD, shares cosine density coefficients `A_k` across all strikes, and prices
/// via forward-centered puts plus put-call parity. The series estimate assumes a smooth
/// density and uses numerical quadrature for the spectral integral. The reported
/// truncation bounds exclude floating-point roundoff.
#[allow(clippy::too_many_arguments)]
pub fn try_certified_cos_price_strip<T: Real, M: ComplexUnitLogCharFunc<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
    is_call: bool,
    config: &CertifiedCosConfig,
) -> Result<(Vec<T>, CertifiedCosDiagnostics), ModelsError> {
    try_certified_cos_by_side(
        model,
        spot,
        strikes,
        rate,
        div,
        expiry,
        &|_| is_call,
        config,
    )
}

// Allow calibration and implied smiles to use the OTM side of each
// strike while keeping one density grid in the caller's original order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_certified_cos_by_side<T: Real, M: ComplexUnitLogCharFunc<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div: T,
    expiry: T,
    side: &dyn Fn(usize) -> bool,
    config: &CertifiedCosConfig,
) -> Result<(Vec<T>, CertifiedCosDiagnostics), ModelsError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;

        let (fwd, df_r) = strip_forward_and_discount(model, spot, strikes, rate, div, expiry)?;
        let expiry_0 = expiry.val();
        let df_0 = df_r.val();
        let fwd_0 = fwd.val();
        let k_max_0 = strikes
            .iter()
            .map(|k| k.val())
            .fold(fwd_0, f64::max)
            .max(1e-12);

        // Grid selection is strictly primal: compute cumulants and central even moment once in f64.
        let cumulants_0 = model.primal_log_return_cumulants_8(expiry_0);
        let [m4_0, m6_0, m8_0] = bell_central_even_moments_from_cumulants(&cumulants_0);
        let mu1_0 = cumulants_0[0];
        let c2_0 = cumulants_0[1];
        let moment = match config.moment_order {
            4 => m4_0,
            6 => m6_0,
            8 => m8_0,
            _ => unreachable!(),
        };
        if !mu1_0.is_finite()
            || !c2_0.is_finite()
            || c2_0 < 0.
            || !moment.is_finite()
            || moment < 0.
        {
            return Err(ModelsError::InvalidInput(
                "invalid cumulants or central moments in certified COS",
            ));
        }
        let mu_2n_0 = moment.max(1e-30);

        let order_f = config.moment_order as f64;
        let l_markov = (2.0 * k_max_0 * df_0 * mu_2n_0 / config.eps_trunc).powf(1.0 / order_f);
        let a_0 = mu1_0 - l_markov;
        let b_0 = mu1_0 + l_markov;
        let width_0 = b_0 - a_0;
        let inv_width_0 = 1.0 / width_0;
        if !inv_width_0.is_finite() || inv_width_0 <= 0. {
            return Err(ModelsError::InvalidInput(
                "unrepresentable certified COS interval",
            ));
        }

        let s = config.smoothness_order_s;
        let b_bound = compute_primal_series_bound_b(model, expiry_0, c2_0, s);
        let exceeded = |required_terms| ModelsError::CertifiedBoundExceeded {
            required_terms,
            max_terms: config.max_terms,
            truncation_l: l_markov,
            series_bound_b: b_bound,
        };
        if !b_bound.is_finite() || b_bound <= 0.0 {
            return Err(exceeded(usize::MAX));
        }

        // Series error bound:
        // E_series(N) <= 4 * D * max(F, K_max) * (b - a)^{s + 3} * B_{s + 1} / ((s + 2) * pi^{s + 3} * (N - 1)^{s + 2}).
        let s_plus_2 = (s + 2) as f64;
        let s_plus_3 = (s + 3) as i32;
        let ratio_pi = width_0 / std::f64::consts::PI;
        let numerator = 4.0 * df_0 * k_max_0 * ratio_pi.powi(s_plus_3) * b_bound;
        let denom = s_plus_2 * config.eps_series;
        let n_minus_1_f = (numerator / denom).powf(1.0 / s_plus_2).ceil();
        if !n_minus_1_f.is_finite() || n_minus_1_f >= (usize::MAX - 2) as f64 {
            return Err(exceeded(usize::MAX));
        }
        let n_terms = ((n_minus_1_f as usize) + 1).max(16);
        if n_terms > config.max_terms {
            return Err(exceeded(n_terms));
        }

        let cert_trunc_err =
            2.0 * k_max_0 * df_0 * mu_2n_0 / l_markov.powi(config.moment_order as i32);
        let cert_series_err = numerator / (s_plus_2 * ((n_terms - 1) as f64).powi((s + 2) as i32));
        if !cert_trunc_err.is_finite() || !cert_series_err.is_finite() {
            return Err(exceeded(usize::MAX));
        }
        let diagnostics = CertifiedCosDiagnostics {
            truncation_l: l_markov,
            a: a_0,
            b: b_0,
            n_terms,
            moment_order: config.moment_order,
            central_moment: mu_2n_0,
            series_bound_b: b_bound,
            certified_trunc_error: cert_trunc_err,
            certified_series_error: cert_series_err,
        };

        if strikes.is_empty() {
            return Ok((Vec::new(), diagnostics));
        }

        // Precompute strike-shared cosine expansion coefficients A_k = Re[phi(eta_k) * exp(-i * eta_k * a)].
        let d_eta = std::f64::consts::PI * inv_width_0;
        let mut a_coeffs = Vec::new();
        a_coeffs.try_reserve_exact(n_terms).map_err(|_| {
            ModelsError::InvalidInput("certified COS coefficient array is too large")
        })?;
        model.fill_certified_cos_a_coeffs(expiry, d_eta, a_0, n_terms, &mut a_coeffs);

        let two_inv_width = 2.0 * inv_width_0;
        let mut prices = Vec::with_capacity(strikes.len());
        let mut markets = [None, None];
        let hi = T::from_f64(b_0);
        for (i, &strike) in strikes.iter().enumerate() {
            let is_call = side(i);
            let market = *markets[usize::from(is_call)]
                .get_or_insert_with(|| CosMarket::new(spot, rate, div, expiry, is_call));
            let x = market.log_fk(strike);
            let z = -x;
            let put = if z.val() <= a_0 {
                T::zero()
            } else {
                let delta = z.min_val(hi) - a_0;
                let exp_rem = forward_cos_exp_rem(delta);
                let mut sum = a_coeffs[0] * exp_rem * 0.5;
                let d_theta = delta * d_eta;
                let step_tc = d_theta.cos();
                let step_ts = d_theta.sin();
                let mut cos_t = T::one();
                let mut sin_t = T::zero();
                for (k_idx, &ak) in a_coeffs.iter().enumerate().skip(1) {
                    let eta_k = k_idx as f64 * d_eta;
                    let theta = delta * eta_k;
                    step_phasor_real_32(k_idx, d_theta, step_tc, step_ts, &mut cos_t, &mut sin_t);
                    let bracket = if theta.val().abs() < 1e-2 {
                        let sin_half = (theta * 0.5).sin();
                        let one_minus_cos = sin_half * sin_half * 2.0;
                        let t2 = theta * theta;
                        let sinc_minus_one = t2
                            * (-T::from_f64(1.0 / 6.0)
                                + t2 * (T::from_f64(1.0 / 120.0)
                                    + t2 * (-T::from_f64(1.0 / 5040.0)
                                        + t2 * T::from_f64(1.0 / 362_880.0))));
                        exp_rem + one_minus_cos + delta * sinc_minus_one
                    } else {
                        let one_minus_cos = if cos_t.val() > 0.0 {
                            (sin_t * sin_t) / (T::one() + cos_t)
                        } else {
                            T::one() - cos_t
                        };
                        exp_rem + one_minus_cos + (sin_t / eta_k - delta)
                    };
                    sum += ak * bracket / (1.0 + eta_k * eta_k);
                }
                sum * two_inv_width
            };
            let price = market.price(strike, x, hi, put);
            if !price.all_lanes_finite() {
                return Err(ModelsError::InvalidInput(
                    "non-finite certified COS price or sensitivity",
                ));
            }
            let (upper, lower) = if is_call {
                (fwd_0, fwd_0 - strike.val())
            } else {
                (strike.val(), strike.val() - fwd_0)
            };
            let error = cert_trunc_err + cert_series_err;
            if price.val() - df_0 * upper > error || df_0 * lower.max(0.) - price.val() > error {
                return Err(ModelsError::InvalidInput(
                    "certified COS price violates payoff bounds",
                ));
            }
            prices.push(price);
        }

        Ok((prices, diagnostics))
    })
}

// ============================================================================
// Kalicanin Dimitrov et al. (arXiv:2601.00815v1) Double-Heston AES Simulation
// ============================================================================

/// Result of [`simulate_double_heston_aes`] across a strip of strikes.
#[derive(Clone, Debug, PartialEq)]
pub struct DoubleHestonAesStripResult {
    /// Monte Carlo option prices for each strike in `strikes`.
    pub prices: Vec<f64>,
    /// Standard errors of the Monte Carlo estimators for each strike.
    pub std_errors: Vec<f64>,
    /// Sample mean of terminal spot `S_T`.
    pub terminal_spot_mean: f64,
    /// Analytical risk-neutral forward `F = S_0 * exp((r - q) * T)`.
    pub forward: f64,
}

struct PhiloxStream {
    rng: PhiloxRng,
    path_id: u64,
    counter: u32,
    buf_u: [f64; 4],
    idx_u: usize,
}

impl PhiloxStream {
    fn new(seed: u64, path_id: u64) -> Self {
        let rng = PhiloxRng::new(seed);
        let buf_u = rng.uniform4(path_id, 0);
        Self {
            rng,
            path_id,
            counter: 1,
            buf_u,
            idx_u: 0,
        }
    }

    #[inline]
    fn next_uniform(&mut self) -> f64 {
        if self.idx_u >= 4 {
            self.buf_u = self.rng.uniform4(self.path_id, self.counter);
            self.counter = self.counter.wrapping_add(1);
            self.idx_u = 0;
        }
        let u = self.buf_u[self.idx_u];
        self.idx_u += 1;
        u
    }

    #[inline]
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_uniform();
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Exact Marsaglia-Tsang (2000) Gamma(alpha, 1) variate for all `alpha > 0`.
    fn sample_gamma(&mut self, alpha: f64) -> f64 {
        if alpha <= 0.0 {
            return 0.0;
        }
        if alpha < 1.0 {
            let g = self.sample_gamma(alpha + 1.0);
            let u = self.next_uniform();
            return g * u.powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = if d > f64::MAX / 9. {
            (1. / 3.) / d.sqrt()
        } else {
            1. / (9. * d).sqrt()
        };
        loop {
            let z = self.next_normal();
            let v_root = 1.0 + c * z;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_uniform();
            if u < 1.0 - 0.0331 * (z * z) * (z * z) {
                return d * v;
            }
            if u.ln() < 0.5 * z * z + d * ln1p_minus_delta(v - 1.0) {
                return d * v;
            }
        }
    }

    /// Exact Poisson(mu) variate (Knuth product for `mu <= 30`, Hormann PTRS for `mu > 30`).
    fn sample_poisson(&mut self, mu: f64) -> f64 {
        if mu <= 0.0 {
            return 0.;
        }
        if mu <= 30.0 {
            let limit = (-mu).exp();
            let mut k = 0.;
            let mut prod = self.next_uniform();
            while prod > limit {
                k += 1.;
                prod *= self.next_uniform();
            }
            return k;
        }
        // Hormann (1993) Transformed Rejection (PTRS) exact for mu > 30.
        let smu = mu.sqrt();
        let b = 0.931 + 2.53 * smu;
        let a = -0.059 + 0.02483 * b;
        let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            let u = self.next_uniform() - 0.5;
            let v = self.next_uniform();
            let us = 0.5 - u.abs();
            let k_f = ((2.0 * a / us + b) * u + mu + 0.43).floor();
            if k_f < 0.0 {
                continue;
            }
            if us >= 0.07 && v <= vr {
                return k_f;
            }
            if us < 0.013 && v > us {
                continue;
            }
            // P(N=k) is the Gamma(k+1, 1) density at mu. Keep the candidate
            // in floating point since the noncentrality can exceed u64::MAX.
            let lhs = (v * inv_alpha / (a / (us * us) + b)).ln();
            if lhs <= log_gamma_pdf_real(k_f + 1., mu) {
                return k_f;
            }
        }
    }

    /// Exact noncentral chi-squared `\chi'^2(df, nonc)` variate for all `df > 0, nonc >= 0`.
    fn sample_noncentral_chi_square(&mut self, df: f64, nonc: f64) -> f64 {
        let lam = nonc.max(0.0);
        if df > 1.0 {
            let z = self.next_normal();
            let g = self.sample_gamma(0.5 * (df - 1.0));
            let s = z + lam.sqrt();
            s * s + 2.0 * g
        } else {
            let n = self.sample_poisson(0.5 * lam);
            let shape = 0.5 * df + n;
            if shape <= 0.0 {
                0.0
            } else {
                2.0 * self.sample_gamma(shape)
            }
        }
    }
}

enum CirAesFactor {
    Deterministic {
        moments: HestonQeMoments<f64>,
        theta: f64,
    },
    Stochastic {
        decay: f64,
        c: f64,
        df: f64,
        slope: f64,
        central_correction: f64,
        initial_correction: f64,
        variance_weight: f64,
    },
}

impl CirAesFactor {
    fn new(p: &HestonParams<f64>, dt: f64) -> Result<Self, ModelsError> {
        let HestonParams {
            kappa,
            theta,
            sigma_v,
            rho,
            v0,
        } = *p;
        // A deterministic (or absorbed) factor reveals no stock innovation.
        if sigma_v <= 1e-12 || (v0 == 0. && (theta == 0. || kappa == 0.)) {
            return Ok(Self::Deterministic {
                moments: HestonQeMoments::new(kappa, dt),
                theta,
            });
        }
        let kdt = kappa * dt;
        let c = 0.25 * sigma_v * sigma_v * dt * crate::short_rate::decay_integral_ratio(kdt);
        let df = 4. * kappa * theta / (sigma_v * sigma_v);
        let slope = (rho / sigma_v) * (1. + 0.5 * kdt) - 0.25 * rho * rho * dt;
        let x = 2. * slope * c;
        if x >= 1. || !x.is_finite() || c <= 0. || !df.is_finite() {
            return Err(ModelsError::InvalidInput(
                "Double-Heston AES requires a finite conditional spot moment, refine the grid",
            ));
        }
        // Center the noncentral chi-square log-MGF before dividing by small
        // vol-of-vol. Its two terms depend on df and the decayed variance.
        Ok(Self::Stochastic {
            decay: (-kdt).exp(),
            c,
            df,
            slope,
            central_correction: -0.5 * df * ln1p_minus_delta(-x),
            initial_correction: slope * x / (1. - x),
            variance_weight: 0.5 * (1. - rho * rho) * dt,
        })
    }

    /// Next variance, conditional log return drift and orthogonal stock variance.
    #[inline]
    fn step(&self, v: f64, stream: &mut PhiloxStream) -> Result<(f64, f64, f64), ModelsError> {
        match *self {
            Self::Deterministic { moments, theta } => {
                let (next, _, iv) = moments.evaluate(v, theta);
                Ok((next, -0.5 * iv, iv))
            }
            Self::Stochastic {
                decay,
                c,
                df,
                slope,
                central_correction,
                initial_correction,
                variance_weight,
            } => {
                let initial = v * decay;
                let nonc = initial / c;
                if !nonc.is_finite() {
                    return Err(ModelsError::InvalidInput(
                        "non-finite Double-Heston AES noncentrality",
                    ));
                }
                let next = c * stream.sample_noncentral_chi_square(df, nonc);
                let iv = variance_weight * (v + next);
                let correction = central_correction + initial * initial_correction;
                let drift = slope * (next - (df * c + initial)) - correction - 0.5 * iv;
                Ok((next, drift, iv))
            }
        }
    }
}

/// Checked Kalicanin Dimitrov et al. (`arXiv:2601.00815v1`) Double-Heston Almost-Exact
/// Simulation (`AES`) European option strip pricer using exact noncentral `\chi'^2` CIR
/// variance transitions. Stochastic factors use trapezoidal integrated variance
/// and a conditional martingale correction. A step without a finite exponential
/// moment returns [`ModelsError::InvalidInput`]. Deterministic factors (vol-of-vol
/// at most `1e-12`) use their exact integrated variance.
/// Each of the `n_paths` draws has equal weight. An odd count ends with a single
/// positive-sign innovation after the complete antithetic pairs.
#[allow(clippy::too_many_arguments)]
pub fn try_simulate_double_heston_aes(
    params: &DoubleHestonParams<f64>,
    spot: f64,
    strikes: &[f64],
    rate: f64,
    div: f64,
    expiry: f64,
    is_call: bool,
    n_steps: usize,
    n_paths: usize,
    seed: u64,
) -> Result<DoubleHestonAesStripResult, ModelsError> {
    let (forward, df_r) = strip_forward_and_discount(params, spot, strikes, rate, div, expiry)?;
    if n_steps == 0 || n_paths < 2 {
        return Err(ModelsError::InvalidInput(
            "valid DoubleHestonParams, n_steps >= 1 and n_paths >= 2 required",
        ));
    }

    // Each pair needs at least two uniforms per step for the spot innovation.
    let n_pairs = n_paths.div_ceil(2);
    if n_paths as u64 > 1_u64 << f64::MANTISSA_DIGITS
        || n_steps > u32::MAX as usize
        || n_pairs
            .checked_mul(2)
            .and_then(|n| n.checked_mul(n_steps))
            .is_none()
    {
        return Err(ModelsError::InvalidInput(
            "unrepresentable Double-Heston AES counts",
        ));
    }
    let numerical = ModelsError::InvalidInput("non-finite Double-Heston AES statistic");
    let sample_error = |_| numerical.clone();
    if strikes.is_empty() {
        return Ok(DoubleHestonAesStripResult {
            prices: Vec::new(),
            std_errors: Vec::new(),
            terminal_spot_mean: forward,
            forward,
        });
    }

    let dt = expiry / n_steps as f64;
    let f1 = CirAesFactor::new(&params.factor1, dt)?;
    let f2 = CirAesFactor::new(&params.factor2, dt)?;
    let log_s0 = spot.ln();
    let carry_dt = (rate - div) * dt;
    // Pair antithetic orthogonal spot innovations on each exact CIR variance trajectory.
    let mut prices = vec![0.0; strikes.len()];
    let mut stats: Vec<_> = strikes.iter().map(|_| AntitheticStats::new(true)).collect();
    let mut spot_moments = MonteCarloMoments::default();
    let mut spot_sum = 0.0_f64;

    for pair_idx in 0..n_pairs {
        let paired = pair_idx < n_paths / 2;
        let mut stream = PhiloxStream::new(seed, pair_idx as u64);
        let mut v1 = params.factor1.v0;
        let mut v2 = params.factor2.v0;
        let mut log_s_pos = log_s0;
        let mut log_s_neg = log_s0;

        for _ in 0..n_steps {
            let (v1_next, drift1, iv1) = f1.step(v1, &mut stream)?;
            let (v2_next, drift2, iv2) = f2.step(v2, &mut stream)?;
            let cond_std = (iv1 + iv2).sqrt();
            let z_spot = stream.next_normal();
            let base = carry_dt + drift1 + drift2;
            log_s_pos += base + cond_std * z_spot;
            if paired {
                log_s_neg += base - cond_std * z_spot;
            }
            v1 = v1_next;
            v2 = v2_next;
        }

        let pair = [log_s_pos.exp(), if paired { log_s_neg.exp() } else { 0.0 }];
        let spots = &pair[..1 + usize::from(paired)];
        for &s in spots {
            spot_moments.push(s).map_err(sample_error)?;
        }
        spot_sum += pair[0] + pair[1];
        for (j, &strike) in strikes.iter().enumerate() {
            let mut pair_sum = 0.0;
            for &s in spots {
                let payoff = if is_call { s - strike } else { strike - s }.max(0.0);
                stats[j].push(payoff).map_err(sample_error)?;
                pair_sum += payoff;
            }
            prices[j] += 0.5 * df_r * pair_sum;
        }
    }

    // Preserve the seeded pairwise reduction, falling back to scaled moments on overflow.
    let inv_pairs = 2.0 / n_paths as f64;
    let mut std_errors = Vec::with_capacity(strikes.len());
    for (price, moments) in prices.iter_mut().zip(stats) {
        let (mean, se) = moments.finish().map_err(sample_error)?;
        *price *= inv_pairs;
        if !price.is_finite() {
            *price = df_r * mean;
        }
        let error = df_r * se;
        if !price.is_finite() || !error.is_finite() {
            return Err(numerical);
        }
        std_errors.push(error);
    }

    Ok(DoubleHestonAesStripResult {
        prices,
        std_errors,
        terminal_spot_mean: if spot_sum.is_finite() {
            spot_sum / n_paths as f64
        } else {
            spot_moments.sample_mean().map_err(sample_error)?
        },
        forward,
    })
}

/// Kalicanin Dimitrov et al. (`arXiv:2601.00815v1`) Double-Heston Almost-Exact Simulation
/// (`AES`) European option strip pricer.
#[allow(clippy::too_many_arguments)]
pub fn simulate_double_heston_aes(
    params: &DoubleHestonParams<f64>,
    spot: f64,
    strikes: &[f64],
    rate: f64,
    div: f64,
    expiry: f64,
    is_call: bool,
    n_steps: usize,
    n_paths: usize,
    seed: u64,
) -> DoubleHestonAesStripResult {
    try_simulate_double_heston_aes(
        params, spot, strikes, rate, div, expiry, is_call, n_steps, n_paths, seed,
    )
    .expect("invalid Double-Heston AES inputs; use try_simulate_double_heston_aes")
}
