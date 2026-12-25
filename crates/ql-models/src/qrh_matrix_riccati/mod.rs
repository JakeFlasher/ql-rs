//! Gatheral–Jusselin–Rosenbaum (2020) Markovian Lifted Quadratic Rough Heston (`QRH`)
//! Matrix-Riccati Engine.
//!
//! Solves the $n$-factor Markovian lifted quadratic volatility system in generic `<T: Real>`:
//! $$
//! \frac{dS_t}{S_t} = \sqrt{V_t}\,dW_t^S, \qquad V_t = a(Z_t - b)^2 + c, \qquad
//! Z_t = \sum_{i=1}^n c_i Z_t^{(i)},
//! $$
//! $$
//! dZ_t^{(i)} = \bigl[-\gamma_i Z_t^{(i)} + \lambda(\theta_0 - Z_t)\bigr]\,dt + \lambda\eta\,dW_t,
//! $$
//! realized via the exact affine-quadratic spot decomposition
//! $d\ln(S_t/F_t) = -\tfrac{1}{2} V_t\,dt + \sqrt{a}(Z_t - b)(\rho\,dW_t + \sqrt{1-\rho^2}\,dW_t^{\perp}) + \sqrt{c}\,dW_t^{(2)}$
//! (with $d\langle \ln S\rangle_t = V_t\,dt$ identically and genuine downward Zumbach leverage skew for $\rho < 0$).
//!
//! - **Exact Log-Spot Characteristic Function**: Stiff-stable Redheffer structure-preserving doubling
//!   of the coupled symmetric $n \times n$ matrix + $n$-vector + scalar Riccati ODE in complex `<T: Real>`,
//!   preserving $\varphi(-i; T) = 1$ to machine precision (`< 1e-12`) even for arbitrarily stiff lifts
//!   $\gamma_{\max} \gg 1$ and large Fourier frequencies.
//! - **Exact 8 Log-Return Cumulants & Certified COS SPX Strip**: Truncated degree-8 Taylor-ring
//!   (`T[w]/(w^9)`) Redheffer doubling supplies exact cumulants $[\kappa_1, \dots, \kappa_8]$ for
//!   [`try_certified_cos_price_strip`].
//! - **Exact Quadratic-Form VIX² Cumulants, Futures & Options**: Computes the exact Gaussian law
//!   $Y_T \sim \mathcal{N}(m_T, \Sigma_T)$ and quadratic form $\mathrm{VIX}_T^2 = \alpha + \beta^\top Y_T + Y_T^\top \Gamma Y_T$,
//!   exact real-Laplace VIX futures, and exact 1D-interval / Imhof–Fresnel VIX option strips with
//!   branch-cut-free $L D L^\top$ factorization (by Cauchy's interlacing theorem).

use crate::{
    CertifiedCosConfig, CertifiedCosDiagnostics, Complex, ComplexUnitLogCharFunc, ModelsError,
    try_certified_cos_price_strip,
};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::quadrature::gauss_legendre;
use ql_math::quadrature_ode::gauss_laguerre;
use ql_vol::{black76_price, implied_black_vol};

mod cumulants_and_vix;
mod sda_adjoint;
mod sda_primal;

use cumulants_and_vix::{
    exact_vix_call_imhof, exact_vix_future_laplace, exact_vix_put_1d, psd_cholesky_compact,
    solve_real_ou_semigroup, solve_riccati_cumulants_8, solve_riccati_cumulants_8_f64,
};
use sda_adjoint::{QrhAdjointGrads, solve_riccati_sda_complex_adjoint_into};
use sda_primal::{QrhPrimalParams, solve_riccati_sda_complex, solve_riccati_sda_complex_f64};

pub(super) const MAX_FACTORS: usize = 32;

/// Specification for the Markovian Lifted Quadratic Rough Heston Matrix-Riccati model.
#[derive(Clone, Debug, PartialEq)]
pub struct QrhMatrixRiccatiSpec<T: Real = f64> {
    /// Quadratic variance curvature $a \ge 0$ in $V_t = a(Z_t - b)^2 + c$.
    pub a: T,
    /// Quadratic shift $b$ in $V_t = a(Z_t - b)^2 + c$.
    pub b: T,
    /// Variance floor $c \ge 0$ in $V_t = a(Z_t - b)^2 + c$.
    pub c: T,
    /// Feedback mean-reversion rate $\lambda \ge 0$.
    pub lambda: T,
    /// Long-run factor target $\theta_0$.
    pub theta0: T,
    /// Factor volatility scale $\eta \ge 0$.
    pub eta: T,
    /// Spot-factor correlation $\rho \in [-1, 1]$ (default `-1.0` for pure 1-BM leverage skew).
    pub rho: T,
    /// Markovian lift weights $c_1, \dots, c_n$ in $Z_t = \sum_{i=1}^n c_i Z_t^{(i)}$.
    pub factor_weights: Vec<T>,
    /// Non-negative factor mean-reversion speeds $\gamma_1, \dots, \gamma_n \ge 0$.
    pub factor_mean_reversions: Vec<T>,
    /// Initial factor states $Z_0^{(1)}, \dots, Z_0^{(n)}$ (must match `factor_weights.len()`).
    pub initial_factors: Vec<T>,
}

impl<T: Real> Default for QrhMatrixRiccatiSpec<T> {
    fn default() -> Self {
        Self {
            a: T::from_f64(0.384),
            b: T::from_f64(0.095),
            c: T::from_f64(0.0025),
            lambda: T::from_f64(1.2),
            theta0: T::zero(),
            eta: T::from_f64(0.65),
            rho: T::from_f64(-1.0),
            factor_weights: vec![T::from_f64(0.55), T::from_f64(0.45)],
            factor_mean_reversions: vec![T::from_f64(0.5), T::from_f64(6.0)],
            initial_factors: vec![T::zero(), T::zero()],
        }
    }
}

impl<T: Real> QrhMatrixRiccatiSpec<T> {
    /// Constructs a canonical Abi Jaber–El Euch (2019) geometric Markovian lift of the rough
    /// fractional kernel $K(\tau) = \tau^{H - 1/2} / \Gamma(H + 1/2)$ with `n_factors >= 1` nodes.
    #[allow(clippy::too_many_arguments)]
    pub fn with_rough_lift(
        a: T,
        b: T,
        c: T,
        lambda: T,
        theta0: T,
        eta: T,
        rho: T,
        hurst: f64,
        n_factors: usize,
        r_ratio: f64,
    ) -> Result<Self, ModelsError> {
        TapeScope::rollback_on_err(|| {
            if !hurst.is_finite()
                || hurst <= 0.0
                || hurst >= 0.5
                || n_factors == 0
                || n_factors > MAX_FACTORS
                || !r_ratio.is_finite()
                || r_ratio <= 1.0
            {
                return Err(ModelsError::InvalidInput(
                    "invalid rough-kernel lift parameters",
                ));
            }
            let alpha = hurst + 0.5;
            let inv_gamma = 1.0 / (libm::tgamma(alpha) * libm::tgamma(1.0 - alpha));
            let n_half = (n_factors as f64) * 0.5;
            let mut weights = Vec::with_capacity(n_factors);
            let mut gammas = Vec::with_capacity(n_factors);
            let mut w_sum = 0.0_f64;
            for i in 0..n_factors {
                let x_lo = r_ratio.powf((i as f64) - n_half);
                let x_hi = r_ratio.powf((i as f64 + 1.0) - n_half);
                let c_i =
                    inv_gamma * (x_hi.powf(1.0 - alpha) - x_lo.powf(1.0 - alpha)) / (1.0 - alpha);
                let g_i = ((1.0 - alpha) / (2.0 - alpha))
                    * (x_hi.powf(2.0 - alpha) - x_lo.powf(2.0 - alpha))
                    / (x_hi.powf(1.0 - alpha) - x_lo.powf(1.0 - alpha));
                weights.push(c_i);
                gammas.push(g_i);
                w_sum += c_i;
            }
            if !w_sum.is_finite()
                || w_sum <= 0.0
                || weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
                || gammas.iter().any(|g| !g.is_finite() || *g <= 0.0)
            {
                return Err(ModelsError::InvalidInput(
                    "unrepresentable rough-kernel lift grid",
                ));
            }
            // Normalize weights to unit sum so lambda/eta retain clean economic units.
            let factor_weights = weights
                .into_iter()
                .map(|w| T::from_f64(w / w_sum))
                .collect();
            let factor_mean_reversions = gammas.into_iter().map(T::from_f64).collect();
            Ok(Self {
                a,
                b,
                c,
                lambda,
                theta0,
                eta,
                rho,
                factor_weights,
                factor_mean_reversions,
                initial_factors: vec![T::zero(); n_factors],
            })
        })
    }
}

/// Validated Markovian Lifted Quadratic Rough Heston Matrix-Riccati model.
#[derive(Clone, Debug, PartialEq)]
pub struct QrhMatrixRiccatiModel<T: Real = f64> {
    pub a: T,
    pub b: T,
    pub c: T,
    pub lambda: T,
    pub theta0: T,
    pub eta: T,
    pub rho: T,
    pub weights: Vec<T>,
    pub gammas: Vec<T>,
    pub initial_factors: Vec<T>,
}

/// SPX European option strip valuation report from [`try_price_qrh_matrix_riccati_spx`].
#[derive(Clone, Debug, PartialEq)]
pub struct QrhMatrixRiccatiSpxReport<T: Real = f64> {
    pub strikes: Vec<T>,
    pub option_prices: Vec<T>,
    pub implied_vols: Vec<T>,
    pub log_return_cumulants: [T; 8],
    pub martingale_error: T,
    pub cos_diagnostics: Option<CertifiedCosDiagnostics>,
}

/// VIX futures, VIX² cumulants, and European option strip report from [`try_price_qrh_matrix_riccati_vix`].
///
/// VIX futures, strikes, and prices are quoted in annualized decimal volatility units
/// ($\mathrm{VIX}_T = \sqrt{\mathrm{VIX}_T^2}$, e.g. `0.20` for 20 vol), consistent with
/// [`crate::try_price_heston_bates_vix_exact_chi2`].
#[derive(Clone, Debug, PartialEq)]
pub struct QrhMatrixRiccatiVixReport<T: Real = f64> {
    pub vix2_mean: T,
    pub vix2_variance: T,
    pub vix2_cumulants: [T; 4],
    pub vix_future: T,
    pub strikes: Vec<T>,
    pub call_prices: Vec<T>,
    pub put_prices: Vec<T>,
    pub implied_vols: Vec<T>,
}

impl<T: Real> QrhMatrixRiccatiModel<T> {
    /// Constructs and validates a [`QrhMatrixRiccatiModel`].
    pub fn try_new(spec: &QrhMatrixRiccatiSpec<T>) -> Result<Self, ModelsError> {
        TapeScope::rollback_on_err(|| {
            let n = spec.factor_weights.len();
            if n == 0
                || n > MAX_FACTORS
                || spec.factor_mean_reversions.len() != n
                || spec.initial_factors.len() != n
            {
                return Err(ModelsError::InvalidInput(
                    "QRH factor vectors must be non-empty, equal length, and <= 32",
                ));
            }
            if ![
                spec.a,
                spec.b,
                spec.c,
                spec.lambda,
                spec.theta0,
                spec.eta,
                spec.rho,
            ]
            .iter()
            .chain(&spec.factor_weights)
            .chain(&spec.factor_mean_reversions)
            .chain(&spec.initial_factors)
            .all(Real::all_lanes_finite)
            {
                return Err(ModelsError::InvalidInput("non-finite QRH model parameter"));
            }
            if spec.a.val() < 0.0
                || spec.c.val() < 0.0
                || spec.lambda.val() < 0.0
                || spec.eta.val() < 0.0
                || spec.rho.val().abs() > 1.0
                || spec.factor_mean_reversions.iter().any(|g| g.val() < 0.0)
            {
                return Err(ModelsError::InvalidInput(
                    "out-of-domain QRH model parameter (require a,c,lambda,eta,gamma >= 0 and |rho| <= 1)",
                ));
            }
            Ok(Self {
                a: spec.a,
                b: spec.b,
                c: spec.c,
                lambda: spec.lambda,
                theta0: spec.theta0,
                eta: spec.eta,
                rho: spec.rho,
                weights: spec.factor_weights.clone(),
                gammas: spec.factor_mean_reversions.clone(),
                initial_factors: spec.initial_factors.clone(),
            })
        })
    }

    #[inline]
    pub fn num_factors(&self) -> usize {
        self.weights.len()
    }

    /// Initial aggregate factor $Z_0 = \sum_i c_i Z_0^{(i)}$.
    pub fn initial_z(&self) -> T {
        self.weights
            .iter()
            .zip(&self.initial_factors)
            .fold(T::zero(), |acc, (&w, &z0)| acc + w * z0)
    }

    /// Initial instantaneous variance $V_0 = a(Z_0 - b)^2 + c$.
    pub fn initial_variance(&self) -> T {
        let dz = self.initial_z() - self.b;
        self.a * dz * dz + self.c
    }

    /// Evaluates the exact log-characteristic function $\ln \varphi(z; T) = \ln \mathbb{E}[e^{i z \ln(S_T / F_T)}]$
    /// by stiff-stable Redheffer structure-preserving doubling of the symmetric matrix + vector + scalar
    /// Riccati ODE in complex `<T: Real>`.
    pub fn try_ln_char_func(&self, z: Complex<T>, expiry: T) -> Result<Complex<T>, ModelsError> {
        TapeScope::rollback_on_err(|| {
            if !self.has_valid_parameters() {
                return Err(ModelsError::InvalidInput("invalid QRH model parameters"));
            }
            if !z.re.all_lanes_finite()
                || !z.im.all_lanes_finite()
                || !expiry.all_lanes_finite()
                || expiry.val() < 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "non-finite frequency or negative expiry in QRH characteristic function",
                ));
            }
            if expiry.val() == 0.0 {
                return Ok(Complex::zero());
            }
            // u_cf = i * z, q(z) = (u_cf^2 - u_cf) / 2 = -(z^2 + i*z) / 2.
            let u_cf = Complex::new(-z.im, z.re);
            let q = (u_cf * u_cf - u_cf) * T::from_f64(0.5);

            // Exact Black-Scholes collapse when a == 0 (passive).
            if self.a.val() == 0.0 && !self.a.has_nonzero_derivative_lanes() {
                let out = q * (self.c * expiry);
                return checked_complex(out);
            }
            // Exact martingale & normalization identities at q(z) == 0 (z = 0 or z = -i).
            if q.re.val() == 0.0
                && q.im.val() == 0.0
                && !q.re.has_nonzero_derivative_lanes()
                && !q.im.has_nonzero_derivative_lanes()
            {
                return Ok(Complex::zero());
            }

            let out = solve_riccati_sda_complex(self, u_cf, q, expiry)?;
            checked_complex(out)
        })
    }

    /// Evaluates the exact Gaussian law $(m_T, \Sigma_T)$ of the lifted factor vector
    /// $Y_T = (Z_T^{(1)}, \dots, Z_T^{(n)})^\top$ at `expiry >= 0`.
    pub fn factor_gaussian_moments(&self, expiry: T) -> Result<(Vec<T>, Vec<T>), ModelsError> {
        TapeScope::rollback_on_err(|| {
            if !self.has_valid_parameters() {
                return Err(ModelsError::InvalidInput("invalid QRH model parameters"));
            }
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(ModelsError::InvalidInput(
                    "expiry must be finite and non-negative",
                ));
            }
            let n = self.num_factors();
            if expiry.val() == 0.0 {
                return Ok((self.initial_factors.clone(), vec![T::zero(); n * n]));
            }
            let (e_mat, d_vec, cov) = solve_real_ou_semigroup(self, expiry);
            let mut mean = d_vec;
            for i in 0..n {
                let mut acc = T::zero();
                for j in 0..n {
                    acc += e_mat[i * n + j] * self.initial_factors[j];
                }
                mean[i] += acc;
            }
            if !mean.iter().chain(&cov).all(Real::all_lanes_finite) {
                return Err(ModelsError::InvalidInput(
                    "non-finite QRH Gaussian factor moments",
                ));
            }
            Ok((mean, cov))
        })
    }

    /// Computes the exact VIX² quadratic-form representation
    /// $\mathrm{VIX}_T^2 = \alpha + \beta^\top Y_T + Y_T^\top \Gamma Y_T$ over `[T, T + vix_window]`,
    /// returning `(alpha, beta, gamma_row_major)`.
    pub fn vix2_quadratic_coefficients(
        &self,
        vix_window: f64,
    ) -> Result<(T, Vec<T>, Vec<T>), ModelsError> {
        TapeScope::rollback_on_err(|| {
            if !self.has_valid_parameters() {
                return Err(ModelsError::InvalidInput("invalid QRH model parameters"));
            }
            if !vix_window.is_finite() || vix_window <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "vix_window must be finite and strictly positive",
                ));
            }
            let n = self.num_factors();
            let rule = gauss_legendre(16);
            let mut alpha = self.c;
            let mut beta = vec![T::zero(); n];
            let mut gamma = vec![T::zero(); n * n];

            for (&xn, &wn) in rule.nodes().iter().zip(rule.weights().iter()) {
                let tau = 0.5 * vix_window * (xn + 1.0);
                let weight = 0.5 * wn;
                let (e_mat, d_vec, cov) = solve_real_ou_semigroup(self, T::from_f64(tau));

                // v(tau) = E(tau)^T * w
                let mut v_tau = vec![T::zero(); n];
                for j in 0..n {
                    let mut acc = T::zero();
                    for i in 0..n {
                        acc += e_mat[i * n + j] * self.weights[i];
                    }
                    v_tau[j] = acc;
                }
                // delta(tau) = w^T * d(tau) - b
                let mut delta_tau = -self.b;
                for i in 0..n {
                    delta_tau += self.weights[i] * d_vec[i];
                }
                // w^T * Sigma(tau) * w
                let mut var_z_tau = T::zero();
                for i in 0..n {
                    let wi = self.weights[i];
                    for j in 0..n {
                        var_z_tau += wi * cov[i * n + j] * self.weights[j];
                    }
                }

                let aw = self.a * weight;
                alpha += aw * (delta_tau * delta_tau + var_z_tau);
                for i in 0..n {
                    beta[i] += aw * delta_tau * v_tau[i] * 2.0;
                    for j in 0..n {
                        gamma[i * n + j] += aw * v_tau[i] * v_tau[j];
                    }
                }
            }
            // Enforce exact symmetry on Gamma.
            for i in 0..n {
                for j in (i + 1)..n {
                    let avg = (gamma[i * n + j] + gamma[j * n + i]) * 0.5;
                    gamma[i * n + j] = avg;
                    gamma[j * n + i] = avg;
                }
            }
            if !alpha.all_lanes_finite() || !beta.iter().chain(&gamma).all(Real::all_lanes_finite) {
                return Err(ModelsError::InvalidInput(
                    "non-finite QRH VIX² quadratic-form coefficients",
                ));
            }
            Ok((alpha, beta, gamma))
        })
    }
}

#[inline]
fn checked_complex<T: Real>(c: Complex<T>) -> Result<Complex<T>, ModelsError> {
    if c.re.all_lanes_finite() && c.im.all_lanes_finite() {
        Ok(c)
    } else {
        Err(ModelsError::InvalidInput(
            "non-finite complex value in QRH Matrix-Riccati solver",
        ))
    }
}

impl<T: Real> ComplexUnitLogCharFunc<T> for QrhMatrixRiccatiModel<T> {
    fn has_valid_parameters(&self) -> bool {
        let n = self.weights.len();
        n > 0
            && n <= MAX_FACTORS
            && self.gammas.len() == n
            && self.initial_factors.len() == n
            && [
                self.a,
                self.b,
                self.c,
                self.lambda,
                self.theta0,
                self.eta,
                self.rho,
            ]
            .iter()
            .chain(&self.weights)
            .chain(&self.gammas)
            .chain(&self.initial_factors)
            .all(Real::all_lanes_finite)
            && self.a.val() >= 0.0
            && self.c.val() >= 0.0
            && self.lambda.val() >= 0.0
            && self.eta.val() >= 0.0
            && self.rho.val().abs() <= 1.0
            && self.gammas.iter().all(|g| g.val() >= 0.0)
    }

    fn gaussian_total_variance(&self, expiry: T) -> Option<T> {
        if self.has_valid_parameters()
            && self.a.val() == 0.0
            && !self.a.has_nonzero_derivative_lanes()
        {
            Some(self.c * expiry)
        } else {
            None
        }
    }

    fn ln_char_func_unit_forward(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        self.try_ln_char_func(z, expiry)
            .unwrap_or_else(|_| Complex::from_f64(f64::NAN, f64::NAN))
    }

    fn primal_ln_char_func_unit_forward(&self, z: Complex<f64>, expiry: f64) -> Complex<f64> {
        if !self.has_valid_parameters()
            || !z.re.is_finite()
            || !z.im.is_finite()
            || !expiry.is_finite()
            || expiry < 0.0
        {
            return Complex::new(f64::NAN, f64::NAN);
        }
        if expiry == 0.0 {
            return Complex::zero();
        }
        let u_cf = Complex::new(-z.im, z.re);
        let q = (u_cf * u_cf - u_cf) * 0.5;
        if self.a.val() == 0.0 {
            let out = q * (self.c.val() * expiry);
            return if out.re.is_finite() && out.im.is_finite() {
                out
            } else {
                Complex::new(f64::NAN, f64::NAN)
            };
        }
        if q.re == 0.0 && q.im == 0.0 {
            return Complex::zero();
        }
        let primal = QrhPrimalParams::from_model(self);
        match solve_riccati_sda_complex_f64(&primal, u_cf, q, expiry) {
            Ok(ric) => {
                let out = q * (primal.c * expiry) + ric;
                if out.re.is_finite() && out.im.is_finite() {
                    out
                } else {
                    Complex::new(f64::NAN, f64::NAN)
                }
            }
            Err(_) => Complex::new(f64::NAN, f64::NAN),
        }
    }

    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8] {
        if !self.has_valid_parameters() {
            return [T::from_f64(f64::NAN); 8];
        }
        if expiry.val() <= 0.0 {
            return [T::zero(); 8];
        }
        if self.a.val() == 0.0 && !self.a.has_nonzero_derivative_lanes() {
            let v = self.c * expiry;
            let mut k = [T::zero(); 8];
            k[0] = -v * 0.5;
            k[1] = v;
            return k;
        }
        solve_riccati_cumulants_8(self, expiry)
    }

    fn primal_log_return_cumulants_8(&self, expiry: f64) -> [f64; 8] {
        if !self.has_valid_parameters() {
            return [f64::NAN; 8];
        }
        if expiry <= 0.0 {
            return [0.0; 8];
        }
        if self.a.val() == 0.0 {
            let v = self.c.val() * expiry;
            let mut k = [0.0; 8];
            k[0] = -0.5 * v;
            k[1] = v;
            return k;
        }
        let primal = QrhPrimalParams::from_model(self);
        solve_riccati_cumulants_8_f64(&primal, expiry)
    }

    fn fill_certified_cos_a_coeffs(
        &self,
        expiry: T,
        d_eta: f64,
        a_0: f64,
        n_terms: usize,
        out: &mut Vec<T>,
    ) {
        if n_terms == 0 {
            return;
        }
        if !self.has_valid_parameters() {
            out.extend(std::iter::repeat_n(T::from_f64(f64::NAN), n_terms));
            return;
        }
        let expiry_0 = expiry.val();
        if T::needs_second_order()
            || !expiry.all_lanes_finite()
            || expiry_0 <= 0.0
            || self.a.val() == 0.0
        {
            crate::contour_and_certified_cos::fill_certified_cos_a_coeffs_generic(
                self, expiry, d_eta, a_0, n_terms, out,
            );
            return;
        }

        let primal = QrhPrimalParams::from_model(self);
        let act_a = self.a.has_nonzero_derivative_lanes();
        let act_b = self.b.has_nonzero_derivative_lanes();
        let act_c = self.c.has_nonzero_derivative_lanes();
        let act_lambda = self.lambda.has_nonzero_derivative_lanes();
        let act_theta0 = self.theta0.has_nonzero_derivative_lanes();
        let act_eta = self.eta.has_nonzero_derivative_lanes();
        let act_rho = self.rho.has_nonzero_derivative_lanes();
        let act_exp = expiry.has_nonzero_derivative_lanes();
        let act_factors = self.weights.iter().any(Real::has_nonzero_derivative_lanes)
            || self.gammas.iter().any(Real::has_nonzero_derivative_lanes)
            || self
                .initial_factors
                .iter()
                .any(Real::has_nonzero_derivative_lanes);
        let any_active = act_a
            || act_b
            || act_c
            || act_lambda
            || act_theta0
            || act_eta
            || act_rho
            || act_exp
            || act_factors;

        let d_phase = -d_eta * a_0;
        let (step_s, step_c) = d_phase.sin_cos();
        out.push(T::one());
        let mut ph_c = 1.0_f64;
        let mut ph_s = 0.0_f64;

        if !any_active {
            let c_t = primal.c * expiry_0;
            for k_idx in 1..n_terms {
                crate::contour_and_certified_cos::step_phasor_32(
                    k_idx, d_phase, step_c, step_s, &mut ph_c, &mut ph_s,
                );
                let eta_k = k_idx as f64 * d_eta;
                let u_cf = Complex::new(0.0, eta_k);
                let q = Complex::new(-0.5 * eta_k * eta_k, -0.5 * eta_k);
                match solve_riccati_sda_complex_f64(&primal, u_cf, q, expiry_0) {
                    Ok(ric) => {
                        let ln_phi = q * c_t + ric;
                        if ln_phi.re.is_finite() && ln_phi.im.is_finite() {
                            let r = ln_phi.re.exp();
                            let (si, ci) = ln_phi.im.sin_cos();
                            out.push(T::from_f64(r * (ci * ph_c - si * ph_s)));
                        } else {
                            out.push(T::from_f64(f64::NAN));
                        }
                    }
                    Err(_) => out.push(T::from_f64(f64::NAN)),
                }
            }
            return;
        }

        // Hoist active parameter slots once across all n_terms frequencies.
        // Tag encoding: 0..=7 for (a, b, c, lambda, theta0, eta, rho, expiry);
        // 8 + i for weights[i], 8 + MAX_FACTORS + i for gammas[i], 8 + 2*MAX_FACTORS + i for y0[i].
        let mut active_inputs = Vec::with_capacity(8 + if act_factors { 3 * primal.n } else { 0 });
        let mut active_tags = Vec::with_capacity(8 + if act_factors { 3 * primal.n } else { 0 });
        if act_a {
            active_inputs.push(self.a);
            active_tags.push(0u16);
        }
        if act_b {
            active_inputs.push(self.b);
            active_tags.push(1u16);
        }
        if act_c {
            active_inputs.push(self.c);
            active_tags.push(2u16);
        }
        if act_lambda {
            active_inputs.push(self.lambda);
            active_tags.push(3u16);
        }
        if act_theta0 {
            active_inputs.push(self.theta0);
            active_tags.push(4u16);
        }
        if act_eta {
            active_inputs.push(self.eta);
            active_tags.push(5u16);
        }
        if act_rho {
            active_inputs.push(self.rho);
            active_tags.push(6u16);
        }
        if act_exp {
            active_inputs.push(expiry);
            active_tags.push(7u16);
        }
        if act_factors {
            for i in 0..primal.n {
                if self.weights[i].has_nonzero_derivative_lanes() {
                    active_inputs.push(self.weights[i]);
                    active_tags.push((8 + i) as u16);
                }
                if self.gammas[i].has_nonzero_derivative_lanes() {
                    active_inputs.push(self.gammas[i]);
                    active_tags.push((8 + MAX_FACTORS + i) as u16);
                }
                if self.initial_factors[i].has_nonzero_derivative_lanes() {
                    active_inputs.push(self.initial_factors[i]);
                    active_tags.push((8 + 2 * MAX_FACTORS + i) as u16);
                }
            }
        }

        let mut grads_out = QrhAdjointGrads::zeroed();
        let mut real_grads = vec![0.0_f64; active_inputs.len()];
        let c_t = primal.c * expiry_0;

        for k_idx in 1..n_terms {
            crate::contour_and_certified_cos::step_phasor_32(
                k_idx, d_phase, step_c, step_s, &mut ph_c, &mut ph_s,
            );
            let eta_k = k_idx as f64 * d_eta;
            let u_cf = Complex::new(0.0, eta_k);
            let q = Complex::new(-0.5 * eta_k * eta_k, -0.5 * eta_k);
            if solve_riccati_sda_complex_adjoint_into(
                &primal,
                u_cf,
                q,
                expiry_0,
                act_exp,
                act_factors,
                &mut grads_out,
            )
            .is_err()
            {
                out.push(T::from_f64(f64::NAN));
                continue;
            }
            let ln_phi = q * c_t + grads_out.val;
            if !ln_phi.re.is_finite() || !ln_phi.im.is_finite() {
                out.push(T::from_f64(f64::NAN));
                continue;
            }
            let r = ln_phi.re.exp();
            if r == 0.0 {
                out.push(T::zero());
                continue;
            }
            let (si, ci) = ln_phi.im.sin_cos();
            let rot_re = r * (ci * ph_c - si * ph_s);
            let rot_im = r * (si * ph_c + ci * ph_s);
            if !rot_re.is_finite() || !rot_im.is_finite() {
                out.push(T::from_f64(f64::NAN));
                continue;
            }
            let mut all_finite = true;
            for (slot, &tag) in real_grads.iter_mut().zip(&active_tags) {
                let g = match tag {
                    0 => grads_out.bar_a,
                    1 => grads_out.bar_b,
                    2 => q * expiry_0,
                    3 => grads_out.bar_lambda,
                    4 => grads_out.bar_theta0,
                    5 => grads_out.bar_eta,
                    6 => grads_out.bar_rho,
                    7 => grads_out.bar_expiry + q * primal.c,
                    t if (t as usize) < 8 + MAX_FACTORS => grads_out.bar_weights[(t as usize) - 8],
                    t if (t as usize) < 8 + 2 * MAX_FACTORS => {
                        grads_out.bar_gammas[(t as usize) - 8 - MAX_FACTORS]
                    }
                    t => grads_out.bar_y0[(t as usize) - 8 - 2 * MAX_FACTORS],
                };
                let val_g = rot_re * g.re - rot_im * g.im;
                if !val_g.is_finite() {
                    all_finite = false;
                    break;
                }
                *slot = val_g;
            }
            if !all_finite {
                out.push(T::from_f64(f64::NAN));
                continue;
            }
            let a_k = T::lift_jet2_fn(
                &active_inputs,
                rot_re,
                |i| ScaledJetCoeff::from_f64(real_grads[i]),
                |_, _| ScaledJetCoeff::ZERO,
            );
            out.push(a_k);
        }
    }
}

// ============================================================================
// 4. Public SPX & VIX Pricing Entry Points
// ============================================================================

/// Prices a strip of European SPX options under the Markovian Lifted Quadratic Rough Heston
/// Matrix-Riccati model via certified COS Fourier pricing ([`try_certified_cos_price_strip`]).
#[allow(clippy::too_many_arguments)]
pub fn try_price_qrh_matrix_riccati_spx<T: Real>(
    spec: &QrhMatrixRiccatiSpec<T>,
    spot: T,
    strikes: &[T],
    rate: T,
    dividend_yield: T,
    expiry: T,
    is_call: bool,
    cos_config: Option<&CertifiedCosConfig>,
) -> Result<QrhMatrixRiccatiSpxReport<T>, ModelsError> {
    TapeScope::rollback_on_err(|| {
        let model = QrhMatrixRiccatiModel::try_new(spec)?;
        if ![spot, rate, dividend_yield, expiry]
            .iter()
            .all(Real::all_lanes_finite)
            || spot.val() <= 0.0
            || expiry.val() < 0.0
            || strikes.is_empty()
            || strikes
                .iter()
                .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
        {
            return Err(ModelsError::InvalidInput(
                "invalid SPX market inputs for QRH Matrix-Riccati pricer",
            ));
        }

        let log_return_cumulants = model.log_return_cumulants_8(expiry);
        let martingale = model.try_ln_char_func(Complex::from_f64(0.0, -1.0), expiry)?;
        let martingale_error = (martingale.exp() - Complex::one()).abs();

        if expiry.val() == 0.0 {
            let iv0 = model.initial_variance().max_val(T::zero()).sqrt();
            let option_prices: Vec<T> = strikes
                .iter()
                .map(|&k| {
                    if is_call {
                        (spot - k).max_val(T::zero())
                    } else {
                        (k - spot).max_val(T::zero())
                    }
                })
                .collect();
            let implied_vols = vec![iv0; strikes.len()];
            return Ok(QrhMatrixRiccatiSpxReport {
                strikes: strikes.to_vec(),
                option_prices,
                implied_vols,
                log_return_cumulants,
                martingale_error,
                cos_diagnostics: None,
            });
        }

        let fwd = spot * ((rate - dividend_yield) * expiry).exp();
        let df = (-rate * expiry).exp();
        if !fwd.all_lanes_finite() || fwd.val() <= 0.0 || !df.all_lanes_finite() || df.val() <= 0.0
        {
            return Err(ModelsError::InvalidInput(
                "unrepresentable SPX forward or discount factor",
            ));
        }

        let (option_prices, cos_diagnostics) =
            if model.a.val() == 0.0 && !model.a.has_nonzero_derivative_lanes() {
                let vol = model.c.sqrt();
                let prices: Vec<T> = strikes
                    .iter()
                    .map(|&k| black76_price(fwd, k, vol, expiry, df, is_call))
                    .collect();
                (prices, None)
            } else {
                let default_cfg = CertifiedCosConfig {
                    eps_trunc: 1e-8,
                    eps_series: 1e-8,
                    moment_order: 8,
                    smoothness_order_s: 8,
                    max_terms: 4096,
                };
                let cfg = cos_config.unwrap_or(&default_cfg);
                let (prices, diag) = try_certified_cos_price_strip(
                    &model,
                    spot,
                    strikes,
                    rate,
                    dividend_yield,
                    expiry,
                    is_call,
                    cfg,
                )?;
                (prices, Some(diag))
            };

        let mut implied_vols = Vec::with_capacity(strikes.len());
        for (&k, &p) in strikes.iter().zip(&option_prices) {
            if !p.all_lanes_finite() {
                return Err(ModelsError::InvalidInput("non-finite QRH SPX option price"));
            }
            let undisc = p / df;
            let iv = implied_black_vol(fwd, k, expiry, undisc, is_call)
                .unwrap_or_else(|_| (log_return_cumulants[1] / expiry).max_val(T::zero()).sqrt());
            if !iv.all_lanes_finite() {
                return Err(ModelsError::InvalidInput(
                    "non-finite QRH SPX implied volatility",
                ));
            }
            implied_vols.push(iv);
        }

        if !martingale_error.all_lanes_finite()
            || !log_return_cumulants.iter().all(Real::all_lanes_finite)
        {
            return Err(ModelsError::InvalidInput(
                "non-finite QRH SPX cumulants or martingale error",
            ));
        }

        Ok(QrhMatrixRiccatiSpxReport {
            strikes: strikes.to_vec(),
            option_prices,
            implied_vols,
            log_return_cumulants,
            martingale_error,
            cos_diagnostics,
        })
    })
}

/// Prices VIX futures and a strip of European VIX calls/puts under the Markovian Lifted Quadratic
/// Rough Heston Matrix-Riccati model via exact quadratic-form cumulants, exact real-Laplace futures,
/// and exact 1D-interval / Imhof–Fresnel option valuation.
pub fn try_price_qrh_matrix_riccati_vix<T: Real>(
    spec: &QrhMatrixRiccatiSpec<T>,
    expiry: T,
    vix_window: f64,
    strikes: &[T],
    discount_factor: T,
) -> Result<QrhMatrixRiccatiVixReport<T>, ModelsError> {
    TapeScope::rollback_on_err(|| {
        let model = QrhMatrixRiccatiModel::try_new(spec)?;
        if !expiry.all_lanes_finite()
            || expiry.val() < 0.0
            || !vix_window.is_finite()
            || vix_window <= 0.0
            || !discount_factor.all_lanes_finite()
            || discount_factor.val() < 0.0
            || strikes.is_empty()
            || strikes
                .iter()
                .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
        {
            return Err(ModelsError::InvalidInput(
                "invalid VIX market inputs for QRH Matrix-Riccati pricer",
            ));
        }

        let n = model.num_factors();
        let (alpha_vix, beta_vix, gamma_vix) = model.vix2_quadratic_coefficients(vix_window)?;
        let (mean_y, cov_y) = model.factor_gaussian_moments(expiry)?;

        // Center quadratic form around Y_T = m_T + tilde_Y:
        // W = q0 + g^T tilde_Y + tilde_Y^T Gamma tilde_Y.
        let mut q0 = alpha_vix;
        let mut g = beta_vix.clone();
        for i in 0..n {
            q0 += beta_vix[i] * mean_y[i];
            let mut gm_i = T::zero();
            for j in 0..n {
                gm_i += gamma_vix[i * n + j] * mean_y[j];
            }
            q0 += mean_y[i] * gm_i;
            g[i] += gm_i * 2.0;
        }

        // Compact pivoted Cholesky Sigma_T = L * L^T (n x r) => W = q0 + ell^T xi + xi^T Q xi.
        let (l_mat, r) = psd_cholesky_compact(&cov_y, n);
        let mut ell = vec![T::zero(); r];
        let mut q_mat = vec![T::zero(); r * r];
        if r > 0 {
            for a in 0..r {
                let mut s = T::zero();
                for i in 0..n {
                    s += l_mat[i * r + a] * g[i];
                }
                ell[a] = s;
            }
            // temp = Gamma * L (n x r), Q = L^T * temp (r x r).
            let mut gl = vec![T::zero(); n * r];
            for i in 0..n {
                for a in 0..r {
                    let mut s = T::zero();
                    for j in 0..n {
                        s += gamma_vix[i * n + j] * l_mat[j * r + a];
                    }
                    gl[i * r + a] = s;
                }
            }
            for a in 0..r {
                for b in a..r {
                    let mut s = T::zero();
                    for i in 0..n {
                        s += l_mat[i * r + a] * gl[i * r + b];
                    }
                    q_mat[a * r + b] = s;
                    q_mat[b * r + a] = s;
                }
            }
        }

        // Exact cumulants of W = q0 + ell^T xi + xi^T Q xi:
        // kappa_1 = q0 + tr(Q),
        // kappa_2 = 2 tr(Q^2) + ||ell||^2,
        // kappa_3 = 8 tr(Q^3) + 6 ell^T Q ell,
        // kappa_4 = 48 tr(Q^4) + 48 ell^T Q^2 ell.
        let mut tr_q1 = T::zero();
        let mut tr_q2 = T::zero();
        let mut tr_q3 = T::zero();
        let mut tr_q4 = T::zero();
        let mut ell_norm2 = T::zero();
        let mut ell_q_ell = T::zero();
        let mut ell_q2_ell = T::zero();
        if r > 0 {
            let mut q2 = vec![T::zero(); r * r];
            for i in 0..r {
                tr_q1 += q_mat[i * r + i];
                ell_norm2 += ell[i] * ell[i];
                for j in 0..r {
                    let mut s = T::zero();
                    for k in 0..r {
                        s += q_mat[i * r + k] * q_mat[k * r + j];
                    }
                    q2[i * r + j] = s;
                }
            }
            for i in 0..r {
                tr_q2 += q2[i * r + i];
                let mut qe_i = T::zero();
                for j in 0..r {
                    tr_q3 += q2[i * r + j] * q_mat[j * r + i];
                    tr_q4 += q2[i * r + j] * q2[j * r + i];
                    qe_i += q_mat[i * r + j] * ell[j];
                }
                ell_q_ell += ell[i] * qe_i;
                ell_q2_ell += qe_i * qe_i;
            }
        }
        let vix2_mean = q0 + tr_q1;
        let vix2_variance = tr_q2 * 2.0 + ell_norm2;
        let vix2_k3 = tr_q3 * 8.0 + ell_q_ell * 6.0;
        let vix2_k4 = tr_q4 * 48.0 + ell_q2_ell * 48.0;
        let vix2_cumulants = [vix2_mean, vix2_variance, vix2_k3, vix2_k4];

        let is_deterministic = r == 0
            || expiry.val() == 0.0
            || (model.a.val() == 0.0 && !model.a.has_nonzero_derivative_lanes())
            || (vix2_variance.val() <= 1e-28 && !vix2_variance.has_nonzero_derivative_lanes());

        let vix_future = if is_deterministic {
            vix2_mean.max_val(T::zero()).sqrt()
        } else {
            exact_vix_future_laplace(q0, &ell, &q_mat, r, vix2_mean)
        };

        let lag = gauss_laguerre(16, 0.0)?;
        let mut call_prices = Vec::with_capacity(strikes.len());
        let mut put_prices = Vec::with_capacity(strikes.len());
        let mut implied_vols = Vec::with_capacity(strikes.len());

        for &strike in strikes {
            let (call_u, put_u) = if is_deterministic {
                (
                    (vix_future - strike).max_val(T::zero()),
                    (strike - vix_future).max_val(T::zero()),
                )
            } else if r == 1 {
                let p_u = exact_vix_put_1d(q0, ell[0], q_mat[0], strike);
                let c_u = (p_u + vix_future - strike).max_val(T::zero());
                (c_u, p_u)
            } else {
                let c_u = exact_vix_call_imhof(
                    q0,
                    &ell,
                    &q_mat,
                    r,
                    strike,
                    vix_future,
                    model.c,
                    lag.nodes(),
                    lag.weights(),
                );
                let p_u = (c_u - (vix_future - strike)).max_val(T::zero());
                (c_u, p_u)
            };

            let iv = if is_deterministic || expiry.val() == 0.0 {
                T::zero()
            } else {
                // Invert from the OTM side for maximum numerical precision.
                let use_call = strike.val() >= vix_future.val();
                let otm_price = if use_call { call_u } else { put_u };
                implied_black_vol(vix_future, strike, expiry, otm_price, use_call)
                    .unwrap_or_else(|_| T::zero())
            };

            let call_p = call_u * discount_factor;
            let put_p = put_u * discount_factor;
            if ![call_p, put_p, iv].iter().all(Real::all_lanes_finite) {
                return Err(ModelsError::InvalidInput(
                    "non-finite QRH VIX option price or implied vol",
                ));
            }
            call_prices.push(call_p);
            put_prices.push(put_p);
            implied_vols.push(iv);
        }

        if !vix_future.all_lanes_finite() || !vix2_cumulants.iter().all(Real::all_lanes_finite) {
            return Err(ModelsError::InvalidInput(
                "non-finite QRH VIX future or cumulants",
            ));
        }

        Ok(QrhMatrixRiccatiVixReport {
            vix2_mean,
            vix2_variance,
            vix2_cumulants,
            vix_future,
            strikes: strikes.to_vec(),
            call_prices,
            put_prices,
            implied_vols,
        })
    })
}
