//! Genuine Gatheral–Jusselin–Rosenbaum (2020) Markovian Lifted Quadratic Rough Heston (`QRH`)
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
use ql_ad::{Real, TapeScope};
use ql_math::quadrature::gauss_legendre;
use ql_math::quadrature_ode::gauss_laguerre;
use ql_vol::{black76_price, implied_black_vol};
use std::f64::consts::{FRAC_1_PI, FRAC_PI_2, FRAC_PI_4, PI, SQRT_2};

const MAX_FACTORS: usize = 32;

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
        if self.a.val() == 0.0 && !self.a.has_nonzero_derivative_lanes() {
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
        let m0 = QrhMatrixRiccatiModel {
            a: self.a.val(),
            b: self.b.val(),
            c: self.c.val(),
            lambda: self.lambda.val(),
            theta0: self.theta0.val(),
            eta: self.eta.val(),
            rho: self.rho.val(),
            weights: self.weights.iter().map(|x| x.val()).collect(),
            gammas: self.gammas.iter().map(|x| x.val()).collect(),
            initial_factors: self.initial_factors.iter().map(|x| x.val()).collect(),
        };
        m0.ln_char_func_unit_forward(z, expiry)
    }

    fn log_return_cumulants_8(&self, expiry: T) -> [T; 8] {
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
}

// ============================================================================
// 1. Complex Matrix Primitives & Stiff-Stable Redheffer Doubling (SDA)
// ============================================================================

/// Solves `A * X = B` and computes `det(A)` via complex LU with partial pivoting (primal pivots).
fn complex_lu_invert_and_det<T: Real>(
    a_in: &[Complex<T>],
    n: usize,
) -> Result<(Vec<Complex<T>>, Complex<T>), ModelsError> {
    let mut lu = a_in.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut sign = 1.0_f64;

    for k in 0..n {
        let mut piv_row = k;
        let mut max_norm = lu[k * n + k].norm_sqr().val();
        for i in (k + 1)..n {
            let v = lu[i * n + k].norm_sqr().val();
            if v > max_norm {
                max_norm = v;
                piv_row = i;
            }
        }
        if !max_norm.is_finite() || max_norm <= 1e-300 {
            return Err(ModelsError::InvalidInput(
                "singular matrix in QRH complex Riccati doubling",
            ));
        }
        if piv_row != k {
            perm.swap(k, piv_row);
            sign = -sign;
            for j in 0..n {
                lu.swap(k * n + j, piv_row * n + j);
            }
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / diag;
            lu[i * n + k] = factor;
            for j in (k + 1)..n {
                let u_kj = lu[k * n + j];
                lu[i * n + j] = lu[i * n + j] - factor * u_kj;
            }
        }
    }

    let mut det = Complex::from_f64(sign, 0.0);
    for k in 0..n {
        det = det * lu[k * n + k];
    }

    // Solve for all columns of A^{-1}.
    let mut inv = vec![Complex::zero(); n * n];
    let mut y = vec![Complex::zero(); n];
    for col in 0..n {
        for i in 0..n {
            let mut sum = if perm[i] == col {
                Complex::one()
            } else {
                Complex::zero()
            };
            for j in 0..i {
                sum = sum - lu[i * n + j] * y[j];
            }
            y[i] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum = sum - lu[i * n + j] * inv[j * n + col];
            }
            inv[i * n + col] = sum / lu[i * n + i];
        }
    }

    Ok((inv, det))
}

fn complex_det<T: Real>(a_in: &[Complex<T>], n: usize) -> Result<Complex<T>, ModelsError> {
    let mut lu = a_in.to_vec();
    let mut sign = 1.0_f64;
    for k in 0..n {
        let mut piv_row = k;
        let mut max_norm = lu[k * n + k].norm_sqr().val();
        for i in (k + 1)..n {
            let v = lu[i * n + k].norm_sqr().val();
            if v > max_norm {
                max_norm = v;
                piv_row = i;
            }
        }
        if !max_norm.is_finite() || max_norm <= 1e-300 {
            return Err(ModelsError::InvalidInput(
                "singular matrix in QRH complex determinant",
            ));
        }
        if piv_row != k {
            sign = -sign;
            for j in 0..n {
                lu.swap(k * n + j, piv_row * n + j);
            }
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / diag;
            for j in (k + 1)..n {
                let u_kj = lu[k * n + j];
                lu[i * n + j] = lu[i * n + j] - factor * u_kj;
            }
        }
    }
    let mut det = Complex::from_f64(sign, 0.0);
    for k in 0..n {
        det = det * lu[k * n + k];
    }
    Ok(det)
}

/// Branch-cut-free exact $\ln \det(I_n - B)$ via telescoping continuation along $s \in [0, 1]$
/// so every incremental determinant ratio stays strictly inside the right half-plane.
fn unwrapped_ln_det_i_minus_b<T: Real>(
    b_mat: &[Complex<T>],
    n: usize,
    det_full: Complex<T>,
) -> Result<Complex<T>, ModelsError> {
    // Fast path when B has small norm or det(I - B) is already safely in the right half-plane
    // with small Frobenius norm.
    let mut frob2 = 0.0_f64;
    for v in b_mat {
        frob2 += v.norm_sqr().val();
    }
    if frob2 < 0.25 && det_full.re.val() > 0.25 {
        return Ok(det_full.ln());
    }

    // Choose primal continuation steps m (power of 2) so every step ratio has Re > 0 and |arg| < pi/3.
    let b_primal: Vec<Complex<f64>> = b_mat
        .iter()
        .map(|v| Complex::new(v.re.val(), v.im.val()))
        .collect();
    let mut m = 1usize;
    while m <= 64 {
        let mut ok = true;
        let mut prev_det = Complex::new(1.0, 0.0);
        for j in 1..=m {
            let s = (j as f64) / (m as f64);
            let mut a_j = vec![Complex::new(0.0, 0.0); n * n];
            for r in 0..n {
                for c in 0..n {
                    let diag = if r == c { 1.0 } else { 0.0 };
                    a_j[r * n + c] = Complex::new(
                        diag - s * b_primal[r * n + c].re,
                        -s * b_primal[r * n + c].im,
                    );
                }
            }
            let Ok(d_j) = complex_det(&a_j, n) else {
                ok = false;
                break;
            };
            let ratio = d_j / prev_det;
            if !ratio.re.is_finite()
                || !ratio.im.is_finite()
                || ratio.re <= 0.0
                || ratio.im.abs() > 1.2 * ratio.re
            {
                ok = false;
                break;
            }
            prev_det = d_j;
        }
        if ok {
            break;
        }
        m *= 2;
    }

    if m > 64 {
        return Err(ModelsError::InvalidInput(
            "Riccati determinant crossed branch cut or exploded in QRH doubling",
        ));
    }

    if m == 1 {
        return Ok(det_full.ln());
    }

    let mut total_ln = Complex::zero();
    let mut prev_det = Complex::one();
    for j in 1..=m {
        let d_j = if j == m {
            det_full
        } else {
            let s = T::from_f64((j as f64) / (m as f64));
            let mut a_j = vec![Complex::zero(); n * n];
            for r in 0..n {
                for c in 0..n {
                    let diag = if r == c { T::one() } else { T::zero() };
                    a_j[r * n + c] = Complex::new(diag, T::zero()) - b_mat[r * n + c] * s;
                }
            }
            complex_det(&a_j, n)?
        };
        let ratio = d_j / prev_det;
        if !ratio.re.all_lanes_finite() || !ratio.im.all_lanes_finite() || ratio.re.val() <= 0.0 {
            return Err(ModelsError::InvalidInput(
                "Riccati determinant crossed branch cut or exploded in QRH doubling",
            ));
        }
        total_ln = total_ln + ratio.ln();
        prev_det = d_j;
    }
    Ok(total_ln)
}

#[derive(Clone)]
struct SdaComplexState<T: Real> {
    n: usize,
    /// `(n+1) x (n+1)` symmetric Riccati block `M_hat = [[M, psi], [psi^T, 2*phi_tilde]]`.
    m_hat: Vec<Complex<T>>,
    /// `n x n` backward transition block `E`.
    e_mat: Vec<Complex<T>>,
    /// `n` affine transition vector `e_v` (last column top block of `E_hat`).
    e_vec: Vec<Complex<T>>,
    /// `n x n` symmetric scattering variance block `G`.
    g_mat: Vec<Complex<T>>,
    /// Accumulated trace integral `alpha = (1/2) * int_0^tau sigma_Y^T M(s) sigma_Y ds`.
    alpha: Complex<T>,
}

/// Solves the lifted QRH complex Riccati ODE on `[0, expiry]` via RK4 base step + Redheffer doubling.
fn solve_riccati_sda_complex<T: Real>(
    model: &QrhMatrixRiccatiModel<T>,
    u_cf: Complex<T>,
    q: Complex<T>,
    expiry: T,
) -> Result<Complex<T>, ModelsError> {
    let n = model.num_factors();
    let np1 = n + 1;
    let sqrt_a = model.a.sqrt();
    let lam_eta = model.lambda * model.eta;
    let tilt_coeff = u_cf * (model.rho * sqrt_a * lam_eta);

    // Augmented weights w_hat = [c_1, ..., c_n, -b] and sigma_hat = [lam_eta, ..., lam_eta, 0].
    let mut w_hat = Vec::with_capacity(np1);
    for &wi in &model.weights {
        w_hat.push(wi);
    }
    w_hat.push(-model.b);

    // Tilted drift A_tilde (n x n) and mu_tilde (n).
    let mut a_tilde = vec![Complex::zero(); n * n];
    let mut mu_tilde = vec![Complex::zero(); n];
    let rank1_coeff = tilt_coeff - model.lambda;
    let mu_entry = Complex::from_real(model.lambda * model.theta0) - tilt_coeff * model.b;
    for i in 0..n {
        mu_tilde[i] = mu_entry;
        for j in 0..n {
            let diag = if i == j {
                Complex::from_real(-model.gammas[i])
            } else {
                Complex::zero()
            };
            a_tilde[i * n + j] = diag + rank1_coeff * model.weights[j];
        }
    }

    // Q0_hat = 2 * q * a * w_hat * w_hat^T.
    let two_q_a = q * (model.a * 2.0);
    let mut q0_hat = vec![Complex::zero(); np1 * np1];
    for i in 0..np1 {
        for j in 0..np1 {
            q0_hat[i * np1 + j] = two_q_a * (w_hat[i] * w_hat[j]);
        }
    }

    // Choose doubling count K from primal scale so base RK4 step h/2 has dimensionless size <= 0.005.
    let g_max = model.gammas.iter().map(|g| g.val()).fold(0.0_f64, f64::max);
    let w_l1: f64 = model.weights.iter().map(|w| w.val().abs()).sum();
    let u_abs = u_cf.abs().val();
    let q_abs = q.abs().val();
    let le_abs = lam_eta.val().abs();
    let sqa_val = sqrt_a.val();
    let scale = g_max
        + model.lambda.val() * w_l1
        + u_abs * model.rho.val().abs() * sqa_val * le_abs * (w_l1 + model.b.val().abs())
        + (2.0 * q_abs * model.a.val()).sqrt() * le_abs * w_l1
        + 1.0;
    let target_steps = (expiry.val() * scale / 0.01).ceil().max(1.0);
    let k_double = (target_steps.log2().ceil().max(0.0) as u32).clamp(4, 56);
    let h_base = expiry / 2.0_f64.powi(k_double as i32);

    // Initialize on [0, h_base] using 2 RK4 substeps (dimensionless step <= 0.005 => O(1e-14) error).
    let mut state = SdaComplexState {
        n,
        m_hat: vec![Complex::zero(); np1 * np1],
        e_mat: {
            let mut e = vec![Complex::zero(); n * n];
            for i in 0..n {
                e[i * n + i] = Complex::one();
            }
            e
        },
        e_vec: vec![Complex::zero(); n],
        g_mat: vec![Complex::zero(); n * n],
        alpha: Complex::zero(),
    };

    let rhs = |st: &SdaComplexState<T>| -> SdaComplexState<T> {
        // v = M_hat * sigma_hat (size np1), where sigma_hat[0..n] = lam_eta, sigma_hat[n] = 0.
        let mut ms = vec![Complex::zero(); np1];
        for i in 0..np1 {
            let mut s = Complex::zero();
            for j in 0..n {
                s = s + st.m_hat[i * np1 + j];
            }
            ms[i] = s * lam_eta;
        }

        // dM_hat = Q0_hat + A_hat^T M_hat + M_hat A_hat + ms * ms^T.
        // Note A_hat = [[a_tilde, mu_tilde], [0, 0]].
        let mut dm = vec![Complex::zero(); np1 * np1];
        for i in 0..np1 {
            for j in i..np1 {
                // (A_hat^T M_hat)_{ij} = sum_{k<n} A_hat_{ki} M_hat_{kj}
                let mut at_m = Complex::zero();
                if i < n {
                    for k in 0..n {
                        at_m = at_m + a_tilde[k * n + i] * st.m_hat[k * np1 + j];
                    }
                } else {
                    for k in 0..n {
                        at_m = at_m + mu_tilde[k] * st.m_hat[k * np1 + j];
                    }
                }
                // (M_hat A_hat)_{ij} = sum_{k<n} M_hat_{ik} A_hat_{kj}
                let mut m_a = Complex::zero();
                if j < n {
                    for k in 0..n {
                        m_a = m_a + st.m_hat[i * np1 + k] * a_tilde[k * n + j];
                    }
                } else {
                    for k in 0..n {
                        m_a = m_a + st.m_hat[i * np1 + k] * mu_tilde[k];
                    }
                }
                let val = q0_hat[i * np1 + j] + at_m + m_a + ms[i] * ms[j];
                dm[i * np1 + j] = val;
                dm[j * np1 + i] = val;
            }
        }

        // es = E * sigma_Y (size n), dG = es * es^T.
        let mut es = vec![Complex::zero(); n];
        for i in 0..n {
            let mut s = Complex::zero();
            for j in 0..n {
                s = s + st.e_mat[i * n + j];
            }
            es[i] = s * lam_eta;
        }
        let mut dg = vec![Complex::zero(); n * n];
        for i in 0..n {
            for j in i..n {
                let val = es[i] * es[j];
                dg[i * n + j] = val;
                dg[j * n + i] = val;
            }
        }

        // dE = E * (A_tilde + sigma_Y * (M * sigma_Y)^T) = E * A_tilde + es * ms[0..n]^T.
        // de_v = E * (mu_tilde + sigma_Y * ms[n]) = E * mu_tilde + es * ms[n].
        let mut de_mat = vec![Complex::zero(); n * n];
        let mut de_vec = vec![Complex::zero(); n];
        for i in 0..n {
            let mut mv = Complex::zero();
            for k in 0..n {
                mv = mv + st.e_mat[i * n + k] * mu_tilde[k];
            }
            de_vec[i] = mv + es[i] * ms[n];
            for j in 0..n {
                let mut ea = Complex::zero();
                for k in 0..n {
                    ea = ea + st.e_mat[i * n + k] * a_tilde[k * n + j];
                }
                de_mat[i * n + j] = ea + es[i] * ms[j];
            }
        }

        // d_alpha = 0.5 * sigma_Y^T * M * sigma_Y = 0.5 * sum_{i<n} lam_eta * ms[i].
        let mut d_alpha = Complex::zero();
        for ms_i in ms.iter().take(n) {
            d_alpha = d_alpha + *ms_i;
        }
        d_alpha = d_alpha * (lam_eta * 0.5);

        SdaComplexState {
            n,
            m_hat: dm,
            e_mat: de_mat,
            e_vec: de_vec,
            g_mat: dg,
            alpha: d_alpha,
        }
    };

    let add_scaled =
        |base: &SdaComplexState<T>, k_st: &SdaComplexState<T>, dt: T| -> SdaComplexState<T> {
            SdaComplexState {
                n: base.n,
                m_hat: base
                    .m_hat
                    .iter()
                    .zip(&k_st.m_hat)
                    .map(|(&a, &b)| a + b * dt)
                    .collect(),
                e_mat: base
                    .e_mat
                    .iter()
                    .zip(&k_st.e_mat)
                    .map(|(&a, &b)| a + b * dt)
                    .collect(),
                e_vec: base
                    .e_vec
                    .iter()
                    .zip(&k_st.e_vec)
                    .map(|(&a, &b)| a + b * dt)
                    .collect(),
                g_mat: base
                    .g_mat
                    .iter()
                    .zip(&k_st.g_mat)
                    .map(|(&a, &b)| a + b * dt)
                    .collect(),
                alpha: base.alpha + k_st.alpha * dt,
            }
        };

    let sub_dt = h_base * 0.5;
    for _ in 0..2 {
        let k1 = rhs(&state);
        let k2 = rhs(&add_scaled(&state, &k1, sub_dt * 0.5));
        let k3 = rhs(&add_scaled(&state, &k2, sub_dt * 0.5));
        let k4 = rhs(&add_scaled(&state, &k3, sub_dt));
        let w = sub_dt / 6.0;
        for idx in 0..(np1 * np1) {
            state.m_hat[idx] = state.m_hat[idx]
                + (k1.m_hat[idx]
                    + k2.m_hat[idx] * T::from_f64(2.0)
                    + k3.m_hat[idx] * T::from_f64(2.0)
                    + k4.m_hat[idx])
                    * w;
        }
        for idx in 0..(n * n) {
            state.e_mat[idx] = state.e_mat[idx]
                + (k1.e_mat[idx]
                    + k2.e_mat[idx] * T::from_f64(2.0)
                    + k3.e_mat[idx] * T::from_f64(2.0)
                    + k4.e_mat[idx])
                    * w;
            state.g_mat[idx] = state.g_mat[idx]
                + (k1.g_mat[idx]
                    + k2.g_mat[idx] * T::from_f64(2.0)
                    + k3.g_mat[idx] * T::from_f64(2.0)
                    + k4.g_mat[idx])
                    * w;
        }
        for idx in 0..n {
            state.e_vec[idx] = state.e_vec[idx]
                + (k1.e_vec[idx]
                    + k2.e_vec[idx] * T::from_f64(2.0)
                    + k3.e_vec[idx] * T::from_f64(2.0)
                    + k4.e_vec[idx])
                    * w;
        }
        state.alpha = state.alpha
            + (k1.alpha + k2.alpha * T::from_f64(2.0) + k3.alpha * T::from_f64(2.0) + k4.alpha) * w;
    }

    // Exact Redheffer Structure-Preserving Doubling (K doublings => T = 2^K * h_base).
    for _ in 0..k_double {
        // B = G * M (n x n) and I - B.
        let mut b_mat = vec![Complex::zero(); n * n];
        let mut i_minus_b = vec![Complex::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.g_mat[i * n + k] * state.m_hat[k * np1 + j];
                }
                b_mat[i * n + j] = s;
                let diag = if i == j {
                    Complex::one()
                } else {
                    Complex::zero()
                };
                i_minus_b[i * n + j] = diag - s;
            }
        }
        let (w_inv, det_ib) = complex_lu_invert_and_det(&i_minus_b, n)?;
        let ln_det = unwrapped_ln_det_i_minus_b(&b_mat, n, det_ib)?;
        state.alpha = state.alpha * T::from_f64(2.0) - ln_det * T::from_f64(0.5);

        // Build P = (I_N - G_hat M_hat)^{-1} E_hat:
        // P_E = W * E (n x n), p_v = W * (e_v + G * psi) (n), bottom row = [0..0, 1].
        let mut pe = vec![Complex::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + w_inv[i * n + k] * state.e_mat[k * n + j];
                }
                pe[i * n + j] = s;
            }
        }
        let mut rhs_v = vec![Complex::zero(); n];
        for i in 0..n {
            let mut gp = Complex::zero();
            for k in 0..n {
                gp = gp + state.g_mat[i * n + k] * state.m_hat[k * np1 + n];
            }
            rhs_v[i] = state.e_vec[i] + gp;
        }
        let mut pv = vec![Complex::zero(); n];
        for i in 0..n {
            let mut s = Complex::zero();
            for k in 0..n {
                s = s + w_inv[i * n + k] * rhs_v[k];
            }
            pv[i] = s;
        }

        // tmp = M_hat * P (np1 x np1).
        let mut mp = vec![Complex::zero(); np1 * np1];
        for i in 0..np1 {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.m_hat[i * np1 + k] * pe[k * n + j];
                }
                mp[i * np1 + j] = s;
            }
            let mut last = state.m_hat[i * np1 + n];
            for k in 0..n {
                last = last + state.m_hat[i * np1 + k] * pv[k];
            }
            mp[i * np1 + n] = last;
        }

        // M_hat_new = M_hat + E_hat^T * (M_hat * P), symmetrized.
        let mut m_new = vec![Complex::zero(); np1 * np1];
        for i in 0..np1 {
            for j in 0..np1 {
                let mut add = Complex::zero();
                if i < n {
                    for k in 0..n {
                        add = add + state.e_mat[k * n + i] * mp[k * np1 + j];
                    }
                } else {
                    for k in 0..n {
                        add = add + state.e_vec[k] * mp[k * np1 + j];
                    }
                    add = add + mp[n * np1 + j];
                }
                m_new[i * np1 + j] = state.m_hat[i * np1 + j] + add;
            }
        }
        for i in 0..np1 {
            for j in (i + 1)..np1 {
                let avg = (m_new[i * np1 + j] + m_new[j * np1 + i]) * T::from_f64(0.5);
                m_new[i * np1 + j] = avg;
                m_new[j * np1 + i] = avg;
            }
        }

        // E_new = E * P_E, e_v_new = E * p_v + e_v.
        let mut e_new = vec![Complex::zero(); n * n];
        let mut ev_new = vec![Complex::zero(); n];
        for i in 0..n {
            let mut sv = state.e_vec[i];
            for k in 0..n {
                sv = sv + state.e_mat[i * n + k] * pv[k];
            }
            ev_new[i] = sv;
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.e_mat[i * n + k] * pe[k * n + j];
                }
                e_new[i * n + j] = s;
            }
        }

        // G_new = G + E * (W * G) * E^T, symmetrized.
        let mut wg = vec![Complex::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + w_inv[i * n + k] * state.g_mat[k * n + j];
                }
                wg[i * n + j] = s;
            }
        }
        let mut ewg = vec![Complex::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + state.e_mat[i * n + k] * wg[k * n + j];
                }
                ewg[i * n + j] = s;
            }
        }
        let mut g_new = vec![Complex::zero(); n * n];
        for i in 0..n {
            for j in i..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + ewg[i * n + k] * state.e_mat[j * n + k];
                }
                let val = state.g_mat[i * n + j] + s;
                g_new[i * n + j] = val;
                g_new[j * n + i] = val;
            }
        }

        state.m_hat = m_new;
        state.e_mat = e_new;
        state.e_vec = ev_new;
        state.g_mat = g_new;
    }

    // Evaluate ln phi(z; T) = q * c * T + alpha(T) + 0.5 * y0_hat^T * M_hat(T) * y0_hat.
    let mut y0_hat = Vec::with_capacity(np1);
    for &y0 in &model.initial_factors {
        y0_hat.push(y0);
    }
    y0_hat.push(T::one());

    let mut quad = Complex::zero();
    for i in 0..np1 {
        let mut row = Complex::zero();
        for j in 0..np1 {
            row = row + state.m_hat[i * np1 + j] * y0_hat[j];
        }
        quad = quad + row * y0_hat[i];
    }
    Ok(q * (model.c * expiry) + state.alpha + quad * T::from_f64(0.5))
}

// ============================================================================
// 2. Exact Degree-8 Truncated Taylor Ring (T[w]/(w^9)) Redheffer Doubling
//    for Exact Log-Return Cumulants [kappa_1, ..., kappa_8]
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct Poly9<T: Real>([T; 9]);

impl<T: Real> Poly9<T> {
    #[inline]
    fn zero() -> Self {
        Self([T::zero(); 9])
    }

    #[inline]
    fn constant(c0: T) -> Self {
        let mut a = [T::zero(); 9];
        a[0] = c0;
        Self(a)
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }

    #[inline]
    fn scale(self, s: T) -> Self {
        Self(self.0.map(|x| x * s))
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut out = [T::zero(); 9];
        for i in 0..9 {
            let a = self.0[i];
            for j in 0..(9 - i) {
                out[i + j] += a * rhs.0[j];
            }
        }
        Self(out)
    }
}

#[derive(Clone)]
struct SdaPolyState<T: Real> {
    m_hat: Vec<Poly9<T>>,
    e_mat: Vec<Poly9<T>>,
    e_vec: Vec<Poly9<T>>,
    g_mat: Vec<Poly9<T>>,
    alpha: Poly9<T>,
}

/// Computes exact `[kappa_1, ..., kappa_8]` of `ln(S_T / F_T)` by running the Redheffer doubling
/// algorithm in the real truncated polynomial ring `T[w]/(w^9)` (zero matrix inversions because
/// `(G * M)[0] == 0` identically!).
fn solve_riccati_cumulants_8<T: Real>(model: &QrhMatrixRiccatiModel<T>, expiry: T) -> [T; 8] {
    let n = model.num_factors();
    let np1 = n + 1;
    let sqrt_a = model.a.sqrt();
    let lam_eta = model.lambda * model.eta;

    let mut w_poly = Poly9::zero();
    w_poly.0[1] = T::one();
    let mut q_poly = Poly9::zero();
    q_poly.0[1] = T::from_f64(-0.5);
    q_poly.0[2] = T::from_f64(0.5);

    let tilt_coeff = w_poly.scale(model.rho * sqrt_a * lam_eta);
    let rank1_coeff = tilt_coeff.sub(Poly9::constant(model.lambda));
    let mu_entry = Poly9::constant(model.lambda * model.theta0).sub(tilt_coeff.scale(model.b));

    let mut a_tilde = vec![Poly9::zero(); n * n];
    let mut mu_tilde = vec![Poly9::zero(); n];
    for i in 0..n {
        mu_tilde[i] = mu_entry;
        for j in 0..n {
            let diag = if i == j {
                Poly9::constant(-model.gammas[i])
            } else {
                Poly9::zero()
            };
            a_tilde[i * n + j] = diag.add(rank1_coeff.scale(model.weights[j]));
        }
    }

    let mut w_hat = Vec::with_capacity(np1);
    for &wi in &model.weights {
        w_hat.push(wi);
    }
    w_hat.push(-model.b);

    let two_q_a = q_poly.scale(model.a * 2.0);
    let mut q0_hat = vec![Poly9::zero(); np1 * np1];
    for i in 0..np1 {
        for j in 0..np1 {
            q0_hat[i * np1 + j] = two_q_a.scale(w_hat[i] * w_hat[j]);
        }
    }

    let g_max = model.gammas.iter().map(|g| g.val()).fold(0.0_f64, f64::max);
    let w_l1: f64 = model.weights.iter().map(|w| w.val().abs()).sum();
    let scale = g_max + model.lambda.val() * w_l1 + 1.0;
    let target_steps = (expiry.val() * scale / 0.01).ceil().max(1.0);
    let k_double = (target_steps.log2().ceil().max(0.0) as u32).clamp(4, 24);
    let h_base = expiry / (1_u64 << k_double) as f64;

    let mut state = SdaPolyState {
        m_hat: vec![Poly9::zero(); np1 * np1],
        e_mat: {
            let mut e = vec![Poly9::zero(); n * n];
            for i in 0..n {
                e[i * n + i] = Poly9::constant(T::one());
            }
            e
        },
        e_vec: vec![Poly9::zero(); n],
        g_mat: vec![Poly9::zero(); n * n],
        alpha: Poly9::zero(),
    };

    let rhs = |st: &SdaPolyState<T>| -> SdaPolyState<T> {
        let mut ms = vec![Poly9::zero(); np1];
        for i in 0..np1 {
            let mut s = Poly9::zero();
            for j in 0..n {
                s = s.add(st.m_hat[i * np1 + j]);
            }
            ms[i] = s.scale(lam_eta);
        }
        let mut dm = vec![Poly9::zero(); np1 * np1];
        for i in 0..np1 {
            for j in i..np1 {
                let mut at_m = Poly9::zero();
                if i < n {
                    for k in 0..n {
                        at_m = at_m.add(a_tilde[k * n + i].mul(st.m_hat[k * np1 + j]));
                    }
                } else {
                    for k in 0..n {
                        at_m = at_m.add(mu_tilde[k].mul(st.m_hat[k * np1 + j]));
                    }
                }
                let mut m_a = Poly9::zero();
                if j < n {
                    for k in 0..n {
                        m_a = m_a.add(st.m_hat[i * np1 + k].mul(a_tilde[k * n + j]));
                    }
                } else {
                    for k in 0..n {
                        m_a = m_a.add(st.m_hat[i * np1 + k].mul(mu_tilde[k]));
                    }
                }
                let val = q0_hat[i * np1 + j].add(at_m).add(m_a).add(ms[i].mul(ms[j]));
                dm[i * np1 + j] = val;
                dm[j * np1 + i] = val;
            }
        }
        let mut es = vec![Poly9::zero(); n];
        for i in 0..n {
            let mut s = Poly9::zero();
            for j in 0..n {
                s = s.add(st.e_mat[i * n + j]);
            }
            es[i] = s.scale(lam_eta);
        }
        let mut dg = vec![Poly9::zero(); n * n];
        for i in 0..n {
            for j in i..n {
                let val = es[i].mul(es[j]);
                dg[i * n + j] = val;
                dg[j * n + i] = val;
            }
        }
        let mut de_mat = vec![Poly9::zero(); n * n];
        let mut de_vec = vec![Poly9::zero(); n];
        for i in 0..n {
            let mut mv = Poly9::zero();
            for k in 0..n {
                mv = mv.add(st.e_mat[i * n + k].mul(mu_tilde[k]));
            }
            de_vec[i] = mv.add(es[i].mul(ms[n]));
            for j in 0..n {
                let mut ea = Poly9::zero();
                for k in 0..n {
                    ea = ea.add(st.e_mat[i * n + k].mul(a_tilde[k * n + j]));
                }
                de_mat[i * n + j] = ea.add(es[i].mul(ms[j]));
            }
        }
        let mut d_alpha = Poly9::zero();
        for ms_i in ms.iter().take(n) {
            d_alpha = d_alpha.add(*ms_i);
        }
        d_alpha = d_alpha.scale(lam_eta * 0.5);
        SdaPolyState {
            m_hat: dm,
            e_mat: de_mat,
            e_vec: de_vec,
            g_mat: dg,
            alpha: d_alpha,
        }
    };

    let add_scaled = |base: &SdaPolyState<T>, k_st: &SdaPolyState<T>, dt: T| -> SdaPolyState<T> {
        SdaPolyState {
            m_hat: base
                .m_hat
                .iter()
                .zip(&k_st.m_hat)
                .map(|(&a, &b)| a.add(b.scale(dt)))
                .collect(),
            e_mat: base
                .e_mat
                .iter()
                .zip(&k_st.e_mat)
                .map(|(&a, &b)| a.add(b.scale(dt)))
                .collect(),
            e_vec: base
                .e_vec
                .iter()
                .zip(&k_st.e_vec)
                .map(|(&a, &b)| a.add(b.scale(dt)))
                .collect(),
            g_mat: base
                .g_mat
                .iter()
                .zip(&k_st.g_mat)
                .map(|(&a, &b)| a.add(b.scale(dt)))
                .collect(),
            alpha: base.alpha.add(k_st.alpha.scale(dt)),
        }
    };

    let sub_dt = h_base * 0.5;
    for _ in 0..2 {
        let k1 = rhs(&state);
        let k2 = rhs(&add_scaled(&state, &k1, sub_dt * 0.5));
        let k3 = rhs(&add_scaled(&state, &k2, sub_dt * 0.5));
        let k4 = rhs(&add_scaled(&state, &k3, sub_dt));
        let w = sub_dt / 6.0;
        let two = T::from_f64(2.0);
        for idx in 0..(np1 * np1) {
            state.m_hat[idx] = state.m_hat[idx].add(
                k1.m_hat[idx]
                    .add(k2.m_hat[idx].scale(two))
                    .add(k3.m_hat[idx].scale(two))
                    .add(k4.m_hat[idx])
                    .scale(w),
            );
        }
        for idx in 0..(n * n) {
            state.e_mat[idx] = state.e_mat[idx].add(
                k1.e_mat[idx]
                    .add(k2.e_mat[idx].scale(two))
                    .add(k3.e_mat[idx].scale(two))
                    .add(k4.e_mat[idx])
                    .scale(w),
            );
            state.g_mat[idx] = state.g_mat[idx].add(
                k1.g_mat[idx]
                    .add(k2.g_mat[idx].scale(two))
                    .add(k3.g_mat[idx].scale(two))
                    .add(k4.g_mat[idx])
                    .scale(w),
            );
        }
        for idx in 0..n {
            state.e_vec[idx] = state.e_vec[idx].add(
                k1.e_vec[idx]
                    .add(k2.e_vec[idx].scale(two))
                    .add(k3.e_vec[idx].scale(two))
                    .add(k4.e_vec[idx])
                    .scale(w),
            );
        }
        state.alpha = state.alpha.add(
            k1.alpha
                .add(k2.alpha.scale(two))
                .add(k3.alpha.scale(two))
                .add(k4.alpha)
                .scale(w),
        );
    }

    for _ in 0..k_double {
        // B = G * M has constant term 0 identically => exact 8-term Neumann inverse & trace log!
        let mut b_mat = vec![Poly9::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(state.g_mat[i * n + k].mul(state.m_hat[k * np1 + j]));
                }
                b_mat[i * n + j] = s;
            }
        }
        let mut w_inv = vec![Poly9::zero(); n * n];
        for i in 0..n {
            w_inv[i * n + i] = Poly9::constant(T::one());
        }
        let mut b_pow = b_mat.clone();
        let mut ln_det = Poly9::zero();
        for p in 1..=8 {
            let inv_p = T::from_f64(-1.0 / (p as f64));
            for i in 0..n {
                ln_det = ln_det.add(b_pow[i * n + i].scale(inv_p));
            }
            for idx in 0..(n * n) {
                w_inv[idx] = w_inv[idx].add(b_pow[idx]);
            }
            if p < 8 {
                let mut next = vec![Poly9::zero(); n * n];
                for i in 0..n {
                    for j in 0..n {
                        let mut s = Poly9::zero();
                        for k in 0..n {
                            s = s.add(b_pow[i * n + k].mul(b_mat[k * n + j]));
                        }
                        next[i * n + j] = s;
                    }
                }
                b_pow = next;
            }
        }

        state.alpha = state
            .alpha
            .scale(T::from_f64(2.0))
            .sub(ln_det.scale(T::from_f64(0.5)));

        let mut pe = vec![Poly9::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(w_inv[i * n + k].mul(state.e_mat[k * n + j]));
                }
                pe[i * n + j] = s;
            }
        }
        let mut rhs_v = vec![Poly9::zero(); n];
        for i in 0..n {
            let mut gp = Poly9::zero();
            for k in 0..n {
                gp = gp.add(state.g_mat[i * n + k].mul(state.m_hat[k * np1 + n]));
            }
            rhs_v[i] = state.e_vec[i].add(gp);
        }
        let mut pv = vec![Poly9::zero(); n];
        for i in 0..n {
            let mut s = Poly9::zero();
            for k in 0..n {
                s = s.add(w_inv[i * n + k].mul(rhs_v[k]));
            }
            pv[i] = s;
        }

        let mut mp = vec![Poly9::zero(); np1 * np1];
        for i in 0..np1 {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(state.m_hat[i * np1 + k].mul(pe[k * n + j]));
                }
                mp[i * np1 + j] = s;
            }
            let mut last = state.m_hat[i * np1 + n];
            for k in 0..n {
                last = last.add(state.m_hat[i * np1 + k].mul(pv[k]));
            }
            mp[i * np1 + n] = last;
        }

        let mut m_new = vec![Poly9::zero(); np1 * np1];
        for i in 0..np1 {
            for j in 0..np1 {
                let mut add = Poly9::zero();
                if i < n {
                    for k in 0..n {
                        add = add.add(state.e_mat[k * n + i].mul(mp[k * np1 + j]));
                    }
                } else {
                    for k in 0..n {
                        add = add.add(state.e_vec[k].mul(mp[k * np1 + j]));
                    }
                    add = add.add(mp[n * np1 + j]);
                }
                m_new[i * np1 + j] = state.m_hat[i * np1 + j].add(add);
            }
        }
        for i in 0..np1 {
            for j in (i + 1)..np1 {
                let avg = m_new[i * np1 + j]
                    .add(m_new[j * np1 + i])
                    .scale(T::from_f64(0.5));
                m_new[i * np1 + j] = avg;
                m_new[j * np1 + i] = avg;
            }
        }

        let mut e_new = vec![Poly9::zero(); n * n];
        let mut ev_new = vec![Poly9::zero(); n];
        for i in 0..n {
            let mut sv = state.e_vec[i];
            for k in 0..n {
                sv = sv.add(state.e_mat[i * n + k].mul(pv[k]));
            }
            ev_new[i] = sv;
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(state.e_mat[i * n + k].mul(pe[k * n + j]));
                }
                e_new[i * n + j] = s;
            }
        }

        let mut wg = vec![Poly9::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(w_inv[i * n + k].mul(state.g_mat[k * n + j]));
                }
                wg[i * n + j] = s;
            }
        }
        let mut ewg = vec![Poly9::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(state.e_mat[i * n + k].mul(wg[k * n + j]));
                }
                ewg[i * n + j] = s;
            }
        }
        let mut g_new = vec![Poly9::zero(); n * n];
        for i in 0..n {
            for j in i..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(ewg[i * n + k].mul(state.e_mat[j * n + k]));
                }
                let val = state.g_mat[i * n + j].add(s);
                g_new[i * n + j] = val;
                g_new[j * n + i] = val;
            }
        }

        state.m_hat = m_new;
        state.e_mat = e_new;
        state.e_vec = ev_new;
        state.g_mat = g_new;
    }

    let mut y0_hat = Vec::with_capacity(np1);
    for &y0 in &model.initial_factors {
        y0_hat.push(y0);
    }
    y0_hat.push(T::one());
    let mut quad = Poly9::zero();
    for i in 0..np1 {
        let mut row = Poly9::zero();
        for j in 0..np1 {
            row = row.add(state.m_hat[i * np1 + j].scale(y0_hat[j]));
        }
        quad = quad.add(row.scale(y0_hat[i]));
    }
    let log_mgf = q_poly
        .scale(model.c * expiry)
        .add(state.alpha)
        .add(quad.scale(T::from_f64(0.5)));
    const FACT: [f64; 8] = [1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0];
    std::array::from_fn(|idx| log_mgf.0[idx + 1] * FACT[idx])
}

// ============================================================================
// 3. Real OU Semigroup (E(tau), d(tau), Sigma(tau)) & Exact Quadratic VIX Engine
// ============================================================================

/// Exact real OU semigroup on `[0, tau]` via RK4 base step + exact semigroup doubling:
/// - `E(tau) = exp(A * tau)`
/// - `d(tau) = (int_0^tau exp(A s) ds) * mu0`
/// - `Sigma(tau) = int_0^tau exp(A s) sigma_Y sigma_Y^T exp(A^T s) ds`
fn solve_real_ou_semigroup<T: Real>(
    model: &QrhMatrixRiccatiModel<T>,
    tau: T,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let n = model.num_factors();
    if tau.val() <= 0.0 {
        let mut e = vec![T::zero(); n * n];
        for i in 0..n {
            e[i * n + i] = T::one();
        }
        return (e, vec![T::zero(); n], vec![T::zero(); n * n]);
    }
    let lam_eta = model.lambda * model.eta;
    let mu0 = model.lambda * model.theta0;
    let mut a_mat = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            let diag = if i == j { -model.gammas[i] } else { T::zero() };
            a_mat[i * n + j] = diag - model.lambda * model.weights[j];
        }
    }

    let g_max = model.gammas.iter().map(|g| g.val()).fold(0.0_f64, f64::max);
    let w_l1: f64 = model.weights.iter().map(|w| w.val().abs()).sum();
    let scale = g_max + model.lambda.val() * w_l1 + 1.0;
    let target_steps = (tau.val() * scale / 0.01).ceil().max(1.0);
    let k_double = (target_steps.log2().ceil().max(0.0) as u32).clamp(3, 24);
    let h = tau / (1_u64 << k_double) as f64;

    // Initialize E(h), d(h), Sigma(h) via 2 RK4 substeps on [0, h].
    let mut e_mat = vec![T::zero(); n * n];
    for i in 0..n {
        e_mat[i * n + i] = T::one();
    }
    let mut d_vec = vec![T::zero(); n];
    let mut cov = vec![T::zero(); n * n];

    let ou_rhs = |e: &[T]| -> (Vec<T>, Vec<T>, Vec<T>) {
        // dE = E * A, dd = E * mu0_vec, dCov = (E * sigma_Y) * (E * sigma_Y)^T.
        let mut de = vec![T::zero(); n * n];
        let mut dd = vec![T::zero(); n];
        let mut es = vec![T::zero(); n];
        for i in 0..n {
            let mut row_sum = T::zero();
            for j in 0..n {
                row_sum += e[i * n + j];
                let mut acc = T::zero();
                for k in 0..n {
                    acc += e[i * n + k] * a_mat[k * n + j];
                }
                de[i * n + j] = acc;
            }
            dd[i] = row_sum * mu0;
            es[i] = row_sum * lam_eta;
        }
        let mut dc = vec![T::zero(); n * n];
        for i in 0..n {
            for j in i..n {
                let v = es[i] * es[j];
                dc[i * n + j] = v;
                dc[j * n + i] = v;
            }
        }
        (de, dd, dc)
    };

    let sub_dt = h * 0.5;
    for _ in 0..2 {
        let (ke1, kd1, kc1) = ou_rhs(&e_mat);
        let e2: Vec<T> = e_mat
            .iter()
            .zip(&ke1)
            .map(|(&a, &b)| a + b * (sub_dt * 0.5))
            .collect();
        let (ke2, kd2, kc2) = ou_rhs(&e2);
        let e3: Vec<T> = e_mat
            .iter()
            .zip(&ke2)
            .map(|(&a, &b)| a + b * (sub_dt * 0.5))
            .collect();
        let (ke3, kd3, kc3) = ou_rhs(&e3);
        let e4: Vec<T> = e_mat
            .iter()
            .zip(&ke3)
            .map(|(&a, &b)| a + b * sub_dt)
            .collect();
        let (ke4, kd4, kc4) = ou_rhs(&e4);

        let w = sub_dt / 6.0;
        for idx in 0..(n * n) {
            e_mat[idx] += (ke1[idx] + ke2[idx] * 2.0 + ke3[idx] * 2.0 + ke4[idx]) * w;
            cov[idx] += (kc1[idx] + kc2[idx] * 2.0 + kc3[idx] * 2.0 + kc4[idx]) * w;
        }
        for idx in 0..n {
            d_vec[idx] += (kd1[idx] + kd2[idx] * 2.0 + kd3[idx] * 2.0 + kd4[idx]) * w;
        }
    }

    // Exact semigroup doublings: d_{2h} = d_h + E_h d_h, Cov_{2h} = Cov_h + E_h Cov_h E_h^T, E_{2h} = E_h^2.
    for _ in 0..k_double {
        let mut d_next = vec![T::zero(); n];
        for i in 0..n {
            let mut s = d_vec[i];
            for k in 0..n {
                s += e_mat[i * n + k] * d_vec[k];
            }
            d_next[i] = s;
        }
        let mut ec = vec![T::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = T::zero();
                for k in 0..n {
                    s += e_mat[i * n + k] * cov[k * n + j];
                }
                ec[i * n + j] = s;
            }
        }
        let mut cov_next = vec![T::zero(); n * n];
        for i in 0..n {
            for j in i..n {
                let mut s = T::zero();
                for k in 0..n {
                    s += ec[i * n + k] * e_mat[j * n + k];
                }
                let val = cov[i * n + j] + s;
                cov_next[i * n + j] = val;
                cov_next[j * n + i] = val;
            }
        }
        let mut e_next = vec![T::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = T::zero();
                for k in 0..n {
                    s += e_mat[i * n + k] * e_mat[k * n + j];
                }
                e_next[i * n + j] = s;
            }
        }
        d_vec = d_next;
        cov = cov_next;
        e_mat = e_next;
    }

    (e_mat, d_vec, cov)
}

/// Complete-pivoting Cholesky `C = L * L^T` for symmetric PSD `n x n` matrix, returning
/// compact `(L_n_by_r, rank)`.
fn psd_cholesky_compact<T: Real>(cov: &[T], n: usize) -> (Vec<T>, usize) {
    let mut trace = 0.0_f64;
    for i in 0..n {
        trace += cov[i * n + i].val().max(0.0);
    }
    if trace <= 0.0 {
        return (Vec::new(), 0);
    }
    let zero_tol = 1e-26 * trace;
    let mut work = cov.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut l_full = vec![T::zero(); n * n];
    let mut rank = 0usize;
    for k in 0..n {
        let mut best_pos = k;
        let mut best_diag = work[perm[k] * n + perm[k]].val();
        for (pos, &row_idx) in perm.iter().enumerate().skip(k) {
            let d = work[row_idx * n + row_idx].val();
            if d > best_diag {
                best_diag = d;
                best_pos = pos;
            }
        }
        if best_diag <= zero_tol {
            break;
        }
        perm.swap(k, best_pos);
        let piv = perm[k];
        let l_kk = work[piv * n + piv].sqrt();
        l_full[piv * n + k] = l_kk;
        for &r in &perm[(k + 1)..n] {
            l_full[r * n + k] = work[r * n + piv] / l_kk;
        }
        for a in (k + 1)..n {
            let ra = perm[a];
            let l_ak = l_full[ra * n + k];
            for &rb in &perm[a..n] {
                let upd = work[ra * n + rb] - l_ak * l_full[rb * n + k];
                work[ra * n + rb] = upd;
                work[rb * n + ra] = upd;
            }
        }
        rank = k + 1;
    }
    let mut compact = vec![T::zero(); n * rank];
    for i in 0..n {
        for j in 0..rank {
            compact[i * rank + j] = l_full[i * n + j];
        }
    }
    (compact, rank)
}

/// Real Laplace transform `L_W(s) = E[exp(-s * W)]` for `W = q0 + ell^T xi + xi^T Q xi`,
/// `xi ~ N(0, I_r)`, `Q >= 0`, `s >= 0`, using SPD Cholesky of `I_r + 2*s*Q`.
fn quad_form_laplace_real<T: Real>(q0: T, ell: &[T], q_mat: &[T], r: usize, s: T) -> T {
    if r == 0 || s.val() == 0.0 {
        return (-s * q0).exp();
    }
    // Cholesky M = I + 2*s*Q = L * L^T (strictly SPD for all s >= 0 since Q >= 0).
    let mut l_mat = vec![T::zero(); r * r];
    let mut log_det_half = T::zero();
    for i in 0..r {
        for j in 0..=i {
            let mut sum = if i == j {
                T::one() + q_mat[i * r + i] * (s * 2.0)
            } else {
                q_mat[i * r + j] * (s * 2.0)
            };
            for k in 0..j {
                sum -= l_mat[i * r + k] * l_mat[j * r + k];
            }
            if i == j {
                let diag = sum.max_val(T::from_f64(1e-30)).sqrt();
                l_mat[i * r + i] = diag;
                log_det_half += diag.ln();
            } else {
                l_mat[i * r + j] = sum / l_mat[j * r + j];
            }
        }
    }
    // Solve L * y = ell => ell^T M^{-1} ell = ||y||^2.
    let mut y = vec![T::zero(); r];
    let mut quad_ell = T::zero();
    for i in 0..r {
        let mut sum = ell[i];
        for k in 0..i {
            sum -= l_mat[i * r + k] * y[k];
        }
        y[i] = sum / l_mat[i * r + i];
        quad_ell += y[i] * y[i];
    }
    let exponent = -s * q0 + s * s * quad_ell * 0.5 - log_det_half;
    if exponent.val() < -730.0 {
        T::zero()
    } else {
        exponent.exp()
    }
}

/// Branch-cut-free complex characteristic function `psi_W(u) = E[exp(i u W)]` for `u >= 0`
/// via symmetric `L D L^T` factorization of `I_r - 2 i u Q`.
///
/// By Cauchy's interlacing theorem on symmetric PSD `Q`, every diagonal pivot `d_k` satisfies
/// `arg(d_k) in (-pi/2, 0]` with `Re(d_k) >= 1`, so `sum_k ln(d_k)` has zero branch cuts.
fn quad_form_cf_imhof<T: Real>(q0: T, ell: &[T], q_mat: &[T], r: usize, u: f64) -> Complex<T> {
    if r == 0 || u == 0.0 {
        return Complex::new((q0 * u).cos(), (q0 * u).sin());
    }
    // Symmetric L D L^T factorization (ordinary transpose, no conjugation) of M = I - 2*i*u*Q.
    let mut l_mat = vec![Complex::zero(); r * r];
    let mut d_diag = vec![Complex::zero(); r];
    let two_u = 2.0 * u;
    let mut log_det_half = Complex::zero();

    for j in 0..r {
        let mut sum = Complex::new(T::one(), -q_mat[j * r + j] * two_u);
        for k in 0..j {
            let l_jk = l_mat[j * r + k];
            sum = sum - l_jk * l_jk * d_diag[k];
        }
        d_diag[j] = sum;
        log_det_half = log_det_half + sum.ln() * T::from_f64(0.5);
        l_mat[j * r + j] = Complex::one();
        for i in (j + 1)..r {
            let mut s_ij = Complex::new(T::zero(), -q_mat[i * r + j] * two_u);
            for k in 0..j {
                s_ij = s_ij - l_mat[i * r + k] * l_mat[j * r + k] * d_diag[k];
            }
            l_mat[i * r + j] = s_ij / sum;
        }
    }

    // Solve L * y = ell, then ell^T M^{-1} ell = sum_k y_k^2 / d_k.
    let mut y = vec![Complex::zero(); r];
    let mut quad_ell = Complex::zero();
    for i in 0..r {
        let mut s = Complex::from_real(ell[i]);
        for k in 0..i {
            s = s - l_mat[i * r + k] * y[k];
        }
        y[i] = s;
        quad_ell = quad_ell + (s * s) / d_diag[i];
    }

    let exponent =
        Complex::new(T::zero(), q0 * u) - quad_ell * T::from_f64(0.5 * u * u) - log_det_half;
    if exponent.re.val() < -730.0 {
        Complex::zero()
    } else {
        exponent.exp()
    }
}

/// Exact Fresnel integral $C_K(u) = \int_0^K e^{-i u v^2}\,dv = K \int_0^1 e^{-i z x^2}\,dx$
/// for small/moderate $z = u K^2 \le 4.5$ via 16-point Gauss–Legendre.
fn fresnel_c_small<T: Real>(k: T, u: f64) -> Complex<T> {
    let z = k * k * u;
    let rule = gauss_legendre(16);
    let mut re = T::zero();
    let mut im = T::zero();
    for (&xn, &wn) in rule.nodes().iter().zip(rule.weights().iter()) {
        let x = 0.5 * (xn + 1.0);
        let w = 0.5 * wn;
        let phase = -z * (x * x);
        re += phase.cos() * w;
        im += phase.sin() * w;
    }
    Complex::new(re * k, im * k)
}

/// Exact Fresnel tail integral $T_K(u) = \int_K^\infty e^{-i u v^2}\,dv$ for $z = u K^2 \ge 1$
/// via steepest-descent contour $x(t) = 1 + t e^{-i\pi/4}$ and 16-point Gauss–Laguerre.
fn fresnel_tail_steepest<T: Real>(
    k: T,
    u: f64,
    lag_nodes: &[f64],
    lag_weights: &[f64],
) -> Complex<T> {
    let z = k * k * u;
    let inv_2z = T::from_f64(0.5) / z;
    let mut sum_re = T::zero();
    let mut sum_im = T::zero();
    for (&s, &w) in lag_nodes.iter().zip(lag_weights.iter()) {
        let decay = (-inv_2z * (s * s)).exp();
        let factor = decay * w;
        sum_re += factor * s.cos();
        sum_im -= factor * s.sin();
    }
    let phase = -z - T::from_f64(FRAC_PI_4);
    let pref = Complex::new(phase.cos(), phase.sin()) * (k / (z * SQRT_2));
    pref * Complex::new(sum_re, sum_im)
}

/// Exact VIX future $\mathbb{E}[\sqrt{W}]$ via the real Laplace identity
/// $\mathbb{E}[\sqrt{W}] = \frac{1}{\sqrt{\pi} s_0} \int_0^{\pi/2} \frac{1 - \mathcal{L}_W(s_0^2 \tan^2\phi)}{\sin^2\phi}\,d\phi$.
fn exact_vix_future_laplace<T: Real>(q0: T, ell: &[T], q_mat: &[T], r: usize, vix2_mean: T) -> T {
    if r == 0 || vix2_mean.val() <= 0.0 {
        return q0.max_val(T::zero()).sqrt();
    }
    let s0 = 1.0 / vix2_mean.val().max(1e-12).sqrt();
    let rule = gauss_legendre(64);
    let mut integral = T::zero();
    for (&xn, &wn) in rule.nodes().iter().zip(rule.weights().iter()) {
        let phi = 0.5 * FRAC_PI_2 * (xn + 1.0);
        let w_phi = 0.5 * FRAC_PI_2 * wn;
        let sin_p = phi.sin();
        let tan_p = phi.tan();
        let s = T::from_f64(s0 * s0 * tan_p * tan_p);
        let lap = quad_form_laplace_real(q0, ell, q_mat, r, s);
        integral += (T::one() - lap) * (w_phi / (sin_p * sin_p));
    }
    integral / (PI.sqrt() * s0)
}

/// Exact 1D Gaussian VIX put $\mathbb{E}[(K - \sqrt{q_0 + \ell \xi + \lambda \xi^2})_+]$
/// by integrating over the exact closed-form parabolic exercise interval $[\xi_-, \xi_+]$.
fn exact_vix_put_1d<T: Real>(q0: T, ell: T, lam: T, strike: T) -> T {
    let k2 = strike * strike;
    if lam.val() <= 1e-18 {
        // Pure linear variance W = q0 + ell * xi (degenerate a == 0 or constant slope).
        if ell.val().abs() <= 1e-18 {
            return (strike - q0.max_val(T::zero()).sqrt()).max_val(T::zero());
        }
        let xi_k = (k2 - q0) / ell;
        let rule = gauss_legendre(32);
        let (a_xi, b_xi) = if ell.val() > 0.0 {
            let lo = (-q0 / ell).max_val(T::from_f64(-10.0));
            (lo, xi_k.min_val(T::from_f64(10.0)))
        } else {
            let hi = (-q0 / ell).min_val(T::from_f64(10.0));
            (xi_k.max_val(T::from_f64(-10.0)), hi)
        };
        if b_xi.val() <= a_xi.val() {
            return T::zero();
        }
        let mid = (a_xi + b_xi) * 0.5;
        let half = (b_xi - a_xi) * 0.5;
        let mut sum = T::zero();
        for (&xn, &wn) in rule.nodes().iter().zip(rule.weights().iter()) {
            let xi = mid + half * xn;
            let w_val = (q0 + ell * xi).max_val(T::zero());
            sum += (strike - w_val.sqrt()) * xi.norm_pdf() * wn;
        }
        return (sum * half).max_val(T::zero());
    }

    // Vertex xi_v = -ell / (2 * lam), minimum value w_min = q0 - ell^2 / (4 * lam) >= c >= 0.
    let xi_v = -ell / (lam * 2.0);
    let w_min = q0 - ell * ell / (lam * 4.0);
    let excess = k2 - w_min;
    if excess.val() <= 0.0 {
        return T::zero();
    }
    let radius = (excess / lam).sqrt();
    let xi_lo = (xi_v - radius).max_val(T::from_f64(-10.0));
    let xi_hi = (xi_v + radius).min_val(T::from_f64(10.0));
    if xi_hi.val() <= xi_lo.val() {
        return T::zero();
    }

    // Split at vertex xi_v so sqrt(W(xi)) is C^infinity on each half even when w_min == 0.
    let rule = gauss_legendre(32);
    let integrate_seg = |a_s: T, b_s: T| -> T {
        if b_s.val() <= a_s.val() {
            return T::zero();
        }
        let mid = (a_s + b_s) * 0.5;
        let half = (b_s - a_s) * 0.5;
        let mut acc = T::zero();
        for (&xn, &wn) in rule.nodes().iter().zip(rule.weights().iter()) {
            let xi = mid + half * xn;
            let d = xi - xi_v;
            let w_val = (w_min + lam * d * d).max_val(T::zero());
            acc += (strike - w_val.sqrt()) * xi.norm_pdf() * wn;
        }
        acc * half
    };

    let split_v = xi_v.max_val(xi_lo).min_val(xi_hi);
    (integrate_seg(xi_lo, split_v) + integrate_seg(split_v, xi_hi)).max_val(T::zero())
}

/// Exact multi-factor VIX call $\mathbb{E}[(\sqrt{W} - K)_+]$ via the split Imhof–Fresnel integral
/// with $O(u^{-2 - r/2})$ tail decay and branch-cut-free $L D L^\top$ characteristic function.
#[allow(clippy::too_many_arguments)]
fn exact_vix_call_imhof<T: Real>(
    q0: T,
    ell: &[T],
    q_mat: &[T],
    r: usize,
    strike: T,
    vix_future: T,
    floor_c: T,
    lag_nodes: &[f64],
    lag_weights: &[f64],
) -> T {
    if strike.val() * strike.val() <= floor_c.val() {
        return (vix_future - strike).max_val(T::zero());
    }
    let k_val = strike.val().max(1e-8);
    let u_star = 4.0 / (k_val * k_val);
    let sqrt_u_star = u_star.sqrt();
    let e_neg_i_pi4 = Complex::from_f64(FRAC_PI_4.cos(), -FRAC_PI_4.sin());
    let half_sqrt_pi = 0.5 * PI.sqrt();

    // 1. Compact low-frequency integral on t in [0, sqrt(u_star)] with u = t^2, du = 2*t dt.
    let gl32 = gauss_legendre(32);
    let mut low_int = T::zero();
    for (&xn, &wn) in gl32.nodes().iter().zip(gl32.weights().iter()) {
        let t = 0.5 * sqrt_u_star * (xn + 1.0);
        let wt = 0.5 * sqrt_u_star * wn;
        let u = t * t;
        let psi = quad_form_cf_imhof(q0, ell, q_mat, r, u);
        let c_k = fresnel_c_small(strike, u);
        let term1 = (psi - Complex::one()) * e_neg_i_pi4 * T::from_f64(half_sqrt_pi / t);
        let term2 = psi * c_k;
        // 2 * t * Im[(term1 - term2) / t^2] = 2 * Im[term1 - term2] / t.
        low_int += (term1.im - term2.im) * (2.0 * wt / t);
    }

    // 2. High-frequency tail integral on [u_star, +inf) over geometric panels [a, 2a].
    let mut tail_int = T::zero();
    let mut panel_lo = u_star;
    for panel_idx in 0..22 {
        let panel_hi = panel_lo * 2.0;
        let mid = 0.5 * (panel_lo + panel_hi);
        let half = 0.5 * (panel_hi - panel_lo);
        let mut p_sum = T::zero();
        let mut p_abs = 0.0_f64;
        for (&xn, &wn) in gl32.nodes().iter().zip(gl32.weights().iter()) {
            let u = mid + half * xn;
            let psi = quad_form_cf_imhof(q0, ell, q_mat, r, u);
            let t_k = fresnel_tail_steepest(strike, u, lag_nodes, lag_weights);
            let val = (psi * t_k).im / u;
            p_abs = p_abs.max(val.val().abs());
            p_sum += val * wn;
        }
        let contrib = p_sum * half;
        tail_int += contrib;
        if panel_idx >= 4 && p_abs * (panel_hi - panel_lo) < 1e-13 * (1.0 + k_val) {
            break;
        }
        panel_lo = panel_hi;
    }

    let raw = -strike * 0.5
        + T::from_f64(1.0 / (2.0 * PI * u_star).sqrt())
        + (low_int + tail_int) * FRAC_1_PI;
    let intrinsic = (vix_future - strike).max_val(T::zero());
    raw.max_val(intrinsic)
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
