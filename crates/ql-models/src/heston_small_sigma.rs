//! Small-vol-of-vol $O(\sigma_v^2)$ Taylor expansion of a single Heston Riccati step
//! (`QuantLib::detail::hestonSmallSigmaStep`, `#3021` / `156c70ecb`) plus analytic
//! Heston and risk-neutral PDF/CDF engines.
//!
//! Formulated strictly in bounded $e^{-\kappa\tau} \in (0, 1]$ for $|\kappa\tau| \ge 0.5$
//! and an exact coupled linear-ODE power series for $|\kappa\tau| < 0.5$, avoiding both
//! $0 / \sigma_v^2$ cancellation as $\sigma_v \to 0$ and $e^{+2\kappa\tau}$ overflow as
//! $\kappa\tau \to \infty$, while preserving smooth `f64`, `Dual`, `Dual2`, and `TapeVar`
//! derivatives all the way down to $\sigma_v = 0$ and $\kappa = 0$.

use crate::cos::{CosMarket, heston_gaussian, log_moneyness};
use crate::{Complex, HestonParams, ModelsError};
use ql_ad::Real;
use ql_math::quadrature::{GaussLegendreRule, gauss_legendre};

/// Single-segment Heston Riccati step `(D_new, C_inc)` accurate to $O(\sigma_v^2)$ as
/// $\sigma_v \to 0$, matching `QuantLib::detail::hestonSmallSigmaStep` (`#3021`) for
/// $|\kappa\tau| \ge 0.5$ and seamlessly continuing across $\kappa\tau \to 0$ via the
/// exact Taylor series of the $O(\sigma_v^2)$ perturbation ODEs.
pub fn heston_small_sigma_step<T: Real>(
    kappa: T,
    theta: T,
    sigma_v: T,
    rho: T,
    tau: T,
    z: Complex<T>,
    d_prev: Complex<T>,
) -> (Complex<T>, Complex<T>) {
    let i = Complex::i();
    let kt = kappa * tau;
    if crate::cos::passive_zero(sigma_v) {
        let (initial, drift) = crate::heston::mean_reverting_weights(kt);
        let forcing = (z * z + i * z) * (tau * -0.5);
        return (
            d_prev * (-kt).exp() + forcing * initial,
            (forcing * drift - d_prev * (-kt).exp_m1()) * theta,
        );
    }

    if kt.val() < 0.5 && kt.val() > -0.5 {
        // Exact Taylor integration of the O(sigma_v^2) perturbation ODE system:
        //   D_0' = b_0 - kappa * D_0,                D_0(0) = d_prev
        //   D_1' = j * D_0 - kappa * D_1,            D_1(0) = 0
        //   D_2' = j * D_1 + 0.5 * D_0^2 - kappa*D_2, D_2(0) = 0
        // with b_0 = -0.5 * (z^2 + i*z), j = i * rho * z.
        // At |kappa * tau| <= 0.5, 28 terms reach < 1.3e-38 truncation error.
        const TERMS: usize = 29;
        let b0 = -(z * z + i * z) * T::from_f64(0.5);
        let j = i * z * rho;

        let mut a = [Complex::zero(); TERMS];
        let mut c = [Complex::zero(); TERMS];
        let mut e = [Complex::zero(); TERMS];

        a[0] = d_prev;
        a[1] = (b0 - a[0] * kappa) * tau;
        for n in 1..(TERMS - 1) {
            a[n + 1] = -a[n] * (kt / T::from_f64((n + 1) as f64));
        }

        for n in 0..(TERMS - 1) {
            let scale = tau / T::from_f64((n + 1) as f64);
            c[n + 1] = (j * a[n] - c[n] * kappa) * scale;
            let mut sq = Complex::zero();
            for m in 0..=n {
                sq = sq + a[m] * a[n - m];
            }
            e[n + 1] = (j * c[n] + sq * T::from_f64(0.5) - e[n] * kappa) * scale;
        }

        let sig2 = sigma_v * sigma_v;
        let mut d_new = Complex::zero();
        let mut integral = Complex::zero();
        for n in 0..TERMS {
            let coeff = a[n] + c[n] * sigma_v + e[n] * sig2;
            d_new = d_new + coeff;
            integral = integral + coeff / T::from_f64((n + 1) as f64);
        }
        return (d_new, integral * (kappa * theta * tau));
    }

    // Exact bounded exp(-kappa * tau) closed form matching QuantLib::detail::hestonSmallSigmaStep.
    let emkt_r = (-kt).exp();
    let emkt = Complex::from_real(emkt_r);
    let emkt2 = Complex::from_real(emkt_r * emkt_r);

    let kappa2_r = kappa * kappa;
    let kappa3_r = kappa2_r * kappa;
    let inv_kappa3_r = T::one() / kappa3_r;
    let inv_kappa3 = Complex::from_real(inv_kappa3_r);
    let kappa2 = Complex::from_real(kappa2_r);
    let kappa3 = Complex::from_real(kappa3_r);

    let sigma2_r = sigma_v * sigma_v;
    let sigma2 = Complex::from_real(sigma2_r);
    let rho2_r = rho * rho;
    let tau2_r = tau * tau;

    let t2 = d_prev * (emkt_r * kappa3_r);
    let zpi = z + i;
    let t5 = zpi * z;
    let t6 = t5 * kappa2_r;
    let t7 = t5 * emkt_r;
    let t8 = t7 * kappa2_r;
    let t9 = i * z;
    let t10 = t9 - T::one();
    let t11 = t10 * z;
    let t12 = t11 * emkt_r;
    let t13 = i * d_prev;
    let t14 = t13 * T::from_f64(2.0);
    let t15 = Complex::from_real(emkt_r * kappa2_r);
    let t16 = t14 * (emkt_r * kappa2_r * tau);
    let t17 = z * tau;
    let t18 = Complex::from_real(emkt_r * kappa);
    let t19 = z * (kappa * rho * sigma_v);
    let t21 = z * z;
    let four_rho2 = rho2_r * T::from_f64(4.0);
    let t23 = Complex::from_real(four_rho2);
    let t24 = z * four_rho2 + zpi;
    let t25 = d_prev * T::from_f64(2.0);
    let t26 = t25 * kappa;
    let t27 = t26 + t5;
    let t29 = t2 * tau2_r;
    let t31 = t27 * emkt2;
    let t32 = -t24 * z + t26;
    let t33 = d_prev * z;
    let t34 = t33 * T::from_f64(2.0);
    let t35 = t21 * z;
    let t36 = t35 * tau;
    let t37 = t36 * rho2_r;
    let t38 = t21 * tau;
    let t39 = i * t38;
    let t40 = t39 * T::from_f64(2.0);
    let t41 = -t36 - t40;
    let t42 = z * T::from_f64(2.0);
    let t43 = i * t17;
    let t44 = t14 + t17;
    let t45 = d_prev * d_prev;
    let t46_r = kappa2_r * T::from_f64(4.0);
    let t47 = t45 * t46_r;
    let t48 = t21 + t9 * T::from_f64(2.0) - T::one();
    let t49 = t21 * rho2_r;
    let t50 = t9 * rho2_r;
    let t51 = t21 * T::from_f64(4.0);
    let t52 = d_prev * four_rho2;
    let t53_r = rho2_r * tau2_r;

    let d_inner_sig2 = t26 * t32 * emkt_r
        - t15 * t17 * (t14 + t39 * rho2_r + t34 + t37) * T::from_f64(2.0)
        + t18 * t42 * (t13 + t17 - t40 * rho2_r + t23 * t33 + t33 - t37 * T::from_f64(2.0) + t41)
        - t21 * t29 * four_rho2
        + t21 * t24 * zpi
        - t26 * t31
        + t27 * t7
        - t31 * t5
        + t32 * t7;

    let d_new = inv_kappa3
        * (t19 * (t10 * t17 * t18 - t11 + t12 + t16) * T::from_f64(0.5)
            + t2
            + sigma2 * d_inner_sig2 * T::from_f64(0.125)
            - t6 * T::from_f64(0.5)
            + t8 * T::from_f64(0.5));

    let z4 = t21 * t21;
    let c_inner_sig2 = d_prev * t5 * (emkt2 * (kappa * T::from_f64(4.0)))
        + (t14 * t17 + t25 * t38 + i * t35 * t53_r + t38 * t52 - t45 * T::from_f64(2.0)
            + z4 * t53_r)
            * (emkt_r * t46_r)
        + emkt * t51 * (t48 + t49 * T::from_f64(6.0) + t50 * T::from_f64(6.0))
        - t42
            * (t33 * (rho2_r * T::from_f64(8.0)) - t36 * four_rho2 - t39 * four_rho2
                + t34
                + t41
                + t44)
            * kappa
        + t18
            * t51
            * (t38 * four_rho2 + t43 * four_rho2 + t38 + t43 * T::from_f64(2.0) + t52
                - Complex::from_real(tau))
        + t21 * emkt2 * t48
        - t21
            * (t21 * T::from_f64(5.0)
                + t49 * T::from_f64(24.0)
                + t50 * T::from_f64(24.0)
                + t9 * T::from_f64(10.0)
                - T::from_f64(5.0))
        + t29 * t49 * T::from_f64(8.0)
        + emkt2 * t47
        + t47;

    let c_inc = Complex::from_real(-T::from_f64(0.0625) * inv_kappa3_r * theta)
        * (kappa3 * (-t25 + t38 + t43) * T::from_f64(8.0)
            + t19
                * (-(t44 - t39) * kappa - t11 * T::from_f64(2.0)
                    + t12 * T::from_f64(2.0)
                    + t16
                    + t18 * (t14 - t17 + t39))
                * T::from_f64(8.0)
            + t2 * T::from_f64(16.0)
            - sigma2 * c_inner_sig2
            - t6 * T::from_f64(8.0)
            + t8 * T::from_f64(8.0));

    let _ = kappa2;
    (d_new, c_inc)
}

/// Checked entry point for [`heston_small_sigma_step`] validating finite inputs and
/// nonnegative time/variance speeds, rolling back any active AD tape on error.
pub fn try_heston_small_sigma_step<T: Real>(
    kappa: T,
    theta: T,
    sigma_v: T,
    rho: T,
    tau: T,
    z: Complex<T>,
    d_prev: Complex<T>,
) -> Result<(Complex<T>, Complex<T>), ModelsError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [
            kappa, theta, sigma_v, rho, tau, z.re, z.im, d_prev.re, d_prev.im,
        ]
        .iter()
        .any(|v| !v.all_lanes_finite())
            || kappa.val() < 0.0
            || theta.val() < 0.0
            || sigma_v.val() < 0.0
            || tau.val() < 0.0
            || rho.val().abs() > 1.0
        {
            return Err(ModelsError::InvalidInput(
                "invalid Heston small-sigma Riccati step parameters",
            ));
        }
        let (d, c) = heston_small_sigma_step(kappa, theta, sigma_v, rho, tau, z, d_prev);
        if ![d.re, d.im, c.re, c.im].iter().all(Real::all_lanes_finite) {
            return Err(ModelsError::InvalidInput(
                "non-finite Heston small-sigma Riccati step",
            ));
        }
        Ok((d, c))
    })
}

// Building a Gauss-Legendre rule is quadratic in its order.
pub(crate) fn checked_heston_rule(order: usize) -> Result<GaussLegendreRule, ModelsError> {
    if order > 8192 {
        return Err(ModelsError::InvalidInput(
            "Heston quadrature order exceeds 8192",
        ));
    }
    Ok(gauss_legendre(order))
}

// Lewis inversion with the two discounted cash legs and a Gaussian control.
pub(crate) fn lewis_price<T: Real>(
    market: CosMarket<T>,
    strike: T,
    mean_var: T,
    rule: &GaussLegendreRule,
    phi: impl Fn(Complex<T>) -> Complex<T>,
) -> T {
    let (asset, cash, _) = market.prepaid(strike);
    if !asset.all_lanes_finite() || !cash.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    let std_dev = mean_var.sqrt();
    let bs = market.gaussian(strike, std_dev);
    let log_fk = market.log_fk(strike);
    let scale = if std_dev.val() > 0. {
        12.0 / std_dev.val()
    } else {
        240.
    };
    let mut integral = T::zero();
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
        let one_minus = 1.0 - node;
        if one_minus <= 1e-15 {
            continue;
        }
        let u_val = scale * (1.0 + node) / one_minus;
        let jac = 2.0 * scale / (one_minus * one_minus);
        let u = T::from_f64(u_val);
        let z = Complex::new(u, T::from_f64(-0.5));
        if u_val > 1e140 {
            // Integrate in reciprocal frequency units before forming u².
            let phi_bs = (-(mean_var * u * u + mean_var * 0.25) * 0.5).exp();
            let d = 1. / u_val;
            let coeff = ((weight * jac) * d) * d / (1. + d * d * 0.25);
            let z = (Complex::from_real(phi_bs) - phi(z)) * T::from_f64(coeff);
            integral += crate::cos::weighted_projection(z, u * log_fk);
            continue;
        }
        let u2_qtr = u_val * u_val + 0.25;
        let phi_bs = (-mean_var * T::from_f64(0.5 * u2_qtr)).exp();
        let phi_h = phi(z);
        let diff = Complex::from_real(phi_bs) - phi_h;
        let phase = Complex::new(T::zero(), u * log_fk).exp();
        let integrand = (phase * diff).re / T::from_f64(u2_qtr);
        integral += integrand * T::from_f64(weight * jac);
    }

    // Both payoffs have the same Fourier correction. Form the
    // geometric mean without squaring the cash scale.
    bs + asset.sqrt() * cash.sqrt() * (integral * std::f64::consts::FRAC_1_PI)
}

/// Analytic Heston European option engine using Andersen–Piterbarg / Lewis
/// (`z = u - i/2`) Black–Scholes control-variate quadrature, wired to
/// [`heston_small_sigma_step`] for small vol-of-vol (`QuantLib::AnalyticHestonEngine`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AnalyticHestonEngine {
    pub quadrature_order: usize,
}

impl Default for AnalyticHestonEngine {
    fn default() -> Self {
        Self {
            quadrature_order: 144,
        }
    }
}

impl AnalyticHestonEngine {
    pub fn new(quadrature_order: usize) -> Self {
        Self {
            quadrature_order: quadrature_order.max(32),
        }
    }

    /// Normalized zero-drift characteristic function `chF(z, tau)` matching
    /// `QuantLib::AnalyticHestonEngine::chF(z, tau)`.
    pub fn char_func_zero_rate<T: Real>(
        &self,
        params: &HestonParams<T>,
        z: Complex<T>,
        tau: T,
    ) -> Complex<T> {
        params.char_func_unit_spot(z, T::zero(), T::zero(), tau)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_price<T: Real>(
        &self,
        params: &HestonParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [spot, strike, rate, div, expiry]
                .iter()
                .any(|v| !v.all_lanes_finite())
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || expiry.val() < 0.0
                || !params.is_valid()
            {
                return Err(ModelsError::InvalidInput(
                    "invalid inputs to AnalyticHestonEngine::try_price",
                ));
            }
            let check = |value: T| {
                value
                    .all_lanes_finite()
                    .then_some(value)
                    .ok_or(ModelsError::InvalidInput(
                        "non-finite analytic Heston price or sensitivity",
                    ))
            };
            let market = CosMarket::new(spot, rate, div, expiry, is_call);
            if let Some(price) = heston_gaussian(params, market) {
                return check(price(strike));
            }
            let mean_var = params.average_variance(expiry) * expiry;
            let rule = checked_heston_rule(self.quadrature_order.max(32))?;
            check(lewis_price(market, strike, mean_var, &rule, |z| {
                params.char_func_unit_spot(z, T::zero(), T::zero(), expiry)
            }))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        &self,
        params: &HestonParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        self.try_price(params, spot, strike, rate, div, expiry, is_call)
            .expect("valid AnalyticHestonEngine pricing inputs")
    }
}

/// Risk-neutral log-spot density, CDF, and vanilla/digital pricing under Heston,
/// matching `QuantLib::HestonRNDCalculator` & `QuantLib::AnalyticPDFHestonEngine`
/// (`#3021` small-sigma safe).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AnalyticPdfHestonEngine {
    pub quadrature_order: usize,
}

impl Default for AnalyticPdfHestonEngine {
    fn default() -> Self {
        Self {
            quadrature_order: 160,
        }
    }
}

impl AnalyticPdfHestonEngine {
    pub fn new(quadrature_order: usize) -> Self {
        Self {
            quadrature_order: quadrature_order.max(48),
        }
    }

    // PDF and Gil-Pelaez CDF inversion use the same Gaussian control and
    // Fourier samples. Only the inversion weight and final bounds differ.
    fn invert<T: Real>(
        &self,
        params: &HestonParams<T>,
        x_rel: T,
        expiry: T,
        cdf: bool,
    ) -> Result<T, ModelsError> {
        let mean_var = params.average_variance(expiry) * expiry;
        if !mean_var.all_lanes_finite() || mean_var.val() <= 0. || !x_rel.all_lanes_finite() {
            return Err(ModelsError::InvalidInput(
                "Heston density requires positive integrated variance and finite log-moneyness",
            ));
        }
        let gaussian = crate::cos::passive_zero(params.sigma_v);
        let std_dev = mean_var.sqrt();
        let z = (x_rel + mean_var * 0.5) / std_dev;
        let mut raw = if cdf {
            z.norm_cdf()
        } else {
            z.norm_pdf() / std_dev
        };
        if !gaussian {
            let rule = checked_heston_rule(self.quadrature_order.max(48))?;
            let scale = 12.0 / std_dev.val();
            let mut corr = T::zero();
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let one_minus = 1.0 - node;
                if one_minus <= 1e-15 {
                    continue;
                }
                let u_val = scale * (1.0 + node) / one_minus;
                if cdf && u_val <= 1e-15 {
                    continue;
                }
                let jac = 2.0 * scale / (one_minus * one_minus);
                let u = T::from_f64(u_val);
                let phi_h =
                    params.char_func_unit_spot(Complex::from_real(u), T::zero(), T::zero(), expiry);
                let phi_g = Complex::new(
                    -mean_var * T::from_f64(0.5 * u_val * u_val),
                    -mean_var * (u * T::from_f64(0.5)),
                )
                .exp();
                let phase = Complex::new(T::zero(), -u * x_rel).exp();
                let delta = (phi_h - phi_g) * phase;
                let integrand = if cdf { -delta.im / u } else { delta.re };
                corr += integrand * T::from_f64(weight * jac);
            }
            raw += corr / T::from_f64(std::f64::consts::PI);
        }
        if !raw.all_lanes_finite() {
            return Err(ModelsError::InvalidInput(
                "non-finite Heston distribution value",
            ));
        }
        let positive = raw.max_val(T::zero());
        Ok(if cdf {
            positive.min_val(T::one())
        } else {
            positive
        })
    }

    /// Risk-neutral density of $X_T = \ln S_T$ evaluated at `x = ln(S_T)`.
    /// A deterministic terminal spot has no Lebesgue density.
    pub fn try_log_spot_pdf<T: Real>(
        &self,
        params: &HestonParams<T>,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        x: T,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [spot, rate, div, expiry, x]
                .iter()
                .any(|v| !v.all_lanes_finite())
                || spot.val() <= 0.0
                || expiry.val() <= 0.0
                || !params.is_valid()
            {
                return Err(ModelsError::InvalidInput(
                    "invalid inputs to AnalyticPdfHestonEngine::try_log_spot_pdf",
                ));
            }
            let x_rel = x - spot.ln() - (rate - div) * expiry;
            self.invert(params, x_rel, expiry, false)
        })
    }

    /// Cumulative distribution function $\mathbb{Q}(S_T \le K)$ at strike `K > 0`.
    pub fn try_cdf<T: Real>(
        &self,
        params: &HestonParams<T>,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        strike: T,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [spot, rate, div, expiry, strike]
                .iter()
                .any(|v| !v.all_lanes_finite())
                || strike.val() <= 0.0
                || spot.val() <= 0.0
                || expiry.val() <= 0.0
                || !params.is_valid()
            {
                return Err(ModelsError::InvalidInput(
                    "invalid inputs to AnalyticPdfHestonEngine::try_cdf",
                ));
            }
            let carry = (rate - div) * expiry;
            let x_rel = log_moneyness(strike, spot) - carry;
            if crate::cos::zero_variance(params) {
                let forward = spot.val() * carry.val().exp();
                let gap = if forward.is_normal() {
                    strike.val() - forward
                } else {
                    x_rel.val()
                };
                if !gap.is_finite() || (gap == 0. && x_rel.has_nonzero_derivative_lanes()) {
                    return Err(ModelsError::InvalidInput(
                        "undefined Heston CDF at the atom or non-finite carry",
                    ));
                }
                return Ok(if gap >= 0. { T::one() } else { T::zero() });
            }
            self.invert(params, x_rel, expiry, true)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_price_vanilla<T: Real>(
        &self,
        params: &HestonParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        AnalyticHestonEngine::new(self.quadrature_order)
            .try_price(params, spot, strike, rate, div, expiry, is_call)
    }
}
