//! Explicit 1F/2F Cheyette local volatility and swaption density calibration,
//! randomized Hull-White (`rHW`) swaption smile and Fokker-Planck dynamics,
//! and affine backward-looking and term-basis RFR caplets.

use crate::capfloor::RatesError;
use crate::g2::{decay_ratio, integrated_decay_square};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::{PhiloxRng, brent_solve, levenberg_marquardt, sample_moments::AntitheticStats};
use ql_vol::bachelier_price;

// ---------------------------------------------------------------------------
// Internal complex & special-function helpers over `T: Real`
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq)]
struct Cplx<T: Real> {
    re: T,
    im: T,
}

impl<T: Real> Cplx<T> {
    #[inline]
    fn one() -> Self {
        Self {
            re: T::one(),
            im: T::zero(),
        }
    }

    #[inline]
    fn from_real(re: T) -> Self {
        Self { re, im: T::zero() }
    }

    #[inline]
    fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    fn scale(self, s: T) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    fn scale_f64(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let den = rhs.norm_sq();
        Self {
            re: (self.re * rhs.re + self.im * rhs.im) / den,
            im: (self.im * rhs.re - self.re * rhs.im) / den,
        }
    }

    #[inline]
    fn exp(self) -> Self {
        let r = self.re.exp();
        Self {
            re: r * self.im.cos(),
            im: r * self.im.sin(),
        }
    }

    /// Principal square root on the cut plane `C \ (-inf, 0]` (`re > 0` or `im != 0`),
    /// smooth across `im = 0` when `re > 0`.
    #[inline]
    fn sqrt_cut_plane(self) -> Self {
        let r = self.norm_sq().sqrt();
        let w_re = ((r + self.re) * 0.5).sqrt();
        let w_im = self.im / (w_re * 2.0);
        Self { re: w_re, im: w_im }
    }

    /// Principal logarithm on the cut plane `C \ (-inf, 0]` via half-angle `atan`.
    #[inline]
    fn ln_cut_plane(self) -> Self {
        let r2 = self.norm_sq();
        let r = r2.sqrt();
        let arg = (self.im / (r + self.re)).atan() * 2.0;
        Self {
            re: r2.ln() * 0.5,
            im: arg,
        }
    }
}

/// Evaluates `(1 - exp(-z)) / z` on `C` with a 16-term Maclaurin series near `z = 0`.
#[inline]
fn cplx_decay_ratio<T: Real>(z: Cplx<T>) -> Cplx<T> {
    let mag_sq = z.re.val() * z.re.val() + z.im.val() * z.im.val();
    if mag_sq <= 0.04 {
        let mut p = Cplx::one();
        for k in (2..=18).rev() {
            p = Cplx::one().sub(z.mul(p).scale_f64(1.0 / k as f64));
        }
        p
    } else {
        let one_minus_exp = Cplx::one().sub(Cplx::new(-z.re, -z.im).exp());
        one_minus_exp.div(z)
    }
}

/// Evaluates `ln(1 + w) / w` on `C \ (-inf, -1]` with a Maclaurin series near `w = 0`.
#[inline]
fn cplx_log1p_over_x<T: Real>(w: Cplx<T>) -> Cplx<T> {
    let mag_sq = w.re.val() * w.re.val() + w.im.val() * w.im.val();
    if mag_sq <= 1e-4 {
        let mut p = Cplx::from_real(T::from_f64(-1.0 / 16.0));
        for k in (1..16).rev() {
            let c = if k % 2 == 0 {
                -1.0 / k as f64
            } else {
                1.0 / k as f64
            };
            p = w.mul(p).add(Cplx::from_real(T::from_f64(c)));
        }
        p
    } else {
        Cplx::one().add(w).ln_cut_plane().div(w)
    }
}

#[inline]
fn b_factor_ad<T: Real>(theta: T, tau: f64) -> T {
    if tau <= 0.0 {
        return T::zero();
    }
    decay_ratio(theta * tau) * tau
}

// ---------------------------------------------------------------------------
// 1. Exact 1F & 2F Cheyette 3rd-Order Local Volatility & Swaption Density
//    (Gairat, Gorovoy & Shcherbakov, arXiv:2506.23876v3)
// ---------------------------------------------------------------------------

/// Exact 1-factor Cheyette 3rd-order local variance `sigma^2(T, k)` (Gairat, Gorovoy &
/// Shcherbakov Eq. 12 & Eq. 32), retaining the unscaled `+(dw_dk)^3` third-order term.
pub fn explicit_cheyette_1f_local_variance_exact<T: Real>(
    mu: T,
    k: T,
    w: T,
    dw_dt: T,
    dw_dk: T,
    d2w_dk2: T,
) -> Result<T, RatesError> {
    TapeScope::rollback_on_err(|| {
        if ![mu, k, w, dw_dt, dw_dk, d2w_dk2]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(RatesError::InvalidInput(
                "non-finite inputs in Cheyette 1F local variance".into(),
            ));
        }
        if w.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "total variance w must be strictly positive".into(),
            ));
        }
        let two_w = w * 2.0;
        let alpha = T::one() - (k * dw_dk) / two_w;
        let den = alpha * alpha + (d2w_dk2 - (dw_dk * dw_dk) / two_w) * 0.5;
        if !den.all_lanes_finite() || den.val() <= 1e-14 {
            return Err(RatesError::InvalidInput(
                "non-positive Durrleman denominator in Cheyette local variance".into(),
            ));
        }
        let num = dw_dt + (mu * 2.0 + dw_dk) * w * alpha;
        let sigma_sq = num / den + dw_dk * dw_dk * dw_dk;
        if !sigma_sq.all_lanes_finite() || sigma_sq.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "negative Cheyette local variance indicates calendar or butterfly arbitrage".into(),
            ));
        }
        Ok(sigma_sq)
    })
}

/// Two-factor Cheyette projection parameters for explicit local volatility and
/// Breeden-Litzenberger swaption density calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Cheyette2FLocalVol<T: Real = f64> {
    pub mu1: T,
    pub mu2: T,
    pub sigma1: T,
    pub sigma2: T,
    pub rho: T,
}

/// Projected 2-factor Cheyette local-volatility quantities at `(T, k)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Cheyette2FLocalVolReport<T: Real = f64> {
    pub mu_eff: T,
    pub conditional_y: T,
    pub total_local_variance: T,
}

impl<T: Real> Cheyette2FLocalVol<T> {
    /// Builds a degenerate 1-factor instance (`sigma2 = 0`, `rho = 0`).
    pub fn from_1f(mu: T, sigma: T) -> Self {
        Self {
            mu1: mu,
            mu2: mu,
            sigma1: sigma,
            sigma2: T::zero(),
            rho: T::zero(),
        }
    }

    /// Validates parameter finiteness, correlation bounds, and positive instantaneous variance.
    pub fn validate(&self) -> Result<(), RatesError> {
        TapeScope::rollback_on_err(|| {
            if ![self.mu1, self.mu2, self.sigma1, self.sigma2, self.rho]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(RatesError::InvalidInput(
                    "non-finite Cheyette2FLocalVol parameters".into(),
                ));
            }
            if self.sigma1.val() < 0.0 || self.sigma2.val() < 0.0 {
                return Err(RatesError::InvalidInput(
                    "Cheyette2FLocalVol factor volatilities must be non-negative".into(),
                ));
            }
            if self.rho.val() <= -1.0 || self.rho.val() >= 1.0 {
                return Err(RatesError::InvalidInput(
                    "Cheyette2FLocalVol correlation rho must lie in (-1, 1)".into(),
                ));
            }
            let inst_var = self.sigma1 * self.sigma1
                + self.sigma2 * self.sigma2
                + self.rho * self.sigma1 * self.sigma2 * 2.0;
            if !inst_var.all_lanes_finite() || inst_var.val() <= 0.0 {
                return Err(RatesError::InvalidInput(
                    "Cheyette2FLocalVol instantaneous total variance must be positive".into(),
                ));
            }
            Ok(())
        })
    }

    fn kernel_components(&self, maturity: f64) -> Result<(T, T, T), RatesError> {
        self.validate()?;
        if !maturity.is_finite() || maturity < 0.0 {
            return Err(RatesError::InvalidInput(
                "Cheyette2FLocalVol maturity must be finite and non-negative".into(),
            ));
        }
        let v1_bar = self.sigma1 * self.sigma1 * decay_ratio(self.mu1 * (2.0 * maturity));
        let v2_bar = self.sigma2 * self.sigma2 * decay_ratio(self.mu2 * (2.0 * maturity));
        let v12_bar = self.sigma1 * self.sigma2 * decay_ratio((self.mu1 + self.mu2) * maturity);
        Ok((v1_bar, v2_bar, v12_bar))
    }

    /// Baseline Gaussian total variance `V_0(T) = int_0^T (v_1 + v_2 + 2*rho*v_12) dt`.
    pub fn baseline_total_variance(&self, maturity: f64) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            let (v1_bar, v2_bar, v12_bar) = self.kernel_components(maturity)?;
            let denom_bar = v1_bar + v2_bar + self.rho * v12_bar * 2.0;
            if denom_bar.val() <= 0.0 {
                return Err(RatesError::InvalidInput(
                    "non-positive 2F Cheyette integrated variance".into(),
                ));
            }
            Ok(denom_bar * maturity)
        })
    }

    /// Effective 2-factor mean reversion `mu_eff(T)` projecting `(X_1, X_2)` onto `X_T = X_1 + X_2`.
    pub fn effective_mean_reversion(&self, maturity: f64) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            let (v1_bar, v2_bar, v12_bar) = self.kernel_components(maturity)?;
            let denom_bar = v1_bar + v2_bar + self.rho * v12_bar * 2.0;
            if !denom_bar.all_lanes_finite() || denom_bar.val() <= 1e-16 {
                return Err(RatesError::InvalidInput(
                    "singular 2F Cheyette variance denominator".into(),
                ));
            }
            let num_bar =
                self.mu1 * v1_bar + self.mu2 * v2_bar + self.rho * (self.mu1 + self.mu2) * v12_bar;
            Ok(num_bar / denom_bar)
        })
    }

    /// Conditional auxiliary variance state `y_bar(T, x) = w(T, x) + 0.5 * (dw_dx)^2`.
    #[inline]
    pub fn conditional_auxiliary_y(w: T, dw_dx: T) -> T {
        w + dw_dx * dw_dx * 0.5
    }
}

/// Computes effective 2-factor mean reversion `mu_eff(T)`, conditional `y_bar(T, k)`,
/// and exact 3rd-order projected local variance `sigma_tot^2(T, k)`.
pub fn explicit_cheyette_2f_local_variance<T: Real>(
    model: &Cheyette2FLocalVol<T>,
    maturity: f64,
    k: T,
    w: T,
    dw_dt: T,
    dw_dk: T,
    d2w_dk2: T,
) -> Result<Cheyette2FLocalVolReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        let mu_eff = model.effective_mean_reversion(maturity)?;
        let conditional_y = Cheyette2FLocalVol::conditional_auxiliary_y(w, dw_dk);
        let total_local_variance =
            explicit_cheyette_1f_local_variance_exact(mu_eff, k, w, dw_dt, dw_dk, d2w_dk2)?;
        Ok(Cheyette2FLocalVolReport {
            mu_eff,
            conditional_y,
            total_local_variance,
        })
    })
}

/// Arbitrage-free Bachelier (`beta = 0`) SABR swaption smile for analytical
/// Breeden-Litzenberger swap-rate density evaluation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CheyetteBachelierSabrSmile<T: Real = f64> {
    pub alpha: T,
    pub rho: T,
    pub nu: T,
}

impl<T: Real> CheyetteBachelierSabrSmile<T> {
    /// Validates Bachelier SABR smile parameters.
    pub fn validate(&self, expiry: f64) -> Result<(), RatesError> {
        if ![self.alpha, self.rho, self.nu]
            .iter()
            .all(Real::all_lanes_finite)
            || !expiry.is_finite()
            || expiry <= 0.0
        {
            return Err(RatesError::InvalidInput(
                "invalid Bachelier SABR smile or expiry".into(),
            ));
        }
        if self.alpha.val() <= 0.0 || self.nu.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "Bachelier SABR requires alpha > 0 and nu >= 0".into(),
            ));
        }
        if self.rho.val() <= -1.0 || self.rho.val() >= 1.0 {
            return Err(RatesError::InvalidInput(
                "Bachelier SABR rho must lie in (-1, 1)".into(),
            ));
        }
        let time_corr = 1.0
            + (2.0 - 3.0 * self.rho.val() * self.rho.val()) / 24.0 * self.nu.val().powi(2) * expiry;
        if time_corr <= 0.0 {
            return Err(RatesError::InvalidInput(
                "Bachelier SABR time-correction factor must be positive".into(),
            ));
        }
        Ok(())
    }

    /// Evaluates `(sigma_N(K), d_sigma_N/dK, d^2_sigma_N/dK^2)` smoothly across `K = S_0`.
    pub fn normal_vol_and_strike_derivatives(
        &self,
        forward: T,
        strike: T,
        expiry: f64,
    ) -> Result<(T, T, T), RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate(expiry)?;
            if !forward.all_lanes_finite() || !strike.all_lanes_finite() {
                return Err(RatesError::InvalidInput(
                    "non-finite forward or strike in Bachelier SABR smile".into(),
                ));
            }
            let c_time = T::one()
                + (T::from_f64(2.0) - self.rho * self.rho * 3.0)
                    * (self.nu * self.nu)
                    * (expiry / 24.0);
            let dk = strike - forward;
            let xi = (self.nu / self.alpha) * dk;
            // Evaluate h(xi) = chi_tilde(xi) / xi = int_0^1 (1 + 2*rho*xi*w + xi^2*w^2)^(-1/2) dw
            // near xi = 0 via 8-point Gauss-Legendre on [0, 1] (error < 1e-22 for |xi| <= 0.05),
            // and exact closed form away from xi = 0.
            let (g, dg, d2g) = if xi.val().abs() <= 0.05 {
                const GL8_U: [f64; 8] = [
                    0.019_855_071_751_231_884,
                    0.101_666_761_293_186_63,
                    0.237_233_795_041_835_5,
                    0.408_282_678_752_175_1,
                    0.591_717_321_247_825,
                    0.762_766_204_958_164_5,
                    0.898_333_238_706_813_4,
                    0.980_144_928_248_768_1,
                ];
                const GL8_W: [f64; 8] = [
                    0.050_614_268_145_188_13,
                    0.111_190_517_226_687_23,
                    0.156_853_322_938_943_64,
                    0.181_341_891_689_181,
                    0.181_341_891_689_181,
                    0.156_853_322_938_943_64,
                    0.111_190_517_226_687_23,
                    0.050_614_268_145_188_13,
                ];
                let mut h = T::zero();
                let mut dh = T::zero();
                let mut d2h = T::zero();
                for (&u, &wt) in GL8_U.iter().zip(GL8_W.iter()) {
                    let q = T::one() + (self.rho * 2.0 + xi * u) * (xi * u);
                    let inv_sqrt_q = T::one() / q.sqrt();
                    let inv_q = T::one() / q;
                    // dq/dxi = 2*u*(rho + u*xi), d^2q/dxi^2 = 2*u^2
                    let b = (self.rho + xi * u) * u;
                    let dh_term = -inv_sqrt_q * inv_q * b;
                    let d2h_term = inv_sqrt_q * inv_q * (inv_q * b * b * 3.0 - T::from_f64(u * u));
                    h += inv_sqrt_q * wt;
                    dh += dh_term * wt;
                    d2h += d2h_term * wt;
                }
                let g_val = T::one() / h;
                let dg_val = -dh * g_val * g_val;
                let d2g_val = (dh * dh * 2.0 - h * d2h) * g_val * g_val * g_val;
                (g_val, dg_val, d2g_val)
            } else {
                let q = T::one() + self.rho * xi * 2.0 + xi * xi;
                let r = q.sqrt();
                let chi = ((r + xi + self.rho) / (T::one() + self.rho)).ln();
                let dchi = T::one() / r;
                let d2chi = -(xi + self.rho) / (r * q);
                let inv_chi = T::one() / chi;
                let g_val = xi * inv_chi;
                let num1 = chi - xi * dchi;
                let dg_val = num1 * inv_chi * inv_chi;
                let d2g_val = (-xi * d2chi * chi - dchi * num1 * 2.0) * inv_chi * inv_chi * inv_chi;
                (g_val, dg_val, d2g_val)
            };
            let scale = self.alpha * c_time;
            let sigma_n = scale * g;
            let d_sigma_n = self.nu * c_time * dg;
            let d2_sigma_n = (self.nu * self.nu / self.alpha) * c_time * d2g;
            Ok((sigma_n, d_sigma_n, d2_sigma_n))
        })
    }

    /// Market swaption price at strike `K` under Bachelier SABR.
    pub fn swaption_price(
        &self,
        forward: T,
        strike: T,
        expiry: f64,
        annuity: T,
        notional: T,
        is_payer: bool,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            let (vol, _, _) = self.normal_vol_and_strike_derivatives(forward, strike, expiry)?;
            Ok(notional
                * annuity
                * bachelier_price(
                    forward,
                    strike,
                    vol,
                    T::from_f64(expiry),
                    T::one(),
                    is_payer,
                ))
        })
    }

    /// Exact analytical Breeden-Litzenberger swap-rate density `p_S^{mkt}(T, K) = d^2 c_unit / dK^2`.
    pub fn breeden_litzenberger_density(
        &self,
        forward: T,
        strike: T,
        expiry: f64,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            let (sigma_n, d_sigma, d2_sigma) =
                self.normal_vol_and_strike_derivatives(forward, strike, expiry)?;
            let sqrt_t = expiry.sqrt();
            let v = sigma_n * sqrt_t;
            if v.val() <= 1e-15 {
                return Err(RatesError::InvalidInput(
                    "degenerate zero normal volatility in Breeden-Litzenberger density".into(),
                ));
            }
            let dv = d_sigma * sqrt_t;
            let d2v = d2_sigma * sqrt_t;
            let d = (forward - strike) / v;
            let one_plus_d_dv = T::one() + d * dv;
            let density = d.norm_pdf() * (one_plus_d_dv * one_plus_d_dv / v + d2v);
            if !density.all_lanes_finite() || density.val() < 0.0 {
                return Err(RatesError::InvalidInput(
                    "negative market swaption Breeden-Litzenberger density".into(),
                ));
            }
            Ok(density)
        })
    }
}

/// Calibrated short-rate state density node at strike `K` and inverted root `x_K`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CheyetteDensityNode<T: Real = f64> {
    pub strike: T,
    pub state_x: T,
    pub conditional_y: T,
    pub swap_rate_slope: T,
    pub deflated_annuity: T,
    pub market_swaption_density: T,
    pub short_rate_density: T,
}

/// Calibrated Cheyette short-rate density strip at option expiry `T`.
#[derive(Clone, Debug, PartialEq)]
pub struct CheyetteShortRateDensityCalibration<T: Real = f64> {
    pub expiry: f64,
    pub forward_swap_rate: T,
    pub initial_annuity: T,
    pub nodes: Vec<CheyetteDensityNode<T>>,
}

impl<T: Real> CheyetteShortRateDensityCalibration<T> {
    /// Trapezoidal integral `int p_x(T, x) dx` across the calibrated `state_x` grid.
    pub fn integrate_density(&self) -> T {
        if self.nodes.len() < 2 {
            return T::zero();
        }
        let mut area = T::zero();
        for w in self.nodes.windows(2) {
            let dx = w[1].state_x - w[0].state_x;
            area += (w[0].short_rate_density + w[1].short_rate_density) * dx * 0.5;
        }
        area
    }

    /// Reprices a European swaption from the calibrated `T`-forward state density `p_x(T, x)`.
    pub fn reprice_swaption(&self, strike: T, notional: T, is_payer: bool) -> T {
        if self.nodes.len() < 2 {
            return T::zero();
        }
        let mut pv = T::zero();
        for w in self.nodes.windows(2) {
            let dx = w[1].state_x - w[0].state_x;
            let payoff0 = if is_payer {
                (w[0].strike - strike).max_val(T::zero())
            } else {
                (strike - w[0].strike).max_val(T::zero())
            };
            let payoff1 = if is_payer {
                (w[1].strike - strike).max_val(T::zero())
            } else {
                (strike - w[1].strike).max_val(T::zero())
            };
            let f0 = w[0].deflated_annuity * payoff0 * w[0].short_rate_density;
            let f1 = w[1].deflated_annuity * payoff1 * w[1].short_rate_density;
            pv += (f0 + f1) * dx * 0.5;
        }
        notional * pv
    }
}

/// Inverts `S(T, x_K; y_bar) = K` via Brent + `ql_ad::try_ift_lift_1d` and maps the
/// Breeden-Litzenberger swaption density `p_S^{mkt}(T, K)` to the `T`-forward short-rate
/// density `p_x(T, x_K) = A_0 * |S'(x_K)| / A(T, x_K) * p_S^{mkt}(T, K)`.
pub fn calibrate_cheyette_short_rate_density<T: Real, C: YieldTermStructure<T>>(
    model: &Cheyette2FLocalVol<T>,
    curve: &C,
    expiry: f64,
    swap_times: &[f64],
    market_smile: &CheyetteBachelierSabrSmile<T>,
    strikes: &[T],
    conditional_y_override: Option<T>,
) -> Result<CheyetteShortRateDensityCalibration<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        market_smile.validate(expiry)?;
        if swap_times.len() < 2
            || swap_times.iter().any(|t| !t.is_finite())
            || swap_times.windows(2).any(|w| w[1] <= w[0])
            || swap_times[0] < expiry - 1e-12
        {
            return Err(RatesError::InvalidInput(
                "swap_times must be strictly increasing with swap_times[0] >= expiry".into(),
            ));
        }
        if strikes.is_empty() || strikes.iter().any(|k| !k.all_lanes_finite()) {
            return Err(RatesError::InvalidInput(
                "strikes must be non-empty and finite".into(),
            ));
        }

        let mu_eff = model.effective_mean_reversion(expiry)?;
        let y_bar = match conditional_y_override {
            Some(y) => {
                if !y.all_lanes_finite() || y.val() < 0.0 {
                    return Err(RatesError::InvalidInput(
                        "conditional_y_override must be finite and non-negative".into(),
                    ));
                }
                y
            }
            None => model.baseline_total_variance(expiry)?,
        };

        let m = swap_times.len() - 1;
        let p_t0 = curve.discount_factor(swap_times[0]);
        let g_t0 = b_factor_ad(mu_eff, (swap_times[0] - expiry).max(0.0));
        let mut taus = Vec::with_capacity(m);
        let mut p_dates = Vec::with_capacity(m);
        let mut g_dates = Vec::with_capacity(m);
        let mut a0 = T::zero();
        for j in 0..m {
            let tau = swap_times[j + 1] - swap_times[j];
            let pj = curve.discount_factor(swap_times[j + 1]);
            let gj = b_factor_ad(mu_eff, swap_times[j + 1] - expiry);
            a0 += pj * tau;
            taus.push(tau);
            p_dates.push(pj);
            g_dates.push(gj);
        }
        if !a0.all_lanes_finite() || a0.val() <= 1e-14 {
            return Err(RatesError::InvalidInput(
                "non-positive initial swap annuity".into(),
            ));
        }
        let p_tm = p_dates[m - 1];
        let s0 = (p_t0 - p_tm) / a0;

        let base_0 = p_t0 * (-g_t0 * g_t0 * y_bar * 0.5).exp();
        let base_j: Vec<T> = (0..m)
            .map(|j| p_dates[j] * (-g_dates[j] * g_dates[j] * y_bar * 0.5).exp())
            .collect();

        let eval_swap_and_slope = |x: T| -> (T, T, T) {
            let b0 = base_0 * (-g_t0 * x).exp();
            let db0 = -g_t0 * b0;
            let mut ann = T::zero();
            let mut dann = T::zero();
            let mut bm = T::zero();
            let mut dbm = T::zero();
            for j in 0..m {
                let bj = base_j[j] * (-g_dates[j] * x).exp();
                let dbj = -g_dates[j] * bj;
                ann += bj * taus[j];
                dann += dbj * taus[j];
                if j + 1 == m {
                    bm = bj;
                    dbm = dbj;
                }
            }
            let flt = b0 - bm;
            let dflt = db0 - dbm;
            let swap_rate = flt / ann;
            let slope = (dflt * ann - flt * dann) / (ann * ann);
            (swap_rate, slope, ann)
        };

        let base_0_val = base_0.val();
        let g_t0_val = g_t0.val();
        let base_j_val: Vec<f64> = base_j.iter().map(|b| b.val()).collect();
        let g_dates_val: Vec<f64> = g_dates.iter().map(|g| g.val()).collect();

        let eval_scalar = |x: f64| -> f64 {
            let b0 = base_0_val * (-g_t0_val * x).exp();
            let mut ann = 0.0;
            let mut bm = 0.0;
            for j in 0..m {
                let bj = base_j_val[j] * (-g_dates_val[j] * x).exp();
                ann += bj * taus[j];
                if j + 1 == m {
                    bm = bj;
                }
            }
            (b0 - bm) / ann
        };

        let eval_second_deriv_scalar = |x_star: f64| -> f64 {
            let x2 = Dual2::<1>::variable(x_star, 0);
            let b0 = Dual2::from_value(base_0_val) * (-x2 * g_t0_val).exp();
            let mut ann = Dual2::<1>::zero();
            let mut bm = Dual2::<1>::zero();
            for j in 0..m {
                let bj = Dual2::from_value(base_j_val[j]) * (-x2 * g_dates_val[j]).exp();
                ann += bj * taus[j];
                if j + 1 == m {
                    bm = bj;
                }
            }
            ((b0 - bm) / ann).d2[0][0]
        };

        let min_tau_max = -1.0 / taus.iter().copied().fold(1e-12_f64, f64::max);
        let mut nodes = Vec::with_capacity(strikes.len());
        for &k in strikes {
            if k.val() <= min_tau_max + 1e-8 {
                return Err(RatesError::InvalidInput(
                    "strike below swap rate lower asymptote -1/tau_max".into(),
                ));
            }
            let k0 = k.val();
            let mut lo = -0.25_f64;
            let mut hi = 0.25_f64;
            while eval_scalar(lo) > k0 && lo > -32.0 {
                lo *= 2.0;
            }
            while eval_scalar(hi) < k0 && hi < 32.0 {
                hi *= 2.0;
            }
            let x_star = brent_solve(|x| eval_scalar(x) - k0, lo, hi, 1e-13, 200).map_err(|e| {
                RatesError::InvalidInput(format!("Cheyette swap-rate inversion failed: {e}"))
            })?;

            let (_, fx_at_star, _) = eval_swap_and_slope(T::from_f64(x_star));
            let fxx_at_star = eval_second_deriv_scalar(x_star);
            let x_lifted = try_ift_lift_1d(
                x_star,
                |x| eval_swap_and_slope(x).0 - k,
                fx_at_star,
                fxx_at_star,
            )
            .map_err(|e| RatesError::InvalidInput(format!("Cheyette IFT lift failed: {e}")))?;

            let (_, slope_x, defl_ann) = eval_swap_and_slope(x_lifted);
            if !defl_ann.all_lanes_finite() || defl_ann.val() <= 1e-15 || slope_x.val() <= 1e-15 {
                return Err(RatesError::InvalidInput(
                    "singular swap-rate Jacobian or deflated annuity at inverted state".into(),
                ));
            }
            let p_s_mkt = market_smile.breeden_litzenberger_density(s0, k, expiry)?;
            let p_x = a0 * (slope_x.abs() / defl_ann) * p_s_mkt;
            nodes.push(CheyetteDensityNode {
                strike: k,
                state_x: x_lifted,
                conditional_y: y_bar,
                swap_rate_slope: slope_x,
                deflated_annuity: defl_ann,
                market_swaption_density: p_s_mkt,
                short_rate_density: p_x,
            });
        }

        Ok(CheyetteShortRateDensityCalibration {
            expiry,
            forward_swap_rate: s0,
            initial_annuity: a0,
            nodes,
        })
    })
}

// ---------------------------------------------------------------------------
// 2. Randomized Hull-White (`rHW`) Swaption Smile & Fokker-Planck Softmax Drift
//    (Van der Zwaard, Grzelak & Oosterlee, arXiv:2403.14841v1)
// ---------------------------------------------------------------------------

/// Smooth `C^inf` positivity floor `theta_min + softplus_beta(x - theta_min)`
/// preserving machine-precision identity `theta_n == x` for `x - theta_min >= 0.025`.
#[inline]
fn softplus_positivity_floor<T: Real>(x: T, theta_min: f64) -> T {
    const SHARPNESS: f64 = 2000.0;
    let u = x - theta_min;
    let bu = u * SHARPNESS;
    if bu.val() >= 50.0 {
        x
    } else if bu.val() >= 0.0 {
        x + (-bu).exp().ln_1p() / SHARPNESS
    } else if bu.val() <= -50.0 {
        T::from_f64(theta_min)
    } else {
        T::from_f64(theta_min) + bu.exp().ln_1p() / SHARPNESS
    }
}

/// Randomized Hull-White (`rHW`) model with `N`-point Gauss-Hermite mean-reversion
/// mixture and piecewise-constant short-rate volatility pillars.
#[derive(Clone, Debug, PartialEq)]
pub struct RandomizedHullWhite<T: Real = f64> {
    pub a_hat: T,
    pub b_hat: T,
    pub theta_min: f64,
    pub sigma_pillars: Vec<(f64, T)>,
    pub n_quad: usize,
}

impl<T: Real> RandomizedHullWhite<T> {
    /// Creates a `RandomizedHullWhite` model with default `theta_min = 1e-4`.
    pub fn new(a_hat: T, b_hat: T, sigma_pillars: Vec<(f64, T)>, n_quad: usize) -> Self {
        Self {
            a_hat,
            b_hat,
            theta_min: 1e-4,
            sigma_pillars,
            n_quad,
        }
    }

    /// Validates parameters, quadrature order, and strictly increasing volatility pillars.
    pub fn validate(&self) -> Result<(), RatesError> {
        if !self.a_hat.all_lanes_finite()
            || !self.b_hat.all_lanes_finite()
            || !self.theta_min.is_finite()
            || self.theta_min <= 0.0
        {
            return Err(RatesError::InvalidInput(
                "invalid a_hat, b_hat, or theta_min in RandomizedHullWhite".into(),
            ));
        }
        if self.b_hat.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "RandomizedHullWhite b_hat must be non-negative".into(),
            ));
        }
        if self.n_quad == 0 || self.n_quad > 64 {
            return Err(RatesError::InvalidInput(
                "RandomizedHullWhite n_quad must lie in 1..=64".into(),
            ));
        }
        if self.sigma_pillars.is_empty()
            || self
                .sigma_pillars
                .iter()
                .any(|(t, s)| !t.is_finite() || *t <= 0.0 || !s.all_lanes_finite() || s.val() < 0.0)
            || self.sigma_pillars.windows(2).any(|w| w[1].0 <= w[0].0)
        {
            return Err(RatesError::InvalidInput(
                "RandomizedHullWhite sigma_pillars must be non-empty, strictly increasing, and non-negative".into(),
            ));
        }
        Ok(())
    }

    /// Returns `(omega_n, theta_n)` Gauss-Hermite mixture branches with smooth positivity floor.
    pub fn quadrature_branches(&self) -> Result<Vec<(f64, T)>, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let rule = ql_math::probabilist_gauss_hermite(self.n_quad).map_err(|_| {
                RatesError::InvalidInput("failed to build Gauss-Hermite quadrature rule".into())
            })?;
            Ok(rule
                .weights()
                .iter()
                .copied()
                .zip(rule.nodes().iter().copied())
                .map(|(w, z)| {
                    let raw = self.a_hat + self.b_hat * z;
                    (w, softplus_positivity_floor(raw, self.theta_min))
                })
                .collect())
        })
    }

    /// Evaluates piecewise-constant instantaneous volatility `sigma_x(t)` on `(t_{k-1}, t_k]`,
    /// extrapolating the final pillar flat beyond `t_last`.
    pub fn sigma_at(&self, t: f64) -> T {
        for &(pillar_t, sigma) in &self.sigma_pillars {
            if t <= pillar_t {
                return sigma;
            }
        }
        self.sigma_pillars
            .last()
            .map(|&(_, s)| s)
            .unwrap_or_else(T::zero)
    }

    /// Exact branch short-rate variance `Var_0(r_n(t)) = int_0^t exp(-2*theta_n*(t-s)) sigma_x^2(s) ds`.
    pub fn branch_short_rate_variance(&self, theta_n: T, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let mut var = T::zero();
        let mut prev_t = 0.0;
        for &(pillar_t, sigma) in &self.sigma_pillars {
            if prev_t >= t {
                break;
            }
            let seg_end = t.min(pillar_t);
            let dt = seg_end - prev_t;
            if dt > 0.0 {
                let decay = (-theta_n * (2.0 * dt)).exp();
                var = var * decay + sigma * sigma * b_factor_ad(theta_n * 2.0, dt);
            }
            prev_t = seg_end;
        }
        if prev_t < t {
            let dt = t - prev_t;
            let sigma_last = self.sigma_pillars.last().unwrap().1;
            let decay = (-theta_n * (2.0 * dt)).exp();
            var = var * decay + sigma_last * sigma_last * b_factor_ad(theta_n * 2.0, dt);
        }
        var
    }
}

/// European swaption strike strip specification for `RandomizedHullWhite`.
#[derive(Clone, Debug, PartialEq)]
pub struct SwaptionSmileStripSpec<T: Real = f64> {
    pub notional: T,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub strikes: Vec<T>,
    pub is_payer: bool,
}

impl<T: Real> SwaptionSmileStripSpec<T> {
    fn validate(&self) -> Result<(), RatesError> {
        if !self.notional.all_lanes_finite()
            || self.notional.val() <= 0.0
            || !self.expiry.is_finite()
            || self.expiry <= 0.0
            || self.swap_times.len() < 2
            || self.swap_times.iter().any(|t| !t.is_finite())
            || self.swap_times.windows(2).any(|w| w[1] <= w[0])
            || self.swap_times[0] < self.expiry - 1e-12
            || self.strikes.is_empty()
            || self.strikes.iter().any(|k| !k.all_lanes_finite())
        {
            return Err(RatesError::InvalidInput(
                "invalid SwaptionSmileStripSpec".into(),
            ));
        }
        Ok(())
    }
}

/// Prices a strike strip of European swaptions under `RandomizedHullWhite`, lifting each
/// branch's Jamshidian exercise root `x_n^*` in one step via `ql_ad::try_ift_lift_1d`.
pub fn price_rhw_swaption_strip<T: Real, C: YieldTermStructure<T>>(
    model: &RandomizedHullWhite<T>,
    curve: &C,
    spec: &SwaptionSmileStripSpec<T>,
) -> Result<Vec<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        spec.validate()?;
        let branches = model.quadrature_branches()?;
        let m = spec.swap_times.len() - 1;
        let taus: Vec<f64> = spec.swap_times.windows(2).map(|w| w[1] - w[0]).collect();
        let max_tau = taus.iter().copied().fold(1e-12_f64, f64::max);
        if spec
            .strikes
            .iter()
            .any(|k| k.val() <= -1.0 / max_tau + 1e-8)
        {
            return Err(RatesError::InvalidInput(
                "swaption strike violates positive terminal bond coupon 1 + K * tau_m > 0".into(),
            ));
        }

        let p0_t0 = curve.discount_factor(spec.swap_times[0]);
        let p0_dates: Vec<T> = spec.swap_times[1..]
            .iter()
            .map(|&tj| curve.discount_factor(tj))
            .collect();
        let omega_sign = if spec.is_payer { 1.0 } else { -1.0 };

        let mut totals = vec![T::zero(); spec.strikes.len()];
        for (w_n, theta_n) in branches {
            let var_x = model.branch_short_rate_variance(theta_n, spec.expiry);
            let b0 = b_factor_ad(theta_n, (spec.swap_times[0] - spec.expiry).max(0.0));
            let bj_vec: Vec<T> = spec.swap_times[1..]
                .iter()
                .map(|&tj| b_factor_ad(theta_n, tj - spec.expiry))
                .collect();
            let dbj_vec: Vec<T> = bj_vec.iter().map(|&bj| bj - b0).collect();

            if var_x.val() <= 1e-18 {
                for (s_idx, &strike) in spec.strikes.iter().enumerate() {
                    let mut pv = p0_t0;
                    for j in 0..m {
                        let cj = if j + 1 == m {
                            T::one() + strike * taus[j]
                        } else {
                            strike * taus[j]
                        };
                        pv -= cj * p0_dates[j];
                    }
                    let intrinsic = (pv * omega_sign).max_val(T::zero());
                    totals[s_idx] += spec.notional * intrinsic * w_n;
                }
                continue;
            }

            let sig_x = var_x.sqrt();
            // Relative discount bond factors at x = 0 divided by P_n(T_e, T_0; 0).
            let base_rel: Vec<T> = (0..m)
                .map(|j| {
                    (p0_dates[j] / p0_t0) * (-(bj_vec[j] * bj_vec[j] - b0 * b0) * var_x * 0.5).exp()
                })
                .collect();
            let dbj_val: Vec<f64> = dbj_vec.iter().map(|b| b.val()).collect();
            let base_rel_val: Vec<f64> = base_rel.iter().map(|b| b.val()).collect();

            for (s_idx, &strike) in spec.strikes.iter().enumerate() {
                let coeffs: Vec<T> = (0..m)
                    .map(|j| {
                        if j + 1 == m {
                            T::one() + strike * taus[j]
                        } else {
                            strike * taus[j]
                        }
                    })
                    .collect();
                let weights_ad: Vec<T> = (0..m).map(|j| coeffs[j] * base_rel[j]).collect();
                let weights_val: Vec<f64> =
                    (0..m).map(|j| coeffs[j].val() * base_rel_val[j]).collect();

                let f_scalar = |x: f64| -> f64 {
                    let mut s = -1.0;
                    for j in 0..m {
                        s += weights_val[j] * (-dbj_val[j] * x).exp();
                    }
                    s
                };
                let mut lo = -0.25_f64;
                let mut hi = 0.25_f64;
                while f_scalar(lo) < 0.0 && lo > -40.0 {
                    lo *= 2.0;
                }
                while f_scalar(hi) > 0.0 && hi < 40.0 {
                    hi *= 2.0;
                }
                let mut x_star = brent_solve(f_scalar, lo, hi, 1e-13, 200).map_err(|e| {
                    RatesError::InvalidInput(format!("rHW Jamshidian Brent solve failed: {e}"))
                })?;
                // One scalar Newton polish step brings the primal residual to machine epsilon.
                {
                    let mut fv = -1.0;
                    let mut dfv = 0.0;
                    for j in 0..m {
                        let term = weights_val[j] * (-dbj_val[j] * x_star).exp();
                        fv += term;
                        dfv -= dbj_val[j] * term;
                    }
                    if dfv.abs() > 1e-15 {
                        x_star -= fv / dfv;
                    }
                }

                let mut fx_ad = T::zero();
                let mut fxx_val = 0.0;
                let x_star_t = T::from_f64(x_star);
                for j in 0..m {
                    let term = weights_ad[j] * (-dbj_vec[j] * x_star_t).exp();
                    fx_ad -= dbj_vec[j] * term;
                    fxx_val += term.val() * dbj_val[j] * dbj_val[j];
                }

                let x_star_lifted = try_ift_lift_1d(
                    x_star,
                    |x| {
                        let mut r = -T::one();
                        for j in 0..m {
                            r += weights_ad[j] * (-dbj_vec[j] * x).exp();
                        }
                        r
                    },
                    fx_ad,
                    fxx_val,
                )
                .map_err(|e| {
                    RatesError::InvalidInput(format!("rHW Jamshidian IFT lift failed: {e}"))
                })?;

                let z_star = x_star_lifted / sig_x;
                let mut branch_pv = p0_t0 * (-(z_star + b0 * sig_x) * omega_sign).norm_cdf();
                for j in 0..m {
                    branch_pv -= coeffs[j]
                        * p0_dates[j]
                        * (-(z_star + bj_vec[j] * sig_x) * omega_sign).norm_cdf();
                }
                totals[s_idx] += spec.notional * branch_pv * (omega_sign * w_n);
            }
        }

        Ok(totals)
    })
}

/// Evaluates the discounted-marginal Fokker-Planck posterior weights `Lambda_n(t, y)`
/// (using detached primal shift `gamma_max = max_i gamma_i.val()`) and risk-neutral
/// short-rate drift `mu_r^Q(t, y)`.
pub fn rhw_fokker_planck_drift<T: Real, C: YieldTermStructure<T>>(
    model: &RandomizedHullWhite<T>,
    curve: &C,
    t: f64,
    short_rate_y: T,
    df0_dt: T,
) -> Result<(T, Vec<T>), RatesError> {
    TapeScope::rollback_on_err(|| {
        if !t.is_finite()
            || t < 0.0
            || !short_rate_y.all_lanes_finite()
            || !df0_dt.all_lanes_finite()
        {
            return Err(RatesError::InvalidInput(
                "invalid inputs in rhw_fokker_planck_drift".into(),
            ));
        }
        let branches = model.quadrature_branches()?;
        let f0_t = curve.instantaneous_forward(t);
        let x_centered = short_rate_y - f0_t;

        if t <= 1e-12 {
            let mut drift = df0_dt;
            let mut weights = Vec::with_capacity(branches.len());
            for &(w_n, theta_n) in &branches {
                let wt = T::from_f64(w_n);
                drift -= theta_n * x_centered * wt;
                weights.push(wt);
            }
            return Ok((drift, weights));
        }

        let mut gammas = Vec::with_capacity(branches.len());
        let mut vars = Vec::with_capacity(branches.len());
        for &(w_n, theta_n) in &branches {
            let v_n = model.branch_short_rate_variance(theta_n, t);
            if v_n.val() <= 1e-20 {
                return Err(RatesError::InvalidInput(
                    "degenerate zero branch variance in rhw_fokker_planck_drift".into(),
                ));
            }
            let gamma_n =
                T::from_f64(w_n.ln()) - v_n.ln() * 0.5 - (x_centered * x_centered) / (v_n * 2.0);
            gammas.push(gamma_n);
            vars.push(v_n);
        }

        // Detached primal max shift keeps softmax invariant in value & all AD derivatives without overflow.
        let gamma_max = gammas
            .iter()
            .map(|g| g.val())
            .fold(f64::NEG_INFINITY, f64::max);
        let mut exp_shifted = Vec::with_capacity(branches.len());
        let mut sum_exp = T::zero();
        for &g in &gammas {
            let e = (g - gamma_max).exp();
            sum_exp += e;
            exp_shifted.push(e);
        }

        let mut drift = df0_dt;
        let mut lambdas = Vec::with_capacity(branches.len());
        for (idx, &(_, theta_n)) in branches.iter().enumerate() {
            let lam_n = exp_shifted[idx] / sum_exp;
            drift += (vars[idx] - theta_n * x_centered) * lam_n;
            lambdas.push(lam_n);
        }
        Ok((drift, lambdas))
    })
}

/// Monte Carlo configuration for the `rHW` Fokker-Planck mimicking short-rate process.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RhwFokkerPlanckMcConfig {
    /// Total draws, at least two. An odd count includes one final unpaired draw.
    pub n_paths: usize,
    pub n_steps: usize,
    pub seed: u64,
}

/// Monte Carlo valuation report for `simulate_rhw_fokker_planck_mc`.
#[derive(Clone, Debug, PartialEq)]
pub struct RhwFokkerPlanckMcReport<T: Real = f64> {
    pub expiry_zcb_price: T,
    pub expiry_zcb_std_error: f64,
    pub swaption_prices: Vec<T>,
    pub swaption_std_errors: Vec<f64>,
}

/// Simulates the 1D Fokker-Planck mimicking SDE up to `spec.expiry` using antithetic
/// Heun predictor-corrector stepping and detached softmax weights `Lambda_n(t, y)`.
pub fn simulate_rhw_fokker_planck_mc<T: Real, C: YieldTermStructure<T>>(
    model: &RandomizedHullWhite<T>,
    curve: &C,
    spec: &SwaptionSmileStripSpec<T>,
    cfg: &RhwFokkerPlanckMcConfig,
) -> Result<RhwFokkerPlanckMcReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        spec.validate()?;
        if cfg.n_paths < 2 || cfg.n_steps == 0 {
            return Err(RatesError::InvalidInput(
                "RhwFokkerPlanckMcConfig requires n_paths >= 2 and n_steps >= 1".into(),
            ));
        }
        // All running sample counts must be exact in f64. Philox uses u32 steps.
        let n_pairs = cfg
            .n_paths
            .checked_next_multiple_of(2)
            .filter(|_| cfg.n_paths as u64 <= 1_u64 << f64::MANTISSA_DIGITS)
            .ok_or_else(|| RatesError::InvalidInput("unrepresentable rHW path count".into()))?
            / 2;
        let grid_len = cfg
            .n_steps
            .checked_add(1)
            .filter(|&len| {
                u32::try_from(cfg.n_steps).is_ok()
                    && std::alloc::Layout::array::<Vec<T>>(len).is_ok()
                    && std::alloc::Layout::array::<T>(cfg.n_steps).is_ok()
            })
            .ok_or_else(|| RatesError::InvalidInput("unrepresentable rHW time grid".into()))?;
        let branches = model.quadrature_branches()?;
        let n_b = branches.len();
        let n_steps = cfg.n_steps;
        let dt = spec.expiry / n_steps as f64;
        let sqrt_dt = dt.sqrt();

        // Precompute branch variances and log-weights on the time grid t_0..=t_{n_steps}.
        let log_w: Vec<f64> = branches.iter().map(|(w, _)| w.ln()).collect();
        let thetas: Vec<T> = branches.iter().map(|(_, th)| *th).collect();
        let mut step_sigmas = Vec::with_capacity(n_steps);
        let mut grid_vars = vec![vec![T::zero(); n_b]; grid_len];
        let mut grid_half_ln_v = vec![vec![T::zero(); n_b]; grid_len];
        for step in 0..n_steps {
            let t_mid = (step as f64 + 0.5) * dt;
            step_sigmas.push(model.sigma_at(t_mid));
            let t_next = (step + 1) as f64 * dt;
            for b in 0..n_b {
                let v = model.branch_short_rate_variance(thetas[b], t_next);
                if !v.all_lanes_finite()
                    || v.val() < 0.
                    || (b > 0 && (v.val() == 0.) != (grid_vars[step + 1][0].val() == 0.))
                {
                    return Err(RatesError::InvalidInput(
                        "invalid rHW branch variances".into(),
                    ));
                }
                if v.val() > 0. {
                    grid_half_ln_v[step + 1][b] = v.ln() * 0.5;
                }
                grid_vars[step + 1][b] = v;
            }
        }

        let centered_drift_and_lambdas = |step_idx: usize, x: T, out_lam: &mut [T]| -> T {
            // Until the first positive variance all branches retain their prior weight.
            if grid_vars[step_idx][0].val() == 0.0 {
                let mut mu_x = T::zero();
                for b in 0..n_b {
                    let lam = T::from_f64(branches[b].0);
                    out_lam[b] = lam;
                    mu_x -= thetas[b] * x * lam;
                    if step_idx > 0 {
                        mu_x += grid_vars[step_idx][b] * lam;
                    }
                }
                return mu_x;
            }
            let mut gamma_max = f64::NEG_INFINITY;
            for b in 0..n_b {
                let v = grid_vars[step_idx][b];
                let g = T::from_f64(log_w[b]) - grid_half_ln_v[step_idx][b] - (x * x) / (v * 2.0);
                if g.val() > gamma_max {
                    gamma_max = g.val();
                }
                out_lam[b] = g;
            }
            let mut sum_exp = T::zero();
            for lam in out_lam.iter_mut() {
                let e = (*lam - gamma_max).exp();
                *lam = e;
                sum_exp += e;
            }
            let mut mu_x = T::zero();
            for b in 0..n_b {
                let lam = out_lam[b] / sum_exp;
                out_lam[b] = lam;
                mu_x += (grid_vars[step_idx][b] - thetas[b] * x) * lam;
            }
            mu_x
        };

        let p0_te = curve.discount_factor(spec.expiry);
        let m = spec.swap_times.len() - 1;
        let taus: Vec<f64> = spec.swap_times.windows(2).map(|w| w[1] - w[0]).collect();
        let p_ratio_0 = curve.discount_factor(spec.swap_times[0]) / p0_te;
        let p_ratios: Vec<T> = spec.swap_times[1..]
            .iter()
            .map(|&tj| curve.discount_factor(tj) / p0_te)
            .collect();

        let b0_branch: Vec<T> = thetas
            .iter()
            .map(|&th| b_factor_ad(th, (spec.swap_times[0] - spec.expiry).max(0.0)))
            .collect();
        let bj_branch: Vec<Vec<T>> = thetas
            .iter()
            .map(|&th| {
                spec.swap_times[1..]
                    .iter()
                    .map(|&tj| b_factor_ad(th, tj - spec.expiry))
                    .collect()
            })
            .collect();
        let base_0_branch: Vec<T> = (0..n_b)
            .map(|b| {
                let v_te = grid_vars[n_steps][b];
                p_ratio_0 * (-b0_branch[b] * b0_branch[b] * v_te * 0.5).exp()
            })
            .collect();
        let base_j_branch: Vec<Vec<T>> = (0..n_b)
            .map(|b| {
                let v_te = grid_vars[n_steps][b];
                (0..m)
                    .map(|j| p_ratios[j] * (-bj_branch[b][j] * bj_branch[b][j] * v_te * 0.5).exp())
                    .collect()
            })
            .collect();

        let rng = PhiloxRng::new(cfg.seed);
        let omega_sign = if spec.is_payer { 1.0 } else { -1.0 };
        let n_strikes = spec.strikes.len();

        let mut zcb_sum = T::zero();
        let mut zcb_stats = AntitheticStats::new(true);
        let mut swpt_sums = vec![T::zero(); n_strikes];
        let mut swaption_stats: Vec<_> =
            (0..n_strikes).map(|_| AntitheticStats::new(true)).collect();
        let mut path_payoffs = vec![0.0; n_strikes];
        let mut lam_buf = vec![T::zero(); n_b];
        let sample_error =
            |_| RatesError::InvalidInput("non-finite rHW Monte Carlo estimate".into());

        for pair_idx in 0..n_pairs {
            for sign in [1., -1.].into_iter().take(cfg.n_paths - 2 * pair_idx) {
                let mut x = T::zero();
                let mut int_x = T::zero();
                for (step, &sig_step) in step_sigmas.iter().enumerate() {
                    let z = rng.normal4(pair_idx as u64, step as u32)[0] * sign;
                    let dw = sig_step * (sqrt_dt * z);
                    let drift0 = centered_drift_and_lambdas(step, x, &mut lam_buf);
                    let x_pred = x + drift0 * dt + dw;
                    let drift1 = centered_drift_and_lambdas(step + 1, x_pred, &mut lam_buf);
                    let x_next = x + (drift0 + drift1) * (0.5 * dt) + dw;
                    int_x += (x + x_next) * (0.5 * dt);
                    x = x_next;
                }
                let _ = centered_drift_and_lambdas(n_steps, x, &mut lam_buf);
                let discount_te = p0_te * (-int_x).exp();
                zcb_sum += discount_te;
                zcb_stats.push(discount_te.val()).map_err(sample_error)?;
                path_payoffs.fill(0.);

                // Posterior conditional expectation of swap cashflows across branches at expiry.
                for b in 0..n_b {
                    let p_b0 = base_0_branch[b] * (-b0_branch[b] * x).exp();
                    let mut ann_b = T::zero();
                    let mut p_bm = T::zero();
                    for j in 0..m {
                        let pj = base_j_branch[b][j] * (-bj_branch[b][j] * x).exp();
                        ann_b += pj * taus[j];
                        if j + 1 == m {
                            p_bm = pj;
                        }
                    }
                    let flt_b = p_b0 - p_bm;
                    let weight = discount_te * lam_buf[b] * spec.notional;
                    for s_idx in 0..n_strikes {
                        let raw = (flt_b - spec.strikes[s_idx] * ann_b) * omega_sign;
                        let payoff = raw.max_val(T::zero());
                        let contrib = weight * payoff;
                        swpt_sums[s_idx] += contrib;
                        path_payoffs[s_idx] += contrib.val();
                    }
                }
                for (stats, &payoff) in swaption_stats.iter_mut().zip(&path_payoffs) {
                    stats.push(payoff).map_err(sample_error)?;
                }
            }
        }

        let inv_paths = 1.0 / cfg.n_paths as f64;
        let zcb_mean = zcb_sum * inv_paths;
        let (_, zcb_se) = zcb_stats.finish().map_err(sample_error)?;
        let mut swaption_std_errors = Vec::with_capacity(n_strikes);
        for (price, stats) in swpt_sums.iter_mut().zip(swaption_stats) {
            *price = *price * inv_paths;
            swaption_std_errors.push(stats.finish().map_err(sample_error)?.1);
        }
        if !zcb_mean.all_lanes_finite() || !swpt_sums.iter().all(Real::all_lanes_finite) {
            return Err(RatesError::InvalidInput(
                "non-finite rHW Monte Carlo price".into(),
            ));
        }

        Ok(RhwFokkerPlanckMcReport {
            expiry_zcb_price: zcb_mean,
            expiry_zcb_std_error: zcb_se,
            swaption_prices: swpt_sums,
            swaption_std_errors,
        })
    })
}

/// Co-terminal swaption smile calibration quote for `RandomizedHullWhite`.
#[derive(Clone, Debug, PartialEq)]
pub struct RhwCoterminalSmileQuote {
    pub notional: f64,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub strike: f64,
    pub market_price: f64,
    pub weight: f64,
    pub is_payer: bool,
}

impl RhwCoterminalSmileQuote {
    /// Builds a price quote from a Bachelier normal implied volatility on `curve`.
    pub fn from_bachelier_vol<C: YieldTermStructure<f64>>(
        curve: &C,
        notional: f64,
        expiry: f64,
        swap_times: Vec<f64>,
        strike: f64,
        normal_vol: f64,
        is_payer: bool,
    ) -> Result<Self, RatesError> {
        if !notional.is_finite()
            || notional <= 0.0
            || !expiry.is_finite()
            || expiry <= 0.0
            || swap_times.len() < 2
            || swap_times.windows(2).any(|w| w[1] <= w[0])
            || swap_times[0] < expiry - 1e-12
            || !strike.is_finite()
            || !normal_vol.is_finite()
            || normal_vol < 0.0
        {
            return Err(RatesError::InvalidInput(
                "invalid inputs in RhwCoterminalSmileQuote::from_bachelier_vol".into(),
            ));
        }
        let mut ann = 0.0;
        for w in swap_times.windows(2) {
            ann += (w[1] - w[0]) * curve.discount_factor(w[1]);
        }
        let s0 = (curve.discount_factor(swap_times[0])
            - curve.discount_factor(*swap_times.last().unwrap()))
            / ann;
        let market_price =
            notional * ann * bachelier_price(s0, strike, normal_vol, expiry, 1.0, is_payer);
        Ok(Self {
            notional,
            expiry,
            swap_times,
            strike,
            market_price,
            weight: 1.0,
            is_payer,
        })
    }
}

/// Configuration and initial guess for `calibrate_rhw_coterminal_smiles`.
#[derive(Clone, Debug, PartialEq)]
pub struct RhwCalibrationConfig {
    pub initial_a_hat: f64,
    pub initial_b_hat: f64,
    pub initial_sigmas: Vec<f64>,
    pub theta_min: f64,
    pub n_quad: usize,
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for RhwCalibrationConfig {
    fn default() -> Self {
        Self {
            initial_a_hat: 0.05,
            initial_b_hat: 0.02,
            initial_sigmas: vec![0.01],
            theta_min: 1e-4,
            n_quad: 5,
            tol: 1e-10,
            max_iter: 100,
        }
    }
}

/// Calibrated `RandomizedHullWhite` model with exact Gauss-Newton + 2nd-order residual
/// `IftSystemSensitivity` wrt `market_price` quotes.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedRhw {
    pub model: RandomizedHullWhite<f64>,
    pub rmse: f64,
    pub residuals: Vec<f64>,
    pub sensitivity: IftSystemSensitivity,
}

/// Wrapper lifting a `f64` discount curve into any constant AD scalar `T: Real`.
struct ConstantCurveRef<'a, C: YieldTermStructure<f64>>(&'a C);

impl<T: Real, C: YieldTermStructure<f64>> YieldTermStructure<T> for ConstantCurveRef<'_, C> {
    fn reference_date(&self) -> ql_time::Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> T {
        T::from_f64(self.0.discount_factor(t))
    }
    fn zero_rate(&self, t: f64) -> T {
        T::from_f64(self.0.zero_rate(t))
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        T::from_f64(self.0.instantaneous_forward(t))
    }
}

fn eval_rhw_quotes<S: Real, C: YieldTermStructure<f64>>(
    curve: &C,
    pillar_times: &[f64],
    quotes: &[RhwCoterminalSmileQuote],
    cfg: &RhwCalibrationConfig,
    params: &[S],
) -> Result<Vec<S>, RatesError> {
    let pillars: Vec<(f64, S)> = pillar_times
        .iter()
        .enumerate()
        .map(|(k, &t)| (t, params[2 + k]))
        .collect();
    let rhw = RandomizedHullWhite {
        a_hat: params[0],
        b_hat: params[1],
        theta_min: cfg.theta_min,
        sigma_pillars: pillars,
        n_quad: cfg.n_quad,
    };
    let ad_curve = ConstantCurveRef(curve);
    let mut out = Vec::with_capacity(quotes.len());
    for q in quotes {
        let strip = SwaptionSmileStripSpec {
            notional: S::from_f64(q.notional),
            expiry: q.expiry,
            swap_times: q.swap_times.clone(),
            strikes: vec![S::from_f64(q.strike)],
            is_payer: q.is_payer,
        };
        out.push(price_rhw_swaption_strip(&rhw, &ad_curve, &strip)?[0]);
    }
    Ok(out)
}

/// Calibrates `(a_hat, b_hat, sigma_1..sigma_E)` of `RandomizedHullWhite` to co-terminal
/// swaption smile quotes using `levenberg_marquardt` and builds `IftSystemSensitivity`
/// on the first-order optimality system `J^T r(theta^*, q) = 0`.
pub fn calibrate_rhw_coterminal_smiles<C: YieldTermStructure<f64>>(
    curve: &C,
    pillar_times: &[f64],
    quotes: &[RhwCoterminalSmileQuote],
    cfg: &RhwCalibrationConfig,
) -> Result<CalibratedRhw, RatesError> {
    if pillar_times.is_empty()
        || pillar_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || pillar_times.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(RatesError::InvalidInput(
            "pillar_times must be non-empty, positive, and strictly increasing".into(),
        ));
    }
    if cfg.initial_sigmas.len() != pillar_times.len()
        || !cfg.initial_a_hat.is_finite()
        || !cfg.initial_b_hat.is_finite()
        || cfg.initial_b_hat < 0.0
        || cfg
            .initial_sigmas
            .iter()
            .any(|s| !s.is_finite() || *s <= 0.0)
        || !cfg.theta_min.is_finite()
        || cfg.theta_min <= 0.0
        || cfg.n_quad == 0
        || cfg.n_quad > 64
        || !cfg.tol.is_finite()
        || cfg.tol <= 0.0
        || cfg.max_iter == 0
    {
        return Err(RatesError::InvalidInput(
            "invalid RhwCalibrationConfig".into(),
        ));
    }
    let p_dim = 2 + pillar_times.len();
    let m_quotes = quotes.len();
    if m_quotes < p_dim {
        return Err(RatesError::InvalidInput(
            "calibrate_rhw_coterminal_smiles requires at least 2 + pillar_times.len() quotes"
                .into(),
        ));
    }
    if quotes.iter().any(|q| {
        !q.notional.is_finite()
            || q.notional <= 0.0
            || !q.expiry.is_finite()
            || q.expiry <= 0.0
            || q.swap_times.len() < 2
            || q.swap_times.windows(2).any(|w| w[1] <= w[0])
            || q.swap_times[0] < q.expiry - 1e-12
            || !q.strike.is_finite()
            || !q.market_price.is_finite()
            || !q.weight.is_finite()
            || q.weight <= 0.0
    }) {
        return Err(RatesError::InvalidInput(
            "invalid quote in calibrate_rhw_coterminal_smiles".into(),
        ));
    }

    // Log-bijection theta_k = floor_k + exp(u_k) keeps LM strictly inside the positive
    // orthant with non-vanishing gradient across all trial steps.
    let floor_for = |idx: usize| -> f64 {
        if idx == 0 {
            cfg.theta_min
        } else if idx == 1 {
            1e-6
        } else {
            1e-7
        }
    };
    let map_param = |u_raw: Dual<8>, idx: usize| -> Dual<8> {
        let clamped = u_raw
            .max_val(Dual::from_value(-28.0))
            .min_val(Dual::from_value(8.0));
        clamped.exp() + floor_for(idx)
    };

    let mut init_vec = Vec::with_capacity(p_dim);
    init_vec.push((cfg.initial_a_hat - floor_for(0)).max(1e-6).ln());
    init_vec.push((cfg.initial_b_hat - floor_for(1)).max(1e-5).ln());
    for &sig in &cfg.initial_sigmas {
        init_vec.push((sig - floor_for(2)).max(1e-6).ln());
    }
    let x0 = DVector::from_vec(init_vec);

    let sol_raw = levenberg_marquardt(
        x0,
        |x| {
            let mut r_vec = DVector::zeros(m_quotes);
            let mut j_mat = DMatrix::zeros(m_quotes, p_dim);
            for chunk_start in (0..p_dim).step_by(8) {
                let chunk_len = (p_dim - chunk_start).min(8);
                let params: Vec<Dual<8>> = (0..p_dim)
                    .map(|idx| {
                        let d = if idx >= chunk_start && idx < chunk_start + chunk_len {
                            Dual::<8>::variable(x[idx], idx - chunk_start)
                        } else {
                            Dual::<8>::from_value(x[idx])
                        };
                        map_param(d, idx)
                    })
                    .collect();
                match eval_rhw_quotes(curve, pillar_times, quotes, cfg, &params) {
                    Ok(pvs) => {
                        for i in 0..m_quotes {
                            if chunk_start == 0 {
                                r_vec[i] = quotes[i].weight * (pvs[i].val - quotes[i].market_price);
                            }
                            for c in 0..chunk_len {
                                j_mat[(i, chunk_start + c)] = quotes[i].weight * pvs[i].d[c];
                            }
                        }
                    }
                    Err(_) => {
                        r_vec.fill(f64::NAN);
                        break;
                    }
                }
            }
            (r_vec, j_mat)
        },
        cfg.tol,
        cfg.max_iter,
    )
    .map_err(|e| RatesError::InvalidInput(format!("rHW LM calibration failed: {e}")))?;

    // Map converged log-coordinates directly to physical model parameters
    // and evaluate exact 2nd-order optimality derivatives wrt physical parameters theta.
    let phys_from_u = |u: f64, idx: usize| u.clamp(-28.0, 8.0).exp() + floor_for(idx);
    let a_star = phys_from_u(sol_raw[0], 0);
    let b_star = phys_from_u(sol_raw[1], 1);
    let sig_stars: Vec<f64> = (0..pillar_times.len())
        .map(|k| phys_from_u(sol_raw[2 + k], 2 + k))
        .collect();
    let mut theta_star = Vec::with_capacity(p_dim);
    theta_star.push(a_star);
    theta_star.push(b_star);
    theta_star.extend_from_slice(&sig_stars);

    let eval_dual2_pair = |a_idx: usize, b_idx: usize| -> Result<Vec<Dual2<2>>, RatesError> {
        let params: Vec<Dual2<2>> = (0..p_dim)
            .map(|idx| {
                if idx == a_idx {
                    Dual2::<2>::variable(theta_star[idx], 0)
                } else if idx == b_idx {
                    Dual2::<2>::variable(theta_star[idx], 1)
                } else {
                    Dual2::<2>::from_value(theta_star[idx])
                }
            })
            .collect();
        eval_rhw_quotes(curve, pillar_times, quotes, cfg, &params)
    };

    let mut residuals = vec![0.0; m_quotes];
    let mut j_phys = vec![0.0; m_quotes * p_dim];
    let mut d2_v = vec![0.0; m_quotes * p_dim * p_dim];
    for a in 0..p_dim {
        let diag_pvs = eval_dual2_pair(a, a)?;
        for i in 0..m_quotes {
            if a == 0 {
                residuals[i] = quotes[i].weight * (diag_pvs[i].val - quotes[i].market_price);
            }
            j_phys[i * p_dim + a] = quotes[i].weight * diag_pvs[i].d1[0];
            d2_v[(i * p_dim + a) * p_dim + a] = quotes[i].weight * diag_pvs[i].d2[0][0];
        }
        for b in (a + 1)..p_dim {
            let pair_pvs = eval_dual2_pair(a, b)?;
            for i in 0..m_quotes {
                let h_ab = quotes[i].weight * pair_pvs[i].d2[0][1];
                d2_v[(i * p_dim + a) * p_dim + b] = h_ab;
                d2_v[(i * p_dim + b) * p_dim + a] = h_ab;
            }
        }
    }

    // Optimality system G(theta, q) = J(theta)^T r(theta, q) = 0, with q_i = market_price_i:
    // dG_a / dtheta_b = sum_i (J_{i,a} J_{i,b} + r_i * d^2 r_i / (dtheta_a dtheta_b))
    // dG_a / dq_i     = -w_i * J_{i,a}.
    let mut h_opt = vec![0.0; p_dim * p_dim];
    let mut j_q = vec![0.0; p_dim * m_quotes];
    for a in 0..p_dim {
        for i in 0..m_quotes {
            j_q[a * m_quotes + i] = -quotes[i].weight * j_phys[i * p_dim + a];
        }
        for b in 0..p_dim {
            let mut acc = 0.0;
            for i in 0..m_quotes {
                acc += j_phys[i * p_dim + a] * j_phys[i * p_dim + b]
                    + residuals[i] * d2_v[(i * p_dim + a) * p_dim + b];
            }
            h_opt[a * p_dim + b] = acc;
        }
    }
    let sensitivity = IftSystemSensitivity::from_matrices(&h_opt, p_dim, p_dim, &j_q, m_quotes);
    let sq_sum: f64 = residuals.iter().map(|r| r * r).sum();
    let rmse = (sq_sum / m_quotes as f64).sqrt();

    let model = RandomizedHullWhite {
        a_hat: a_star,
        b_hat: b_star,
        theta_min: cfg.theta_min,
        sigma_pillars: pillar_times.iter().copied().zip(sig_stars).collect(),
        n_quad: cfg.n_quad,
    };

    Ok(CalibratedRhw {
        model,
        rmse,
        residuals,
        sensitivity,
    })
}

// ---------------------------------------------------------------------------
// 3. Fontana Affine Backward-Looking & Term-Basis RFR Caplets
//    (Fontana, arXiv:2202.09116v3)
// ---------------------------------------------------------------------------

/// Complex affine Riccati exponent pair `(A^X, B^X)` in `C x C`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AffineRiccatiExponent<T: Real = f64> {
    pub a_re: T,
    pub a_im: T,
    pub b_re: T,
    pub b_im: T,
}

/// Complex affine Riccati interface for shifted short-rate processes `r_t = varphi(t) + X_t`
/// calibrated identically to any initial `YieldTermStructure<T>`.
pub trait AffineShortRateProcess<T: Real>: Send + Sync {
    /// Validates model parameters.
    fn validate(&self) -> Result<(), RatesError>;

    /// Initial unshifted state `X_0` at `t = 0`.
    fn initial_state(&self) -> T;

    /// Unshifted state `X_t` at `valuation_t` (equals `initial_state()` when `valuation_t == 0`).
    fn state_at(&self, valuation_t: f64) -> T;

    /// Evaluates `(A^X(q, p; tau), B^X(q, p; tau))` in `C x C` such that
    /// `E[exp(-q * int_0^tau X_v dv + p * X_tau) | X_0 = x] = exp(A^X + B^X * x)`
    /// for `Re(q) >= 0` and `Re(p) <= 0`.
    fn unshifted_riccati_exponent(
        &self,
        int_weight_re: T,
        int_weight_im: T,
        terminal_re: T,
        terminal_im: T,
        tau: f64,
    ) -> Result<AffineRiccatiExponent<T>, RatesError>;

    /// Model zero-coupon bond price `P(t, u)` at `(t, X_t)` matched to `curve` at `t = 0`.
    fn zero_coupon_bond<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        t: f64,
        maturity_u: f64,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t.is_finite() || !maturity_u.is_finite() || t < 0.0 || maturity_u < t - 1e-12 {
                return Err(RatesError::InvalidInput(
                    "invalid bond dates in AffineShortRateProcess::zero_coupon_bond".into(),
                ));
            }
            if (maturity_u - t).abs() <= 1e-14 {
                return Ok(T::one());
            }
            let x0 = self.initial_state();
            let xt = self.state_at(t);
            let exp_u = self.unshifted_riccati_exponent(
                T::one(),
                T::zero(),
                T::zero(),
                T::zero(),
                maturity_u,
            )?;
            let exp_t =
                self.unshifted_riccati_exponent(T::one(), T::zero(), T::zero(), T::zero(), t)?;
            let exp_tau = self.unshifted_riccati_exponent(
                T::one(),
                T::zero(),
                T::zero(),
                T::zero(),
                maturity_u - t,
            )?;
            let pm_t = curve.discount_factor(t);
            let pm_u = curve.discount_factor(maturity_u);
            let phi_tu =
                (pm_t / pm_u).ln() + (exp_u.a_re - exp_t.a_re) + (exp_u.b_re - exp_t.b_re) * x0;
            Ok((-phi_tu + exp_tau.a_re + exp_tau.b_re * xt).exp())
        })
    }
}

/// Shifted Gaussian Hull-White short-rate process `r_t = varphi(t) + X_t`
/// (`dX_t = -a * X_t dt + sigma dW_t`) implementing [`AffineShortRateProcess`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GaussianHullWhiteProcess<T: Real = f64> {
    pub a: T,
    pub sigma: T,
    pub current_x: T,
}

impl<T: Real> GaussianHullWhiteProcess<T> {
    /// Creates a `GaussianHullWhiteProcess` with `X_0 = current_x = 0`.
    pub fn new(a: T, sigma: T) -> Self {
        Self {
            a,
            sigma,
            current_x: T::zero(),
        }
    }

    /// Creates a `GaussianHullWhiteProcess` with explicit state `current_x` at `t > 0`.
    pub fn with_state(a: T, sigma: T, current_x: T) -> Self {
        Self {
            a,
            sigma,
            current_x,
        }
    }
}

impl<T: Real> AffineShortRateProcess<T> for GaussianHullWhiteProcess<T> {
    fn validate(&self) -> Result<(), RatesError> {
        if ![self.a, self.sigma, self.current_x]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(RatesError::InvalidInput(
                "non-finite GaussianHullWhiteProcess parameters".into(),
            ));
        }
        if self.a.val() < 0.0 || self.sigma.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "GaussianHullWhiteProcess requires a >= 0 and sigma >= 0".into(),
            ));
        }
        Ok(())
    }

    fn initial_state(&self) -> T {
        T::zero()
    }

    fn state_at(&self, valuation_t: f64) -> T {
        if valuation_t <= 0.0 {
            T::zero()
        } else {
            self.current_x
        }
    }

    fn unshifted_riccati_exponent(
        &self,
        int_weight_re: T,
        int_weight_im: T,
        terminal_re: T,
        terminal_im: T,
        tau: f64,
    ) -> Result<AffineRiccatiExponent<T>, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !tau.is_finite() || tau < 0.0 {
                return Err(RatesError::InvalidInput(
                    "negative horizon tau in GaussianHullWhiteProcess".into(),
                ));
            }
            let q = Cplx::new(int_weight_re, int_weight_im);
            let p = Cplx::new(terminal_re, terminal_im);
            if tau == 0.0 {
                return Ok(AffineRiccatiExponent {
                    a_re: T::zero(),
                    a_im: T::zero(),
                    b_re: p.re,
                    b_im: p.im,
                });
            }
            let exp_neg_a = (-self.a * tau).exp();
            let b1 = b_factor_ad(self.a, tau);
            let b2 = b_factor_ad(self.a * 2.0, tau);
            let int_b_sq = integrated_decay_square(self.a * tau) * (tau * tau * tau);

            let b_out = p.scale(exp_neg_a).sub(q.scale(b1));
            let p_sq = p.mul(p);
            let pq = p.mul(q);
            let q_sq = q.mul(q);
            let bracket = p_sq
                .scale(b2)
                .sub(pq.scale(b1 * b1))
                .add(q_sq.scale(int_b_sq));
            let a_out = bracket.scale(self.sigma * self.sigma * 0.5);
            Ok(AffineRiccatiExponent {
                a_re: a_out.re,
                a_im: a_out.im,
                b_re: b_out.re,
                b_im: b_out.im,
            })
        })
    }
}

/// Shifted CIR++ with compound-Poisson exponential upward jumps (`JCIR++`):
/// `r_t = varphi(t) + X_t`, `dX_t = (alpha - beta * X_t) dt + sigma * sqrt(X_t) dW_t + dJ_t`,
/// with jump arrival intensity `jump_intensity >= 0` and mean jump size `jump_mean >= 0`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CirPlusPlusJumpProcess<T: Real = f64> {
    pub x0: T,
    pub alpha: T,
    pub beta: T,
    pub sigma: T,
    pub jump_intensity: T,
    pub jump_mean: T,
    pub current_x: Option<T>,
}

impl<T: Real> CirPlusPlusJumpProcess<T> {
    /// Creates a `JCIR++` process at `X_0 = x0`.
    pub fn new(x0: T, alpha: T, beta: T, sigma: T, jump_intensity: T, jump_mean: T) -> Self {
        Self {
            x0,
            alpha,
            beta,
            sigma,
            jump_intensity,
            jump_mean,
            current_x: None,
        }
    }

    /// Overrides the current state `X_t` for positive valuation times `t > 0`.
    pub fn with_current_state(mut self, xt: T) -> Self {
        self.current_x = Some(xt);
        self
    }
}

impl<T: Real> AffineShortRateProcess<T> for CirPlusPlusJumpProcess<T> {
    fn validate(&self) -> Result<(), RatesError> {
        if ![
            self.x0,
            self.alpha,
            self.beta,
            self.sigma,
            self.jump_intensity,
            self.jump_mean,
        ]
        .iter()
        .all(Real::all_lanes_finite)
            || self
                .current_x
                .is_some_and(|x| !x.all_lanes_finite() || x.val() < 0.0)
        {
            return Err(RatesError::InvalidInput(
                "non-finite or negative state in CirPlusPlusJumpProcess".into(),
            ));
        }
        if self.x0.val() < 0.0
            || self.alpha.val() < 0.0
            || self.beta.val() <= 0.0
            || self.sigma.val() < 0.0
            || self.jump_intensity.val() < 0.0
            || self.jump_mean.val() < 0.0
        {
            return Err(RatesError::InvalidInput(
                "CirPlusPlusJumpProcess requires x0, alpha, sigma, jump_intensity, jump_mean >= 0 and beta > 0".into(),
            ));
        }
        Ok(())
    }

    fn initial_state(&self) -> T {
        self.x0
    }

    fn state_at(&self, valuation_t: f64) -> T {
        if valuation_t <= 0.0 {
            self.x0
        } else {
            self.current_x.unwrap_or(self.x0)
        }
    }

    fn unshifted_riccati_exponent(
        &self,
        int_weight_re: T,
        int_weight_im: T,
        terminal_re: T,
        terminal_im: T,
        tau: f64,
    ) -> Result<AffineRiccatiExponent<T>, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !tau.is_finite() || tau < 0.0 {
                return Err(RatesError::InvalidInput(
                    "negative horizon tau in CirPlusPlusJumpProcess".into(),
                ));
            }
            let q = Cplx::new(int_weight_re, int_weight_im);
            let p = Cplx::new(terminal_re, terminal_im);
            if tau == 0.0 {
                return Ok(AffineRiccatiExponent {
                    a_re: T::zero(),
                    a_im: T::zero(),
                    b_re: p.re,
                    b_im: p.im,
                });
            }
            if q.re.val() < -1e-12 || p.re.val() > 1e-12 {
                return Err(RatesError::InvalidInput(
                    "CirPlusPlusJumpProcess requires damped contour Re(q) >= 0 and Re(p) <= 0"
                        .into(),
                ));
            }

            let beta_c = Cplx::from_real(self.beta);
            let sig2 = self.sigma * self.sigma;
            // gamma = sqrt(beta^2 + 2*sigma^2*q) lies strictly in Re(gamma) >= beta > 0.
            let disc = Cplx::from_real(self.beta * self.beta).add(q.scale(sig2 * 2.0));
            let gamma = disc.sqrt_cut_plane();
            let gamma_tau = gamma.scale_f64(tau);
            let exp_neg_gamma = Cplx::new(-gamma_tau.re, -gamma_tau.im).exp();
            let s_gamma = cplx_decay_ratio(gamma_tau).scale_f64(tau);
            let gamma_plus_beta = gamma.add(beta_c);

            // eta = q / (gamma + beta) + p / 2; D(tau) = 1 - sigma^2 * eta * S_gamma(tau).
            let q_over_gpb = q.div(gamma_plus_beta);
            let eta = q_over_gpb.add(p.scale_f64(0.5));
            let w_cir = eta.mul(s_gamma).scale(-sig2);
            let denom_b = Cplx::one().add(w_cir);
            // (gamma - beta)/2 * p - q = (sigma^2 * q / (gamma + beta)) * p - q.
            let c_tilde = q_over_gpb.scale(sig2).mul(p).sub(q);
            let num_b = p.mul(exp_neg_gamma).add(c_tilde.mul(s_gamma));
            let b_out = num_b.div(denom_b);

            // Diffusion integral int_0^tau B(u) du without sigma -> 0 singularity or branch cuts.
            let w_cir_mag_sq = w_cir.re.val() * w_cir.re.val() + w_cir.im.val() * w_cir.im.val();
            let int_b = if w_cir_mag_sq <= 0.0625 || sig2.val() <= 1e-10 {
                let term1 = q_over_gpb.scale_f64(-2.0 * tau);
                let term2 = eta
                    .mul(s_gamma)
                    .scale_f64(2.0)
                    .mul(cplx_log1p_over_x(w_cir));
                term1.add(term2)
            } else {
                let d0 = gamma_plus_beta.sub(p.scale(sig2));
                let d1 = gamma.sub(beta_c).add(p.scale(sig2));
                let ratio = d1.div(d0);
                let ln_d = Cplx::one()
                    .add(ratio.mul(exp_neg_gamma))
                    .ln_cut_plane()
                    .sub(Cplx::one().add(ratio).ln_cut_plane());
                let gamma_minus_beta_half = q_over_gpb.scale(sig2);
                gamma_minus_beta_half
                    .scale_f64(tau)
                    .add(ln_d)
                    .scale(T::from_f64(-2.0) / sig2)
            };
            let mut a_out = int_b.scale(self.alpha);

            // Exact compound-Poisson exponential-jump integral lambda_J * int_0^tau mu_J*B / (1 - mu_J*B) du.
            if self.jump_intensity.val() > 0.0 && self.jump_mean.val() > 0.0 {
                let mu_j = self.jump_mean;
                let one_minus_mu_p = Cplx::one().sub(p.scale(mu_j));
                let g0_hat = c_tilde.div(gamma).scale(mu_j);
                let g1_hat = p.scale(mu_j).sub(g0_hat);
                let d0_over_2g = gamma_plus_beta.sub(p.scale(sig2)).div(gamma.scale_f64(2.0));
                let f0_hat = d0_over_2g.sub(g0_hat);
                let f1_hat = one_minus_mu_p.sub(f0_hat);

                let w_jump = f1_hat
                    .mul(gamma)
                    .mul(s_gamma)
                    .div(one_minus_mu_p)
                    .scale_f64(-1.0);
                let w_jump_mag_sq =
                    w_jump.re.val() * w_jump.re.val() + w_jump.im.val() * w_jump.im.val();
                let int_jump = if w_jump_mag_sq <= 0.0625 {
                    let lead = g0_hat.div(f0_hat).scale_f64(tau);
                    let num_diff = g1_hat.mul(f0_hat).sub(g0_hat.mul(f1_hat));
                    let rem = num_diff
                        .div(f0_hat.mul(one_minus_mu_p))
                        .mul(s_gamma)
                        .mul(cplx_log1p_over_x(w_jump));
                    lead.add(rem)
                } else {
                    let lead = g0_hat.div(f0_hat).scale_f64(tau);
                    let num_diff = g1_hat.mul(f0_hat).sub(g0_hat.mul(f1_hat));
                    let f_tau = f0_hat.add(f1_hat.mul(exp_neg_gamma));
                    let ln_ratio = f_tau.div(one_minus_mu_p).ln_cut_plane();
                    let rem = num_diff.div(gamma.mul(f0_hat).mul(f1_hat)).mul(ln_ratio);
                    lead.sub(rem)
                };
                a_out = a_out.add(int_jump.scale(self.jump_intensity));
            }

            Ok(AffineRiccatiExponent {
                a_re: a_out.re,
                a_im: a_out.im,
                b_re: b_out.re,
                b_im: b_out.im,
            })
        })
    }
}

/// Option payoff varieties in Fontana's affine RFR framework.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AffineRfrOptionKind {
    ForwardLookingCaplet,
    ForwardLookingFloorlet,
    BackwardLookingCaplet,
    BackwardLookingFloorlet,
    TermBasisCaplet,
}

/// Prices a strike strip of forward-looking, backward-looking (pre-accrual `t <= S` and
/// in-accrual `S < t <= T`), and term-basis RFR caplets/floorlets via strike-shared
/// `ExpSinh` quadrature along the damped contour `z = 0.5 - i * lambda`.
#[allow(clippy::too_many_arguments)]
pub fn price_affine_rfr_caplet_strip<
    T: Real,
    A: AffineShortRateProcess<T>,
    C: YieldTermStructure<T>,
>(
    model: &A,
    curve: &C,
    kind: AffineRfrOptionKind,
    valuation_t: f64,
    start_s: f64,
    end_t: f64,
    strikes: &[T],
    accrued_compound: Option<T>,
) -> Result<Vec<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        if !valuation_t.is_finite()
            || !start_s.is_finite()
            || !end_t.is_finite()
            || valuation_t < 0.0
            || start_s < 0.0
            || end_t <= start_s
            || valuation_t > end_t + 1e-12
        {
            return Err(RatesError::InvalidInput(
                "invalid dates in price_affine_rfr_caplet_strip (require 0 <= t <= T and S < T)"
                    .into(),
            ));
        }
        if strikes.is_empty() || strikes.iter().any(|k| !k.all_lanes_finite()) {
            return Err(RatesError::InvalidInput(
                "strikes must be non-empty and finite".into(),
            ));
        }
        let tau = end_t - start_s;
        if strikes.iter().any(|k| 1.0 + tau * k.val() <= 1e-10) {
            return Err(RatesError::InvalidInput(
                "extended strike K_tilde = 1 + (T - S)*K must be strictly positive".into(),
            ));
        }

        let in_accrual = valuation_t > start_s + 1e-14;
        if in_accrual
            && matches!(
                kind,
                AffineRfrOptionKind::ForwardLookingCaplet
                    | AffineRfrOptionKind::ForwardLookingFloorlet
                    | AffineRfrOptionKind::TermBasisCaplet
            )
            && accrued_compound.is_none()
        {
            return Err(RatesError::InvalidInput(
                "accrued_compound is required when valuation_t > start_s".into(),
            ));
        }
        if let Some(acc) = accrued_compound
            && (!acc.all_lanes_finite() || acc.val() <= 0.0)
        {
            return Err(RatesError::InvalidInput(
                "accrued_compound must be finite and strictly positive".into(),
            ));
        }

        let x0 = model.initial_state();
        let xt = model.state_at(valuation_t);
        let real_bond_exp = |h: f64| -> Result<(T, T), RatesError> {
            let exp_h =
                model.unshifted_riccati_exponent(T::one(), T::zero(), T::zero(), T::zero(), h)?;
            Ok((exp_h.a_re, exp_h.b_re))
        };
        let shift_integral = |u1: f64, u2: f64| -> Result<T, RatesError> {
            if (u2 - u1).abs() <= 1e-14 {
                return Ok(T::zero());
            }
            let (a1, b1) = real_bond_exp(u1)?;
            let (a2, b2) = real_bond_exp(u2)?;
            let pm1 = curve.discount_factor(u1);
            let pm2 = curve.discount_factor(u2);
            Ok((pm1 / pm2).ln() + (a2 - a1) + (b2 - b1) * x0)
        };

        let p_t_end = model.zero_coupon_bond(curve, valuation_t.min(end_t), end_t)?;

        // In-accrual deterministic payoff for forward-looking options already fixed at S.
        if in_accrual
            && matches!(
                kind,
                AffineRfrOptionKind::ForwardLookingCaplet
                    | AffineRfrOptionKind::ForwardLookingFloorlet
            )
        {
            let gross_fixed = accrued_compound.unwrap();
            return Ok(strikes
                .iter()
                .map(|&k| {
                    let k_tilde = T::one() + k * tau;
                    let intrinsic = if kind == AffineRfrOptionKind::ForwardLookingCaplet {
                        (gross_fixed - k_tilde).max_val(T::zero())
                    } else {
                        (k_tilde - gross_fixed).max_val(T::zero())
                    };
                    p_t_end * intrinsic
                })
                .collect());
        }

        if in_accrual {
            let a_st = accrued_compound.ok_or_else(|| {
                RatesError::InvalidInput(
                "accrued_compound = Some(A_{S,t}) required for in-accrual valuation_t > start_s"
                    .into(),
            )
            })?;
            let rem = (end_t - valuation_t).max(0.0);
            if rem <= 1e-13 {
                return Ok(strikes
                    .iter()
                    .map(|&k| {
                        let k_tilde = T::one() + k * tau;
                        match kind {
                            AffineRfrOptionKind::BackwardLookingCaplet
                            | AffineRfrOptionKind::TermBasisCaplet => {
                                (a_st - k_tilde).max_val(T::zero())
                            }
                            AffineRfrOptionKind::BackwardLookingFloorlet => {
                                (k_tilde - a_st).max_val(T::zero())
                            }
                            _ => T::zero(),
                        }
                    })
                    .collect());
            }

            let phi_t_end = shift_integral(valuation_t, end_t)?;
            let eval_psi_in = |z_re: T, z_im: T| -> Result<Cplx<T>, RatesError> {
                let z = Cplx::new(z_re, z_im);
                let r2 = model.unshifted_riccati_exponent(z_re, z_im, T::zero(), T::zero(), rem)?;
                let expo = z
                    .scale(-phi_t_end)
                    .add(Cplx::new(r2.a_re, r2.a_im))
                    .add(Cplx::new(r2.b_re, r2.b_im).scale(xt));
                Ok(expo.exp())
            };

            let eff_strikes: Vec<T> = strikes
                .iter()
                .map(|&k| (T::one() + k * tau) / a_st)
                .collect();
            let g_vals =
                evaluate_damped_expsinh_strip(T::one(), p_t_end, &eff_strikes, eval_psi_in)?;
            return Ok(strikes
                .iter()
                .enumerate()
                .map(|(idx, &k)| {
                    let k_tilde = T::one() + k * tau;
                    let caplet = a_st * g_vals[idx];
                    match kind {
                        AffineRfrOptionKind::BackwardLookingCaplet
                        | AffineRfrOptionKind::TermBasisCaplet => caplet,
                        AffineRfrOptionKind::BackwardLookingFloorlet => {
                            caplet - (a_st - k_tilde * p_t_end)
                        }
                        _ => T::zero(),
                    }
                })
                .collect());
        }

        // Pre-accrual valuation (0 <= valuation_t <= start_s).
        let p_t_s = model.zero_coupon_bond(curve, valuation_t, start_s)?;
        let phi_t_s = shift_integral(valuation_t, start_s)?;
        let phi_s_end = shift_integral(start_s, end_t)?;
        let (a1_st, b1_st) = real_bond_exp(tau)?;
        let dt_pre = (start_s - valuation_t).max(0.0);

        // At t == S, ForwardLookingCaplet / Floorlet is deterministic given X_S = xt.
        if dt_pre <= 1e-13
            && matches!(
                kind,
                AffineRfrOptionKind::ForwardLookingCaplet
                    | AffineRfrOptionKind::ForwardLookingFloorlet
            )
        {
            return Ok(strikes
                .iter()
                .map(|&k| {
                    let k_tilde = T::one() + k * tau;
                    if kind == AffineRfrOptionKind::ForwardLookingCaplet {
                        (T::one() - k_tilde * p_t_end).max_val(T::zero())
                    } else {
                        (k_tilde * p_t_end - T::one()).max_val(T::zero())
                    }
                })
                .collect());
        }

        let eval_psi_pre = |z_re: T, z_im: T| -> Result<Cplx<T>, RatesError> {
            let z = Cplx::new(z_re, z_im);
            match kind {
                AffineRfrOptionKind::BackwardLookingCaplet
                | AffineRfrOptionKind::BackwardLookingFloorlet => {
                    let r2 =
                        model.unshifted_riccati_exponent(z_re, z_im, T::zero(), T::zero(), tau)?;
                    let r1 = model.unshifted_riccati_exponent(
                        T::one(),
                        T::zero(),
                        r2.b_re,
                        r2.b_im,
                        dt_pre,
                    )?;
                    let expo = Cplx::from_real(-phi_t_s)
                        .sub(z.scale(phi_s_end))
                        .add(Cplx::new(r2.a_re + r1.a_re, r2.a_im + r1.a_im))
                        .add(Cplx::new(r1.b_re, r1.b_im).scale(xt));
                    Ok(expo.exp())
                }
                AffineRfrOptionKind::ForwardLookingCaplet
                | AffineRfrOptionKind::ForwardLookingFloorlet => {
                    let term_p = z.scale(b1_st);
                    let r1 = model.unshifted_riccati_exponent(
                        T::one(),
                        T::zero(),
                        term_p.re,
                        term_p.im,
                        dt_pre,
                    )?;
                    let expo = Cplx::from_real(-phi_t_s)
                        .add(z.scale(a1_st - phi_s_end))
                        .add(Cplx::new(r1.a_re, r1.a_im))
                        .add(Cplx::new(r1.b_re, r1.b_im).scale(xt));
                    Ok(expo.exp())
                }
                AffineRfrOptionKind::TermBasisCaplet => {
                    let r2 =
                        model.unshifted_riccati_exponent(z_re, z_im, T::zero(), T::zero(), tau)?;
                    let p_s = Cplx::new(r2.b_re, r2.b_im).sub(z.scale(b1_st));
                    let r1 = model.unshifted_riccati_exponent(
                        T::one(),
                        T::zero(),
                        p_s.re,
                        p_s.im,
                        dt_pre,
                    )?;
                    let expo = Cplx::from_real(-phi_t_s)
                        .add(Cplx::new(r2.a_re + r1.a_re, r2.a_im + r1.a_im))
                        .sub(z.scale(a1_st))
                        .add(Cplx::new(r1.b_re, r1.b_im).scale(xt));
                    Ok(expo.exp())
                }
            }
        };

        let psi_at_one = match kind {
            AffineRfrOptionKind::TermBasisCaplet => eval_psi_pre(T::one(), T::zero())?.re,
            _ => p_t_end,
        };
        let k_tildes: Vec<T> = strikes.iter().map(|&k| T::one() + k * tau).collect();
        let caplet_strip =
            evaluate_damped_expsinh_strip(p_t_s, psi_at_one, &k_tildes, eval_psi_pre)?;

        Ok(strikes
            .iter()
            .enumerate()
            .map(|(idx, &k)| {
                let k_tilde = T::one() + k * tau;
                let cap = caplet_strip[idx];
                match kind {
                    AffineRfrOptionKind::ForwardLookingCaplet
                    | AffineRfrOptionKind::BackwardLookingCaplet
                    | AffineRfrOptionKind::TermBasisCaplet => cap,
                    AffineRfrOptionKind::ForwardLookingFloorlet
                    | AffineRfrOptionKind::BackwardLookingFloorlet => {
                        cap - (p_t_s - k_tilde * p_t_end)
                    }
                }
            })
            .collect())
    })
}

/// Evaluates `E[D * (1 - kappa_j * exp(-Y))_+]` across all `kappa_j` simultaneously using
/// strike-shared `ExpSinh` quadrature along `z = 0.5 - i * lambda`:
/// `psi_0 - (1 / pi) * int_0^inf Re[ kappa_j^(0.5 - i*lambda) / (0.25 + lambda^2) * Psi(0.5 - i*lambda) ] d_lambda`.
fn evaluate_damped_expsinh_strip<T, F>(
    psi_zero: T,
    psi_one: T,
    kappas: &[T],
    eval_psi: F,
) -> Result<Vec<T>, RatesError>
where
    T: Real,
    F: Fn(T, T) -> Result<Cplx<T>, RatesError>,
{
    let psi_half = eval_psi(T::from_f64(0.5), T::zero())?.re;
    // Estimate primal variance scale v_0 from second difference of ln Psi(z) on {0, 0.5, 1};
    // hold `s0` strictly detached (`f64`) so quadrature nodes carry zero AD kinks.
    let v_ad = (psi_zero.ln() + psi_one.ln() - psi_half.ln() * 2.0) * 4.0;
    let v0 = v_ad.val().max(0.0);

    if v0 <= 1e-18 {
        return Ok(kappas
            .iter()
            .map(|&kap| (psi_zero - kap * psi_one).max_val(T::zero()))
            .collect());
    }

    // For ultra-tiny variance (e.g. t -> T^- intrinsic limit where v0 < 1e-9), subtract a
    // pole-matched smooth Gaussian control variate cancelling z = 0 and z = 1 identically.
    let use_cv = v0 < 1e-9;
    let (m_cv, v_cv) = if use_cv {
        let v_pos = v_ad.max_val(T::from_f64(1e-18));
        ((psi_zero / psi_one).ln(), v_pos)
    } else {
        (T::zero(), T::zero())
    };

    // Quantize primal `s0` to a power of two so quadrature nodes are locally constant under
    // both AD and finite-difference perturbations, and use `alpha_de = 0.7` in `ExpSinh`
    // to maintain wide strip analyticity and fine phase resolution on `JCIR++` tails.
    let s0_raw = (1.0 / v0.sqrt()).clamp(0.5, 1e8);
    let s0 = 2.0_f64.powi(s0_raw.log2().round() as i32);
    const ALPHA_DE: f64 = 0.7;
    const T_MIN: f64 = -5.5;
    const T_MAX: f64 = 3.8;
    const N_NODES: usize = 520;
    let h = (T_MAX - T_MIN) / (N_NODES - 1) as f64;
    let inv_pi = std::f64::consts::FRAC_1_PI;

    let ln_kappas: Vec<T> = kappas.iter().map(|&kap| kap.ln()).collect();
    let sqrt_kappas: Vec<T> = kappas.iter().map(|&kap| kap.sqrt()).collect();
    let mut integrals = vec![T::zero(); kappas.len()];

    for q_idx in 0..N_NODES {
        let t_node = T_MIN + q_idx as f64 * h;
        let sh = t_node.sinh();
        let ch = t_node.cosh();
        let arg = ALPHA_DE * sh;
        if arg > 52.0 {
            continue;
        }
        let lambda = s0 * arg.exp();
        let dlambda = lambda * ALPHA_DE * ch * h;
        let weight = dlambda * inv_pi / (0.25 + lambda * lambda);
        if weight <= 1e-30 {
            continue;
        }

        let mut psi_z = eval_psi(T::from_f64(0.5), T::from_f64(-lambda))?;
        if use_cv {
            let z = Cplx::new(T::from_f64(0.5), T::from_f64(-lambda));
            let z_m1 = Cplx::new(T::from_f64(-0.5), T::from_f64(-lambda));
            let cv_exp = z
                .scale(-m_cv)
                .add(z.mul(z_m1).scale(v_cv * 0.5))
                .exp()
                .scale(psi_zero);
            psi_z = psi_z.sub(cv_exp);
        }

        for s_idx in 0..kappas.len() {
            let phase = -ln_kappas[s_idx] * lambda;
            // Re[ (cos(phase) + i*sin(phase)) * (psi_re + i*psi_im) ]
            let re_part = phase.cos() * psi_z.re - phase.sin() * psi_z.im;
            integrals[s_idx] += sqrt_kappas[s_idx] * re_part * weight;
        }
    }

    if use_cv {
        let sig_cv = v_cv.sqrt();
        Ok(kappas
            .iter()
            .enumerate()
            .map(|(idx, &kap)| {
                // Smooth analytical Gaussian expectation E[psi_0 * (1 - kap * exp(-Y_cv))_+]
                // where E[exp(-Y_cv)] = psi_1 / psi_0 => Y_cv ~ N(m_cv + 0.5*v_cv, v_cv).
                let d1 = (m_cv - ln_kappas[idx] + v_cv * 0.5) / sig_cv;
                let d2 = d1 - sig_cv;
                let cv_price = psi_zero * d1.norm_cdf() - kap * psi_one * d2.norm_cdf();
                cv_price - integrals[idx]
            })
            .collect())
    } else {
        Ok(integrals
            .into_iter()
            .map(|int_val| psi_zero - int_val)
            .collect())
    }
}
