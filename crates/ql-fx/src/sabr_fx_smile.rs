//! `rateslib`/Clark SABR FX delta-smile calibration, strike-from-delta inversion,
//! and sticky-strike vs sticky-delta vega Jacobians with exact `<T: Real>` AD.

use crate::black_delta::{
    FxDeltaCalculator, FxDeltaConvention, FxDeltaError, FxOptionSide, log_ratio,
};
use crate::{garman_kohlhagen_price, garman_kohlhagen_spot_delta, garman_kohlhagen_vega};
use nalgebra::{Matrix3, Vector3};
use ql_ad::{Dual, Dual2, Real, try_ift_lift_1d};
use ql_math::try_inv_norm_cdf;
use thiserror::Error;

/// Errors returned by SABR FX delta-smile evaluation, strike inversion, and calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SabrFxSmileError {
    #[error("invalid FX market input: {0}")]
    InvalidInput(&'static str),
    #[error("invalid SABR parameter: {0}")]
    InvalidParams(&'static str),
    #[error("invalid FX smile market quotes: {0}")]
    InvalidQuotes(&'static str),
    #[error("FX strike-from-delta solver failed: {0}")]
    DeltaSolverFailed(&'static str),
    #[error("SABR FX smile calibration failed: {0}")]
    CalibrationFailed(&'static str),
    #[error("singular or ill-conditioned SABR Jacobian: {0}")]
    SingularJacobian(&'static str),
    #[error(transparent)]
    Delta(#[from] FxDeltaError),
}

/// FX delta quotation convention aligned with [`FxDeltaConvention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SabrFxDeltaConvention {
    /// Unadjusted spot delta: $\Delta = \phi\,e^{-r_f T}\Phi(\phi d_1)$.
    SpotUnadjusted,
    /// Unadjusted forward delta: $\Delta = \phi\,\Phi(\phi d_1)$.
    ForwardUnadjusted,
    /// Premium-adjusted spot delta: $\Delta = \phi\,e^{-r_f T}(K/F)\Phi(\phi d_2)$.
    SpotPremiumAdjusted,
    /// Premium-adjusted forward delta: $\Delta = \phi\,(K/F)\Phi(\phi d_2)$.
    ForwardPremiumAdjusted,
}

impl SabrFxDeltaConvention {
    #[inline]
    pub fn is_spot(self) -> bool {
        matches!(self, Self::SpotUnadjusted | Self::SpotPremiumAdjusted)
    }

    #[inline]
    pub fn is_premium_adjusted(self) -> bool {
        matches!(
            self,
            Self::SpotPremiumAdjusted | Self::ForwardPremiumAdjusted
        )
    }

    /// Sign factor $\eta_0$ in the ATM delta-neutral straddle relation
    /// $\ln(K_{\mathrm{ATM}}/F) = \eta_0 \sigma(K_{\mathrm{ATM}})^2 T$
    /// (`+0.5` unadjusted, `-0.5` premium-adjusted).
    #[inline]
    pub fn atm_eta(self) -> f64 {
        if self.is_premium_adjusted() {
            -0.5
        } else {
            0.5
        }
    }

    #[inline]
    pub fn to_fx_delta_convention(self) -> FxDeltaConvention {
        self.into()
    }
}

impl From<SabrFxDeltaConvention> for FxDeltaConvention {
    #[inline]
    fn from(value: SabrFxDeltaConvention) -> Self {
        match value {
            SabrFxDeltaConvention::SpotUnadjusted => Self::Spot,
            SabrFxDeltaConvention::ForwardUnadjusted => Self::Forward,
            SabrFxDeltaConvention::SpotPremiumAdjusted => Self::PremiumAdjustedSpot,
            SabrFxDeltaConvention::ForwardPremiumAdjusted => Self::PremiumAdjustedForward,
        }
    }
}

impl From<FxDeltaConvention> for SabrFxDeltaConvention {
    #[inline]
    fn from(value: FxDeltaConvention) -> Self {
        match value {
            FxDeltaConvention::Spot => Self::SpotUnadjusted,
            FxDeltaConvention::Forward => Self::ForwardUnadjusted,
            FxDeltaConvention::PremiumAdjustedSpot => Self::SpotPremiumAdjusted,
            FxDeltaConvention::PremiumAdjustedForward => Self::ForwardPremiumAdjusted,
        }
    }
}

/// Lognormal Hagan SABR smile parameters $(\alpha, \beta, \rho, \nu)$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SabrFxSmileParams<T: Real = f64> {
    pub alpha: T,
    pub beta: T,
    pub rho: T,
    pub nu: T,
}

impl<T: Real> SabrFxSmileParams<T> {
    /// Validated SABR parameter constructor requiring $\alpha > 0$, $\beta \in [0, 1]$,
    /// $\rho \in (-1, 1)$, and $\nu \ge 0$.
    pub fn try_new(alpha: T, beta: T, rho: T, nu: T) -> Result<Self, SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let p = Self {
                alpha,
                beta,
                rho,
                nu,
            };
            p.validate()?;
            Ok(p)
        })
    }

    pub fn validate(&self) -> Result<(), SabrFxSmileError> {
        if ![self.alpha, self.beta, self.rho, self.nu]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(SabrFxSmileError::InvalidParams(
                "all SABR parameters and derivative lanes must be finite",
            ));
        }
        if self.alpha.val() <= 0.0 {
            return Err(SabrFxSmileError::InvalidParams(
                "alpha must be strictly positive",
            ));
        }
        if !(0.0..=1.0).contains(&self.beta.val()) {
            return Err(SabrFxSmileError::InvalidParams("beta must lie in [0, 1]"));
        }
        if self.rho.val().abs() >= 1.0 {
            return Err(SabrFxSmileError::InvalidParams(
                "rho must lie strictly inside (-1, 1)",
            ));
        }
        if self.nu.val() < 0.0 {
            return Err(SabrFxSmileError::InvalidParams("nu must be non-negative"));
        }
        Ok(())
    }

    #[inline]
    fn primal(&self) -> SabrFxSmileParams<f64> {
        SabrFxSmileParams {
            alpha: self.alpha.val(),
            beta: self.beta.val(),
            rho: self.rho.val(),
            nu: self.nu.val(),
        }
    }
}

/// FX volatility smile market quotes: ATM-DNS vol, 25D risk reversal / butterfly,
/// and optional 10D risk reversal / butterfly for 5-point least-squares calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FxMarketSmileQuotes<T: Real = f64> {
    pub atm_dns_vol: T,
    pub rr_25d: T,
    pub bf_25d: T,
    pub rr_10d: Option<T>,
    pub bf_10d: Option<T>,
}

impl<T: Real> FxMarketSmileQuotes<T> {
    /// 3-point market quote set `{ATM-DNS, 25D-RR, 25D-BF}`.
    pub fn three_point(atm_dns_vol: T, rr_25d: T, bf_25d: T) -> Self {
        Self {
            atm_dns_vol,
            rr_25d,
            bf_25d,
            rr_10d: None,
            bf_10d: None,
        }
    }

    /// 5-point market quote set `{ATM-DNS, 25D-RR, 25D-BF, 10D-RR, 10D-BF}`.
    pub fn five_point(atm_dns_vol: T, rr_25d: T, bf_25d: T, rr_10d: T, bf_10d: T) -> Self {
        Self {
            atm_dns_vol,
            rr_25d,
            bf_25d,
            rr_10d: Some(rr_10d),
            bf_10d: Some(bf_10d),
        }
    }

    #[inline]
    pub fn vol_25d_put(&self) -> T {
        self.atm_dns_vol + self.bf_25d - self.rr_25d * 0.5
    }

    #[inline]
    pub fn vol_25d_call(&self) -> T {
        self.atm_dns_vol + self.bf_25d + self.rr_25d * 0.5
    }

    #[inline]
    pub fn vol_10d_put(&self) -> Option<T> {
        Some(self.atm_dns_vol + self.bf_10d? - self.rr_10d? * 0.5)
    }

    #[inline]
    pub fn vol_10d_call(&self) -> Option<T> {
        Some(self.atm_dns_vol + self.bf_10d? + self.rr_10d? * 0.5)
    }

    #[inline]
    pub fn has_10d(&self) -> bool {
        self.rr_10d.is_some() && self.bf_10d.is_some()
    }

    pub fn validate(&self) -> Result<(), SabrFxSmileError> {
        if ![self.atm_dns_vol, self.rr_25d, self.bf_25d]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(SabrFxSmileError::InvalidQuotes(
                "ATM and 25D quotes must be finite",
            ));
        }
        let (atm, rr25, bf25) = (self.atm_dns_vol.val(), self.rr_25d.val(), self.bf_25d.val());
        if atm <= 0.0 {
            return Err(SabrFxSmileError::InvalidQuotes(
                "atm_dns_vol must be strictly positive",
            ));
        }
        if (atm + bf25 - 0.5 * rr25) <= 0.0 || (atm + bf25 + 0.5 * rr25) <= 0.0 {
            return Err(SabrFxSmileError::InvalidQuotes(
                "implied 25D put and call volatilities must be strictly positive",
            ));
        }
        match (self.rr_10d, self.bf_10d) {
            (None, None) => Ok(()),
            (Some(rr10), Some(bf10)) => {
                if !rr10.all_lanes_finite() || !bf10.all_lanes_finite() {
                    return Err(SabrFxSmileError::InvalidQuotes("10D quotes must be finite"));
                }
                let (r10, b10) = (rr10.val(), bf10.val());
                if (atm + b10 - 0.5 * r10) <= 0.0 || (atm + b10 + 0.5 * r10) <= 0.0 {
                    return Err(SabrFxSmileError::InvalidQuotes(
                        "implied 10D put and call volatilities must be strictly positive",
                    ));
                }
                Ok(())
            }
            _ => Err(SabrFxSmileError::InvalidQuotes(
                "rr_10d and bf_10d must either both be Some or both be None",
            )),
        }
    }
}

/// 3x3 FX smile quote-to-SABR-parameter Jacobian and its inverse.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SabrFxQuoteJacobian<T: Real = f64> {
    /// $J_{q,\theta} = \partial (\sigma_{\mathrm{ATM}}, \mathrm{RR}_{25}, \mathrm{BF}_{25}) / \partial (\alpha, \rho, \nu)$, row-major.
    pub dquote_dparam: [[T; 3]; 3],
    /// $J_{\theta,q} = J_{q,\theta}^{-1} = \partial (\alpha, \rho, \nu) / \partial (\sigma_{\mathrm{ATM}}, \mathrm{RR}_{25}, \mathrm{BF}_{25})$, row-major.
    pub dparam_dquote: [[T; 3]; 3],
    /// Ordered pillar strikes $[K_{25P}, K_{\mathrm{ATM}}, K_{25C}]$.
    pub pillar_strikes: [T; 3],
    /// Implied market quotes $[\sigma_{\mathrm{ATM}}, \mathrm{RR}_{25}, \mathrm{BF}_{25}]$.
    pub quotes: [T; 3],
}

/// Sticky-strike vs sticky-delta option vega and spot-delta decomposition on a SABR FX smile.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SabrFxOptionVegaReport<T: Real = f64> {
    pub price: T,
    pub implied_vol: T,
    pub bs_vega: T,
    /// Pure Garman-Kohlhagen sticky-strike spot delta $\partial V_{\mathrm{GK}}/\partial S \big|_{\sigma}$.
    pub sticky_strike_delta: T,
    /// Sticky-SABR spot delta (holding $\alpha, \rho, \nu$ fixed): $\Delta_{\mathrm{SS}} + \mathcal{V}_{\mathrm{BS}}\partial \sigma / \partial S$.
    pub sticky_sabr_delta: T,
    /// Sticky-delta spot delta (holding market quotes $\sigma_{\mathrm{ATM}}, \mathrm{RR}_{25}, \mathrm{BF}_{25}$ fixed).
    pub sticky_delta_delta: T,
    /// Fixed-strike option parameter sensitivities $[\partial V/\partial\alpha, \partial V/\partial\rho, \partial V/\partial\nu]$.
    pub param_vega: [T; 3],
    /// Sticky-strike implied-vol sensitivities $[\partial\sigma(K)/\partial\sigma_{\mathrm{ATM}}, \partial\sigma(K)/\partial\mathrm{RR}_{25}, \partial\sigma(K)/\partial\mathrm{BF}_{25}]$.
    pub sticky_strike_vol_weights: [T; 3],
    /// Sticky-delta implied-vol sensitivities $[d\sigma(K(\Delta))/d\sigma_{\mathrm{ATM}}, d\sigma(K(\Delta))/d\mathrm{RR}_{25}, d\sigma(K(\Delta))/d\mathrm{BF}_{25}]$.
    pub sticky_delta_vol_weights: [T; 3],
    /// Sticky-strike option quote-vega $[\partial V/\partial\sigma_{\mathrm{ATM}}, \partial V/\partial\mathrm{RR}_{25}, \partial V/\partial\mathrm{BF}_{25}]$ (matches bump-and-recalibrate).
    pub sticky_strike_quote_vega: [T; 3],
    /// Sticky-delta option quote-vega (delta-fixed smile bump convention).
    pub sticky_delta_quote_vega: [T; 3],
}

/// Calibrated SABR FX delta-smile result returned by [`try_calibrate_sabr_fx_smile`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SabrFxCalibrationResult<T: Real = f64> {
    pub smile: SabrFxDeltaSmileSection<T>,
    pub fitted_quotes: FxMarketSmileQuotes<T>,
    pub rms_error: f64,
    pub iterations: usize,
}

// -----------------------------------------------------------------------------
// Smooth C-infinity Hagan lognormal SABR kernel + local Jet<T, M> helper
// -----------------------------------------------------------------------------

/// Smooth cancellation-free $z / \chi(z)$ across $z = 0$ (both $K \to F$ and $\nu \to 0$)
/// for any `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`).
///
/// For $|z| \le 0.05$, integrates the Legendre generating function
/// $\chi'(z) = (1 - 2\rho z + z^2)^{-1/2} = \sum_{n=0}^\infty P_n(\rho) z^n$ term-by-term:
/// $\chi(z)/z = \sum_{n=0}^{16} \frac{P_n(\rho)}{n+1} z^n$, truncation error $< 5 \times 10^{-24}$.
fn sabr_z_over_chi<T: Real>(z: T, rho: T) -> T {
    if z.val().abs() <= 0.05 {
        let mut coeffs = [T::one(); 17];
        let (mut prev, mut curr) = (T::one(), rho);
        coeffs[1] = rho * 0.5;
        for (n, coeff) in coeffs.iter_mut().enumerate().skip(2) {
            let next = (rho * curr * (2 * n - 1) as f64 - prev * (n - 1) as f64) / n as f64;
            *coeff = next / (n + 1) as f64;
            (prev, curr) = (curr, next);
        }
        let mut poly = coeffs[16];
        for &c in coeffs[..16].iter().rev() {
            poly = poly * z + c;
        }
        T::one() / poly
    } else {
        let u = z * (z - rho * 2.0);
        let d = (T::one() + u).sqrt();
        let dm1 = u / (d + 1.0);
        let chi = if z.val() >= rho.val() {
            ((dm1 + z) / (T::one() - rho)).ln_1p()
        } else {
            -((dm1 - z) / (T::one() + rho)).ln_1p()
        };
        z / chi
    }
}

/// Evaluates Hagan lognormal SABR implied volatility at log-moneyness $x = \ln(K / F)$.
#[inline]
fn sabr_lognormal_vol_at_x<T: Real>(
    x: T,
    forward: T,
    expiry: T,
    params: &SabrFxSmileParams<T>,
) -> T {
    let l = -x; // ln(F / K)
    let alpha = params.alpha;
    let beta = params.beta;
    let rho = params.rho;
    let nu = params.nu;

    let const_beta_one = beta.val() == 1.0 && !beta.has_nonzero_derivative_lanes();
    let (m, x0, c_cev) = if const_beta_one {
        (T::one(), alpha, T::zero())
    } else {
        let omb = T::one() - beta;
        let m = ((forward.ln() * 2.0 + x) * (omb * 0.5)).exp();
        let gl = omb * l;
        let gl2 = gl * gl;
        let d_log = T::one() + gl2 / 24.0 + gl2 * gl2 / 1920.0;
        let x0 = alpha / (m * d_log);
        let omb_a_over_m = omb * alpha / m;
        let c_cev = omb_a_over_m * omb_a_over_m / 24.0;
        (m, x0, c_cev)
    };

    let c_cross = rho * beta * nu * alpha / (m * 4.0);
    let c_vv = (T::from_f64(2.0) - rho * rho * 3.0) * nu * nu / 24.0;
    let x1 = T::one() + expiry * (c_cev + c_cross + c_vv);

    let z = (nu / alpha) * m * l;
    let x2 = sabr_z_over_chi(z, rho);
    x0 * x1 * x2
}

/// Validated Hagan (2002) lognormal SABR implied volatility $\sigma_{\mathrm{SABR}}(K, F, T; \alpha, \beta, \rho, \nu)$.
///
/// Smooth ($C^\infty$) across both $K = F$ and $\nu \to 0$ for `f64`, `Dual`, `Dual2`, and `TapeVar`.
pub fn try_sabr_lognormal_vol<T: Real>(
    strike: T,
    forward: T,
    expiry: T,
    params: &SabrFxSmileParams<T>,
) -> Result<T, SabrFxSmileError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        params.validate()?;
        if !strike.all_lanes_finite()
            || !forward.all_lanes_finite()
            || !expiry.all_lanes_finite()
            || strike.val() <= 0.0
            || forward.val() <= 0.0
            || expiry.val() < 0.0
        {
            return Err(SabrFxSmileError::InvalidInput(
                "strike and forward must be positive and finite; expiry must be finite and >= 0",
            ));
        }
        let x = log_ratio(strike, forward);
        let vol = sabr_lognormal_vol_at_x(x, forward, expiry, params);
        if !vol.all_lanes_finite() || vol.val() <= 0.0 {
            return Err(SabrFxSmileError::InvalidInput(
                "SABR implied volatility is non-finite or non-positive",
            ));
        }
        Ok(vol)
    })
}

/// Lightweight local first-order forward jet over `T: Real` for exact analytical partials
/// preserving all outer AD lanes (`Dual`, `Dual2`, `TapeVar`).
#[derive(Copy, Clone)]
struct Jet<T: Real, const M: usize> {
    v: T,
    d: [T; M],
}

impl<T: Real, const M: usize> Jet<T, M> {
    #[inline]
    fn c(v: T) -> Self {
        Self {
            v,
            d: [T::zero(); M],
        }
    }

    #[inline]
    fn var(v: T, idx: usize) -> Self {
        let mut d = [T::zero(); M];
        d[idx] = T::one();
        Self { v, d }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut d = [T::zero(); M];
        for i in 0..M {
            d[i] = self.d[i] + rhs.d[i];
        }
        Self {
            v: self.v + rhs.v,
            d,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut d = [T::zero(); M];
        for i in 0..M {
            d[i] = self.d[i] - rhs.d[i];
        }
        Self {
            v: self.v - rhs.v,
            d,
        }
    }

    #[inline]
    fn neg(self) -> Self {
        let mut d = [T::zero(); M];
        for i in 0..M {
            d[i] = -self.d[i];
        }
        Self { v: -self.v, d }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        let mut d = [T::zero(); M];
        for i in 0..M {
            d[i] = self.d[i] * s;
        }
        Self { v: self.v * s, d }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut d = [T::zero(); M];
        for i in 0..M {
            d[i] = self.d[i] * rhs.v + self.v * rhs.d[i];
        }
        Self {
            v: self.v * rhs.v,
            d,
        }
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = T::one() / rhs.v;
        let q = self.v * inv;
        let mut d = [T::zero(); M];
        for i in 0..M {
            d[i] = (self.d[i] - q * rhs.d[i]) * inv;
        }
        Self { v: q, d }
    }

    #[inline]
    fn unary(self, v: T, slope: T) -> Self {
        let mut d = [T::zero(); M];
        for i in 0..M {
            d[i] = slope * self.d[i];
        }
        Self { v, d }
    }

    #[inline]
    fn ln(self) -> Self {
        self.unary(self.v.ln(), T::one() / self.v)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        self.unary(self.v.ln_1p(), T::one() / (T::one() + self.v))
    }

    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.unary(e, e)
    }

    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        self.unary(s, T::from_f64(0.5) / s)
    }

    #[inline]
    fn norm_cdf(self) -> Self {
        self.unary(self.v.norm_cdf(), self.v.norm_pdf())
    }
}

fn sabr_z_over_chi_jet<T: Real, const M: usize>(z: Jet<T, M>, rho: Jet<T, M>) -> Jet<T, M> {
    let one = Jet::c(T::one());
    if z.v.val().abs() <= 0.05 {
        let mut coeffs = [one; 17];
        let (mut prev, mut curr) = (one, rho);
        coeffs[1] = rho.scale(0.5);
        for (n, coeff) in coeffs.iter_mut().enumerate().skip(2) {
            let next = rho
                .mul(curr)
                .scale((2 * n - 1) as f64)
                .sub(prev.scale((n - 1) as f64))
                .scale(1.0 / n as f64);
            *coeff = next.scale(1.0 / (n + 1) as f64);
            (prev, curr) = (curr, next);
        }
        let mut poly = coeffs[16];
        for &c in coeffs[..16].iter().rev() {
            poly = poly.mul(z).add(c);
        }
        one.div(poly)
    } else {
        let u = z.mul(z.sub(rho.scale(2.0)));
        let d = one.add(u).sqrt();
        let dm1 = u.div(d.add(one));
        let chi = if z.v.val() >= rho.v.val() {
            dm1.add(z).div(one.sub(rho)).ln_1p()
        } else {
            dm1.sub(z).div(one.add(rho)).ln_1p().neg()
        };
        z.div(chi)
    }
}

#[allow(clippy::too_many_arguments)]
fn sabr_lognormal_vol_at_x_jet<T: Real, const M: usize>(
    x: Jet<T, M>,
    forward: Jet<T, M>,
    expiry: Jet<T, M>,
    alpha: Jet<T, M>,
    beta: Jet<T, M>,
    rho: Jet<T, M>,
    nu: Jet<T, M>,
) -> Jet<T, M> {
    let one = Jet::c(T::one());
    let l = x.neg();
    let const_beta_one = beta.v.val() == 1.0
        && !beta.v.has_nonzero_derivative_lanes()
        && beta
            .d
            .iter()
            .all(|di| di.val() == 0.0 && !di.has_nonzero_derivative_lanes());
    let (m, x0, c_cev) = if const_beta_one {
        (one, alpha, Jet::c(T::zero()))
    } else {
        let omb = one.sub(beta);
        let m = forward.ln().scale(2.0).add(x).mul(omb.scale(0.5)).exp();
        let gl = omb.mul(l);
        let gl2 = gl.mul(gl);
        let d_log = one
            .add(gl2.scale(1.0 / 24.0))
            .add(gl2.mul(gl2).scale(1.0 / 1920.0));
        let x0 = alpha.div(m.mul(d_log));
        let omb_a_over_m = omb.mul(alpha).div(m);
        let c_cev = omb_a_over_m.mul(omb_a_over_m).scale(1.0 / 24.0);
        (m, x0, c_cev)
    };
    let c_cross = rho.mul(beta).mul(nu).mul(alpha).div(m.scale(4.0));
    let c_vv = Jet::c(T::from_f64(2.0))
        .sub(rho.mul(rho).scale(3.0))
        .mul(nu)
        .mul(nu)
        .scale(1.0 / 24.0);
    let x1 = one.add(expiry.mul(c_cev.add(c_cross).add(c_vv)));
    let z = nu.div(alpha).mul(m).mul(l);
    let x2 = sabr_z_over_chi_jet(z, rho);
    x0.mul(x1).mul(x2)
}

// -----------------------------------------------------------------------------
// Cancellation-free Gaussian tail helpers (aligned with black_delta.rs)
// -----------------------------------------------------------------------------

fn mills<T: Real>(y: T) -> T {
    let inv = T::one() / y;
    let inv2 = inv * inv;
    let mut term = T::one();
    let mut sum = term;
    for j in 1..48 {
        term = term * inv2 * (-((2 * j - 1) as f64));
        sum += term;
        if term.val().abs() <= f64::EPSILON * sum.val().abs() {
            break;
        }
    }
    inv * sum
}

fn hazard<T: Real>(z: T) -> T {
    if z.val() < -12.0 {
        T::one() / mills(-z)
    } else {
        z.norm_pdf() / z.norm_cdf()
    }
}

fn log_phi_jet<T: Real, const M: usize>(z: Jet<T, M>) -> Jet<T, M> {
    if z.v.val() < -12.0 {
        let neg_z = z.neg();
        let inv = Jet::c(T::one()).div(neg_z);
        let inv2 = inv.mul(inv);
        let mut term = Jet::c(T::one());
        let mut sum = term;
        for j in 1..48 {
            term = term.mul(inv2).scale(-((2 * j - 1) as f64));
            sum = sum.add(term);
            if term.v.val().abs() <= f64::EPSILON * sum.v.val().abs() {
                break;
            }
        }
        let m = inv.mul(sum);
        z.mul(z)
            .scale(-0.5)
            .sub(Jet::c(T::from_f64(0.5 * std::f64::consts::TAU.ln())))
            .add(m.ln())
    } else if z.v.val() >= 0.0 {
        z.neg().norm_cdf().neg().ln_1p()
    } else {
        z.norm_cdf().ln()
    }
}

fn log_pa_jet<T: Real, const M: usize>(x: Jet<T, M>, s: Jet<T, M>, phi: f64) -> Jet<T, M> {
    let z = x.neg().div(s).sub(s.scale(0.5)).scale(phi);
    if z.v.val() < -12.0 {
        let h = z.add(s.scale(phi));
        let neg_z = z.neg();
        let inv = Jet::c(T::one()).div(neg_z);
        let inv2 = inv.mul(inv);
        let mut term = Jet::c(T::one());
        let mut sum = term;
        for j in 1..48 {
            term = term.mul(inv2).scale(-((2 * j - 1) as f64));
            sum = sum.add(term);
            if term.v.val().abs() <= f64::EPSILON * sum.v.val().abs() {
                break;
            }
        }
        let m = inv.mul(sum);
        h.mul(h)
            .scale(-0.5)
            .sub(Jet::c(T::from_f64(0.5 * std::f64::consts::TAU.ln())))
            .add(m.ln())
    } else {
        x.add(log_phi_jet(z))
    }
}

fn log_pa_real<T: Real>(x: T, s: T, phi: f64) -> T {
    let z = (-x / s - s * 0.5) * phi;
    if z.val() < -12.0 {
        let h = z + s * phi;
        -h * h * 0.5 - 0.5 * std::f64::consts::TAU.ln() + mills(-z).ln()
    } else if z.val() >= 0.0 {
        x + (-(-z).norm_cdf()).ln_1p()
    } else {
        x + z.norm_cdf().ln()
    }
}

/// Invert a $3 \times 3$ matrix over `T: Real` using partial pivoting on primal magnitude.
fn invert_3x3<T: Real>(a: [[T; 3]; 3]) -> Result<[[T; 3]; 3], SabrFxSmileError> {
    let mut aug = [[T::zero(); 6]; 3];
    let mut max_entry = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            if !a[i][j].all_lanes_finite() {
                return Err(SabrFxSmileError::SingularJacobian(
                    "non-finite entry in 3x3 SABR Jacobian",
                ));
            }
            max_entry = max_entry.max(a[i][j].val().abs());
            aug[i][j] = a[i][j];
        }
        aug[i][i + 3] = T::one();
    }
    if max_entry == 0.0 {
        return Err(SabrFxSmileError::SingularJacobian("zero 3x3 SABR Jacobian"));
    }

    for col in 0..3 {
        let mut piv = col;
        let mut piv_abs = aug[col][col].val().abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].val().abs();
            if v > piv_abs {
                piv_abs = v;
                piv = r;
            }
        }
        if piv_abs <= 1e-14 * max_entry {
            return Err(SabrFxSmileError::SingularJacobian(
                "singular 3x3 SABR Jacobian",
            ));
        }
        aug.swap(col, piv);
        let diag = aug[col][col];
        for val in &mut aug[col][col..6] {
            *val /= diag;
        }
        let pivot_row = aug[col];
        for (r, row) in aug.iter_mut().enumerate() {
            if r != col {
                let factor = row[col];
                for c in col..6 {
                    row[c] -= factor * pivot_row[c];
                }
            }
        }
    }

    let mut inv = [[T::zero(); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let v = aug[i][j + 3];
            if !v.all_lanes_finite() {
                return Err(SabrFxSmileError::SingularJacobian(
                    "non-finite inverse 3x3 SABR Jacobian",
                ));
            }
            inv[i][j] = v;
        }
    }
    Ok(inv)
}

// -----------------------------------------------------------------------------
// Safeguarded 1D primal root solvers for ATM-DNS and Strike-from-Delta
// -----------------------------------------------------------------------------

fn safeguarded_newton_1d(
    mut x: f64,
    x_min: f64,
    x_max: f64,
    eval: impl Fn(f64) -> Option<(f64, f64)>,
) -> Option<f64> {
    let mut lo = x_min;
    let mut hi = x_max;
    let mut f_lo: Option<f64> = None;
    let mut f_hi: Option<f64> = None;

    x = x.clamp(lo, hi);
    for _ in 0..64 {
        let (fx, dfx) = eval(x)?;
        if !fx.is_finite() || !dfx.is_finite() {
            return None;
        }
        if fx.abs() <= 1e-14 * (1.0 + x.abs()) {
            if dfx.abs() > 1e-15 {
                let polished = (x - fx / dfx).clamp(lo, hi);
                if let Some((fp, _)) = eval(polished)
                    && fp.is_finite()
                    && fp.abs() <= fx.abs()
                {
                    return Some(polished);
                }
            }
            return Some(x);
        }
        // Update bracket if monotonic sign change is observed.
        if let Some(fl) = f_lo {
            if fx.signum() == fl.signum() && x > lo {
                lo = x;
                f_lo = Some(fx);
            } else if x < hi {
                hi = x;
                f_hi = Some(fx);
            }
        } else if let Some(fh) = f_hi {
            if fx.signum() == fh.signum() && x < hi {
                hi = x;
                f_hi = Some(fx);
            } else if x > lo {
                lo = x;
                f_lo = Some(fx);
            }
        } else {
            // Establish one side of the bracket based on slope sign.
            if (fx > 0.0 && dfx > 0.0) || (fx < 0.0 && dfx < 0.0) {
                hi = x;
                f_hi = Some(fx);
            } else if dfx != 0.0 {
                lo = x;
                f_lo = Some(fx);
            }
        }

        let mut next = if dfx.abs() > 1e-15 {
            x - fx / dfx
        } else {
            f64::NAN
        };
        let mut accepted = false;

        if next.is_finite() && next > lo && next < hi {
            let mut step = next - x;
            for _ in 0..16 {
                let cand = x + step;
                if let Some((fc, _)) = eval(cand)
                    && fc.is_finite()
                    && fc.abs() < fx.abs()
                {
                    next = cand;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
        }

        if !accepted {
            if f_lo.is_some() && f_hi.is_some() {
                next = 0.5 * (lo + hi);
                if (hi - lo) <= 1e-15 * (1.0 + lo.abs().max(hi.abs())) {
                    return Some(next);
                }
            } else {
                // Expand bracket in the descent direction.
                let dir = if dfx != 0.0 {
                    -(fx / dfx).signum()
                } else {
                    1.0
                };
                let mut delta = 0.1_f64.max(0.25 * x.abs());
                let mut found = false;
                for _ in 0..24 {
                    let cand = (x + dir * delta).clamp(x_min, x_max);
                    if let Some((fc, _)) = eval(cand)
                        && fc.is_finite()
                    {
                        if fc.signum() != fx.signum() {
                            if cand < x {
                                lo = cand;
                                f_lo = Some(fc);
                                hi = x;
                                f_hi = Some(fx);
                            } else {
                                lo = x;
                                f_lo = Some(fx);
                                hi = cand;
                                f_hi = Some(fc);
                            }
                            next = 0.5 * (lo + hi);
                            found = true;
                            break;
                        } else if fc.abs() < fx.abs() {
                            next = cand;
                            found = true;
                            break;
                        }
                    }
                    delta *= 2.0;
                }
                if !found {
                    return None;
                }
            }
        }

        if (next - x).abs() <= 1e-15 * (1.0 + next.abs())
            && eval(next).is_some_and(|(fc, _)| fc.abs() <= 1e-13 * (1.0 + next.abs()))
        {
            return Some(next);
        }
        x = next;
    }

    eval(x)
        .filter(|(fx, _)| fx.is_finite() && fx.abs() <= 1e-12 * (1.0 + x.abs()))
        .map(|_| x)
}

fn bisect_monotone_1d(mut lo: f64, mut hi: f64, eval: impl Fn(f64) -> Option<f64>) -> Option<f64> {
    let mut f_lo = eval(lo)?;
    let f_hi = eval(hi)?;
    if !f_lo.is_finite() || !f_hi.is_finite() {
        return None;
    }
    if f_lo == 0.0 {
        return Some(lo);
    }
    if f_hi == 0.0 {
        return Some(hi);
    }
    if f_lo.signum() == f_hi.signum() {
        return None;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi || (hi - lo) <= 1e-15 * (1.0 + lo.abs().max(hi.abs())) {
            return Some(mid);
        }
        let fm = eval(mid)?;
        if !fm.is_finite() {
            return None;
        }
        if fm == 0.0 {
            return Some(mid);
        }
        if fm.signum() == f_lo.signum() {
            lo = mid;
            f_lo = fm;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

fn primal_sabr_vol_d1(
    x: f64,
    forward: f64,
    expiry: f64,
    params: &SabrFxSmileParams<f64>,
) -> Option<(f64, f64)> {
    let xd = Dual::<1>::variable(x, 0);
    let p_d = SabrFxSmileParams {
        alpha: Dual::from_value(params.alpha),
        beta: Dual::from_value(params.beta),
        rho: Dual::from_value(params.rho),
        nu: Dual::from_value(params.nu),
    };
    let v = sabr_lognormal_vol_at_x(
        xd,
        Dual::from_value(forward),
        Dual::from_value(expiry),
        &p_d,
    );
    if v.val.is_finite() && v.val > 0.0 && v.d[0].is_finite() {
        Some((v.val, v.d[0]))
    } else {
        None
    }
}

fn primal_sabr_vol_d2(
    x: f64,
    forward: f64,
    expiry: f64,
    params: &SabrFxSmileParams<f64>,
) -> Option<Dual2<1>> {
    let xd = Dual2::<1>::variable(x, 0);
    let p_d = SabrFxSmileParams {
        alpha: Dual2::from_value(params.alpha),
        beta: Dual2::from_value(params.beta),
        rho: Dual2::from_value(params.rho),
        nu: Dual2::from_value(params.nu),
    };
    let v = sabr_lognormal_vol_at_x(
        xd,
        Dual2::from_value(forward),
        Dual2::from_value(expiry),
        &p_d,
    );
    if v.all_lanes_finite() && v.val > 0.0 {
        Some(v)
    } else {
        None
    }
}

/// SABR FX delta-smile section supporting all four FX delta conventions with exact IFT AD.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SabrFxDeltaSmileSection<T: Real = f64> {
    pub spot: T,
    pub r_dom: T,
    pub r_for: T,
    pub expiry: T,
    pub params: SabrFxSmileParams<T>,
    pub delta_convention: SabrFxDeltaConvention,
}

impl<T: Real> SabrFxDeltaSmileSection<T> {
    /// Constructs a validated SABR FX delta-smile section.
    pub fn try_new(
        spot: T,
        r_dom: T,
        r_for: T,
        expiry: T,
        params: SabrFxSmileParams<T>,
        delta_convention: SabrFxDeltaConvention,
    ) -> Result<Self, SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if ![spot, r_dom, r_for, expiry]
                .iter()
                .all(Real::all_lanes_finite)
                || spot.val() <= 0.0
                || expiry.val() <= 0.0
            {
                return Err(SabrFxSmileError::InvalidInput(
                    "spot and expiry must be finite and strictly positive; rates must be finite",
                ));
            }
            params.validate()?;
            Ok(Self {
                spot,
                r_dom,
                r_for,
                expiry,
                params,
                delta_convention,
            })
        })
    }

    /// Convenience calibration constructor delegating to [`try_calibrate_sabr_fx_smile`].
    pub fn try_calibrate(
        spot: T,
        r_dom: T,
        r_for: T,
        expiry: T,
        beta: T,
        delta_convention: SabrFxDeltaConvention,
        quotes: &FxMarketSmileQuotes<T>,
    ) -> Result<SabrFxCalibrationResult<T>, SabrFxSmileError> {
        try_calibrate_sabr_fx_smile(spot, r_dom, r_for, expiry, beta, delta_convention, quotes)
    }

    #[inline]
    pub fn domestic_df(&self) -> T {
        (-self.r_dom * self.expiry).exp()
    }

    #[inline]
    pub fn foreign_df(&self) -> T {
        (-self.r_for * self.expiry).exp()
    }

    #[inline]
    pub fn forward(&self) -> T {
        self.spot * ((self.r_dom - self.r_for) * self.expiry).exp()
    }

    #[inline]
    fn delta_weight(&self) -> T {
        if self.delta_convention.is_spot() {
            self.foreign_df()
        } else {
            T::one()
        }
    }

    fn validate_section(&self) -> Result<(), SabrFxSmileError> {
        if ![self.spot, self.r_dom, self.r_for, self.expiry]
            .iter()
            .all(Real::all_lanes_finite)
            || self.spot.val() <= 0.0
            || self.expiry.val() <= 0.0
        {
            return Err(SabrFxSmileError::InvalidInput(
                "invalid SABR FX smile section state",
            ));
        }
        self.params.validate()
    }

    /// Evaluates Hagan lognormal SABR implied volatility $\sigma_{\mathrm{SABR}}(K)$.
    pub fn try_implied_vol(&self, strike: T) -> Result<T, SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_section()?;
            try_sabr_lognormal_vol(strike, self.forward(), self.expiry, &self.params)
        })
    }

    /// Evaluates $(\sigma_{\mathrm{SABR}}(K), \partial \sigma_{\mathrm{SABR}} / \partial K)$ analytically in `T`.
    pub fn try_implied_vol_and_strike_slope(&self, strike: T) -> Result<(T, T), SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_section()?;
            if !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(SabrFxSmileError::InvalidInput(
                    "strike must be finite and strictly positive",
                ));
            }
            let f = self.forward();
            let x = log_ratio(strike, f);
            let jet = sabr_lognormal_vol_at_x_jet(
                Jet::<T, 1>::var(x, 0),
                Jet::c(f),
                Jet::c(self.expiry),
                Jet::c(self.params.alpha),
                Jet::c(self.params.beta),
                Jet::c(self.params.rho),
                Jet::c(self.params.nu),
            );
            let dsig_dk = jet.d[0] / strike;
            if !jet.v.all_lanes_finite() || jet.v.val() <= 0.0 || !dsig_dk.all_lanes_finite() {
                return Err(SabrFxSmileError::InvalidInput(
                    "non-finite or non-positive SABR volatility/slope",
                ));
            }
            Ok((jet.v, dsig_dk))
        })
    }

    /// Signed Garman-Kohlhagen market delta at strike $K$ using smile vol $\sigma_{\mathrm{SABR}}(K)$,
    /// aligned with [`FxDeltaCalculator`].
    pub fn try_delta_from_strike(
        &self,
        side: FxOptionSide,
        strike: T,
    ) -> Result<T, SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let vol = self.try_implied_vol(strike)?;
            let calc = FxDeltaCalculator::new(
                side,
                self.delta_convention.into(),
                self.spot,
                self.domestic_df(),
                self.foreign_df(),
                vol * self.expiry.sqrt(),
            )?;
            Ok(calc.delta_from_strike(strike)?)
        })
    }

    /// Solves the ATM delta-neutral straddle log-moneyness $x_{\mathrm{ATM}} = \ln(K_{\mathrm{ATM}}/F)$
    /// satisfying $x - \eta_0 \sigma_{\mathrm{SABR}}(F e^x)^2 T = 0$, lifting derivatives via IFT.
    fn try_atm_dns_log_moneyness(&self) -> Result<T, SabrFxSmileError> {
        self.validate_section()?;
        let f = self.forward();
        let f0 = f.val();
        let t0 = self.expiry.val();
        let p0 = self.params.primal();
        let eta = self.delta_convention.atm_eta();

        let (v_atmf, _) = primal_sabr_vol_d1(0.0, f0, t0, &p0).ok_or(
            SabrFxSmileError::DeltaSolverFailed("invalid SABR volatility at forward"),
        )?;
        let x_init = eta * v_atmf * v_atmf * t0;

        let x_star = safeguarded_newton_1d(x_init, -20.0, 20.0, |x| {
            let (sig, dsig_dx) = primal_sabr_vol_d1(x, f0, t0, &p0)?;
            let g = x - eta * sig * sig * t0;
            let dg = 1.0 - 2.0 * eta * sig * dsig_dx * t0;
            Some((g, dg))
        })
        .ok_or(SabrFxSmileError::DeltaSolverFailed(
            "failed to converge ATM-DNS strike on SABR smile",
        ))?;

        let x0_t = T::from_f64(x_star);
        let sig_jet = sabr_lognormal_vol_at_x_jet(
            Jet::<T, 1>::var(x0_t, 0),
            Jet::c(f),
            Jet::c(self.expiry),
            Jet::c(self.params.alpha),
            Jet::c(self.params.beta),
            Jet::c(self.params.rho),
            Jet::c(self.params.nu),
        );
        let g_val = x0_t - sig_jet.v * sig_jet.v * self.expiry * eta;
        let g_x = T::one() - sig_jet.v * sig_jet.d[0] * self.expiry * (2.0 * eta);
        if g_x.val().abs() <= 1e-12 {
            return Err(SabrFxSmileError::DeltaSolverFailed(
                "singular ATM-DNS strike derivative",
            ));
        }

        let g_xx = if T::needs_second_order() {
            let sig_d2 = primal_sabr_vol_d2(x_star, f0, t0, &p0).ok_or(
                SabrFxSmileError::DeltaSolverFailed("failed ATM-DNS curvature evaluation"),
            )?;
            let g_d2 = Dual2::<1>::variable(x_star, 0) - sig_d2 * sig_d2 * (eta * t0);
            g_d2.d2[0][0]
        } else {
            0.0
        };

        try_ift_lift_1d(x_star, |_| g_val, g_x, g_xx)
            .map_err(|_| SabrFxSmileError::DeltaSolverFailed("ATM-DNS IFT lift failed"))
    }

    /// Exact ATM delta-neutral straddle strike $K_{\mathrm{ATM}}$ and implied volatility
    /// $\sigma_{\mathrm{SABR}}(K_{\mathrm{ATM}})$ with full IFT AD propagation.
    pub fn try_atm_dns_strike_and_vol(&self) -> Result<(T, T), SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let x_atm = self.try_atm_dns_log_moneyness()?;
            let f = self.forward();
            let k_atm = f * x_atm.exp();
            let vol_atm = sabr_lognormal_vol_at_x(x_atm, f, self.expiry, &self.params);
            if !k_atm.all_lanes_finite()
                || k_atm.val() <= 0.0
                || !vol_atm.all_lanes_finite()
                || vol_atm.val() <= 0.0
            {
                return Err(SabrFxSmileError::DeltaSolverFailed(
                    "non-finite ATM-DNS strike or volatility",
                ));
            }
            Ok((k_atm, vol_atm))
        })
    }

    /// Solves log-moneyness $x(\Delta) = \ln(K(\Delta)/F)$ for signed market delta `signed_delta`
    /// (`> 0` for Call, `< 0` for Put) across all four FX delta conventions, lifting via IFT.
    fn try_log_moneyness_from_delta(
        &self,
        side: FxOptionSide,
        signed_delta: T,
    ) -> Result<T, SabrFxSmileError> {
        self.validate_section()?;
        if !signed_delta.all_lanes_finite() {
            return Err(SabrFxSmileError::InvalidInput(
                "signed_delta must be finite",
            ));
        }
        let phi = match side {
            FxOptionSide::Call => 1.0,
            FxOptionSide::Put => -1.0,
        };
        let abs_delta = signed_delta * phi;
        if abs_delta.val() <= 0.0 {
            return Err(SabrFxSmileError::DeltaSolverFailed(
                "signed_delta sign does not match option side or is zero",
            ));
        }

        let f = self.forward();
        let weight = self.delta_weight();
        let sqrt_t = self.expiry.sqrt();
        let f0 = f.val();
        let t0 = self.expiry.val();
        let sqrt_t0 = sqrt_t.val();
        let p0 = self.params.primal();

        let (v0, _) = primal_sabr_vol_d1(0.0, f0, t0, &p0).ok_or(
            SabrFxSmileError::DeltaSolverFailed("invalid SABR volatility at forward"),
        )?;
        let s0 = v0 * sqrt_t0;

        if !self.delta_convention.is_premium_adjusted() {
            let p_target = abs_delta / weight;
            if p_target.val() <= 0.0 || p_target.val() >= 1.0 {
                return Err(SabrFxSmileError::DeltaSolverFailed(
                    "unadjusted delta out of attainable open interval (0, weight)",
                ));
            }
            let z_target = try_inv_norm_cdf(p_target).map_err(|_| {
                SabrFxSmileError::DeltaSolverFailed("inverse normal CDF failed for target delta")
            })?;
            let zt0 = z_target.val();
            let x_init = s0 * (0.5 * s0 - phi * zt0);

            let eval_unadj = |x: f64| -> Option<(f64, f64)> {
                let (sig, dsig_dx) = primal_sabr_vol_d1(x, f0, t0, &p0)?;
                let s = sig * sqrt_t0;
                let ds = dsig_dx * sqrt_t0;
                let g = x - s * (0.5 * s - phi * zt0);
                let dg = 1.0 - ds * (s - phi * zt0);
                Some((g, dg))
            };

            let x_star = safeguarded_newton_1d(x_init, -25.0, 25.0, eval_unadj).ok_or(
                SabrFxSmileError::DeltaSolverFailed(
                    "failed to solve strike from unadjusted FX delta on SABR smile",
                ),
            )?;

            let x0_t = T::from_f64(x_star);
            let sig_jet = sabr_lognormal_vol_at_x_jet(
                Jet::<T, 1>::var(x0_t, 0),
                Jet::c(f),
                Jet::c(self.expiry),
                Jet::c(self.params.alpha),
                Jet::c(self.params.beta),
                Jet::c(self.params.rho),
                Jet::c(self.params.nu),
            );
            let s_t = sig_jet.v * sqrt_t;
            let ds_t = sig_jet.d[0] * sqrt_t;
            let g_val = x0_t - s_t * (s_t * 0.5 - z_target * phi);
            let g_x = T::one() - ds_t * (s_t - z_target * phi);
            if g_x.val() <= 1e-12 {
                return Err(SabrFxSmileError::DeltaSolverFailed(
                    "non-monotone or singular unadjusted FX delta strike root",
                ));
            }

            let g_xx = if T::needs_second_order() {
                let sig_d2 = primal_sabr_vol_d2(x_star, f0, t0, &p0).ok_or(
                    SabrFxSmileError::DeltaSolverFailed("unadjusted delta curvature eval failed"),
                )?;
                let s_d2 = sig_d2 * sqrt_t0;
                let g_d2 = Dual2::<1>::variable(x_star, 0) - s_d2 * (s_d2 * 0.5 - phi * zt0);
                g_d2.d2[0][0]
            } else {
                0.0
            };

            try_ift_lift_1d(x_star, |_| g_val, g_x, g_xx)
                .map_err(|_| SabrFxSmileError::DeltaSolverFailed("unadjusted delta IFT failed"))
        } else {
            // Premium-adjusted convention: L(x) = x + ln Phi(phi * d2(x, s(x))) = ln(abs_delta / weight).
            let lp = log_ratio(abs_delta, weight);
            let lp0 = lp.val();

            let eval_pa = |x: f64| -> Option<(f64, f64)> {
                let (sig, dsig_dx) = primal_sabr_vol_d1(x, f0, t0, &p0)?;
                let s_jet = Jet::<f64, 1> {
                    v: sig * sqrt_t0,
                    d: [dsig_dx * sqrt_t0],
                };
                let l_jet = log_pa_jet(Jet::<f64, 1>::var(x, 0), s_jet, phi);
                if l_jet.v.is_finite() && l_jet.d[0].is_finite() {
                    Some((l_jet.v - lp0, l_jet.d[0]))
                } else {
                    None
                }
            };

            // Flat-vol seed from FxDeltaCalculator.
            let flat_seed_x = FxDeltaCalculator::new(
                side,
                self.delta_convention.into(),
                self.spot.val(),
                self.domestic_df().val(),
                self.foreign_df().val(),
                s0,
            )
            .ok()
            .and_then(|c| c.strike_from_delta(signed_delta.val()).ok())
            .map(|k| (k / f0).ln());

            let x_star = if phi > 0.0 {
                // Premium-adjusted call: locate stationary peak x_peak where L'(x) = 0,
                // then solve on the high-strike branch x > x_peak where L'(x) < 0.
                let eval_l_d2 = |x: f64| -> Option<Dual2<1>> {
                    let sig_d2 = primal_sabr_vol_d2(x, f0, t0, &p0)?;
                    let s_d2 = sig_d2 * sqrt_t0;
                    let l_d2 = log_pa_real(Dual2::<1>::variable(x, 0), s_d2, 1.0);
                    if l_d2.all_lanes_finite() {
                        Some(l_d2)
                    } else {
                        None
                    }
                };

                let flat_peak_z =
                    bisect_monotone_1d(-s0.max(1.0) - 1.0, 40.0, |z| Some(s0 - hazard(z)))
                        .unwrap_or(0.0);
                let mut x_peak = -s0 * (flat_peak_z + 0.5 * s0);

                // Refine x_peak via safeguarded Newton on L'(x) = 0, falling back to bisection.
                if let Some(p) = safeguarded_newton_1d(x_peak, -15.0, 15.0, |x| {
                    let d2 = eval_l_d2(x)?;
                    Some((d2.d1[0], d2.d2[0][0]))
                }) {
                    x_peak = p;
                } else {
                    let mut p_lo = x_peak - 0.25;
                    let mut p_hi = x_peak + 0.25;
                    for _ in 0..20 {
                        let d_lo = eval_l_d2(p_lo).map(|d| d.d1[0]).unwrap_or(1.0);
                        let d_hi = eval_l_d2(p_hi).map(|d| d.d1[0]).unwrap_or(-1.0);
                        if d_lo > 0.0 && d_hi < 0.0 {
                            break;
                        }
                        if d_lo <= 0.0 {
                            p_lo -= 0.5;
                        }
                        if d_hi >= 0.0 {
                            p_hi += 0.5;
                        }
                    }
                    x_peak = bisect_monotone_1d(p_lo, p_hi, |x| eval_l_d2(x).map(|d| d.d1[0]))
                        .ok_or(SabrFxSmileError::DeltaSolverFailed(
                            "failed to locate premium-adjusted call delta peak",
                        ))?;
                }

                let (peak_gap, _) = eval_pa(x_peak).ok_or(SabrFxSmileError::DeltaSolverFailed(
                    "failed to evaluate premium-adjusted call delta at peak",
                ))?;
                let tol = 1e-12 * (1.0 + lp0.abs());
                if peak_gap <= tol {
                    return Err(SabrFxSmileError::DeltaSolverFailed(
                        "premium-adjusted call delta is unattainable or at stationary peak",
                    ));
                }

                // Bracket right of x_peak where L(x) - lp0 crosses from > 0 to < 0.
                let mut hi = flat_seed_x
                    .filter(|&xs| xs > x_peak + 1e-6)
                    .unwrap_or(x_peak + (s0 * 0.7).max(0.05));
                let mut bracketed = false;
                for _ in 0..40 {
                    if let Some((f_hi, _)) = eval_pa(hi)
                        && f_hi < 0.0
                    {
                        bracketed = true;
                        break;
                    }
                    hi = x_peak + (hi - x_peak) * 2.0 + 0.1;
                    if hi > 25.0 {
                        break;
                    }
                }
                if !bracketed {
                    return Err(SabrFxSmileError::DeltaSolverFailed(
                        "failed to bracket premium-adjusted call high-strike branch",
                    ));
                }

                let seed = flat_seed_x
                    .filter(|&xs| xs > x_peak && xs < hi)
                    .unwrap_or(0.5 * (x_peak + hi));
                safeguarded_newton_1d(seed, x_peak + 1e-12, hi, eval_pa)
                    .or_else(|| {
                        bisect_monotone_1d(x_peak + 1e-12, hi, |x| eval_pa(x).map(|(v, _)| v))
                    })
                    .ok_or(SabrFxSmileError::DeltaSolverFailed(
                        "failed to converge premium-adjusted call strike on SABR smile",
                    ))?
            } else {
                // Premium-adjusted put: L(x) is strictly increasing with x.
                let seed = flat_seed_x.unwrap_or(-s0 * 0.6745 - 0.5 * s0 * s0);
                safeguarded_newton_1d(seed, -25.0, 25.0, eval_pa)
                    .or_else(|| {
                        let mut lo = seed - 0.5;
                        let mut hi = seed + 0.5;
                        for _ in 0..30 {
                            let flo = eval_pa(lo).map(|(v, _)| v).unwrap_or(-1.0);
                            let fhi = eval_pa(hi).map(|(v, _)| v).unwrap_or(1.0);
                            if flo < 0.0 && fhi > 0.0 {
                                break;
                            }
                            if flo >= 0.0 {
                                lo = (lo - 1.0).max(-25.0);
                            }
                            if fhi <= 0.0 {
                                hi = (hi + 1.0).min(25.0);
                            }
                        }
                        bisect_monotone_1d(lo, hi, |x| eval_pa(x).map(|(v, _)| v))
                    })
                    .ok_or(SabrFxSmileError::DeltaSolverFailed(
                        "failed to converge premium-adjusted put strike on SABR smile",
                    ))?
            };

            let x0_t = T::from_f64(x_star);
            let sig_jet = sabr_lognormal_vol_at_x_jet(
                Jet::<T, 1>::var(x0_t, 0),
                Jet::c(f),
                Jet::c(self.expiry),
                Jet::c(self.params.alpha),
                Jet::c(self.params.beta),
                Jet::c(self.params.rho),
                Jet::c(self.params.nu),
            );
            let s_jet = Jet::<T, 1> {
                v: sig_jet.v * sqrt_t,
                d: [sig_jet.d[0] * sqrt_t],
            };
            let l_jet = log_pa_jet(Jet::<T, 1>::var(x0_t, 0), s_jet, phi);
            let g_val = l_jet.v - lp;
            let g_x = l_jet.d[0];
            if (phi > 0.0 && g_x.val() >= -1e-12) || (phi < 0.0 && g_x.val() <= 1e-12) {
                return Err(SabrFxSmileError::DeltaSolverFailed(
                    "singular or wrong-branch premium-adjusted delta strike root",
                ));
            }

            let g_xx = if T::needs_second_order() {
                let sig_d2 = primal_sabr_vol_d2(x_star, f0, t0, &p0).ok_or(
                    SabrFxSmileError::DeltaSolverFailed("PA delta curvature eval failed"),
                )?;
                let s_d2 = sig_d2 * sqrt_t0;
                let l_d2 = log_pa_real(Dual2::<1>::variable(x_star, 0), s_d2, phi);
                l_d2.d2[0][0]
            } else {
                0.0
            };

            try_ift_lift_1d(x_star, |_| g_val, g_x, g_xx)
                .map_err(|_| SabrFxSmileError::DeltaSolverFailed("PA delta IFT lift failed"))
        }
    }

    /// Exact strike $K(\Delta)$ for signed market delta `signed_delta` (`+0.25` for 25D Call,
    /// `-0.25` for 25D Put, etc.) across all four FX delta conventions with exact IFT AD.
    pub fn try_strike_from_delta(
        &self,
        side: FxOptionSide,
        signed_delta: T,
    ) -> Result<T, SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let x = self.try_log_moneyness_from_delta(side, signed_delta)?;
            let k = self.forward() * x.exp();
            if !k.all_lanes_finite() || k.val() <= 0.0 {
                return Err(SabrFxSmileError::DeltaSolverFailed(
                    "non-finite strike recovered from delta",
                ));
            }
            Ok(k)
        })
    }

    /// Exact $(K(\Delta), \sigma_{\mathrm{SABR}}(K(\Delta)))$ pair for signed market delta.
    pub fn try_strike_and_vol_from_delta(
        &self,
        side: FxOptionSide,
        signed_delta: T,
    ) -> Result<(T, T), SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let x = self.try_log_moneyness_from_delta(side, signed_delta)?;
            let f = self.forward();
            let k = f * x.exp();
            let vol = sabr_lognormal_vol_at_x(x, f, self.expiry, &self.params);
            if !k.all_lanes_finite()
                || k.val() <= 0.0
                || !vol.all_lanes_finite()
                || vol.val() <= 0.0
            {
                return Err(SabrFxSmileError::DeltaSolverFailed(
                    "non-finite strike or implied volatility recovered from delta",
                ));
            }
            Ok((k, vol))
        })
    }

    /// Computes implied market quotes `{ATM-DNS, 25D-RR, 25D-BF}` (and optionally `{10D-RR, 10D-BF}`).
    pub fn try_implied_market_quotes(
        &self,
        include_10d: bool,
    ) -> Result<FxMarketSmileQuotes<T>, SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (_, atm) = self.try_atm_dns_strike_and_vol()?;
            let (_, v25p) =
                self.try_strike_and_vol_from_delta(FxOptionSide::Put, T::from_f64(-0.25))?;
            let (_, v25c) =
                self.try_strike_and_vol_from_delta(FxOptionSide::Call, T::from_f64(0.25))?;
            let rr_25d = v25c - v25p;
            let bf_25d = (v25c + v25p) * 0.5 - atm;

            if include_10d {
                let (_, v10p) =
                    self.try_strike_and_vol_from_delta(FxOptionSide::Put, T::from_f64(-0.10))?;
                let (_, v10c) =
                    self.try_strike_and_vol_from_delta(FxOptionSide::Call, T::from_f64(0.10))?;
                let rr_10d = v10c - v10p;
                let bf_10d = (v10c + v10p) * 0.5 - atm;
                Ok(FxMarketSmileQuotes::five_point(
                    atm, rr_25d, bf_25d, rr_10d, bf_10d,
                ))
            } else {
                Ok(FxMarketSmileQuotes::three_point(atm, rr_25d, bf_25d))
            }
        })
    }

    /// Evaluates $(\sigma, \partial_x\sigma, \partial_\alpha\sigma, \partial_\rho\sigma, \partial_\nu\sigma, (\partial_F\sigma)_x)$
    /// at log-moneyness `x` in `T`, together with the moving-strike multiplier $G_x / (G_x + G_\sigma \sigma_x)$
    /// for either ATM-DNS (`side = None`) or constant-delta (`side = Some(Call | Put)`).
    fn pillar_vol_and_sensis(
        &self,
        x: T,
        side: Option<FxOptionSide>,
    ) -> Result<(T, [T; 3], T), SabrFxSmileError> {
        let f = self.forward();
        // Lanes: 0 = x, 1 = alpha, 2 = rho, 3 = nu, 4 = F (holding x fixed!)
        let jet = sabr_lognormal_vol_at_x_jet(
            Jet::<T, 5>::var(x, 0),
            Jet::var(f, 4),
            Jet::c(self.expiry),
            Jet::var(self.params.alpha, 1),
            Jet::c(self.params.beta),
            Jet::var(self.params.rho, 2),
            Jet::var(self.params.nu, 3),
        );
        let sig = jet.v;
        let sig_x = jet.d[0];
        let mult = self.sticky_delta_multiplier(x, sig, sig_x, side)?;
        let d_theta = [jet.d[1] * mult, jet.d[2] * mult, jet.d[3] * mult];
        let d_f = jet.d[4] * mult;
        Ok((sig, d_theta, d_f))
    }

    /// Exact factor $G_x / (G_x + G_\sigma \sigma_x)$ converting fixed-strike vol sensitivities
    /// $\partial \sigma / \partial \theta$ into moving-strike (constant-delta or ATM-DNS) vol
    /// sensitivities $d\sigma(K(\Delta)) / d\theta$.
    fn sticky_delta_multiplier(
        &self,
        x: T,
        sig: T,
        sig_x: T,
        side: Option<FxOptionSide>,
    ) -> Result<T, SabrFxSmileError> {
        let sqrt_t = self.expiry.sqrt();
        match side {
            None => {
                // ATM-DNS: x - eta * sig^2 * T = 0 => G_x = 1, G_sig = -2 * eta * sig * T.
                let eta = self.delta_convention.atm_eta();
                let denom = T::one() - sig * sig_x * self.expiry * (2.0 * eta);
                if !denom.all_lanes_finite() || denom.val().abs() <= 1e-12 {
                    return Err(SabrFxSmileError::SingularJacobian(
                        "singular ATM-DNS moving-strike multiplier",
                    ));
                }
                Ok(T::one() / denom)
            }
            Some(opt_side) => {
                let s = sig * sqrt_t;
                if !self.delta_convention.is_premium_adjusted() {
                    // Constant unadjusted delta: d1(x, s) = -x/s + 0.5*s = const
                    // => dx = -d2 * sqrt(T) * dsig => mult = 1 / (1 + d2 * sqrt(T) * sig_x).
                    let d2 = -x / s - s * 0.5;
                    let denom = T::one() + d2 * sqrt_t * sig_x;
                    if !denom.all_lanes_finite() || denom.val().abs() <= 1e-12 {
                        return Err(SabrFxSmileError::SingularJacobian(
                            "singular unadjusted sticky-delta multiplier",
                        ));
                    }
                    Ok(T::one() / denom)
                } else {
                    // Constant premium-adjusted delta: L(x, s) = x + ln Phi(phi * d2) = const.
                    let phi = match opt_side {
                        FxOptionSide::Call => 1.0,
                        FxOptionSide::Put => -1.0,
                    };
                    let d1 = -x / s + s * 0.5;
                    let d2 = d1 - s;
                    let z = d2 * phi;
                    let hz = hazard(z);
                    let lx = T::one() - hz * phi / s;
                    let ls = -(hz * phi * d1) / s;
                    let denom = lx + ls * sqrt_t * sig_x;
                    let scale = lx.val().abs() + (ls * sqrt_t * sig_x).val().abs() + 1.0;
                    if !denom.all_lanes_finite() || denom.val().abs() <= 1e-12 * scale {
                        return Err(SabrFxSmileError::SingularJacobian(
                            "singular premium-adjusted sticky-delta multiplier (near call delta peak)",
                        ));
                    }
                    Ok(lx / denom)
                }
            }
        }
    }

    /// Computes exact 3x3 Jacobian $J_{q,\theta} = \partial (\sigma_{\mathrm{ATM}}, \mathrm{RR}_{25}, \mathrm{BF}_{25}) / \partial (\alpha, \rho, \nu)$,
    /// its inverse $J_{\theta, q} = J_{q,\theta}^{-1}$, and the pillar strikes / implied quotes.
    pub fn try_quote_jacobian(&self) -> Result<SabrFxQuoteJacobian<T>, SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (jac, _) = self.try_quote_jacobian_with_forward_sensi()?;
            Ok(jac)
        })
    }

    fn try_quote_jacobian_with_forward_sensi(
        &self,
    ) -> Result<(SabrFxQuoteJacobian<T>, [T; 3]), SabrFxSmileError> {
        let f = self.forward();
        let x_atm = self.try_atm_dns_log_moneyness()?;
        let x_25p = self.try_log_moneyness_from_delta(FxOptionSide::Put, T::from_f64(-0.25))?;
        let x_25c = self.try_log_moneyness_from_delta(FxOptionSide::Call, T::from_f64(0.25))?;

        let (v_atm, d_atm, df_atm) = self.pillar_vol_and_sensis(x_atm, None)?;
        let (v_25p, d_25p, df_25p) = self.pillar_vol_and_sensis(x_25p, Some(FxOptionSide::Put))?;
        let (v_25c, d_25c, df_25c) = self.pillar_vol_and_sensis(x_25c, Some(FxOptionSide::Call))?;

        let mut dquote_dparam = [[T::zero(); 3]; 3];
        for j in 0..3 {
            dquote_dparam[0][j] = d_atm[j];
            dquote_dparam[1][j] = d_25c[j] - d_25p[j];
            dquote_dparam[2][j] = (d_25c[j] + d_25p[j]) * 0.5 - d_atm[j];
        }
        let dparam_dquote = invert_3x3(dquote_dparam)?;

        let k_25p = f * x_25p.exp();
        let k_atm = f * x_atm.exp();
        let k_25c = f * x_25c.exp();
        let rr_25 = v_25c - v_25p;
        let bf_25 = (v_25c + v_25p) * 0.5 - v_atm;

        let dq_df = [df_atm, df_25c - df_25p, (df_25c + df_25p) * 0.5 - df_atm];
        let jac = SabrFxQuoteJacobian {
            dquote_dparam,
            dparam_dquote,
            pillar_strikes: [k_25p, k_atm, k_25c],
            quotes: [v_atm, rr_25, bf_25],
        };
        Ok((jac, dq_df))
    }

    /// Domestic-currency Garman-Kohlhagen option price at `strike` using SABR smile volatility.
    pub fn try_option_price(&self, strike: T, side: FxOptionSide) -> Result<T, SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let vol = self.try_implied_vol(strike)?;
            let price = garman_kohlhagen_price(
                self.spot,
                strike,
                vol,
                self.expiry,
                self.r_dom,
                self.r_for,
                side == FxOptionSide::Call,
            );
            if !price.all_lanes_finite() || price.val() < 0.0 {
                return Err(SabrFxSmileError::InvalidInput(
                    "non-finite or negative FX option price",
                ));
            }
            Ok(price)
        })
    }

    /// Sticky-strike vs sticky-delta option vega and spot-delta decomposition at `strike`.
    pub fn try_option_vega_report(
        &self,
        strike: T,
        side: FxOptionSide,
    ) -> Result<SabrFxOptionVegaReport<T>, SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_section()?;
            if !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(SabrFxSmileError::InvalidInput(
                    "option strike must be finite and strictly positive",
                ));
            }
            let (jac, dq_df) = self.try_quote_jacobian_with_forward_sensi()?;

            let f = self.forward();
            let x = log_ratio(strike, f);
            // Lanes: 0 = x, 1 = alpha, 2 = rho, 3 = nu, 4 = F (at fixed x).
            let jet = sabr_lognormal_vol_at_x_jet(
                Jet::<T, 5>::var(x, 0),
                Jet::var(f, 4),
                Jet::c(self.expiry),
                Jet::var(self.params.alpha, 1),
                Jet::c(self.params.beta),
                Jet::var(self.params.rho, 2),
                Jet::var(self.params.nu, 3),
            );
            let sig = jet.v;
            let sig_x = jet.d[0];
            let dsig_dtheta_fixed_k = [jet.d[1], jet.d[2], jet.d[3]];
            // At fixed K, dx/dF = -1/F, so (d sigma / dF)|_K = (d sigma / dF)|_x - sig_x / F.
            let dsig_df_fixed_k = jet.d[4] - sig_x / f;
            let df_ds = f / self.spot;
            let dsig_ds_fixed_k = dsig_df_fixed_k * df_ds;

            let is_call = side == FxOptionSide::Call;
            let price = garman_kohlhagen_price(
                self.spot,
                strike,
                sig,
                self.expiry,
                self.r_dom,
                self.r_for,
                is_call,
            );
            let bs_vega =
                garman_kohlhagen_vega(self.spot, strike, sig, self.expiry, self.r_dom, self.r_for);
            let sticky_strike_delta = garman_kohlhagen_spot_delta(
                self.spot,
                strike,
                sig,
                self.expiry,
                self.r_dom,
                self.r_for,
                is_call,
            );
            let sticky_sabr_delta = sticky_strike_delta + bs_vega * dsig_ds_fixed_k;

            let param_vega = [
                bs_vega * dsig_dtheta_fixed_k[0],
                bs_vega * dsig_dtheta_fixed_k[1],
                bs_vega * dsig_dtheta_fixed_k[2],
            ];

            // Sticky-strike vol weights: w_ss = J_{q,theta}^{-T} * grad_theta(sigma(K))
            // = J_{theta,q}^T * grad_theta(sigma(K)).
            let mut sticky_strike_vol_weights = [T::zero(); 3];
            for (q_idx, w) in sticky_strike_vol_weights.iter_mut().enumerate() {
                let mut acc = T::zero();
                for p_idx in 0..3 {
                    acc += jac.dparam_dquote[p_idx][q_idx] * dsig_dtheta_fixed_k[p_idx];
                }
                *w = acc;
            }
            let sticky_strike_quote_vega = [
                bs_vega * sticky_strike_vol_weights[0],
                bs_vega * sticky_strike_vol_weights[1],
                bs_vega * sticky_strike_vol_weights[2],
            ];

            // Sticky-delta spot delta: holding market quotes q fixed as spot S moves:
            // Delta_SD = Delta_SABR - v_quote_SS . (dq / dS)|_theta.
            let mut spot_recal_corr = T::zero();
            for q_idx in 0..3 {
                spot_recal_corr += sticky_strike_quote_vega[q_idx] * (dq_df[q_idx] * df_ds);
            }
            let sticky_delta_delta = sticky_sabr_delta - spot_recal_corr;

            // Sticky-delta vol weights (holding option's own Black delta fixed as quotes move).
            let sd_mult = self.sticky_delta_multiplier(x, sig, sig_x, Some(side))?;
            let sticky_delta_vol_weights = [
                sticky_strike_vol_weights[0] * sd_mult,
                sticky_strike_vol_weights[1] * sd_mult,
                sticky_strike_vol_weights[2] * sd_mult,
            ];
            let sticky_delta_quote_vega = [
                bs_vega * sticky_delta_vol_weights[0],
                bs_vega * sticky_delta_vol_weights[1],
                bs_vega * sticky_delta_vol_weights[2],
            ];

            let report = SabrFxOptionVegaReport {
                price,
                implied_vol: sig,
                bs_vega,
                sticky_strike_delta,
                sticky_sabr_delta,
                sticky_delta_delta,
                param_vega,
                sticky_strike_vol_weights,
                sticky_delta_vol_weights,
                sticky_strike_quote_vega,
                sticky_delta_quote_vega,
            };
            if ![
                report.price,
                report.implied_vol,
                report.bs_vega,
                report.sticky_strike_delta,
                report.sticky_sabr_delta,
                report.sticky_delta_delta,
            ]
            .iter()
            .chain(report.param_vega.iter())
            .chain(report.sticky_strike_vol_weights.iter())
            .chain(report.sticky_delta_vol_weights.iter())
            .chain(report.sticky_strike_quote_vega.iter())
            .chain(report.sticky_delta_quote_vega.iter())
            .all(Real::all_lanes_finite)
            {
                return Err(SabrFxSmileError::InvalidInput(
                    "non-finite SABR FX option vega report",
                ));
            }
            Ok(report)
        })
    }
}

// -----------------------------------------------------------------------------
// Damped Gauss-Newton / Levenberg-Marquardt SABR FX Smile Calibration + IFT AD
// -----------------------------------------------------------------------------

#[derive(Copy, Clone)]
struct CalibrationMarket<T: Real> {
    spot: T,
    r_dom: T,
    r_for: T,
    expiry: T,
    beta: T,
    delta_convention: SabrFxDeltaConvention,
}

fn eval_calibration_residuals_generic<T: Real>(
    mkt: &CalibrationMarket<T>,
    theta: [T; 3],
    quotes: &FxMarketSmileQuotes<T>,
) -> Result<Vec<T>, SabrFxSmileError> {
    let params = SabrFxSmileParams::try_new(theta[0], mkt.beta, theta[1], theta[2])?;
    let smile = SabrFxDeltaSmileSection::try_new(
        mkt.spot,
        mkt.r_dom,
        mkt.r_for,
        mkt.expiry,
        params,
        mkt.delta_convention,
    )?;
    let model = smile.try_implied_market_quotes(quotes.has_10d())?;
    let mut res = Vec::with_capacity(if quotes.has_10d() { 5 } else { 3 });
    res.push(model.atm_dns_vol - quotes.atm_dns_vol);
    res.push(model.rr_25d - quotes.rr_25d);
    res.push(model.bf_25d - quotes.bf_25d);
    if let (Some(m_rr10), Some(m_bf10), Some(q_rr10), Some(q_bf10)) =
        (model.rr_10d, model.bf_10d, quotes.rr_10d, quotes.bf_10d)
    {
        res.push(m_rr10 - q_rr10);
        res.push(m_bf10 - q_bf10);
    }
    Ok(res)
}

/// Evaluates normal-equation gradient $g(\theta) = J_\theta(\theta)^\top r(\theta) \in T^3$
/// analytically in `T` for exact 5-point least-squares IFT lifting.
fn eval_least_squares_normal_eq<T: Real>(
    mkt: &CalibrationMarket<T>,
    theta: [T; 3],
    quotes: &FxMarketSmileQuotes<T>,
) -> Result<[T; 3], SabrFxSmileError> {
    let params = SabrFxSmileParams::try_new(theta[0], mkt.beta, theta[1], theta[2])?;
    let smile = SabrFxDeltaSmileSection::try_new(
        mkt.spot,
        mkt.r_dom,
        mkt.r_for,
        mkt.expiry,
        params,
        mkt.delta_convention,
    )?;

    let x_atm = smile.try_atm_dns_log_moneyness()?;
    let x_25p = smile.try_log_moneyness_from_delta(FxOptionSide::Put, T::from_f64(-0.25))?;
    let x_25c = smile.try_log_moneyness_from_delta(FxOptionSide::Call, T::from_f64(0.25))?;

    let (v_atm, d_atm, _) = smile.pillar_vol_and_sensis(x_atm, None)?;
    let (v_25p, d_25p, _) = smile.pillar_vol_and_sensis(x_25p, Some(FxOptionSide::Put))?;
    let (v_25c, d_25c, _) = smile.pillar_vol_and_sensis(x_25c, Some(FxOptionSide::Call))?;

    let mut rows: Vec<(T, [T; 3])> = Vec::with_capacity(5);
    rows.push((v_atm - quotes.atm_dns_vol, d_atm));
    rows.push((
        (v_25c - v_25p) - quotes.rr_25d,
        [
            d_25c[0] - d_25p[0],
            d_25c[1] - d_25p[1],
            d_25c[2] - d_25p[2],
        ],
    ));
    rows.push((
        (v_25c + v_25p) * 0.5 - v_atm - quotes.bf_25d,
        [
            (d_25c[0] + d_25p[0]) * 0.5 - d_atm[0],
            (d_25c[1] + d_25p[1]) * 0.5 - d_atm[1],
            (d_25c[2] + d_25p[2]) * 0.5 - d_atm[2],
        ],
    ));

    if let (Some(q_rr10), Some(q_bf10)) = (quotes.rr_10d, quotes.bf_10d) {
        let x_10p = smile.try_log_moneyness_from_delta(FxOptionSide::Put, T::from_f64(-0.10))?;
        let x_10c = smile.try_log_moneyness_from_delta(FxOptionSide::Call, T::from_f64(0.10))?;
        let (v_10p, d_10p, _) = smile.pillar_vol_and_sensis(x_10p, Some(FxOptionSide::Put))?;
        let (v_10c, d_10c, _) = smile.pillar_vol_and_sensis(x_10c, Some(FxOptionSide::Call))?;
        rows.push((
            (v_10c - v_10p) - q_rr10,
            [
                d_10c[0] - d_10p[0],
                d_10c[1] - d_10p[1],
                d_10c[2] - d_10p[2],
            ],
        ));
        rows.push((
            (v_10c + v_10p) * 0.5 - v_atm - q_bf10,
            [
                (d_10c[0] + d_10p[0]) * 0.5 - d_atm[0],
                (d_10c[1] + d_10p[1]) * 0.5 - d_atm[1],
                (d_10c[2] + d_10p[2]) * 0.5 - d_atm[2],
            ],
        ));
    }

    let mut grad = [T::zero(); 3];
    for (rk, jk) in &rows {
        for j in 0..3 {
            grad[j] += *rk * jk[j];
        }
    }
    Ok(grad)
}

struct PrimalFit {
    theta: [f64; 3],
    rms_error: f64,
    iterations: usize,
    /// Exact primal system Jacobian: $J_\theta$ (3-pt) or objective Hessian $H = J^\top J + \sum r_k \nabla^2 r_k$ (5-pt).
    sys_jac: Matrix3<f64>,
}

fn run_primal_lm_from_seed(
    mkt: &CalibrationMarket<f64>,
    quotes: &FxMarketSmileQuotes<f64>,
    seed: [f64; 3],
) -> Result<PrimalFit, SabrFxSmileError> {
    let is_5pt = quotes.has_10d();
    let mkt_d1 = CalibrationMarket {
        spot: Dual::<3>::from_value(mkt.spot),
        r_dom: Dual::from_value(mkt.r_dom),
        r_for: Dual::from_value(mkt.r_for),
        expiry: Dual::from_value(mkt.expiry),
        beta: Dual::from_value(mkt.beta),
        delta_convention: mkt.delta_convention,
    };
    let eval_d1 = |th: [f64; 3]| -> Result<(Vec<f64>, Vec<[f64; 3]>), SabrFxSmileError> {
        if th[0] <= 1e-8 || th[0] > 1e4 || th[1].abs() >= 0.9999 || th[2] < 0.0 || th[2] > 20.0 {
            return Err(SabrFxSmileError::CalibrationFailed("trial out of domain"));
        }
        let q_d = FxMarketSmileQuotes {
            atm_dns_vol: Dual::<3>::from_value(quotes.atm_dns_vol),
            rr_25d: Dual::from_value(quotes.rr_25d),
            bf_25d: Dual::from_value(quotes.bf_25d),
            rr_10d: quotes.rr_10d.map(Dual::from_value),
            bf_10d: quotes.bf_10d.map(Dual::from_value),
        };
        let th_d = [
            Dual::variable(th[0], 0),
            Dual::variable(th[1], 1),
            Dual::variable(th[2], 2),
        ];
        let res = eval_calibration_residuals_generic(&mkt_d1, th_d, &q_d)?;
        let r_vals = res.iter().map(|v| v.val).collect();
        let j_rows = res.iter().map(|v| v.d).collect();
        Ok((r_vals, j_rows))
    };

    let mut theta = seed;
    let (mut r, mut j_rows) = eval_d1(theta)?;
    let m = r.len();
    let mut cost: f64 = 0.5 * r.iter().map(|v| v * v).sum::<f64>();
    let mut lambda = 1e-3_f64;
    let mut iters = 0usize;

    for iter in 0..80 {
        iters = iter + 1;
        let mut jtj = Matrix3::<f64>::zeros();
        let mut g = Vector3::<f64>::zeros();
        for k in 0..m {
            let jk = Vector3::new(j_rows[k][0], j_rows[k][1], j_rows[k][2]);
            jtj += jk * jk.transpose();
            g += jk * r[k];
        }
        let max_res = r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let grad_inf = g.amax();
        if (!is_5pt && max_res <= 1e-13) || (is_5pt && grad_inf <= 1e-13) {
            break;
        }

        let mut accepted = false;
        for _ in 0..24 {
            let mut a = jtj;
            for d in 0..3 {
                a[(d, d)] += lambda * jtj[(d, d)].max(1e-8);
            }
            let Some(step) = a.lu().solve(&(-g)) else {
                lambda *= 10.0;
                continue;
            };
            if !step.iter().all(|v| v.is_finite()) {
                lambda *= 10.0;
                continue;
            }
            let cand = [theta[0] + step[0], theta[1] + step[1], theta[2] + step[2]];
            if let Ok((r_new, j_new)) = eval_d1(cand) {
                let cost_new: f64 = 0.5 * r_new.iter().map(|v| v * v).sum::<f64>();
                if cost_new < cost || (!is_5pt && cost_new <= 1e-28) {
                    let step_norm = step.amax();
                    theta = cand;
                    r = r_new;
                    j_rows = j_new;
                    cost = cost_new;
                    lambda = (lambda * 0.25).max(1e-15);
                    accepted = true;
                    if step_norm <= 1e-14 * (1.0 + theta[0].abs().max(theta[2].abs()))
                        && ((!is_5pt && r.iter().map(|v| v.abs()).fold(0.0, f64::max) <= 1e-13)
                            || (is_5pt && grad_inf <= 1e-12))
                    {
                        break;
                    }
                    break;
                }
            }
            lambda = (lambda * 8.0).min(1e12);
        }
        if !accepted {
            break;
        }
    }

    if !is_5pt {
        // Polish 3-point exact root with pure Newton if needed.
        for _ in 0..8 {
            let max_res = r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if max_res <= 1e-14 {
                break;
            }
            let j_mat = Matrix3::from_rows(&[
                nalgebra::RowVector3::from_row_slice(&j_rows[0]),
                nalgebra::RowVector3::from_row_slice(&j_rows[1]),
                nalgebra::RowVector3::from_row_slice(&j_rows[2]),
            ]);
            let rhs = Vector3::new(-r[0], -r[1], -r[2]);
            let Some(step) = j_mat.lu().solve(&rhs) else {
                break;
            };
            let cand = [theta[0] + step[0], theta[1] + step[1], theta[2] + step[2]];
            if let Ok((r_new, j_new)) = eval_d1(cand) {
                let max_new = r_new.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if max_new < max_res {
                    theta = cand;
                    r = r_new;
                    j_rows = j_new;
                    iters += 1;
                    continue;
                }
            }
            break;
        }

        let max_res = r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_res > 1e-11 {
            return Err(SabrFxSmileError::CalibrationFailed(
                "3-point SABR FX calibration failed to reach target tolerance",
            ));
        }
        let sys_jac = Matrix3::from_rows(&[
            nalgebra::RowVector3::from_row_slice(&j_rows[0]),
            nalgebra::RowVector3::from_row_slice(&j_rows[1]),
            nalgebra::RowVector3::from_row_slice(&j_rows[2]),
        ]);
        let rms = (r.iter().map(|v| v * v).sum::<f64>() / 3.0).sqrt();
        Ok(PrimalFit {
            theta,
            rms_error: rms,
            iterations: iters,
            sys_jac,
        })
    } else {
        // 5-point least squares: polish to exact normal-equation stationary point J^T r = 0
        // using exact second-order objective Hessian H = J^T J + sum_k r_k * Hess(r_k) via Dual2<3>.
        let mkt_d2 = CalibrationMarket {
            spot: Dual2::<3>::from_value(mkt.spot),
            r_dom: Dual2::from_value(mkt.r_dom),
            r_for: Dual2::from_value(mkt.r_for),
            expiry: Dual2::from_value(mkt.expiry),
            beta: Dual2::from_value(mkt.beta),
            delta_convention: mkt.delta_convention,
        };
        let eval_d2 =
            |th: [f64; 3]| -> Result<(f64, Vector3<f64>, Matrix3<f64>), SabrFxSmileError> {
                if th[0] <= 1e-8
                    || th[0] > 1e4
                    || th[1].abs() >= 0.9999
                    || th[2] < 0.0
                    || th[2] > 20.0
                {
                    return Err(SabrFxSmileError::CalibrationFailed("trial out of domain"));
                }
                let q_d2 = FxMarketSmileQuotes {
                    atm_dns_vol: Dual2::<3>::from_value(quotes.atm_dns_vol),
                    rr_25d: Dual2::from_value(quotes.rr_25d),
                    bf_25d: Dual2::from_value(quotes.bf_25d),
                    rr_10d: quotes.rr_10d.map(Dual2::from_value),
                    bf_10d: quotes.bf_10d.map(Dual2::from_value),
                };
                let th_d2 = [
                    Dual2::variable(th[0], 0),
                    Dual2::variable(th[1], 1),
                    Dual2::variable(th[2], 2),
                ];
                let res = eval_calibration_residuals_generic(&mkt_d2, th_d2, &q_d2)?;
                let mut obj = 0.0;
                let mut grad = Vector3::zeros();
                let mut hess = Matrix3::zeros();
                for rk in &res {
                    obj += 0.5 * rk.val * rk.val;
                    for i in 0..3 {
                        grad[i] += rk.val * rk.d1[i];
                        for j in 0..3 {
                            hess[(i, j)] += rk.d1[i] * rk.d1[j] + rk.val * rk.d2[i][j];
                        }
                    }
                }
                Ok((obj, grad, hess))
            };

        let (mut obj, mut grad, mut hess) = eval_d2(theta)?;
        for _ in 0..24 {
            if grad.amax() <= 1e-15 {
                break;
            }
            let Some(step) = hess.lu().solve(&(-grad)) else {
                break;
            };
            if !step.iter().all(|v| v.is_finite()) {
                break;
            }
            let mut alpha_step = 1.0_f64;
            let mut improved = false;
            for _ in 0..12 {
                let cand = [
                    theta[0] + alpha_step * step[0],
                    theta[1] + alpha_step * step[1],
                    theta[2] + alpha_step * step[2],
                ];
                if let Ok((obj_new, grad_new, hess_new)) = eval_d2(cand)
                    && (grad_new.amax() < grad.amax() || obj_new < obj)
                {
                    theta = cand;
                    obj = obj_new;
                    grad = grad_new;
                    hess = hess_new;
                    iters += 1;
                    improved = true;
                    break;
                }
                alpha_step *= 0.5;
            }
            if !improved {
                break;
            }
        }

        if grad.amax() > 1e-10 {
            return Err(SabrFxSmileError::CalibrationFailed(
                "5-point SABR least-squares calibration did not converge to a stationary point",
            ));
        }
        let rms = (2.0 * obj / 5.0).sqrt();
        Ok(PrimalFit {
            theta,
            rms_error: rms,
            iterations: iters,
            sys_jac: hess,
        })
    }
}

/// Calibrates SABR parameters $(\alpha, \rho, \nu)$ (for fixed $\beta \in [0, 1]$) to
/// 3-point `{ATM-DNS, 25D-RR, 25D-BF}` or 5-point `{ATM-DNS, 25D-RR, 25D-BF, 10D-RR, 10D-BF}`
/// FX market smile quotes via damped Levenberg–Marquardt with exact Implicit Function Theorem (`IFT`)
/// AD sensitivity propagation (`f64`, `Dual`, `Dual2`, `TapeVar`).
pub fn try_calibrate_sabr_fx_smile<T: Real>(
    spot: T,
    r_dom: T,
    r_for: T,
    expiry: T,
    beta: T,
    delta_convention: SabrFxDeltaConvention,
    quotes: &FxMarketSmileQuotes<T>,
) -> Result<SabrFxCalibrationResult<T>, SabrFxSmileError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if ![spot, r_dom, r_for, expiry, beta]
            .iter()
            .all(Real::all_lanes_finite)
            || spot.val() <= 0.0
            || expiry.val() <= 0.0
            || !(0.0..=1.0).contains(&beta.val())
        {
            return Err(SabrFxSmileError::InvalidInput(
                "spot and expiry must be positive; beta must lie in [0, 1]; all lanes must be finite",
            ));
        }
        quotes.validate()?;

        let s0 = spot.val();
        let rd0 = r_dom.val();
        let rf0 = r_for.val();
        let t0 = expiry.val();
        let b0 = beta.val();
        let f0 = s0 * ((rd0 - rf0) * t0).exp();
        let q0 = FxMarketSmileQuotes {
            atm_dns_vol: quotes.atm_dns_vol.val(),
            rr_25d: quotes.rr_25d.val(),
            bf_25d: quotes.bf_25d.val(),
            rr_10d: quotes.rr_10d.map(Real::val),
            bf_10d: quotes.bf_10d.map(Real::val),
        };

        // Hagan asymptotic initial guess + deterministic backup seeds.
        let alpha_init = q0.atm_dns_vol * f0.powf(1.0 - b0);
        let sqrt_t0 = t0.sqrt();
        let bf_eff = q0.bf_25d.max(5e-4);
        let nu_asymp = (12.0 * bf_eff / (0.455 * q0.atm_dns_vol * t0))
            .sqrt()
            .clamp(0.15, 2.5);
        let rho_nu_target = q0.rr_25d / (0.6745 * sqrt_t0) + (1.0 - b0) * q0.atm_dns_vol;
        let rho_asymp = (rho_nu_target / nu_asymp).clamp(-0.8, 0.8);

        let seeds = [
            [alpha_init, rho_asymp, nu_asymp],
            [alpha_init, 0.0, 0.6],
            [alpha_init, rho_asymp.signum() * 0.4, 1.2],
            [alpha_init * 0.98, 0.0, 0.25],
        ];

        let mkt_f64 = CalibrationMarket {
            spot: s0,
            r_dom: rd0,
            r_for: rf0,
            expiry: t0,
            beta: b0,
            delta_convention,
        };
        let mut best_fit: Option<PrimalFit> = None;
        for seed in seeds {
            if let Ok(fit) = run_primal_lm_from_seed(&mkt_f64, &q0, seed) {
                if !quotes.has_10d() || fit.rms_error <= 1e-12 {
                    best_fit = Some(fit);
                    break;
                }
                let replace = best_fit
                    .as_ref()
                    .is_none_or(|prev| fit.rms_error < prev.rms_error);
                if replace {
                    best_fit = Some(fit);
                }
            }
        }
        let fit = best_fit.ok_or(SabrFxSmileError::CalibrationFailed(
            "SABR FX smile calibration failed from all initial seeds",
        ))?;

        // Check primal system Jacobian conditioning and invert for exact IFT lift.
        let mut sys_arr = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                sys_arr[i][j] = fit.sys_jac[(i, j)];
            }
        }
        let inv_sys = invert_3x3(sys_arr)?;

        // Fixed-Jacobian Newton lift:
        // - 1 step gives exact 1st-order AD sensitivities (Dual, 1st-order TapeVar).
        // - 2 steps give exact 1st AND 2nd-order AD sensitivities (Dual2, Hessian TapeVar).
        let mkt_t = CalibrationMarket {
            spot,
            r_dom,
            r_for,
            expiry,
            beta,
            delta_convention,
        };
        let is_5pt = quotes.has_10d();
        let eval_sys = |th: [T; 3]| -> Result<[T; 3], SabrFxSmileError> {
            if !is_5pt {
                let r = eval_calibration_residuals_generic(&mkt_t, th, quotes)?;
                Ok([r[0], r[1], r[2]])
            } else {
                eval_least_squares_normal_eq(&mkt_t, th, quotes)
            }
        };

        let mut theta_t = [
            T::from_f64(fit.theta[0]),
            T::from_f64(fit.theta[1]),
            T::from_f64(fit.theta[2]),
        ];

        let lift_steps = if T::needs_second_order() { 2 } else { 1 };
        for _ in 0..lift_steps {
            let f_val = eval_sys(theta_t)?;
            let mut next = theta_t;
            for i in 0..3 {
                let mut delta_i = T::zero();
                for j in 0..3 {
                    delta_i += f_val[j] * inv_sys[i][j];
                }
                next[i] -= delta_i;
            }
            theta_t = next;
        }

        let params = SabrFxSmileParams::try_new(theta_t[0], beta, theta_t[1], theta_t[2])?;
        let smile =
            SabrFxDeltaSmileSection::try_new(spot, r_dom, r_for, expiry, params, delta_convention)?;
        let fitted_quotes = smile.try_implied_market_quotes(is_5pt)?;

        Ok(SabrFxCalibrationResult {
            smile,
            fitted_quotes,
            rms_error: fit.rms_error,
            iterations: fit.iterations,
        })
    })
}
