//! `rateslib`/Clark SABR FX delta-smile calibration, strike-from-delta inversion,
//! and sticky-strike vs sticky-delta vega Jacobians with exact `<T: Real>` AD.

use crate::black_delta::{
    FxDeltaCalculator, FxDeltaConvention, FxDeltaError, FxOptionSide, log_pa_at_strike, log_ratio,
    strike_at,
};
use crate::{garman_kohlhagen_price, garman_kohlhagen_spot_delta, garman_kohlhagen_vega};
use nalgebra::{Matrix3, Vector3};
use ql_ad::{Dual, Dual2, Jet1, Real};
use ql_math::normal_inverse_mills_ratio_ad as hazard;
use ql_vol::{AdSabrSmile, sabr_quote_sensitivities};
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

    fn entries(&self) -> [T; 5] {
        [
            self.atm_dns_vol,
            self.rr_25d,
            self.bf_25d,
            self.rr_10d.unwrap_or_else(T::zero),
            self.bf_10d.unwrap_or_else(T::zero),
        ]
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

// Use the same Hagan (2002) Eq. 2.17 kernel for prices, strike
// inversion and quote sensitivities. The FX boundary also admits T=0.
fn hagan<T: Real, U: Real>(
    forward: T,
    expiry: T,
    p: &SabrFxSmileParams<T>,
    lift: impl Fn(T) -> U,
) -> AdSabrSmile<U> {
    AdSabrSmile {
        forward: lift(forward),
        expiry: lift(expiry),
        alpha: lift(p.alpha),
        beta: lift(p.beta),
        rho: lift(p.rho),
        nu: lift(p.nu),
    }
}

fn vol_at_x<T: Real>(x: T, model: AdSabrSmile<T>) -> T {
    let Ok(k) = strike_at(model.forward, x) else {
        return T::from_f64(f64::NAN);
    };
    let gap = if x.val().abs() <= 0.5 {
        -model.forward * x.exp_m1()
    } else {
        model.forward - k
    };
    model.vol_with_difference(k, gap)
}

fn sabr_lognormal_vol_at_x<T: Real>(x: T, f: T, t: T, p: &SabrFxSmileParams<T>) -> T {
    vol_at_x(x, hagan(f, t, p, |v| v))
}

fn lift_log_moneyness<T: Real>(
    x_star: f64,
    slope: f64,
    residual: impl Fn(T) -> T,
) -> Result<T, SabrFxSmileError> {
    ql_ad::try_ift_lift_1d_iterated(x_star, slope, residual)
        .map_err(|_| SabrFxSmileError::DeltaSolverFailed("invalid delta strike lift"))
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
        let vol = hagan(forward, expiry, params, |v| v).vol(strike);
        if !vol.all_lanes_finite() || vol.val() <= 0.0 {
            return Err(SabrFxSmileError::InvalidInput(
                "SABR implied volatility is non-finite or non-positive",
            ));
        }
        Ok(vol)
    })
}

// L = x + log Phi(z). Keep the combined tail exponents in L itself.
fn log_pa_jet<T: Real>(x: Jet1<T>, s: Jet1<T>, phi: f64) -> Jet1<T> {
    let z = (-x / s - s * 0.5) * phi;
    Jet1 {
        v: log_pa_at_strike(x.v, z.v, s.v, phi),
        dv: x.dv + hazard(z.v) * z.dv,
    }
}

fn log_pa_real<T: Real>(x: T, s: T, phi: f64) -> T {
    let z = (-x / s - s * 0.5) * phi;
    log_pa_at_strike(x, z, s, phi)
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

fn strike_bounds(f: f64) -> Result<(f64, f64), SabrFxSmileError> {
    if !f.is_finite() || f <= 0. {
        return Err(SabrFxSmileError::InvalidInput("unrepresentable FX forward"));
    }
    let log = f.ln();
    Ok((f64::from_bits(1).ln() - log, f64::MAX.ln() - log))
}

fn newton_tolerance(x: f64) -> f64 {
    1e-14 * (1.0 + x.abs())
}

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
        if fx.abs() <= newton_tolerance(x) {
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
    let v = vol_at_x(xd, hagan(forward, expiry, params, Dual::from_value));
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
    let v = vol_at_x(xd, hagan(forward, expiry, params, Dual2::from_value));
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
        crate::black_delta::forward_level(self.spot, (self.r_dom - self.r_for) * self.expiry)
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
            let jet = hagan(
                self.forward(),
                self.expiry,
                &self.params,
                Jet1::<T>::constant,
            )
            .vol(Jet1::variable(strike));
            let dsig_dk = jet.dv;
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
        let (xmin, xmax) = strike_bounds(f0)?;
        let t0 = self.expiry.val();
        let p0 = self.params.primal();
        let eta = self.delta_convention.atm_eta();

        let (v_atmf, _) = primal_sabr_vol_d1(0.0, f0, t0, &p0).ok_or(
            SabrFxSmileError::DeltaSolverFailed("invalid SABR volatility at forward"),
        )?;
        let x_init = eta * v_atmf * v_atmf * t0;

        let x_star = safeguarded_newton_1d(x_init, xmin, xmax, |x| {
            let (sig, dsig_dx) = primal_sabr_vol_d1(x, f0, t0, &p0)?;
            let g = x - eta * sig * sig * t0;
            let dg = 1.0 - 2.0 * eta * sig * dsig_dx * t0;
            Some((g, dg))
        })
        .ok_or(SabrFxSmileError::DeltaSolverFailed(
            "failed to converge ATM-DNS strike on SABR smile",
        ))?;

        let (sig, ds) = primal_sabr_vol_d1(x_star, f0, t0, &p0).ok_or(
            SabrFxSmileError::DeltaSolverFailed("invalid SABR volatility at ATM-DNS"),
        )?;
        let slope = 1. - 2. * eta * sig * ds * t0;
        if slope.abs() <= 1e-12 {
            return Err(SabrFxSmileError::DeltaSolverFailed(
                "singular ATM-DNS strike derivative",
            ));
        }
        lift_log_moneyness(x_star, slope, |x| {
            let v = sabr_lognormal_vol_at_x(x, f, self.expiry, &self.params);
            x - v * v * self.expiry * eta
        })
    }

    /// Exact ATM delta-neutral straddle strike $K_{\mathrm{ATM}}$ and implied volatility
    /// $\sigma_{\mathrm{SABR}}(K_{\mathrm{ATM}})$ with full IFT AD propagation.
    pub fn try_atm_dns_strike_and_vol(&self) -> Result<(T, T), SabrFxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let x_atm = self.try_atm_dns_log_moneyness()?;
            let f = self.forward();
            let k_atm = strike_at(f, x_atm)?;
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
        let (xmin, xmax) = strike_bounds(f0)?;
        let t0 = self.expiry.val();
        let sqrt_t0 = sqrt_t.val();
        let p0 = self.params.primal();

        let (v0, _) = primal_sabr_vol_d1(0.0, f0, t0, &p0).ok_or(
            SabrFxSmileError::DeltaSolverFailed("invalid SABR volatility at forward"),
        )?;
        let s0 = v0 * sqrt_t0;

        let black = |sd| {
            FxDeltaCalculator::new(
                side,
                self.delta_convention.into(),
                self.spot.val(),
                (-self.r_dom.val() * t0).exp(),
                (-self.r_for.val() * t0).exp(),
                sd,
            )
        };
        let x = if !self.delta_convention.is_premium_adjusted() {
            let z_target =
                crate::black_delta::unadjusted_quantile(abs_delta, weight).map_err(|_| {
                    SabrFxSmileError::DeltaSolverFailed("unadjusted delta has no finite inverse")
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

            let x_star = safeguarded_newton_1d(x_init, xmin, xmax, eval_unadj).ok_or(
                SabrFxSmileError::DeltaSolverFailed(
                    "failed to solve strike from unadjusted FX delta on SABR smile",
                ),
            )?;

            let (_, slope) = eval_unadj(x_star).filter(|(_, s)| *s > 1e-12).ok_or(
                SabrFxSmileError::DeltaSolverFailed(
                    "non-monotone or singular unadjusted FX delta strike root",
                ),
            )?;
            lift_log_moneyness(x_star, slope, |x| {
                let v = sabr_lognormal_vol_at_x(x, f, self.expiry, &self.params) * sqrt_t;
                x - v * (v * 0.5 - z_target * phi)
            })
        } else {
            // Premium-adjusted convention: L(x) = x + ln Phi(phi * d2(x, s(x))) = ln(abs_delta / weight).
            let lp = log_ratio(abs_delta, weight);
            let lp0 = lp.val();

            let eval_pa = |x: f64| -> Option<(f64, f64)> {
                let (sig, dsig_dx) = primal_sabr_vol_d1(x, f0, t0, &p0)?;
                let s_jet = Jet1 {
                    v: sig * sqrt_t0,
                    dv: dsig_dx * sqrt_t0,
                };
                let l_jet = log_pa_jet(Jet1::variable(x), s_jet, phi);
                if l_jet.v.is_finite() && l_jet.dv.is_finite() {
                    Some((l_jet.v - lp0, l_jet.dv))
                } else {
                    None
                }
            };

            // Flat-vol seed from FxDeltaCalculator.
            let flat_seed_x = black(s0)
                .ok()
                .and_then(|c| c.strike_from_delta(signed_delta.val()).ok())
                .map(|k| log_ratio(k, f0));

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
                if let Some(p) = safeguarded_newton_1d(x_peak, xmin, xmax, |x| {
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

                // The Black seed can already be the root. Check the right boundary
                // as well when doubling would skip over it.
                let mut hi = flat_seed_x
                    .filter(|&xs| xs > x_peak + 1e-6)
                    .unwrap_or(x_peak + (s0 * 0.7).max(0.05));
                let mut seed = None;
                for _ in 0..40 {
                    if let Some((f_hi, _)) = eval_pa(hi) {
                        if f_hi.abs() <= newton_tolerance(hi) {
                            seed = Some(hi);
                            break;
                        }
                        if f_hi < 0.0 {
                            seed = Some(
                                flat_seed_x
                                    .filter(|&xs| xs > x_peak && xs < hi)
                                    .unwrap_or(0.5 * (x_peak + hi)),
                            );
                            break;
                        }
                    }
                    if hi >= xmax {
                        break;
                    }
                    hi = (x_peak + (hi - x_peak) * 2.0 + 0.1).min(xmax);
                }
                let seed = seed.ok_or(SabrFxSmileError::DeltaSolverFailed(
                    "failed to bracket premium-adjusted call high-strike branch",
                ))?;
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
                safeguarded_newton_1d(seed, xmin, xmax, eval_pa)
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
                                lo = (lo - 1.0).max(xmin);
                            }
                            if fhi <= 0.0 {
                                hi = (hi + 1.0).min(xmax);
                            }
                        }
                        bisect_monotone_1d(lo, hi, |x| eval_pa(x).map(|(v, _)| v))
                    })
                    .ok_or(SabrFxSmileError::DeltaSolverFailed(
                        "failed to converge premium-adjusted put strike on SABR smile",
                    ))?
            };

            let (_, slope) = eval_pa(x_star).filter(|(_, s)| *s * phi < -1e-12).ok_or(
                SabrFxSmileError::DeltaSolverFailed(
                    "singular or wrong-branch premium-adjusted delta strike root",
                ),
            )?;
            lift_log_moneyness(x_star, slope, |x| {
                let v = sabr_lognormal_vol_at_x(x, f, self.expiry, &self.params) * sqrt_t;
                log_pa_real(x, v, phi) - lp
            })
        }?;
        // The root lives in log strike. A representable K can still round
        // onto a different probability when the distribution is narrow.
        let k = strike_at(f0, x.val())?;
        let vol = try_sabr_lognormal_vol(k, f0, t0, &p0)?;
        let observed = black(vol * sqrt_t0)?.delta_from_strike(k)?;
        if ((observed - signed_delta.val()) / signed_delta.val()).abs() > f64::EPSILON.sqrt() {
            return Err(SabrFxSmileError::DeltaSolverFailed(
                "rounded strike misses the target delta",
            ));
        }
        Ok(x)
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
            Ok(strike_at(self.forward(), x)?)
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
            let k = strike_at(f, x)?;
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

    fn smile_partials(&self, k: T) -> (T, T, [T; 3], T) {
        let f = self.forward();
        let jet = hagan(f, self.expiry, &self.params, Jet1::<T>::constant).vol(Jet1::variable(k));
        let model = hagan(f, self.expiry, &self.params, |v| v);
        let [a, _, r, n] = sabr_quote_sensitivities(&model, k);
        // At fixed x, F enters only through alpha / F^(1-beta).
        let slope_f =
            ql_math::scaled_math::mul_ratio(a * (self.params.beta - 1.), self.params.alpha, f);
        (jet.v, jet.dv * k, [a, r, n], slope_f)
    }

    /// Evaluates $(\sigma, \partial_x\sigma, \partial_\alpha\sigma, \partial_\rho\sigma, \partial_\nu\sigma, (\partial_F\sigma)_x)$
    /// at log-moneyness `x` in `T`, together with the moving-strike multiplier $G_x / (G_x + G_\sigma \sigma_x)$
    /// for either ATM-DNS (`side = None`) or constant-delta (`side = Some(Call | Put)`).
    fn pillar_vol_and_sensis(
        &self,
        x: T,
        side: Option<FxOptionSide>,
    ) -> Result<(T, [T; 3], T), SabrFxSmileError> {
        let (sig, sig_x, grad, d_f) = self.smile_partials(strike_at(self.forward(), x)?);
        let mult = self.sticky_delta_multiplier(x, sig, sig_x, side)?;
        Ok((sig, grad.map(|d| d * mult), d_f * mult))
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
        // Alpha scales as F^(1-beta). Test conditioning in common volatility
        // units and return both Jacobians in the original quote units.
        let scale = T::from_f64(f.val().powf(1. - self.params.beta.val()));
        let mut normalized = dquote_dparam;
        for row in &mut normalized {
            row[0] *= scale;
        }
        let mut dparam_dquote = invert_3x3(normalized)?;
        for v in &mut dparam_dquote[0] {
            *v *= scale;
            if !v.all_lanes_finite() {
                return Err(SabrFxSmileError::SingularJacobian(
                    "unrepresentable inverse SABR Jacobian",
                ));
            }
        }

        let k_25p = strike_at(f, x_25p)?;
        let k_atm = strike_at(f, x_atm)?;
        let k_25c = strike_at(f, x_25c)?;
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
            let (sig, sig_x, dsig_dtheta_fixed_k, dsig_df_fixed_x) = self.smile_partials(strike);
            // At fixed K, dx/dF = -1/F.
            let dsig_df_fixed_k = dsig_df_fixed_x - sig_x / f;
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
            let x = log_ratio(strike, f);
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
) -> Result<[T; 5], SabrFxSmileError> {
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
    let values = model.entries();
    let target = quotes.entries();
    Ok(std::array::from_fn(|i| values[i] - target[i]))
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
    let (atm, d_atm, _) = smile.pillar_vol_and_sensis(x_atm, None)?;
    let mut grad = d_atm.map(|d| (atm - quotes.atm_dns_vol) * d);
    let mut pair = |delta: f64, rr: T, bf: T| -> Result<(), SabrFxSmileError> {
        let xp = smile.try_log_moneyness_from_delta(FxOptionSide::Put, T::from_f64(-delta))?;
        let xc = smile.try_log_moneyness_from_delta(FxOptionSide::Call, T::from_f64(delta))?;
        let (p, dp, _) = smile.pillar_vol_and_sensis(xp, Some(FxOptionSide::Put))?;
        let (c, dc, _) = smile.pillar_vol_and_sensis(xc, Some(FxOptionSide::Call))?;
        let reversal = c - p - rr;
        let fly = (c + p) * 0.5 - atm - bf;
        for i in 0..3 {
            grad[i] += reversal * (dc[i] - dp[i]);
            grad[i] += fly * ((dc[i] + dp[i]) * 0.5 - d_atm[i]);
        }
        Ok(())
    };
    pair(0.25, quotes.rr_25d, quotes.bf_25d)?;
    if let (Some(rr), Some(bf)) = (quotes.rr_10d, quotes.bf_10d) {
        pair(0.10, rr, bf)?;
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
    let check_trial = |th: [f64; 3]| {
        if th[0] <= 1e-8 || th[0] > 1e4 || th[1].abs() >= 0.9999 || th[2] < 0.0 || th[2] > 20.0 {
            Err(SabrFxSmileError::CalibrationFailed("trial out of domain"))
        } else {
            Ok(())
        }
    };
    let eval_d1 = |th: [f64; 3]| -> Result<_, SabrFxSmileError> {
        check_trial(th)?;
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
        Ok((res.map(|v| v.val), res.map(|v| v.d)))
    };

    let mut theta = seed;
    let (mut r, mut j_rows) = eval_d1(theta)?;
    let m = if is_5pt { 5 } else { 3 };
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
                    theta = cand;
                    r = r_new;
                    j_rows = j_new;
                    cost = cost_new;
                    lambda = (lambda * 0.25).max(1e-15);
                    accepted = true;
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
                check_trial(th)?;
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
        if hess.cholesky().is_none() {
            return Err(SabrFxSmileError::CalibrationFailed(
                "5-point SABR loss Hessian is not positive definite",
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

        // In units of the forward, the smile depends on alpha/F^(1-beta)
        // and spot deltas still use the original foreign discount factor.
        let rf0 = r_for.val();
        let t0 = expiry.val();
        let b0 = beta.val();
        let q0 = FxMarketSmileQuotes {
            atm_dns_vol: quotes.atm_dns_vol.val(),
            rr_25d: quotes.rr_25d.val(),
            bf_25d: quotes.bf_25d.val(),
            rr_10d: quotes.rr_10d.map(Real::val),
            bf_10d: quotes.bf_10d.map(Real::val),
        };

        // Hagan asymptotic initial guess + deterministic backup seeds.
        let alpha_init = q0.atm_dns_vol;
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
            spot: 1.,
            r_dom: rf0,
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

        // The fitted Jacobian stays fixed during the implicit lift.
        let mkt_t = CalibrationMarket {
            spot: T::one(),
            r_dom: r_for,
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

        // Polish once in every scalar mode. Further corrections only
        // recover the next order of sensitivities at that same value.
        for pass in 0..T::derivative_order().max(1) {
            let f_val = eval_sys(theta_t)?;
            let mut next = theta_t;
            for i in 0..3 {
                let mut delta_i = T::zero();
                for j in 0..3 {
                    delta_i += f_val[j] * inv_sys[i][j];
                }
                next[i] -= if pass == 0 {
                    delta_i
                } else {
                    delta_i - delta_i.val()
                };
            }
            theta_t = next;
        }

        let scale = if beta.val() == 1. && !beta.has_nonzero_derivative_lanes() {
            T::one()
        } else {
            ((T::one() - beta) * (spot.ln() + (r_dom - r_for) * expiry)).exp()
        };
        let params = SabrFxSmileParams::try_new(theta_t[0] * scale, beta, theta_t[1], theta_t[2])?;
        let smile =
            SabrFxDeltaSmileSection::try_new(spot, r_dom, r_for, expiry, params, delta_convention)?;
        let fitted_quotes = smile.try_implied_market_quotes(is_5pt)?;

        let rss = fitted_quotes
            .entries()
            .iter()
            .zip(quotes.entries())
            .map(|(a, b)| (a.val() - b.val()).powi(2))
            .sum::<f64>();
        let rms_error = (rss / if is_5pt { 5. } else { 3. }).sqrt();
        if !rms_error.is_finite() {
            return Err(SabrFxSmileError::CalibrationFailed(
                "non-finite fitted FX smile error",
            ));
        }
        Ok(SabrFxCalibrationResult {
            smile,
            fitted_quotes,
            rms_error,
            iterations: fit.iterations,
        })
    })
}
