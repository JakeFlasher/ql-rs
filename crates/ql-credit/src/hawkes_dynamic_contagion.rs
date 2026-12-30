//! Self-Exciting Hawkes & Dassios–Zhao Dynamic Contagion Portfolio Credit,
//! Riccati–Fourier Tranche / $k$-th-to-Default, Constituent Thinning,
//! Contagion Wrong-Way CVA, and IFT Calibration Engine.
//!
//! Implements the exact affine point-process credit contagion framework of
//! Errais, Giesecke & Goldberg (2010, *SIAM J. Finan. Math.*) and
//! Dassios & Zhao (2011, *Adv. Appl. Prob.*) with generic `<T: Real>`
//! algorithmic differentiation (`f64`, `Dual`, `Dual2`, `TapeVar`) and
//! `TapeScope::rollback_on_err` hygiene across all fallible entry points.
//!
//! # Dynamics
//! Portfolio defaults $N_t$, cumulative loss $L_t = \sum_{n=1}^{N_t} \ell_n$,
//! exogenous macro shocks $M_t$ (Poisson rate $\rho_{\mathrm{ext}}$), and intensity $\lambda_t$ satisfy
//! $$d\lambda_t = \kappa\bigl(\theta(t) - \lambda_t\bigr)\,dt
//! + \delta_{\mathrm{self}}\,\ell_{N_t}\,dN_t
//! + \delta_{\mathrm{ext}}\,Y_{M_t}\,dM_t,$$
//!
//! with affine joint Laplace–Fourier transform
//! $\mathbb{E}[e^{u L_T + v N_T + w \lambda_T}] = \exp(A(T) + B(T)\lambda_0)$
//! governed by the complex Riccati ODE integrated backward across $\theta(t)$ knots.

mod fourier_cos;
mod mc_cva_and_calibration;

pub use fourier_cos::{
    HawkesCdoTrancheReport, HawkesCdoTrancheSpec, HawkesDiscountCurve, HawkesFourierConfig,
    HawkesInversionMethod, HawkesKthToDefaultReport, HawkesKthToDefaultSpec,
    hawkes_default_count_pmf, hawkes_expected_capped_portfolio_loss,
    hawkes_expected_tranche_losses_batch, price_hawkes_cdo_tranche, price_hawkes_kth_to_default,
};
pub use mc_cva_and_calibration::{
    HawkesCalibrationConfig, HawkesCalibrationQuote, HawkesCalibrationReport,
    HawkesConstituentThinningReport, HawkesConstituentThinningSpec, HawkesContagionWwrCvaReport,
    HawkesContagionWwrCvaSpec, HawkesMcConfig, HawkesMcReport, calibrate_hawkes_contagion_tranches,
    price_hawkes_contagion_wwr_cva, simulate_hawkes_contagion_mc, thin_hawkes_to_constituents,
};

use crate::dated_affine_survival::weighted_exp;
use ql_ad::{Real, TapeScope};
use ql_math::ou_moments::{
    cir_riccati_integrals, decay_moment2, decay_ratio, integrated_decay_square,
    mean_reverting_average,
};
use ql_math::quadrature::gauss_legendre;
use std::f64::consts::FRAC_PI_2;
use thiserror::Error;

// ============================================================================
// 1. Errors and scalar aliases
// ============================================================================

/// Typed errors returned by the Hawkes & Dassios–Zhao dynamic contagion engine.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum HawkesContagionError {
    #[error("invalid Hawkes dynamic contagion input: {0}")]
    InvalidInput(String),
    #[error("Hawkes process violates strict subcriticality: delta_self * E[ell] >= kappa ({0})")]
    SupercriticalProcess(String),
    #[error("Riccati ODE explosion or MGF analyticity strip breach: {0}")]
    ExplosionOrStripBreach(String),
    #[error("calibration failed to converge: {0}")]
    ConvergenceFailure(String),
    #[error("singular or ill-conditioned calibration IFT Jacobian: {0}")]
    SingularCalibrationJacobian(String),
    #[error("Monte Carlo path exceeded maximum event cap ({0})")]
    PathEventCapExceeded(usize),
    #[error("non-finite value or derivative lane produced: {0}")]
    NonFiniteResult(String),
}

pub(crate) type HResult<T> = Result<T, HawkesContagionError>;

pub(crate) use ql_ad::Real as HawkesScalar;
type Jet1<T> = ql_ad::Jet1<T>;

// ============================================================================
// 2. Generic Complex Arithmetic over `<S: HawkesScalar>`
// ============================================================================

/// Complex scalar generic over `<T: Real>` (and internal `Jet1<T>`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HawkesComplex<T = f64> {
    pub re: T,
    pub im: T,
}

impl<T: Real> HawkesComplex<T> {
    #[inline]
    pub fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
    #[inline]
    pub fn from_real(re: T) -> Self {
        Self { re, im: T::zero() }
    }
    #[inline]
    pub fn from_imag(im: T) -> Self {
        Self { re: T::zero(), im }
    }
    #[inline]
    pub fn from_f64(re: f64, im: f64) -> Self {
        Self {
            re: T::from_f64(re),
            im: T::from_f64(im),
        }
    }
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline]
    pub fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    pub fn norm(self) -> T {
        self.norm_sq().sqrt()
    }
}

pub(crate) trait ComplexOps<S: HawkesScalar>: Sized {
    fn c_new(re: S, im: S) -> Self;
    fn c_zero() -> Self;
    fn c_one() -> Self;
    fn c_real(re: S) -> Self;
    fn c_conj(self) -> Self;
    fn c_all_lanes_finite(&self) -> bool;
    fn c_norm_val(self) -> f64;
    fn c_add(self, r: Self) -> Self;
    fn c_sub(self, r: Self) -> Self;
    fn c_mul(self, r: Self) -> Self;
    fn c_scale(self, s: S) -> Self;
    fn c_scale_f64(self, s: f64) -> Self;
    fn c_div(self, r: Self) -> Self;
    fn c_inv(self) -> Self;
    fn c_exp(self) -> Self;
    fn c_expm1(self) -> Self;
    fn c_sqrt_rhp(self) -> Self;
    fn c_ln_rhp(self) -> HResult<Self>;
}

impl<S: HawkesScalar> ComplexOps<S> for HawkesComplex<S> {
    #[inline]
    fn c_new(re: S, im: S) -> Self {
        Self { re, im }
    }
    #[inline]
    fn c_zero() -> Self {
        Self {
            re: S::zero(),
            im: S::zero(),
        }
    }
    #[inline]
    fn c_one() -> Self {
        Self {
            re: S::one(),
            im: S::zero(),
        }
    }
    #[inline]
    fn c_real(re: S) -> Self {
        Self { re, im: S::zero() }
    }
    #[inline]
    fn c_conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline]
    fn c_all_lanes_finite(&self) -> bool {
        self.re.all_lanes_finite() && self.im.all_lanes_finite()
    }
    #[inline]
    fn c_norm_val(self) -> f64 {
        self.re.val().hypot(self.im.val())
    }
    #[inline]
    fn c_add(self, r: Self) -> Self {
        Self {
            re: self.re + r.re,
            im: self.im + r.im,
        }
    }
    #[inline]
    fn c_sub(self, r: Self) -> Self {
        Self {
            re: self.re - r.re,
            im: self.im - r.im,
        }
    }
    #[inline]
    fn c_mul(self, r: Self) -> Self {
        Self {
            re: self.re * r.re - self.im * r.im,
            im: self.re * r.im + self.im * r.re,
        }
    }
    #[inline]
    fn c_scale(self, s: S) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
    #[inline]
    fn c_scale_f64(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
    #[inline]
    fn c_div(self, r: Self) -> Self {
        if r.re.val().abs() >= r.im.val().abs() {
            let q = r.im / r.re;
            let d = r.re + r.im * q;
            Self {
                re: (self.re + self.im * q) / d,
                im: (self.im - self.re * q) / d,
            }
        } else {
            let q = r.re / r.im;
            let d = r.im + r.re * q;
            Self {
                re: (self.re * q + self.im) / d,
                im: (self.im * q - self.re) / d,
            }
        }
    }
    #[inline]
    fn c_inv(self) -> Self {
        Self::c_one().c_div(self)
    }
    #[inline]
    fn c_exp(self) -> Self {
        let er = self.re.exp();
        Self {
            re: er * self.im.cos(),
            im: er * self.im.sin(),
        }
    }
    #[inline]
    fn c_expm1(self) -> Self {
        if self.re.val() <= -1.0 {
            let er = self.re.exp();
            return Self {
                re: er * self.im.cos() - S::one(),
                im: er * self.im.sin(),
            };
        }
        let sin_h = (self.im * 0.5).sin();
        Self {
            re: self.re.exp_m1() * self.im.cos() - sin_h * sin_h * 2.0,
            im: self.re.exp() * self.im.sin(),
        }
    }
    /// Principal square root with non-negative real part (right half-plane),
    /// using passive power-of-two rescaling to avoid overflow/underflow.
    #[inline]
    fn c_sqrt_rhp(self) -> Self {
        let (xv, yv) = (self.re.val(), self.im.val());
        if !xv.is_finite() || !yv.is_finite() {
            let nan = S::from_f64(f64::NAN);
            return Self { re: nan, im: nan };
        }
        if xv == 0.0 && yv == 0.0 {
            return Self::c_zero();
        }
        let m = xv.abs().max(yv.abs());
        let (s_in, s_out) = if m > 1e150 {
            (2.0_f64.powi(-600), 2.0_f64.powi(300))
        } else if m < 1e-150 {
            (2.0_f64.powi(600), 2.0_f64.powi(-300))
        } else {
            (1.0, 1.0)
        };
        let (xr, yr) = (self.re * s_in, self.im * s_in);
        let norm = (xr * xr + yr * yr).sqrt();
        if xv >= 0.0 {
            let u = ((norm + xr) * 0.5).sqrt();
            let v = yr / (u * 2.0);
            Self {
                re: u * s_out,
                im: v * s_out,
            }
        } else {
            let v_abs = ((norm - xr) * 0.5).sqrt();
            let v = if yv >= 0.0 { v_abs } else { -v_abs };
            let u = yr / (v * 2.0);
            Self {
                re: u * s_out,
                im: v * s_out,
            }
        }
    }
    /// Principal complex logarithm valid strictly in the open right half-plane $\operatorname{Re}(z) > 0$.
    #[inline]
    fn c_ln_rhp(self) -> HResult<Self> {
        let (xv, yv) = (self.re.val(), self.im.val());
        if !xv.is_finite() || !yv.is_finite() || xv <= 0.0 {
            return Err(HawkesContagionError::ExplosionOrStripBreach(format!(
                "principal complex log requires Re(z) > 0, got ({xv:.3e}, {yv:.3e})"
            )));
        }
        let m = xv.abs().max(yv.abs()).max(f64::MIN_POSITIVE);
        let (xs, ys) = (self.re / m, self.im / m);
        let re = (xs * xs + ys * ys).ln() * 0.5 + m.ln();
        let im = if xv >= yv.abs() {
            (self.im / self.re).atan()
        } else if yv > 0.0 {
            S::from_f64(FRAC_PI_2) - (self.re / self.im).atan()
        } else {
            S::from_f64(-FRAC_PI_2) - (self.re / self.im).atan()
        };
        Ok(Self { re, im })
    }
}

// ============================================================================
// 3. Distributions, Piecewise Baseline, Model Params & Exact Analytical Moments
// ============================================================================

/// Positive jump-size distribution for default severities $\ell_n$ or exogenous shocks $Y_m$.
#[derive(Clone, Debug, PartialEq)]
pub enum HawkesJumpDistribution<T = f64> {
    /// Deterministic positive jump size $\ell > 0$.
    Fixed { loss: T },
    /// Finite discrete atoms (`losses > 0`) with probabilities summing to 1.
    DiscreteTable {
        losses: Vec<T>,
        probabilities: Vec<T>,
    },
    /// Exponential distribution with mean $\mu > 0$, MGF $(1 - \mu z)^{-1}$ on $\operatorname{Re}(z) < 1/\mu$.
    Exponential { mean: T },
    /// Gamma distribution with shape $k > 0$, scale $\beta > 0$, MGF $(1 - \beta z)^{-k}$ on $\operatorname{Re}(z) < 1/\beta$.
    Gamma { shape: T, scale: T },
}

impl<T: Copy> HawkesJumpDistribution<T> {
    fn map<U>(&self, f: impl Fn(T) -> U) -> HawkesJumpDistribution<U> {
        match self {
            Self::Fixed { loss } => HawkesJumpDistribution::Fixed { loss: f(*loss) },
            Self::DiscreteTable {
                losses,
                probabilities,
            } => HawkesJumpDistribution::DiscreteTable {
                losses: losses.iter().copied().map(&f).collect(),
                probabilities: probabilities.iter().copied().map(&f).collect(),
            },
            Self::Exponential { mean } => HawkesJumpDistribution::Exponential { mean: f(*mean) },
            Self::Gamma { shape, scale } => HawkesJumpDistribution::Gamma {
                shape: f(*shape),
                scale: f(*scale),
            },
        }
    }
}

trait JumpDistOps<S: HawkesScalar> {
    fn is_active(&self) -> bool;
    fn validate(&self, label: &str) -> HResult<()>;
    fn primal_mean(&self) -> f64;
    fn raw_moments(&self) -> (S, S);
    fn mgf(&self, z: HawkesComplex<S>) -> HResult<HawkesComplex<S>>;
    fn mgf_and_deriv(&self, z: HawkesComplex<S>) -> HResult<(HawkesComplex<S>, HawkesComplex<S>)>;
    fn real_mgf_and_deriv(&self, x: S) -> HResult<(S, S)>;
}

impl<S: HawkesScalar> JumpDistOps<S> for HawkesJumpDistribution<S> {
    fn is_active(&self) -> bool {
        match self {
            Self::Fixed { loss } | Self::Exponential { mean: loss } => {
                loss.has_nonzero_derivative_lanes()
            }
            Self::Gamma { shape, scale } => {
                shape.has_nonzero_derivative_lanes() || scale.has_nonzero_derivative_lanes()
            }
            Self::DiscreteTable {
                losses,
                probabilities,
            } => losses
                .iter()
                .chain(probabilities)
                .any(S::has_nonzero_derivative_lanes),
        }
    }

    fn validate(&self, label: &str) -> HResult<()> {
        match self {
            Self::Fixed { loss } => {
                if !loss.all_lanes_finite() || loss.val() <= 0.0 {
                    return Err(HawkesContagionError::InvalidInput(format!(
                        "{label}: fixed loss must be > 0"
                    )));
                }
            }
            Self::DiscreteTable {
                losses,
                probabilities,
            } => {
                if losses.is_empty() || losses.len() != probabilities.len() {
                    return Err(HawkesContagionError::InvalidInput(format!(
                        "{label}: empty or mismatched discrete table"
                    )));
                }
                let mut sum = 0.0;
                for (&l, &p) in losses.iter().zip(probabilities.iter()) {
                    if !l.all_lanes_finite()
                        || !p.all_lanes_finite()
                        || l.val() <= 0.0
                        || p.val() < 0.0
                    {
                        return Err(HawkesContagionError::InvalidInput(format!(
                            "{label}: invalid discrete atom or probability"
                        )));
                    }
                    sum += p.val();
                }
                if (sum - 1.0).abs() > 1e-10 {
                    return Err(HawkesContagionError::InvalidInput(format!(
                        "{label}: probabilities sum to {sum:.12}, expected 1"
                    )));
                }
            }
            Self::Exponential { mean } => {
                if !mean.all_lanes_finite() || mean.val() <= 0.0 {
                    return Err(HawkesContagionError::InvalidInput(format!(
                        "{label}: exponential mean must be > 0"
                    )));
                }
            }
            Self::Gamma { shape, scale } => {
                if !shape.all_lanes_finite()
                    || !scale.all_lanes_finite()
                    || shape.val() <= 0.0
                    || scale.val() <= 0.0
                {
                    return Err(HawkesContagionError::InvalidInput(format!(
                        "{label}: gamma shape/scale must be > 0"
                    )));
                }
            }
        }
        Ok(())
    }

    fn primal_mean(&self) -> f64 {
        match self {
            Self::Fixed { loss } => loss.val(),
            Self::DiscreteTable {
                losses,
                probabilities,
            } => losses
                .iter()
                .zip(probabilities.iter())
                .map(|(l, p)| l.val() * p.val())
                .sum(),
            Self::Exponential { mean } => mean.val(),
            Self::Gamma { shape, scale } => shape.val() * scale.val(),
        }
    }

    fn raw_moments(&self) -> (S, S) {
        match self {
            Self::Fixed { loss } => (*loss, *loss * *loss),
            Self::DiscreteTable {
                losses,
                probabilities,
            } => {
                let (mut m1, mut m2) = (S::zero(), S::zero());
                for (&l, &p) in losses.iter().zip(probabilities.iter()) {
                    let pl = p * l;
                    m1 += pl;
                    m2 += pl * l;
                }
                (m1, m2)
            }
            Self::Exponential { mean } => (*mean, *mean * *mean * 2.0),
            Self::Gamma { shape, scale } => {
                (*shape * *scale, *shape * (*shape + 1.0) * *scale * *scale)
            }
        }
    }

    fn mgf(&self, z: HawkesComplex<S>) -> HResult<HawkesComplex<S>> {
        if !z.c_all_lanes_finite() {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "non-finite MGF argument".into(),
            ));
        }
        match self {
            Self::Fixed { loss } => {
                let arg = z.c_scale(*loss);
                if arg.re.val() > 650.0 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "fixed MGF overflow".into(),
                    ));
                }
                Ok(arg.c_exp())
            }
            Self::DiscreteTable {
                losses,
                probabilities,
            } => {
                let mut acc = HawkesComplex::c_zero();
                for (&l, &p) in losses.iter().zip(probabilities.iter()) {
                    let arg = z.c_scale(l);
                    if arg.re.val() > 650.0 {
                        return Err(HawkesContagionError::ExplosionOrStripBreach(
                            "discrete MGF overflow".into(),
                        ));
                    }
                    acc = acc.c_add(arg.c_exp().c_scale(p));
                }
                Ok(acc)
            }
            Self::Exponential { mean } => {
                let den = HawkesComplex::c_one().c_sub(z.c_scale(*mean));
                if den.re.val() <= 1e-12 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "exponential MGF strip breach".into(),
                    ));
                }
                Ok(den.c_inv())
            }
            Self::Gamma { shape, scale } => {
                let den = HawkesComplex::c_one().c_sub(z.c_scale(*scale));
                if den.re.val() <= 1e-12 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "gamma MGF strip breach".into(),
                    ));
                }
                let expo = den.c_ln_rhp()?.c_scale(-*shape);
                if expo.re.val() > 650.0 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "gamma MGF overflow".into(),
                    ));
                }
                Ok(expo.c_exp())
            }
        }
    }

    fn mgf_and_deriv(&self, z: HawkesComplex<S>) -> HResult<(HawkesComplex<S>, HawkesComplex<S>)> {
        if !z.c_all_lanes_finite() {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "non-finite MGF argument".into(),
            ));
        }
        match self {
            Self::Fixed { loss } => {
                let arg = z.c_scale(*loss);
                if arg.re.val() > 650.0 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "fixed MGF overflow".into(),
                    ));
                }
                let m = arg.c_exp();
                Ok((m, m.c_scale(*loss)))
            }
            Self::DiscreteTable {
                losses,
                probabilities,
            } => {
                let (mut m, mut dm) = (HawkesComplex::c_zero(), HawkesComplex::c_zero());
                for (&l, &p) in losses.iter().zip(probabilities.iter()) {
                    let arg = z.c_scale(l);
                    if arg.re.val() > 650.0 {
                        return Err(HawkesContagionError::ExplosionOrStripBreach(
                            "discrete MGF overflow".into(),
                        ));
                    }
                    let pe = arg.c_exp().c_scale(p);
                    m = m.c_add(pe);
                    dm = dm.c_add(pe.c_scale(l));
                }
                Ok((m, dm))
            }
            Self::Exponential { mean } => {
                let den = HawkesComplex::c_one().c_sub(z.c_scale(*mean));
                if den.re.val() <= 1e-12 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "exponential MGF strip breach".into(),
                    ));
                }
                let inv = den.c_inv();
                Ok((inv, inv.c_mul(inv).c_scale(*mean)))
            }
            Self::Gamma { shape, scale } => {
                let den = HawkesComplex::c_one().c_sub(z.c_scale(*scale));
                if den.re.val() <= 1e-12 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "gamma MGF strip breach".into(),
                    ));
                }
                let expo = den.c_ln_rhp()?.c_scale(-*shape);
                if expo.re.val() > 650.0 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "gamma MGF overflow".into(),
                    ));
                }
                let m = expo.c_exp();
                Ok((m, m.c_div(den).c_scale(*shape * *scale)))
            }
        }
    }

    fn real_mgf_and_deriv(&self, x: S) -> HResult<(S, S)> {
        if !x.all_lanes_finite() {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "non-finite real MGF arg".into(),
            ));
        }
        match self {
            Self::Fixed { loss } => {
                let arg = x * *loss;
                if arg.val() > 650.0 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "fixed real MGF overflow".into(),
                    ));
                }
                let e = arg.exp();
                Ok((e, *loss * e))
            }
            Self::DiscreteTable {
                losses,
                probabilities,
            } => {
                let (mut m0, mut m1) = (S::zero(), S::zero());
                for (&l, &p) in losses.iter().zip(probabilities.iter()) {
                    let arg = x * l;
                    if arg.val() > 650.0 {
                        return Err(HawkesContagionError::ExplosionOrStripBreach(
                            "discrete real MGF overflow".into(),
                        ));
                    }
                    let pe = p * arg.exp();
                    m0 += pe;
                    m1 += pe * l;
                }
                Ok((m0, m1))
            }
            Self::Exponential { mean } => {
                let den = S::one() - *mean * x;
                if den.val() <= 1e-12 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "exponential real MGF strip breach".into(),
                    ));
                }
                let inv = S::one() / den;
                Ok((inv, *mean * inv * inv))
            }
            Self::Gamma { shape, scale } => {
                let den = S::one() - *scale * x;
                if den.val() <= 1e-12 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "gamma real MGF strip breach".into(),
                    ));
                }
                let expo = -*shape * den.ln();
                if expo.val() > 650.0 {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "gamma real MGF overflow".into(),
                    ));
                }
                let v = expo.exp();
                Ok((v, v * (*shape * *scale) / den))
            }
        }
    }
}

/// Piecewise-constant baseline intensity $\theta(t) \ge 0$ (`knot_times` empty for flat $\theta$
/// with a single level in `levels`).
/// For `knot_times = [t_1, ..., t_K]` and `levels = [theta_0, ..., theta_{K-1}]`:
/// $\theta(t) = \theta_0$ on $[0, t_1)$, $\theta_i$ on $[t_i, t_{i+1})$, and flat $\theta_{K-1}$ for $t \ge t_{K-1}$.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseBaselineIntensity<T = f64> {
    pub knot_times: Vec<f64>,
    pub levels: Vec<T>,
}

impl<T: Copy> PiecewiseBaselineIntensity<T> {
    pub fn constant(level: T) -> Self {
        Self {
            knot_times: Vec::new(),
            levels: vec![level],
        }
    }
    pub fn piecewise(knot_times: Vec<f64>, levels: Vec<T>) -> Self {
        Self { knot_times, levels }
    }
    fn map<U>(&self, f: impl Fn(T) -> U) -> PiecewiseBaselineIntensity<U> {
        PiecewiseBaselineIntensity {
            knot_times: self.knot_times.clone(),
            levels: self.levels.iter().copied().map(f).collect(),
        }
    }
}

trait BaselineOps<S: HawkesScalar> {
    fn validate(&self) -> HResult<()>;
    fn is_flat(&self) -> bool;
    fn segments_up_to(&self, horizon: f64) -> Vec<(f64, f64, S)>;
}

impl<S: HawkesScalar> BaselineOps<S> for PiecewiseBaselineIntensity<S> {
    fn validate(&self) -> HResult<()> {
        let shape_ok = if self.knot_times.is_empty() {
            self.levels.len() == 1
        } else {
            self.knot_times.len() == self.levels.len()
        };
        if !shape_ok
            || self.knot_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || self.knot_times.windows(2).any(|w| w[1] <= w[0])
            || self
                .levels
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
        {
            return Err(HawkesContagionError::InvalidInput(
                "invalid piecewise baseline theta(t) schedule".into(),
            ));
        }
        Ok(())
    }

    fn is_flat(&self) -> bool {
        self.knot_times.is_empty() || self.levels.len() <= 1
    }

    fn segments_up_to(&self, horizon: f64) -> Vec<(f64, f64, S)> {
        if horizon <= 0.0 {
            return Vec::new();
        }
        if self.is_flat() {
            return vec![(0.0, horizon, self.levels[0])];
        }
        let mut segs = Vec::with_capacity(self.levels.len());
        let mut left = 0.0;
        for (i, &knot) in self.knot_times.iter().enumerate() {
            if left >= horizon {
                break;
            }
            let right = knot.min(horizon);
            if right > left {
                segs.push((left, right, self.levels[i]));
                left = right;
            }
        }
        if left < horizon {
            segs.push((left, horizon, *self.levels.last().unwrap()));
        }
        segs
    }
}

/// Parameters of the Errais–Giesecke–Goldberg (2010) / Dassios–Zhao (2011)
/// Dynamic Contagion Affine Point Process.
#[derive(Clone, Debug, PartialEq)]
pub struct HawkesContagionParams<T = f64> {
    /// Initial default intensity $\lambda_0 \ge 0$.
    pub initial_intensity: T,
    /// Exponential mean-reversion rate $\kappa > 0$.
    pub mean_reversion: T,
    /// Piecewise-constant (or flat) baseline intensity $\theta(t) \ge 0$.
    pub baseline: PiecewiseBaselineIntensity<T>,
    /// Self-exciting intensity jump multiplier $\delta_{\mathrm{self}} \ge 0$.
    pub self_excitation: T,
    /// Portfolio default loss severity distribution $\ell_n > 0$.
    pub loss_distribution: HawkesJumpDistribution<T>,
    /// Exogenous macro contagion Poisson arrival rate $\rho_{\mathrm{ext}} \ge 0$.
    pub ext_arrival_rate: T,
    /// Exogenous shock intensity impact multiplier $\delta_{\mathrm{ext}} \ge 0$.
    pub ext_excitation: T,
    /// Exogenous macro shock size distribution $Y_m > 0$.
    pub ext_shock_distribution: HawkesJumpDistribution<T>,
}

impl<T: Copy> HawkesContagionParams<T> {
    fn map<U>(&self, f: impl Fn(T) -> U) -> HawkesContagionParams<U> {
        HawkesContagionParams {
            initial_intensity: f(self.initial_intensity),
            mean_reversion: f(self.mean_reversion),
            baseline: self.baseline.map(&f),
            self_excitation: f(self.self_excitation),
            loss_distribution: self.loss_distribution.map(&f),
            ext_arrival_rate: f(self.ext_arrival_rate),
            ext_excitation: f(self.ext_excitation),
            ext_shock_distribution: self.ext_shock_distribution.map(&f),
        }
    }
}

impl<T: Real> HawkesContagionParams<T> {
    /// Construct a pure self-exciting Hawkes process (no exogenous shocks, flat baseline).
    pub fn self_exciting_flat(
        initial_intensity: T,
        mean_reversion: T,
        baseline_theta: T,
        self_excitation: T,
        loss_distribution: HawkesJumpDistribution<T>,
    ) -> Self {
        Self {
            initial_intensity,
            mean_reversion,
            baseline: PiecewiseBaselineIntensity::constant(baseline_theta),
            self_excitation,
            loss_distribution,
            ext_arrival_rate: T::zero(),
            ext_excitation: T::zero(),
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: T::one() },
        }
    }

    /// Validate positivity, finiteness, and strict subcriticality ($\delta_{\mathrm{self}} \mathbb{E}[\ell] < \kappa$).
    pub fn validate(&self) -> HResult<()> {
        self.validate_inner(true)
    }

    /// Validate positivity and finiteness without enforcing stationary subcriticality.
    pub fn validate_basic(&self) -> HResult<()> {
        self.validate_inner(false)
    }

    /// Branching ratio $\eta = \delta_{\mathrm{self}} \mathbb{E}[\ell] / \kappa$.
    pub fn branching_ratio(&self) -> T {
        let (mu_l, _) = self.loss_distribution.raw_moments();
        self.self_excitation * mu_l / self.mean_reversion
    }

    /// Net mean-reversion rate $\hat{\kappa} = \kappa - \delta_{\mathrm{self}} \mathbb{E}[\ell]$.
    pub fn net_mean_reversion(&self) -> T {
        let (mu_l, _) = self.loss_distribution.raw_moments();
        self.mean_reversion - self.self_excitation * mu_l
    }
}

trait ParamsOps<S: HawkesScalar> {
    fn has_external_shocks(&self) -> bool;
    fn deterministic_intensity(&self) -> bool;
    fn needs_replay(&self, arguments: &[S]) -> bool;
    fn validate_inner(&self, enforce_subcritical: bool) -> HResult<()>;
    fn primal(&self) -> HawkesContagionParams<f64>;
}

impl<S: HawkesScalar> ParamsOps<S> for HawkesContagionParams<S> {
    fn has_external_shocks(&self) -> bool {
        // Even at the double-zero boundary the mixed arrival/impact risk survives.
        self.ext_arrival_rate.val() > 0.
            || self.ext_excitation.val() > 0.
            || (self.ext_arrival_rate.has_nonzero_derivative_lanes()
                && self.ext_excitation.has_nonzero_derivative_lanes())
    }

    fn deterministic_intensity(&self) -> bool {
        let fixed_zero = |x: S| x.val() == 0. && !x.has_nonzero_derivative_lanes();
        fixed_zero(self.self_excitation)
            && (fixed_zero(self.ext_arrival_rate) || fixed_zero(self.ext_excitation))
    }

    fn needs_replay(&self, arguments: &[S]) -> bool {
        arguments
            .iter()
            .chain(&[
                self.mean_reversion,
                self.self_excitation,
                self.ext_arrival_rate,
                self.ext_excitation,
            ])
            .chain(&self.baseline.levels)
            .any(S::has_nonzero_derivative_lanes)
            || self.loss_distribution.is_active()
            || self.ext_shock_distribution.is_active()
    }

    fn validate_inner(&self, enforce_subcritical: bool) -> HResult<()> {
        if !self.initial_intensity.all_lanes_finite()
            || self.initial_intensity.val() < 0.0
            || !self.mean_reversion.all_lanes_finite()
            || self.mean_reversion.val() <= 0.0
            || !self.self_excitation.all_lanes_finite()
            || self.self_excitation.val() < 0.0
            || !self.ext_arrival_rate.all_lanes_finite()
            || self.ext_arrival_rate.val() < 0.0
            || !self.ext_excitation.all_lanes_finite()
            || self.ext_excitation.val() < 0.0
        {
            return Err(HawkesContagionError::InvalidInput(
                "lambda_0, delta_self, rho_ext, delta_ext must be >= 0 and kappa > 0 (all finite)"
                    .into(),
            ));
        }
        self.baseline.validate()?;
        self.loss_distribution.validate("loss_distribution")?;
        if self.has_external_shocks() {
            self.ext_shock_distribution
                .validate("ext_shock_distribution")?;
        }
        if enforce_subcritical {
            let mu_l = self.loss_distribution.primal_mean();
            let feedback = self.self_excitation.val() * mu_l;
            if feedback >= self.mean_reversion.val() {
                return Err(HawkesContagionError::SupercriticalProcess(format!(
                    "delta_self*E[ell]={feedback:.6} >= kappa={:.6}",
                    self.mean_reversion.val()
                )));
            }
        }
        Ok(())
    }

    fn primal(&self) -> HawkesContagionParams<f64> {
        self.map(|x| x.val())
    }
}

/// Exact analytical first and second moments of $(\lambda_T, N_T, L_T)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HawkesAnalyticalMoments<T: Real = f64> {
    pub horizon: f64,
    pub branching_ratio: T,
    pub net_mean_reversion: T,
    pub expected_intensity: T,
    pub expected_default_count: T,
    pub expected_cumulative_loss: T,
    pub variance_intensity: T,
    pub variance_default_count: T,
    pub variance_cumulative_loss: T,
    pub cov_count_intensity: T,
    pub cov_loss_intensity: T,
}

/// Exact analytical first & second moments over piecewise-constant $\theta(t)$, returning
/// `[E[lambda], E[N], E[L], Var(lambda), Var(N), Var(L), Cov(N,lambda), Cov(L,lambda)]`.
fn compute_moments_inner<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    horizon: f64,
    enforce_subcritical: bool,
) -> HResult<[S; 8]> {
    p.validate_inner(enforce_subcritical)?;
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(HawkesContagionError::InvalidInput(
            "horizon must be finite and >= 0".into(),
        ));
    }
    let (mu_l, m2_l) = p.loss_distribution.raw_moments();
    if p.deterministic_intensity() {
        let (intensity, count) = baseline_moments(p, horizon);
        let zero = S::zero();
        return Ok([
            intensity,
            count,
            mu_l * count,
            zero,
            count,
            m2_l * count,
            zero,
            zero,
        ]);
    }
    let (mu_y, m2_y) = if p.has_external_shocks() {
        p.ext_shock_distribution.raw_moments()
    } else {
        (S::zero(), S::zero())
    };
    let kappa = p.mean_reversion;
    let alpha = p.self_excitation;
    let beta = p.ext_excitation;
    let rho = p.ext_arrival_rate;
    let speed = kappa - alpha * mu_l;
    let mut intensity = p.initial_intensity;
    let [mut count, mut v_i, mut v_n, mut v_l, mut c_n, mut c_l] = [S::zero(); 6];

    for (t_a, t_b, theta) in p.baseline.segments_up_to(horizon) {
        let dt = t_b - t_a;
        let x = speed * dt;
        let decay = (-x).exp();
        let initial_end = if x.val() > 700. {
            weighted_exp(-x, intensity)
        } else {
            intensity * decay
        };
        // A shock with duration u left contributes e^(-a u) to final intensity
        // and B(u)=(1-e^(-a u))/a to its compensator. Integrate both and
        // their products against the mean arrival rate. b = B(u)/unit.
        let (unit, b, drift, n, ne, ne2, nb, neb, nb2, ext_b2) = if x.val().abs() < 0.25 {
            let unit = S::from_f64(dt);
            let b = decay_ratio(x);
            let drift = kappa * dt * theta + beta * dt * rho * mu_y;
            let initial = intensity * dt;
            let forcing = drift * dt;
            let d2 = decay_moment2(x);
            let [g1, ig1, _, _, g11, ig11] = cir_riccati_integrals(x);
            (
                unit,
                b,
                drift,
                initial * b + forcing * d2,
                initial * decay + forcing * g1,
                initial * b * decay + forcing * b * b * 0.5,
                initial * g1 + forcing * ig1,
                initial * decay * d2 + forcing * g11 * 0.5,
                initial * g11 + forcing * ig11,
                integrated_decay_square(x),
            )
        } else {
            let unit = S::one() / speed;
            let b = -(-x).exp_m1();
            let drift = kappa * unit * theta + beta * unit * rho * mu_y;
            let avg = b / x;
            let n = intensity * unit * b + drift * (S::one() - avg) * dt;
            let x_decay = if x.val().is_infinite() {
                S::zero()
            } else {
                x * decay
            };
            let ne = initial_end * dt + drift * unit * (b - x_decay);
            let ne2 = b * (initial_end + drift * b * 0.5) * unit;
            let ext_b2 = S::one() - avg * (S::from_f64(1.5) - decay * 0.5);
            (
                unit,
                b,
                drift,
                n,
                ne,
                ne2,
                n - ne,
                ne - ne2,
                n - ne * 2. + ne2,
                ext_b2,
            )
        };
        let duration = unit * b;
        let scaled_self = alpha * unit;
        let scaled_ext = beta * unit;
        let macro_count = rho * dt;
        let cross = v_i * duration;
        let var_comp = cross * duration
            + scaled_self * (scaled_self * m2_l * nb2)
            + scaled_ext * (scaled_ext * m2_y * macro_count * ext_b2);
        let cov_comp = cross * decay
            + alpha * (scaled_self * m2_l * neb)
            + beta * (scaled_ext * m2_y * (rho * unit) * b * b * 0.5);
        let base = n + scaled_self * mu_l * nb * 2.;
        count += n;
        v_n += base + c_n * duration * 2. + var_comp;
        v_l += base * m2_l + mu_l * (c_l * duration * 2. + mu_l * var_comp);
        c_n = c_n * decay + cov_comp + alpha * mu_l * ne;
        c_l = c_l * decay + mu_l * cov_comp + alpha * m2_l * ne;
        let mean_decay2 = b * (S::one() + decay) * 0.5;
        v_i = v_i * decay * decay
            + alpha * (alpha * m2_l * ne2)
            + beta * (beta * (rho * unit) * mean_decay2 * m2_y);
        intensity = initial_end + drift * b;
    }
    Ok([intensity, count, mu_l * count, v_i, v_n, v_l, c_n, c_l])
}

/// Compute exact analytical first and second moments of $(\lambda_T, N_T, L_T)$.
pub fn hawkes_analytical_moments<T: Real>(
    params: &HawkesContagionParams<T>,
    horizon: f64,
) -> HResult<HawkesAnalyticalMoments<T>> {
    TapeScope::rollback_on_err(|| {
        let v = compute_moments_inner(params, horizon, true)?;
        let out = HawkesAnalyticalMoments {
            horizon,
            branching_ratio: params.branching_ratio(),
            net_mean_reversion: params.net_mean_reversion(),
            expected_intensity: v[0],
            expected_default_count: v[1],
            expected_cumulative_loss: v[2],
            variance_intensity: v[3],
            variance_default_count: v[4],
            variance_cumulative_loss: v[5],
            cov_count_intensity: v[6],
            cov_loss_intensity: v[7],
        };
        if v.iter()
            .chain(&[out.branching_ratio, out.net_mean_reversion])
            .any(|x| !x.all_lanes_finite())
        {
            return Err(HawkesContagionError::NonFiniteResult(
                "non-finite analytical moments".into(),
            ));
        }
        Ok(out)
    })
}

// ============================================================================
// 4. Unified Adaptive Cash–Karp RK45 Complex Affine Riccati ODE Solver
// ============================================================================

/// Numerical controls for the complex affine Riccati ODE solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HawkesRiccatiConfig {
    pub rtol: f64,
    pub atol: f64,
    pub min_steps_per_panel: usize,
    pub max_steps_per_panel: usize,
    /// When `true` (default), enforces strict subcriticality before integration.
    /// When `false`, allows finite-horizon integration guarded by strip/explosion checks.
    pub enforce_subcritical: bool,
}

impl HawkesRiccatiConfig {
    fn validate(self) -> HResult<()> {
        if !self.rtol.is_finite()
            || self.rtol < 0.
            || !self.atol.is_finite()
            || self.atol < 0.
            || self.atol == 0. && self.rtol == 0.
            || self.min_steps_per_panel > isize::MAX as usize / size_of::<f64>()
        {
            return Err(HawkesContagionError::InvalidInput(
                "invalid Riccati tolerances or step count".into(),
            ));
        }
        Ok(())
    }
}

impl Default for HawkesRiccatiConfig {
    fn default() -> Self {
        Self {
            rtol: 1e-11,
            atol: 1e-12,
            min_steps_per_panel: 4,
            max_steps_per_panel: 8_192,
            enforce_subcritical: true,
        }
    }
}

/// Result of the exact joint Laplace–Fourier transform
/// $\mathbb{E}[e^{u L_T + v N_T + w \lambda_T}] = \exp(A(T) + B(T)\lambda_0)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HawkesLaplaceTransformResult<T: Real = f64> {
    pub a: HawkesComplex<T>,
    pub b: HawkesComplex<T>,
    pub log_transform: HawkesComplex<T>,
    pub transform: HawkesComplex<T>,
}

const CK_A21: f64 = 1.0 / 5.0;
const CK_A31: f64 = 3.0 / 40.0;
const CK_A32: f64 = 9.0 / 40.0;
const CK_A41: f64 = 3.0 / 10.0;
const CK_A42: f64 = -9.0 / 10.0;
const CK_A43: f64 = 6.0 / 5.0;
const CK_A51: f64 = -11.0 / 54.0;
const CK_A52: f64 = 5.0 / 2.0;
const CK_A53: f64 = -70.0 / 27.0;
const CK_A54: f64 = 35.0 / 27.0;
const CK_A61: f64 = 1631.0 / 55296.0;
const CK_A62: f64 = 175.0 / 512.0;
const CK_A63: f64 = 575.0 / 13824.0;
const CK_A64: f64 = 44275.0 / 110592.0;
const CK_A65: f64 = 253.0 / 4096.0;
const CK_B1: f64 = 37.0 / 378.0;
const CK_B3: f64 = 250.0 / 621.0;
const CK_B4: f64 = 125.0 / 594.0;
const CK_B6: f64 = 512.0 / 1771.0;
const CK_E1: f64 = CK_B1 - 2825.0 / 27648.0;
const CK_E3: f64 = CK_B3 - 18575.0 / 48384.0;
const CK_E4: f64 = CK_B4 - 13525.0 / 55296.0;
const CK_E5: f64 = -277.0 / 14336.0;
const CK_E6: f64 = CK_B6 - 0.25;
const STATE_BLOWUP_LIMIT: f64 = 1e8;

#[inline]
fn lincomb<S: HawkesScalar, const K: usize, const N: usize>(
    base: [S; K],
    terms: &[(&[S; N], f64)],
) -> [S; K] {
    let mut r = base;
    for &(k, c) in terms {
        for i in 0..K {
            r[i] += k[i] * c;
        }
    }
    r
}

// The adaptive estimator needs k3..k6. Frozen-mesh replay and the timed
// perturbation equation use only the very same fifth-order state.
#[inline]
fn cash_karp_step<S: HawkesScalar, const N: usize, const K: usize>(
    y: [S; N],
    k1: [S; N],
    h: f64,
    mut rhs: impl FnMut(f64, [S; K]) -> HResult<[S; N]>,
) -> HResult<[[S; N]; 5]> {
    // Only the leading K components feed the RHS. Advance all N, including
    // the accumulated integrals, in the final update and error estimate.
    let stage = std::array::from_fn(|i| y[i]);
    let k2 = rhs(0.2, lincomb(stage, &[(&k1, h * CK_A21)]))?;
    let k3 = rhs(0.3, lincomb(stage, &[(&k1, h * CK_A31), (&k2, h * CK_A32)]))?;
    let k4 = rhs(
        0.6,
        lincomb(
            stage,
            &[(&k1, h * CK_A41), (&k2, h * CK_A42), (&k3, h * CK_A43)],
        ),
    )?;
    let k5 = rhs(
        1.0,
        lincomb(
            stage,
            &[
                (&k1, h * CK_A51),
                (&k2, h * CK_A52),
                (&k3, h * CK_A53),
                (&k4, h * CK_A54),
            ],
        ),
    )?;
    let k6 = rhs(
        0.875,
        lincomb(
            stage,
            &[
                (&k1, h * CK_A61),
                (&k2, h * CK_A62),
                (&k3, h * CK_A63),
                (&k4, h * CK_A64),
                (&k5, h * CK_A65),
            ],
        ),
    )?;
    let yn = lincomb(
        y,
        &[
            (&k1, h * CK_B1),
            (&k3, h * CK_B3),
            (&k4, h * CK_B4),
            (&k6, h * CK_B6),
        ],
    );
    Ok([yn, k3, k4, k5, k6])
}

/// Accepted primal RK45 step mesh plus optional exact equilibrium tail length.
struct PanelMesh {
    steps: Vec<f64>,
    eq_tail: Option<f64>,
}

/// Primal adaptive Cash–Karp RK45 step-mesh builder for any autonomous N-dimensional real ODE,
/// collapsing stiff relaxed tails into a single exact equilibrium step once stationary.
#[allow(clippy::too_many_arguments)]
fn adaptive_rk45_panel<const N: usize, const K: usize>(
    mut y: [f64; N],
    tau_start: f64,
    panel_len: f64,
    max_step_cap: f64,
    cfg: HawkesRiccatiConfig,
    mut rhs: impl FnMut([f64; K]) -> HResult<[f64; N]>,
    mut is_at_eq: impl FnMut(f64, [f64; N], [f64; N]) -> bool,
    mut apply_eq_tail: impl FnMut([f64; N], f64) -> HResult<[f64; N]>,
) -> HResult<(PanelMesh, [f64; N])> {
    let min_steps = cfg.min_steps_per_panel.max(1);
    let h_max = (panel_len / min_steps as f64).min(max_step_cap);
    let h_min = 1e-12 * panel_len.min(max_step_cap);
    let mut h = h_max;
    let mut tau = 0.0;
    let mut steps = Vec::with_capacity(min_steps.min(512) * 2);
    let mut k1 = rhs(std::array::from_fn(|i| y[i]))?;

    while tau < panel_len {
        let rem = panel_len - tau;
        if is_at_eq(tau_start + tau, y, k1) {
            let y_end = apply_eq_tail(y, rem)?;
            return Ok((
                PanelMesh {
                    steps,
                    eq_tail: Some(rem),
                },
                y_end,
            ));
        }
        if steps.len() >= cfg.max_steps_per_panel {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "ODE exceeded max_steps_per_panel".into(),
            ));
        }
        h = h.min(rem);
        if tau + h <= tau {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "ODE step cannot advance time".into(),
            ));
        }

        let trial = (|| -> HResult<([f64; N], f64, Option<[f64; N]>)> {
            let [yn, k3, k4, k5, k6] = cash_karp_step(y, k1, h, |_, state| rhs(state))?;
            let mut err = 0.0_f64;
            for i in 0..N {
                if !yn[i].is_finite() || yn[i].abs() > STATE_BLOWUP_LIMIT {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "ODE state blew up".into(),
                    ));
                }
                let ei = h
                    * (CK_E1 * k1[i]
                        + CK_E3 * k3[i]
                        + CK_E4 * k4[i]
                        + CK_E5 * k5[i]
                        + CK_E6 * k6[i]);
                let sc = cfg.atol + cfg.rtol * y[i].abs().max(yn[i].abs());
                if !ei.is_finite() || !sc.is_finite() {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "non-finite ODE error estimate".into(),
                    ));
                }
                if ei != 0. {
                    err = err.max(ei.abs() / sc);
                }
            }
            if !err.is_finite() {
                return Err(HawkesContagionError::ExplosionOrStripBreach(
                    "non-finite ODE error estimate".into(),
                ));
            }
            if err <= 1.0 {
                // Validate the non-FSAL accepted state against the MGF analyticity strip
                // (including the terminal panel step) and reuse as k1 for the next step.
                let k_next = rhs(std::array::from_fn(|i| yn[i]))?;
                Ok((yn, err, Some(k_next)))
            } else {
                Ok((yn, err, None))
            }
        })();

        match trial {
            Ok((yn, err, Some(k_next))) if err <= 1.0 => {
                y = yn;
                k1 = k_next;
                tau += h;
                steps.push(h);
                let factor = if err == 0.0 {
                    4.0
                } else {
                    (0.9 * err.powf(-0.2)).clamp(0.25, 4.0)
                };
                h = (h * factor).min(h_max);
            }
            Ok((_, err, _)) => {
                h *= (0.9 * err.powf(-0.25)).clamp(0.1, 0.5);
                if h < h_min {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "ODE adaptive step collapsed".into(),
                    ));
                }
            }
            Err(_) => {
                h *= 0.25;
                if h < h_min {
                    return Err(HawkesContagionError::ExplosionOrStripBreach(
                        "ODE hit strip boundary or blow-up".into(),
                    ));
                }
            }
        }
    }
    Ok((
        PanelMesh {
            steps,
            eq_tail: None,
        },
        y,
    ))
}

/// 5th-order Cash–Karp RK5 march over an accepted primal step mesh plus exact equilibrium tail
/// (zero rejected tape ops and exact `<S: HawkesScalar>` derivatives without stiffness amplification).
fn march_rk5_panel<S: HawkesScalar, const N: usize, const K: usize>(
    mut y: [S; N],
    mesh: &PanelMesh,
    primal: [f64; N],
    replay: bool,
    mut rhs: impl FnMut([S; K]) -> HResult<[S; N]>,
    mut apply_eq_tail: impl FnMut([S; N], f64) -> HResult<[S; N]>,
) -> HResult<[S; N]> {
    if !replay {
        return Ok(primal.map(S::from_f64));
    }
    if !mesh.steps.is_empty() {
        let mut k1 = rhs(std::array::from_fn(|i| y[i]))?;
        for &h in &mesh.steps {
            y = cash_karp_step(y, k1, h, |_, state| rhs(state))?[0];
            k1 = rhs(std::array::from_fn(|i| y[i]))?;
        }
    }
    if let Some(rem) = mesh.eq_tail {
        y = apply_eq_tail(y, rem)?;
    }
    Ok(y)
}

#[inline]
fn initial_complex_jacobian_scale(
    p_primal: &HawkesContagionParams<f64>,
    u_p: HawkesComplex<f64>,
    ev_p: HawkesComplex<f64>,
    b0_p: HawkesComplex<f64>,
) -> f64 {
    let kappa = p_primal.mean_reversion;
    let j0_norm = p_primal
        .loss_distribution
        .mgf_and_deriv(u_p.c_add(b0_p.c_scale(p_primal.self_excitation)))
        .map(|(_, dml)| {
            ev_p.c_mul(dml)
                .c_scale(p_primal.self_excitation)
                .c_sub(HawkesComplex::c_real(kappa))
                .c_norm_val()
        })
        .unwrap_or(kappa);
    j0_norm.clamp(0.08 * kappa, kappa).max(0.25)
}

#[inline]
fn complex_riccati_at_eq(
    p_primal: &HawkesContagionParams<f64>,
    u_p: HawkesComplex<f64>,
    ev_p: HawkesComplex<f64>,
    tau_elapsed: f64,
    b: HawkesComplex<f64>,
    db: HawkesComplex<f64>,
) -> bool {
    let kappa = p_primal.mean_reversion;
    let b_norm = b.c_norm_val();
    if db.c_norm_val() > 1e-13 * kappa * (1.0 + b_norm) {
        return false;
    }
    let Ok((_, dml)) = p_primal
        .loss_distribution
        .mgf_and_deriv(u_p.c_add(b.c_scale(p_primal.self_excitation)))
    else {
        return false;
    };
    let j = ev_p
        .c_mul(dml)
        .c_scale(p_primal.self_excitation)
        .c_sub(HawkesComplex::c_real(kappa));
    let relax_rate = -j.re;
    if !relax_rate.is_finite() || relax_rate <= 1e-6 * kappa {
        return false;
    }
    tau_elapsed * relax_rate.min(kappa) >= 45.0
}

fn polish_complex_equilibrium<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    u: HawkesComplex<S>,
    exp_v: HawkesComplex<S>,
    mut b: HawkesComplex<S>,
    thin: Option<S>,
) -> HResult<HawkesComplex<S>> {
    for _ in 0..2 {
        let state = if let Some(z) = thin {
            b.c_scale(S::from_f64(thinning_scale(z)))
        } else {
            b
        };
        let (ml, dml) = p
            .loss_distribution
            .mgf_and_deriv(u.c_add(state.c_scale(p.self_excitation)))?;
        let f = if let Some(z) = thin {
            HawkesComplex::c_real(thinning_drift(p, z, b.re).0)
        } else {
            b.c_scale(-p.mean_reversion)
                .c_add(exp_v.c_mul(ml))
                .c_sub(HawkesComplex::c_one())
        };
        let df = exp_v
            .c_mul(dml)
            .c_scale(p.self_excitation)
            .c_sub(HawkesComplex::c_real(p.mean_reversion));
        if !df.c_all_lanes_finite() || df.c_norm_val() <= 1e-14 {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "singular Riccati equilibrium Jacobian".into(),
            ));
        }
        b = b.c_sub(f.c_div(df));
        if !b.c_all_lanes_finite() || b.c_norm_val() > STATE_BLOWUP_LIMIT {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "non-finite Riccati equilibrium state".into(),
            ));
        }
    }
    Ok(b)
}

fn apply_single_eq_tail<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    theta_panel: S,
    u: HawkesComplex<S>,
    exp_v: HawkesComplex<S>,
    st: [S; 4],
    rem: f64,
) -> HResult<[S; 4]> {
    let b_eq = polish_complex_equilibrium(p, u, exp_v, HawkesComplex::c_new(st[0], st[1]), None)?;
    let mut da = b_eq.c_scale(p.mean_reversion * theta_panel);
    if p.has_external_shocks() {
        let m_y = p
            .ext_shock_distribution
            .mgf(b_eq.c_scale(p.ext_excitation))?;
        da = da.c_add(
            m_y.c_sub(HawkesComplex::c_one())
                .c_scale(p.ext_arrival_rate),
        );
    }
    if !da.c_all_lanes_finite() {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "non-finite Riccati equilibrium drift".into(),
        ));
    }
    Ok([b_eq.re, b_eq.im, st[2] + da.re * rem, st[3] + da.im * rem])
}

enum MultiTransform<S: HawkesScalar> {
    Fourier(HawkesComplex<S>, HawkesComplex<S>),
    Thinned(S),
}

fn thinning_scale<S: HawkesScalar>(z: S) -> f64 {
    z.val().max(f64::MIN_POSITIVE)
}

// For constituent weight z, integrate B/s with s the passive scale of z.
// The drift uses ((1-z)M-1)/s = (1-z)(M-1)/s - z/s. Neither the
// forcing nor the compound jump increment rounds through a unit MGF.
fn thinning_drift<S: HawkesScalar>(p: &HawkesContagionParams<S>, z: S, b: S) -> (S, S) {
    let s = thinning_scale(z);
    let excess = |law: &HawkesJumpDistribution<S>, x: S| match law {
        HawkesJumpDistribution::Fixed { loss } => (x * *loss * s).exp_m1() / s,
        HawkesJumpDistribution::DiscreteTable {
            losses,
            probabilities,
        } => losses
            .iter()
            .zip(probabilities)
            .fold(S::zero(), |sum, (&l, &w)| {
                sum + w * ((x * l * s).exp_m1() / s)
            }),
        HawkesJumpDistribution::Exponential { mean } => {
            let y = x * *mean;
            y / (S::one() - y * s)
        }
        HawkesJumpDistribution::Gamma { shape, scale } => {
            (-*shape * (-x * *scale * s).ln_1p()).exp_m1() / s
        }
    };
    let db = -p.mean_reversion * b - z / s
        + (S::one() - z) * excess(&p.loss_distribution, p.self_excitation * b);
    let da = if p.has_external_shocks() {
        p.ext_arrival_rate * excess(&p.ext_shock_distribution, p.ext_excitation * b)
    } else {
        S::zero()
    };
    (db, da)
}

fn apply_multi_eq_tail<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    u: HawkesComplex<S>,
    exp_v: HawkesComplex<S>,
    thin: Option<S>,
    st: [S; 6],
    rem: f64,
) -> HResult<[S; 6]> {
    let b_eq = polish_complex_equilibrium(p, u, exp_v, HawkesComplex::c_new(st[0], st[1]), thin)?;
    let da_ext = if let Some(z) = thin {
        HawkesComplex::c_real(thinning_drift(p, z, b_eq.re).1)
    } else if p.has_external_shocks() {
        p.ext_shock_distribution
            .mgf(b_eq.c_scale(p.ext_excitation))?
            .c_sub(HawkesComplex::c_one())
            .c_scale(p.ext_arrival_rate)
    } else {
        HawkesComplex::c_zero()
    };
    if !da_ext.c_all_lanes_finite() {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "non-finite multi-horizon equilibrium drift".into(),
        ));
    }
    Ok([
        b_eq.re,
        b_eq.im,
        st[2] + b_eq.re * rem,
        st[3] + b_eq.im * rem,
        st[4] + da_ext.re * rem,
        st[5] + da_ext.im * rem,
    ])
}

#[inline]
fn riccati_rhs_single_vec<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    theta_panel: S,
    u: HawkesComplex<S>,
    exp_v: HawkesComplex<S>,
    st: [S; 2],
) -> HResult<[S; 4]> {
    let b = HawkesComplex::c_new(st[0], st[1]);
    if !b.c_all_lanes_finite() || b.c_norm_val() > STATE_BLOWUP_LIMIT {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "Riccati B blew up".into(),
        ));
    }
    let m_l = p
        .loss_distribution
        .mgf(u.c_add(b.c_scale(p.self_excitation)))?;
    let db = b
        .c_scale(-p.mean_reversion)
        .c_add(exp_v.c_mul(m_l))
        .c_sub(HawkesComplex::c_one());
    let mut da = b.c_scale(p.mean_reversion * theta_panel);
    if p.has_external_shocks() {
        let m_y = p.ext_shock_distribution.mgf(b.c_scale(p.ext_excitation))?;
        da = da.c_add(
            m_y.c_sub(HawkesComplex::c_one())
                .c_scale(p.ext_arrival_rate),
        );
    }
    if !db.c_all_lanes_finite() || !da.c_all_lanes_finite() {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "non-finite Riccati RHS".into(),
        ));
    }
    Ok([db.re, db.im, da.re, da.im])
}

#[inline]
fn riccati_rhs_multi_vec<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    u: HawkesComplex<S>,
    exp_v: HawkesComplex<S>,
    thin: Option<S>,
    st: [S; 2],
) -> HResult<[S; 6]> {
    let b = HawkesComplex::c_new(st[0], st[1]);
    if !b.c_all_lanes_finite() || b.c_norm_val() > STATE_BLOWUP_LIMIT {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "multi-horizon Riccati B blew up".into(),
        ));
    }
    let (db, da_ext) = if let Some(z) = thin {
        let (db, da) = thinning_drift(p, z, b.re);
        (HawkesComplex::c_real(db), HawkesComplex::c_real(da))
    } else {
        let m_l = p
            .loss_distribution
            .mgf(u.c_add(b.c_scale(p.self_excitation)))?;
        let db = b
            .c_scale(-p.mean_reversion)
            .c_add(exp_v.c_mul(m_l))
            .c_sub(HawkesComplex::c_one());
        let da_ext = if p.has_external_shocks() {
            let m_y = p.ext_shock_distribution.mgf(b.c_scale(p.ext_excitation))?;
            m_y.c_sub(HawkesComplex::c_one())
                .c_scale(p.ext_arrival_rate)
        } else {
            HawkesComplex::c_zero()
        };
        (db, da_ext)
    };
    if !db.c_all_lanes_finite() || !da_ext.c_all_lanes_finite() {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "non-finite multi-horizon RHS".into(),
        ));
    }
    Ok([db.re, db.im, b.re, b.im, da_ext.re, da_ext.im])
}

// Use tau' = c tau and rates lambda' = lambda/c. B' = c B and
// integral B' d tau' = c^2 integral B d tau. This keeps the absolute
// error and blow-up controls in native units when both the horizon and
// the reversion time are very short or very long. The clock is passive.
fn riccati_clock(kappa: f64, horizon: f64, terminal_loading: f64) -> f64 {
    if horizon == 0. {
        return 1.;
    }
    let speed = horizon
        .max(terminal_loading)
        .recip()
        .clamp(kappa.min(1.), kappa.max(1.));
    speed / speed.clamp(0.25, 4.)
}

impl<T: Real> HawkesContagionParams<T> {
    fn on_clock(&self, clock: f64) -> std::borrow::Cow<'_, Self> {
        if clock == 1. {
            return std::borrow::Cow::Borrowed(self);
        }
        let mut p = self.clone();
        let unit = clock.recip();
        // Keep the original knots. Scale durations after subtraction so
        // adjacent dates do not merge on converting absolute times.
        for value in [
            &mut p.initial_intensity,
            &mut p.mean_reversion,
            &mut p.self_excitation,
            &mut p.ext_arrival_rate,
            &mut p.ext_excitation,
        ]
        .into_iter()
        .chain(&mut p.baseline.levels)
        {
            *value = *value * unit;
        }
        std::borrow::Cow::Owned(p)
    }
}

/// Evaluate the exact joint Laplace–Fourier transform
/// $\mathbb{E}[e^{u L_T + v N_T + w \lambda_T}] = \exp(A(T) + B(T)\lambda_0)$
/// via adaptive panel Cash–Karp RK45 split at piecewise $\theta(t)$ knots.
pub fn hawkes_joint_laplace_transform<T: Real>(
    params: &HawkesContagionParams<T>,
    horizon: f64,
    u: HawkesComplex<T>,
    v: HawkesComplex<T>,
    w: HawkesComplex<T>,
    cfg: HawkesRiccatiConfig,
) -> HResult<HawkesLaplaceTransformResult<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.validate()?;
        params.validate_inner(cfg.enforce_subcritical)?;
        if !horizon.is_finite()
            || horizon < 0.0
            || !u.c_all_lanes_finite()
            || !v.c_all_lanes_finite()
            || !w.c_all_lanes_finite()
        {
            return Err(HawkesContagionError::InvalidInput(
                "invalid horizon or complex transform arguments".into(),
            ));
        }
        if v.re.val() > 650.0 {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "exp(v) overflow".into(),
            ));
        }
        let clock = riccati_clock(params.mean_reversion.val(), horizon, w.c_norm_val());
        let params = &*params.on_clock(clock);
        let w = w.c_scale_f64(clock);
        let exp_v = v.c_exp();
        let mut st = [w.re, w.im, T::zero(), T::zero()];

        if horizon > 0.0 {
            let p_primal = params.primal();
            let u_p = HawkesComplex::c_new(u.re.val(), u.im.val());
            let ev_p = HawkesComplex::c_new(exp_v.re.val(), exp_v.im.val());
            let b0_p = HawkesComplex::c_new(w.re.val(), w.im.val());
            let mut st_p = [w.re.val(), w.im.val(), 0.0, 0.0];
            let replay = params.needs_replay(&[u.re, u.im, exp_v.re, exp_v.im, w.re, w.im]);
            let step_rate = initial_complex_jacobian_scale(&p_primal, u_p, ev_p, b0_p);
            let h_cap = 0.04 / step_rate;
            let mut tau_start = 0.0;
            for (t_a, t_b, theta_panel) in params.baseline.segments_up_to(horizon).into_iter().rev()
            {
                let len = (t_b - t_a) * clock;
                let tp = theta_panel.val();
                let (mesh, next_p) = adaptive_rk45_panel(
                    st_p,
                    tau_start,
                    len,
                    h_cap,
                    cfg,
                    |y| riccati_rhs_single_vec(&p_primal, tp, u_p, ev_p, y),
                    |tau_el, y, k1| {
                        complex_riccati_at_eq(
                            &p_primal,
                            u_p,
                            ev_p,
                            tau_el,
                            HawkesComplex::c_new(y[0], y[1]),
                            HawkesComplex::c_new(k1[0], k1[1]),
                        )
                    },
                    |y, rem| apply_single_eq_tail(&p_primal, tp, u_p, ev_p, y, rem),
                )?;
                st_p = next_p;
                st = march_rk5_panel(
                    st,
                    &mesh,
                    st_p,
                    replay,
                    |y| riccati_rhs_single_vec(params, theta_panel, u, exp_v, y),
                    |y, rem| apply_single_eq_tail(params, theta_panel, u, exp_v, y, rem),
                )?;
                tau_start += len;
            }
        }

        let b = HawkesComplex::new(st[0], st[1]);
        let a = HawkesComplex::new(st[2], st[3]);
        let log_transform = a.c_add(b.c_scale(params.initial_intensity));
        let b = b.c_scale_f64(clock.recip());
        if !b.c_all_lanes_finite()
            || !log_transform.c_all_lanes_finite()
            || log_transform.re.val() > 650.0
        {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "transform exponent overflow".into(),
            ));
        }
        let transform = log_transform.c_exp();
        if !transform.c_all_lanes_finite() {
            return Err(HawkesContagionError::NonFiniteResult(
                "non-finite Laplace transform".into(),
            ));
        }
        Ok(HawkesLaplaceTransformResult {
            a,
            b,
            log_transform,
            transform,
        })
    })
}

fn build_tau_grid(horizons: &[f64], knots: &[f64]) -> Vec<f64> {
    let mut pts = Vec::with_capacity(horizons.len() + 1);
    pts.push(0.0);
    for &t in horizons {
        if t > 0.0 {
            pts.push(t);
            for &k in knots {
                if k > 0.0 && k < t {
                    pts.push(t - k);
                }
            }
        }
    }
    pts.sort_by(f64::total_cmp);
    // A positive but short interval may carry material intensity.
    pts.dedup();
    pts
}

#[inline]
fn lookup_tau_idx(grid: &[f64], target: f64) -> usize {
    let index = grid.partition_point(|&x| x < target);
    debug_assert_eq!(grid[index], target);
    index
}

/// Integrate the baseline contribution to the affine coefficient A. Flat
/// curves need only a prefix integral. For piecewise curves, each primitive
/// restarts at a knot. A range sum of those panels retains narrow pulses
/// without subtracting two rounded prefixes or rescanning for each expiry.
fn baseline_transform<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    tau_grid: &[f64],
    b: &[HawkesComplex<S>],
    mut panels: Vec<HawkesComplex<S>>,
    clock: f64,
) -> impl Fn(f64) -> HawkesComplex<S> {
    let n = tau_grid.len();
    let flat = p.baseline.is_flat();
    if !flat {
        // Binary range sums. Leaves n+i contain the integral up to knot i
        // from the preceding knot, with a zero leaf for the origin.
        panels.extend_from_within(..);
        for i in (1..n).rev() {
            panels[i] = panels[2 * i].c_add(panels[2 * i + 1]);
        }
    }
    move |t| {
        if flat {
            return panels[lookup_tau_idx(tau_grid, t)]
                .c_scale(p.mean_reversion)
                .c_scale(p.baseline.levels[0]);
        }
        let mut value = HawkesComplex::c_zero();
        for (left, right, theta) in p.baseline.segments_up_to(t) {
            let hi = t - left;
            let lo = t - right;
            let end = lookup_tau_idx(tau_grid, hi);
            let start = lookup_tau_idx(tau_grid, lo);
            let integral = if start == end {
                b[start].c_scale_f64((right - left) * clock)
            } else {
                let (mut l, mut r) = (n + start + 1, n + end + 1);
                let mut s = HawkesComplex::c_zero();
                while l < r {
                    if l % 2 == 1 {
                        s = s.c_add(panels[l]);
                        l += 1;
                    }
                    if r % 2 == 1 {
                        r -= 1;
                        s = s.c_add(panels[r]);
                    }
                    l /= 2;
                    r /= 2;
                }
                // Restore the endpoint residuals lost reversing the time grid.
                let hi_tail = (t - hi) - left;
                let lo_tail = (t - lo) - right;
                if hi_tail != 0. {
                    s = s.c_add(b[end].c_scale_f64(hi_tail * clock));
                }
                if lo_tail != 0. {
                    s = s.c_sub(b[start].c_scale_f64(lo_tail * clock));
                }
                s
            };
            value = value.c_add(integral.c_scale(p.mean_reversion).c_scale(theta));
        }
        value
    }
}

pub(crate) fn relax_intensity<S: HawkesScalar>(initial: S, theta: S, x: S) -> S {
    if x.val() < 0.5 {
        initial + (initial - theta) * (-x).exp_m1()
    } else {
        theta + weighted_exp(-x, initial - theta)
    }
}

/// Terminal and integrated deterministic intensity. Within each panel the initial
/// shock decays toward theta. Accumulate in forward time so no two
/// nearby antiderivatives need to be subtracted.
fn baseline_moments<S: HawkesScalar>(p: &HawkesContagionParams<S>, t: f64) -> (S, S) {
    let mut intensity = p.initial_intensity;
    let mut count = S::zero();
    for (start, end, theta) in p.baseline.segments_up_to(t) {
        let dt = end - start;
        let x = p.mean_reversion * dt;
        count += mean_reverting_average(intensity, theta, x) * dt;
        intensity = relax_intensity(intensity, theta, x);
    }
    (intensity, count)
}

/// Evaluate $\ln \mathbb{E}[e^{u L_{t_k} + v N_{t_k}}]$ at all `horizons` in ONE ODE sweep
/// using the exact $I_B(\tau) = \int_0^\tau B(s)\,ds$ decomposition for piecewise-constant $\theta(t)$.
fn log_riccati_multi_horizon<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    p_primal: &HawkesContagionParams<f64>,
    horizons: &[f64],
    tau_grid: &[f64],
    transform: MultiTransform<S>,
    cfg: HawkesRiccatiConfig,
) -> HResult<Vec<HawkesComplex<S>>> {
    let clock = riccati_clock(p_primal.mean_reversion, *tau_grid.last().unwrap(), 0.);
    let p = &*p.on_clock(clock);
    let p_primal = &*p_primal.on_clock(clock);
    let (u, exp_v, thin) = match transform {
        MultiTransform::Fourier(u, ev) => (u, ev, None),
        MultiTransform::Thinned(z) => (
            HawkesComplex::c_zero(),
            HawkesComplex::c_real(S::one() - z),
            Some(z),
        ),
    };
    let thin_p = thin.map(|z| z.val());
    let scale = thin_p.map_or(1., thinning_scale);
    let mut st = [S::zero(); 6];
    let mut st_p = [0.0_f64; 6];
    let replay = p.needs_replay(&[u.re, u.im, exp_v.re, exp_v.im]);
    let u_p = HawkesComplex::c_new(u.re.val(), u.im.val());
    let ev_p = HawkesComplex::c_new(exp_v.re.val(), exp_v.im.val());

    let mut b_tab = Vec::with_capacity(tau_grid.len());
    let mut ib_tab = Vec::with_capacity(tau_grid.len());
    let mut ae_tab = Vec::with_capacity(tau_grid.len());
    b_tab.push(HawkesComplex::c_zero());
    ib_tab.push(HawkesComplex::c_zero());
    ae_tab.push(HawkesComplex::c_zero());

    let step_rate = initial_complex_jacobian_scale(p_primal, u_p, ev_p, HawkesComplex::c_zero());
    let h_cap = 0.06 / step_rate;
    for w in tau_grid.windows(2) {
        let len = (w[1] - w[0]) * clock;
        let (mesh, next_p) = adaptive_rk45_panel(
            st_p,
            w[0] * clock,
            len,
            h_cap,
            cfg,
            |y| riccati_rhs_multi_vec(p_primal, u_p, ev_p, thin_p, y),
            |tau_el, y, k1| {
                complex_riccati_at_eq(
                    p_primal,
                    u_p,
                    ev_p,
                    tau_el,
                    HawkesComplex::c_new(y[0] * scale, y[1] * scale),
                    HawkesComplex::c_new(k1[0], k1[1]),
                )
            },
            |y, rem| apply_multi_eq_tail(p_primal, u_p, ev_p, thin_p, y, rem),
        )?;
        st_p = next_p;
        st = march_rk5_panel(
            st,
            &mesh,
            st_p,
            replay,
            |y| riccati_rhs_multi_vec(p, u, exp_v, thin, y),
            |y, rem| apply_multi_eq_tail(p, u, exp_v, thin, y, rem),
        )?;
        b_tab.push(HawkesComplex::c_new(st[0], st[1]));
        ib_tab.push(HawkesComplex::c_new(st[2], st[3]));
        if !p.baseline.is_flat() {
            st[2..4].fill(S::zero());
            st_p[2..4].fill(0.);
        }
        ae_tab.push(HawkesComplex::c_new(st[4], st[5]));
    }

    let integral = baseline_transform(p, tau_grid, &b_tab, ib_tab, clock);
    let mut out = Vec::with_capacity(horizons.len());
    for &t in horizons {
        if t <= 0.0 {
            out.push(HawkesComplex::c_zero());
            continue;
        }
        let it = lookup_tau_idx(tau_grid, t);
        let a_base = integral(t);
        let log_phi = a_base
            .c_add(ae_tab[it])
            .c_add(b_tab[it].c_scale(p.initial_intensity));
        if !log_phi.c_all_lanes_finite() || log_phi.re.val() > 650.0 {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "multi-horizon exponent overflow".into(),
            ));
        }
        out.push(if thin.is_some() {
            log_phi.c_scale(S::from_f64(scale))
        } else {
            log_phi
        });
    }
    Ok(out)
}

#[inline]
fn linear_b0<S: HawkesScalar>(kappa: S, tau: f64) -> S {
    let kt = kappa * tau;
    if kt.val().abs() < 1e-4 {
        let (mut poly, mut pow) = (S::one(), S::one());
        for k in 2..=8usize {
            pow *= -kt / k as f64;
            poly += pow;
        }
        -poly * tau
    } else {
        (-kt).exp_m1() / kappa
    }
}

/// Accumulate $w \cdot (M_Y(-a) - 1)$ into `panel[0]` and
/// $w \cdot \mathbb{E}[(a Y)^r e^{-a Y} / r!]$ into `panel[r]` for $1 \le r \le \text{max\_order}$.
fn accum_ext_shock_poisson_moments<S: HawkesScalar>(
    dist: &HawkesJumpDistribution<S>,
    a: S,
    max_order: usize,
    nw: f64,
    panel: &mut [S],
) {
    match dist {
        HawkesJumpDistribution::Fixed { loss } => {
            let x = a * *loss;
            panel[0] += (-x).exp_m1() * nw;
            if max_order > 0 && x.val() <= 680.0 {
                let mut er = (-x).exp();
                for (r, slot) in panel.iter_mut().enumerate().skip(1).take(max_order) {
                    er = er * x / r as f64;
                    *slot += er * nw;
                }
            }
        }
        HawkesJumpDistribution::DiscreteTable {
            losses,
            probabilities,
        } => {
            let mut m_y = S::zero();
            for (&y, &q) in losses.iter().zip(probabilities.iter()) {
                let x = a * y;
                let qex = q * (-x).exp();
                m_y += qex;
                if max_order > 0 && x.val() <= 680.0 {
                    let mut er = qex;
                    for (r, slot) in panel.iter_mut().enumerate().skip(1).take(max_order) {
                        er = er * x / r as f64;
                        *slot += er * nw;
                    }
                }
            }
            panel[0] += (m_y - S::one()) * nw;
        }
        HawkesJumpDistribution::Exponential { mean } => {
            let x = a * *mean;
            let inv = S::one() / (S::one() + x);
            panel[0] += (-x * inv) * nw;
            if max_order > 0 {
                let u = x * inv;
                let mut er = inv;
                for slot in panel.iter_mut().skip(1).take(max_order) {
                    er *= u;
                    *slot += er * nw;
                }
            }
        }
        HawkesJumpDistribution::Gamma { shape, scale } => {
            let x = a * *scale;
            let one_p_x = S::one() + x;
            let log_e0 = -*shape * one_p_x.ln();
            panel[0] += log_e0.exp_m1() * nw;
            if max_order > 0 && log_e0.val() >= -680.0 {
                let u = x / one_p_x;
                let mut er = log_e0.exp();
                for (r, slot) in panel.iter_mut().enumerate().skip(1).take(max_order) {
                    er = er * u * (*shape + (r - 1) as f64) / r as f64;
                    *slot += er * nw;
                }
            }
        }
    }
}

/// Zero-self-excitation survival probabilities, log-probabilities, baseline integrated
/// intensities, and optional exogenous-shock PGF cumulant Taylor coefficients.
struct ZeroSelfCumulants<S: HawkesScalar> {
    p0_by_date: Vec<S>,
    log_p0_by_date: Vec<S>,
    lam_base_by_date: Vec<S>,
    c_ext_by_date: Vec<Vec<S>>,
}

/// Compute exact $p_0(t_k)$, $\ln p_0(t_k)$, baseline integrated intensity $\Lambda_{\mathrm{base}}(t_k)$,
/// and exogenous-shock PGF cumulant coefficients $c_{\mathrm{ext}, r}(t_k)$ ($1 \le r \le \text{max\_ext\_order}$).
fn zero_self_cumulants_multi<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    horizons: &[f64],
    max_ext_order: usize,
) -> HResult<ZeroSelfCumulants<S>> {
    let kappa = p.mean_reversion;
    let gl = gauss_legendre(16);
    let has_ext = p.has_external_shocks();
    let kappa_raw = kappa.val();
    let ext_rate = if has_ext {
        p.ext_excitation.val() * p.ext_shock_distribution.primal_mean()
    } else {
        0.0
    };
    let bl_scale = if max_ext_order > 0 {
        36.0 + max_ext_order as f64 + 6.0 * (max_ext_order as f64).sqrt()
    } else {
        36.0
    };
    let t_ext_bl = if ext_rate > 2.0 * kappa_raw {
        bl_scale / ext_rate
    } else {
        0.0
    };
    let t_kap_bl = if kappa_raw > 0.0 {
        36.0 / kappa_raw
    } else {
        f64::INFINITY
    };

    let n_comp = max_ext_order + 1;
    let integrate_gl_span = |a: f64, b: f64, n_sub: usize| -> Vec<S> {
        let dt_sub = (b - a) / n_sub as f64;
        let half = 0.5 * dt_sub;
        let mut sum_panels = vec![S::zero(); n_comp];
        let mut panel = vec![S::zero(); n_comp];
        for s in 0..n_sub {
            let mid = a + (s as f64 + 0.5) * dt_sub;
            panel.fill(S::zero());
            for (&nx, &nw) in gl.nodes().iter().zip(gl.weights().iter()) {
                let a_tau = -p.ext_excitation * linear_b0(kappa, mid + half * nx);
                accum_ext_shock_poisson_moments(
                    &p.ext_shock_distribution,
                    a_tau,
                    max_ext_order,
                    nw,
                    &mut panel,
                );
            }
            for i in 0..n_comp {
                sum_panels[i] += panel[i] * half;
            }
        }
        sum_panels
    };

    let mut c_ext_by_date = Vec::with_capacity(horizons.len());
    let mut acc_ext = vec![S::zero(); n_comp];
    let mut prev_t = 0.0;
    for &t in horizons {
        if has_ext && t > prev_t {
            // Split [prev_t, t] across the shock-decay and mean-reversion boundary layers so
            // composite GL-16 resolves O(1/delta_ext) and O(1/kappa) transients separately from
            // the smooth asymptotic tail where B_0(tau) == -1/kappa to machine precision.
            let mut pts = [prev_t, t, t, t];
            let mut n_pts = 1usize;
            if t_ext_bl > prev_t && t_ext_bl < t {
                pts[n_pts] = t_ext_bl;
                n_pts += 1;
            }
            if t_kap_bl > pts[n_pts - 1] && t_kap_bl < t {
                pts[n_pts] = t_kap_bl;
                n_pts += 1;
            }
            pts[n_pts] = t;
            for idx in 0..n_pts {
                let (a, b) = (pts[idx], pts[idx + 1]);
                let span = b - a;
                let n_sub = if b <= t_ext_bl + 1e-15 {
                    (span * ext_rate.max(0.25)).ceil().clamp(2.0, 64.0) as usize
                } else if b <= t_kap_bl + 1e-15 {
                    (span * kappa_raw.max(0.25)).ceil().clamp(2.0, 64.0) as usize
                } else {
                    (span * 0.25).ceil().clamp(1.0, 16.0) as usize
                };
                let span_vals = integrate_gl_span(a, b, n_sub);
                for i in 0..n_comp {
                    acc_ext[i] += p.ext_arrival_rate * span_vals[i];
                }
            }
        }
        c_ext_by_date.push(acc_ext.clone());
        prev_t = t.max(prev_t);
    }

    let mut p0_by_date = Vec::with_capacity(horizons.len());
    let mut log_p0_by_date = Vec::with_capacity(horizons.len());
    let mut lam_base_by_date = Vec::with_capacity(horizons.len());
    for (idx, &t) in horizons.iter().enumerate() {
        if t <= 0.0 {
            p0_by_date.push(S::one());
            log_p0_by_date.push(S::zero());
            lam_base_by_date.push(S::zero());
            continue;
        }
        let (_, lam_base) = baseline_moments(p, t);
        let log_p0 = -lam_base + c_ext_by_date[idx][0];
        lam_base_by_date.push(lam_base);
        log_p0_by_date.push(log_p0);
        p0_by_date.push(log_p0.exp());
    }
    Ok(ZeroSelfCumulants {
        p0_by_date,
        log_p0_by_date,
        lam_base_by_date,
        c_ext_by_date,
    })
}
