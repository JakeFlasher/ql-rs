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

use ql_ad::{Real, TapeScope};
use ql_math::quadrature::gauss_legendre;
use std::f64::consts::FRAC_PI_2;
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use thiserror::Error;

// ============================================================================
// 1. Errors, Internal Scalar Trait & Forward Tangent Jet (for 2-Pass IFT)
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

type HResult<T> = Result<T, HawkesContagionError>;

/// Minimal real-scalar trait satisfied by every `ql_ad::Real` and by `Jet1<T>`.
trait HawkesScalar:
    Copy
    + Clone
    + Debug
    + Add<Self, Output = Self>
    + Sub<Self, Output = Self>
    + Mul<Self, Output = Self>
    + Div<Self, Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    fn from_f64(v: f64) -> Self;
    #[inline]
    fn zero() -> Self {
        Self::from_f64(0.0)
    }
    #[inline]
    fn one() -> Self {
        Self::from_f64(1.0)
    }
    fn val(self) -> f64;
    fn all_lanes_finite(&self) -> bool;
    fn has_nonzero_derivative_lanes(&self) -> bool;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn exp_m1(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn atan(self) -> Self;
    fn min_val(self, other: Self) -> Self;
    fn max_val(self, other: Self) -> Self;
}

impl<T: Real> HawkesScalar for T {
    #[inline]
    fn from_f64(v: f64) -> Self {
        <T as Real>::from_f64(v)
    }
    #[inline]
    fn val(self) -> f64 {
        <T as Real>::val(self)
    }
    #[inline]
    fn all_lanes_finite(&self) -> bool {
        <T as Real>::all_lanes_finite(self)
    }
    #[inline]
    fn has_nonzero_derivative_lanes(&self) -> bool {
        <T as Real>::has_nonzero_derivative_lanes(self)
    }
    #[inline]
    fn exp(self) -> Self {
        <T as Real>::exp(self)
    }
    #[inline]
    fn ln(self) -> Self {
        <T as Real>::ln(self)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        <T as Real>::exp_m1(self)
    }
    #[inline]
    fn sin(self) -> Self {
        <T as Real>::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        <T as Real>::cos(self)
    }
    #[inline]
    fn atan(self) -> Self {
        <T as Real>::atan(self)
    }
    #[inline]
    fn min_val(self, other: Self) -> Self {
        <T as Real>::min_val(self, other)
    }
    #[inline]
    fn max_val(self, other: Self) -> Self {
        <T as Real>::max_val(self, other)
    }
}

/// First-order forward tangent jet over `T: Real` for exact `J_phi(phi; q)^T r(phi; q)`
/// evaluation during overdetermined 1-/2-pass IFT lifting without finite differences.
#[derive(Clone, Copy, Debug)]
struct Jet1<T: Real> {
    v: T,
    dv: T,
}

impl<T: Real> Jet1<T> {
    #[inline]
    fn constant(v: T) -> Self {
        Self { v, dv: T::zero() }
    }
    #[inline]
    fn variable(v: T) -> Self {
        Self { v, dv: T::one() }
    }
}

impl<T: Real> Neg for Jet1<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            dv: -self.dv,
        }
    }
}
impl<T: Real> Add for Jet1<T> {
    type Output = Self;
    #[inline]
    fn add(self, r: Self) -> Self {
        Self {
            v: self.v + r.v,
            dv: self.dv + r.dv,
        }
    }
}
impl<T: Real> Add<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn add(self, r: f64) -> Self {
        Self {
            v: self.v + r,
            dv: self.dv,
        }
    }
}
impl<T: Real> AddAssign for Jet1<T> {
    #[inline]
    fn add_assign(&mut self, r: Self) {
        self.v += r.v;
        self.dv += r.dv;
    }
}
impl<T: Real> Sub for Jet1<T> {
    type Output = Self;
    #[inline]
    fn sub(self, r: Self) -> Self {
        Self {
            v: self.v - r.v,
            dv: self.dv - r.dv,
        }
    }
}
impl<T: Real> Sub<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn sub(self, r: f64) -> Self {
        Self {
            v: self.v - r,
            dv: self.dv,
        }
    }
}
impl<T: Real> SubAssign for Jet1<T> {
    #[inline]
    fn sub_assign(&mut self, r: Self) {
        self.v -= r.v;
        self.dv -= r.dv;
    }
}
impl<T: Real> Mul for Jet1<T> {
    type Output = Self;
    #[inline]
    fn mul(self, r: Self) -> Self {
        Self {
            v: self.v * r.v,
            dv: self.dv * r.v + self.v * r.dv,
        }
    }
}
impl<T: Real> Mul<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn mul(self, r: f64) -> Self {
        Self {
            v: self.v * r,
            dv: self.dv * r,
        }
    }
}
impl<T: Real> MulAssign for Jet1<T> {
    #[inline]
    fn mul_assign(&mut self, r: Self) {
        *self = *self * r;
    }
}
impl<T: Real> Div for Jet1<T> {
    type Output = Self;
    #[inline]
    fn div(self, r: Self) -> Self {
        let q = self.v / r.v;
        Self {
            v: q,
            dv: (self.dv - q * r.dv) / r.v,
        }
    }
}
impl<T: Real> Div<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn div(self, r: f64) -> Self {
        Self {
            v: self.v / r,
            dv: self.dv / r,
        }
    }
}
impl<T: Real> DivAssign for Jet1<T> {
    #[inline]
    fn div_assign(&mut self, r: Self) {
        *self = *self / r;
    }
}

impl<T: Real> HawkesScalar for Jet1<T> {
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::constant(T::from_f64(v))
    }
    #[inline]
    fn val(self) -> f64 {
        self.v.val()
    }
    #[inline]
    fn all_lanes_finite(&self) -> bool {
        self.v.all_lanes_finite() && self.dv.all_lanes_finite()
    }
    #[inline]
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.v.has_nonzero_derivative_lanes()
            || self.dv.val() != 0.0
            || self.dv.has_nonzero_derivative_lanes()
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            dv: e * self.dv,
        }
    }
    #[inline]
    fn ln(self) -> Self {
        Self {
            v: self.v.ln(),
            dv: self.dv / self.v,
        }
    }
    #[inline]
    fn exp_m1(self) -> Self {
        Self {
            v: self.v.exp_m1(),
            dv: self.v.exp() * self.dv,
        }
    }
    #[inline]
    fn sin(self) -> Self {
        Self {
            v: self.v.sin(),
            dv: self.v.cos() * self.dv,
        }
    }
    #[inline]
    fn cos(self) -> Self {
        Self {
            v: self.v.cos(),
            dv: -self.v.sin() * self.dv,
        }
    }
    #[inline]
    fn atan(self) -> Self {
        Self {
            v: self.v.atan(),
            dv: self.dv / (T::one() + self.v * self.v),
        }
    }
    #[inline]
    fn min_val(self, other: Self) -> Self {
        if self.val() <= other.val() {
            self
        } else {
            other
        }
    }
    #[inline]
    fn max_val(self, other: Self) -> Self {
        if self.val() >= other.val() {
            self
        } else {
            other
        }
    }
}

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

trait ComplexOps<S: HawkesScalar>: Sized {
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
        let sin_h = (self.im * 0.5).sin();
        Self {
            re: self.re.exp_m1() * self.im.cos() - sin_h * sin_h * 2.0,
            im: self.re.exp() * self.im.sin(),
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
    fn validate(&self, label: &str) -> HResult<()>;
    fn primal_mean(&self) -> f64;
    fn raw_moments(&self) -> (S, S);
    fn mgf(&self, z: HawkesComplex<S>) -> HResult<HawkesComplex<S>>;
    fn mgf_and_deriv(&self, z: HawkesComplex<S>) -> HResult<(HawkesComplex<S>, HawkesComplex<S>)>;
    fn real_mgf_and_deriv(&self, x: S) -> HResult<(S, S)>;
}

impl<S: HawkesScalar> JumpDistOps<S> for HawkesJumpDistribution<S> {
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
    fn validate_inner(&self, enforce_subcritical: bool) -> HResult<()>;
    fn primal(&self) -> HawkesContagionParams<f64>;
}

impl<S: HawkesScalar> ParamsOps<S> for HawkesContagionParams<S> {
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
        if self.ext_arrival_rate.val() > 0.0 || self.ext_excitation.val() > 0.0 {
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
    let (mu_y, m2_y) = if p.ext_arrival_rate.val() > 0.0 || p.ext_excitation.val() > 0.0 {
        p.ext_shock_distribution.raw_moments()
    } else {
        (S::zero(), S::zero())
    };
    let feedback = p.self_excitation * mu_l;
    let kappa_hat = p.mean_reversion - feedback;
    let ext_drift = p.ext_arrival_rate * p.ext_excitation * mu_y;
    let alpha2 = p.self_excitation * p.self_excitation * m2_l;
    let beta2 = p.ext_arrival_rate * p.ext_excitation * p.ext_excitation * m2_y;
    let delta_m2l = p.self_excitation * m2_l;

    // State: [m_lam, e_n, v_lam, c_nlam, v_n, c_llam, v_l]
    let mut y = [
        p.initial_intensity,
        S::zero(),
        S::zero(),
        S::zero(),
        S::zero(),
        S::zero(),
        S::zero(),
    ];

    for (t_a, t_b, theta_k) in p.baseline.segments_up_to(horizon) {
        let dt = t_b - t_a;
        let c_k = p.mean_reversion * theta_k + ext_drift;
        let x = kappa_hat * dt;
        if x.val().abs() >= 0.05 {
            let a = kappa_hat;
            let e1 = (-x).exp();
            let e2 = e1 * e1;
            let one_m_e1 = -(-x).exp_m1();
            let int_e1 = one_m_e1 / a;
            let int_e2 = -((-x) * 2.0).exp_m1() / (a * 2.0);
            let int_s_e1 = (one_m_e1 - x * e1) / (a * a);

            let a0 = c_k / a;
            let a1 = y[0] - a0;
            let de_n = a0 * dt + a1 * int_e1;
            let b0 = (alpha2 * a0 + beta2) / (a * 2.0);
            let b1 = (alpha2 * a1) / a;
            let b2 = y[2] - b0 - b1;

            let solve_cov = |c0: S, g1: S, g2: S| -> (S, S) {
                let (r0, r1, r2) = (g1 * b0 + g2 * a0, g1 * b1 + g2 * a1, g1 * b2);
                let (d0, d2) = (r0 / a, -r2 / a);
                let d1 = c0 - d0 - d2;
                let c_next = d0 + d1 * e1 + d2 * e2 + r1 * (S::from_f64(dt) * e1);
                let int_c = d0 * dt + d1 * int_e1 + d2 * int_e2 + r1 * int_s_e1;
                (c_next, int_c)
            };
            let (c_n_next, int_cn) = solve_cov(y[3], S::one(), feedback);
            let (c_l_next, int_cl) = solve_cov(y[5], mu_l, delta_m2l);

            y[0] = a0 + a1 * e1;
            y[1] += de_n;
            y[2] = b0 + b1 * e1 + b2 * e2;
            y[3] = c_n_next;
            y[4] += int_cn * 2.0 + de_n;
            y[5] = c_l_next;
            y[6] += mu_l * int_cl * 2.0 + m2_l * de_n;
        } else {
            // Exact 18-term Taylor expansion of y' = M*y + g (machine precision for |a*dt| < 0.05).
            let substeps = ((x.val().abs() / 0.05).ceil() as usize).max(1);
            let h = dt / substeps as f64;
            for _ in 0..substeps {
                let mut term = [
                    c_k - kappa_hat * y[0],
                    y[0],
                    -kappa_hat * 2.0 * y[2] + alpha2 * y[0] + beta2,
                    -kappa_hat * y[3] + y[2] + feedback * y[0],
                    y[3] * 2.0 + y[0],
                    -kappa_hat * y[5] + mu_l * y[2] + delta_m2l * y[0],
                    mu_l * y[5] * 2.0 + m2_l * y[0],
                ];
                let mut scale = h;
                for k in 1..=18usize {
                    for i in 0..7 {
                        y[i] += term[i] * scale;
                    }
                    if k < 18 {
                        term = [
                            -kappa_hat * term[0],
                            term[0],
                            -kappa_hat * 2.0 * term[2] + alpha2 * term[0],
                            -kappa_hat * term[3] + term[2] + feedback * term[0],
                            term[3] * 2.0 + term[0],
                            -kappa_hat * term[5] + mu_l * term[2] + delta_m2l * term[0],
                            mu_l * term[5] * 2.0 + m2_l * term[0],
                        ];
                        scale *= h / (k + 1) as f64;
                    }
                }
            }
        }
    }
    Ok([y[0], y[1], mu_l * y[1], y[2], y[4], y[6], y[3], y[5]])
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
fn lincomb<S: HawkesScalar, const N: usize>(base: [S; N], terms: &[(&[S; N], f64)]) -> [S; N] {
    let mut r = base;
    for &(k, c) in terms {
        for i in 0..N {
            r[i] += k[i] * c;
        }
    }
    r
}

/// Accepted primal RK45 step mesh plus optional exact equilibrium tail length.
struct PanelMesh {
    steps: Vec<f64>,
    eq_tail: Option<f64>,
}

/// Primal adaptive Cash–Karp RK45 step-mesh builder for any autonomous N-dimensional real ODE,
/// collapsing stiff relaxed tails into a single exact equilibrium step once stationary.
#[allow(clippy::too_many_arguments)]
fn adaptive_rk45_panel<const N: usize>(
    mut y: [f64; N],
    tau_start: f64,
    panel_len: f64,
    max_step_cap: f64,
    cfg: HawkesRiccatiConfig,
    mut rhs: impl FnMut([f64; N]) -> HResult<[f64; N]>,
    mut is_at_eq: impl FnMut(f64, [f64; N], [f64; N]) -> bool,
    mut apply_eq_tail: impl FnMut([f64; N], f64) -> HResult<[f64; N]>,
) -> HResult<(PanelMesh, [f64; N])> {
    let min_steps = cfg.min_steps_per_panel.max(1);
    let h_max = (panel_len / min_steps as f64).min(max_step_cap.max(1e-12));
    let h_min = 1e-12 * panel_len.min(max_step_cap).max(1e-12);
    let mut h = h_max;
    let mut tau = 0.0;
    let mut steps = Vec::with_capacity(min_steps * 2);
    let mut k1 = rhs(y)?;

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
        if h > rem {
            h = rem;
        }

        let trial = (|| -> HResult<([f64; N], f64, Option<[f64; N]>)> {
            let k2 = rhs(lincomb(y, &[(&k1, h * CK_A21)]))?;
            let k3 = rhs(lincomb(y, &[(&k1, h * CK_A31), (&k2, h * CK_A32)]))?;
            let k4 = rhs(lincomb(
                y,
                &[(&k1, h * CK_A41), (&k2, h * CK_A42), (&k3, h * CK_A43)],
            ))?;
            let k5 = rhs(lincomb(
                y,
                &[
                    (&k1, h * CK_A51),
                    (&k2, h * CK_A52),
                    (&k3, h * CK_A53),
                    (&k4, h * CK_A54),
                ],
            ))?;
            let k6 = rhs(lincomb(
                y,
                &[
                    (&k1, h * CK_A61),
                    (&k2, h * CK_A62),
                    (&k3, h * CK_A63),
                    (&k4, h * CK_A64),
                    (&k5, h * CK_A65),
                ],
            ))?;
            let yn = lincomb(
                y,
                &[
                    (&k1, h * CK_B1),
                    (&k3, h * CK_B3),
                    (&k4, h * CK_B4),
                    (&k6, h * CK_B6),
                ],
            );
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
                err = err.max(ei.abs() / sc);
            }
            if !err.is_finite() {
                return Err(HawkesContagionError::ExplosionOrStripBreach(
                    "non-finite ODE error estimate".into(),
                ));
            }
            if err <= 1.0 {
                // Validate the non-FSAL accepted state against the MGF analyticity strip
                // (including the terminal panel step) and reuse as k1 for the next step.
                let k_next = rhs(yn)?;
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
fn march_rk5_panel<S: HawkesScalar, const N: usize>(
    mut y: [S; N],
    mesh: &PanelMesh,
    mut rhs: impl FnMut([S; N]) -> HResult<[S; N]>,
    mut apply_eq_tail: impl FnMut([S; N], f64) -> HResult<[S; N]>,
) -> HResult<[S; N]> {
    if !mesh.steps.is_empty() {
        let mut k1 = rhs(y)?;
        for &h in &mesh.steps {
            let k2 = rhs(lincomb(y, &[(&k1, h * CK_A21)]))?;
            let k3 = rhs(lincomb(y, &[(&k1, h * CK_A31), (&k2, h * CK_A32)]))?;
            let k4 = rhs(lincomb(
                y,
                &[(&k1, h * CK_A41), (&k2, h * CK_A42), (&k3, h * CK_A43)],
            ))?;
            let k5 = rhs(lincomb(
                y,
                &[
                    (&k1, h * CK_A51),
                    (&k2, h * CK_A52),
                    (&k3, h * CK_A53),
                    (&k4, h * CK_A54),
                ],
            ))?;
            let k6 = rhs(lincomb(
                y,
                &[
                    (&k1, h * CK_A61),
                    (&k2, h * CK_A62),
                    (&k3, h * CK_A63),
                    (&k4, h * CK_A64),
                    (&k5, h * CK_A65),
                ],
            ))?;
            y = lincomb(
                y,
                &[
                    (&k1, h * CK_B1),
                    (&k3, h * CK_B3),
                    (&k4, h * CK_B4),
                    (&k6, h * CK_B6),
                ],
            );
            k1 = rhs(y)?;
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
) -> HResult<HawkesComplex<S>> {
    for _ in 0..2 {
        let (ml, dml) = p
            .loss_distribution
            .mgf_and_deriv(u.c_add(b.c_scale(p.self_excitation)))?;
        let f = b
            .c_scale(-p.mean_reversion)
            .c_add(exp_v.c_mul(ml))
            .c_sub(HawkesComplex::c_one());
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
    let b_eq = polish_complex_equilibrium(p, u, exp_v, HawkesComplex::c_new(st[0], st[1]))?;
    let mut da = b_eq.c_scale(p.mean_reversion * theta_panel);
    if p.ext_arrival_rate.val() > 0.0 || p.ext_excitation.val() > 0.0 {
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

fn apply_multi_eq_tail<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    u: HawkesComplex<S>,
    exp_v: HawkesComplex<S>,
    st: [S; 6],
    rem: f64,
) -> HResult<[S; 6]> {
    let b_eq = polish_complex_equilibrium(p, u, exp_v, HawkesComplex::c_new(st[0], st[1]))?;
    let da_ext = if p.ext_arrival_rate.val() > 0.0 || p.ext_excitation.val() > 0.0 {
        let m_y = p
            .ext_shock_distribution
            .mgf(b_eq.c_scale(p.ext_excitation))?;
        m_y.c_sub(HawkesComplex::c_one())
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
    st: [S; 4],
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
    if p.ext_arrival_rate.val() > 0.0 || p.ext_excitation.val() > 0.0 {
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
    st: [S; 6],
) -> HResult<[S; 6]> {
    let b = HawkesComplex::c_new(st[0], st[1]);
    if !b.c_all_lanes_finite() || b.c_norm_val() > STATE_BLOWUP_LIMIT {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "multi-horizon Riccati B blew up".into(),
        ));
    }
    let m_l = p
        .loss_distribution
        .mgf(u.c_add(b.c_scale(p.self_excitation)))?;
    let db = b
        .c_scale(-p.mean_reversion)
        .c_add(exp_v.c_mul(m_l))
        .c_sub(HawkesComplex::c_one());
    let da_ext = if p.ext_arrival_rate.val() > 0.0 || p.ext_excitation.val() > 0.0 {
        let m_y = p.ext_shock_distribution.mgf(b.c_scale(p.ext_excitation))?;
        m_y.c_sub(HawkesComplex::c_one())
            .c_scale(p.ext_arrival_rate)
    } else {
        HawkesComplex::c_zero()
    };
    if !db.c_all_lanes_finite() || !da_ext.c_all_lanes_finite() {
        return Err(HawkesContagionError::ExplosionOrStripBreach(
            "non-finite multi-horizon RHS".into(),
        ));
    }
    Ok([db.re, db.im, b.re, b.im, da_ext.re, da_ext.im])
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
        let exp_v = v.c_exp();
        let mut st = [w.re, w.im, T::zero(), T::zero()];

        if horizon > 0.0 {
            let p_primal = params.primal();
            let u_p = HawkesComplex::c_new(u.re.val(), u.im.val());
            let ev_p = HawkesComplex::c_new(exp_v.re.val(), exp_v.im.val());
            let b0_p = HawkesComplex::c_new(w.re.val(), w.im.val());
            let mut st_p = [w.re.val(), w.im.val(), 0.0, 0.0];
            let step_rate = initial_complex_jacobian_scale(&p_primal, u_p, ev_p, b0_p);
            let h_cap = 0.04 / step_rate;
            let mut tau_start = 0.0;
            for (t_a, t_b, theta_panel) in params.baseline.segments_up_to(horizon).into_iter().rev()
            {
                let len = t_b - t_a;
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
                    |y| riccati_rhs_single_vec(params, theta_panel, u, exp_v, y),
                    |y, rem| apply_single_eq_tail(params, theta_panel, u, exp_v, y, rem),
                )?;
                tau_start += len;
            }
        }

        let b = HawkesComplex::new(st[0], st[1]);
        let a = HawkesComplex::new(st[2], st[3]);
        let log_transform = a.c_add(b.c_scale(params.initial_intensity));
        if !log_transform.c_all_lanes_finite() || log_transform.re.val() > 650.0 {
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
    let mut pts = Vec::with_capacity(horizons.len() * (knots.len() + 2) + 1);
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
    let tol = 1e-12 * pts.last().copied().unwrap_or(1.0).max(1.0);
    let mut out = Vec::with_capacity(pts.len());
    for x in pts {
        if out.last().is_none_or(|&prev| x - prev > tol) {
            out.push(x);
        }
    }
    out
}

#[inline]
fn lookup_tau_idx(grid: &[f64], target: f64) -> usize {
    let idx = grid.partition_point(|&x| x < target);
    if idx == 0 {
        0
    } else if idx >= grid.len() {
        grid.len() - 1
    } else if (grid[idx] - target).abs() <= (target - grid[idx - 1]).abs() {
        idx
    } else {
        idx - 1
    }
}

/// Evaluate $\mathbb{E}[e^{u L_{t_k} + v N_{t_k}}]$ at all `horizons` in ONE ODE sweep
/// using the exact $I_B(\tau) = \int_0^\tau B(s)\,ds$ decomposition for piecewise-constant $\theta(t)$.
fn solve_riccati_multi_horizon<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    p_primal: &HawkesContagionParams<f64>,
    horizons: &[f64],
    tau_grid: &[f64],
    u: HawkesComplex<S>,
    exp_v: HawkesComplex<S>,
    cfg: HawkesRiccatiConfig,
) -> HResult<Vec<HawkesComplex<S>>> {
    let mut st = [S::zero(); 6];
    let mut st_p = [0.0_f64; 6];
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
        let len = w[1] - w[0];
        let (mesh, next_p) = adaptive_rk45_panel(
            st_p,
            w[0],
            len,
            h_cap,
            cfg,
            |y| riccati_rhs_multi_vec(p_primal, u_p, ev_p, y),
            |tau_el, y, k1| {
                complex_riccati_at_eq(
                    p_primal,
                    u_p,
                    ev_p,
                    tau_el,
                    HawkesComplex::c_new(y[0], y[1]),
                    HawkesComplex::c_new(k1[0], k1[1]),
                )
            },
            |y, rem| apply_multi_eq_tail(p_primal, u_p, ev_p, y, rem),
        )?;
        st_p = next_p;
        st = march_rk5_panel(
            st,
            &mesh,
            |y| riccati_rhs_multi_vec(p, u, exp_v, y),
            |y, rem| apply_multi_eq_tail(p, u, exp_v, y, rem),
        )?;
        b_tab.push(HawkesComplex::c_new(st[0], st[1]));
        ib_tab.push(HawkesComplex::c_new(st[2], st[3]));
        ae_tab.push(HawkesComplex::c_new(st[4], st[5]));
    }

    let mut out = Vec::with_capacity(horizons.len());
    for &t in horizons {
        if t <= 0.0 {
            out.push(HawkesComplex::c_one());
            continue;
        }
        let it = lookup_tau_idx(tau_grid, t);
        let mut a_base = HawkesComplex::c_zero();
        for (seg_a, seg_b, theta_r) in p.baseline.segments_up_to(t) {
            let i_hi = lookup_tau_idx(tau_grid, t - seg_a);
            let i_lo = lookup_tau_idx(tau_grid, t - seg_b);
            a_base = a_base.c_add(
                ib_tab[i_hi]
                    .c_sub(ib_tab[i_lo])
                    .c_scale(p.mean_reversion * theta_r),
            );
        }
        let log_phi = a_base
            .c_add(ae_tab[it])
            .c_add(b_tab[it].c_scale(p.initial_intensity));
        if !log_phi.c_all_lanes_finite() || log_phi.re.val() > 650.0 {
            return Err(HawkesContagionError::ExplosionOrStripBreach(
                "multi-horizon exponent overflow".into(),
            ));
        }
        out.push(log_phi.c_exp());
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

#[inline]
fn linear_ib0<S: HawkesScalar>(kappa: S, tau: f64) -> S {
    let kt = kappa * tau;
    if kt.val().abs() < 1e-4 {
        let (mut poly, mut pow) = (S::from_f64(0.5), S::from_f64(0.5));
        for k in 3..=10usize {
            pow *= -kt / k as f64;
            poly += pow;
        }
        -poly * (tau * tau)
    } else {
        -(S::from_f64(tau) + (-kt).exp_m1() / kappa) / kappa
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
    let has_ext = p.ext_arrival_rate.val() > 0.0 || p.ext_excitation.val() > 0.0;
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
        let mut a_base = S::zero();
        for (seg_a, seg_b, theta_r) in p.baseline.segments_up_to(t) {
            a_base +=
                kappa * theta_r * (linear_ib0(kappa, t - seg_a) - linear_ib0(kappa, t - seg_b));
        }
        let neg_lam_base = a_base + linear_b0(kappa, t) * p.initial_intensity;
        let log_p0 = neg_lam_base + c_ext_by_date[idx][0];
        lam_base_by_date.push(-neg_lam_base);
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

/// Exact zero-default atom $p_0(t_k) = \mathbb{P}(N_{t_k} = 0) = \mathbb{P}(L_{t_k} = 0)$ ($e^v = 0$).
fn zero_default_probs_multi<S: HawkesScalar>(
    p: &HawkesContagionParams<S>,
    horizons: &[f64],
) -> HResult<Vec<S>> {
    Ok(zero_self_cumulants_multi(p, horizons, 0)?.p0_by_date)
}
