//! Normal Inverse Gaussian (`NIG`), Self-Decomposable Sato Additive Processes (`SatoSSD`),
//! Carr–Wu Leveraged Time-Changed Lévy Processes (`TCLP`: `CGMY-CIR`, `NIG-CIR`, `VG-CIR`,
//! `Kou-CIR`), Moment-Certified Lévy COS, Joint Multi-Slice Surface IFT Calibration, and
//! Multi-Period `PROJ` / `CTMC-BPROJ` Exotic Valuation.
//!
//! Implements:
//! - Barndorff-Nielsen (1997), *Normal Inverse Gaussian Distributions and Stochastic Volatility
//!   Modelling*, Scandinavian Journal of Statistics 24(1), 1–13 ([`NormalInverseGaussian`]).
//! - Carr, Geman, Madan & Yor (2007), *Self-Decomposability and Option Pricing*, Mathematical
//!   Finance 17(1), 31–57 ([`SatoProcess`]).
//! - Carr & Wu (2004), *Time-Changed Lévy Processes and Option Pricing*, Journal of Financial
//!   Economics 71(1), 113–141 ([`TimeChangedLevy`], Little-Heston-Trap complex Riccati Laplace
//!   transform, exact degree-4 Taylor-ring cumulant propagation, and removable-singularity
//!   $\xi \to 0^+$ series).
//! - Junike & Pankrashkin (2022), *Precise Option Pricing by the COS Method — How to Choose the
//!   Truncation Range*, Applied Mathematics and Computation 421, 126935 (moment-certified COS
//!   bounds with 8-lane `F64x8` SIMD frequency batching).
//! - Joint multi-slice vega-weighted Levenberg–Marquardt calibration with exact 2nd-order
//!   optimality Implicit Function Theorem (IFT) sensitivities assembled via `Dual2<P>` COS strips.
//! - Multi-period inhomogeneous Sato cubic B-spline `BPROJ`, `APROJ` (with $O(K\log K)$ Type-1
//!   Gaussian NUFFT), and forward-start/cliquet engines, plus Lo–Skindilias $M_v$-state `sinh`
//!   CIR `CTMC-BPROJ` barrier/Bermudan and forward-start/cliquet engines for `TimeChangedLevy`.

pub mod calibration_and_exotics;
pub mod nig_and_sato;
pub mod tclp_cir;

pub use calibration_and_exotics::*;
pub use nig_and_sato::*;
pub use tclp_cir::*;

use crate::fft::radix2_fft_in_place;
use crate::{
    BlackScholesLevy, CgmyProcess, KouJumpDiffusion, LevyComponent, LevyModel, LevyProjError,
    MertonJumpDiffusion, QlError, VarianceGamma,
};
use core::simd::Select;
use core::simd::Simd;
use core::simd::prelude::{SimdFloat, SimdPartialEq, SimdPartialOrd};
use ql_ad::{F64x8, Real, SimdReal};
use ql_instruments::OptionType;
use ql_vol::gamma_real;
use std::simd::StdFloat;

/// 5-point Gauss–Legendre nodes mapped onto $[0, 1]$.
pub(crate) const GL5_UNIT_NODES: [f64; 5] = [
    0.046_910_077_030_668_004,
    0.230_765_344_947_158_45,
    0.5,
    0.769_234_655_052_841_5,
    0.953_089_922_969_332,
];

/// 5-point Gauss–Legendre weights mapped onto $[0, 1]$.
pub(crate) const GL5_UNIT_WEIGHTS: [f64; 5] = [
    0.118_463_442_528_094_54,
    0.239_314_335_249_683_24,
    0.284_444_444_444_444_44,
    0.239_314_335_249_683_24,
    0.118_463_442_528_094_54,
];

/// Typed error enum for NIG, Sato, TCLP, moment-certified COS, IFT surface calibration,
/// and multi-period `PROJ` / `CTMC-BPROJ` exotic valuation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimeChangedSatoError {
    /// Invalid contract, grid, strike, expiry, or configuration parameter.
    InvalidInput(&'static str),
    /// Invalid stochastic process or CIR clock parameter domain.
    InvalidModel(&'static str),
    /// Requested exponential moment lies outside the process's certified strip of analyticity.
    MomentStripViolated(&'static str),
    /// Non-finite intermediate transform, singular linear system, or numerical breakdown.
    NumericalFailure(&'static str),
    /// Multi-slice surface calibration failed to converge or encountered a singular optimality system.
    CalibrationFailed(&'static str),
}

impl From<&'static str> for TimeChangedSatoError {
    fn from(msg: &'static str) -> Self {
        Self::InvalidModel(msg)
    }
}

impl From<QlError> for TimeChangedSatoError {
    fn from(err: QlError) -> Self {
        match err {
            QlError::InvalidArgument(msg) => Self::InvalidInput(msg),
        }
    }
}

impl From<LevyProjError> for TimeChangedSatoError {
    fn from(err: LevyProjError) -> Self {
        match err {
            LevyProjError::InvalidInput(msg) => Self::InvalidInput(msg),
            LevyProjError::InvalidModel(msg) => Self::InvalidModel(msg),
            LevyProjError::NumericalFailure(msg) => Self::NumericalFailure(msg),
        }
    }
}

impl std::fmt::Display for TimeChangedSatoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::InvalidModel(msg) => write!(f, "invalid model: {msg}"),
            Self::MomentStripViolated(msg) => write!(f, "moment strip violated: {msg}"),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
            Self::CalibrationFailed(msg) => write!(f, "calibration failed: {msg}"),
        }
    }
}

impl std::error::Error for TimeChangedSatoError {}

// ============================================================================
// 1. Generic Complex Arithmetic Cx<T>
// ============================================================================

/// Generic complex scalar $(re + i\,im)$ over [`ql_ad::Real`] with Smith's division,
/// right-half-plane cancellation-free principal square root, and smooth AD `atan2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cx<T: Real> {
    pub(crate) re: T,
    pub(crate) im: T,
}

impl<T: Real> Cx<T> {
    #[inline]
    pub(crate) fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
    #[inline]
    pub(crate) fn zero() -> Self {
        Self {
            re: T::zero(),
            im: T::zero(),
        }
    }
    #[inline]
    pub(crate) fn one() -> Self {
        Self {
            re: T::one(),
            im: T::zero(),
        }
    }
    #[inline]
    pub(crate) fn from_real(re: T) -> Self {
        Self { re, im: T::zero() }
    }
    #[inline]
    pub(crate) fn all_lanes_finite(self) -> bool {
        self.re.all_lanes_finite() && self.im.all_lanes_finite()
    }
    #[inline]
    pub(crate) fn abs_val(self) -> f64 {
        self.re.val().hypot(self.im.val())
    }
    #[inline]
    pub(crate) fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
    #[inline]
    pub(crate) fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
    #[inline]
    pub(crate) fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
    #[inline]
    pub(crate) fn scale(self, s: T) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
    #[inline]
    pub(crate) fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    #[inline]
    pub(crate) fn div(self, o: Self) -> Self {
        if o.re.val().abs() >= o.im.val().abs() {
            let r = o.im / o.re;
            let denom = o.re + o.im * r;
            Self {
                re: (self.re + self.im * r) / denom,
                im: (self.im - self.re * r) / denom,
            }
        } else {
            let r = o.re / o.im;
            let denom = o.im + o.re * r;
            Self {
                re: (self.re * r + self.im) / denom,
                im: (self.im * r - self.re) / denom,
            }
        }
    }
    #[inline]
    pub(crate) fn sqrt(self) -> Self {
        let ax = self.re.val().abs();
        let ay = self.im.val().abs();
        let scale = ax.max(ay);
        if scale == 0.0 {
            return Self::zero();
        }
        let inv = 1.0 / scale;
        let xr = self.re * inv;
        let yi = self.im * inv;
        let r = (xr * xr + yi * yi).sqrt();
        let root_scale = scale.sqrt();
        if self.re.val() >= 0.0 {
            let sr = ((r + xr) * 0.5).sqrt();
            let si = yi / (sr * 2.0);
            Self {
                re: sr * root_scale,
                im: si * root_scale,
            }
        } else {
            let mag_i = ((r - xr) * 0.5).sqrt();
            let si = if self.im.val() >= 0.0 { mag_i } else { -mag_i };
            let sr = yi / (si * 2.0);
            Self {
                re: sr * root_scale,
                im: si * root_scale,
            }
        }
    }
    #[inline]
    pub(crate) fn exp(self) -> Self {
        let amp = self.re.exp();
        Self {
            re: amp * self.im.cos(),
            im: amp * self.im.sin(),
        }
    }
    #[inline]
    pub(crate) fn ln(self) -> Self {
        let ax = self.re.val().abs();
        let ay = self.im.val().abs();
        let scale = ax.max(ay);
        let re = if scale == 0.0 {
            T::from_f64(f64::NEG_INFINITY)
        } else {
            let inv = 1.0 / scale;
            let xr = self.re * inv;
            let yi = self.im * inv;
            T::from_f64(scale.ln()) + (xr * xr + yi * yi).ln() * 0.5
        };
        let im = if ax >= ay && ax > 0.0 {
            let base = (self.im / self.re).atan();
            if self.re.val() > 0.0 {
                base
            } else if self.im.val() >= 0.0 {
                base + std::f64::consts::PI
            } else {
                base - std::f64::consts::PI
            }
        } else if ay > 0.0 {
            let base = -(self.re / self.im).atan();
            if self.im.val() > 0.0 {
                base + std::f64::consts::FRAC_PI_2
            } else {
                base - std::f64::consts::FRAC_PI_2
            }
        } else {
            T::zero()
        };
        Self { re, im }
    }
    #[inline]
    pub(crate) fn phi1(self) -> Self {
        if self.abs_val() < 0.05 {
            let neg_z = self.neg();
            let mut sum = Self::from_real(T::from_f64(1.0 / 17.0));
            for m in (1..=16).rev() {
                sum = Self::from_real(T::one())
                    .add(neg_z.mul(sum))
                    .scale(T::from_f64(1.0 / m as f64));
            }
            sum
        } else {
            Self::one().sub(self.neg().exp()).div(self)
        }
    }
    #[inline]
    pub(crate) fn phi2(self) -> Self {
        if self.abs_val() < 0.05 {
            let neg_z = self.neg();
            let mut sum = Self::from_real(T::from_f64(1.0 / 18.0));
            for m in (2..=17).rev() {
                sum = Self::from_real(T::one())
                    .add(neg_z.mul(sum))
                    .scale(T::from_f64(1.0 / m as f64));
            }
            sum
        } else {
            let num = self.neg().exp().sub(Self::one()).add(self);
            num.div(self.mul(self))
        }
    }
}

// ============================================================================
// 2. Degree-4 Truncated Taylor Ring Jet4<T> = T[w] / (w^5)
// ============================================================================

/// Truncated degree-4 formal power series $\sum_{k=0}^4 c_k w^k \in T[w]/(w^5)$ for exact,
/// finite-difference-free analytical cumulant propagation in `<T: Real>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Jet4<T: Real> {
    pub(crate) c: [T; 5],
}

impl<T: Real> Jet4<T> {
    #[inline]
    pub(crate) fn constant(v: T) -> Self {
        Self {
            c: [v, T::zero(), T::zero(), T::zero(), T::zero()],
        }
    }
    #[inline]
    pub(crate) fn from_coeffs(c: [T; 5]) -> Self {
        Self { c }
    }
    #[inline]
    pub(crate) fn all_lanes_finite(self) -> bool {
        self.c.iter().all(|x| x.all_lanes_finite())
    }
    #[inline]
    pub(crate) fn add(self, o: Self) -> Self {
        Self {
            c: [
                self.c[0] + o.c[0],
                self.c[1] + o.c[1],
                self.c[2] + o.c[2],
                self.c[3] + o.c[3],
                self.c[4] + o.c[4],
            ],
        }
    }
    #[inline]
    pub(crate) fn sub(self, o: Self) -> Self {
        Self {
            c: [
                self.c[0] - o.c[0],
                self.c[1] - o.c[1],
                self.c[2] - o.c[2],
                self.c[3] - o.c[3],
                self.c[4] - o.c[4],
            ],
        }
    }
    #[inline]
    pub(crate) fn neg(self) -> Self {
        Self {
            c: [-self.c[0], -self.c[1], -self.c[2], -self.c[3], -self.c[4]],
        }
    }
    #[inline]
    pub(crate) fn scale(self, s: T) -> Self {
        Self {
            c: [
                self.c[0] * s,
                self.c[1] * s,
                self.c[2] * s,
                self.c[3] * s,
                self.c[4] * s,
            ],
        }
    }
    #[inline]
    pub(crate) fn mul(self, o: Self) -> Self {
        let (a, b) = (self.c, o.c);
        Self {
            c: [
                a[0] * b[0],
                a[0] * b[1] + a[1] * b[0],
                a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
                a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0],
                a[0] * b[4] + a[1] * b[3] + a[2] * b[2] + a[3] * b[1] + a[4] * b[0],
            ],
        }
    }
    #[inline]
    pub(crate) fn div(self, o: Self) -> Self {
        let (a, b) = (self.c, o.c);
        let inv_b0 = T::one() / b[0];
        let c0 = a[0] * inv_b0;
        let c1 = (a[1] - b[1] * c0) * inv_b0;
        let c2 = (a[2] - b[1] * c1 - b[2] * c0) * inv_b0;
        let c3 = (a[3] - b[1] * c2 - b[2] * c1 - b[3] * c0) * inv_b0;
        let c4 = (a[4] - b[1] * c3 - b[2] * c2 - b[3] * c1 - b[4] * c0) * inv_b0;
        Self {
            c: [c0, c1, c2, c3, c4],
        }
    }
    #[inline]
    pub(crate) fn sqrt(self) -> Self {
        let a = self.c;
        let s0 = a[0].sqrt();
        let inv2 = T::from_f64(0.5) / s0;
        let s1 = a[1] * inv2;
        let s2 = (a[2] - s1 * s1) * inv2;
        let s3 = (a[3] - s1 * s2 * 2.0) * inv2;
        let s4 = (a[4] - s1 * s3 * 2.0 - s2 * s2) * inv2;
        Self {
            c: [s0, s1, s2, s3, s4],
        }
    }
    #[inline]
    pub(crate) fn exp(self) -> Self {
        let a = self.c;
        let e0 = a[0].exp();
        let e1 = a[1] * e0;
        let e2 = (a[1] * e1 + a[2] * e0 * 2.0) * 0.5;
        let e3 = (a[1] * e2 + a[2] * e1 * 2.0 + a[3] * e0 * 3.0) * (1.0 / 3.0);
        let e4 = (a[1] * e3 + a[2] * e2 * 2.0 + a[3] * e1 * 3.0 + a[4] * e0 * 4.0) * 0.25;
        Self {
            c: [e0, e1, e2, e3, e4],
        }
    }
    #[inline]
    pub(crate) fn phi1(self) -> Self {
        if self.c[0].val().abs() < 0.05 {
            let neg_z = self.neg();
            let mut sum = Self::constant(T::from_f64(1.0 / 17.0));
            for m in (1..=16).rev() {
                sum = Self::constant(T::one())
                    .add(neg_z.mul(sum))
                    .scale(T::from_f64(1.0 / m as f64));
            }
            sum
        } else {
            let e = self.neg().exp();
            Self::from_coeffs([-(-self.c[0]).exp_m1(), -e.c[1], -e.c[2], -e.c[3], -e.c[4]])
                .div(self)
        }
    }
    #[inline]
    pub(crate) fn phi2(self) -> Self {
        if self.c[0].val().abs() < 0.05 {
            let neg_z = self.neg();
            let mut sum = Self::constant(T::from_f64(1.0 / 18.0));
            for m in (2..=17).rev() {
                sum = Self::constant(T::one())
                    .add(neg_z.mul(sum))
                    .scale(T::from_f64(1.0 / m as f64));
            }
            sum
        } else {
            let e = self.neg().exp();
            Self::from_coeffs([
                (-self.c[0]).exp_m1() + self.c[0],
                e.c[1] + self.c[1],
                e.c[2] + self.c[2],
                e.c[3] + self.c[3],
                e.c[4] + self.c[4],
            ])
            .div(self.mul(self))
        }
    }
}

// ============================================================================
// 3. Exact Unit-Time Raw Cumulants (kappa_1, kappa_2, kappa_3, kappa_4)
// ============================================================================

/// Extract exact uncompensated unit-time cumulants $(\kappa_1, \kappa_2, \kappa_3, \kappa_4)$ of
/// any [`LevyModel`] `L` (excluding deterministic carry $r - q$ and martingale compensator $\omega_L$).
///
/// $(\kappa_1, \kappa_2, \kappa_4)$ come directly from [`LevyModel::cumulants`]; $\kappa_3$ uses
/// an exact pure-Gaussian short-circuit or an analytic 32-point Cauchy-circle contour integral of
/// $K(w) = \psi(-iw)$ strictly inside the model's certified exponential-moment strip (zero finite
/// differences; $O(4^{-29}) \approx 10^{-17}$ truncation error across `f64`, `Dual`, `Dual2`, and `TapeVar`).
pub(crate) fn levy_unit_raw_cumulants<T: Real, L: LevyModel<T>>(
    model: &L,
) -> Result<(T, T, T, T), TimeChangedSatoError> {
    if model.exponential_moment_is_finite(1.0)? == Some(false) {
        return Err(TimeChangedSatoError::MomentStripViolated(
            "Levy model lacks finite first exponential stock moment",
        ));
    }
    let comp = model.martingale_compensator();
    let (c1_total, c2, c4) = model.cumulants(T::zero(), T::zero(), T::one());
    if ![comp, c1_total, c2, c4]
        .iter()
        .all(|x| x.all_lanes_finite())
    {
        return Err(TimeChangedSatoError::InvalidModel(
            "non-finite unit Levy cumulants",
        ));
    }
    let k1 = c1_total - comp;
    if model.gaussian_diffusion_vol().is_some() {
        return Ok((k1, c2, T::zero(), c4));
    }

    // Locate an analytic Cauchy circle radius R <= 0.25 * R_strip strictly inside the moment strip.
    let mut radius = 0.5_f64;
    let mut found = false;
    for _ in 0..20 {
        let pos_ok = model.exponential_moment_is_finite(4.0 * radius)? != Some(false);
        let neg_ok = model.exponential_moment_is_finite(-4.0 * radius)? != Some(false);
        if pos_ok && neg_ok {
            let (pr, pi) = model.char_exponent_shifted(T::zero(), T::from_f64(radius));
            let (nr, ni) = model.char_exponent_shifted(T::zero(), T::from_f64(-radius));
            if pr.all_lanes_finite()
                && pi.all_lanes_finite()
                && nr.all_lanes_finite()
                && ni.all_lanes_finite()
            {
                found = true;
                break;
            }
        }
        radius *= 0.5;
    }
    if !found {
        return Err(TimeChangedSatoError::MomentStripViolated(
            "cannot find analytic strip radius for Cauchy cumulant extraction",
        ));
    }

    const N_CAUCHY: usize = 32;
    let mut sum = T::zero();
    for k in 0..N_CAUCHY {
        let theta = std::f64::consts::TAU * (k as f64) / (N_CAUCHY as f64);
        let u = T::from_f64(radius * theta.sin());
        let beta = T::from_f64(radius * theta.cos());
        let (re_k, im_k) = model.char_exponent_shifted(u, beta);
        let (s3, c3) = (3.0 * theta).sin_cos();
        sum += re_k * c3 + im_k * s3;
    }
    let k3 = sum * (6.0 / (N_CAUCHY as f64 * radius * radius * radius));
    if !k3.all_lanes_finite() {
        return Err(TimeChangedSatoError::NumericalFailure(
            "non-finite Cauchy third cumulant",
        ));
    }
    Ok((k1, c2, k3, c4))
}

// ============================================================================
// 4. 8-Lane Portable SIMD (F64x8) Transcendentals & Complex Arithmetic
// ============================================================================

/// 8-lane `F64x8` simultaneous `sin_cos` using 120-bit Cody–Waite range reduction.
#[inline]
pub(crate) fn simd_sin_cos(x: F64x8) -> (F64x8, F64x8) {
    if x.abs().simd_gt(F64x8::splat(1.0e6)).any() {
        let arr = x.to_array();
        let mut s_arr = [0.0_f64; 8];
        let mut c_arr = [0.0_f64; 8];
        for i in 0..8 {
            let (s, c) = arr[i].sin_cos();
            s_arr[i] = s;
            c_arr[i] = c;
        }
        return (F64x8::from_array(s_arr), F64x8::from_array(c_arr));
    }
    const PIO2_1: f64 = 1.570_796_326_734_125_6;
    const PIO2_2: f64 = 6.077_100_506_303_966e-11;
    const PIO2_3: f64 = 2.022_266_248_795_950_6e-21;

    let kf = StdFloat::round(x * F64x8::splat(std::f64::consts::FRAC_2_PI));
    let r =
        ((x - kf * F64x8::splat(PIO2_1)) - kf * F64x8::splat(PIO2_2)) - kf * F64x8::splat(PIO2_3);
    let r2 = r * r;

    let mut sp = F64x8::splat(1.0 / 6_227_020_800.0);
    sp = sp * r2 + F64x8::splat(-1.0 / 39_916_800.0);
    sp = sp * r2 + F64x8::splat(1.0 / 362_880.0);
    sp = sp * r2 + F64x8::splat(-1.0 / 5_040.0);
    sp = sp * r2 + F64x8::splat(1.0 / 120.0);
    sp = sp * r2 + F64x8::splat(-1.0 / 6.0);
    let s = r + r * r2 * sp;

    let mut cp = F64x8::splat(-1.0 / 87_178_291_200.0);
    cp = cp * r2 + F64x8::splat(1.0 / 479_001_600.0);
    cp = cp * r2 + F64x8::splat(-1.0 / 3_628_800.0);
    cp = cp * r2 + F64x8::splat(1.0 / 40_320.0);
    cp = cp * r2 + F64x8::splat(-1.0 / 720.0);
    cp = cp * r2 + F64x8::splat(1.0 / 24.0);
    cp = cp * r2 + F64x8::splat(-0.5);
    let c = F64x8::splat(1.0) + r2 * cp;

    let ki: Simd<i64, 8> = kf.cast();
    let q = ki & Simd::splat(3);
    let swap = (q & Simd::splat(1)).simd_ne(Simd::splat(0));
    let neg_s = (q & Simd::splat(2)).simd_ne(Simd::splat(0));
    let neg_c = (q.simd_eq(Simd::splat(1))) | (q.simd_eq(Simd::splat(2)));

    let s_raw = swap.select(c, s);
    let c_raw = swap.select(s, c);
    (neg_s.select(-s_raw, s_raw), neg_c.select(-c_raw, c_raw))
}

#[inline]
pub(crate) fn simd_atan(x: F64x8) -> F64x8 {
    const TAN_PI_12: f64 = 0.267_949_192_431_122_7;
    const TAN_5PI_12: f64 = 3.732_050_807_568_877;
    const SQRT3: f64 = 1.732_050_807_568_877_2;

    let one = F64x8::splat(1.0);
    let sqrt3 = F64x8::splat(SQRT3);
    let ax = x.abs();
    let r0 = ax.simd_le(F64x8::splat(TAN_PI_12));
    let r1 = ax.simd_le(one);
    let r2 = ax.simd_le(F64x8::splat(TAN_5PI_12));

    let y1 = (ax * sqrt3 - one) / (ax + sqrt3);
    let y2 = (ax - sqrt3) / (one + sqrt3 * ax);
    let y3 = -one / ax.simd_max(one);
    let y = r0.select(ax, r1.select(y1, r2.select(y2, y3)));
    let off = r0.select(
        F64x8::splat(0.0),
        r1.select(
            F64x8::splat(std::f64::consts::FRAC_PI_6),
            r2.select(
                F64x8::splat(std::f64::consts::FRAC_PI_3),
                F64x8::splat(std::f64::consts::FRAC_PI_2),
            ),
        ),
    );
    let y2 = y * y;
    let mut poly = F64x8::splat(1.0 / 25.0);
    for (sign, denom) in [
        (-1.0, 23.0),
        (1.0, 21.0),
        (-1.0, 19.0),
        (1.0, 17.0),
        (-1.0, 15.0),
        (1.0, 13.0),
        (-1.0, 11.0),
        (1.0, 9.0),
        (-1.0, 7.0),
        (1.0, 5.0),
        (-1.0, 3.0),
    ] {
        poly = poly * y2 + F64x8::splat(sign / denom);
    }
    let mag = off + (y + y * y2 * poly);
    x.is_sign_negative().select(-mag, mag)
}

#[inline]
pub(crate) fn simd_atan2(y: F64x8, x: F64x8) -> F64x8 {
    let zero = F64x8::splat(0.0);
    let pi = F64x8::splat(std::f64::consts::PI);
    let half_pi = F64x8::splat(std::f64::consts::FRAC_PI_2);
    let x_dom = x.abs().simd_ge(y.abs());
    let safe_x = x_dom.select(x, F64x8::splat(1.0));
    let safe_y = x_dom.select(F64x8::splat(1.0), y);

    let base_x = simd_atan(y / safe_x);
    let adj_x = x
        .simd_gt(zero)
        .select(base_x, y.simd_ge(zero).select(base_x + pi, base_x - pi));
    let base_y = -simd_atan(x / safe_y);
    let adj_y = y.simd_gt(zero).select(base_y + half_pi, base_y - half_pi);
    (x.simd_eq(zero) & y.simd_eq(zero)).select(zero, x_dom.select(adj_x, adj_y))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SimdCx {
    pub(crate) re: F64x8,
    pub(crate) im: F64x8,
}

impl SimdCx {
    #[inline]
    pub(crate) fn new(re: F64x8, im: F64x8) -> Self {
        Self { re, im }
    }
    #[inline]
    pub(crate) fn splat(re: f64, im: f64) -> Self {
        Self {
            re: F64x8::splat(re),
            im: F64x8::splat(im),
        }
    }
    #[inline]
    pub(crate) fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
    #[inline]
    pub(crate) fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
    #[inline]
    pub(crate) fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
    #[inline]
    pub(crate) fn scale(self, s: F64x8) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
    #[inline]
    pub(crate) fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    #[inline]
    pub(crate) fn div(self, o: Self) -> Self {
        let use_re = o.re.abs().simd_ge(o.im.abs());
        let safe_re = use_re.select(o.re, F64x8::splat(1.0));
        let safe_im = use_re.select(F64x8::splat(1.0), o.im);
        let r1 = o.im / safe_re;
        let d1 = safe_re + o.im * r1;
        let r2 = o.re / safe_im;
        let d2 = safe_im + o.re * r2;
        Self {
            re: use_re.select((self.re + self.im * r1) / d1, (self.re * r2 + self.im) / d2),
            im: use_re.select((self.im - self.re * r1) / d1, (self.im * r2 - self.re) / d2),
        }
    }
    #[inline]
    pub(crate) fn abs(self) -> F64x8 {
        let scale = self.re.abs().simd_max(self.im.abs());
        let zero = F64x8::splat(0.0);
        let is_zero = scale.simd_eq(zero);
        let safe_scale = is_zero.select(F64x8::splat(1.0), scale);
        let (xr, yi) = (self.re / safe_scale, self.im / safe_scale);
        is_zero.select(
            zero,
            safe_scale * <F64x8 as SimdReal>::sqrt(xr * xr + yi * yi),
        )
    }
    #[inline]
    pub(crate) fn sqrt(self) -> Self {
        let zero = F64x8::splat(0.0);
        let half = F64x8::splat(0.5);
        let two = F64x8::splat(2.0);
        let scale = self.re.abs().simd_max(self.im.abs());
        let is_zero = scale.simd_eq(zero);
        let safe_scale = is_zero.select(F64x8::splat(1.0), scale);
        let (xr, yi) = (self.re / safe_scale, self.im / safe_scale);
        let r = <F64x8 as SimdReal>::sqrt(xr * xr + yi * yi);
        let root_scale = <F64x8 as SimdReal>::sqrt(safe_scale);

        let re_ge = self.re.simd_ge(zero);
        let sr_pos = <F64x8 as SimdReal>::sqrt(((r + xr) * half).simd_max(zero));
        let si_pos = yi / (two * sr_pos.simd_eq(zero).select(F64x8::splat(1.0), sr_pos));

        let mag_i = <F64x8 as SimdReal>::sqrt(((r - xr) * half).simd_max(zero));
        let si_neg = self.im.simd_ge(zero).select(mag_i, -mag_i);
        let sr_neg = yi / (two * si_neg.simd_eq(zero).select(F64x8::splat(1.0), si_neg));

        Self {
            re: is_zero.select(zero, re_ge.select(sr_pos, sr_neg) * root_scale),
            im: is_zero.select(zero, re_ge.select(si_pos, si_neg) * root_scale),
        }
    }
    #[inline]
    pub(crate) fn exp(self) -> Self {
        let amp = <F64x8 as SimdReal>::exp(self.re);
        let (s, c) = simd_sin_cos(self.im);
        Self {
            re: amp * c,
            im: amp * s,
        }
    }
    #[inline]
    pub(crate) fn ln(self) -> Self {
        let scale = self.re.abs().simd_max(self.im.abs());
        let safe_scale = scale
            .simd_eq(F64x8::splat(0.0))
            .select(F64x8::splat(1.0), scale);
        let (xr, yi) = (self.re / safe_scale, self.im / safe_scale);
        Self {
            re: <F64x8 as SimdReal>::ln(safe_scale)
                + F64x8::splat(0.5) * <F64x8 as SimdReal>::ln(xr * xr + yi * yi),
            im: simd_atan2(self.im, self.re),
        }
    }
    #[inline]
    pub(crate) fn select(mask: core::simd::Mask<i64, 8>, a: Self, b: Self) -> Self {
        Self {
            re: mask.select(a.re, b.re),
            im: mask.select(a.im, b.im),
        }
    }
    #[inline]
    pub(crate) fn one_minus_exp_neg(self) -> Self {
        let small = self.abs().simd_lt(F64x8::splat(0.05));
        let direct = Self::splat(1.0, 0.0).sub(self.neg().exp());
        if !small.any() {
            return direct;
        }
        let neg_z = self.neg();
        let mut sum = Self::splat(1.0 / 17.0, 0.0);
        for m in (1..=16).rev() {
            sum = Self::splat(1.0, 0.0)
                .add(neg_z.mul(sum))
                .scale(F64x8::splat(1.0 / m as f64));
        }
        Self::select(small, self.mul(sum), direct)
    }
}

/// 8-lane `F64x8` characteristic exponent evaluator for primal `f64` COS hot loops.
pub(crate) trait LevySimdCharExponent: LevyModel<f64> {
    fn char_exponent_simd(&self, u: F64x8) -> (F64x8, F64x8);
}

impl<L: LevyModel<f64>> LevySimdCharExponent for L {
    default fn char_exponent_simd(&self, u: F64x8) -> (F64x8, F64x8) {
        let arr = u.to_array();
        let (mut re, mut im) = ([0.0_f64; 8], [0.0_f64; 8]);
        for i in 0..8 {
            let (r, m) = self.char_exponent(arr[i]);
            re[i] = r;
            im[i] = m;
        }
        (F64x8::from_array(re), F64x8::from_array(im))
    }
}

impl LevySimdCharExponent for BlackScholesLevy<f64> {
    #[inline]
    fn char_exponent_simd(&self, u: F64x8) -> (F64x8, F64x8) {
        (
            F64x8::splat(-0.5 * self.sigma * self.sigma) * u * u,
            F64x8::splat(0.0),
        )
    }
}

impl LevySimdCharExponent for NormalInverseGaussian<f64> {
    #[inline]
    fn char_exponent_simd(&self, u: F64x8) -> (F64x8, F64x8) {
        self.char_exponent_simd_impl(u)
    }
}

impl LevySimdCharExponent for VarianceGamma<f64> {
    #[inline]
    fn char_exponent_simd(&self, u: F64x8) -> (F64x8, F64x8) {
        let cr = F64x8::splat(0.5 * self.sigma * self.sigma) * u * u;
        let ci = F64x8::splat(-self.theta) * u;
        let nu = F64x8::splat(self.nu);
        let (zr, zi) = (nu * cr, nu * ci);
        let small = SimdCx::new(zr, zi).abs().simd_le(F64x8::splat(0.05));
        let (mut sr, mut si) = (F64x8::splat(1.0 / 25.0), F64x8::splat(0.0));
        if small.any() {
            for k in (0..24).rev() {
                let real = sr * zr - si * zi;
                si = sr * zi + si * zr;
                let term = if k % 2 == 0 { 1.0 } else { -1.0 } / (k + 1) as f64;
                sr = real + F64x8::splat(term);
            }
        }
        let safe_nu = small.select(F64x8::splat(1.0), nu);
        let a = F64x8::splat(1.0) + zr;
        let big_re = F64x8::splat(-0.5) * <F64x8 as SimdReal>::ln(a * a + zi * zi) / safe_nu;
        let big_im = -simd_atan(zi / a) / safe_nu;
        (
            small.select(-cr * sr + ci * si, big_re),
            small.select(-cr * si - ci * sr, big_im),
        )
    }
}

impl LevySimdCharExponent for KouJumpDiffusion<f64> {
    #[inline]
    fn char_exponent_simd(&self, u: F64x8) -> (F64x8, F64x8) {
        let u2 = u * u;
        let (e1, e2) = (F64x8::splat(self.eta1), F64x8::splat(self.eta2));
        let (e1_sq, e2_sq) = (e1 * e1, e2 * e2);
        let (p_up, p_dn) = (F64x8::splat(self.p_up), F64x8::splat(1.0 - self.p_up));
        let lam = F64x8::splat(self.lambda_j);
        let (d1, d2) = (e1_sq + u2, e2_sq + u2);
        (
            F64x8::splat(-0.5 * self.sigma * self.sigma) * u2
                + lam * (p_up * e1_sq / d1 + p_dn * e2_sq / d2 - F64x8::splat(1.0)),
            lam * u * (p_up * e1 / d1 - p_dn * e2 / d2),
        )
    }
}

impl LevySimdCharExponent for MertonJumpDiffusion<f64> {
    #[inline]
    fn char_exponent_simd(&self, u: F64x8) -> (F64x8, F64x8) {
        let u2 = u * u;
        let e = <F64x8 as SimdReal>::exp(F64x8::splat(-0.5 * self.delta_j * self.delta_j) * u2);
        let (s, c) = simd_sin_cos(F64x8::splat(self.mu_j) * u);
        let lam = F64x8::splat(self.lambda_j);
        (
            F64x8::splat(-0.5 * self.sigma * self.sigma) * u2 + lam * (e * c - F64x8::splat(1.0)),
            lam * e * s,
        )
    }
}

impl LevySimdCharExponent for CgmyProcess<f64> {
    #[inline]
    fn char_exponent_simd(&self, u: F64x8) -> (F64x8, F64x8) {
        if (self.y - 1.0).abs() < 1e-3 {
            let arr = u.to_array();
            let (mut re, mut im) = ([0.0_f64; 8], [0.0_f64; 8]);
            for i in 0..8 {
                let (r, m) = self.char_exponent(arr[i]);
                re[i] = r;
                im[i] = m;
            }
            return (F64x8::from_array(re), F64x8::from_array(im));
        }
        let gny = gamma_real(2.0 - self.y) / (self.y * (self.y - 1.0));
        let (m, g, y) = (
            F64x8::splat(self.m),
            F64x8::splat(self.g),
            F64x8::splat(self.y),
        );
        let half_y = F64x8::splat(0.5 * self.y);
        let u2 = u * u;
        let mm = <F64x8 as SimdReal>::exp(half_y * <F64x8 as SimdReal>::ln(m * m + u2));
        let gg = <F64x8 as SimdReal>::exp(half_y * <F64x8 as SimdReal>::ln(g * g + u2));
        let (sm, am) = simd_sin_cos(y * simd_atan(u / m));
        let (sg, ag) = simd_sin_cos(y * simd_atan(u / g));
        let scale = F64x8::splat(self.c * gny);
        (
            F64x8::splat(-0.5 * self.sigma * self.sigma) * u2
                + scale
                    * (mm * am - F64x8::splat(self.m.powf(self.y)) + gg * ag
                        - F64x8::splat(self.g.powf(self.y))),
            scale * (-mm * sm + gg * sg),
        )
    }
}

impl LevySimdCharExponent for LevyComponent<f64> {
    #[inline]
    fn char_exponent_simd(&self, u: F64x8) -> (F64x8, F64x8) {
        match self {
            Self::BlackScholes(m) => m.char_exponent_simd(u),
            Self::VarianceGamma(m) => m.char_exponent_simd(u),
            Self::Merton(m) => m.char_exponent_simd(u),
            Self::Kou(m) => m.char_exponent_simd(u),
            Self::Cgmy(m) => m.char_exponent_simd(u),
        }
    }
}

// ============================================================================
// 5. Dense Cholesky, Partial-Pivoting LU, and Complex [6/6] Padé Matrix Exp
// ============================================================================

pub(crate) fn cholesky_solve(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

pub(crate) fn lu_factor(
    a_in: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<usize>), TimeChangedSatoError> {
    let mut a = a_in.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();
    for col in 0..n {
        let mut best_row = col;
        let mut best_val = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > best_val {
                best_val = v;
                best_row = r;
            }
        }
        if !best_val.is_finite() || best_val < 1e-14 {
            return Err(TimeChangedSatoError::CalibrationFailed(
                "singular matrix in dense LU factorization",
            ));
        }
        if best_row != col {
            piv.swap(col, best_row);
            for j in 0..n {
                a.swap(col * n + j, best_row * n + j);
            }
        }
        let diag = a[col * n + col];
        for r in (col + 1)..n {
            let mult = a[r * n + col] / diag;
            a[r * n + col] = mult;
            for j in (col + 1)..n {
                a[r * n + j] -= mult * a[col * n + j];
            }
        }
    }
    Ok((a, piv))
}

pub(crate) fn lu_solve_vec(lu: &[f64], piv: &[usize], b: &[f64], n: usize) -> Vec<f64> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = b[piv[i]];
        for k in 0..i {
            sum -= lu[i * n + k] * y[k];
        }
        y[i] = sum;
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= lu[i * n + k] * x[k];
        }
        x[i] = sum / lu[i * n + i];
    }
    x
}

pub(crate) fn lu_solve_transpose_vec(lu: &[f64], piv: &[usize], b: &[f64], n: usize) -> Vec<f64> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= lu[k * n + i] * y[k];
        }
        y[i] = sum / lu[i * n + i];
    }
    let mut z = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= lu[k * n + i] * z[k];
        }
        z[i] = sum;
    }
    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        x[piv[i]] = z[i];
    }
    x
}

fn cplx_mat_mul<T: Real>(a: &[Cx<T>], b: &[Cx<T>], m: usize) -> Vec<Cx<T>> {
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

fn cplx_solve_multi_rhs<T: Real>(
    q_in: &[Cx<T>],
    p_in: &[Cx<T>],
    m: usize,
) -> Result<Vec<Cx<T>>, TimeChangedSatoError> {
    let mut a = q_in.to_vec();
    let mut x = p_in.to_vec();
    for col in 0..m {
        let mut pivot_row = col;
        let mut best_mag = a[col * m + col].abs_val();
        for r in (col + 1)..m {
            let mag = a[r * m + col].abs_val();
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
                a.swap(col * m + j, pivot_row * m + j);
                x.swap(col * m + j, pivot_row * m + j);
            }
        }
        let piv = a[col * m + col];
        for r in (col + 1)..m {
            let factor = a[r * m + col].div(piv);
            a[r * m + col] = Cx::zero();
            if factor.re.val() == 0.0
                && factor.im.val() == 0.0
                && !factor.re.has_nonzero_derivative_lanes()
                && !factor.im.has_nonzero_derivative_lanes()
            {
                continue;
            }
            for j in (col + 1)..m {
                a[r * m + j] = a[r * m + j].sub(factor.mul(a[col * m + j]));
            }
            for j in 0..m {
                x[r * m + j] = x[r * m + j].sub(factor.mul(x[col * m + j]));
            }
        }
    }
    for col in (0..m).rev() {
        let piv = a[col * m + col];
        for k in (col + 1)..m {
            let aik = a[col * m + k];
            if aik.re.val() == 0.0
                && aik.im.val() == 0.0
                && !aik.re.has_nonzero_derivative_lanes()
                && !aik.im.has_nonzero_derivative_lanes()
            {
                continue;
            }
            for j in 0..m {
                x[col * m + j] = x[col * m + j].sub(aik.mul(x[k * m + j]));
            }
        }
        for j in 0..m {
            x[col * m + j] = x[col * m + j].div(piv);
        }
    }
    Ok(x)
}

pub(crate) fn cplx_mat_exp<T: Real>(
    a: &[Cx<T>],
    m: usize,
) -> Result<Vec<Cx<T>>, TimeChangedSatoError> {
    let mut norm1 = 0.0_f64;
    for j in 0..m {
        let mut col_sum = 0.0_f64;
        for i in 0..m {
            let entry = a[i * m + j];
            if !entry.all_lanes_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite entry in CTMC matrix exponential",
                ));
            }
            col_sum += entry.abs_val();
        }
        norm1 = norm1.max(col_sum);
    }
    let s = if norm1 <= 0.5 {
        0usize
    } else {
        (norm1 / 0.5).log2().ceil().max(0.0) as usize
    };
    if s > 64 {
        return Err(TimeChangedSatoError::NumericalFailure(
            "excessive matrix norm in CTMC matrix exponential",
        ));
    }
    let scale = T::from_f64(0.5_f64.powi(s as i32));
    let c: Vec<Cx<T>> = a.iter().map(|z| z.scale(scale)).collect();
    let c2 = cplx_mat_mul(&c, &c, m);
    let c4 = cplx_mat_mul(&c2, &c2, m);
    let c6 = cplx_mat_mul(&c4, &c2, m);

    const B: [f64; 7] = [
        1.0,
        0.5,
        5.0 / 44.0,
        1.0 / 66.0,
        1.0 / 792.0,
        1.0 / 15_840.0,
        1.0 / 665_280.0,
    ];
    let mut u_even = vec![Cx::zero(); m * m];
    let mut inner_odd = vec![Cx::zero(); m * m];
    for idx in 0..(m * m) {
        u_even[idx] = c2[idx]
            .scale(T::from_f64(B[2]))
            .add(c4[idx].scale(T::from_f64(B[4])))
            .add(c6[idx].scale(T::from_f64(B[6])));
        inner_odd[idx] = c2[idx]
            .scale(T::from_f64(B[3]))
            .add(c4[idx].scale(T::from_f64(B[5])));
    }
    for d in 0..m {
        u_even[d * m + d].re += T::from_f64(B[0]);
        inner_odd[d * m + d].re += T::from_f64(B[1]);
    }
    let u_odd = cplx_mat_mul(&c, &inner_odd, m);
    let mut p6 = vec![Cx::zero(); m * m];
    let mut q6 = vec![Cx::zero(); m * m];
    for idx in 0..(m * m) {
        p6[idx] = u_even[idx].add(u_odd[idx]);
        q6[idx] = u_even[idx].sub(u_odd[idx]);
    }
    let mut r = cplx_solve_multi_rhs(&q6, &p6, m)?;
    for _ in 0..s {
        r = cplx_mat_mul(&r, &r, m);
    }
    Ok(r)
}

// ============================================================================
// 6. Shared Cubic B-Spline PROJ Primitives & O(K log K) Type-1 Gaussian NUFFT
// ============================================================================

#[inline]
pub(crate) fn softplus<T: Real>(z: T) -> T {
    if z.val() > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

#[inline]
pub(crate) fn eval_cubic_bspline<T: Real>(y: T) -> T {
    let ay = if y.val() >= 0.0 { y } else { -y };
    if ay.val() >= 2.0 {
        T::zero()
    } else if ay.val() >= 1.0 {
        let d = T::from_f64(2.0) - ay;
        d * d * d * (1.0 / 6.0)
    } else {
        T::from_f64(2.0 / 3.0) - ay * ay + ay * ay * ay * 0.5
    }
}

#[inline]
pub(crate) fn dual_cubic_symbol<T: Real>(xi: T) -> T {
    if xi.val().abs() < 1e-4 {
        let xi2 = xi * xi;
        let xi4 = xi2 * xi2;
        return T::one() + xi2 * (1.0 / 6.0) + xi4 * (1.0 / 72.0) + xi4 * xi2 * (13.0 / 15_120.0);
    }
    let half = xi * 0.5;
    let s = if half.val().abs() < 1e-2 {
        let u2 = half * half;
        let u4 = u2 * u2;
        T::one() - u2 * (1.0 / 6.0) + u4 * (1.0 / 120.0) - u4 * u2 * (1.0 / 5_040.0)
            + u4 * u4 * (1.0 / 362_880.0)
    } else {
        half.sin() / half
    };
    let s2 = s * s;
    let denom =
        T::from_f64(1208.0) + xi.cos() * 1191.0 + (xi * 2.0).cos() * 120.0 + (xi * 3.0).cos();
    (s2 * s2 * 2520.0) / denom
}

#[inline]
pub(crate) fn cubic_bspline_exp_moment<T: Real>(dx: T) -> T {
    let u = dx * 0.5;
    let sh = if u.val().abs() < 1e-2 {
        let u2 = u * u;
        let u4 = u2 * u2;
        T::one()
            + u2 * (1.0 / 6.0)
            + u4 * (1.0 / 120.0)
            + u4 * u2 * (1.0 / 5_040.0)
            + u4 * u4 * (1.0 / 362_880.0)
    } else {
        u.sinh() / u
    };
    let sh2 = sh * sh;
    sh2 * sh2
}

pub(crate) fn proj_cumulant_half_width<T: Real>(
    c1: T,
    c2: T,
    c4: T,
) -> Result<T, TimeChangedSatoError> {
    if ![c1, c2, c4].iter().all(|x| x.all_lanes_finite()) || c2.val() < 0.0 {
        return Err(TimeChangedSatoError::InvalidModel("invalid PROJ cumulants"));
    }
    let abs_c4 = if c4.val() >= 0.0 { c4 } else { -c4 };
    let sqrt_abs_c4 = if abs_c4.val() > 1e-20 {
        abs_c4.sqrt()
    } else {
        T::zero()
    };
    let gauss_kurt = (c2 + sqrt_abs_c4).sqrt() * 14.0;
    let ell_j = if c2.val() > 1e-16 && abs_c4.val() > 1e-20 {
        (abs_c4 / c2).sqrt()
    } else {
        T::zero()
    };
    let semi_heavy = c2.sqrt() * 11.0 + ell_j * 22.0;
    let best = if gauss_kurt.val() >= semi_heavy.val() {
        gauss_kurt
    } else {
        semi_heavy
    };
    Ok(if best.val() >= 1e-3 {
        best
    } else {
        T::from_f64(1e-3)
    })
}

pub(crate) fn project_cubic_from_cf<T: Real>(
    cf_samples: &[(T, T)],
    x_min: T,
    dx: T,
    expected_exp_x: T,
) -> Result<(Vec<T>, T, T), TimeChangedSatoError> {
    let n = cf_samples.len();
    let k_basis = n / 2;
    let d_omega = T::from_f64(std::f64::consts::TAU / n as f64) / dx;
    let mut fft_buf = vec![(T::zero(), T::zero()); n];
    for (idx, &(phi_re, phi_im)) in cf_samples.iter().enumerate() {
        let omega = d_omega * idx as f64;
        let zeta = dual_cubic_symbol(omega * dx);
        let trap_w = if idx == 0 { 0.5 } else { 1.0 };
        let phase = -x_min * omega;
        let (c, s) = (phase.cos(), phase.sin());
        let sr = phi_re * c - phi_im * s;
        let si = phi_re * s + phi_im * c;
        let scale = zeta * trap_w;
        fft_buf[idx] = (sr * scale, si * scale);
    }
    radix2_fft_in_place(&mut fft_buf, false);
    let c_prefactor = T::one() / (dx * k_basis as f64);
    let mut betas = Vec::with_capacity(k_basis);
    let mut mass_sum = T::zero();
    let mut exp_sum = T::zero();
    for (j, &(re, _)) in fft_buf.iter().take(k_basis).enumerate() {
        let beta_j = re * c_prefactor;
        if !beta_j.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite dual cubic B-spline coefficient",
            ));
        }
        let x_j = x_min + dx * j as f64;
        mass_sum += beta_j;
        if x_j.val() <= 680.0 {
            exp_sum += beta_j * x_j.exp();
        }
        betas.push(beta_j);
    }
    let mass_err = (dx * mass_sum - T::one()).abs();
    let exp_err = (dx * cubic_bspline_exp_moment(dx) * exp_sum / expected_exp_x - T::one()).abs();
    Ok((betas, mass_err, exp_err))
}

pub(crate) fn cubic_clipped_vanilla_inner_product<T: Real>(
    spot_scale: T,
    strike_eff: T,
    x_j: T,
    dx: T,
    option_type: OptionType,
    u_clip_lo: T,
    u_clip_hi: T,
) -> T {
    const SUPPORT: [(f64, f64); 4] = [(-2.0, -1.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 2.0)];
    let u_k = ((strike_eff / spot_scale).ln() - x_j) / dx;
    let (itm_lo, itm_hi) = if option_type.is_call() {
        (u_k, T::from_f64(4.0))
    } else {
        (T::from_f64(-4.0), u_k)
    };
    let lo_bound = if u_clip_lo.val() >= itm_lo.val() {
        u_clip_lo
    } else {
        itm_lo
    };
    let hi_bound = if u_clip_hi.val() <= itm_hi.val() {
        u_clip_hi
    } else {
        itm_hi
    };
    if hi_bound.val() <= lo_bound.val() {
        return T::zero();
    }
    let sign = if option_type.is_call() { 1.0 } else { -1.0 };
    let exp_xj = x_j.exp();
    let mut total = T::zero();
    for &(seg_a, seg_b) in &SUPPORT {
        let a = if lo_bound.val() >= seg_a {
            lo_bound
        } else {
            T::from_f64(seg_a)
        };
        let b = if hi_bound.val() <= seg_b {
            hi_bound
        } else {
            T::from_f64(seg_b)
        };
        if b.val() <= a.val() {
            continue;
        }
        let span = b - a;
        let mut cell_sum = T::zero();
        for q in 0..5 {
            let u = a + span * GL5_UNIT_NODES[q];
            let payoff = (spot_scale * exp_xj * (u * dx).exp() - strike_eff) * sign;
            cell_sum += payoff * eval_cubic_bspline(u) * GL5_UNIT_WEIGHTS[q];
        }
        total += span * cell_sum;
    }
    total
}

fn cubic_cell_quadrature_table<const M: usize>(shift: isize) -> [[f64; M]; 4] {
    let nodes: [f64; M] = core::array::from_fn(|r| (shift + r as isize) as f64);
    let mut table = [[0.0_f64; M]; 4];
    for (d_idx, &d) in [-2isize, -1, 0, 1].iter().enumerate() {
        for r in 0..M {
            let mut integral = 0.0_f64;
            for q in 0..5 {
                let s = GL5_UNIT_NODES[q];
                let mut lag = 1.0_f64;
                for m in 0..M {
                    if m != r {
                        lag *= (s - nodes[m]) / (nodes[r] - nodes[m]);
                    }
                }
                integral += GL5_UNIT_WEIGHTS[q] * eval_cubic_bspline::<f64>(d as f64 + s) * lag;
            }
            table[d_idx][r] = integral;
        }
    }
    table
}

pub(crate) fn accumulate_onesided_cubic_quadrature<T: Real>(
    region_values: &[T],
    r_min: usize,
    k_basis: usize,
    theta_out: &mut [T],
) {
    let n_nodes = region_values.len();
    if n_nodes < 2 {
        return;
    }
    let n_cells = n_nodes - 1;
    let d_vals = [-2isize, -1, 0, 1];
    if n_nodes < 4 {
        for c in 0..n_cells {
            let k = r_min + c;
            let (v0, v1) = (region_values[c], region_values[c + 1]);
            if k < k_basis {
                theta_out[k] += v0 * (1.0 / 3.0) + v1 * (1.0 / 6.0);
            }
            if k + 1 < k_basis {
                theta_out[k + 1] += v0 * (1.0 / 6.0) + v1 * (1.0 / 3.0);
            }
        }
        return;
    }
    if n_nodes < 6 {
        let w = [
            cubic_cell_quadrature_table::<4>(0),
            cubic_cell_quadrature_table::<4>(-1),
            cubic_cell_quadrature_table::<4>(-2),
        ];
        for c in 0..n_cells {
            let (m0_loc, wt) = if c == 0 {
                (0, &w[0])
            } else if c + 1 == n_cells {
                (n_nodes - 4, &w[2])
            } else {
                (c - 1, &w[1])
            };
            let v = &region_values[m0_loc..(m0_loc + 4)];
            let k = (r_min + c) as isize;
            for (d_idx, &d) in d_vals.iter().enumerate() {
                let js = k - d;
                if js >= 0 && (js as usize) < k_basis {
                    let row = &wt[d_idx];
                    theta_out[js as usize] +=
                        v[0] * row[0] + v[1] * row[1] + v[2] * row[2] + v[3] * row[3];
                }
            }
        }
        return;
    }
    let w = [
        cubic_cell_quadrature_table::<6>(0),
        cubic_cell_quadrature_table::<6>(-1),
        cubic_cell_quadrature_table::<6>(-2),
        cubic_cell_quadrature_table::<6>(-3),
        cubic_cell_quadrature_table::<6>(-4),
    ];
    for c in 0..n_cells {
        let (m0_loc, wt) = if c == 0 {
            (0, &w[0])
        } else if c == 1 {
            (0, &w[1])
        } else if c + 1 == n_cells {
            (n_nodes - 6, &w[4])
        } else if c + 2 == n_cells {
            (n_nodes - 6, &w[3])
        } else {
            (c - 2, &w[2])
        };
        let v = &region_values[m0_loc..(m0_loc + 6)];
        let k = (r_min + c) as isize;
        for (d_idx, &d) in d_vals.iter().enumerate() {
            let js = k - d;
            if js >= 0 && (js as usize) < k_basis {
                let row = &wt[d_idx];
                theta_out[js as usize] += v[0] * row[0]
                    + v[1] * row[1]
                    + v[2] * row[2]
                    + v[3] * row[3]
                    + v[4] * row[4]
                    + v[5] * row[5];
            }
        }
    }
}

/// Exact $O(K \log K)$ Greengard–Lee Type-1 Fast Gaussian Gridding NUFFT evaluating
/// $F_\ell = \sum_p w_p \exp(+i \ell \Delta\omega (y_p - x_{\text{shift}}))$ for $\ell = 0, \dots, N-1$
/// with 4× oversampling ($M_r = 4 N$) and $\sigma^2 = 1.75$ ($< 10^{-14}$ accuracy).
pub(crate) fn nufft_type1_pos_i<T: Real>(
    y_pts: &[T],
    weights: &[T],
    x_shift: T,
    dx_period: T,
    n_out: usize,
) -> Vec<(T, T)> {
    const OVERSAMPLE: usize = 4;
    const HALF_W: usize = 16;
    const FOUR_SIG2: f64 = 7.0;
    const INV_FOUR_SIG2: f64 = 1.0 / FOUR_SIG2;
    const SIG2: f64 = 1.75;

    let m_r = OVERSAMPLE * n_out;
    let inv_hr = T::from_f64(m_r as f64) / dx_period;
    let m_r_isize = m_r as isize;
    let mut gauss_m = [0.0_f64; HALF_W + 1];
    for (m, slot) in gauss_m.iter_mut().enumerate() {
        *slot = (-(m as f64 * m as f64) * INV_FOUR_SIG2).exp();
    }

    let mut grid = vec![(T::zero(), T::zero()); m_r];
    for (&y_p, &w_p) in y_pts.iter().zip(weights.iter()) {
        if w_p.val().abs() < 1e-18 && !w_p.has_nonzero_derivative_lanes() {
            continue;
        }
        let s_p = (y_p - x_shift) * inv_hr;
        let c = s_p.val().round() as isize;
        let d = s_p - T::from_f64(c as f64);
        let e0 = w_p * (-(d * d) * INV_FOUR_SIG2).exp();
        let step = (d * (2.0 * INV_FOUR_SIG2)).exp();
        let inv_step = T::one() / step;
        grid[c.rem_euclid(m_r_isize) as usize].0 += e0;
        let (mut pow_pos, mut pow_neg) = (T::one(), T::one());
        for (m, &gm) in gauss_m.iter().enumerate().skip(1) {
            pow_pos *= step;
            pow_neg *= inv_step;
            let base_m = e0 * gm;
            grid[(c + m as isize).rem_euclid(m_r_isize) as usize].0 += base_m * pow_pos;
            grid[(c - m as isize).rem_euclid(m_r_isize) as usize].0 += base_m * pow_neg;
        }
    }

    radix2_fft_in_place(&mut grid, true);
    let scale_0 = (m_r as f64) / (FOUR_SIG2 * std::f64::consts::PI).sqrt();
    let d_xi = std::f64::consts::TAU / m_r as f64;
    let mut out = Vec::with_capacity(n_out);
    for (ell, &(re, im)) in grid.iter().take(n_out).enumerate() {
        let xi = d_xi * ell as f64;
        let deconv = scale_0 * (SIG2 * xi * xi).exp();
        out.push((re * deconv, im * deconv));
    }
    out
}

pub(crate) fn build_gl5_cubic_quadrature_nodes_and_masses<T: Real>(
    x_min: T,
    dx: T,
    betas: &[T],
) -> (Vec<T>, Vec<T>) {
    let k_basis = betas.len();
    let mut gl_phi = [[0.0_f64; 4]; 5];
    for q in 0..5 {
        let s = GL5_UNIT_NODES[q];
        for (r_i, &r) in [-1.0_f64, 0.0, 1.0, 2.0].iter().enumerate() {
            gl_phi[q][r_i] = GL5_UNIT_WEIGHTS[q] * eval_cubic_bspline::<f64>(s - r);
        }
    }
    let n_cells = k_basis + 3;
    let mut z_pts = Vec::with_capacity(5 * n_cells);
    let mut masses = Vec::with_capacity(5 * n_cells);
    for cell_idx in 0..n_cells {
        let n_signed = cell_idx as isize - 2;
        let z_base = x_min + dx * n_signed as f64;
        let mut local_b = [T::zero(); 4];
        for (r_i, r_off) in [-1isize, 0, 1, 2].into_iter().enumerate() {
            let j = n_signed + r_off;
            if j >= 0 && (j as usize) < k_basis {
                local_b[r_i] = betas[j as usize];
            }
        }
        for q in 0..5 {
            z_pts.push(z_base + dx * GL5_UNIT_NODES[q]);
            let w = &gl_phi[q];
            masses.push(
                dx * (local_b[0] * w[0]
                    + local_b[1] * w[1]
                    + local_b[2] * w[2]
                    + local_b[3] * w[3]),
            );
        }
    }
    (z_pts, masses)
}

fn cubic_bspline_subintegral<T: Real>(u_a: T, u_b: T) -> T {
    const SEG: [(f64, f64); 4] = [(-2.0, -1.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 2.0)];
    let mut sum = T::zero();
    for &(sa, sb) in &SEG {
        let a = if u_a.val() >= sa {
            u_a
        } else {
            T::from_f64(sa)
        };
        let b = if u_b.val() <= sb {
            u_b
        } else {
            T::from_f64(sb)
        };
        if b.val() <= a.val() {
            continue;
        }
        let span = b - a;
        let mut cell = T::zero();
        for q in 0..5 {
            let u = a + span * GL5_UNIT_NODES[q];
            cell += eval_cubic_bspline(u) * GL5_UNIT_WEIGHTS[q];
        }
        sum += span * cell;
    }
    sum
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn clipped_return_cf_from_betas<T: Real>(
    betas: &[T],
    x_min: T,
    dx: T,
    local_floor: T,
    local_cap: T,
    d_xi: T,
    n_clq: usize,
    ds_period: T,
) -> Vec<(T, T)> {
    let k_basis = betas.len();
    let (x_f, x_c) = (local_floor.ln_1p(), local_cap.ln_1p());
    let (neg2, pos2) = (T::from_f64(-2.0), T::from_f64(2.0));
    let (mut p_lo, mut p_hi) = (T::zero(), T::zero());
    for (j, &b_j) in betas.iter().enumerate() {
        let x_j = x_min + dx * j as f64;
        let u_f = (x_f - x_j) / dx;
        let u_c = (x_c - x_j) / dx;
        if u_f.val() > -2.0 {
            let hi = if u_f.val() < 2.0 { u_f } else { pos2 };
            p_lo += b_j * dx * cubic_bspline_subintegral(neg2, hi);
        }
        if u_c.val() < 2.0 {
            let lo = if u_c.val() > -2.0 { u_c } else { neg2 };
            p_hi += b_j * dx * cubic_bspline_subintegral(lo, pos2);
        }
    }
    let cell_lo = ((x_f.val() - x_min.val()) / dx.val()).floor() as isize - 1;
    let cell_hi = ((x_c.val() - x_min.val()) / dx.val()).ceil() as isize + 1;
    let (mut y_pts, mut w_pts) = (Vec::new(), Vec::new());
    for c_idx in cell_lo..=cell_hi {
        let seg_a = x_min + dx * c_idx as f64;
        let seg_b = x_min + dx * (c_idx + 1) as f64;
        let a = if seg_a.val() >= x_f.val() { seg_a } else { x_f };
        let b = if seg_b.val() <= x_c.val() { seg_b } else { x_c };
        if b.val() <= a.val() {
            continue;
        }
        let span = b - a;
        let mut local_b = [T::zero(); 4];
        for (r_i, r_off) in [-1isize, 0, 1, 2].into_iter().enumerate() {
            let j = c_idx + r_off;
            if j >= 0 && (j as usize) < k_basis {
                local_b[r_i] = betas[j as usize];
            }
        }
        for q in 0..5 {
            let x = a + span * GL5_UNIT_NODES[q];
            let s = (x - seg_a) / dx;
            let f_val = local_b[0] * eval_cubic_bspline(s + T::one())
                + local_b[1] * eval_cubic_bspline(s)
                + local_b[2] * eval_cubic_bspline(s - T::one())
                + local_b[3] * eval_cubic_bspline(s - T::from_f64(2.0));
            y_pts.push(x.exp_m1());
            w_pts.push(span * GL5_UNIT_WEIGHTS[q] * f_val);
        }
    }
    let mut cf = nufft_type1_pos_i(&y_pts, &w_pts, T::zero(), ds_period, n_clq);
    for (ell, slot) in cf.iter_mut().enumerate() {
        let xi = d_xi * ell as f64;
        let (ang_f, ang_c) = (xi * local_floor, xi * local_cap);
        slot.0 += p_lo * ang_f.cos() + p_hi * ang_c.cos();
        slot.1 += p_lo * ang_f.sin() + p_hi * ang_c.sin();
    }
    cf
}

pub(crate) fn integrate_cliquet_sum_cf<T: Real>(
    cf_sum: &[(T, T)],
    s_min: T,
    ds: T,
    global_floor: T,
    global_cap: Option<T>,
    discount_notional: T,
) -> Result<(T, T), TimeChangedSatoError> {
    let n_fft = cf_sum.len();
    let k_basis = n_fft / 2;
    let d_xi = T::from_f64(std::f64::consts::TAU / n_fft as f64) / ds;
    let mut fft_buf = vec![(T::zero(), T::zero()); n_fft];
    for (ell, &(pr, pi)) in cf_sum.iter().enumerate() {
        let xi = d_xi * ell as f64;
        let zeta = dual_cubic_symbol(xi * ds);
        let trap_w = if ell == 0 { 0.5 } else { 1.0 };
        let phase = -s_min * xi;
        let (c, s) = (phase.cos(), phase.sin());
        let sc = zeta * trap_w;
        fft_buf[ell] = ((pr * c - pi * s) * sc, (pr * s + pi * c) * sc);
    }
    radix2_fft_in_place(&mut fft_buf, false);
    let c_pref = T::one() / (ds * k_basis as f64);
    let (mut mass, mut payoff_acc) = (T::zero(), T::zero());
    const SEG: [(f64, f64); 4] = [(-2.0, -1.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 2.0)];

    for (j, &(re, _)) in fft_buf.iter().take(k_basis).enumerate() {
        let b_j = re * c_pref;
        mass += b_j;
        let s_j = s_min + ds * j as f64;
        let u_gf = (global_floor - s_j) / ds;
        let u_gc_opt = global_cap.map(|gc| (gc - s_j) / ds);
        let mut inner = T::zero();
        for &(sa, sb) in &SEG {
            let mut cuts = [T::from_f64(sa), T::from_f64(sb), T::zero(), T::zero()];
            let mut n_cuts = 2usize;
            if u_gf.val() > sa && u_gf.val() < sb {
                cuts[n_cuts] = u_gf;
                n_cuts += 1;
            }
            if let Some(u_gc) = u_gc_opt
                && u_gc.val() > sa
                && u_gc.val() < sb
            {
                cuts[n_cuts] = u_gc;
                n_cuts += 1;
            }
            for a_i in 0..n_cuts {
                for b_i in (a_i + 1)..n_cuts {
                    if cuts[b_i].val() < cuts[a_i].val() {
                        cuts.swap(a_i, b_i);
                    }
                }
            }
            for seg_i in 0..(n_cuts - 1) {
                let (a, b) = (cuts[seg_i], cuts[seg_i + 1]);
                if b.val() <= a.val() {
                    continue;
                }
                let span = b - a;
                let mut cell = T::zero();
                for q in 0..5 {
                    let u = a + span * GL5_UNIT_NODES[q];
                    let mut pay = (s_j + u * ds).max_val(global_floor);
                    if let Some(gc) = global_cap {
                        pay = pay.min_val(gc);
                    }
                    cell += pay * eval_cubic_bspline(u) * GL5_UNIT_WEIGHTS[q];
                }
                inner += span * cell;
            }
        }
        payoff_acc += b_j * inner;
    }
    let price = discount_notional * ds * payoff_acc;
    if !price.all_lanes_finite() {
        return Err(TimeChangedSatoError::NumericalFailure(
            "non-finite cliquet payoff integral",
        ));
    }
    Ok((price, (ds * mass - T::one()).abs()))
}
