//! 8-Lane `ArenaTape<F64x8>` Prefix-Checkpointed Reverse-Mode SIMD-AAD & Generic `<T: Real>`
//! Exotic Valuation Engine for Calibrated Multi-Asset Local-Stochastic Correlation (`LSC`) Models.
//!
//! All market prefix variables (spots, constituent smile quotes/nodes, rates, dividend yields,
//! differentiable `<TapeVar8>` Cholesky of $R^{(0)}$, time-strike local-correlation $C^2$ PCHIP
//! nodes + parallel shift $\delta_\lambda$, and Jacobi parameters $(\alpha_0, \kappa_\rho,
//! \bar\alpha, \xi_\rho, \eta_{\rho I}, c_\alpha)$) are recorded ONCE in `0..mark` before
//! streaming tail-masked 8-lane path chunks through [`SimdAdjointAccumulator`], achieving
//! constant $O(N_{\mathrm{prefix}} + N_{\mathrm{chunk}})$ peak tape memory across arbitrary
//! `n_paths` (including non-multiples of 8).

use super::calibration::pullback_lambda;
use super::{
    JACOBI_CLAMP_MAX, JACOBI_SMOOTH_START, LSC_SIMD_LANES, LscAutocallStyle, LscCalibratedModel,
    LscDispersionMetric, LscExoticError, LscExoticPayoff, LscMarketGreeks, LscMcConfig,
    LscPathGenerator, LscPayoffPosition, LscPricingResult, LscRateSchedule,
    LscRealizedCorrConvention, LscSimdDiagnostics, LscSmileSurface, LscWorstOfBarrierKind,
    MAX_LSC_PATHS, MAX_LSC_STEPS, MAX_VOL_CAP, MIN_CHOLESKY_PIVOT, MIN_DUPIRE_DENOM, MIN_VOL_FLOOR,
    check_dim, fill_path_step_normals,
};
use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};
use core::simd::Select;
use core::simd::prelude::{SimdFloat, SimdPartialOrd};
use ql_ad::{
    CONST_IDX, F64x8, Real, SimdAdjointAccumulator, SimdReal, SimdTapeScope, TapeScope, TapeVar,
    TapeVar8,
};
use ql_instruments::OptionType;
use ql_math::PhiloxRng;
use ql_math::sample_moments::{AntitheticMean, AntitheticStats};
use std::simd::StdFloat;

// =============================================================================
// 1. Unified AD Numeric Abstraction (`TapeVar8`, `F64x8`, `RealAd<T: Real>`)
// =============================================================================

pub(crate) trait LscAdNum:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    type Shock: Copy;
    const LANES: usize;

    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(v: f64) -> Self;
    fn exp(self) -> Self;
    fn exp_m1(self) -> Self;
    fn ln(self) -> Self;
    fn ln_1p(self) -> Self;
    fn sqrt(self) -> Self;
    fn tanh(self) -> Self;
    fn abs(self) -> Self;
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn min_val(self, other: Self) -> Self;
    fn max_val(self, other: Self) -> Self;
    fn mul_f64(self, c: f64) -> Self;
    fn add_f64(self, c: f64) -> Self;
    fn sub_f64(self, c: f64) -> Self;
    fn mul_shock(self, z: Self::Shock) -> Self;
    fn select_ge_zero(self, pos: Self, neg: Self) -> Self;
    fn smooth_heaviside_c2(self, threshold: Self, half_width: f64) -> Self;
    fn val_lanes(self) -> [f64; LSC_SIMD_LANES];
    fn finite(self) -> bool {
        self.val_lanes()[..Self::LANES]
            .iter()
            .all(|v| v.is_finite())
    }
    fn shock_from_lanes(lanes: [f64; LSC_SIMD_LANES]) -> Self::Shock;

    #[inline]
    fn step_pair(self, barrier: Self, width: f64) -> (Self, Self) {
        let p = self.smooth_heaviside_c2(barrier, width);
        if width <= 0. {
            return (p, Self::one() - p);
        }
        if Self::LANES == 1 {
            let distance = self.val_lanes()[0] - barrier.val_lanes()[0];
            if distance <= 0. || distance >= width {
                return (p, Self::one() - p);
            }
        }
        (p, barrier.smooth_heaviside_c2(self, width))
    }

    // SIMD reverse mode needs only the normalized weights. Keep the
    // reciprocal temperature out of the tape on extreme scales.
    fn extreme_min(xs: &[Self], temp: f64) -> Self {
        let constant = |v| Self::one().mul_shock(Self::shock_from_lanes(v));
        let mut weights = vec![[0.; LSC_SIMD_LANES]; xs.len()];
        let mut levels = vec![0.; xs.len()];
        let mut values = [0.; LSC_SIMD_LANES];
        for (lane, value) in values.iter_mut().enumerate().take(Self::LANES) {
            for (v, x) in levels.iter_mut().zip(xs) {
                *v = x.val_lanes()[lane];
            }
            *value = ql_ad::smooth_min_slice(&levels, temp);
            let m = levels.iter().copied().fold(f64::INFINITY, f64::min);
            let mut sum = 0.;
            for (w, &v) in weights.iter_mut().zip(&levels) {
                w[lane] = ((m - v) / temp).exp();
                sum += w[lane];
            }
            for w in &mut weights {
                w[lane] /= sum;
            }
        }
        let mut result = constant(values);
        for (&x, w) in xs.iter().zip(weights) {
            result += (x - constant(x.val_lanes())).mul_shock(Self::shock_from_lanes(w));
        }
        result
    }

    #[inline(always)]
    fn safe_sqrt_nonneg(self) -> Self {
        let nonpositive = -self;
        let safe_arg = nonpositive.select_ge_zero(Self::one(), self);
        nonpositive.select_ge_zero(Self::zero(), safe_arg.sqrt())
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct RealAd<T: Real>(pub(crate) T);

macro_rules! impl_real_ad_binop {
    ($($tr:ident::$fn:ident, $op:tt);+ $(;)?) => {$(
        impl<T: Real> $tr for RealAd<T> {
            type Output = Self;
            #[inline(always)]
            fn $fn(self, o: Self) -> Self { Self(self.0 $op o.0) }
        }
    )+};
}
macro_rules! impl_real_ad_assign {
    ($($tr:ident::$fn:ident, $op:tt);+ $(;)?) => {$(
        impl<T: Real> $tr for RealAd<T> {
            #[inline(always)]
            fn $fn(&mut self, o: Self) { self.0 $op o.0; }
        }
    )+};
}
impl_real_ad_binop!(Add::add, +; Sub::sub, -; Mul::mul, *; Div::div, /);
impl_real_ad_assign!(AddAssign::add_assign, +=; SubAssign::sub_assign, -=; MulAssign::mul_assign, *=);
impl<T: Real> Neg for RealAd<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl<T: Real> LscAdNum for RealAd<T> {
    type Shock = f64;
    const LANES: usize = 1;
    #[inline(always)]
    fn zero() -> Self {
        Self(T::zero())
    }
    #[inline(always)]
    fn one() -> Self {
        Self(T::one())
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        Self(T::from_f64(v))
    }
    #[inline(always)]
    fn exp_m1(self) -> Self {
        Self(self.0.exp_m1())
    }
    #[inline(always)]
    fn exp(self) -> Self {
        Self(self.0.exp())
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        Self(self.0.ln_1p())
    }
    #[inline(always)]
    fn ln(self) -> Self {
        Self(self.0.ln())
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }
    #[inline(always)]
    fn tanh(self) -> Self {
        Self(self.0.tanh())
    }
    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self(self.0.mul_add(a.0, b.0))
    }
    #[inline(always)]
    fn min_val(self, other: Self) -> Self {
        Self(self.0.min_val(other.0))
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        Self(self.0.max_val(other.0))
    }
    #[inline(always)]
    fn mul_f64(self, c: f64) -> Self {
        Self(self.0 * c)
    }
    #[inline(always)]
    fn add_f64(self, c: f64) -> Self {
        Self(self.0 + c)
    }
    #[inline(always)]
    fn sub_f64(self, c: f64) -> Self {
        Self(self.0 - c)
    }
    #[inline(always)]
    fn mul_shock(self, z: f64) -> Self {
        Self(self.0 * z)
    }
    #[inline(always)]
    fn select_ge_zero(self, pos: Self, neg: Self) -> Self {
        if self.0.val() >= 0.0 { pos } else { neg }
    }
    #[inline(always)]
    fn smooth_heaviside_c2(self, threshold: Self, half_width: f64) -> Self {
        Self(self.0.smooth_heaviside_c2(threshold.0, half_width))
    }
    fn extreme_min(xs: &[Self], temp: f64) -> Self {
        let levels: Vec<_> = xs.iter().map(|x| x.0).collect();
        Self(ql_ad::smooth_min_slice(&levels, temp))
    }
    #[inline(always)]
    fn finite(self) -> bool {
        self.0.all_lanes_finite()
    }
    fn val_lanes(self) -> [f64; LSC_SIMD_LANES] {
        let mut arr = [0.0; LSC_SIMD_LANES];
        arr[0] = self.0.val();
        arr
    }
    #[inline(always)]
    fn shock_from_lanes(lanes: [f64; LSC_SIMD_LANES]) -> f64 {
        lanes[0]
    }
}

impl LscAdNum for F64x8 {
    type Shock = F64x8;
    const LANES: usize = LSC_SIMD_LANES;
    #[inline(always)]
    fn zero() -> Self {
        F64x8::splat(0.0)
    }
    #[inline(always)]
    fn one() -> Self {
        F64x8::splat(1.0)
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        F64x8::splat(v)
    }
    #[inline(always)]
    fn exp_m1(self) -> Self {
        TapeVar8::from_simd(self).exp_m1().val()
    }
    #[inline(always)]
    fn exp(self) -> Self {
        <F64x8 as SimdReal>::exp(self)
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        TapeVar8::from_simd(self).ln_1p().val()
    }
    #[inline(always)]
    fn ln(self) -> Self {
        <F64x8 as SimdReal>::ln(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        <F64x8 as SimdReal>::sqrt(self)
    }
    #[inline(always)]
    fn tanh(self) -> Self {
        F64x8::from_array(self.to_array().map(f64::tanh))
    }
    #[inline(always)]
    fn abs(self) -> Self {
        SimdFloat::abs(self)
    }
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        StdFloat::mul_add(self, a, b)
    }
    #[inline(always)]
    fn min_val(self, other: Self) -> Self {
        (other.is_nan() | self.simd_le(other)).select(self, other)
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        (other.is_nan() | self.simd_ge(other)).select(self, other)
    }
    #[inline(always)]
    fn mul_f64(self, c: f64) -> Self {
        self * F64x8::splat(c)
    }
    #[inline(always)]
    fn add_f64(self, c: f64) -> Self {
        self + F64x8::splat(c)
    }
    #[inline(always)]
    fn sub_f64(self, c: f64) -> Self {
        self - F64x8::splat(c)
    }
    #[inline(always)]
    fn mul_shock(self, z: F64x8) -> Self {
        self * z
    }
    #[inline(always)]
    fn select_ge_zero(self, pos: Self, neg: Self) -> Self {
        self.simd_ge(F64x8::splat(0.0)).select(pos, neg)
    }
    #[inline(always)]
    fn smooth_heaviside_c2(self, threshold: Self, half_width: f64) -> Self {
        TapeVar8::from_simd(self)
            .smooth_heaviside_c2(TapeVar8::from_simd(threshold), half_width)
            .val()
    }
    #[inline]
    fn step_pair(self, barrier: Self, width: f64) -> (Self, Self) {
        let d = self - barrier;
        let upper = d.simd_ge(Self::zero());
        let tail = if width > 0. {
            (-SimdFloat::abs(d)).smooth_heaviside_c2(Self::zero(), width)
        } else {
            Self::zero()
        };
        let complement = Self::one() - tail;
        (
            upper.select(complement, tail),
            upper.select(tail, complement),
        )
    }
    #[inline(always)]
    fn val_lanes(self) -> [f64; LSC_SIMD_LANES] {
        self.to_array()
    }
    #[inline(always)]
    fn shock_from_lanes(lanes: [f64; LSC_SIMD_LANES]) -> F64x8 {
        F64x8::from_array(lanes)
    }
}

impl LscAdNum for TapeVar8 {
    type Shock = F64x8;
    const LANES: usize = LSC_SIMD_LANES;
    #[inline(always)]
    fn zero() -> Self {
        TapeVar8::zero()
    }
    #[inline(always)]
    fn one() -> Self {
        TapeVar8::one()
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        TapeVar8::from_f64(v)
    }
    #[inline(always)]
    fn exp_m1(self) -> Self {
        TapeVar8::exp_m1(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        TapeVar8::exp(self)
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        TapeVar8::ln_1p(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        TapeVar8::ln(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        TapeVar8::sqrt(self)
    }
    #[inline(always)]
    fn tanh(self) -> Self {
        TapeVar8::tanh(self)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        TapeVar8::abs(self)
    }
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        TapeVar8::mul_add(self, a, b)
    }
    #[inline(always)]
    fn min_val(self, other: Self) -> Self {
        TapeVar8::min_val(self, other)
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        TapeVar8::max_val(self, other)
    }
    #[inline(always)]
    fn mul_f64(self, c: f64) -> Self {
        self * c
    }
    #[inline(always)]
    fn add_f64(self, c: f64) -> Self {
        self + c
    }
    #[inline(always)]
    fn sub_f64(self, c: f64) -> Self {
        self - c
    }
    #[inline(always)]
    fn mul_shock(self, z: F64x8) -> Self {
        self * z
    }
    #[inline(always)]
    fn select_ge_zero(self, pos: Self, neg: Self) -> Self {
        TapeVar8::select_ge_zero(self, pos, neg)
    }
    #[inline(always)]
    fn smooth_heaviside_c2(self, threshold: Self, half_width: f64) -> Self {
        TapeVar8::smooth_heaviside_c2(self, threshold, half_width)
    }
    #[inline(always)]
    fn val_lanes(self) -> [f64; LSC_SIMD_LANES] {
        self.to_array()
    }
    #[inline(always)]
    fn shock_from_lanes(lanes: [f64; LSC_SIMD_LANES]) -> F64x8 {
        F64x8::from_array(lanes)
    }
}

// =============================================================================
// 2. Lane-Exact C^2 PCHIP, Smooth Min, Jacobi Clamp & Surface Helpers
// =============================================================================

#[inline]
fn smooth_min_ad<V: LscAdNum>(xs: &[V], temp: f64) -> V {
    let mut m = xs[0];
    for &x in &xs[1..] {
        m = m.min_val(x);
    }
    if temp <= 0. || xs.len() == 1 {
        return m;
    }
    if !(f64::MIN_POSITIVE.sqrt()..=f64::MAX.sqrt()).contains(&temp) {
        return V::extreme_min(xs, temp);
    }
    let inv_tau = 1.0 / temp;
    let mut sum = V::zero();
    let inv_n = 1. / xs.len() as f64;
    if temp > 1. {
        for &x in xs {
            sum += (m - x).mul_f64(inv_tau).exp_m1();
        }
        return m - sum.mul_f64(inv_n).ln_1p().mul_f64(temp);
    }
    for &x in xs {
        sum += (m - x).mul_f64(inv_tau).exp();
    }
    m - sum.mul_f64(inv_n).ln().mul_f64(temp)
}

#[inline]
fn smooth_jacobi_clamp_ad<V: LscAdNum>(x: V) -> V {
    let margin = JACOBI_CLAMP_MAX - JACOBI_SMOOTH_START;
    let inv_m = 1.0 / margin;
    let hi_val = ((x.sub_f64(JACOBI_SMOOTH_START).mul_f64(inv_m)).tanh())
        .mul_f64(margin)
        .add_f64(JACOBI_SMOOTH_START);
    let clamped_hi = x.sub_f64(JACOBI_SMOOTH_START).select_ge_zero(hi_val, x);
    let lo_val = V::from_f64(-JACOBI_SMOOTH_START)
        - (((V::from_f64(-JACOBI_SMOOTH_START) - clamped_hi).mul_f64(inv_m)).tanh())
            .mul_f64(margin);
    clamped_hi
        .add_f64(JACOBI_SMOOTH_START)
        .select_ge_zero(clamped_hi, lo_val)
}

/// Prefix-built $C^2$ PCHIP slice supporting lane-exact evaluation on `TapeVar8`, `F64x8`,
/// and `RealAd<T>`.
struct AdPchipSlice<V: LscAdNum> {
    x: Vec<f64>,
    y: Vec<V>,
    slopes: Vec<V>,
    curvatures: Vec<V>,
}

impl<V: LscAdNum> AdPchipSlice<V> {
    fn from_prefix(x: Vec<f64>, y: Vec<V>) -> Self {
        let (slopes, curvatures) = super::compute_c2_pchip_derivatives_ad(&x, |i| y[i]);
        Self {
            x,
            y,
            slopes,
            curvatures,
        }
    }

    #[inline]
    fn eval_piece(&self, code: usize, z: V, need_derivs: bool) -> (V, V, V) {
        let n = self.x.len();
        if code == 0 {
            return (self.y[0], V::zero(), V::zero());
        }
        if code >= n {
            return (self.y[n - 1], V::zero(), V::zero());
        }
        let i = code - 1;
        super::eval_quintic_hermite_ad(
            z,
            self.x[i],
            self.x[i + 1],
            self.y[i],
            self.y[i + 1],
            self.slopes[i],
            self.slopes[i + 1],
            self.curvatures[i],
            self.curvatures[i + 1],
            need_derivs,
        )
    }

    #[inline]
    fn unique_sorted_codes(&self, z: V) -> ([usize; LSC_SIMD_LANES], usize) {
        let n = self.x.len();
        let lanes = z.val_lanes();
        let mut codes = [0usize; LSC_SIMD_LANES];
        let mut count = 0usize;
        for &zv in &lanes[..V::LANES] {
            let c = if zv < self.x[0] {
                0
            } else if zv >= self.x[n - 1] {
                n
            } else {
                self.x
                    .partition_point(|&xk| xk <= zv)
                    .saturating_sub(1)
                    .min(n - 2)
                    + 1
            };
            if !codes[..count].contains(&c) {
                codes[count] = c;
                count += 1;
            }
        }
        codes[..count].sort_unstable();
        (codes, count)
    }

    #[inline]
    fn eval(&self, z: V) -> V {
        if self.x.len() == 1 {
            return self.y[0];
        }
        let (codes, count) = self.unique_sorted_codes(z);
        let mut acc = self.eval_piece(codes[0], z, false).0;
        for &c in &codes[1..count] {
            let cand = self.eval_piece(c, z, false).0;
            acc = z.sub_f64(self.x[c - 1]).select_ge_zero(cand, acc);
        }
        acc
    }

    #[inline]
    fn eval_jet(&self, z: V) -> (V, V, V) {
        if self.x.len() == 1 {
            return (self.y[0], V::zero(), V::zero());
        }
        let (codes, count) = self.unique_sorted_codes(z);
        let mut acc = self.eval_piece(codes[0], z, true);
        for &c in &codes[1..count] {
            let cand = self.eval_piece(c, z, true);
            let cond = z.sub_f64(self.x[c - 1]);
            acc = (
                cond.select_ge_zero(cand.0, acc.0),
                cond.select_ge_zero(cand.1, acc.1),
                cond.select_ge_zero(cand.2, acc.2),
            );
        }
        acc
    }
}

enum AdSmileSurface<V: LscAdNum> {
    Flat(V),
    ParametricSmile {
        atm_vol: V,
        skew: V,
        convexity: V,
        wing_scale: V,
    },
    QuotedGrid {
        expiries: Vec<f64>,
        var_slices: Vec<AdPchipSlice<V>>,
    },
}

impl<V: LscAdNum> AdSmileSurface<V> {
    fn from_quotes<T: Real>(template: &LscSmileSurface<T>, quotes: &[V]) -> Self {
        match template {
            LscSmileSurface::Flat(_) => Self::Flat(quotes[0]),
            LscSmileSurface::ParametricSmile { .. } => Self::ParametricSmile {
                atm_vol: quotes[0],
                skew: quotes[1],
                convexity: quotes[2],
                wing_scale: quotes[3],
            },
            LscSmileSurface::QuotedGrid {
                expiries,
                log_moneyness,
                ..
            } => {
                let g_len = log_moneyness.len();
                let var_slices = expiries
                    .iter()
                    .enumerate()
                    .map(|(m, &tm)| {
                        let ws: Vec<V> = quotes[m * g_len..(m + 1) * g_len]
                            .iter()
                            .map(|&v| (v * v).mul_f64(tm))
                            .collect();
                        AdPchipSlice::from_prefix(log_moneyness.clone(), ws)
                    })
                    .collect();
                Self::QuotedGrid {
                    expiries: expiries.clone(),
                    var_slices,
                }
            }
        }
    }

    #[inline]
    fn dupire_local_vol(&self, t: f64, spot: V, fwd: V) -> V {
        match self {
            Self::Flat(v) => *v,
            Self::ParametricSmile {
                atm_vol,
                skew,
                convexity,
                wing_scale,
            } => {
                let y = (spot / fwd).ln();
                let inv_w = V::one() / *wing_scale;
                let u = (y * inv_w).tanh();
                let sech2 = V::one() - u * u;
                let sig = (*atm_vol + *skew * u + *convexity * (u * u).mul_f64(0.5))
                    .max_val(V::from_f64(MIN_VOL_FLOOR));
                let sc = *skew + *convexity * u;
                let sig_y = sech2 * inv_w * sc;
                let sig_yy = sech2 * (inv_w * inv_w) * (*convexity * sech2 - (u * sc).mul_f64(2.0));
                dupire_from_sigma_jet(t, y, sig, sig_y, sig_yy)
            }
            Self::QuotedGrid {
                expiries,
                var_slices,
            } => {
                let y = (spot / fwd).ln();
                if t < expiries[0] {
                    return first_slice_dupire(t, y, expiries[0], var_slices[0].eval_jet(y));
                }
                let jet = quoted_variance_jet(
                    expiries,
                    t,
                    |i| Ok::<_, std::convert::Infallible>(var_slices[i].eval_jet(y)),
                    |v, dt| v.mul_f64(1.0 / dt),
                );
                let Ok((w, wt, wy, wyy)) = jet;
                dupire_vol(
                    wt.max_val(V::from_f64(MIN_VOL_FLOOR * MIN_VOL_FLOOR)),
                    gatheral_denom(y, w, wy, wyy),
                )
            }
        }
    }
}

// A simulation step starting at a knot uses the variance slope to its right.
// Point evaluations divide by dt directly. The path kernels reuse 1/dt.
pub(super) fn quoted_variance_jet<V: LscAdNum, E>(
    expiries: &[f64],
    t: f64,
    slice: impl Fn(usize) -> Result<(V, V, V), E>,
    slope: impl Fn(V, f64) -> V,
) -> Result<(V, V, V, V), E> {
    let i = expiries.partition_point(|&tk| tk <= t).saturating_sub(1);
    let t0 = expiries[i];
    let (w0, w0y, w0yy) = slice(i)?;
    if t < t0 || i + 1 == expiries.len() {
        let scale = t / t0;
        return Ok((
            w0.mul_f64(scale),
            slope(w0, t0),
            w0y.mul_f64(scale),
            w0yy.mul_f64(scale),
        ));
    }
    let dt = expiries[i + 1] - t0;
    let a = (t - t0) / dt;
    let (w1, w1y, w1yy) = slice(i + 1)?;
    let interpolate = |l: V, r: V| l.mul_f64(1. - a) + r.mul_f64(a);
    Ok((
        interpolate(w0, w1),
        slope(w1 - w0, dt),
        interpolate(w0y, w1y),
        interpolate(w0yy, w1yy),
    ))
}

#[inline]
pub(super) fn gatheral_denom<V: LscAdNum>(y: V, w: V, wy: V, wyy: V) -> V {
    let term1 = V::one() - (y * wy) / w.mul_f64(2.);
    term1 * term1 - (wy * wy) * (V::from_f64(0.25) / w + V::from_f64(0.0625)) + wyy.mul_f64(0.5)
}

#[inline]
pub(super) fn dupire_vol<V: LscAdNum>(numerator: V, g: V) -> V {
    (numerator / g.max_val(V::from_f64(MIN_DUPIRE_DENOM)))
        .sqrt()
        .max_val(V::from_f64(MIN_VOL_FLOOR))
        .min_val(V::from_f64(MAX_VOL_CAP))
}

// Cancel t analytically for w(t,y) = t v(y), including t=0.
#[inline]
pub(super) fn first_slice_dupire<V: LscAdNum>(
    t: f64,
    y: V,
    expiry: f64,
    (w, wy, wyy): (V, V, V),
) -> V {
    let inv_t = 1.0 / expiry;
    let v = w
        .mul_f64(inv_t)
        .max_val(V::from_f64(MIN_VOL_FLOOR * MIN_VOL_FLOOR));
    let vy = wy.mul_f64(inv_t);
    let vyy = wyy.mul_f64(inv_t);
    let one_m = V::one() - (y * vy) / v.mul_f64(2.0);
    let vy2 = vy * vy;
    let g = one_m * one_m + (vyy.mul_f64(0.5) - vy2 / v.mul_f64(4.0)).mul_f64(t)
        - vy2.mul_f64(0.0625 * t * t);
    dupire_vol(v, g)
}

#[inline]
pub(super) fn dupire_from_sigma_jet<V: LscAdNum>(t: f64, y: V, sig: V, sig_y: V, sig_yy: V) -> V {
    let one_m = V::one() - y * sig_y / sig;
    let s_sy = sig * sig_y;
    let g = one_m * one_m + (sig * sig_yy).mul_f64(t) - (s_sy * s_sy).mul_f64(0.25 * t * t);
    dupire_vol(sig * sig, g)
}

// =============================================================================
// 3. Simulation Time Grid & Shared Market Prefix (`0..mark`)
// =============================================================================

struct SimSchedule {
    times: Vec<f64>,
    dts: Vec<f64>,
    sqrt_dts: Vec<f64>,
    obs_idx: Vec<Option<usize>>,
    keep_moves: Vec<bool>,
    corr_scale: f64,
    obs_times: Vec<f64>,
    correlation_weights: Vec<f64>,
    pair_weight_sum: f64,
}

// These weights are fixed across all paths. Preserve the ordinary reduction,
// using the largest pair as unit when products would overflow or underflow.
fn correlation_weights(weights: &[f64], convention: LscRealizedCorrConvention) -> (Vec<f64>, f64) {
    let (mut largest, mut second) = (0.0_f64, 0.0_f64);
    for &w in weights {
        second = second.max(largest.min(w));
        largest = largest.max(w);
    }
    if convention == LscRealizedCorrConvention::IndexVarianceProxy {
        let sum: f64 = weights.iter().sum();
        let normalized = if sum.is_finite() {
            weights.iter().map(|w| w / sum).collect()
        } else {
            let scaled_sum: f64 = weights.iter().map(|w| w / largest).sum();
            weights.iter().map(|w| (w / largest) / scaled_sum).collect()
        };
        return (normalized, 0.);
    }
    let count = weights.len() * (weights.len() - 1) / 2;
    let largest_pair = largest * second;
    let rescale = !largest_pair.is_normal() || largest_pair > f64::MAX / (count as f64 + 1.);
    let mut pairs = Vec::with_capacity(count);
    let mut sum = 0.;
    for (i, &wi) in weights.iter().enumerate() {
        for &wj in &weights[..i] {
            let weight = if rescale {
                (wi.max(wj) / largest) * (wi.min(wj) / second)
            } else {
                wi * wj
            };
            pairs.push(weight);
            sum += weight;
        }
    }
    (pairs, sum)
}

fn validate_and_build_schedule(
    d: usize,
    payoff: &LscExoticPayoff,
    mc: &LscMcConfig,
) -> Result<SimSchedule, LscExoticError> {
    if mc.n_paths == 0 {
        return Err(LscExoticError::InvalidInput("n_paths must be >= 1".into()));
    }
    if mc.n_paths > MAX_LSC_PATHS {
        return Err(LscExoticError::WorkLimitExceeded(format!(
            "n_paths {} exceeds MAX_LSC_PATHS ({MAX_LSC_PATHS})",
            mc.n_paths
        )));
    }
    if mc.substeps_per_obs == 0 {
        return Err(LscExoticError::InvalidInput(
            "substeps_per_obs must be >= 1".into(),
        ));
    }

    let check_times = |ts: &[f64], ctx: &str| -> Result<(), LscExoticError> {
        if ts.is_empty() {
            return Err(LscExoticError::InvalidInput(format!(
                "{ctx} cannot be empty"
            )));
        }
        let mut prev = 0.0;
        for &t in ts {
            if !t.is_finite() || t <= prev {
                return Err(LscExoticError::InvalidInput(format!(
                    "{ctx} must be finite, positive, and strictly increasing"
                )));
            }
            prev = t;
        }
        Ok(())
    };

    let obs_times: Vec<f64> = match payoff {
        LscExoticPayoff::Dispersion(s) => {
            check_dim(
                d,
                s.constituent_weights.len(),
                "dispersion constituent_weights",
            )?;
            if s.constituent_weights
                .iter()
                .any(|&w| !w.is_finite() || w <= 0.0)
                || !s.strike.is_finite()
                || !s.notional.is_finite()
                || s.notional <= 0.0
                || s.annualization_factor
                    .is_some_and(|a| !a.is_finite() || a <= 0.0)
            {
                return Err(LscExoticError::InvalidInput(
                    "dispersion requires positive weights, finite strike, notional > 0, valid annualization"
                        .into(),
                ));
            }
            if let LscDispersionMetric::CorridorVariance {
                lower_index,
                upper_index,
                corridor_smoothing_eps,
            }
            | LscDispersionMetric::CorridorVolatility {
                lower_index,
                upper_index,
                corridor_smoothing_eps,
            } = s.metric
                && (lower_index.is_nan()
                    || lower_index < 0.0
                    || upper_index.is_nan()
                    || upper_index <= lower_index
                    || !corridor_smoothing_eps.is_finite()
                    || corridor_smoothing_eps < 0.0)
            {
                return Err(LscExoticError::InvalidInput(
                    "corridor requires 0 <= lower_index < upper_index and smoothing >= 0".into(),
                ));
            }
            check_times(&s.observation_times, "dispersion observation_times")?;
            s.observation_times.clone()
        }
        LscExoticPayoff::RealizedCorrelation(s) => {
            check_dim(
                d,
                s.constituent_weights.len(),
                "realized_corr constituent_weights",
            )?;
            if s.constituent_weights
                .iter()
                .any(|&w| !w.is_finite() || w <= 0.0)
                || !s.strike.is_finite()
                || s.strike.abs() > 1.0
                || !s.notional.is_finite()
                || s.notional <= 0.0
            {
                return Err(LscExoticError::InvalidInput(
                    "realized correlation requires positive weights, strike in [-1, 1], notional > 0"
                        .into(),
                ));
            }
            check_times(
                &s.observation_times,
                "realized correlation observation_times",
            )?;
            s.observation_times.clone()
        }
        LscExoticPayoff::WorstOfAutocall(s) => {
            check_dim(d, s.initial_fixings.len(), "autocall initial_fixings")?;
            if !s.notional.is_finite()
                || s.notional <= 0.0
                || s.initial_fixings
                    .iter()
                    .any(|&x| !x.is_finite() || x <= 0.0)
                || !s.knock_in_barrier.is_finite()
                || s.knock_in_barrier < 0.0
                || !s.put_strike.is_finite()
                || s.put_strike < 0.0
                || !s.barrier_smoothing_eps.is_finite()
                || s.barrier_smoothing_eps < 0.0
                || !s.smooth_min_temp.is_finite()
                || s.smooth_min_temp < 0.0
            {
                return Err(LscExoticError::InvalidInput(
                    "invalid worst-of autocallable numeric fields".into(),
                ));
            }
            check_times(&s.observation_times, "autocall observation_times")?;
            let m = s.observation_times.len();
            let bad_call =
                |b: &f64| b.is_nan() || *b <= 0.0 || (b.is_infinite() && b.is_sign_negative());
            match &s.style {
                LscAutocallStyle::StepDown {
                    autocall_barriers,
                    redemption_bonuses,
                    maturity_coupon,
                } => {
                    check_dim(m, autocall_barriers.len(), "StepDown autocall_barriers")?;
                    check_dim(m, redemption_bonuses.len(), "StepDown redemption_bonuses")?;
                    if autocall_barriers.iter().any(bad_call)
                        || redemption_bonuses.iter().any(|x| !x.is_finite())
                        || !maturity_coupon.is_finite()
                    {
                        return Err(LscExoticError::InvalidInput(
                            "StepDown barriers must be positive/inf and coupons finite".into(),
                        ));
                    }
                }
                LscAutocallStyle::PhoenixMemory {
                    autocall_barriers,
                    redemption_bonuses,
                    coupon_barriers,
                    coupon_rates,
                    ..
                } => {
                    check_dim(m, autocall_barriers.len(), "Phoenix autocall_barriers")?;
                    check_dim(m, redemption_bonuses.len(), "Phoenix redemption_bonuses")?;
                    check_dim(m, coupon_barriers.len(), "Phoenix coupon_barriers")?;
                    check_dim(m, coupon_rates.len(), "Phoenix coupon_rates")?;
                    if autocall_barriers.iter().any(bad_call)
                        || redemption_bonuses.iter().any(|x| !x.is_finite())
                        || coupon_barriers.iter().any(|b| b.is_nan())
                        || coupon_rates.iter().any(|x| !x.is_finite())
                    {
                        return Err(LscExoticError::InvalidInput(
                            "Phoenix barriers and coupons must be valid".into(),
                        ));
                    }
                }
            }
            s.observation_times.clone()
        }
        LscExoticPayoff::WorstOfBarrier(s) => {
            check_dim(d, s.initial_fixings.len(), "barrier initial_fixings")?;
            if !s.notional.is_finite()
                || s.notional <= 0.0
                || s.initial_fixings
                    .iter()
                    .any(|&x| !x.is_finite() || x <= 0.0)
                || !s.strike.is_finite()
                || s.strike < 0.0
                || !s.barrier.is_finite()
                || s.barrier < 0.0
                || !s.rebate.is_finite()
                || !s.barrier_smoothing_eps.is_finite()
                || s.barrier_smoothing_eps < 0.0
                || !s.smooth_min_temp.is_finite()
                || s.smooth_min_temp < 0.0
            {
                return Err(LscExoticError::InvalidInput(
                    "invalid worst-of barrier numeric fields".into(),
                ));
            }
            check_times(&s.monitoring_times, "barrier monitoring_times")?;
            s.monitoring_times.clone()
        }
        LscExoticPayoff::BasketEuropean(s) => {
            if !s.notional.is_finite()
                || s.notional <= 0.0
                || !s.strike.is_finite()
                || s.strike < 0.0
                || !s.maturity.is_finite()
                || s.maturity <= 0.0
                || s.single_asset_index.is_some_and(|idx| idx >= d)
            {
                return Err(LscExoticError::InvalidInput(
                    "invalid basket European option inputs".into(),
                ));
            }
            if let Some(ts) = &s.simulation_times {
                check_times(ts, "basket European simulation_times")?;
                if (*ts.last().unwrap() - s.maturity).abs() > 1e-10 * s.maturity.min(1.) {
                    return Err(LscExoticError::InvalidInput(
                        "basket European simulation_times must end at maturity".into(),
                    ));
                }
                ts.clone()
            } else {
                vec![s.maturity]
            }
        }
    };

    let sub = mc.substeps_per_obs;
    let total_steps = obs_times
        .len()
        .checked_mul(sub)
        .ok_or_else(|| LscExoticError::WorkLimitExceeded("time steps overflow".into()))?;
    if total_steps > MAX_LSC_STEPS {
        return Err(LscExoticError::WorkLimitExceeded(format!(
            "total simulation steps {total_steps} exceed MAX_LSC_STEPS ({MAX_LSC_STEPS})"
        )));
    }

    let mut times = Vec::with_capacity(total_steps + 1);
    let mut dts = Vec::with_capacity(total_steps);
    let mut sqrt_dts = Vec::with_capacity(total_steps);
    let mut obs_idx = Vec::with_capacity(total_steps);
    let mut keep_moves = Vec::with_capacity(total_steps);
    // Tiny Euler increments can disappear when rounded into absolute marks.
    // Preserve the usual price ratios on longer observation intervals.
    let short = |t| t <= f64::EPSILON.sqrt();
    let maturity = *obs_times.last().unwrap();
    let corr_scale = if matches!(payoff, LscExoticPayoff::RealizedCorrelation(_)) && short(maturity)
    {
        1. / maturity.sqrt()
    } else {
        1.
    };
    times.push(0.0);
    let mut prev = 0.0;
    for (k, &tk) in obs_times.iter().enumerate() {
        let keep = match payoff {
            LscExoticPayoff::Dispersion(_) | LscExoticPayoff::RealizedCorrelation(_) => {
                short(tk - prev)
            }
            LscExoticPayoff::BasketEuropean(_) => short(maturity),
            _ => false,
        };
        let dt_sub = (tk - prev) / sub as f64;
        let sqrt_dt_sub = dt_sub.sqrt();
        for s in 0..sub {
            let t = if s + 1 == sub {
                tk
            } else {
                prev + dt_sub * (s + 1) as f64
            };
            if !(1. / dt_sub).is_finite() || t <= *times.last().unwrap() {
                return Err(LscExoticError::Numerical(
                    "unrepresentable LSC simulation substep".into(),
                ));
            }
            times.push(t);
            keep_moves.push(keep);
            dts.push(dt_sub);
            sqrt_dts.push(sqrt_dt_sub);
            obs_idx.push((s + 1 == sub).then_some(k));
        }
        prev = tk;
    }
    let (correlation_weights, pair_weight_sum) = match payoff {
        LscExoticPayoff::RealizedCorrelation(s) => {
            correlation_weights(&s.constituent_weights, s.convention)
        }
        _ => (Vec::new(), 0.),
    };
    Ok(SimSchedule {
        correlation_weights,
        pair_weight_sum,
        times,
        dts,
        sqrt_dts,
        obs_idx,
        keep_moves,
        corr_scale,
        obs_times,
    })
}

struct PrefixVars<V: LscAdNum> {
    spots: Vec<V>,
    index_weights: Vec<V>,
    const_quotes: Vec<Vec<V>>,
    rate_buckets: Vec<V>,
    divs: Vec<V>,
    corr_lower: Vec<V>,
    lc_lambdas: Vec<Vec<V>>,
    lambda_shift: V,
    jacobi: [V; 6],
}

fn collect_lower_corr<T: Real, V>(corr: &[Vec<T>], mut map: impl FnMut(T) -> V) -> Vec<V> {
    let d = corr.len();
    let mut out = Vec::with_capacity(d * (d - 1) / 2);
    for (i, row) in corr.iter().enumerate() {
        for (j, &c) in row.iter().take(i).enumerate() {
            out.push(map((c + corr[j][i]) * 0.5));
        }
    }
    out
}

fn build_prefix_vars<T: Real, V: LscAdNum>(
    model: &LscCalibratedModel<T>,
    mut input: impl FnMut(T) -> V,
    weight: impl FnMut(T) -> V,
) -> PrefixVars<V> {
    let m = &model.market;
    PrefixVars {
        spots: m.spots.iter().map(|&v| input(v)).collect(),
        index_weights: m.index_weights.iter().copied().map(weight).collect(),
        const_quotes: m
            .constituent_surfaces
            .iter()
            .map(|s| s.quote_values().into_iter().map(&mut input).collect())
            .collect(),
        rate_buckets: match &m.rate {
            LscRateSchedule::Flat(r) => vec![input(*r)],
            LscRateSchedule::PiecewiseConstant { rates, .. } => {
                rates.iter().map(|&r| input(r)).collect()
            }
        },
        divs: m.div_yields.iter().map(|&v| input(v)).collect(),
        corr_lower: collect_lower_corr(&m.base_correlation, &mut input),
        lc_lambdas: model
            .local_correlation
            .lambdas
            .iter()
            .map(|row| row.iter().map(|&v| input(v)).collect())
            .collect(),
        lambda_shift: input(model.local_correlation.lambda_shift),
        jacobi: [
            input(m.jacobi.alpha_0),
            input(m.jacobi.kappa_rho),
            input(m.jacobi.alpha_bar),
            input(m.jacobi.xi_rho),
            input(m.jacobi.eta_rho_index),
            input(m.jacobi.coupling_scale),
        ],
    }
}

struct LscTapePrefix<V: LscAdNum> {
    d: usize,
    spots: Vec<V>,
    index_weights: Vec<V>,
    const_quotes: Vec<Vec<V>>,
    const_surfaces: Vec<AdSmileSurface<V>>,
    rate_buckets: Vec<V>,
    divs: Vec<V>,
    corr_lower: Vec<V>,
    chol_l0: Vec<V>,
    lc_times: Vec<f64>,
    lc_lambdas: Vec<Vec<V>>,
    lc_slices: Vec<AdPchipSlice<V>>,
    lambda_shift: V,
    lambda_max: f64,
    alpha_0: V,
    kappa_rho: V,
    alpha_bar: V,
    xi_rho: V,
    eta_rho_index: V,
    sqrt_1m_eta2: V,
    coupling_scale: V,
    stoch_active: bool,
    step_rates: Vec<V>,
    step_fwds: Vec<Vec<V>>,
    step_exp_kappa: Vec<V>,
    obs_dfs: Vec<V>,
}

pub(super) fn build_cholesky_ad<V: LscAdNum>(
    d: usize,
    lower: impl Fn(usize, usize) -> V,
) -> Result<Vec<V>, LscExoticError> {
    let mut l = vec![V::zero(); d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = if i == j { V::one() } else { lower(i, j) };
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                let pivot = sum.val_lanes()[0];
                if !sum.finite() || pivot <= MIN_CHOLESKY_PIVOT {
                    return Err(LscExoticError::InvalidCorrelation(format!(
                        "AD Cholesky pivot {i} = {pivot} not strictly positive"
                    )));
                }
                l[i * d + j] = sum.sqrt();
            } else {
                l[i * d + j] = sum / l[j * d + j];
            }
        }
    }
    Ok(l)
}

impl<V: LscAdNum> LscTapePrefix<V> {
    fn build<T: Real>(
        model: &LscCalibratedModel<T>,
        sched: &SimSchedule,
        vars: PrefixVars<V>,
    ) -> Result<Self, LscExoticError> {
        let d = model.market.num_assets();
        let chol_l0 = build_cholesky_ad(d, |i, j| vars.corr_lower[i * (i - 1) / 2 + j])?;
        let const_surfaces = model
            .market
            .constituent_surfaces
            .iter()
            .zip(&vars.const_quotes)
            .map(|(tmpl, qs)| AdSmileSurface::from_quotes(tmpl, qs))
            .collect();
        let lc_slices = model
            .local_correlation
            .strikes
            .iter()
            .zip(&vars.lc_lambdas)
            .map(|(ks, ls)| AdPchipSlice::from_prefix(ks.clone(), ls.clone()))
            .collect();
        let [
            alpha_0,
            kappa_rho,
            alpha_bar,
            xi_rho,
            eta_rho_index,
            coupling_scale,
        ] = vars.jacobi;
        let sqrt_1m_eta2 = (V::one() - eta_rho_index * eta_rho_index).sqrt();
        let stoch_active = model.market.jacobi.is_stochastic_active()
            || xi_rho.val_lanes()[0] > 0.0
            || coupling_scale.val_lanes()[0] > 0.0
            || alpha_0.val_lanes()[0].abs() > 0.0
            || alpha_bar.val_lanes()[0].abs() > 0.0;

        let n_steps = sched.dts.len();
        let rate = &model.market.rate;
        let bucket = |i: usize| vars.rate_buckets[i];
        let integrated = |t| rate.rate_over(0., t, bucket, false);
        let mut step_rates = Vec::with_capacity(n_steps);
        let mut step_fwds = Vec::with_capacity(n_steps);
        let mut step_exp_kappa = Vec::with_capacity(n_steps);
        for s in 0..n_steps {
            let (t0, t1, dt) = (sched.times[s], sched.times[s + 1], sched.dts[s]);
            let int0 = integrated(t0);
            step_rates.push(rate.rate_over(t0, t1, bucket, true));
            step_fwds.push(
                (0..d)
                    .map(|i| vars.spots[i] * (int0 - vars.divs[i].mul_f64(t0)).exp())
                    .collect(),
            );
            step_exp_kappa.push((-kappa_rho.mul_f64(dt)).exp());
        }
        let obs_dfs = sched
            .obs_times
            .iter()
            .map(|&t| (-integrated(t)).exp())
            .collect();

        Ok(Self {
            d,
            spots: vars.spots,
            index_weights: vars.index_weights,
            const_quotes: vars.const_quotes,
            const_surfaces,
            rate_buckets: vars.rate_buckets,
            divs: vars.divs,
            corr_lower: vars.corr_lower,
            chol_l0,
            lc_times: model.local_correlation.times.clone(),
            lc_lambdas: vars.lc_lambdas,
            lc_slices,
            lambda_shift: vars.lambda_shift,
            lambda_max: model.local_correlation.lambda_max,
            alpha_0,
            kappa_rho,
            alpha_bar,
            xi_rho,
            eta_rho_index,
            sqrt_1m_eta2,
            coupling_scale,
            stoch_active,
            step_rates,
            step_fwds,
            step_exp_kappa,
            obs_dfs,
        })
    }

    #[inline]
    fn eval_local_corr_leverage(&self, t: f64, index_level: V) -> V {
        let idx = self
            .lc_times
            .partition_point(|&tk| tk <= t)
            .saturating_sub(1)
            .min(self.lc_slices.len() - 1);
        self.lc_slices[idx].eval(index_level) + self.lambda_shift
    }
}

// =============================================================================
// 4. Core Single-Kernel LSC Path & Payoff Evaluator (Shared by SIMD, Scalar, Generic)
// =============================================================================

struct ChunkScratch<V: LscAdNum> {
    s_curr: Vec<V>,
    y_corr: Vec<V>,
    rel_buf: Vec<V>,
    s_obs_prev: Vec<V>,
    sum_r2: Vec<V>,
    sum_rij: Vec<V>,
}

impl<V: LscAdNum> ChunkScratch<V> {
    fn new(d: usize) -> Self {
        Self {
            s_curr: vec![V::zero(); d],
            y_corr: vec![V::zero(); d],
            rel_buf: vec![V::zero(); d],
            s_obs_prev: vec![V::zero(); d],
            sum_r2: vec![V::zero(); d],
            sum_rij: vec![V::zero(); d * (d - 1) / 2],
        }
    }

    fn worst_performance(&mut self, fixings: &[f64], temp: f64) -> V {
        for (i, &f) in fixings.iter().enumerate() {
            let inv = 1. / f;
            self.rel_buf[i] = if inv.is_finite() {
                self.s_curr[i].mul_f64(inv)
            } else {
                let scale = 2f64.powi(512);
                self.s_curr[i].mul_f64(scale).mul_f64(1. / (scale * f))
            };
        }
        smooth_min_ad(&self.rel_buf, temp)
    }

    fn index_move(&self, weights: &[V]) -> V {
        weights.iter().enumerate().fold(V::zero(), |a, (i, &w)| {
            a + (w * self.s_obs_prev[i]) * self.rel_buf[i].exp_m1()
        })
    }

    fn observe_returns(
        &mut self,
        weights: &[V],
        index: V,
        previous: V,
        keep: bool,
        scale: f64,
    ) -> V {
        let r = if keep {
            // A large downside move can round expm1 to -1 even on a short step.
            let close = index - previous.mul_f64(0.5);
            let change = close.select_ge_zero(self.index_move(weights), V::zero());
            close.select_ge_zero((change / previous).ln_1p(), (index / previous).ln())
        } else {
            for i in 0..self.s_curr.len() {
                self.rel_buf[i] = (self.s_curr[i] / self.s_obs_prev[i]).ln();
            }
            (index / previous).ln()
        };
        self.s_obs_prev.copy_from_slice(&self.s_curr);
        // Correlation is invariant to a common rescaling of all returns.
        if scale == 1. {
            return r;
        }
        for x in &mut self.rel_buf {
            *x = x.mul_f64(scale);
        }
        r.mul_f64(scale)
    }
}

struct ShockChunkFiller {
    rng: PhiloxRng,
    antithetic: bool,
    n_steps: usize,
    n_factors: usize,
    scalar_scratch: Vec<f64>,
    step_lanes: Vec<[f64; LSC_SIMD_LANES]>,
}

impl ShockChunkFiller {
    fn new(generator: LscPathGenerator, n_steps: usize, n_factors: usize) -> Self {
        let (seed, antithetic) = match generator {
            LscPathGenerator::PhiloxAntithetic { seed } => (seed, true),
            LscPathGenerator::Philox { seed } => (seed, false),
        };
        Self {
            rng: PhiloxRng::new(seed),
            antithetic,
            n_steps,
            n_factors,
            scalar_scratch: vec![0.0; n_factors],
            step_lanes: vec![[0.0; LSC_SIMD_LANES]; n_factors],
        }
    }

    fn fill<V: LscAdNum>(&mut self, base_path: usize, valid_lanes: usize, out: &mut [V::Shock]) {
        for step in 0..self.n_steps {
            self.step_lanes.fill([0.0; LSC_SIMD_LANES]);
            for lane in 0..valid_lanes {
                fill_path_step_normals(
                    &self.rng,
                    self.antithetic,
                    base_path + lane,
                    step,
                    self.n_factors,
                    &mut self.scalar_scratch,
                );
                for (slot, &val) in self.step_lanes.iter_mut().zip(&self.scalar_scratch) {
                    slot[lane] = val;
                }
            }
            let base_off = step * self.n_factors;
            for (f, &lanes) in self.step_lanes.iter().enumerate() {
                out[base_off + f] = V::shock_from_lanes(lanes);
            }
        }
    }
}

struct PathAuxMetrics {
    autocall_prob: [f64; LSC_SIMD_LANES],
    ki_prob: [f64; LSC_SIMD_LANES],
    fair_metric: [f64; LSC_SIMD_LANES],
    has_autocall: bool,
    has_fair_metric: bool,
}

fn eval_lsc_chunk<V: LscAdNum>(
    prefix: &LscTapePrefix<V>,
    sched: &SimSchedule,
    payoff: &LscExoticPayoff,
    shocks_by_step: &[V::Shock],
    sc: &mut ChunkScratch<V>,
) -> (V, PathAuxMetrics) {
    let d = prefix.d;
    let n_factors = d + 2;
    let n_steps = sched.dts.len();
    let m_obs = sched.obs_times.len();

    sc.s_curr.copy_from_slice(&prefix.spots);
    sc.s_obs_prev.copy_from_slice(&prefix.spots);
    if sched.keep_moves[0] {
        sc.rel_buf.fill(V::zero());
    }
    let mut index_curr = (0..d).fold(V::zero(), |a, i| a + prefix.index_weights[i] * sc.s_curr[i]);
    let mut index_obs_prev = index_curr;
    let mut alpha_curr = prefix.alpha_0;

    sc.sum_r2.fill(V::zero());
    sc.sum_rij.fill(V::zero());
    let mut sum_ri2 = V::zero();

    let mut alive = V::one();
    let mut mem_cpn = V::zero();
    let mut pv_acc = V::zero();
    let mut ki_acc = V::zero();
    let mut no_ki = V::one();
    let mut q_surv = V::one();
    let mut q_hit = V::zero();
    let mut autocall_prob = [0.; LSC_SIMD_LANES];
    let mut worst_last = V::zero();

    for step in 0..n_steps {
        let (t0, dt, sqrt_dt) = (sched.times[step], sched.dts[step], sched.sqrt_dts[step]);
        let step_shocks = &shocks_by_step[step * n_factors..(step + 1) * n_factors];
        let (eps, eps_sys, eps_perp) = (&step_shocks[..d], step_shocks[d], step_shocks[d + 1]);

        let ell = prefix.eval_local_corr_leverage(t0, index_curr);
        let lam_raw = if prefix.stoch_active {
            ell + prefix.coupling_scale * alpha_curr
        } else {
            ell
        };
        let lam = lam_raw
            .max_val(V::zero())
            .min_val(V::from_f64(prefix.lambda_max));
        let sqrt_1m_lam = (V::one() - lam).sqrt();
        let sqrt_lam = lam.safe_sqrt_nonneg();

        for (i, yc) in sc.y_corr.iter_mut().enumerate().take(d) {
            let mut acc = V::zero();
            let row_off = i * d;
            for (j, &ej) in eps.iter().enumerate().take(i + 1) {
                acc += prefix.chol_l0[row_off + j].mul_shock(ej);
            }
            *yc = acc;
        }

        let keep_moves = sched.keep_moves[step];
        let r_step = prefix.step_rates[step];
        let fwds = &prefix.step_fwds[step];
        let mut next_index = V::zero();
        for i in 0..d {
            let si = sc.s_curr[i];
            let lv = prefix.const_surfaces[i].dupire_local_vol(t0, si, fwds[i]);
            let dw_i = sqrt_1m_lam
                .mul_add(sc.y_corr[i], sqrt_lam.mul_shock(eps_sys))
                .mul_f64(sqrt_dt);
            let drift = (r_step - prefix.divs[i] - (lv * lv).mul_f64(0.5)).mul_f64(dt);
            let log_move = drift + lv * dw_i;
            if keep_moves {
                sc.rel_buf[i] += log_move;
            }
            let s_next = si * log_move.exp();
            sc.s_curr[i] = s_next;
            next_index += prefix.index_weights[i] * s_next;
        }
        index_curr = next_index;

        if prefix.stoch_active {
            let db_rho = (prefix.eta_rho_index.mul_shock(eps_sys)
                + prefix.sqrt_1m_eta2.mul_shock(eps_perp))
            .mul_f64(sqrt_dt);
            let one_m_a2 = (V::one() - alpha_curr * alpha_curr).max_val(V::from_f64(1e-12));
            let xi2 = prefix.xi_rho * prefix.xi_rho;
            let raw_a = prefix.alpha_bar
                + (alpha_curr - prefix.alpha_bar) * prefix.step_exp_kappa[step]
                + prefix.xi_rho * one_m_a2.sqrt() * db_rho
                - (xi2 * alpha_curr * (db_rho * db_rho).sub_f64(dt)).mul_f64(0.5);
            alpha_curr = smooth_jacobi_clamp_ad(raw_a);
        }

        if let Some(k) = sched.obs_idx[step] {
            let r_idx = if matches!(
                payoff,
                LscExoticPayoff::Dispersion(_) | LscExoticPayoff::RealizedCorrelation(_)
            ) {
                let r = sc.observe_returns(
                    &prefix.index_weights,
                    index_curr,
                    index_obs_prev,
                    keep_moves,
                    sched.corr_scale,
                );
                index_obs_prev = index_curr;
                r
            } else {
                V::zero()
            };
            match payoff {
                LscExoticPayoff::Dispersion(spec) => {
                    let c_m = match spec.metric {
                        LscDispersionMetric::Variance | LscDispersionMetric::Volatility => V::one(),
                        LscDispersionMetric::CorridorVariance {
                            lower_index,
                            upper_index,
                            corridor_smoothing_eps,
                        }
                        | LscDispersionMetric::CorridorVolatility {
                            lower_index,
                            upper_index,
                            corridor_smoothing_eps,
                        } => {
                            let lo_ok = if lower_index <= 0.0 {
                                V::one()
                            } else {
                                index_curr.smooth_heaviside_c2(
                                    V::from_f64(lower_index),
                                    corridor_smoothing_eps,
                                )
                            };
                            let hi_ok = if upper_index.is_infinite() {
                                V::one()
                            } else {
                                V::from_f64(upper_index)
                                    .smooth_heaviside_c2(index_curr, corridor_smoothing_eps)
                            };
                            lo_ok * hi_ok
                        }
                    };
                    sum_ri2 += c_m * r_idx * r_idx;
                    for (s, &r_i) in sc.sum_r2.iter_mut().zip(&sc.rel_buf) {
                        *s += c_m * r_i * r_i;
                    }
                }
                LscExoticPayoff::RealizedCorrelation(spec) => {
                    sum_ri2 += r_idx * r_idx;
                    for (s, &r_i) in sc.sum_r2.iter_mut().zip(&sc.rel_buf) {
                        *s += r_i * r_i;
                    }
                    if spec.convention == LscRealizedCorrConvention::WeightedPairwise {
                        let mut p_idx = 0usize;
                        for i in 0..d {
                            for j in 0..i {
                                sc.sum_rij[p_idx] += sc.rel_buf[i] * sc.rel_buf[j];
                                p_idx += 1;
                            }
                        }
                    }
                }
                LscExoticPayoff::WorstOfAutocall(spec) => {
                    let w = sc.worst_performance(&spec.initial_fixings, spec.smooth_min_temp);
                    worst_last = w;
                    let df_k = prefix.obs_dfs[k];
                    let (barrier, bonus) = match &spec.style {
                        LscAutocallStyle::StepDown {
                            autocall_barriers,
                            redemption_bonuses,
                            ..
                        }
                        | LscAutocallStyle::PhoenixMemory {
                            autocall_barriers,
                            redemption_bonuses,
                            ..
                        } => (autocall_barriers[k], redemption_bonuses[k]),
                    };
                    let trigger = |b: f64| {
                        if b.is_finite() {
                            w.step_pair(V::from_f64(b), spec.barrier_smoothing_eps)
                        } else if b.is_sign_negative() {
                            (V::one(), V::zero())
                        } else {
                            (V::zero(), V::one())
                        }
                    };
                    let (call, no_call) = trigger(barrier);
                    let (survival, trigger_prob) = (alive.val_lanes(), call.val_lanes());
                    for lane in 0..V::LANES {
                        autocall_prob[lane] += survival[lane] * trigger_prob[lane];
                    }
                    if let LscAutocallStyle::PhoenixMemory {
                        coupon_barriers,
                        coupon_rates,
                        memory_coupon,
                        ..
                    } = &spec.style
                    {
                        let (coupon, no_coupon) = trigger(coupon_barriers[k]);
                        let available = mem_cpn + alive.mul_f64(coupon_rates[k]);
                        pv_acc += df_k * coupon * available;
                        if *memory_coupon {
                            // Memory survives only below both thresholds on this date.
                            let no_reset = if coupon_barriers[k] <= barrier {
                                no_coupon
                            } else {
                                no_call
                            };
                            mem_cpn = no_reset * available;
                        }
                    }
                    pv_acc += (alive * df_k * call).mul_f64(1.0 + bonus);
                    let remaining = alive * no_call;
                    if spec.knock_in_barrier > 0.
                        && (spec.observe_ki_all_dates || k + 1 == spec.observation_times.len())
                    {
                        // Keep both outstanding states. The same performance
                        // determines the call, the knock-in, and the gap between.
                        let ki = spec.knock_in_barrier;
                        if ki >= barrier {
                            (ki_acc, no_ki) = (remaining, V::zero());
                        } else {
                            let (hit, miss) =
                                V::from_f64(ki).step_pair(w, spec.barrier_smoothing_eps);
                            ki_acc = ki_acc * no_call + no_ki * hit;
                            let center = 0.5 * ki + 0.5 * barrier;
                            no_ki *= w.sub_f64(center).select_ge_zero(no_call - hit, miss - call);
                        }
                    } else {
                        no_ki = remaining;
                    }
                    alive = remaining;
                }
                LscExoticPayoff::WorstOfBarrier(spec) => {
                    let w = sc.worst_performance(&spec.initial_fixings, spec.smooth_min_temp);
                    worst_last = w;
                    let b = V::from_f64(spec.barrier);
                    let width = spec.barrier_smoothing_eps;
                    let (breach, survive) = match spec.barrier_kind {
                        LscWorstOfBarrierKind::Vanilla => continue,
                        LscWorstOfBarrierKind::DownAndIn | LscWorstOfBarrierKind::DownAndOut => {
                            b.step_pair(w, width)
                        }
                        LscWorstOfBarrierKind::UpAndIn | LscWorstOfBarrierKind::UpAndOut => {
                            w.step_pair(b, width)
                        }
                    };
                    // A tiny first hit may leave survival rounded to one.
                    q_hit += q_surv * breach;
                    q_surv *= survive;
                }
                LscExoticPayoff::BasketEuropean(_) => continue,
            }
            if sched.keep_moves.get(step + 1) == Some(&true) {
                sc.rel_buf.fill(V::zero());
            }
        }
    }

    let df_t = prefix.obs_dfs[m_obs - 1];
    let mut aux = PathAuxMetrics {
        autocall_prob,
        ki_prob: [0.0; LSC_SIMD_LANES],
        fair_metric: [0.0; LSC_SIMD_LANES],
        has_autocall: false,
        has_fair_metric: false,
    };

    let pv = match payoff {
        LscExoticPayoff::Dispersion(spec) => {
            let maturity = *spec.observation_times.last().unwrap();
            let ann = spec.annualization_factor.unwrap_or(1.0 / maturity);
            let rv_i = sum_ri2.mul_f64(ann);
            let metric = match spec.metric {
                LscDispersionMetric::Variance | LscDispersionMetric::CorridorVariance { .. } => {
                    let w_rv = (0..d).fold(V::zero(), |a, i| {
                        a + sc.sum_r2[i].mul_f64(ann * spec.constituent_weights[i])
                    });
                    w_rv - rv_i
                }
                LscDispersionMetric::Volatility
                | LscDispersionMetric::CorridorVolatility { .. } => {
                    let w_vol = (0..d).fold(V::zero(), |a, i| {
                        a + sc.sum_r2[i]
                            .mul_f64(ann)
                            .safe_sqrt_nonneg()
                            .mul_f64(spec.constituent_weights[i])
                    });
                    w_vol - rv_i.safe_sqrt_nonneg()
                }
            };
            aux.has_fair_metric = true;
            aux.fair_metric = metric.val_lanes();
            let pay = match spec.position {
                LscPayoffPosition::Call => metric.sub_f64(spec.strike).max_val(V::zero()),
                LscPayoffPosition::Put => (V::from_f64(spec.strike) - metric).max_val(V::zero()),
                LscPayoffPosition::Swap => metric.sub_f64(spec.strike),
            };
            (df_t * pay).mul_f64(spec.notional)
        }
        LscExoticPayoff::RealizedCorrelation(spec) => {
            for (sd, &var) in sc.rel_buf.iter_mut().zip(&sc.sum_r2) {
                *sd = var.max_val(V::from_f64(1e-30)).sqrt();
            }
            let rho_hat = match spec.convention {
                LscRealizedCorrConvention::WeightedPairwise => {
                    let (mut num, mut p_idx) = (V::zero(), 0usize);
                    for i in 0..d {
                        let sd_i = sc.rel_buf[i];
                        for j in 0..i {
                            let sd_j = sc.rel_buf[j];
                            let wij = sched.correlation_weights[p_idx];
                            num += (sc.sum_rij[p_idx] / (sd_i * sd_j)).mul_f64(wij);
                            p_idx += 1;
                        }
                    }
                    num.mul_f64(1.0 / sched.pair_weight_sum)
                }
                LscRealizedCorrConvention::IndexVarianceProxy => {
                    let (mut diag, mut cross_den) = (V::zero(), V::zero());
                    for i in 0..d {
                        let wi = sched.correlation_weights[i];
                        diag += sc.sum_r2[i].mul_f64(wi * wi);
                        let sd_i = sc.rel_buf[i];
                        for j in 0..i {
                            let wj = sched.correlation_weights[j];
                            let sd_j = sc.rel_buf[j];
                            cross_den += (sd_i * sd_j).mul_f64(2.0 * wi * wj);
                        }
                    }
                    (sum_ri2 - diag) / cross_den.max_val(V::from_f64(1e-30))
                }
            };
            aux.has_fair_metric = true;
            aux.fair_metric = rho_hat.val_lanes();
            let pay = match spec.position {
                LscPayoffPosition::Call => rho_hat.sub_f64(spec.strike).max_val(V::zero()),
                LscPayoffPosition::Put => (V::from_f64(spec.strike) - rho_hat).max_val(V::zero()),
                LscPayoffPosition::Swap => rho_hat.sub_f64(spec.strike),
            };
            (df_t * pay).mul_f64(spec.notional)
        }
        LscExoticPayoff::WorstOfAutocall(spec) => {
            let ki_redemption = if (0.5..=2.).contains(&spec.put_strike) {
                worst_last.add_f64(1. - spec.put_strike).min_val(V::one())
            } else {
                V::one() - (V::from_f64(spec.put_strike) - worst_last).max_val(V::zero())
            };
            let protected = match &spec.style {
                LscAutocallStyle::StepDown {
                    maturity_coupon, ..
                } => no_ki + no_ki.mul_f64(*maturity_coupon),
                LscAutocallStyle::PhoenixMemory { .. } => no_ki,
            };
            let mat_red = protected + ki_acc * ki_redemption;
            let total_unit = pv_acc + df_t * mat_red;
            aux.has_autocall = true;
            aux.ki_prob = ki_acc.val_lanes();
            total_unit.mul_f64(spec.notional)
        }
        LscExoticPayoff::WorstOfBarrier(spec) => {
            let intrinsic = match spec.option_type {
                OptionType::Call => worst_last.sub_f64(spec.strike).max_val(V::zero()),
                OptionType::Put => (V::from_f64(spec.strike) - worst_last).max_val(V::zero()),
            };
            let pay = match spec.barrier_kind {
                LscWorstOfBarrierKind::Vanilla => intrinsic,
                LscWorstOfBarrierKind::DownAndOut | LscWorstOfBarrierKind::UpAndOut => {
                    q_surv * intrinsic + q_hit.mul_f64(spec.rebate)
                }
                LscWorstOfBarrierKind::DownAndIn | LscWorstOfBarrierKind::UpAndIn => {
                    q_hit * intrinsic + q_surv.mul_f64(spec.rebate)
                }
            };
            (df_t * pay).mul_f64(spec.notional)
        }
        LscExoticPayoff::BasketEuropean(spec) => {
            let (initial, terminal) = match spec.single_asset_index {
                Some(i) => (prefix.spots[i], sc.s_curr[i]),
                None => (index_obs_prev, index_curr),
            };
            let direct = terminal.sub_f64(spec.strike);
            let gap = if sched.keep_moves[0] {
                let change = match spec.single_asset_index {
                    Some(i) => initial * sc.rel_buf[i].exp_m1(),
                    None => sc.index_move(&prefix.index_weights),
                };
                (terminal - initial.mul_f64(0.5))
                    .select_ge_zero(initial.sub_f64(spec.strike) + change, direct)
            } else {
                direct
            };
            let pay = match spec.option_type {
                OptionType::Call => gap.max_val(V::zero()),
                OptionType::Put => (-gap).max_val(V::zero()),
            };
            (df_t * pay).mul_f64(spec.notional)
        }
    };

    (pv, aux)
}

// =============================================================================
// 5. Reverse-Mode Tape Backends & Unified Chunk Streamer
// =============================================================================

trait LscReverseBackend: Sized {
    type Var: LscAdNum;
    fn new_active() -> Self;
    fn input_splat(&mut self, v: f64) -> Self::Var;
    fn set_mark(&mut self) -> usize;
    fn propagate_chunk(
        &mut self,
        out: Self::Var,
        valid_lanes: usize,
        scale: f64,
        peak_ops: &mut usize,
    ) -> Result<(), LscExoticError>;
    fn rewind_to_mark(&mut self);
    fn finalize_greeks(
        self,
        model: &LscCalibratedModel<f64>,
        prefix: &LscTapePrefix<Self::Var>,
    ) -> Result<LscMarketGreeks, LscExoticError>;
}

struct SimdLscBackend {
    acc: SimdAdjointAccumulator,
}

impl LscReverseBackend for SimdLscBackend {
    type Var = TapeVar8;
    fn new_active() -> Self {
        Self {
            acc: SimdAdjointAccumulator::new(),
        }
    }
    fn input_splat(&mut self, v: f64) -> TapeVar8 {
        SimdTapeScope::input_splat(v)
    }
    fn set_mark(&mut self) -> usize {
        SimdTapeScope::set_mark();
        SimdTapeScope::with_active(|t| {
            self.acc.reset_for_mark(t);
            t.mark()
        })
    }
    fn propagate_chunk(
        &mut self,
        out: TapeVar8,
        valid_lanes: usize,
        scale: f64,
        peak_ops: &mut usize,
    ) -> Result<(), LscExoticError> {
        let mut seed_arr = [0.0_f64; LSC_SIMD_LANES];
        seed_arr[..valid_lanes].fill(scale);
        SimdTapeScope::with_active(|tape| {
            *peak_ops = (*peak_ops).max(tape.len());
            self.acc
                .try_propagate_to_mark_with_seed(tape, out, F64x8::from_array(seed_arr))
                .map_err(|e| LscExoticError::TapeError(e.to_string()))
        })
    }
    fn rewind_to_mark(&mut self) {
        SimdTapeScope::rewind_to_mark();
    }
    fn finalize_greeks(
        mut self,
        model: &LscCalibratedModel<f64>,
        prefix: &LscTapePrefix<TapeVar8>,
    ) -> Result<LscMarketGreeks, LscExoticError> {
        SimdTapeScope::with_active(|tape| self.acc.propagate_mark_to_start(tape));
        let adj = self.acc.into_result();
        assemble_greeks(model, prefix, |v| adj.reduce_lanes_to_f64(v.idx))
    }
}

struct ScalarLscBackend {
    adjoints: Vec<f64>,
    mark: usize,
}

impl LscReverseBackend for ScalarLscBackend {
    type Var = RealAd<TapeVar<f64>>;
    fn new_active() -> Self {
        Self {
            adjoints: Vec::new(),
            mark: 0,
        }
    }
    fn input_splat(&mut self, v: f64) -> RealAd<TapeVar<f64>> {
        RealAd(TapeScope::with_active(|t| t.input(v)))
    }
    fn set_mark(&mut self) -> usize {
        TapeScope::set_mark();
        let m = TapeScope::with_active(|t| t.mark());
        self.mark = m;
        self.adjoints.clear();
        self.adjoints.resize(m, 0.0);
        m
    }
    fn propagate_chunk(
        &mut self,
        out: RealAd<TapeVar<f64>>,
        _valid_lanes: usize,
        scale: f64,
        peak_ops: &mut usize,
    ) -> Result<(), LscExoticError> {
        TapeScope::with_active(|tape| {
            *peak_ops = (*peak_ops).max(tape.len());
            if out.0.idx != CONST_IDX {
                self.adjoints.resize(tape.len(), 0.0);
                self.adjoints[out.0.idx as usize] += scale;
                tape.propagate_to_mark(&mut self.adjoints);
                self.adjoints.truncate(self.mark);
            }
        });
        Ok(())
    }
    fn rewind_to_mark(&mut self) {
        TapeScope::rewind_to_mark();
    }
    fn finalize_greeks(
        mut self,
        model: &LscCalibratedModel<f64>,
        prefix: &LscTapePrefix<RealAd<TapeVar<f64>>>,
    ) -> Result<LscMarketGreeks, LscExoticError> {
        TapeScope::with_active(|tape| tape.propagate_mark_to_start(&mut self.adjoints));
        let adj = self.adjoints;
        assemble_greeks(model, prefix, |v| {
            if v.0.idx == CONST_IDX {
                0.0
            } else {
                adj.get(v.0.idx as usize).copied().unwrap_or(0.0)
            }
        })
    }
}

fn assemble_greeks<V: LscAdNum>(
    model: &LscCalibratedModel<f64>,
    prefix: &LscTapePrefix<V>,
    grad: impl Fn(V) -> f64,
) -> Result<LscMarketGreeks, LscExoticError> {
    let d = prefix.d;
    let spot_deltas: Vec<f64> = prefix.spots.iter().map(|&v| grad(v)).collect();
    let constituent_vol_vegas: Vec<Vec<f64>> = prefix
        .const_quotes
        .iter()
        .map(|qs| qs.iter().map(|&v| grad(v)).collect())
        .collect();
    let constituent_parallel_vegas: Vec<f64> = model
        .market
        .constituent_surfaces
        .iter()
        .zip(&constituent_vol_vegas)
        .map(|(surf, vegas)| match surf {
            LscSmileSurface::Flat(_) | LscSmileSurface::ParametricSmile { .. } => vegas[0],
            LscSmileSurface::QuotedGrid { .. } => vegas.iter().sum(),
        })
        .collect();
    let rate_bucket_rhos: Vec<f64> = prefix.rate_buckets.iter().map(|&v| grad(v)).collect();
    let rate_rho: f64 = rate_bucket_rhos.iter().sum();
    let div_sensitivities: Vec<f64> = prefix.divs.iter().map(|&v| grad(v)).collect();

    let mut corr_cega = vec![vec![0.0_f64; d]; d];
    let mut pair_idx = 0usize;
    for i in 0..d {
        for j in 0..i {
            let g = grad(prefix.corr_lower[pair_idx]);
            corr_cega[i][j] = g;
            corr_cega[j][i] = g;
            pair_idx += 1;
        }
    }

    let lambda_parallel_sensitivity = grad(prefix.lambda_shift);
    let lambda_grid_sensitivities: Vec<Vec<f64>> = prefix
        .lc_lambdas
        .iter()
        .map(|row| row.iter().map(|&v| grad(v)).collect())
        .collect();

    let (index_quote_vegas, recalibrated_constituent_quote_vegas) =
        if let (Some(ift), Some(layout)) = (&model.calibration_ift, &model.quote_layout) {
            let flat_lam: Vec<f64> = lambda_grid_sensitivities
                .iter()
                .flatten()
                .copied()
                .collect();
            let pb = pullback_lambda(ift, layout, &flat_lam)?;
            let mut total_const = constituent_vol_vegas.clone();
            for (row, increments) in total_const.iter_mut().zip(pb.constituent_quote_adjoints) {
                for (vega, recalibration) in row.iter_mut().zip(increments) {
                    *vega += recalibration;
                }
            }
            (Some(pb.index_quote_adjoints), Some(total_const))
        } else {
            (None, None)
        };

    let greeks = LscMarketGreeks {
        spot_deltas,
        constituent_vol_vegas,
        constituent_parallel_vegas,
        rate_rho,
        rate_bucket_rhos,
        div_sensitivities,
        corr_cega,
        lambda_parallel_sensitivity,
        lambda_grid_sensitivities,
        jacobi_alpha0_sens: grad(prefix.alpha_0),
        jacobi_kappa_sens: grad(prefix.kappa_rho),
        jacobi_alpha_bar_sens: grad(prefix.alpha_bar),
        jacobi_xi_rho_sens: grad(prefix.xi_rho),
        jacobi_eta_sens: grad(prefix.eta_rho_index),
        jacobi_coupling_sens: grad(prefix.coupling_scale),
        index_quote_vegas,
        recalibrated_constituent_quote_vegas,
    };
    if !greeks.all_finite() {
        return Err(LscExoticError::Numerical(
            "non-finite AAD sensitivity encountered".into(),
        ));
    }
    Ok(greeks)
}

fn stream_mc_chunks<V: LscAdNum>(
    prefix: &LscTapePrefix<V>,
    sched: &SimSchedule,
    payoff: &LscExoticPayoff,
    mc: &LscMcConfig,
    prefix_tape_len: usize,
    mut on_chunk: impl FnMut(V, usize, f64, &mut usize) -> Result<(), LscExoticError>,
) -> Result<(f64, f64, LscSimdDiagnostics), LscExoticError> {
    let d = prefix.d;
    let n_paths = mc.n_paths;
    let inv_n = 1.0 / n_paths as f64;
    let antithetic = matches!(mc.generator, LscPathGenerator::PhiloxAntithetic { .. });
    let n_steps = sched.dts.len();
    let n_factors = d + 2;

    let mut filler = ShockChunkFiller::new(mc.generator, n_steps, n_factors);
    let mut shocks_by_step = vec![V::shock_from_lanes([0.0; LSC_SIMD_LANES]); n_steps * n_factors];
    let mut scratch = ChunkScratch::<V>::new(d);

    let mut stats = AntitheticStats::new(antithetic);
    let (mut sum_ac, mut sum_ki) = (0.0, 0.0);
    let mut metric_mean = AntitheticMean::new(false);
    let (mut has_ac, mut has_metric) = (false, false);
    let mut peak_tape_len = prefix_tape_len;
    let mut n_chunks = 0usize;
    let mut base_path = 0usize;

    while base_path < n_paths {
        let valid_lanes = (n_paths - base_path).min(V::LANES);
        filler.fill::<V>(base_path, valid_lanes, &mut shocks_by_step);
        let (pv_var, aux) = eval_lsc_chunk(prefix, sched, payoff, &shocks_by_step, &mut scratch);
        has_ac |= aux.has_autocall;
        has_metric |= aux.has_fair_metric;
        let pv_lanes = pv_var.val_lanes();
        for l in 0..valid_lanes {
            let v = pv_lanes[l];
            if !v.is_finite() {
                return Err(LscExoticError::Numerical(
                    "non-finite path present value".into(),
                ));
            }
            stats
                .push(v)
                .map_err(|e| LscExoticError::Numerical(e.to_string()))?;
            if aux.has_autocall {
                sum_ac += aux.autocall_prob[l];
                sum_ki += aux.ki_prob[l];
            }
            if aux.has_fair_metric {
                metric_mean.push(aux.fair_metric[l]);
            }
        }
        on_chunk(pv_var, valid_lanes, inv_n, &mut peak_tape_len)?;
        n_chunks += 1;
        base_path += valid_lanes;
    }

    let (price, std_error) = stats
        .finish()
        .map_err(|e| LscExoticError::Numerical(e.to_string()))?;
    let fair_metric_expectation = has_metric
        .then(|| metric_mean.finish_with_reciprocal())
        .transpose()
        .map_err(|e| LscExoticError::Numerical(e.to_string()))?;
    if fair_metric_expectation.is_some_and(|v| !v.is_finite())
        || !sum_ac.is_finite()
        || !sum_ki.is_finite()
    {
        return Err(LscExoticError::Numerical(
            "non-finite path diagnostics".into(),
        ));
    }
    let diagnostics = LscSimdDiagnostics {
        simd_lanes: V::LANES,
        n_chunks,
        prefix_tape_len,
        peak_tape_len,
        autocall_probability: has_ac.then_some(sum_ac * inv_n),
        knock_in_probability: has_ac.then_some(sum_ki * inv_n),
        fair_metric_expectation,
    };
    Ok((price, std_error, diagnostics))
}

fn run_reverse_aad_engine<B: LscReverseBackend>(
    model: &LscCalibratedModel<f64>,
    payoff: &LscExoticPayoff,
    mc: &LscMcConfig,
) -> Result<LscPricingResult, LscExoticError> {
    model.validate()?;
    let sched = validate_and_build_schedule(model.market.num_assets(), payoff, mc)?;

    let mut backend = B::new_active();
    let vars = build_prefix_vars(model, |v| backend.input_splat(v), B::Var::from_f64);
    let prefix = LscTapePrefix::build(model, &sched, vars)?;
    let prefix_tape_len = backend.set_mark();

    let (price, std_error, diagnostics) = stream_mc_chunks(
        &prefix,
        &sched,
        payoff,
        mc,
        prefix_tape_len,
        |pv, vl, sc, pk| {
            backend.propagate_chunk(pv, vl, sc, pk)?;
            backend.rewind_to_mark();
            Ok(())
        },
    )?;
    let greeks = backend.finalize_greeks(model, &prefix)?;
    Ok(LscPricingResult {
        price,
        std_error,
        greeks,
        diagnostics,
    })
}

// =============================================================================
// 6. Public Valuation Entry Points
// =============================================================================

/// Prices an LSC-calibrated exotic contract and computes all spot deltas, constituent smile
/// vegas, rate rhos, dividend sensitivities, base correlation cegas (via differentiable
/// `<TapeVar8>` Cholesky), local-correlation grid/parallel sensitivities, Jacobi parameter
/// sensitivities, and optional [`ql_ad::IftSystemSensitivity`] index quote vegas in a single
/// 8-lane `ArenaTape<F64x8>` reverse-mode SIMD-AAD sweep.
///
/// Isolates its internal SIMD tape via [`SimdTapeScope::guard`] and
/// [`SimdTapeScope::rollback_on_err`], leaving any enclosing caller tape untouched on both
/// success and error.
pub fn try_price_lsc_exotic_simd_aad(
    model: &LscCalibratedModel<f64>,
    payoff: &LscExoticPayoff,
    mc: &LscMcConfig,
) -> Result<LscPricingResult, LscExoticError> {
    SimdTapeScope::rollback_on_err(|| {
        let _guard = SimdTapeScope::guard();
        run_reverse_aad_engine::<SimdLscBackend>(model, payoff, mc)
    })
}

/// Scalar 1-lane `ArenaTape<f64>` (`TapeVar<f64>`) reverse-mode AAD parity engine for exact
/// cross-verification against 8-lane [`try_price_lsc_exotic_simd_aad`].
///
/// Isolates its internal scalar tape via [`TapeScope::guard`] and
/// [`TapeScope::rollback_on_err`], leaving any enclosing caller tape untouched.
pub fn try_price_lsc_exotic_scalar_aad(
    model: &LscCalibratedModel<f64>,
    payoff: &LscExoticPayoff,
    mc: &LscMcConfig,
) -> Result<LscPricingResult, LscExoticError> {
    TapeScope::rollback_on_err(|| {
        let _guard = TapeScope::guard();
        run_reverse_aad_engine::<ScalarLscBackend>(model, payoff, mc)
    })
}

/// Zero-tape 8-lane `F64x8` primal valuation engine (ideal for fast calibration checks,
/// smile evaluation, and central finite-difference benchmarking).
pub fn try_price_lsc_exotic_primal_simd(
    model: &LscCalibratedModel<f64>,
    payoff: &LscExoticPayoff,
    mc: &LscMcConfig,
) -> Result<(f64, f64, LscSimdDiagnostics), LscExoticError> {
    model.validate()?;
    let sched = validate_and_build_schedule(model.market.num_assets(), payoff, mc)?;
    let vars = build_prefix_vars(model, F64x8::splat, F64x8::splat);
    let prefix = LscTapePrefix::build(model, &sched, vars)?;
    stream_mc_chunks(&prefix, &sched, payoff, mc, 0, |_, _, _, _| Ok(()))
}

/// Generic `<T: Real>` LSC exotic valuation supporting `f64`, forward-mode [`ql_ad::Dual`],
/// and active scalar [`ql_ad::TapeVar`] with automatic [`TapeScope::rollback_on_err`] hygiene.
pub fn try_price_lsc_exotic_generic<T: Real>(
    model: &LscCalibratedModel<T>,
    payoff: &LscExoticPayoff,
    mc: &LscMcConfig,
) -> Result<T, LscExoticError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        let d = model.market.num_assets();
        let sched = validate_and_build_schedule(d, payoff, mc)?;

        let m = &model.market;
        let vars = build_prefix_vars(model, RealAd, RealAd);
        let mut prefix = LscTapePrefix::build(model, &sched, vars)?;
        if m.jacobi.coupling_scale.has_nonzero_derivative_lanes()
            && (m.jacobi.alpha_0.has_nonzero_derivative_lanes()
                || m.jacobi.alpha_bar.has_nonzero_derivative_lanes()
                || m.jacobi.xi_rho.has_nonzero_derivative_lanes())
        {
            prefix.stoch_active = true;
        }

        let n_steps = sched.dts.len();
        let n_factors = d + 2;
        let mut filler = ShockChunkFiller::new(mc.generator, n_steps, n_factors);
        let mut shocks_by_step = vec![0.0_f64; n_steps * n_factors];
        let mut scratch = ChunkScratch::<RealAd<T>>::new(d);

        // Preserve the generic path-by-path reduction, including a final singleton.
        let mut mean = AntitheticMean::new(false);
        for p in 0..mc.n_paths {
            filler.fill::<RealAd<T>>(p, 1, &mut shocks_by_step);
            let (pv, _) = eval_lsc_chunk(&prefix, &sched, payoff, &shocks_by_step, &mut scratch);
            if !pv.0.all_lanes_finite() {
                return Err(LscExoticError::Numerical(
                    "non-finite generic path present value".into(),
                ));
            }
            mean.push(pv.0);
        }
        let price = mean
            .finish()
            .map_err(|e| LscExoticError::Numerical(e.to_string()))?;
        if !price.all_lanes_finite() {
            return Err(LscExoticError::Numerical(
                "non-finite generic valuation output".into(),
            ));
        }
        Ok(price)
    })
}
