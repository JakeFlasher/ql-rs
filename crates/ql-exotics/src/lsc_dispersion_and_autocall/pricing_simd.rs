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

use super::calibration::split_quote_pullback;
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
use ql_math::sample_moments::AntitheticStats;
use std::simd::StdFloat;

// =============================================================================
// 1. Unified AD Numeric Abstraction (`TapeVar8`, `F64x8`, `RealAd<T: Real>`)
// =============================================================================

trait LscAdNum:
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
    fn ln(self) -> Self;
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
    fn shock_from_lanes(lanes: [f64; LSC_SIMD_LANES]) -> Self::Shock;

    #[inline(always)]
    fn safe_sqrt_nonneg(self) -> Self {
        let cond = self.sub_f64(1e-30);
        let safe_arg = cond.select_ge_zero(self, Self::one());
        cond.select_ge_zero(safe_arg.sqrt(), Self::zero())
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Debug)]
struct RealAd<T: Real>(T);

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
    fn exp(self) -> Self {
        Self(self.0.exp())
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
    #[inline(always)]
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
    fn exp(self) -> Self {
        <F64x8 as SimdReal>::exp(self)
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
        let diff = self - threshold;
        let zero = F64x8::splat(0.0);
        let one = F64x8::splat(1.0);
        if half_width <= 0.0 {
            return diff.simd_ge(zero).select(one, zero);
        }
        let u = diff / F64x8::splat(half_width);
        let le_m1 = u.simd_le(F64x8::splat(-1.0));
        let ge_p1 = u.simd_ge(one);
        let ub = (!(le_m1 | ge_p1)).select(u, zero);
        let u2 = ub * ub;
        let poly = F64x8::splat(0.5)
            + ub * (F64x8::splat(15.0 / 16.0)
                + u2 * (F64x8::splat(-5.0 / 8.0) + u2 * F64x8::splat(3.0 / 16.0)));
        le_m1.select(zero, ge_p1.select(one, poly))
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
    fn exp(self) -> Self {
        TapeVar8::exp(self)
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
    if temp <= 1e-12 || xs.len() == 1 {
        return m;
    }
    let inv_tau = 1.0 / temp;
    let mut sum = V::zero();
    for &x in xs {
        sum += (m - x).mul_f64(inv_tau).exp();
    }
    m - sum.mul_f64(1.0 / xs.len() as f64).ln().mul_f64(temp)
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
        let n = x.len();
        if n <= 1 {
            return Self {
                x,
                y,
                slopes: vec![V::zero(); n],
                curvatures: vec![V::zero(); n],
            };
        }
        let mut h = Vec::with_capacity(n - 1);
        let mut sec = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let hi = x[i + 1] - x[i];
            h.push(hi);
            sec.push((y[i + 1] - y[i]).mul_f64(1.0 / hi));
        }
        let mut slopes = vec![V::zero(); n];
        for i in 1..n - 1 {
            let (s_l, s_r) = (sec[i - 1], sec[i]);
            let (sl0, sr0) = (s_l.val_lanes()[0], s_r.val_lanes()[0]);
            if sl0 * sr0 > 0.0 {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                let denom = s_r.mul_f64(w1) + s_l.mul_f64(w2);
                if denom.val_lanes()[0].abs() > 1e-30 {
                    let raw = (s_l * s_r).mul_f64(w1 + w2) / denom;
                    let (lim_l, lim_r) = (s_l.mul_f64(2.4), s_r.mul_f64(2.4));
                    slopes[i] = if sl0 > 0.0 {
                        raw.min_val(lim_l).min_val(lim_r)
                    } else {
                        raw.max_val(lim_l).max_val(lim_r)
                    };
                }
            }
        }
        for i in 0..n - 1 {
            let s = sec[i];
            if s.val_lanes()[0].abs() > 1e-30 {
                let sum_alpha = (slopes[i] + slopes[i + 1]) / s;
                if sum_alpha.val_lanes()[0] > 2.4 {
                    let scale = V::from_f64(2.4) / sum_alpha;
                    slopes[i] *= scale;
                    slopes[i + 1] *= scale;
                }
            }
        }
        let mut curvatures = vec![V::zero(); n];
        for i in 1..n - 1 {
            if sec[i - 1].val_lanes()[0] * sec[i].val_lanes()[0] > 0.0 {
                let d_l = (slopes[i] - slopes[i - 1]).mul_f64(1.0 / h[i - 1]);
                let d_r = (slopes[i + 1] - slopes[i]).mul_f64(1.0 / h[i]);
                let raw_c =
                    (d_l.mul_f64(h[i]) + d_r.mul_f64(h[i - 1])).mul_f64(1.0 / (h[i - 1] + h[i]));
                let abs_s_min = sec[i - 1].abs().min_val(sec[i].abs());
                let c_cap = abs_s_min
                    .mul_f64(0.4)
                    .min_val(slopes[i].abs().mul_f64(4.0))
                    .mul_f64(1.0 / h[i - 1].max(h[i]));
                curvatures[i] = raw_c.max_val(-c_cap).min_val(c_cap);
            }
        }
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
        let h = self.x[i + 1] - self.x[i];
        let inv_h = 1.0 / h;
        let u = z.sub_f64(self.x[i]).mul_f64(inv_h);
        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u3 * u;
        let u5 = u4 * u;
        let hm0 = self.slopes[i].mul_f64(h);
        let hm1 = self.slopes[i + 1].mul_f64(h);
        let h2c0 = self.curvatures[i].mul_f64(h * h);
        let h2c1 = self.curvatures[i + 1].mul_f64(h * h);

        let h01 = u3.mul_f64(10.0) - u4.mul_f64(15.0) + u5.mul_f64(6.0);
        let val = (V::one() - h01) * self.y[i]
            + h01 * self.y[i + 1]
            + (u - u3.mul_f64(6.0) + u4.mul_f64(8.0) - u5.mul_f64(3.0)) * hm0
            + (-u3.mul_f64(4.0) + u4.mul_f64(7.0) - u5.mul_f64(3.0)) * hm1
            + (u2 - u3.mul_f64(3.0) + u4.mul_f64(3.0) - u5).mul_f64(0.5) * h2c0
            + (u3 - u4.mul_f64(2.0) + u5).mul_f64(0.5) * h2c1;
        if !need_derivs {
            return (val, V::zero(), V::zero());
        }
        let dh01 = u2.mul_f64(30.0) - u3.mul_f64(60.0) + u4.mul_f64(30.0);
        let d1 = (-dh01 * self.y[i]
            + dh01 * self.y[i + 1]
            + (V::one() - u2.mul_f64(18.0) + u3.mul_f64(32.0) - u4.mul_f64(15.0)) * hm0
            + (-u2.mul_f64(12.0) + u3.mul_f64(28.0) - u4.mul_f64(15.0)) * hm1
            + (u.mul_f64(2.0) - u2.mul_f64(9.0) + u3.mul_f64(12.0) - u4.mul_f64(5.0)).mul_f64(0.5)
                * h2c0
            + (u2.mul_f64(3.0) - u3.mul_f64(8.0) + u4.mul_f64(5.0)).mul_f64(0.5) * h2c1)
            .mul_f64(inv_h);

        let d2h01 = u.mul_f64(60.0) - u2.mul_f64(180.0) + u3.mul_f64(120.0);
        let d2 = (-d2h01 * self.y[i]
            + d2h01 * self.y[i + 1]
            + (-u.mul_f64(36.0) + u2.mul_f64(96.0) - u3.mul_f64(60.0)) * hm0
            + (-u.mul_f64(24.0) + u2.mul_f64(84.0) - u3.mul_f64(60.0)) * hm1
            + (V::one() - u.mul_f64(9.0) + u2.mul_f64(18.0) - u3.mul_f64(10.0)) * h2c0
            + (u.mul_f64(3.0) - u2.mul_f64(12.0) + u3.mul_f64(10.0)) * h2c1)
            .mul_f64(inv_h * inv_h);
        (val, d1, d2)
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
    fn from_quotes(template: &LscSmileSurface<f64>, quotes: &[V]) -> Self {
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
                if t <= expiries[0] {
                    let inv_t0 = 1.0 / expiries[0];
                    let (w0, w0_y, w0_yy) = var_slices[0].eval_jet(y);
                    let v0 = w0
                        .mul_f64(inv_t0)
                        .max_val(V::from_f64(MIN_VOL_FLOOR * MIN_VOL_FLOOR));
                    let v0_y = w0_y.mul_f64(inv_t0);
                    let v0_yy = w0_yy.mul_f64(inv_t0);
                    let one_m = V::one() - (y * v0_y) / v0.mul_f64(2.0);
                    let v0_y2 = v0_y * v0_y;
                    let g = one_m * one_m
                        + (v0_yy.mul_f64(0.5) - v0_y2 / v0.mul_f64(4.0)).mul_f64(t)
                        - v0_y2.mul_f64(0.0625 * t * t);
                    return (v0 / g.max_val(V::from_f64(MIN_DUPIRE_DENOM)))
                        .sqrt()
                        .max_val(V::from_f64(MIN_VOL_FLOOR))
                        .min_val(V::from_f64(MAX_VOL_CAP));
                }
                let m_len = expiries.len();
                let (w, w_t, w_y, w_yy) = if m_len == 1 || t >= expiries[m_len - 1] {
                    let t_last = expiries[m_len - 1];
                    let (wl, wly, wlyy) = var_slices[m_len - 1].eval_jet(y);
                    let sc = t / t_last;
                    (
                        wl.mul_f64(sc),
                        wl.mul_f64(1.0 / t_last),
                        wly.mul_f64(sc),
                        wlyy.mul_f64(sc),
                    )
                } else {
                    let idx = expiries.partition_point(|&tk| tk <= t).saturating_sub(1);
                    let (t0, t1) = (expiries[idx], expiries[idx + 1]);
                    let dt = t1 - t0;
                    let a = (t - t0) / dt;
                    let (w0, w0y, w0yy) = var_slices[idx].eval_jet(y);
                    let (w1, w1y, w1yy) = var_slices[idx + 1].eval_jet(y);
                    (
                        w0.mul_f64(1.0 - a) + w1.mul_f64(a),
                        (w1 - w0).mul_f64(1.0 / dt),
                        w0y.mul_f64(1.0 - a) + w1y.mul_f64(a),
                        w0yy.mul_f64(1.0 - a) + w1yy.mul_f64(a),
                    )
                };
                let w_safe = w.max_val(V::from_f64(1e-12));
                let term1 = V::one() - (y * w_y) / w_safe.mul_f64(2.0);
                let g = term1 * term1
                    - (w_y * w_y) * (V::from_f64(0.25) / w_safe + V::from_f64(0.0625))
                    + w_yy.mul_f64(0.5);
                let num = w_t.max_val(V::from_f64(MIN_VOL_FLOOR * MIN_VOL_FLOOR));
                (num / g.max_val(V::from_f64(MIN_DUPIRE_DENOM)))
                    .sqrt()
                    .max_val(V::from_f64(MIN_VOL_FLOOR))
                    .min_val(V::from_f64(MAX_VOL_CAP))
            }
        }
    }
}

#[inline]
fn dupire_from_sigma_jet<V: LscAdNum>(t: f64, y: V, sig: V, sig_y: V, sig_yy: V) -> V {
    let one_m = V::one() - y * sig_y / sig;
    let s_sy = sig * sig_y;
    let g = one_m * one_m + (sig * sig_yy).mul_f64(t) - (s_sy * s_sy).mul_f64(0.25 * t * t);
    ((sig * sig) / g.max_val(V::from_f64(MIN_DUPIRE_DENOM)))
        .sqrt()
        .max_val(V::from_f64(MIN_VOL_FLOOR))
        .min_val(V::from_f64(MAX_VOL_CAP))
}

// =============================================================================
// 3. Simulation Time Grid & Shared Market Prefix (`0..mark`)
// =============================================================================

struct SimSchedule {
    times: Vec<f64>,
    dts: Vec<f64>,
    sqrt_dts: Vec<f64>,
    obs_idx: Vec<Option<usize>>,
    obs_times: Vec<f64>,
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
                if (*ts.last().unwrap() - s.maturity).abs() > 1e-10 {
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
    times.push(0.0);
    let mut prev = 0.0;
    for (k, &tk) in obs_times.iter().enumerate() {
        let dt_sub = (tk - prev) / sub as f64;
        let sqrt_dt_sub = dt_sub.sqrt();
        for s in 0..sub {
            times.push(if s + 1 == sub {
                tk
            } else {
                prev + dt_sub * (s + 1) as f64
            });
            dts.push(dt_sub);
            sqrt_dts.push(sqrt_dt_sub);
            obs_idx.push((s + 1 == sub).then_some(k));
        }
        prev = tk;
    }
    Ok(SimSchedule {
        times,
        dts,
        sqrt_dts,
        obs_idx,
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

fn collect_lower_corr<V>(corr: &[Vec<f64>], mut map: impl FnMut(f64) -> V) -> Vec<V> {
    let d = corr.len();
    let mut out = Vec::with_capacity(d * (d - 1) / 2);
    for (i, row) in corr.iter().enumerate() {
        for &c in row.iter().take(i) {
            out.push(map(c));
        }
    }
    out
}

fn build_prefix_vars_f64<V: LscAdNum>(
    model: &LscCalibratedModel<f64>,
    mut input: impl FnMut(f64) -> V,
) -> PrefixVars<V> {
    let m = &model.market;
    PrefixVars {
        spots: m.spots.iter().map(|&v| input(v)).collect(),
        index_weights: m.index_weights.iter().map(|&v| V::from_f64(v)).collect(),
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

fn eval_rate_integrated<V: LscAdNum>(template: &LscRateSchedule<f64>, buckets: &[V], t: f64) -> V {
    if t <= 0.0 {
        return V::zero();
    }
    match template {
        LscRateSchedule::Flat(_) => buckets[0].mul_f64(t),
        LscRateSchedule::PiecewiseConstant { times, .. } => {
            let mut acc = V::zero();
            let mut prev = 0.0;
            for (&tk, &rk) in times.iter().zip(buckets) {
                if t <= tk {
                    return acc + rk.mul_f64(t - prev);
                }
                acc += rk.mul_f64(tk - prev);
                prev = tk;
            }
            acc + buckets[buckets.len() - 1].mul_f64(t - prev)
        }
    }
}

fn build_cholesky_ad<V: LscAdNum>(d: usize, corr_lower: &[V]) -> Result<Vec<V>, LscExoticError> {
    let mut l = vec![V::zero(); d * d];
    let mut corr_mat = vec![V::zero(); d * d];
    let mut pair_idx = 0usize;
    for i in 0..d {
        corr_mat[i * d + i] = V::one();
        for j in 0..i {
            let c = corr_lower[pair_idx];
            corr_mat[i * d + j] = c;
            corr_mat[j * d + i] = c;
            pair_idx += 1;
        }
    }
    for i in 0..d {
        for j in 0..=i {
            let mut sum = corr_mat[i * d + j];
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                let pivot = sum.val_lanes()[0];
                if !pivot.is_finite() || pivot <= MIN_CHOLESKY_PIVOT {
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
    fn build(
        model_f64: &LscCalibratedModel<f64>,
        sched: &SimSchedule,
        vars: PrefixVars<V>,
    ) -> Result<Self, LscExoticError> {
        let d = model_f64.market.num_assets();
        let chol_l0 = build_cholesky_ad(d, &vars.corr_lower)?;
        let const_surfaces = model_f64
            .market
            .constituent_surfaces
            .iter()
            .zip(&vars.const_quotes)
            .map(|(tmpl, qs)| AdSmileSurface::from_quotes(tmpl, qs))
            .collect();
        let lc_slices = model_f64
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
        let stoch_active = model_f64.market.jacobi.is_stochastic_active()
            || xi_rho.val_lanes()[0] > 0.0
            || coupling_scale.val_lanes()[0] > 0.0
            || alpha_0.val_lanes()[0].abs() > 0.0
            || alpha_bar.val_lanes()[0].abs() > 0.0;

        let n_steps = sched.dts.len();
        let mut step_rates = Vec::with_capacity(n_steps);
        let mut step_fwds = Vec::with_capacity(n_steps);
        let mut step_exp_kappa = Vec::with_capacity(n_steps);
        for s in 0..n_steps {
            let (t0, t1, dt) = (sched.times[s], sched.times[s + 1], sched.dts[s]);
            let int0 = eval_rate_integrated(&model_f64.market.rate, &vars.rate_buckets, t0);
            let int1 = eval_rate_integrated(&model_f64.market.rate, &vars.rate_buckets, t1);
            step_rates.push((int1 - int0).mul_f64(1.0 / dt));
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
            .map(|&t| (-eval_rate_integrated(&model_f64.market.rate, &vars.rate_buckets, t)).exp())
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
            lc_times: model_f64.local_correlation.times.clone(),
            lc_lambdas: vars.lc_lambdas,
            lc_slices,
            lambda_shift: vars.lambda_shift,
            lambda_max: model_f64.local_correlation.lambda_max,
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
    let mut q_surv = V::one();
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
            let s_next = si * (drift + lv * dw_i).exp();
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
                    let r_idx = (index_curr / index_obs_prev).ln();
                    sum_ri2 += c_m * r_idx * r_idx;
                    for i in 0..d {
                        let r_i = (sc.s_curr[i] / sc.s_obs_prev[i]).ln();
                        sc.sum_r2[i] += c_m * r_i * r_i;
                    }
                    sc.s_obs_prev.copy_from_slice(&sc.s_curr);
                    index_obs_prev = index_curr;
                }
                LscExoticPayoff::RealizedCorrelation(_) => {
                    let r_idx = (index_curr / index_obs_prev).ln();
                    sum_ri2 += r_idx * r_idx;
                    for i in 0..d {
                        let r_i = (sc.s_curr[i] / sc.s_obs_prev[i]).ln();
                        sc.rel_buf[i] = r_i;
                        sc.sum_r2[i] += r_i * r_i;
                    }
                    sc.s_obs_prev.copy_from_slice(&sc.s_curr);
                    let mut p_idx = 0usize;
                    for i in 0..d {
                        for j in 0..i {
                            sc.sum_rij[p_idx] += sc.rel_buf[i] * sc.rel_buf[j];
                            p_idx += 1;
                        }
                    }
                    index_obs_prev = index_curr;
                }
                LscExoticPayoff::WorstOfAutocall(spec) => {
                    for i in 0..d {
                        sc.rel_buf[i] = sc.s_curr[i].mul_f64(1.0 / spec.initial_fixings[i]);
                    }
                    let w = smooth_min_ad(&sc.rel_buf, spec.smooth_min_temp);
                    worst_last = w;
                    let df_k = prefix.obs_dfs[k];
                    match &spec.style {
                        LscAutocallStyle::StepDown {
                            autocall_barriers,
                            redemption_bonuses,
                            ..
                        } => {
                            let b_call = autocall_barriers[k];
                            if b_call.is_finite() {
                                let call = w.smooth_heaviside_c2(
                                    V::from_f64(b_call),
                                    spec.barrier_smoothing_eps,
                                );
                                pv_acc +=
                                    (alive * df_k * call).mul_f64(1.0 + redemption_bonuses[k]);
                                alive *= V::one() - call;
                            }
                        }
                        LscAutocallStyle::PhoenixMemory {
                            autocall_barriers,
                            redemption_bonuses,
                            coupon_barriers,
                            coupon_rates,
                            memory_coupon,
                        } => {
                            let b_cpn = coupon_barriers[k];
                            let cp = if b_cpn.is_infinite() {
                                if b_cpn.is_sign_negative() {
                                    V::one()
                                } else {
                                    V::zero()
                                }
                            } else {
                                w.smooth_heaviside_c2(
                                    V::from_f64(b_cpn),
                                    spec.barrier_smoothing_eps,
                                )
                            };
                            let cpn = mem_cpn.add_f64(coupon_rates[k]);
                            pv_acc += alive * df_k * cp * cpn;
                            mem_cpn = if *memory_coupon {
                                (V::one() - cp) * cpn
                            } else {
                                V::zero()
                            };
                            let b_call = autocall_barriers[k];
                            if b_call.is_finite() {
                                let call = w.smooth_heaviside_c2(
                                    V::from_f64(b_call),
                                    spec.barrier_smoothing_eps,
                                );
                                pv_acc +=
                                    (alive * df_k * call).mul_f64(1.0 + redemption_bonuses[k]);
                                alive *= V::one() - call;
                            }
                        }
                    }
                    if spec.knock_in_barrier > 0.0 {
                        let hit = V::from_f64(spec.knock_in_barrier)
                            .smooth_heaviside_c2(w, spec.barrier_smoothing_eps);
                        ki_acc = if spec.observe_ki_all_dates {
                            ki_acc + (V::one() - ki_acc) * hit
                        } else {
                            hit
                        };
                    }
                }
                LscExoticPayoff::WorstOfBarrier(spec) => {
                    for i in 0..d {
                        sc.rel_buf[i] = sc.s_curr[i].mul_f64(1.0 / spec.initial_fixings[i]);
                    }
                    let w = smooth_min_ad(&sc.rel_buf, spec.smooth_min_temp);
                    worst_last = w;
                    let breach = match spec.barrier_kind {
                        LscWorstOfBarrierKind::Vanilla => V::zero(),
                        LscWorstOfBarrierKind::DownAndIn | LscWorstOfBarrierKind::DownAndOut => {
                            V::from_f64(spec.barrier)
                                .smooth_heaviside_c2(w, spec.barrier_smoothing_eps)
                        }
                        LscWorstOfBarrierKind::UpAndIn | LscWorstOfBarrierKind::UpAndOut => w
                            .smooth_heaviside_c2(
                                V::from_f64(spec.barrier),
                                spec.barrier_smoothing_eps,
                            ),
                    };
                    q_surv *= V::one() - breach;
                }
                LscExoticPayoff::BasketEuropean(_) => {}
            }
        }
    }

    let df_t = prefix.obs_dfs[m_obs - 1];
    let mut aux = PathAuxMetrics {
        autocall_prob: [0.0; LSC_SIMD_LANES],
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
            let rho_hat = match spec.convention {
                LscRealizedCorrConvention::WeightedPairwise => {
                    let (mut num, mut den_w, mut p_idx) = (V::zero(), 0.0_f64, 0usize);
                    for i in 0..d {
                        let sd_i = sc.sum_r2[i].max_val(V::from_f64(1e-30)).sqrt();
                        for j in 0..i {
                            let sd_j = sc.sum_r2[j].max_val(V::from_f64(1e-30)).sqrt();
                            let wij = spec.constituent_weights[i] * spec.constituent_weights[j];
                            num += (sc.sum_rij[p_idx] / (sd_i * sd_j)).mul_f64(wij);
                            den_w += wij;
                            p_idx += 1;
                        }
                    }
                    num.mul_f64(1.0 / den_w)
                }
                LscRealizedCorrConvention::IndexVarianceProxy => {
                    let w_sum: f64 = spec.constituent_weights.iter().sum();
                    let (mut diag, mut cross_den) = (V::zero(), V::zero());
                    for i in 0..d {
                        let wi = spec.constituent_weights[i] / w_sum;
                        diag += sc.sum_r2[i].mul_f64(wi * wi);
                        let sd_i = sc.sum_r2[i].max_val(V::from_f64(1e-30)).sqrt();
                        for j in 0..i {
                            let wj = spec.constituent_weights[j] / w_sum;
                            let sd_j = sc.sum_r2[j].max_val(V::from_f64(1e-30)).sqrt();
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
            let put_loss = ki_acc * (V::from_f64(spec.put_strike) - worst_last).max_val(V::zero());
            let mat_red = match &spec.style {
                LscAutocallStyle::StepDown {
                    maturity_coupon, ..
                } => V::one() + (V::one() - ki_acc).mul_f64(*maturity_coupon) - put_loss,
                LscAutocallStyle::PhoenixMemory { .. } => V::one() - put_loss,
            };
            let total_unit = pv_acc + alive * df_t * mat_red;
            aux.has_autocall = true;
            let (surv_l, ki_l) = (alive.val_lanes(), ki_acc.val_lanes());
            for l in 0..V::LANES {
                aux.autocall_prob[l] = 1.0 - surv_l[l];
                aux.ki_prob[l] = surv_l[l] * ki_l[l];
            }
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
                    q_surv * intrinsic + (V::one() - q_surv).mul_f64(spec.rebate)
                }
                LscWorstOfBarrierKind::DownAndIn | LscWorstOfBarrierKind::UpAndIn => {
                    (V::one() - q_surv) * intrinsic + q_surv.mul_f64(spec.rebate)
                }
            };
            (df_t * pay).mul_f64(spec.notional)
        }
        LscExoticPayoff::BasketEuropean(spec) => {
            let und = match spec.single_asset_index {
                Some(idx) => sc.s_curr[idx],
                None => index_curr,
            };
            let pay = match spec.option_type {
                OptionType::Call => und.sub_f64(spec.strike).max_val(V::zero()),
                OptionType::Put => (V::from_f64(spec.strike) - und).max_val(V::zero()),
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
            if flat_lam.len() == ift.j_theta.nrows() {
                let pb = split_quote_pullback(&ift.vjp(&flat_lam), layout)?;
                let mut total_const = constituent_vol_vegas.clone();
                for (i, pb_row) in pb.constituent_quote_adjoints.iter().enumerate() {
                    if i < total_const.len() && pb_row.len() == total_const[i].len() {
                        for (q, &pb_v) in pb_row.iter().enumerate() {
                            total_const[i][q] += pb_v;
                        }
                    }
                }
                (Some(pb.index_quote_adjoints), Some(total_const))
            } else {
                (None, None)
            }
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
    let (mut sum_ac, mut sum_ki, mut sum_metric) = (0.0, 0.0, 0.0);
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
                sum_metric += aux.fair_metric[l];
            }
        }
        on_chunk(pv_var, valid_lanes, inv_n, &mut peak_tape_len)?;
        n_chunks += 1;
        base_path += valid_lanes;
    }

    let (price, std_error) = stats
        .finish()
        .map_err(|e| LscExoticError::Numerical(e.to_string()))?;
    let diagnostics = LscSimdDiagnostics {
        simd_lanes: V::LANES,
        n_chunks,
        prefix_tape_len,
        peak_tape_len,
        autocall_probability: has_ac.then_some(sum_ac * inv_n),
        knock_in_probability: has_ac.then_some(sum_ki * inv_n),
        fair_metric_expectation: has_metric.then_some(sum_metric * inv_n),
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
    let vars = build_prefix_vars_f64(model, |v| backend.input_splat(v));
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
    let vars = build_prefix_vars_f64(model, F64x8::splat);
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
        let model_f64 = model.to_f64();
        let d = model.market.num_assets();
        let sched = validate_and_build_schedule(d, payoff, mc)?;

        let m = &model.market;
        let mut corr_lower = Vec::with_capacity(d * (d - 1) / 2);
        for (i, row) in m.base_correlation.iter().enumerate() {
            for (j, &c_ij) in row.iter().enumerate().take(i) {
                corr_lower.push(RealAd((c_ij + m.base_correlation[j][i]) * 0.5));
            }
        }
        let vars = PrefixVars {
            spots: m.spots.iter().copied().map(RealAd).collect(),
            index_weights: m.index_weights.iter().copied().map(RealAd).collect(),
            const_quotes: m
                .constituent_surfaces
                .iter()
                .map(|s| s.quote_values().into_iter().map(RealAd).collect())
                .collect(),
            rate_buckets: match &m.rate {
                LscRateSchedule::Flat(r) => vec![RealAd(*r)],
                LscRateSchedule::PiecewiseConstant { rates, .. } => {
                    rates.iter().copied().map(RealAd).collect()
                }
            },
            divs: m.div_yields.iter().copied().map(RealAd).collect(),
            corr_lower,
            lc_lambdas: model
                .local_correlation
                .lambdas
                .iter()
                .map(|row| row.iter().copied().map(RealAd).collect())
                .collect(),
            lambda_shift: RealAd(model.local_correlation.lambda_shift),
            jacobi: [
                RealAd(m.jacobi.alpha_0),
                RealAd(m.jacobi.kappa_rho),
                RealAd(m.jacobi.alpha_bar),
                RealAd(m.jacobi.xi_rho),
                RealAd(m.jacobi.eta_rho_index),
                RealAd(m.jacobi.coupling_scale),
            ],
        };
        let mut prefix = LscTapePrefix::build(&model_f64, &sched, vars)?;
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

        let mut total = T::zero();
        for p in 0..mc.n_paths {
            filler.fill::<RealAd<T>>(p, 1, &mut shocks_by_step);
            let (pv, _) = eval_lsc_chunk(&prefix, &sched, payoff, &shocks_by_step, &mut scratch);
            if !pv.0.all_lanes_finite() {
                return Err(LscExoticError::Numerical(
                    "non-finite generic path present value".into(),
                ));
            }
            total += pv.0;
        }
        let price = total / (mc.n_paths as f64);
        if !price.all_lanes_finite() {
            return Err(LscExoticError::Numerical(
                "non-finite generic valuation output".into(),
            ));
        }
        Ok(price)
    })
}
