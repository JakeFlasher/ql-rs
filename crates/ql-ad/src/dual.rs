use crate::scalar::{Jet2Term, RationalJet2Term, Real, ScaledJetCoeff, WideVal, sym_rational_hess};
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use core::simd::prelude::{SimdFloat, SimdPartialEq, SimdPartialOrd};
use core::simd::{Mask, Simd};
use std::cmp::Ordering;

#[inline(always)]
pub(crate) fn cdf0(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}
#[inline(always)]
pub(crate) fn pdf0(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

#[inline(always)]
pub(crate) fn tanh_with_slope(x: f64) -> (f64, f64) {
    let value = x.tanh();
    // The primal can round to ±1 long before the slope underflows.
    let slope = if x.abs() < 2.0 {
        1.0 - value * value
    } else {
        x.cosh().recip().powi(2)
    };
    (value, slope)
}

#[inline(always)]
pub(crate) fn erf_partials(x: f64) -> (f64, f64) {
    let first = 2.0 / std::f64::consts::PI.sqrt() * (-x * x).exp();
    (first, -2.0 * (x * first))
}

#[inline(always)]
pub(crate) fn normal_pdf_jet(x: f64) -> (f64, f64, f64) {
    let p = pdf0(x);
    let second = if p == 0.0 && x.is_finite() {
        0.0
    } else {
        (x * x - 1.0) * p
    };
    (p, -x * p, second)
}

#[inline]
fn mul_add_lanes<T: Real>(x: T, a: T, b: T) -> T {
    let result = x * a + b;
    if result.all_lanes_finite()
        || !x.all_lanes_finite()
        || !a.all_lanes_finite()
        || !b.all_lanes_finite()
    {
        return result;
    }
    // Contract the complete jet if a product overflowed before cancellation.
    let one = ScaledJetCoeff::from_f64(1.0);
    T::sum_products(&[(one, [x, a]), (one, [b, T::one()])])
}

#[inline(always)]
pub(crate) fn frexp_bits(x: f64) -> (f64, i32) {
    let mut bits = x.to_bits();
    let mut ee = ((bits >> 52) & 0x7ff) as i32;
    if ee == 0 {
        if x == 0.0 {
            return (x, 0);
        }
        bits = (x * f64::from_bits(0x4350_0000_0000_0000)).to_bits();
        ee = ((bits >> 52) & 0x7ff) as i32 - 54;
    } else if ee == 0x7ff {
        return (x, 0);
    }
    let m = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | 0x3fe0_0000_0000_0000);
    (m, ee - 1022)
}

#[inline(always)]
pub(crate) fn scalbn_bits(mut x: f64, mut n: i32) -> f64 {
    const EXP_MAX: i32 = 1023;
    const EXP_MIN: i32 = -1022;
    const F_EXP_MAX: f64 = f64::from_bits(0x7fe0_0000_0000_0000);
    const F_SUBNORM_SCALE: f64 = f64::from_bits(0x0360_0000_0000_0000);
    const SUBNORM_ADD: i32 = 969;

    if n > EXP_MAX {
        x *= F_EXP_MAX;
        n -= EXP_MAX;
        if n > EXP_MAX {
            x *= F_EXP_MAX;
            n -= EXP_MAX;
            if n > EXP_MAX {
                n = EXP_MAX;
            }
        }
    } else if n < EXP_MIN {
        x *= F_SUBNORM_SCALE;
        n += SUBNORM_ADD;
        if n < EXP_MIN {
            x *= F_SUBNORM_SCALE;
            n += SUBNORM_ADD;
            if n < EXP_MIN {
                n = EXP_MIN;
            }
        }
    }
    x * f64::from_bits(((1023 + n) as u64) << 52)
}

// Sum quotient-recurrence products in separate binary scales. In particular,
// neither 1/b nor a derivative times the primal quotient need be representable.
#[inline]
fn quotient_lane<const M: usize>(terms: [(f64, f64); M], b: f64) -> f64 {
    let mut single = None;
    let mut idx = 0;
    while idx < M {
        let (x, y) = terms[idx];
        if x != 0.0 && y != 0.0 {
            if single.is_some() {
                single = None;
                break;
            }
            single = Some((x, y));
        }
        idx += 1;
    }
    if let Some((x, y)) = single {
        let divided = x / b;
        let candidate = divided * y;
        if divided.is_finite()
            && divided.abs() >= f64::MIN_POSITIVE
            && candidate.is_finite()
            && candidate.abs() >= f64::MIN_POSITIVE
        {
            return candidate;
        }
    }
    let mut products = [(0.0, 0_i32); M];
    let mut k = 0;
    while k < M {
        let (x, y) = terms[k];
        if x != 0.0 && y != 0.0 {
            if !x.is_finite() || !y.is_finite() {
                let mut s = 0.0;
                for &(tx, ty) in &terms {
                    s += tx * ty;
                }
                return s / b;
            }
            let (mx, ex) = frexp_bits(x);
            let (my, ey) = frexp_bits(y);
            products[k] = (mx * my, ex.wrapping_add(ey));
        }
        k += 1;
    }
    // Cancel large terms before adding smaller ones; renormalize after each sum.
    let mut i = 1;
    while i < M {
        let cur = products[i];
        let mut j = i;
        while j > 0 && j < M && products[j - 1].1 < cur.1 {
            products[j] = products[j - 1];
            j -= 1;
        }
        if j < M {
            products[j] = cur;
        }
        i += 1;
    }
    let (mut sum, mut exponent) = (0.0, 0_i32);
    let mut p = 0;
    while p < M {
        let (m, e) = products[p];
        if m != 0.0 {
            if sum == 0.0 {
                (sum, exponent) = (m, e);
            } else {
                let common = exponent.max(e);
                sum = scalbn_bits(sum, exponent.wrapping_sub(common))
                    + scalbn_bits(m, e.wrapping_sub(common));
                let (mantissa, shift) = frexp_bits(sum);
                (sum, exponent) = (mantissa, common.wrapping_add(shift));
            }
        }
        p += 1;
    }
    let (mb, eb) = frexp_bits(b);
    // scalbn_bits uses staged powers of two, including for subnormal denominators.
    scalbn_bits(sum / mb, exponent.wrapping_sub(eb))
}

const DIVISION_LOWER_BITS: u64 = 0x37f0_0000_0000_0000;
const DIVISION_UPPER_BITS: u64 = 0x47f0_0000_0000_0000;
const DIVISION_LOWER: f64 = f64::from_bits(DIVISION_LOWER_BITS);
const DIVISION_UPPER: f64 = f64::from_bits(DIVISION_UPPER_BITS);

#[inline(always)]
fn is_finite_fp(x: f64) -> bool {
    x.abs() < f64::INFINITY
}

#[inline(always)]
fn denominator_in_division_box(x: f64) -> bool {
    let ax = x.abs();
    (DIVISION_LOWER..=DIVISION_UPPER).contains(&ax)
}

#[inline(always)]
fn lane_in_division_box(x: f64) -> bool {
    let ax = x.abs();
    ((ax == 0.0) | (ax >= DIVISION_LOWER)) & (ax <= DIVISION_UPPER)
}

#[inline(always)]
fn simd_lanes_in_division_box<const L: usize>(v: Simd<f64, L>) -> Mask<i64, L> {
    let ax = v.abs();
    (ax.simd_eq(Simd::splat(0.0)) | ax.simd_ge(Simd::splat(DIVISION_LOWER)))
        & ax.simd_le(Simd::splat(DIVISION_UPPER))
}

#[inline(always)]
fn dual_lanes_in_division_box<const N: usize>(d: &[f64; N]) -> bool {
    let mut i = 0;
    let mut ok = true;
    if N >= 4 {
        let mut m4 = Mask::splat(true);
        while i + 4 <= N {
            m4 &= simd_lanes_in_division_box(Simd::<f64, 4>::from_slice(&d[i..i + 4]));
            i += 4;
        }
        ok &= m4.all();
    }
    if i + 2 <= N {
        ok &= simd_lanes_in_division_box(Simd::<f64, 2>::from_slice(&d[i..i + 2])).all();
        i += 2;
    }
    if i < N {
        ok &= lane_in_division_box(d[i]);
    }
    ok
}

#[inline(always)]
fn simd_all_finite<const N: usize>(d: &[f64; N]) -> bool {
    let mut i = 0;
    let mut ok = true;
    if N >= 4 {
        let inf4 = Simd::<f64, 4>::splat(f64::INFINITY);
        let mut m4 = Mask::splat(true);
        while i + 4 <= N {
            m4 &= Simd::<f64, 4>::from_slice(&d[i..i + 4]).abs().simd_lt(inf4);
            i += 4;
        }
        ok &= m4.all();
    }
    if i + 2 <= N {
        let inf2 = Simd::<f64, 2>::splat(f64::INFINITY);
        ok &= Simd::<f64, 2>::from_slice(&d[i..i + 2])
            .abs()
            .simd_lt(inf2)
            .all();
        i += 2;
    }
    if i < N {
        ok &= is_finite_fp(d[i]);
    }
    ok
}

#[inline(always)]
fn simd_any_nonzero<const N: usize>(d: &[f64; N]) -> bool {
    let mut i = 0;
    let mut any = false;
    if N >= 4 {
        let z4 = Simd::<f64, 4>::splat(0.0);
        let mut m4 = Mask::splat(false);
        while i + 4 <= N {
            m4 |= Simd::<f64, 4>::from_slice(&d[i..i + 4]).simd_ne(z4);
            i += 4;
        }
        any |= m4.any();
    }
    if i + 2 <= N {
        any |= Simd::<f64, 2>::from_slice(&d[i..i + 2])
            .simd_ne(Simd::splat(0.0))
            .any();
        i += 2;
    }
    if i < N {
        any |= d[i] != 0.0;
    }
    any
}

#[inline(always)]
fn simd_add<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    while i + 8 <= N {
        let va = Simd::<f64, 8>::from_slice(&a[i..i + 8]);
        let vb = Simd::<f64, 8>::from_slice(&b[i..i + 8]);
        (va + vb).copy_to_slice(&mut out[i..i + 8]);
        i += 8;
    }
    if i + 4 <= N {
        let va = Simd::<f64, 4>::from_slice(&a[i..i + 4]);
        let vb = Simd::<f64, 4>::from_slice(&b[i..i + 4]);
        (va + vb).copy_to_slice(&mut out[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        let va = Simd::<f64, 2>::from_slice(&a[i..i + 2]);
        let vb = Simd::<f64, 2>::from_slice(&b[i..i + 2]);
        (va + vb).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        out[i] = a[i] + b[i];
    }
    out
}

#[inline(always)]
fn simd_add_assign<const N: usize>(a: &mut [f64; N], b: &[f64; N]) {
    let mut i = 0;
    while i + 8 <= N {
        let va = Simd::<f64, 8>::from_slice(&a[i..i + 8]);
        let vb = Simd::<f64, 8>::from_slice(&b[i..i + 8]);
        (va + vb).copy_to_slice(&mut a[i..i + 8]);
        i += 8;
    }
    if i + 4 <= N {
        let va = Simd::<f64, 4>::from_slice(&a[i..i + 4]);
        let vb = Simd::<f64, 4>::from_slice(&b[i..i + 4]);
        (va + vb).copy_to_slice(&mut a[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        let va = Simd::<f64, 2>::from_slice(&a[i..i + 2]);
        let vb = Simd::<f64, 2>::from_slice(&b[i..i + 2]);
        (va + vb).copy_to_slice(&mut a[i..i + 2]);
        i += 2;
    }
    if i < N {
        a[i] += b[i];
    }
}

#[inline(always)]
fn simd_sub<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    while i + 8 <= N {
        let va = Simd::<f64, 8>::from_slice(&a[i..i + 8]);
        let vb = Simd::<f64, 8>::from_slice(&b[i..i + 8]);
        (va - vb).copy_to_slice(&mut out[i..i + 8]);
        i += 8;
    }
    if i + 4 <= N {
        let va = Simd::<f64, 4>::from_slice(&a[i..i + 4]);
        let vb = Simd::<f64, 4>::from_slice(&b[i..i + 4]);
        (va - vb).copy_to_slice(&mut out[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        let va = Simd::<f64, 2>::from_slice(&a[i..i + 2]);
        let vb = Simd::<f64, 2>::from_slice(&b[i..i + 2]);
        (va - vb).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        out[i] = a[i] - b[i];
    }
    out
}

#[inline(always)]
fn simd_sub_assign<const N: usize>(a: &mut [f64; N], b: &[f64; N]) {
    let mut i = 0;
    while i + 8 <= N {
        let va = Simd::<f64, 8>::from_slice(&a[i..i + 8]);
        let vb = Simd::<f64, 8>::from_slice(&b[i..i + 8]);
        (va - vb).copy_to_slice(&mut a[i..i + 8]);
        i += 8;
    }
    if i + 4 <= N {
        let va = Simd::<f64, 4>::from_slice(&a[i..i + 4]);
        let vb = Simd::<f64, 4>::from_slice(&b[i..i + 4]);
        (va - vb).copy_to_slice(&mut a[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        let va = Simd::<f64, 2>::from_slice(&a[i..i + 2]);
        let vb = Simd::<f64, 2>::from_slice(&b[i..i + 2]);
        (va - vb).copy_to_slice(&mut a[i..i + 2]);
        i += 2;
    }
    if i < N {
        a[i] -= b[i];
    }
}

#[inline(always)]
fn simd_neg<const N: usize>(a: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    while i + 8 <= N {
        (-Simd::<f64, 8>::from_slice(&a[i..i + 8])).copy_to_slice(&mut out[i..i + 8]);
        i += 8;
    }
    if i + 4 <= N {
        (-Simd::<f64, 4>::from_slice(&a[i..i + 4])).copy_to_slice(&mut out[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        (-Simd::<f64, 2>::from_slice(&a[i..i + 2])).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        out[i] = -a[i];
    }
    out
}

#[inline(always)]
fn simd_scale_finite<const N: usize>(a: &[f64; N], s: f64) -> [f64; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    if N >= 8 {
        let vs = Simd::<f64, 8>::splat(s);
        let z = Simd::<f64, 8>::splat(0.0);
        while i + 8 <= N {
            (Simd::<f64, 8>::from_slice(&a[i..i + 8]) * vs + z).copy_to_slice(&mut out[i..i + 8]);
            i += 8;
        }
    }
    if i + 4 <= N {
        let vs = Simd::<f64, 4>::splat(s);
        let z = Simd::<f64, 4>::splat(0.0);
        (Simd::<f64, 4>::from_slice(&a[i..i + 4]) * vs + z).copy_to_slice(&mut out[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        let vs = Simd::<f64, 2>::splat(s);
        let z = Simd::<f64, 2>::splat(0.0);
        (Simd::<f64, 2>::from_slice(&a[i..i + 2]) * vs + z).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        out[i] = (a[i] * s) + 0.0;
    }
    out
}

#[inline(always)]
fn simd_div_scalar_add_zero<const N: usize>(a: &[f64; N], u: f64) -> [f64; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    if N >= 8 {
        let vu = Simd::<f64, 8>::splat(u);
        let z = Simd::<f64, 8>::splat(0.0);
        while i + 8 <= N {
            (Simd::<f64, 8>::from_slice(&a[i..i + 8]) / vu + z).copy_to_slice(&mut out[i..i + 8]);
            i += 8;
        }
    }
    if i + 4 <= N {
        let vu = Simd::<f64, 4>::splat(u);
        let z = Simd::<f64, 4>::splat(0.0);
        (Simd::<f64, 4>::from_slice(&a[i..i + 4]) / vu + z).copy_to_slice(&mut out[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        let vu = Simd::<f64, 2>::splat(u);
        let z = Simd::<f64, 2>::splat(0.0);
        (Simd::<f64, 2>::from_slice(&a[i..i + 2]) / vu + z).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        out[i] = (a[i] / u) + 0.0;
    }
    out
}

#[inline(always)]
fn simd_bilinear_finite<const N: usize>(dx: &[f64; N], a: f64, dy: &[f64; N], b: f64) -> [f64; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    if N >= 8 {
        let va = Simd::<f64, 8>::splat(a);
        let vb = Simd::<f64, 8>::splat(b);
        let z = Simd::<f64, 8>::splat(0.0);
        while i + 8 <= N {
            let vdx = Simd::<f64, 8>::from_slice(&dx[i..i + 8]);
            let vdy = Simd::<f64, 8>::from_slice(&dy[i..i + 8]);
            ((vdx * va + vb * vdy) + z).copy_to_slice(&mut out[i..i + 8]);
            i += 8;
        }
    }
    if i + 4 <= N {
        let va = Simd::<f64, 4>::splat(a);
        let vb = Simd::<f64, 4>::splat(b);
        let z = Simd::<f64, 4>::splat(0.0);
        let vdx = Simd::<f64, 4>::from_slice(&dx[i..i + 4]);
        let vdy = Simd::<f64, 4>::from_slice(&dy[i..i + 4]);
        ((vdx * va + vb * vdy) + z).copy_to_slice(&mut out[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        let va = Simd::<f64, 2>::splat(a);
        let vb = Simd::<f64, 2>::splat(b);
        let z = Simd::<f64, 2>::splat(0.0);
        let vdx = Simd::<f64, 2>::from_slice(&dx[i..i + 2]);
        let vdy = Simd::<f64, 2>::from_slice(&dy[i..i + 2]);
        ((vdx * va + vb * vdy) + z).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        out[i] = (dx[i] * a + b * dy[i]) + 0.0;
    }
    out
}

#[inline(always)]
fn simd_scale_in_division_box<const N: usize>(
    d: &[f64; N],
    s: f64,
    scalars_ok: bool,
) -> Option<[f64; N]> {
    let mut out = [0.0; N];
    let mut i = 0;
    let mut ok = scalars_ok;
    if N >= 4 {
        let vs = Simd::<f64, 4>::splat(s);
        let z = Simd::<f64, 4>::splat(0.0);
        let mut m4 = Mask::splat(true);
        while i + 4 <= N {
            let vd = Simd::<f64, 4>::from_slice(&d[i..i + 4]);
            m4 &= simd_lanes_in_division_box(vd);
            (vd * vs + z).copy_to_slice(&mut out[i..i + 4]);
            i += 4;
        }
        ok &= m4.all();
    }
    if i + 2 <= N {
        let vs = Simd::<f64, 2>::splat(s);
        let z = Simd::<f64, 2>::splat(0.0);
        let vd = Simd::<f64, 2>::from_slice(&d[i..i + 2]);
        ok &= simd_lanes_in_division_box(vd).all();
        (vd * vs + z).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        ok &= lane_in_division_box(d[i]);
        out[i] = (d[i] * s) + 0.0;
    }
    ok.then_some(out)
}

#[inline(always)]
fn simd_div_fast_box<const N: usize>(
    ad: &[f64; N],
    av: f64,
    bd: &[f64; N],
    bv: f64,
    inv_b: f64,
    scalars_ok: bool,
) -> Option<[f64; N]> {
    let mut out = [0.0; N];
    let mut i = 0;
    let mut ok = scalars_ok;
    if N >= 4 {
        let vav = Simd::<f64, 4>::splat(av);
        let vbv = Simd::<f64, 4>::splat(bv);
        let vinv = Simd::<f64, 4>::splat(inv_b);
        let mut m4 = Mask::splat(true);
        while i + 4 <= N {
            let vad = Simd::<f64, 4>::from_slice(&ad[i..i + 4]);
            let vbd = Simd::<f64, 4>::from_slice(&bd[i..i + 4]);
            m4 &= simd_lanes_in_division_box(vad) & simd_lanes_in_division_box(vbd);
            (((vad * vbv - vav * vbd) * vinv) * vinv).copy_to_slice(&mut out[i..i + 4]);
            i += 4;
        }
        ok &= m4.all();
    }
    if i + 2 <= N {
        let vav = Simd::<f64, 2>::splat(av);
        let vbv = Simd::<f64, 2>::splat(bv);
        let vinv = Simd::<f64, 2>::splat(inv_b);
        let vad = Simd::<f64, 2>::from_slice(&ad[i..i + 2]);
        let vbd = Simd::<f64, 2>::from_slice(&bd[i..i + 2]);
        ok &= (simd_lanes_in_division_box(vad) & simd_lanes_in_division_box(vbd)).all();
        (((vad * vbv - vav * vbd) * vinv) * vinv).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        ok &= lane_in_division_box(ad[i]) & lane_in_division_box(bd[i]);
        out[i] = ((ad[i] * bv - av * bd[i]) * inv_b) * inv_b;
    }
    ok.then_some(out)
}

#[inline(always)]
fn simd_mul_add_finite<const N: usize>(
    xd: &[f64; N],
    xv: f64,
    ad: &[f64; N],
    av: f64,
    bd: &[f64; N],
    scalars_ok: bool,
) -> Option<[f64; N]> {
    let mut out = [0.0; N];
    let mut i = 0;
    let mut ok = scalars_ok;
    if N >= 4 {
        let vxv = Simd::<f64, 4>::splat(xv);
        let vav = Simd::<f64, 4>::splat(av);
        let z = Simd::<f64, 4>::splat(0.0);
        let inf = Simd::<f64, 4>::splat(f64::INFINITY);
        let mut m4 = Mask::splat(true);
        while i + 4 <= N {
            let vxd = Simd::<f64, 4>::from_slice(&xd[i..i + 4]);
            let vad = Simd::<f64, 4>::from_slice(&ad[i..i + 4]);
            let vbd = Simd::<f64, 4>::from_slice(&bd[i..i + 4]);
            let res = ((vxd * vav + vxv * vad) + z) + vbd;
            m4 &= res.abs().simd_lt(inf);
            res.copy_to_slice(&mut out[i..i + 4]);
            i += 4;
        }
        ok &= m4.all();
    }
    if i + 2 <= N {
        let vxv = Simd::<f64, 2>::splat(xv);
        let vav = Simd::<f64, 2>::splat(av);
        let z = Simd::<f64, 2>::splat(0.0);
        let inf = Simd::<f64, 2>::splat(f64::INFINITY);
        let vxd = Simd::<f64, 2>::from_slice(&xd[i..i + 2]);
        let vad = Simd::<f64, 2>::from_slice(&ad[i..i + 2]);
        let vbd = Simd::<f64, 2>::from_slice(&bd[i..i + 2]);
        let res = ((vxd * vav + vxv * vad) + z) + vbd;
        ok &= res.abs().simd_lt(inf).all();
        res.copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        let res = ((xd[i] * av + xv * ad[i]) + 0.0) + bd[i];
        ok &= is_finite_fp(res);
        out[i] = res;
    }
    ok.then_some(out)
}

#[inline(always)]
fn simd_dual2_ln_row<const N: usize>(
    d2_row: &[f64; N],
    u: f64,
    d1_i: f64,
    d1: &[f64; N],
) -> [f64; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    if N >= 8 {
        let vu = Simd::<f64, 8>::splat(u);
        let vd1_i = Simd::<f64, 8>::splat(d1_i);
        let z = Simd::<f64, 8>::splat(0.0);
        while i + 8 <= N {
            let first = Simd::<f64, 8>::from_slice(&d2_row[i..i + 8]) / vu;
            let second = vd1_i * Simd::<f64, 8>::from_slice(&d1[i..i + 8]);
            ((first - second) + z).copy_to_slice(&mut out[i..i + 8]);
            i += 8;
        }
    }
    if i + 4 <= N {
        let vu = Simd::<f64, 4>::splat(u);
        let vd1_i = Simd::<f64, 4>::splat(d1_i);
        let z = Simd::<f64, 4>::splat(0.0);
        let first = Simd::<f64, 4>::from_slice(&d2_row[i..i + 4]) / vu;
        let second = vd1_i * Simd::<f64, 4>::from_slice(&d1[i..i + 4]);
        ((first - second) + z).copy_to_slice(&mut out[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        let vu = Simd::<f64, 2>::splat(u);
        let vd1_i = Simd::<f64, 2>::splat(d1_i);
        let z = Simd::<f64, 2>::splat(0.0);
        let first = Simd::<f64, 2>::from_slice(&d2_row[i..i + 2]) / vu;
        let second = vd1_i * Simd::<f64, 2>::from_slice(&d1[i..i + 2]);
        ((first - second) + z).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        out[i] = ((d2_row[i] / u) - d1_i * d1[i]) + 0.0;
    }
    out
}

#[inline(always)]
fn simd_dual2_mul_row_finite<const N: usize>(
    sd2_row: &[f64; N],
    od1: &[f64; N],
    sd1: &[f64; N],
    od2_row: &[f64; N],
    [ov, sd1_i, od1_i, sv]: [f64; 4],
) -> [f64; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    if N >= 8 {
        let vov = Simd::<f64, 8>::splat(ov);
        let vsd1_i = Simd::<f64, 8>::splat(sd1_i);
        let vod1_i = Simd::<f64, 8>::splat(od1_i);
        let vsv = Simd::<f64, 8>::splat(sv);
        let z = Simd::<f64, 8>::splat(0.0);
        while i + 8 <= N {
            let a = Simd::<f64, 8>::from_slice(&sd2_row[i..i + 8]) * vov;
            let b = vsd1_i * Simd::<f64, 8>::from_slice(&od1[i..i + 8]);
            let c = Simd::<f64, 8>::from_slice(&sd1[i..i + 8]) * vod1_i;
            let d = vsv * Simd::<f64, 8>::from_slice(&od2_row[i..i + 8]);
            (((a + b) + c) + d + z).copy_to_slice(&mut out[i..i + 8]);
            i += 8;
        }
    }
    if i + 4 <= N {
        let vov = Simd::<f64, 4>::splat(ov);
        let vsd1_i = Simd::<f64, 4>::splat(sd1_i);
        let vod1_i = Simd::<f64, 4>::splat(od1_i);
        let vsv = Simd::<f64, 4>::splat(sv);
        let z = Simd::<f64, 4>::splat(0.0);
        let a = Simd::<f64, 4>::from_slice(&sd2_row[i..i + 4]) * vov;
        let b = vsd1_i * Simd::<f64, 4>::from_slice(&od1[i..i + 4]);
        let c = Simd::<f64, 4>::from_slice(&sd1[i..i + 4]) * vod1_i;
        let d = vsv * Simd::<f64, 4>::from_slice(&od2_row[i..i + 4]);
        (((a + b) + c) + d + z).copy_to_slice(&mut out[i..i + 4]);
        i += 4;
    }
    if i + 2 <= N {
        let vov = Simd::<f64, 2>::splat(ov);
        let vsd1_i = Simd::<f64, 2>::splat(sd1_i);
        let vod1_i = Simd::<f64, 2>::splat(od1_i);
        let vsv = Simd::<f64, 2>::splat(sv);
        let z = Simd::<f64, 2>::splat(0.0);
        let a = Simd::<f64, 2>::from_slice(&sd2_row[i..i + 2]) * vov;
        let b = vsd1_i * Simd::<f64, 2>::from_slice(&od1[i..i + 2]);
        let c = Simd::<f64, 2>::from_slice(&sd1[i..i + 2]) * vod1_i;
        let d = vsv * Simd::<f64, 2>::from_slice(&od2_row[i..i + 2]);
        (((a + b) + c) + d + z).copy_to_slice(&mut out[i..i + 2]);
        i += 2;
    }
    if i < N {
        out[i] = (((sd2_row[i] * ov + sd1_i * od1[i]) + sd1[i] * od1_i) + sv * od2_row[i]) + 0.0;
    }
    out
}

#[inline(always)]
fn dual2_lanes_in_division_box<const N: usize>(x: &Dual2<N>) -> bool {
    let mut valid = dual_lanes_in_division_box(&x.d1);
    for row in &x.d2 {
        valid &= dual_lanes_in_division_box(row);
    }
    valid
}

#[inline(always)]
fn dual2_division_in_fast_box<const N: usize>(a: &Dual2<N>, b: &Dual2<N>) -> bool {
    denominator_in_division_box(b.val)
        & lane_in_division_box(a.val)
        & dual2_lanes_in_division_box(a)
        & dual2_lanes_in_division_box(b)
}

#[inline(always)]
fn dual2_scalar_division_in_fast_box<const N: usize>(a: &Dual2<N>, b: f64) -> bool {
    denominator_in_division_box(b) & lane_in_division_box(a.val) & dual2_lanes_in_division_box(a)
}

#[inline]
fn product_lost_scale(a: f64, b: f64) -> bool {
    a != 0.0 && b != 0.0 && {
        let product = a * b;
        product == 0.0 || !product.is_finite()
    }
}

// The displayed quotient is independent of derivative seeds. Keep the legacy
// reciprocal product whenever it retains scale, including outside the fast box.
#[inline]
fn quotient_primal_val(a: f64, b: f64) -> f64 {
    if b == 0.0 || !b.is_finite() || !a.is_finite() {
        return a * (1.0 / b);
    }
    let inv = 1.0 / b;
    if inv.is_finite() && !product_lost_scale(a, inv) {
        a * inv
    } else {
        quotient_lane([(a, 1.0)], b)
    }
}

// Split exp into a coefficient with an independent binary exponent before
// multiplying seeds. Extreme finite x outside this range cannot be rescued
// by even two finite binary64 lanes.
#[inline]
fn exp_coefficient(x: f64) -> ScaledJetCoeff {
    if !x.is_finite() || x.abs() > 4096.0 {
        return ScaledJetCoeff::from_f64(x.exp());
    }
    ScaledJetCoeff::from_log_product(1., x)
}

#[inline]
fn expm1_wide_lane(val: f64, seed: f64) -> f64 {
    let coeff = exp_coefficient(val);
    if seed == 0.0 || coeff.is_zero() {
        return 0.0;
    }
    let c = coeff.hi + coeff.lo;
    if !seed.is_finite() || !c.is_finite() {
        return c * seed;
    }
    let (ms, es) = frexp_bits(seed);
    let shift = (coeff.exp2 + i64::from(es)).clamp(-4096, 4096) as i32;
    scalbn_bits(c * ms, shift)
}

#[cold]
#[inline(never)]
fn dual_exp_wide<const N: usize>(val: f64, primal: f64, seeds: [f64; N]) -> Dual<N> {
    let mut d = [0.0; N];
    let mut i = 0;
    while i < N {
        d[i] = expm1_wide_lane(val, seeds[i]);
        i += 1;
    }
    Dual { val: primal, d }
}

#[cold]
#[inline(never)]
pub(crate) fn sqrt_jet2(u: f64) -> Jet2Term<1> {
    let (mu, eu) = frexp_bits(u);
    let (m2, k) = if eu.rem_euclid(2) == 0 {
        (mu, i64::from(eu / 2))
    } else {
        (mu * 2.0, i64::from((eu - 1) / 2))
    };
    let s0 = m2.sqrt();
    let sm2 = ScaledJetCoeff::from_f64(m2);
    let ss0 = ScaledJetCoeff::from_f64(s0);
    let sg = (ss0 + sm2 / ss0).scale_exp2(k - 1);
    let grad0 = ScaledJetCoeff::from_f64(0.5) / sg;
    let hess00 = -(grad0 / ScaledJetCoeff::from_f64(u)).scale_exp2(-1);
    Jet2Term {
        grad: [grad0],
        hess: [[hess00]],
    }
}

#[cold]
#[inline(never)]
pub(crate) fn atan_jet2(x: f64) -> Jet2Term<1> {
    let sx = ScaledJetCoeff::from_f64(x);
    let denom = ScaledJetCoeff::from_f64(1.0) + sx * sx;
    let w = ScaledJetCoeff::from_f64(1.0) / denom;
    let h = (ScaledJetCoeff::from_f64(-2.0) * sx) * (w * w);
    Jet2Term {
        grad: [w],
        hess: [[h]],
    }
}

#[inline]
pub(crate) fn pow_nonpositive_base_partials(x: f64, q: f64) -> (f64, f64, f64, [f64; 3]) {
    let g = x.powf(q);
    if x == 0.0 {
        let fx = if q == 0.0 || q > 1.0 {
            0.0
        } else if q == 1.0 {
            1.0
        } else {
            q * x.powf(q - 1.0)
        };
        let fp = if q > 0.0 && q.is_finite() {
            0.0
        } else if q == 0.0 {
            f64::NEG_INFINITY
        } else {
            g * x.abs().ln()
        };
        let fxx = if q == 0.0 || q == 1.0 || q > 2.0 {
            0.0
        } else if q == 2.0 {
            2.0
        } else {
            q * (q - 1.0) * x.powf(q - 2.0)
        };
        let fxp = if q > 1.0 && q.is_finite() {
            0.0
        } else if q > 0.0 && q <= 1.0 {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        };
        let fpp = if q > 0.0 && q.is_finite() {
            0.0
        } else if q == 0.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        (g, fx, fp, [fxx, fxp, fpp])
    } else {
        let fx = if q == 0.0 {
            0.0
        } else if q == 1.0 {
            1.0
        } else {
            q * x.powf(q - 1.0)
        };
        let fxx = if q == 0.0 || q == 1.0 {
            0.0
        } else if q == 2.0 {
            2.0
        } else {
            q * (q - 1.0) * x.powf(q - 2.0)
        };
        (g, fx, f64::NAN, [fxx, f64::NAN, f64::NAN])
    }
}

#[cold]
#[inline(never)]
fn dual2_ln_u_slow<const N: usize>(input: Dual2<N>, val: f64, u: f64) -> Dual2<N> {
    if u > 0.0 && u.is_finite() {
        let d1 = input.d1.map(|x| (x / u) + 0.0);
        let d2 = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                let first = input.d2[i][j] / u;
                let second = if input.d1[i] == 0.0 || input.d1[j] == 0.0 {
                    0.0
                } else {
                    d1[i] * d1[j]
                };
                let d1_ok = (input.d1[i] == 0.0 || d1[i].is_normal())
                    && (input.d1[j] == 0.0 || d1[j].is_normal());
                let second_ok = input.d1[i] == 0.0 || input.d1[j] == 0.0 || second.is_normal();
                let first_ok = input.d2[i][j] == 0.0 || first.is_normal();
                if first.is_finite() && first_ok && d1_ok && second_ok {
                    (first - second) + 0.0
                } else if !input.d1[i].is_finite()
                    || !input.d1[j].is_finite()
                    || !input.d2[i][j].is_finite()
                {
                    first - second
                } else {
                    let inv_u = ScaledJetCoeff::from_f64(1.0) / ScaledJetCoeff::from_f64(u);
                    let neg_inv_u2 = -(inv_u * inv_u);
                    let mut acc = WideVal::default();
                    acc.add_coeff_mul_f64(inv_u, input.d2[i][j]);
                    acc.add_coeff_mul_f64_pair(neg_inv_u2, input.d1[i], input.d1[j]);
                    acc.to_f64()
                }
            })
        });
        Dual2 { val, d1, d2 }
    } else {
        input.unary(val, 1.0 / u, -(1.0 / u) / u)
    }
}

#[inline]
fn dual2_ln_u<const N: usize>(input: Dual2<N>, val: f64, u: f64) -> Dual2<N> {
    if (DIVISION_LOWER..=DIVISION_UPPER).contains(&u) & dual2_lanes_in_division_box(&input) {
        let d1 = simd_div_scalar_add_zero(&input.d1, u);
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d2[i] = simd_dual2_ln_row(&input.d2[i], u, d1[i], &d1);
        }
        Dual2 { val, d1, d2 }
    } else {
        dual2_ln_u_slow(input, val, u)
    }
}

#[cold]
#[inline(never)]
fn dual2_exp_wide<const N: usize>(x: Dual2<N>, primal: f64) -> Dual2<N> {
    let coeff = exp_coefficient(x.val);
    let d1 = x.d1.map(|seed| {
        let mut sum = WideVal::default();
        sum.add_coeff_mul_f64(coeff, seed);
        sum.to_f64()
    });
    let d2 = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let mut sum = WideVal::default();
            sum.add_coeff_mul_f64(coeff, x.d2[i][j]);
            sum.add_coeff_mul_f64_pair(coeff, x.d1[i], x.d1[j]);
            sum.to_f64()
        })
    });
    Dual2 {
        val: primal,
        d1,
        d2,
    }
}

#[cold]
#[inline(never)]
fn dual_division_slow<const N: usize>(
    a_val: f64,
    a_d: [f64; N],
    b_val: f64,
    b_d: [f64; N],
) -> Dual<N> {
    let a = Dual { val: a_val, d: a_d };
    let b = Dual { val: b_val, d: b_d };
    let primal = quotient_primal_val(a.val, b.val);
    // Preserve IEEE behaviour for zero/non-finite inputs.  The scaled
    // recurrence is only meaningful for a finite, non-zero denominator and
    // finite jets.
    if b.val == 0.0 || !b.val.is_finite() || !a.all_lanes_finite() || !b.all_lanes_finite() {
        let inv = 1.0 / b.val;
        let mut d = [0.0; N];
        for i in 0..N {
            let lhs = if a.d[i] == 0.0 { 0.0 } else { a.d[i] * b.val };
            let rhs = if b.d[i] == 0.0 { 0.0 } else { a.val * b.d[i] };
            d[i] = (lhs - rhs) * inv * inv;
        }
        return Dual { val: primal, d };
    }

    let inv = 1.0 / b.val;
    let mut needs_scaled = !inv.is_finite() || product_lost_scale(a.val, inv);
    let mut direct = [0.0; N];
    for i in 0..N {
        let lhs = if a.d[i] == 0.0 { 0.0 } else { a.d[i] * b.val };
        let rhs = if b.d[i] == 0.0 { 0.0 } else { a.val * b.d[i] };
        needs_scaled |= product_lost_scale(a.d[i], b.val)
            || product_lost_scale(a.val, b.d[i])
            || product_lost_scale(lhs - rhs, inv)
            || product_lost_scale((lhs - rhs) * inv, inv);
        direct[i] = (lhs - rhs) * inv * inv;
    }
    if !needs_scaled {
        return Dual {
            val: primal,
            d: direct,
        };
    }

    let val = quotient_lane([(a.val, 1.0)], b.val);
    let d = core::array::from_fn(|i| quotient_lane([(a.d[i], 1.0), (-val, b.d[i])], b.val));
    Dual { val: primal, d }
}

#[cold]
#[inline(never)]
fn dual_scalar_division_slow<const N: usize>(a_val: f64, a_d: [f64; N], b: f64) -> Dual<N> {
    let a = Dual { val: a_val, d: a_d };
    let primal = quotient_primal_val(a.val, b);
    if b == 0.0 || !b.is_finite() || !a.all_lanes_finite() {
        let mut out = a * (1.0 / b);
        out.val = primal;
        return out;
    }
    let inv = 1.0 / b;
    let needs_scaled = !inv.is_finite()
        || product_lost_scale(a.val, inv)
        || a.d.iter().copied().any(|x| product_lost_scale(x, inv));
    if !needs_scaled {
        return a * inv;
    }
    Dual {
        val: primal,
        d: a.d.map(|x| quotient_lane([(x, 1.0)], b)),
    }
}

#[cold]
#[inline(never)]
fn dual_scale_nonfinite<const N: usize>(v: f64, s: f64, mut d: [f64; N]) -> Dual<N> {
    for lane in &mut d {
        *lane = if *lane == 0.0 { 0.0 } else { *lane * s };
    }
    Dual { val: v, d }
}

#[cold]
#[inline(never)]
fn dual_mul_slow<const N: usize>(
    a_val: f64,
    a_d: [f64; N],
    b_val: f64,
    b_d: [f64; N],
    val: f64,
) -> Dual<N> {
    if a_val.is_finite() && b_val.is_finite() {
        return Dual {
            val,
            d: simd_bilinear_finite(&a_d, b_val, &b_d, a_val),
        };
    }
    let mut d = [0.0; N];
    for i in 0..N {
        let lhs = if a_d[i] == 0.0 { 0.0 } else { a_d[i] * b_val };
        let rhs = if b_d[i] == 0.0 { 0.0 } else { a_val * b_d[i] };
        d[i] = lhs + rhs;
    }
    Dual { val, d }
}

#[cold]
#[inline(never)]
fn dual_mul_scalar_slow<const N: usize>(mut a_d: [f64; N], o: f64, val: f64) -> Dual<N> {
    if o.is_finite() {
        return Dual {
            val,
            d: simd_scale_finite(&a_d, o),
        };
    }
    for x in &mut a_d {
        if *x != 0.0 {
            *x *= o;
        }
    }
    Dual { val, d: a_d }
}

#[cold]
#[inline(never)]
fn dual_exp_slow<const N: usize>(val: f64, g: f64, d: [f64; N]) -> Dual<N> {
    if !val.is_finite() {
        return Dual { val, d }.scale(g, g);
    }
    dual_exp_wide(val, g, d)
}

#[cold]
#[inline(never)]
fn dual_ln_slow<const N: usize>(u: f64, d: [f64; N], val: f64) -> Dual<N> {
    if u > 0.0 && u.is_finite() {
        Dual {
            val,
            d: simd_div_scalar_add_zero(&d, u),
        }
    } else {
        Dual { val: u, d }.scale(val, 1.0 / u)
    }
}

#[cold]
#[inline(never)]
fn dual_ln_1p_slow<const N: usize>(u: f64, d: [f64; N], val: f64) -> Dual<N> {
    if u >= f64::MIN_POSITIVE && u.is_finite() {
        Dual {
            val,
            d: simd_div_scalar_add_zero(&d, u),
        }
    } else {
        Dual { val: u, d }.scale(val, 1.0 / u)
    }
}

#[cold]
#[inline(never)]
fn dual_sqrt_slow<const N: usize>(d: [f64; N], g: f64) -> Dual<N> {
    if g == 0.0 {
        Dual {
            val: g,
            d: simd_scale_finite(&d, 0.0),
        }
    } else {
        Dual { val: g, d }.scale(g, 0.5 / g)
    }
}

#[cold]
#[inline(never)]
fn dual_atan_slow<const N: usize>(x_val: f64, x_d: [f64; N], inv: f64) -> Dual<N> {
    let x = Dual { val: x_val, d: x_d };
    if x.val.is_finite() && x.all_lanes_finite() {
        return Dual::lift_jet2_terms(&[x], x.val.atan(), &[atan_jet2(x.val)]);
    }
    x.scale(x.val.atan(), inv)
}

#[cold]
#[inline(never)]
fn dual_mul_add_slow<const N: usize>(
    x_val: f64,
    x_d: [f64; N],
    a_val: f64,
    a_d: [f64; N],
    b_val: f64,
    b_d: [f64; N],
    val: f64,
) -> Dual<N> {
    let x = Dual { val: x_val, d: x_d };
    let a = Dual { val: a_val, d: a_d };
    let b = Dual { val: b_val, d: b_d };
    Dual {
        val,
        ..mul_add_lanes(x, a, b)
    }
}

#[cold]
#[inline(never)]
fn dual_pow_slow<const N: usize>(x_val: f64, x_d: [f64; N], p_val: f64, p_d: [f64; N]) -> Dual<N> {
    let x = Dual { val: x_val, d: x_d };
    let p = Dual { val: p_val, d: p_d };
    if x.val <= 0.0 && x.val.is_finite() {
        let (g, fx, fp, _) = pow_nonpositive_base_partials(x.val, p.val);
        let mut d = [0.0; N];
        for i in 0..N {
            let tx = if x.d[i] == 0.0 { 0.0 } else { fx * x.d[i] };
            let tp = if p.d[i] == 0.0 { 0.0 } else { fp * p.d[i] };
            d[i] = (tx + tp) + 0.0;
        }
        return Dual { val: g, d };
    }
    if x.val > 0.0 && x.val.is_finite() && p.val.is_finite() {
        let xv = x.val;
        let q = p.val;
        let g = if q == 1.0 {
            xv
        } else if q == 0.0 {
            1.0
        } else {
            xv.powf(q)
        };
        let x_qm1 = if q == 1.0 {
            1.0
        } else if xv >= f64::MIN_POSITIVE && g.is_finite() && g >= f64::MIN_POSITIVE {
            g / xv
        } else {
            xv.powf(q - 1.0)
        };
        let fx = if q == 0.0 {
            0.0
        } else if q == 1.0 {
            1.0
        } else {
            q * x_qm1
        };
        let ln_x = xv.ln();
        let fp = if g == 0.0 { 0.0 } else { g * ln_x };
        let mut d = [0.0; N];
        for i in 0..N {
            let tx = if x.d[i] == 0.0 { 0.0 } else { fx * x.d[i] };
            let tp = if p.d[i] == 0.0 { 0.0 } else { fp * p.d[i] };
            d[i] = tx + tp;
        }
        return Dual { val: g, d };
    }
    let g = x.val.powf(p.val);
    let ln_x = x.val.ln();
    let p_over_x = p.val / x.val;
    let mut d = [0.0; N];
    for i in 0..N {
        let a = if p.d[i] == 0.0 { 0.0 } else { p.d[i] * ln_x };
        let b = if x.d[i] == 0.0 {
            0.0
        } else {
            p_over_x * x.d[i]
        };
        let q = a + b;
        d[i] = if q == 0.0 { 0.0 } else { g * q };
    }
    Dual { val: g, d }
}

#[repr(C, align(32))]
#[derive(Copy, Clone, Debug)]
pub struct Dual<const N: usize> {
    pub val: f64,
    pub d: [f64; N],
}
impl<const N: usize> Default for Dual<N> {
    #[inline(always)]
    fn default() -> Self {
        Self {
            val: 0.0,
            d: [0.0; N],
        }
    }
}
impl<const N: usize> Dual<N> {
    /// Seed one derivative lane. An out-of-range index preserves the legacy
    /// constant result; use [`Self::try_variable`] when the index is dynamic.
    #[inline(always)]
    pub fn variable(val: f64, index: usize) -> Self {
        let mut d = [0.0; N];
        if index < N {
            d[index] = 1.0;
        }
        Self { val, d }
    }
    #[inline(always)]
    pub fn from_value(val: f64) -> Self {
        Self { val, d: [0.0; N] }
    }
    #[inline(always)]
    fn scale_finite(&self, v: f64, s: f64) -> Self {
        Self {
            val: v,
            d: simd_scale_finite(&self.d, s),
        }
    }
    #[inline(always)]
    fn scale(&self, v: f64, s: f64) -> Self {
        let d_in = self.d;
        let d = simd_scale_finite(&d_in, s);
        if is_finite_fp(s) {
            Self { val: v, d }
        } else {
            dual_scale_nonfinite(v, s, d_in)
        }
    }
    #[inline(always)]
    fn unary(self, g: f64, g1: f64) -> Self {
        self.scale(g, g1)
    }
    #[inline(always)]
    fn add_assign_in_place(&mut self, o: Self) {
        self.val += o.val;
        simd_add_assign(&mut self.d, &o.d);
    }
    #[inline(always)]
    fn sub_assign_in_place(&mut self, o: Self) {
        self.val -= o.val;
        simd_sub_assign(&mut self.d, &o.d);
    }
}
impl<const N: usize> Add for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self {
            val: self.val + o.val,
            d: simd_add(&self.d, &o.d),
        }
    }
}
impl<const N: usize> Sub for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self {
            val: self.val - o.val,
            d: simd_sub(&self.d, &o.d),
        }
    }
}
impl<const N: usize> Mul for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        let av = self.val;
        let bv = o.val;
        let ad = self.d;
        let bd = o.d;
        let val = av * bv;
        let d = simd_bilinear_finite(&ad, bv, &bd, av);
        if is_finite_fp(val) {
            Self { val, d }
        } else {
            dual_mul_slow(av, ad, bv, bd, val)
        }
    }
}
impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        let av = self.val;
        let bv = o.val;
        let ad = self.d;
        let bd = o.d;
        let inv_b = 1.0 / bv;
        let scalars_ok = denominator_in_division_box(bv) & lane_in_division_box(av);
        if let Some(d) = simd_div_fast_box(&ad, av, &bd, bv, inv_b, scalars_ok) {
            return Self { val: av * inv_b, d };
        }
        dual_division_slow(av, ad, bv, bd)
    }
}
impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            d: simd_neg(&self.d),
        }
    }
}
impl<const N: usize> Add<f64> for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: f64) -> Self {
        Self {
            val: self.val + o,
            d: self.d,
        }
    }
}
impl<const N: usize> Sub<f64> for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: f64) -> Self {
        Self {
            val: self.val - o,
            d: self.d,
        }
    }
}
impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: f64) -> Self {
        let av = self.val;
        let ad = self.d;
        let val = av * o;
        let d = simd_scale_finite(&ad, o);
        if is_finite_fp(val) {
            Self { val, d }
        } else {
            dual_mul_scalar_slow(ad, o, val)
        }
    }
}
impl<const N: usize> Div<f64> for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: f64) -> Self {
        let av = self.val;
        let ad = self.d;
        let inv = 1.0 / o;
        let scalars_ok = denominator_in_division_box(o) & lane_in_division_box(av);
        if let Some(d) = simd_scale_in_division_box(&ad, inv, scalars_ok) {
            return Self { val: av * inv, d };
        }
        dual_scalar_division_slow(av, ad, o)
    }
}
impl<const N: usize> Real for Dual<N> {
    fn sum_products<const M: usize>(terms: &[(ScaledJetCoeff, [Self; M])]) -> Self {
        crate::products::first(terms)
    }
    #[inline]
    fn needs_second_order() -> bool {
        false
    }
    fn lift_jet2_fn(
        inputs: &[Self],
        value: f64,
        grad: impl Fn(usize) -> ScaledJetCoeff,
        _hess: impl Fn(usize, usize) -> ScaledJetCoeff,
    ) -> Self {
        let mut d: [WideVal; N] = core::array::from_fn(|_| WideVal::default());
        for (a, input) in inputs.iter().enumerate() {
            if input.d.iter().all(|&x| x == 0.0) {
                continue;
            }
            let ga = grad(a);
            for (acc, &seed) in d.iter_mut().zip(&input.d) {
                acc.add_coeff_mul_f64(ga, seed);
            }
        }
        Self {
            val: value,
            d: d.map(|acc| acc.to_f64()),
        }
    }

    fn lift_jet2_rational_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[RationalJet2Term<M>],
    ) -> Self {
        let d = core::array::from_fn(|p| {
            if inputs.iter().all(|x| x.d[p] == 0.0) {
                return 0.0;
            }
            let mut acc = WideVal::default();
            let mut rational = WideVal::default();
            for term in terms {
                for (a, input) in inputs.iter().enumerate() {
                    let coeff = term.grad[a];
                    let dest = if coeff.denom == 1 {
                        &mut acc
                    } else {
                        &mut rational
                    };
                    dest.add_rational_coeff_mul_f64(coeff, input.d[p]);
                }
            }
            if !rational.is_zero() {
                acc.add_assign(&rational);
            }
            acc.to_f64()
        });
        Self { val: value, d }
    }

    fn lift_jet2_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[Jet2Term<M>],
    ) -> Self {
        let d = core::array::from_fn(|p| {
            if inputs.iter().all(|x| x.d[p] == 0.0) {
                return 0.0;
            }
            let mut acc = WideVal::default();
            for term in terms {
                for (a, input) in inputs.iter().enumerate() {
                    acc.add_coeff_mul_f64(term.grad[a], input.d[p]);
                }
            }
            acc.to_f64()
        });
        Self { val: value, d }
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        Self::from_value(v)
    }
    #[inline(always)]
    fn val(self) -> f64 {
        self.val
    }
    #[inline(always)]
    fn all_lanes_finite(&self) -> bool {
        is_finite_fp(self.val) & simd_all_finite(&self.d)
    }
    #[inline(always)]
    fn has_nonzero_derivative_lanes(&self) -> bool {
        simd_any_nonzero(&self.d)
    }
    #[inline]
    fn nonzero_derivative_lane_mask(&self) -> u64 {
        let mut mask = 0u64;
        for (i, &v) in self.d.iter().enumerate().take(64) {
            if v != 0.0 {
                mask |= 1u64 << i;
            }
        }
        if mask == 0 && self.d.iter().skip(64).any(|&v| v != 0.0) {
            u64::MAX
        } else {
            mask
        }
    }
    #[inline(always)]
    fn abs(self) -> Self {
        let s = if self.val >= 0.0 { 1.0 } else { -1.0 };
        self.scale_finite(self.val.abs(), s)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        let g = self.val.sqrt();
        let d_in = self.d;
        if (g > 0.0) & (g <= f64::MAX) {
            Self {
                val: g,
                d: simd_scale_finite(&d_in, 0.5 / g),
            }
        } else {
            dual_sqrt_slow(d_in, g)
        }
    }
    #[inline(always)]
    fn exp(self) -> Self {
        let val = self.val;
        let d_in = self.d;
        let g = val.exp();
        if (f64::MIN_POSITIVE..=f64::MAX).contains(&g) {
            Self {
                val: g,
                d: simd_scale_finite(&d_in, g),
            }
        } else {
            dual_exp_slow(val, g, d_in)
        }
    }
    #[inline(always)]
    fn exp_m1(self) -> Self {
        let val = self.val;
        let d_in = self.d;
        let primal = val.exp_m1();
        if val.abs() <= 500.0
            && let Some(d) = simd_scale_in_division_box(&d_in, val.exp(), true)
        {
            return Self { val: primal, d };
        }
        dual_exp_wide(val, primal, d_in)
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        let u = 1.0 + self.val;
        let d_in = self.d;
        let val = self.val.ln_1p();
        let inv = 1.0 / u;
        if (f64::MIN_POSITIVE..=f64::MAX).contains(&u)
            & (f64::MIN_POSITIVE..=f64::MAX).contains(&inv)
        {
            Self {
                val,
                d: simd_scale_finite(&d_in, inv),
            }
        } else {
            dual_ln_1p_slow(u, d_in, val)
        }
    }
    #[inline(always)]
    fn ln(self) -> Self {
        let u = self.val;
        let d_in = self.d;
        let val = u.ln();
        let inv = 1.0 / u;
        let scalars_ok = (u > 0.0) & (f64::MIN_POSITIVE..=f64::MAX).contains(&inv);
        if let Some(d) = simd_scale_in_division_box(&d_in, inv, scalars_ok) {
            return Self { val, d };
        }
        dual_ln_slow(u, d_in, val)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        self.unary(self.val.sin(), self.val.cos())
    }
    #[inline(always)]
    fn cos(self) -> Self {
        self.unary(self.val.cos(), -self.val.sin())
    }
    #[inline(always)]
    fn tan(self) -> Self {
        let c = self.val.cos();
        self.unary(self.val.tan(), 1.0 / (c * c))
    }
    #[inline(always)]
    fn atan(self) -> Self {
        let x_val = self.val;
        let d_in = self.d;
        let denom = 1.0 + x_val * x_val;
        let inv = 1.0 / denom;
        if (denom <= f64::MAX) & (inv >= f64::MIN_POSITIVE) {
            Self {
                val: x_val.atan(),
                d: simd_scale_finite(&d_in, inv),
            }
        } else {
            dual_atan_slow(x_val, d_in, inv)
        }
    }
    #[inline(always)]
    fn sinh(self) -> Self {
        self.unary(self.val.sinh(), self.val.cosh())
    }
    #[inline(always)]
    fn cosh(self) -> Self {
        self.unary(self.val.cosh(), self.val.sinh())
    }
    #[inline(always)]
    fn tanh(self) -> Self {
        let (g, slope) = tanh_with_slope(self.val);
        self.unary(g, slope)
    }
    #[inline(always)]
    fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::one();
        }
        if p == 1.0 {
            return self;
        }
        if p == 2.0 {
            return self * self;
        }
        if p == 0.5 && self.val > 0.0 {
            return self.sqrt();
        }
        if p == -1.0 {
            return Self::one() / self;
        }
        let g = self.val.powf(p);
        let g1 = if self.val == 0.0 && p > 1.0 {
            0.0
        } else if self.val >= f64::MIN_POSITIVE
            && g.is_finite()
            && g >= f64::MIN_POSITIVE
            && p.is_finite()
        {
            p * (g / self.val)
        } else {
            p * self.val.powf(p - 1.0)
        };
        self.unary(g, g1)
    }
    #[inline(always)]
    fn pow(self, p: Self) -> Self {
        // A constant exponent can use the guarded scalar-power path.  In
        // particular this avoids evaluating ln(0) and 0.powf(-1) for the
        // common x^0/x^1/x^2 cases.
        if !p.has_nonzero_derivative_lanes() {
            return self.powf(p.val);
        }
        if self.val > 0.0 && is_finite_fp(self.val) && is_finite_fp(p.val) {
            let x = self.val;
            let q = p.val;
            let g = if q == 1.0 {
                x
            } else if q == 0.0 {
                1.0
            } else {
                x.powf(q)
            };
            let x_qm1 = if q == 1.0 {
                1.0
            } else if x >= f64::MIN_POSITIVE && is_finite_fp(g) && g >= f64::MIN_POSITIVE {
                g / x
            } else {
                x.powf(q - 1.0)
            };
            let fx = if q == 0.0 {
                0.0
            } else if q == 1.0 {
                1.0
            } else {
                q * x_qm1
            };
            let ln_x = x.ln();
            let fp = if g == 0.0 { 0.0 } else { g * ln_x };
            if is_finite_fp(fx) & is_finite_fp(fp) {
                return Self {
                    val: g,
                    d: simd_bilinear_finite(&self.d, fx, &p.d, fp),
                };
            }
        }
        dual_pow_slow(self.val, self.d, p.val, p.d)
    }
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        let xv = self.val;
        let av = a.val;
        let bv = b.val;
        let xd = self.d;
        let ad = a.d;
        let bd = b.d;
        let val = xv.mul_add(av, bv);
        let scalars_ok = is_finite_fp(xv * av) & is_finite_fp(val);
        if let Some(d) = simd_mul_add_finite(&xd, xv, &ad, av, &bd, scalars_ok) {
            return Self { val, d };
        }
        dual_mul_add_slow(xv, xd, av, ad, bv, bd, val)
    }
    #[inline(always)]
    fn erf(self) -> Self {
        self.unary(libm::erf(self.val), erf_partials(self.val).0)
    }
    #[inline(always)]
    fn erfc(self) -> Self {
        self.unary(libm::erfc(self.val), -erf_partials(self.val).0)
    }
    #[inline(always)]
    fn norm_cdf(self) -> Self {
        self.unary(cdf0(self.val), pdf0(self.val))
    }
    #[inline(always)]
    fn norm_pdf(self) -> Self {
        let p = pdf0(self.val);
        self.unary(p, -self.val * p)
    }
    #[inline(always)]
    fn min_val(self, o: Self) -> Self {
        if o.val.is_nan() || self.val <= o.val {
            self
        } else {
            o
        }
    }
    #[inline(always)]
    fn max_val(self, o: Self) -> Self {
        if o.val.is_nan() || self.val >= o.val {
            self
        } else {
            o
        }
    }
}

#[cold]
#[inline(never)]
fn dual2_unary_slow<const N: usize>(x: Dual2<N>, g: f64, g1: f64, g2: f64) -> Dual2<N> {
    let mut d1 = [0.0; N];
    let mut d2 = [[0.0; N]; N];
    for i in 0..N {
        d1[i] = if x.d1[i] == 0.0 { 0.0 } else { g1 * x.d1[i] };
        for j in 0..N {
            let first = if x.d2[i][j] == 0.0 {
                0.0
            } else {
                g1 * x.d2[i][j]
            };
            let second = if x.d1[i] == 0.0 || x.d1[j] == 0.0 {
                0.0
            } else {
                g2 * x.d1[i] * x.d1[j]
            };
            d2[i][j] = first + second;
        }
    }
    Dual2 { val: g, d1, d2 }
}

#[cold]
#[inline(never)]
fn dual2_mul_slow<const N: usize>(a: Dual2<N>, b: Dual2<N>) -> Dual2<N> {
    let mut d1 = [0.0; N];
    let mut d2 = [[0.0; N]; N];
    for i in 0..N {
        let lhs = if a.d1[i] == 0.0 { 0.0 } else { a.d1[i] * b.val };
        let rhs = if b.d1[i] == 0.0 { 0.0 } else { a.val * b.d1[i] };
        d1[i] = lhs + rhs;
        for j in 0..N {
            let t0 = if a.d2[i][j] == 0.0 {
                0.0
            } else {
                a.d2[i][j] * b.val
            };
            let t1 = if a.d1[i] == 0.0 || b.d1[j] == 0.0 {
                0.0
            } else {
                a.d1[i] * b.d1[j]
            };
            let t2 = if a.d1[j] == 0.0 || b.d1[i] == 0.0 {
                0.0
            } else {
                a.d1[j] * b.d1[i]
            };
            let t3 = if b.d2[i][j] == 0.0 {
                0.0
            } else {
                a.val * b.d2[i][j]
            };
            d2[i][j] = t0 + t1 + t2 + t3;
        }
    }
    Dual2 {
        val: a.val * b.val,
        d1,
        d2,
    }
}

#[cold]
#[inline(never)]
fn dual2_mul_scalar_slow<const N: usize>(mut a: Dual2<N>, o: f64) -> Dual2<N> {
    for i in 0..N {
        if a.d1[i] != 0.0 {
            a.d1[i] *= o;
        }
        for x in &mut a.d2[i] {
            if *x != 0.0 {
                *x *= o;
            }
        }
    }
    Dual2 {
        val: a.val * o,
        d1: a.d1,
        d2: a.d2,
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Dual2<const N: usize> {
    pub val: f64,
    pub d1: [f64; N],
    pub d2: [[f64; N]; N],
}
impl<const N: usize> Default for Dual2<N> {
    #[inline(always)]
    fn default() -> Self {
        Self {
            val: 0.0,
            d1: [0.0; N],
            d2: [[0.0; N]; N],
        }
    }
}
impl<const N: usize> Dual2<N> {
    /// Seed one first-order derivative lane. Out-of-range indices preserve
    /// the legacy constant result; use [`Self::try_variable`] dynamically.
    #[inline(always)]
    pub fn variable(val: f64, index: usize) -> Self {
        let mut x = Self {
            val,
            d1: [0.0; N],
            d2: [[0.0; N]; N],
        };
        if index < N {
            x.d1[index] = 1.0;
        }
        x
    }
    #[inline(always)]
    pub fn from_value(val: f64) -> Self {
        Self {
            val,
            d1: [0.0; N],
            d2: [[0.0; N]; N],
        }
    }
    #[inline]
    fn unary(self, g: f64, g1: f64, g2: f64) -> Self {
        if !(is_finite_fp(g1) & is_finite_fp(g2) & simd_all_finite(&self.d1)) {
            return dual2_unary_slow(self, g, g1, g2);
        }
        let g2_d1 = simd_scale_finite(&self.d1, g2);
        if !simd_all_finite(&g2_d1) {
            return dual2_unary_slow(self, g, g1, g2);
        }
        let d1 = simd_scale_finite(&self.d1, g1);
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d2[i] = simd_bilinear_finite(&self.d2[i], g1, &self.d1, g2_d1[i]);
        }
        Self { val: g, d1, d2 }
    }
    #[inline(always)]
    fn add_assign_in_place(&mut self, o: Self) {
        self.val += o.val;
        simd_add_assign(&mut self.d1, &o.d1);
        for i in 0..N {
            simd_add_assign(&mut self.d2[i], &o.d2[i]);
        }
    }
    #[inline(always)]
    fn sub_assign_in_place(&mut self, o: Self) {
        self.val -= o.val;
        simd_sub_assign(&mut self.d1, &o.d1);
        for i in 0..N {
            simd_sub_assign(&mut self.d2[i], &o.d2[i]);
        }
    }
}
impl<const N: usize> Add for Dual2<N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d2[i] = simd_add(&self.d2[i], &o.d2[i]);
        }
        Self {
            val: self.val + o.val,
            d1: simd_add(&self.d1, &o.d1),
            d2,
        }
    }
}
impl<const N: usize> Sub for Dual2<N> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d2[i] = simd_sub(&self.d2[i], &o.d2[i]);
        }
        Self {
            val: self.val - o.val,
            d1: simd_sub(&self.d1, &o.d1),
            d2,
        }
    }
}
impl<const N: usize> Mul for Dual2<N> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        if !(is_finite_fp(self.val)
            & is_finite_fp(o.val)
            & simd_all_finite(&self.d1)
            & simd_all_finite(&o.d1))
        {
            return dual2_mul_slow(self, o);
        }
        let d1 = simd_bilinear_finite(&self.d1, o.val, &o.d1, self.val);
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d2[i] = simd_dual2_mul_row_finite(
                &self.d2[i],
                &o.d1,
                &self.d1,
                &o.d2[i],
                [o.val, self.d1[i], o.d1[i], self.val],
            );
        }
        Self {
            val: self.val * o.val,
            d1,
            d2,
        }
    }
}

#[cold]
#[inline(never)]
fn dual2_division_slow<const N: usize>(a: Dual2<N>, b: Dual2<N>) -> Dual2<N> {
    let primal = quotient_primal_val(a.val, b.val);
    if b.val == 0.0 || !b.val.is_finite() || !a.all_lanes_finite() || !b.all_lanes_finite() {
        let inv_b = 1.0 / b.val;
        let inv_b2 = inv_b * inv_b;
        let mut out = a * b.unary(inv_b, -inv_b2, 2.0 * inv_b2 * inv_b);
        out.val = primal;
        return out;
    }

    let inv_b = 1.0 / b.val;
    let inv_b2 = inv_b * inv_b;
    let _inv_b3 = inv_b2 * inv_b;
    let reciprocal = b.unary(inv_b, -inv_b2, 2.0 * inv_b2 * inv_b);
    let mut needs_scaled = !inv_b.is_finite()
        || product_lost_scale(inv_b, inv_b)
        || product_lost_scale(inv_b2, inv_b)
        || !reciprocal.all_lanes_finite();
    for i in 0..N {
        needs_scaled |= product_lost_scale(b.d1[i], -inv_b2);
        for j in 0..N {
            needs_scaled |= product_lost_scale(b.d2[i][j], -inv_b2)
                || product_lost_scale(inv_b2 * 2.0, inv_b)
                || product_lost_scale(b.d1[i], b.d1[j])
                || product_lost_scale(2.0 * inv_b2 * inv_b, b.d1[i])
                || product_lost_scale(2.0 * inv_b2 * inv_b * b.d1[i], b.d1[j]);
        }
    }
    let mut legacy = a * reciprocal;
    legacy.val = primal;
    for i in 0..N {
        needs_scaled |= product_lost_scale(a.d1[i], reciprocal.val)
            || product_lost_scale(a.val, reciprocal.d1[i]);
        for j in 0..N {
            needs_scaled |= product_lost_scale(a.d2[i][j], reciprocal.val)
                || product_lost_scale(a.d1[i], reciprocal.d1[j])
                || product_lost_scale(a.d1[j], reciprocal.d1[i])
                || product_lost_scale(a.val, reciprocal.d2[i][j]);
        }
    }
    if !needs_scaled && legacy.all_lanes_finite() {
        return legacy;
    }

    let val = quotient_lane([(a.val, 1.0)], b.val);
    let d1 = core::array::from_fn(|i| quotient_lane([(a.d1[i], 1.0), (-val, b.d1[i])], b.val));
    let d2 = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            quotient_lane(
                [
                    (a.d2[i][j], 1.0),
                    (-val, b.d2[i][j]),
                    (-d1[i], b.d1[j]),
                    (-d1[j], b.d1[i]),
                ],
                b.val,
            )
        })
    });
    Dual2 {
        val: primal,
        d1,
        d2,
    }
}

#[cold]
#[inline(never)]
fn dual2_scalar_division_slow<const N: usize>(a: Dual2<N>, b: f64) -> Dual2<N> {
    let primal = quotient_primal_val(a.val, b);
    if b == 0.0 || !b.is_finite() || !a.all_lanes_finite() {
        let mut out = a * (1.0 / b);
        out.val = primal;
        return out;
    }
    let inv = 1.0 / b;
    let needs_scaled = !inv.is_finite()
        || product_lost_scale(a.val, inv)
        || a.d1.iter().copied().any(|x| product_lost_scale(x, inv))
        || a.d2
            .iter()
            .flatten()
            .copied()
            .any(|x| product_lost_scale(x, inv));
    if !needs_scaled {
        return a * inv;
    }
    Dual2 {
        val: primal,
        d1: a.d1.map(|x| quotient_lane([(x, 1.0)], b)),
        d2: a.d2.map(|row| row.map(|x| quotient_lane([(x, 1.0)], b))),
    }
}

impl<const N: usize> Div for Dual2<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        if dual2_division_in_fast_box(&self, &o) {
            let inv_b = 1.0 / o.val;
            let inv_b2 = inv_b * inv_b;
            let _inv_b3 = inv_b2 * inv_b;
            return self * o.unary(inv_b, -inv_b2, 2.0 * inv_b2 * inv_b);
        }
        dual2_division_slow(self, o)
    }
}
impl<const N: usize> Neg for Dual2<N> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d2[i] = simd_neg(&self.d2[i]);
        }
        Self {
            val: -self.val,
            d1: simd_neg(&self.d1),
            d2,
        }
    }
}
impl<const N: usize> Add<f64> for Dual2<N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: f64) -> Self {
        Self {
            val: self.val + o,
            d1: self.d1,
            d2: self.d2,
        }
    }
}
impl<const N: usize> Sub<f64> for Dual2<N> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: f64) -> Self {
        Self {
            val: self.val - o,
            d1: self.d1,
            d2: self.d2,
        }
    }
}
impl<const N: usize> Mul<f64> for Dual2<N> {
    type Output = Self;
    #[inline]
    fn mul(self, o: f64) -> Self {
        if is_finite_fp(o) {
            let mut d2 = [[0.0; N]; N];
            for i in 0..N {
                d2[i] = simd_scale_finite(&self.d2[i], o);
            }
            Self {
                val: self.val * o,
                d1: simd_scale_finite(&self.d1, o),
                d2,
            }
        } else {
            dual2_mul_scalar_slow(self, o)
        }
    }
}
impl<const N: usize> Div<f64> for Dual2<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: f64) -> Self {
        if dual2_scalar_division_in_fast_box(&self, o) {
            self * (1.0 / o)
        } else {
            dual2_scalar_division_slow(self, o)
        }
    }
}
impl<const N: usize> Real for Dual2<N> {
    fn sum_products<const M: usize>(terms: &[(ScaledJetCoeff, [Self; M])]) -> Self {
        crate::products::second(terms)
    }
    fn lift_jet2_fn(
        inputs: &[Self],
        value: f64,
        grad: impl Fn(usize) -> ScaledJetCoeff,
        hess: impl Fn(usize, usize) -> ScaledJetCoeff,
    ) -> Self {
        let g: Vec<_> = (0..inputs.len()).map(grad).collect();
        let active_d1: Vec<_> = inputs
            .iter()
            .map(|input| input.d1.iter().any(|&x| x != 0.0))
            .collect();
        let d1 = core::array::from_fn(|p| {
            let mut acc = WideVal::default();
            for (input, &ga) in inputs.iter().zip(&g) {
                acc.add_coeff_mul_f64(ga, input.d1[p]);
            }
            acc.to_f64()
        });
        // Keep every output lane wide across the entire dynamic input dimension.
        let mut d2: Vec<[WideVal; N]> = (0..N)
            .map(|_| core::array::from_fn(|_| WideVal::default()))
            .collect();
        for (a, input) in inputs.iter().enumerate() {
            for (p, row) in d2.iter_mut().enumerate() {
                for (q, acc) in row.iter_mut().enumerate() {
                    acc.add_coeff_mul_f64(g[a], input.d2[p][q]);
                }
            }
            if !active_d1[a] {
                continue;
            }
            for (b, other) in inputs.iter().enumerate() {
                if !active_d1[b] {
                    continue;
                }
                let hab = hess(a, b);
                for (p, row) in d2.iter_mut().enumerate() {
                    for (q, acc) in row.iter_mut().enumerate() {
                        acc.add_coeff_mul_f64_pair(hab, input.d1[p], other.d1[q]);
                    }
                }
            }
        }
        Self {
            val: value,
            d1,
            d2: core::array::from_fn(|p| core::array::from_fn(|q| d2[p][q].to_f64())),
        }
    }

    fn lift_jet2_rational_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[RationalJet2Term<M>],
    ) -> Self {
        let d1 = Dual::lift_jet2_rational_terms(
            &inputs.map(|input| Dual {
                val: input.val,
                d: input.d1,
            }),
            value,
            terms,
        )
        .d;
        let d2 = core::array::from_fn(|p| {
            core::array::from_fn(|q| {
                let mut acc = WideVal::default();
                let mut rational = WideVal::default();
                for term in terms {
                    for (a, input) in inputs.iter().enumerate() {
                        let coeff = term.grad[a];
                        let dest = if coeff.denom == 1 {
                            &mut acc
                        } else {
                            &mut rational
                        };
                        dest.add_rational_coeff_mul_f64(coeff, input.d2[p][q]);
                        if input.d1[p] == 0.0 {
                            continue;
                        }
                        for (b, other) in inputs.iter().enumerate() {
                            if other.d1[q] == 0.0 {
                                continue;
                            }
                            if a == b || term.hess[a][b] == term.hess[b][a] {
                                let coeff = term.hess[a][b];
                                let dest = if coeff.denom == 1 {
                                    &mut acc
                                } else {
                                    &mut rational
                                };
                                dest.add_rational_coeff_mul_f64_pair(
                                    coeff,
                                    input.d1[p],
                                    other.d1[q],
                                );
                            } else {
                                let product = sym_rational_hess(term, a, b)
                                    .mul_f64(input.d1[p])
                                    .mul_f64(other.d1[q]);
                                let dest = if product.is_dyadic() {
                                    &mut acc
                                } else {
                                    &mut rational
                                };
                                dest.add_assign(&product);
                            }
                        }
                    }
                }
                if !rational.is_zero() {
                    acc.add_assign(&rational);
                }
                acc.to_f64()
            })
        });
        Self { val: value, d1, d2 }
    }

    fn lift_jet2_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[Jet2Term<M>],
    ) -> Self {
        let d1 = core::array::from_fn(|p| {
            if inputs.iter().all(|x| x.d1[p] == 0.0) {
                return 0.0;
            }
            let mut acc = WideVal::default();
            for term in terms {
                for (a, input) in inputs.iter().enumerate() {
                    acc.add_coeff_mul_f64(term.grad[a], input.d1[p]);
                }
            }
            acc.to_f64()
        });
        let d2 = core::array::from_fn(|p| {
            core::array::from_fn(|q| {
                let mut acc = WideVal::default();
                for term in terms {
                    for (a, input) in inputs.iter().enumerate() {
                        acc.add_coeff_mul_f64(term.grad[a], input.d2[p][q]);
                        if input.d1[p] != 0.0 {
                            for (b, other) in inputs.iter().enumerate() {
                                acc.add_coeff_mul_f64_pair(
                                    term.hess[a][b],
                                    input.d1[p],
                                    other.d1[q],
                                );
                            }
                        }
                    }
                }
                acc.to_f64()
            })
        });
        Self { val: value, d1, d2 }
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        Self::from_value(v)
    }
    #[inline(always)]
    fn val(self) -> f64 {
        self.val
    }
    #[inline]
    fn all_lanes_finite(&self) -> bool {
        let mut ok = is_finite_fp(self.val) & simd_all_finite(&self.d1);
        for row in &self.d2 {
            ok &= simd_all_finite(row);
        }
        ok
    }
    #[inline]
    fn has_nonzero_derivative_lanes(&self) -> bool {
        if simd_any_nonzero(&self.d1) {
            return true;
        }
        for row in &self.d2 {
            if simd_any_nonzero(row) {
                return true;
            }
        }
        false
    }
    #[inline]
    fn nonzero_derivative_lane_mask(&self) -> u64 {
        let mut mask = 0u64;
        for i in 0..N.min(64) {
            if self.d1[i] != 0.0
                || self.d2[i].iter().any(|&v| v != 0.0)
                || (0..N).any(|j| self.d2[j][i] != 0.0)
            {
                mask |= 1u64 << i;
            }
        }
        if mask == 0 && self.has_nonzero_derivative_lanes() {
            u64::MAX
        } else {
            mask
        }
    }
    #[inline]
    fn abs(self) -> Self {
        self.unary(
            self.val.abs(),
            if self.val >= 0.0 { 1.0 } else { -1.0 },
            0.0,
        )
    }
    #[inline]
    fn sqrt(self) -> Self {
        let g = self.val.sqrt();
        if g == 0.0 {
            return self.unary(g, 0.0, 0.0);
        }
        if self.val > 0.0
            && is_finite_fp(self.val)
            && !(denominator_in_division_box(self.val) & dual2_lanes_in_division_box(&self))
            && self.all_lanes_finite()
        {
            return Self::lift_jet2_terms(&[self], g, &[sqrt_jet2(self.val)]);
        }
        self.unary(g, 0.5 / g, -0.25 / (g * g * g))
    }
    #[inline]
    fn exp(self) -> Self {
        let g = self.val.exp();
        if self.val.abs() <= 500.0 && dual2_lanes_in_division_box(&self) {
            return self.unary(g, g, g);
        }
        dual2_exp_wide(self, g)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        let g = self.val.exp();
        if self.val.abs() <= 500.0 && dual2_lanes_in_division_box(&self) {
            return self.unary(self.val.exp_m1(), g, g);
        }
        dual2_exp_wide(self, self.val.exp_m1())
    }
    #[inline]
    fn ln_1p(self) -> Self {
        dual2_ln_u(self, self.val.ln_1p(), 1.0 + self.val)
    }
    #[inline]
    fn ln(self) -> Self {
        dual2_ln_u(self, self.val.ln(), self.val)
    }
    #[inline]
    fn sin(self) -> Self {
        let s = self.val.sin();
        self.unary(s, self.val.cos(), -s)
    }
    #[inline]
    fn cos(self) -> Self {
        let c = self.val.cos();
        self.unary(c, -self.val.sin(), -c)
    }
    #[inline]
    fn tan(self) -> Self {
        let c = self.val.cos();
        let g = 1.0 / (c * c);
        let t = self.val.tan();
        self.unary(t, g, 2.0 * t * g)
    }
    #[inline]
    fn atan(self) -> Self {
        if is_finite_fp(self.val)
            && !(lane_in_division_box(self.val) & dual2_lanes_in_division_box(&self))
            && self.all_lanes_finite()
        {
            return Self::lift_jet2_terms(&[self], self.val.atan(), &[atan_jet2(self.val)]);
        }
        let denom = 1.0 + self.val * self.val;
        self.unary(
            self.val.atan(),
            1.0 / denom,
            -2.0 * self.val / (denom * denom),
        )
    }
    #[inline]
    fn sinh(self) -> Self {
        let s = self.val.sinh();
        self.unary(s, self.val.cosh(), s)
    }
    #[inline]
    fn cosh(self) -> Self {
        let c = self.val.cosh();
        self.unary(c, self.val.sinh(), c)
    }
    #[inline]
    fn tanh(self) -> Self {
        let (g, slope) = tanh_with_slope(self.val);
        self.unary(g, slope, -2.0 * g * slope)
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::one();
        }
        if p == 1.0 {
            return self;
        }
        if p == 2.0 {
            return self * self;
        }
        if p == 0.5 && self.val > 0.0 {
            return self.sqrt();
        }
        if p == -1.0 {
            return Self::one() / self;
        }
        let g = self.val.powf(p);
        let g1 = if self.val == 0.0 && p > 1.0 {
            0.0
        } else if self.val >= f64::MIN_POSITIVE
            && g.is_finite()
            && g >= f64::MIN_POSITIVE
            && p.is_finite()
        {
            p * (g / self.val)
        } else {
            p * self.val.powf(p - 1.0)
        };
        let g2 = if self.val == 0.0 && p > 2.0 {
            0.0
        } else if self.val >= f64::MIN_POSITIVE
            && g.is_finite()
            && g >= f64::MIN_POSITIVE
            && p.is_finite()
        {
            p * (p - 1.0) * (g / self.val) / self.val
        } else {
            p * (p - 1.0) * self.val.powf(p - 2.0)
        };
        self.unary(g, g1, g2)
    }
    fn pow(self, p: Self) -> Self {
        if !p.has_nonzero_derivative_lanes() {
            return self.powf(p.val);
        }
        if self.val <= 0.0 && self.val.is_finite() {
            let (g, fx, fp, [fxx, fxp, fpp]) = pow_nonpositive_base_partials(self.val, p.val);
            let mut d1 = [0.0; N];
            let mut d2 = [[0.0; N]; N];
            for i in 0..N {
                let tx = if self.d1[i] == 0.0 {
                    0.0
                } else {
                    fx * self.d1[i]
                };
                let tp = if p.d1[i] == 0.0 { 0.0 } else { fp * p.d1[i] };
                d1[i] = (tx + tp) + 0.0;
                for j in 0..N {
                    let t_x2 = if self.d2[i][j] == 0.0 {
                        0.0
                    } else {
                        fx * self.d2[i][j]
                    };
                    let t_p2 = if p.d2[i][j] == 0.0 {
                        0.0
                    } else {
                        fp * p.d2[i][j]
                    };
                    let t_xx = if self.d1[i] == 0.0 || self.d1[j] == 0.0 {
                        0.0
                    } else {
                        (fxx * self.d1[i]) * self.d1[j]
                    };
                    let t_xp1 = if self.d1[i] == 0.0 || p.d1[j] == 0.0 {
                        0.0
                    } else {
                        (fxp * self.d1[i]) * p.d1[j]
                    };
                    let t_xp2 = if self.d1[j] == 0.0 || p.d1[i] == 0.0 {
                        0.0
                    } else {
                        (fxp * self.d1[j]) * p.d1[i]
                    };
                    let t_pp = if p.d1[i] == 0.0 || p.d1[j] == 0.0 {
                        0.0
                    } else {
                        (fpp * self.d1[i]) * p.d1[j]
                    };
                    d2[i][j] = (t_x2 + t_p2 + t_xx + t_xp1 + t_xp2 + t_pp) + 0.0;
                }
            }
            return Self { val: g, d1, d2 };
        }
        if self.val > 0.0 && self.val.is_finite() && p.val.is_finite() {
            let x = self.val;
            let q = p.val;
            let g = if q == 1.0 {
                x
            } else if q == 0.0 {
                1.0
            } else {
                x.powf(q)
            };
            let x_qm1 = if q == 1.0 {
                1.0
            } else if x >= f64::MIN_POSITIVE && g.is_finite() && g >= f64::MIN_POSITIVE {
                g / x
            } else {
                x.powf(q - 1.0)
            };
            let fx = if q == 0.0 {
                0.0
            } else if q == 1.0 {
                1.0
            } else {
                q * x_qm1
            };
            let ln_x = x.ln();
            let fp = g * ln_x;
            let fxx = if q == 0.0 || q == 1.0 {
                0.0
            } else if q == 2.0 {
                2.0
            } else if x >= f64::MIN_POSITIVE && x_qm1.is_finite() && x_qm1 >= f64::MIN_POSITIVE {
                q * (q - 1.0) * (x_qm1 / x)
            } else {
                q * (q - 1.0) * x.powf(q - 2.0)
            };
            let fxp = x_qm1 * q.mul_add(ln_x, 1.0);
            let fpp = fp * ln_x;
            let mut d1 = [0.0; N];
            let mut d2 = [[0.0; N]; N];
            for i in 0..N {
                let tx = if self.d1[i] == 0.0 {
                    0.0
                } else {
                    fx * self.d1[i]
                };
                let tp = if p.d1[i] == 0.0 { 0.0 } else { fp * p.d1[i] };
                d1[i] = tx + tp;
                for j in 0..N {
                    let t_x2 = if self.d2[i][j] == 0.0 {
                        0.0
                    } else {
                        fx * self.d2[i][j]
                    };
                    let t_p2 = if p.d2[i][j] == 0.0 {
                        0.0
                    } else {
                        fp * p.d2[i][j]
                    };
                    let t_xx = if self.d1[i] == 0.0 || self.d1[j] == 0.0 {
                        0.0
                    } else {
                        (fxx * self.d1[i]) * self.d1[j]
                    };
                    let t_xp1 = if self.d1[i] == 0.0 || p.d1[j] == 0.0 {
                        0.0
                    } else {
                        (fxp * self.d1[i]) * p.d1[j]
                    };
                    let t_xp2 = if self.d1[j] == 0.0 || p.d1[i] == 0.0 {
                        0.0
                    } else {
                        (fxp * self.d1[j]) * p.d1[i]
                    };
                    let t_pp = if p.d1[i] == 0.0 || p.d1[j] == 0.0 {
                        0.0
                    } else {
                        (fpp * p.d1[i]) * p.d1[j]
                    };
                    d2[i][j] = t_x2 + t_p2 + t_xx + t_xp1 + t_xp2 + t_pp;
                }
            }
            let out = Self { val: g, d1, d2 };
            if out.all_lanes_finite() {
                return out;
            }
        }
        (p * self.ln()).exp()
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self {
            val: self.val.mul_add(a.val, b.val),
            ..mul_add_lanes(self, a, b)
        }
    }
    #[inline]
    fn erf(self) -> Self {
        let (first, second) = erf_partials(self.val);
        self.unary(libm::erf(self.val), first, second)
    }
    #[inline]
    fn erfc(self) -> Self {
        let (first, second) = erf_partials(self.val);
        self.unary(libm::erfc(self.val), -first, -second)
    }
    #[inline]
    fn norm_cdf(self) -> Self {
        let p = pdf0(self.val);
        self.unary(cdf0(self.val), p, -self.val * p)
    }
    #[inline]
    fn norm_pdf(self) -> Self {
        let (p, first, second) = normal_pdf_jet(self.val);
        self.unary(p, first, second)
    }
    #[inline(always)]
    fn min_val(self, o: Self) -> Self {
        if o.val.is_nan() || self.val <= o.val {
            self
        } else {
            o
        }
    }
    #[inline(always)]
    fn max_val(self, o: Self) -> Self {
        if o.val.is_nan() || self.val >= o.val {
            self
        } else {
            o
        }
    }
}

macro_rules! impl_dual_common {
    ($ty:ident, #[$inline:meta]) => {
        impl<const N: usize> PartialEq for $ty<N> {
            /// Equality of an AD scalar is equality of its primal value.  This keeps
            /// `PartialEq` consistent with `PartialOrd`: derivative lanes are
            /// metadata, not part of the mathematical scalar being compared.
            #[$inline]
            fn eq(&self, other: &Self) -> bool {
                self.val == other.val
            }
        }
        impl<const N: usize> PartialOrd for $ty<N> {
            #[$inline]
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                self.val.partial_cmp(&o.val)
            }
        }
        impl<const N: usize> fmt::Display for $ty<N> {
            #[$inline]
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.val)
            }
        }
        impl<const N: usize> $ty<N> {
            #[$inline]
            pub fn new(val: f64, index: usize) -> Self {
                Self::variable(val, index)
            }
            #[$inline]
            pub fn seed(val: f64, index: usize) -> Self {
                Self::variable(val, index)
            }

            /// Fallible variable seeding for callers whose lane index is dynamic.
            ///
            /// The legacy [`Self::variable`] constructor remains allocation-free and
            /// preserves its compatibility behavior for out-of-range indices.
            #[$inline]
            pub fn try_variable(val: f64, index: usize) -> Option<Self> {
                (index < N).then(|| Self::variable(val, index))
            }
        }
        impl<const N: usize> AddAssign for $ty<N> {
            #[$inline]
            fn add_assign(&mut self, o: Self) {
                self.add_assign_in_place(o);
            }
        }
        impl<const N: usize> SubAssign for $ty<N> {
            #[$inline]
            fn sub_assign(&mut self, o: Self) {
                self.sub_assign_in_place(o);
            }
        }
        impl<const N: usize> MulAssign for $ty<N> {
            #[$inline]
            fn mul_assign(&mut self, o: Self) {
                *self = *self * o
            }
        }
        impl<const N: usize> DivAssign for $ty<N> {
            #[$inline]
            fn div_assign(&mut self, o: Self) {
                *self = *self / o
            }
        }
        // Scalar-left convenience operators used in generic formulas.
        impl<const N: usize> Add<$ty<N>> for f64 {
            type Output = $ty<N>;
            #[$inline]
            fn add(self, r: $ty<N>) -> $ty<N> {
                r + self
            }
        }
        impl<const N: usize> Sub<$ty<N>> for f64 {
            type Output = $ty<N>;
            #[$inline]
            fn sub(self, r: $ty<N>) -> $ty<N> {
                $ty::from_value(self) - r
            }
        }
        impl<const N: usize> Mul<$ty<N>> for f64 {
            type Output = $ty<N>;
            #[$inline]
            fn mul(self, r: $ty<N>) -> $ty<N> {
                r * self
            }
        }
        impl<const N: usize> Div<$ty<N>> for f64 {
            type Output = $ty<N>;
            #[$inline]
            fn div(self, r: $ty<N>) -> $ty<N> {
                $ty::from_value(self) / r
            }
        }
    };
}

impl_dual_common!(Dual, #[inline(always)]);
impl_dual_common!(Dual2, #[inline]);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_leaf_products_preserve_inactive_lanes_and_signed_zero() {
        let x = Dual {
            val: 2.0,
            d: [0.0, -0.0, 1.0, -1.0],
        };
        for factor in [-3.0, 0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let constant = Dual::from_value(factor);
            let scalar_product = x * factor;
            for result in [
                x.scale(x.val * factor, factor),
                x * constant,
                constant * x,
                scalar_product,
            ] {
                assert_eq!(result.d[0].to_bits(), 0.0_f64.to_bits());
                for (actual, expected) in result.d[2..].iter().zip([factor, -factor]) {
                    assert!(*actual == expected || (actual.is_nan() && expected.is_nan()));
                }
            }
            for result in [x.scale(0.0, factor), x * constant, constant * x] {
                assert_eq!(result.d[1].to_bits(), 0.0_f64.to_bits());
            }
            let zero: f64 = if factor.is_finite() { 0.0 } else { -0.0 };
            assert_eq!(scalar_product.d[1].to_bits(), zero.to_bits());
        }
    }

    #[test]
    fn dual_stable_unaries_preserve_wide_and_inactive_lanes() {
        fn check_exp_lane(actual: f64, expected: f64) {
            assert!(actual.is_finite());
            if expected == 0.0 {
                assert_eq!(actual.to_bits(), 0.0_f64.to_bits());
            } else {
                assert!((actual / expected - 1.0).abs() <= 2e-14);
            }
        }
        fn check<const N: usize>() {
            let lanes = |seed| {
                core::array::from_fn(|i| match i {
                    0 => 0.0,
                    1 => -0.0,
                    _ => seed,
                })
            };
            for (val, seed) in [
                (0.25_f64, 1.0),
                (0.25, f64::from_bits(DIVISION_LOWER_BITS)),
                (0.25, f64::from_bits(DIVISION_LOWER_BITS - 1)),
                (0.25, f64::from_bits(DIVISION_UPPER_BITS)),
                (0.25, f64::from_bits(DIVISION_UPPER_BITS + 1)),
                (720.0, 1e-300),
                (-720.0, 1e200),
                (-800.0, 1e200),
                (-512.0, 1e155),
                (-1e150, 1e150),
            ] {
                let x = Dual::<N> {
                    val,
                    d: lanes(seed),
                };
                let half_exp = (0.5 * val).exp();
                let expected = half_exp * (seed * half_exp);
                for (result, primal) in [(x.exp(), val.exp()), (x.exp_m1(), val.exp_m1())] {
                    assert_eq!(result.val.to_bits(), primal.to_bits());
                    assert_eq!(result.d[0].to_bits(), 0.0_f64.to_bits());
                    assert_eq!(result.d[1].to_bits(), 0.0_f64.to_bits());
                    for &actual in &result.d[2..] {
                        check_exp_lane(actual, expected);
                    }
                }
            }
            for (val, seed) in [
                (0.25, 3.0),
                ((-1.0_f64).next_up(), 1e-300),
                (1e308, 1e308),
                (f64::MAX, f64::MAX),
            ] {
                let result = Dual::<N> {
                    val,
                    d: lanes(seed),
                }
                .ln_1p();
                let expected = seed / (1.0 + val);
                assert_eq!(result.val.to_bits(), val.ln_1p().to_bits());
                assert_eq!(result.d[0].to_bits(), 0.0_f64.to_bits());
                assert_eq!(result.d[1].to_bits(), 0.0_f64.to_bits());
                for actual in &result.d[2..] {
                    assert!((actual / expected - 1.0).abs() <= 2e-15);
                }
            }
        }
        assert!(dual_lanes_in_division_box(&[]));
        check::<4>();
        check::<5>();
        for (val, seed1, seed2) in [
            (720.0_f64, 1e-300, 0.0),
            (-720.0, 1e200, 0.0),
            (-800.0, 1e200, 0.0),
            (-512.0, 1e155, 0.0),
            (-1e150, 1e150, 1e300),
            (0.25, 0.0, 1e300),
        ] {
            let x = Dual2::<2> {
                val,
                d1: [seed1, -0.0],
                d2: [[seed2, 0.0], [-0.0, 0.0]],
            };
            let half_exp = (0.5 * val).exp();
            let expected_d1 = half_exp * (seed1 * half_exp);
            let expected_d2 = half_exp * (seed2 * half_exp) + (seed1 * half_exp).powi(2);
            for (result, primal) in [(x.exp(), val.exp()), (x.exp_m1(), val.exp_m1())] {
                assert_eq!(result.val.to_bits(), primal.to_bits());
                check_exp_lane(result.d1[0], expected_d1);
                check_exp_lane(result.d2[0][0], expected_d2);
                for inactive in [
                    result.d1[1],
                    result.d2[0][1],
                    result.d2[1][0],
                    result.d2[1][1],
                ] {
                    assert_eq!(inactive.to_bits(), 0.0_f64.to_bits());
                }
            }
        }
    }

    #[test]
    fn half_power_at_zero_retains_singular_active_and_zero_inactive_lanes() {
        for value in [0.0, -0.0] {
            let x = Dual::<2>::variable(value, 0);
            let y = x.powf(0.5);
            assert_eq!(y.val, 0.0);
            assert_eq!(y.d, [f64::INFINITY, 0.0]);
            assert_eq!(x.sqrt().d, [0.0; 2]);
            assert_eq!(Dual::<2>::from_value(value).powf(0.5).d, [0.0; 2]);

            let x = Dual2::<2>::variable(value, 0);
            let y = x.powf(0.5);
            assert_eq!(y.val, 0.0);
            assert_eq!(y.d1, [f64::INFINITY, 0.0]);
            assert_eq!(y.d2, [[f64::NEG_INFINITY, 0.0], [0.0, 0.0]]);
            assert_eq!(x.sqrt().d1, [0.0; 2]);
            assert_eq!(x.sqrt().d2, [[0.0; 2]; 2]);
            let constant = Dual2::<2>::from_value(value).powf(0.5);
            assert_eq!(constant.d1, [0.0; 2]);
            assert_eq!(constant.d2, [[0.0; 2]; 2]);
        }
    }

    #[test]
    fn frexp_bits_and_scalbn_bits_match_libm_bit_for_bit() {
        let mut samples = vec![
            0.0_f64,
            -0.0,
            f64::from_bits(1),
            f64::from_bits(2),
            f64::from_bits(3),
            f64::from_bits(0x0008_0000_0000_0001),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE.next_up(),
            f64::from_bits(0x3cb8_0000_0000_0001),
            f64::from_bits(0x3ca0_0000_0000_0001),
            1e-320,
            1e-310,
            1e-300,
            0.5,
            1.0,
            std::f64::consts::PI,
            1e300,
            f64::MAX.next_down(),
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
        ];
        let negs: Vec<f64> = samples.iter().map(|&x| -x).collect();
        samples.extend(negs);

        let mut shifts = vec![
            i32::MIN,
            i32::MIN + 1,
            -5000,
            -2960,
            -2099,
            -2098,
            -2097,
            -1991,
            -1076,
            -1075,
            -1074,
            -1073,
            -1023,
            -1022,
            -1021,
            -969,
            -54,
            -53,
            -52,
            -1,
            0,
            1,
            52,
            53,
            54,
            969,
            1022,
            1023,
            1024,
            2046,
            2047,
            2097,
            2098,
            5000,
            i32::MAX - 1,
            i32::MAX,
        ];
        shifts.extend(-128..=128);

        for &x in &samples {
            let (m_got, e_got) = frexp_bits(x);
            let (m_exp, e_exp) = libm::frexp(x);
            assert_eq!(e_got, e_exp, "frexp exp mismatch for {x:e}");
            if m_exp.is_nan() {
                assert!(m_got.is_nan(), "frexp NaN mismatch for {x:e}");
            } else {
                assert_eq!(
                    m_got.to_bits(),
                    m_exp.to_bits(),
                    "frexp mantissa mismatch for {x:e}"
                );
            }
            for &n in &shifts {
                let got = scalbn_bits(x, n);
                let exp = libm::scalbn(x, n);
                if exp.is_nan() {
                    assert!(got.is_nan(), "scalbn NaN mismatch for x={x:e}, n={n}");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        exp.to_bits(),
                        "scalbn mismatch for x={x:e} ({:#018x}), n={n}: got={got:e} ({:#018x}), exp={exp:e} ({:#018x})",
                        x.to_bits(),
                        got.to_bits(),
                        exp.to_bits(),
                    );
                }
            }
        }
    }

    #[test]
    fn expm1_wide_lane_and_dual_pow_edge_cases() {
        for val in [
            -1e150_f64,
            -800.0,
            -720.0,
            -512.0,
            0.0,
            -0.0,
            0.25,
            720.0,
            5000.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            for seed in [
                0.0_f64,
                -0.0,
                f64::from_bits(1),
                -f64::from_bits(1),
                1e-310,
                -1e-310,
                1.0,
                -1.0,
                1e200,
                -1e200,
                1e300,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ] {
                let got = expm1_wide_lane(val, seed);
                let mut wide = WideVal::default();
                wide.add_coeff_mul_f64(exp_coefficient(val), seed);
                let exp = wide.to_f64();
                if exp.is_nan() {
                    assert!(got.is_nan(), "val={val:e}, seed={seed:e}");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        exp.to_bits(),
                        "val={val:e}, seed={seed:e}: got={got:e}, exp={exp:e}"
                    );
                }
            }
        }

        // Subnormal x with variable exponent q = 1.0 avoids 1/x = inf and subnormal/subnormal.
        let x_sub = Dual::<2>::variable(1e-310, 0);
        let p_one = Dual::<2>::variable(1.0, 1);
        let z = x_sub.pow(p_one);
        assert_eq!(z.val.to_bits(), 1e-310_f64.to_bits());
        assert_eq!(z.d[0], 1.0);
        assert!((z.d[1] - 1e-310 * 1e-310_f64.ln()).abs() <= 1e-322);

        // Underflowing primal g = (1e-200)^2 = 0.0 retains exact finite fx = 2e-200.
        let x_tiny = Dual::<2>::variable(1e-200, 0);
        let p_two = Dual::<2>::variable(2.0, 1);
        let z2 = x_tiny.pow(p_two);
        assert_eq!(z2.val, 0.0);
        assert!((z2.d[0] / 2e-200 - 1.0).abs() <= 2e-15);
        assert_eq!(z2.d[1].to_bits(), 0.0_f64.to_bits());
    }
}
