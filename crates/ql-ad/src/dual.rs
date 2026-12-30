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

// The normal PDF is still a normal binary64 number at 37.5 and
// becomes subnormal near 37.616. Switch before the first loss of bits.
pub(crate) const GAUSSIAN_DIRECT_LIMIT: f64 = 37.5;

// Keep the same elementary values in forward and reverse mode.
// Tail coefficients must survive until multiplied by the actual seeds.
#[derive(Clone, Copy)]
pub(crate) enum DampedUnary {
    Tanh,
    Erf,
    Erfc,
    NormalCdf,
    NormalPdf,
}

impl DampedUnary {
    #[inline(always)]
    pub(crate) fn apply<T: Real>(self, input: T, unary: impl FnOnce(f64, f64, f64) -> T) -> T {
        let x = input.val();
        let limit = match self {
            Self::Tanh => 300.,
            Self::Erf | Self::Erfc => 24.,
            Self::NormalCdf | Self::NormalPdf => GAUSSIAN_DIRECT_LIMIT,
        };
        if x.abs() > limit && x.is_finite() {
            return self.tail(input, x);
        }
        let (g, d, h) = match self {
            Self::Tanh => {
                let v = x.tanh();
                let slope = if x.abs() < 2. {
                    1. - v * v
                } else {
                    x.cosh().recip().powi(2)
                };
                (v, slope, -2. * v * slope)
            }
            Self::Erf | Self::Erfc => {
                let first = std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp();
                let second = -2. * (x * first);
                if matches!(self, Self::Erf) {
                    (libm::erf(x), first, second)
                } else {
                    (libm::erfc(x), -first, -second)
                }
            }
            Self::NormalCdf => {
                let p = pdf0(x);
                (cdf0(x), p, -x * p)
            }
            Self::NormalPdf => {
                let p = pdf0(x);
                (p, -x * p, (x * x - 1.) * p)
            }
        };
        unary(g, d, h)
    }

    #[cold]
    fn tail<T: Real>(self, input: T, x: f64) -> T {
        let (v, d, h) = match self {
            Self::Tanh => {
                // In this range the denominator (1+exp(-2|x|))^2 rounds to 1.
                let d = exp_coefficient(-2. * x.abs()) * 4.;
                (x.tanh(), d, d * (-2. * x.signum()))
            }
            Self::Erf | Self::Erfc => {
                let d = exp_coefficient(-x * x) * std::f64::consts::FRAC_2_SQRT_PI;
                let h = d * x * (-2.);
                if matches!(self, Self::Erf) {
                    (libm::erf(x), d, h)
                } else {
                    (libm::erfc(x), -d, -h)
                }
            }
            Self::NormalCdf | Self::NormalPdf => {
                let p = exp_coefficient(-0.5 * x * x) / std::f64::consts::TAU.sqrt();
                let dp = p * (-x);
                if matches!(self, Self::NormalCdf) {
                    (cdf0(x), p, dp)
                } else {
                    (pdf0(x), dp, -dp * x - p)
                }
            }
        };
        T::lift_jet2(
            &[input],
            v,
            &Jet2Term {
                grad: [d],
                hess: [[h]],
            },
        )
    }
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

/// Split a finite nonzero value into a signed fraction in magnitude [½, 1)
/// and a binary exponent. Zero and nonfinite values return unchanged with exponent zero.
#[doc(hidden)]
#[inline(always)]
pub fn frexp_bits(x: f64) -> (f64, i32) {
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

/// Multiply by 2ⁿ. Inline normal scale factors and let libm stage wider shifts.
#[doc(hidden)]
#[inline(always)]
pub fn scalbn_bits(x: f64, n: i32) -> f64 {
    if (-1022..=1023).contains(&n) {
        x * f64::from_bits(((1023 + n) as u64) << 52)
    } else {
        libm::scalbn(x, n)
    }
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
const DIVISION_SPAN_BITS: u64 = DIVISION_UPPER_BITS - DIVISION_LOWER_BITS;
const DIVISION_LOWER: f64 = f64::from_bits(DIVISION_LOWER_BITS);
const DIVISION_UPPER: f64 = f64::from_bits(DIVISION_UPPER_BITS);

#[inline(always)]
fn is_finite_fp(x: f64) -> bool {
    x.abs() < f64::INFINITY
}

#[inline(always)]
fn denominator_in_division_box(x: f64) -> bool {
    (x.to_bits() & 0x7fff_ffff_ffff_ffff).wrapping_sub(DIVISION_LOWER_BITS) <= DIVISION_SPAN_BITS
}

#[inline(always)]
pub(crate) fn lane_in_division_box(x: f64) -> bool {
    let abs_bits = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    (abs_bits == 0) | (abs_bits.wrapping_sub(DIVISION_LOWER_BITS) <= DIVISION_SPAN_BITS)
}

#[inline(always)]
fn simd_lanes_in_division_box<const L: usize>(v: Simd<f64, L>) -> Mask<i64, L> {
    let ax = v.abs();
    (ax.simd_eq(Simd::splat(0.0)) | ax.simd_ge(Simd::splat(DIVISION_LOWER)))
        & ax.simd_le(Simd::splat(DIVISION_UPPER))
}

macro_rules! simd_map_lanes {
    (
        $n:ident,
        $dst:expr,
        splats: [$($sp:ident = $sp_val:expr),* $(,)?],
        loads: [$($ld:ident = $ld_src:expr),+ $(,)?],
        $body:expr
    ) => {{
        let mut i = 0;
        if $n >= 8 {
            $(let $sp = Simd::<f64, 8>::splat($sp_val);)*
            while i + 8 <= $n {
                $(let $ld = Simd::<f64, 8>::from_slice(&$ld_src[i..i + 8]);)*
                let res = $body;
                res.copy_to_slice(&mut $dst[i..i + 8]);
                i += 8;
            }
        }
        if i + 4 <= $n {
            $(let $sp = Simd::<f64, 4>::splat($sp_val);)*
            $(let $ld = Simd::<f64, 4>::from_slice(&$ld_src[i..i + 4]);)*
            let res = $body;
            res.copy_to_slice(&mut $dst[i..i + 4]);
            i += 4;
        }
        if i + 2 <= $n {
            $(let $sp = Simd::<f64, 2>::splat($sp_val);)*
            $(let $ld = Simd::<f64, 2>::from_slice(&$ld_src[i..i + 2]);)*
            let res = $body;
            res.copy_to_slice(&mut $dst[i..i + 2]);
            i += 2;
        }
        if i < $n {
            $(let $sp = $sp_val;)*
            $(let $ld = $ld_src[i];)*
            $dst[i] = $body;
        }
    }};
}

macro_rules! simd_mask_reduce {
    (@reduce $init:expr, $op:tt, $method:ident, $n:ident,
        splats: [$($sp:ident = $sp_val:expr),* $(,)?],
        loads: [$($ld:ident = $ld_src:expr),+ $(,)?],
        simd: $simd_mask:expr,
        scalar: $scalar_pred:expr
    ) => {{
        let mut i = 0;
        let mut acc = $init;
        #[cfg(target_feature = "avx")]
        if $n >= 4 {
            $(let $sp = Simd::<f64, 4>::splat($sp_val);)*
            let mut m4 = Mask::splat($init);
            while i + 4 <= $n {
                $(let $ld = Simd::<f64, 4>::from_slice(&$ld_src[i..i + 4]);)*
                m4 $op $simd_mask;
                i += 4;
            }
            acc $op m4.$method();
        }
        if i + 2 <= $n {
            $(let $sp = Simd::<f64, 2>::splat($sp_val);)*
            let mut m2 = Mask::splat($init);
            while i + 2 <= $n {
                $(let $ld = Simd::<f64, 2>::from_slice(&$ld_src[i..i + 2]);)*
                m2 $op $simd_mask;
                i += 2;
            }
            acc $op m2.$method();
        }
        if i < $n {
            $(let $sp = $sp_val;)*
            $(let $ld = $ld_src[i];)*
            acc $op $scalar_pred;
        }
        acc
    }};
    (all, $($rest:tt)*) => {
        simd_mask_reduce!(@reduce true, &=, all, $($rest)*)
    };
    (any, $($rest:tt)*) => {
        simd_mask_reduce!(@reduce false, |=, any, $($rest)*)
    };
}

#[inline]
fn dual_lanes_in_division_box<const N: usize>(d: &[f64; N]) -> bool {
    simd_mask_reduce!(
        all,
        N,
        splats: [],
        loads: [vd = d],
        simd: simd_lanes_in_division_box(vd),
        scalar: lane_in_division_box(vd)
    )
}

#[inline]
fn dual_pair_lanes_in_division_box<const N: usize>(ad: &[f64; N], bd: &[f64; N]) -> bool {
    simd_mask_reduce!(
        all,
        N,
        splats: [],
        loads: [vad = ad, vbd = bd],
        simd: simd_lanes_in_division_box(vad) & simd_lanes_in_division_box(vbd),
        scalar: lane_in_division_box(vad) & lane_in_division_box(vbd)
    )
}

#[inline]
fn simd_all_finite<const N: usize>(d: &[f64; N]) -> bool {
    simd_mask_reduce!(
        all,
        N,
        splats: [inf = f64::INFINITY],
        loads: [vd = d],
        simd: vd.abs().simd_lt(inf),
        scalar: vd.abs() < inf
    )
}

#[inline]
fn simd_any_nonzero<const N: usize>(d: &[f64; N]) -> bool {
    simd_mask_reduce!(
        any,
        N,
        splats: [z = 0.0],
        loads: [vd = d],
        simd: vd.simd_ne(z),
        scalar: vd != z
    )
}

#[inline]
fn simd_add<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    simd_map_lanes!(N, out, splats: [], loads: [va = a, vb = b], va + vb);
    out
}

#[inline]
fn simd_add_assign<const N: usize>(a: &mut [f64; N], b: &[f64; N]) {
    simd_map_lanes!(N, a, splats: [], loads: [va = a, vb = b], va + vb);
}

#[inline]
fn simd_sub<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    simd_map_lanes!(N, out, splats: [], loads: [va = a, vb = b], va - vb);
    out
}

#[inline]
fn simd_sub_assign<const N: usize>(a: &mut [f64; N], b: &[f64; N]) {
    simd_map_lanes!(N, a, splats: [], loads: [va = a, vb = b], va - vb);
}

#[inline]
fn simd_neg<const N: usize>(a: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    simd_map_lanes!(N, out, splats: [], loads: [va = a], -va);
    out
}

#[inline]
fn simd_scale_finite<const N: usize>(a: &[f64; N], s: f64) -> [f64; N] {
    let mut out = [0.0; N];
    simd_map_lanes!(N, out, splats: [vs = s, z = 0.0], loads: [va = a], va * vs + z);
    out
}

#[inline]
fn simd_div_scalar_add_zero<const N: usize>(a: &[f64; N], u: f64) -> [f64; N] {
    let mut out = [0.0; N];
    simd_map_lanes!(N, out, splats: [vu = u, z = 0.0], loads: [va = a], va / vu + z);
    out
}

// A finite derivative can survive opposite overflowing products.
// Recompute only those lanes, retaining the ordinary reduction elsewhere.
#[cold]
#[inline(never)]
fn repair_products<const N: usize, const K: usize>(
    mut out: [f64; N],
    terms: impl Fn(usize) -> [[f64; 2]; K],
) -> [f64; N] {
    let unit = ScaledJetCoeff::from_f64(1.);
    for (i, d) in out.iter_mut().enumerate().filter(|(_, x)| !x.is_finite()) {
        let terms = terms(i);
        if terms.iter().flatten().all(|v| v.is_finite()) {
            let recovered = crate::sum_products(&terms.map(|p| (unit, p)));
            if recovered.is_finite() {
                *d = recovered;
            }
        }
    }
    out
}

#[inline(always)]
fn simd_bilinear_finite<const N: usize>(dx: &[f64; N], a: f64, dy: &[f64; N], b: f64) -> [f64; N] {
    let mut out = [0.0; N];
    simd_map_lanes!(
        N,
        out,
        splats: [va = a, vb = b, z = 0.0],
        loads: [vdx = dx, vdy = dy],
        (vdx * va + vb * vdy) + z
    );
    if !out.iter().all(|v| is_finite_fp(*v)) {
        // Move operands on the exceptional branch so the usual vector
        // calculation need not keep addressable copies of each operand.
        let (dx, dy) = (*dx, *dy);
        return repair_products(out, move |i| [[dx[i], a], [dy[i], b]]);
    }
    out
}

#[inline]
fn simd_div_fast<const N: usize>(
    ad: &[f64; N],
    av: f64,
    bd: &[f64; N],
    bv: f64,
    inv_b: f64,
) -> [f64; N] {
    let cutoff = bv.abs() * f64::EPSILON.sqrt();
    let cancelled = simd_mask_reduce!(
        any,
        N,
        splats: [vav = av, vbv = bv, c = cutoff],
        loads: [vad = ad, vbd = bd],
        simd: (vad * vbv - vav * vbd).abs().simd_lt(vad.abs() * c),
        scalar: (vad * vbv - vav * vbd).abs() < vad.abs() * c
    );
    let mut out = [0.0; N];
    simd_map_lanes!(
        N,
        out,
        splats: [vav = av, vbv = bv, vinv = inv_b],
        loads: [vad = ad, vbd = bd],
        ((vad * vbv - vav * vbd) * vinv) * vinv
    );
    if !cancelled {
        return out;
    }
    for i in 0..N {
        if (ad[i] * bv - av * bd[i]).abs() < ad[i].abs() * cutoff {
            out[i] = compensated_quotient_delta(av, bv, ad[i], bd[i], inv_b);
        }
    }
    out
}

// Kahan's determinant for a'b − ab'. The division box keeps both FMA
// residuals in range. Share it across first- and second-order seeds.
#[inline]
fn compensated_quotient_delta(a: f64, b: f64, da: f64, db: f64, inv: f64) -> f64 {
    let p = a * db;
    let n = da.mul_add(b, -p) + (-a).mul_add(db, p);
    (n * inv) * inv
}

#[inline]
fn simd_mul_add_lanes<const N: usize>(
    xd: &[f64; N],
    xv: f64,
    ad: &[f64; N],
    av: f64,
    bd: &[f64; N],
) -> [f64; N] {
    let mut out = [0.0; N];
    simd_map_lanes!(
        N,
        out,
        splats: [vxv = xv, vav = av, z = 0.0],
        loads: [vxd = xd, vad = ad, vbd = bd],
        ((vxd * vav + vxv * vad) + z) + vbd
    );
    out
}

#[inline]
fn simd_dual2_ln_row<const N: usize>(
    d2_row: &[f64; N],
    u: f64,
    d1_i: f64,
    d1: &[f64; N],
) -> [f64; N] {
    let mut out = [0.0; N];
    simd_map_lanes!(
        N,
        out,
        splats: [vu = u, vd1_i = d1_i, z = 0.0],
        loads: [vd2 = d2_row, vd1 = d1],
        ((vd2 / vu) - vd1_i * vd1) + z
    );
    out
}

#[inline]
fn simd_dual2_mul_row_finite<const N: usize>(
    sd2_row: &[f64; N],
    od1: &[f64; N],
    sd1: &[f64; N],
    od2_row: &[f64; N],
    [ov, sd1_i, od1_i, sv]: [f64; 4],
) -> [f64; N] {
    let mut out = [0.0; N];
    simd_map_lanes!(
        N,
        out,
        splats: [vov = ov, vsd1_i = sd1_i, vod1_i = od1_i, vsv = sv, z = 0.0],
        loads: [vsd2 = sd2_row, vod1 = od1, vsd1 = sd1, vod2 = od2_row],
        (((vsd2 * vov + vsd1_i * vod1) + vsd1 * vod1_i) + vsv * vod2) + z
    );
    if !simd_all_finite(&out) {
        return repair_products(out, |i| {
            [
                [sd2_row[i], ov],
                [sd1_i, od1[i]],
                [sd1[i], od1_i],
                [sv, od2_row[i]],
            ]
        });
    }
    out
}

#[inline]
fn dual2_lanes_in_division_box<const N: usize>(x: &Dual2<N>) -> bool {
    let mut valid = dual_lanes_in_division_box(&x.d1);
    for row in &x.d2 {
        valid &= dual_lanes_in_division_box(row);
    }
    valid
}

#[inline]
fn dual2_division_in_fast_box<const N: usize>(a: &Dual2<N>, b: &Dual2<N>) -> bool {
    denominator_in_division_box(b.val)
        & lane_in_division_box(a.val)
        & dual2_lanes_in_division_box(a)
        & dual2_lanes_in_division_box(b)
}

#[inline]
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

// A subnormal intermediate can lose most of its bits before the next
// factor brings the derivative back into the normal range.
fn intermediate_lost_precision(a: f64, b: f64) -> bool {
    a != 0. && b != 0. && !(a * b).is_normal()
}

// Rescue differences losing at least half the significand through cancellation.
#[inline]
pub(crate) fn quotient_cancelled(residual: f64, term: f64) -> bool {
    term != 0. && residual.abs() <= f64::EPSILON.sqrt() * term.abs()
}

fn scaled_quotient_gradient(q: f64, b: f64, da: f64, db: f64, numerator: ScaledJetCoeff) -> f64 {
    if numerator.is_zero() {
        0.0_f64.copysign(b)
    } else if q.is_normal() && !quotient_cancelled(da - q * db, da) {
        quotient_lane([(da, 1.), (-q, db)], b)
    } else {
        (numerator / (ScaledJetCoeff::from_f64(b) * b)).to_f64()
    }
}

// Split exp into a coefficient with an independent binary exponent before
// multiplying seeds. Extreme finite x outside this range cannot be rescued
// by even two finite binary64 lanes.
#[inline]
pub(crate) fn exp_coefficient(x: f64) -> ScaledJetCoeff {
    if !x.is_finite() || x.abs() > 4096.0 {
        return ScaledJetCoeff::from_f64(x.exp());
    }
    ScaledJetCoeff::from_log_product(1., x)
}

#[inline]
fn expm1_wide_lane(val: f64, seed: f64) -> f64 {
    if seed == 0.0 {
        return 0.0;
    }
    let coeff = exp_coefficient(val);
    let c = coeff.hi + coeff.lo;
    if !seed.is_finite() || !c.is_finite() {
        return c * seed;
    }
    if coeff.is_zero() {
        return 0.0;
    }
    let (ms, es) = frexp_bits(seed);
    let shift = (coeff.exp2 + i64::from(es)).clamp(-4096, 4096) as i32;
    scalbn_bits(c * ms, shift)
}

#[cold]
#[inline(never)]
fn dual_exp_wide<const N: usize>(val: f64, primal: f64, seeds: &[f64; N]) -> Dual<N> {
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
pub(crate) fn negative_integer_power(x: f64, q: f64) -> bool {
    x < 0. && x.is_finite() && q.fract() == 0.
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
        let fx = q * x.powf(q - 1.0);
        let fxx = q * (q - 1.0) * x.powf(q - 2.0);
        (g, fx, f64::NAN, [fxx, f64::NAN, f64::NAN])
    }
}

// Allow room for the divisions and products in both orders of the jet.
#[inline]
pub(crate) fn power_in_range(x: f64, q: f64, g: f64) -> bool {
    denominator_in_division_box(x)
        & lane_in_division_box(q)
        & denominator_in_division_box(g)
        // The shifted exponents in negative-base derivatives need exact parity.
        & ((x > 0.) | (q.abs() < 1. / f64::EPSILON))
}

#[inline]
pub(crate) fn pow_positive_base_partials(x: f64, q: f64, g: f64) -> (f64, f64, [f64; 3]) {
    let x_qm1 = g / x;
    let ln_x = x.ln();
    let fp = g * ln_x;
    let fxx = if q == 2.0 {
        2.0
    } else {
        q * (q - 1.0) * (x_qm1 / x)
    };
    (
        q * x_qm1,
        fp,
        [fxx, x_qm1 * q.mul_add(ln_x, 1.0), fp * ln_x],
    )
}

pub(crate) fn power_coefficient(x: f64, q: f64, value: f64) -> ScaledJetCoeff {
    let sx = ScaledJetCoeff::from_f64(x);
    if q == 2.0 {
        sx * sx
    } else if value.is_normal() || q == 1.0 {
        ScaledJetCoeff::from_f64(value)
    } else {
        // Keep the ordinary primal. For derivatives, three scaled squarings
        // cover even two inverse bases and two binary64 seeds.
        // The primal carries integer parity even for signed zero and
        // infinity. Subtracting one from a large exponent can lose it.
        let root = ScaledJetCoeff::from_f64(x.abs().powf(q * 0.125));
        let fourth = root * root;
        let half = fourth * fourth;
        if value.is_sign_negative() {
            -(half * half)
        } else {
            half * half
        }
    }
}

// Dual callers add zero to canonicalize signed underflows, as on the ordinary path.
#[cold]
#[inline(never)]
pub(crate) fn power_wide<T: Real>(x: T, p: T, value: f64) -> T {
    let (jet, _) = power_jet(x.val(), p.val(), value);
    T::lift_jet2(&[x, p], value, &jet)
}

pub(crate) fn power_jet(x: f64, q: f64, value: f64) -> (Jet2Term<2>, ScaledJetCoeff) {
    let g = power_coefficient(x, q, value);
    let ln_x = x.ln();
    let x_qm1 = g / x;
    let fx = x_qm1 * q;
    let fp = g * ln_x;
    let fxx = fx * (q - 1.0) / x;
    let fxp = x_qm1 * (ScaledJetCoeff::from_f64(q) * ln_x + ScaledJetCoeff::from_f64(1.0));
    (
        Jet2Term {
            grad: [fx, fp],
            hess: [[fxx, fxp], [fxp, fp * ln_x]],
        },
        x_qm1,
    )
}

#[cold]
#[inline(never)]
fn dual2_ln_u_slow<const N: usize>(input: &Dual2<N>, val: f64, u: f64) -> Dual2<N> {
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
    if (u.to_bits().wrapping_sub(DIVISION_LOWER_BITS) <= DIVISION_SPAN_BITS)
        & dual2_lanes_in_division_box(&input)
    {
        let d1 = simd_div_scalar_add_zero(&input.d1, u);
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d2[i] = simd_dual2_ln_row(&input.d2[i], u, d1[i], &d1);
        }
        Dual2 { val, d1, d2 }
    } else {
        dual2_ln_u_slow(&input, val, u)
    }
}

#[cold]
#[inline(never)]
fn dual2_exp_wide<const N: usize>(x: &Dual2<N>, primal: f64) -> Dual2<N> {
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
fn dual_division_slow<const N: usize>(a: Dual<N>, b: Dual<N>) -> Dual<N> {
    let primal = a.val / b.val;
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
        needs_scaled |= quotient_cancelled(lhs - rhs, lhs)
            || intermediate_lost_precision(a.d[i], b.val)
            || intermediate_lost_precision(a.val, b.d[i])
            || intermediate_lost_precision(lhs - rhs, inv)
            || product_lost_scale((lhs - rhs) * inv, inv);
        direct[i] = (lhs - rhs) * inv * inv;
    }
    if !needs_scaled {
        return Dual {
            val: primal,
            d: direct,
        };
    }

    let w = ScaledJetCoeff::from_f64;
    let d = core::array::from_fn(|i| {
        let n = w(a.d[i]) * b.val - w(b.d[i]) * a.val;
        scaled_quotient_gradient(primal, b.val, a.d[i], b.d[i], n)
    });
    Dual { val: primal, d }
}

#[cold]
#[inline(never)]
fn dual_scalar_division_slow<const N: usize>(a: Dual<N>, b: f64) -> Dual<N> {
    let primal = a.val / b;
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
        return a.scale_finite(primal, inv);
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
fn dual_mul_slow<const N: usize>(a: Dual<N>, b: Dual<N>) -> Dual<N> {
    let val = a.val * b.val;
    let mut d = [0.0; N];
    for i in 0..N {
        let lhs = if a.d[i] == 0.0 { 0.0 } else { a.d[i] * b.val };
        let rhs = if b.d[i] == 0.0 { 0.0 } else { a.val * b.d[i] };
        d[i] = lhs + rhs;
    }
    Dual { val, d }
}

#[cold]
#[inline(never)]
fn dual_mul_scalar_slow<const N: usize>(a: Dual<N>, o: f64) -> Dual<N> {
    let mut d = a.d;
    for x in &mut d {
        if *x != 0.0 {
            *x *= o;
        }
    }
    Dual { val: a.val * o, d }
}

#[cold]
#[inline(never)]
fn dual_exp_slow<const N: usize>(x: Dual<N>, primal: f64) -> Dual<N> {
    if !x.val.is_finite() {
        return x.scale(primal, x.val.exp());
    }
    dual_exp_wide(x.val, primal, &x.d)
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
fn dual_atan_slow<const N: usize>(x: Dual<N>, inv: f64) -> Dual<N> {
    if x.val.is_finite() && x.all_lanes_finite() {
        return Dual::lift_jet2_terms(&[x], x.val.atan(), &[atan_jet2(x.val)]);
    }
    x.scale(x.val.atan(), inv)
}

#[cold]
#[inline(never)]
fn dual_mul_add_slow<const N: usize>(x: Dual<N>, a: Dual<N>, b: Dual<N>, val: f64) -> Dual<N> {
    Dual {
        val,
        ..mul_add_lanes(x, a, b)
    }
}

#[cold]
#[inline(never)]
fn dual_pow_slow<const N: usize>(x: Dual<N>, p: Dual<N>) -> Dual<N> {
    if negative_integer_power(x.val, p.val) {
        return power_wide(x, p, x.val.powf(p.val));
    }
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
    /// Returns the value and gradient. Compare these parts when equality
    /// must include sensitivities. Scalar equality compares only the value.
    pub const fn into_parts(self) -> (f64, [f64; N]) {
        (self.val, self.d)
    }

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
    fn scale(self, v: f64, s: f64) -> Self {
        if s.is_finite() {
            Self {
                val: v,
                d: simd_scale_finite(&self.d, s),
            }
        } else if N <= 4 {
            let mut d = self.d;
            for lane in &mut d {
                *lane = if *lane == 0.0 { 0.0 } else { *lane * s };
            }
            Self { val: v, d }
        } else {
            dual_scale_nonfinite(v, s, self.d)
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
        if self.val.is_finite() && o.val.is_finite() {
            Self {
                val: self.val * o.val,
                d: simd_bilinear_finite(&self.d, o.val, &o.d, self.val),
            }
        } else if N <= 4 {
            let mut d = [0.0; N];
            for i in 0..N {
                let lhs = if self.d[i] == 0.0 {
                    0.0
                } else {
                    self.d[i] * o.val
                };
                let rhs = if o.d[i] == 0.0 {
                    0.0
                } else {
                    self.val * o.d[i]
                };
                d[i] = lhs + rhs;
            }
            Self {
                val: self.val * o.val,
                d,
            }
        } else {
            dual_mul_slow(self, o)
        }
    }
}
impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        let av = self.val;
        let bv = o.val;
        if (denominator_in_division_box(bv) & lane_in_division_box(av))
            && dual_pair_lanes_in_division_box(&self.d, &o.d)
        {
            let inv_b = 1.0 / bv;
            Self {
                val: av / bv,
                d: simd_div_fast(&self.d, av, &o.d, bv, inv_b),
            }
        } else {
            dual_division_slow(self, o)
        }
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
        if o.is_finite() {
            Self {
                val: self.val * o,
                d: simd_scale_finite(&self.d, o),
            }
        } else if N <= 4 {
            let mut d = self.d;
            for x in &mut d {
                if *x != 0.0 {
                    *x *= o;
                }
            }
            Self {
                val: self.val * o,
                d,
            }
        } else {
            dual_mul_scalar_slow(self, o)
        }
    }
}
impl<const N: usize> Div<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: f64) -> Self {
        let av = self.val;
        if (denominator_in_division_box(o) & lane_in_division_box(av))
            && dual_lanes_in_division_box(&self.d)
        {
            self.scale_finite(av / o, 1.0 / o)
        } else {
            dual_scalar_division_slow(self, o)
        }
    }
}
impl<const N: usize> Real for Dual<N> {
    fn sum_product_terms(terms: &[(ScaledJetCoeff, impl AsRef<[Self]>)]) -> Self {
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
    #[inline]
    fn same_value_and_risk(&self, other: &Self) -> bool {
        self.val == other.val && self.d == other.d
    }
    #[inline(always)]
    fn has_extreme_derivative_lanes(&self) -> bool {
        !dual_lanes_in_division_box(&self.d)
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
        if self.d.iter().skip(64).any(|&v| v != 0.0) {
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
    #[inline]
    fn sqrt(self) -> Self {
        let g = self.val.sqrt();
        if (g > 0.0) & (g <= f64::MAX) {
            Self {
                val: g,
                d: simd_scale_finite(&self.d, 0.5 / g),
            }
        } else {
            dual_sqrt_slow(self.d, g)
        }
    }
    #[inline]
    fn exp(self) -> Self {
        let g = self.val.exp();
        if (f64::MIN_POSITIVE..=f64::MAX).contains(&g) {
            Self {
                val: g,
                d: simd_scale_finite(&self.d, g),
            }
        } else {
            dual_exp_slow(self, g)
        }
    }
    #[inline]
    fn exp_m1(self) -> Self {
        let val = self.val;
        let primal = val.exp_m1();
        if val.abs() <= 500.0 && dual_lanes_in_division_box(&self.d) {
            return Self {
                val: primal,
                d: simd_scale_finite(&self.d, val.exp()),
            };
        }
        dual_exp_slow(self, primal)
    }
    #[inline]
    fn ln_1p(self) -> Self {
        let u = 1.0 + self.val;
        let val = self.val.ln_1p();
        if (f64::MIN_POSITIVE..=f64::MAX).contains(&u) {
            let inv = 1.0 / u;
            if (f64::MIN_POSITIVE..=f64::MAX).contains(&inv) {
                return Self {
                    val,
                    d: simd_scale_finite(&self.d, inv),
                };
            }
        }
        dual_ln_1p_slow(u, self.d, val)
    }
    #[inline]
    fn ln(self) -> Self {
        let u = self.val;
        let val = u.ln();
        if u > 0.0 && u.is_finite() {
            let inv = 1.0 / u;
            if (f64::MIN_POSITIVE..=f64::MAX).contains(&inv) && dual_lanes_in_division_box(&self.d)
            {
                return Self {
                    val,
                    d: simd_scale_finite(&self.d, inv),
                };
            }
        }
        dual_ln_slow(u, self.d, val)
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
    #[inline]
    fn atan(self) -> Self {
        let x_val = self.val;
        let denom = 1.0 + x_val * x_val;
        let inv = 1.0 / denom;
        if (denom <= f64::MAX) & (inv >= f64::MIN_POSITIVE) {
            Self {
                val: x_val.atan(),
                d: simd_scale_finite(&self.d, inv),
            }
        } else {
            dual_atan_slow(self, inv)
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
    #[inline]
    fn tanh(self) -> Self {
        DampedUnary::Tanh.apply(self, |v, d, _| self.unary(v, d))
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
        if negative_integer_power(self.val, p) && !power_in_range(self.val, p, g) {
            return power_wide(self, Self::from_value(p), g);
        }
        let g1 = if self.val > 0.0 && self.val.is_finite() && p.is_finite() {
            if !power_in_range(self.val, p, g) {
                return power_wide(self, Self::from_value(p), g) + Self::zero();
            }
            p * (g / self.val)
        } else if self.val == 0.0 && p > 1.0 {
            0.0
        } else {
            p * self.val.powf(p - 1.0)
        };
        self.unary(g, g1)
    }
    #[inline]
    fn pow(self, p: Self) -> Self {
        // A constant exponent can use the guarded scalar-power path.  In
        // particular this avoids evaluating ln(0) and 0.powf(-1) for the
        // common x^0/x^1/x^2 cases.
        if !p.has_nonzero_derivative_lanes() {
            return self.powf(p.val);
        }
        if self.val > 0.0 && is_finite_fp(self.val) && is_finite_fp(p.val) {
            let g = self.val.powf(p.val);
            if !power_in_range(self.val, p.val, g) {
                return power_wide(self, p, g) + Self::zero();
            }
            let (fx, fp, _) = pow_positive_base_partials(self.val, p.val, g);
            return Self {
                val: g,
                d: simd_bilinear_finite(&self.d, fx, &p.d, fp),
            };
        }
        dual_pow_slow(self, p)
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        let xv = self.val;
        let av = a.val;
        let bv = b.val;
        let val = xv.mul_add(av, bv);
        if is_finite_fp(xv * av) & is_finite_fp(val) {
            let d = simd_mul_add_lanes(&self.d, xv, &a.d, av, &b.d);
            if simd_all_finite(&d) {
                return Self { val, d };
            }
        }
        dual_mul_add_slow(self, a, b, val)
    }
    #[inline]
    fn erf(self) -> Self {
        DampedUnary::Erf.apply(self, |v, d, _| self.unary(v, d))
    }
    #[inline]
    fn erfc(self) -> Self {
        DampedUnary::Erfc.apply(self, |v, d, _| self.unary(v, d))
    }
    #[inline]
    fn norm_cdf(self) -> Self {
        DampedUnary::NormalCdf.apply(self, |v, d, _| self.unary(v, d))
    }
    #[inline]
    fn norm_pdf(self) -> Self {
        DampedUnary::NormalPdf.apply(self, |v, d, _| self.unary(v, d))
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
fn dual2_unary_slow<const N: usize>(x: &Dual2<N>, g: f64, g1: f64, g2: f64) -> Dual2<N> {
    let mut d1 = [0.0; N];
    let mut d2 = [[0.0; N]; N];
    for i in 0..N {
        d1[i] = if x.d1[i] == 0.0 {
            0.0
        } else {
            (g1 * x.d1[i]) + 0.0
        };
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
            d2[i][j] = (first + second) + 0.0;
        }
    }
    Dual2 { val: g, d1, d2 }
}

#[cold]
#[inline(never)]
fn dual2_mul_slow<const N: usize>(a: &Dual2<N>, b: &Dual2<N>) -> Dual2<N> {
    let mut d1 = [0.0; N];
    let mut d2 = [[0.0; N]; N];
    for i in 0..N {
        let lhs = if a.d1[i] == 0.0 { 0.0 } else { a.d1[i] * b.val };
        let rhs = if b.d1[i] == 0.0 { 0.0 } else { a.val * b.d1[i] };
        d1[i] = (lhs + rhs) + 0.0;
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
            d2[i][j] = (t0 + t1 + t2 + t3) + 0.0;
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
fn dual2_mul_scalar_slow<const N: usize>(a: &Dual2<N>, o: f64) -> Dual2<N> {
    let mut d1 = a.d1;
    let mut d2 = a.d2;
    for i in 0..N {
        if d1[i] != 0.0 {
            d1[i] *= o;
        }
        for x in &mut d2[i] {
            if *x != 0.0 {
                *x *= o;
            }
        }
    }
    Dual2 {
        val: a.val * o,
        d1,
        d2,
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
    #[inline]
    fn default() -> Self {
        Self {
            val: 0.0,
            d1: [0.0; N],
            d2: [[0.0; N]; N],
        }
    }
}
impl<const N: usize> Dual2<N> {
    /// Returns the value, gradient and Hessian. Compare these parts when
    /// equality must include sensitivities. Scalar equality compares only the value.
    pub const fn into_parts(self) -> (f64, [f64; N], [[f64; N]; N]) {
        (self.val, self.d1, self.d2)
    }

    /// Seed one first-order derivative lane. Out-of-range indices preserve
    /// the legacy constant result; use [`Self::try_variable`] dynamically.
    #[inline]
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
    #[inline]
    pub fn from_value(val: f64) -> Self {
        Self {
            val,
            d1: [0.0; N],
            d2: [[0.0; N]; N],
        }
    }
    #[inline]
    fn mul_finite(&self, o: &Self, val: f64) -> Self {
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
        Self { val, d1, d2 }
    }
    #[inline]
    fn scaled_lanes(self, factor: f64) -> ([f64; N], [[f64; N]; N]) {
        (
            simd_scale_finite(&self.d1, factor),
            core::array::from_fn(|i| simd_scale_finite(&self.d2[i], factor)),
        )
    }
    #[inline]
    fn unary(self, g: f64, g1: f64, g2: f64) -> Self {
        if !(is_finite_fp(g1) & is_finite_fp(g2) & simd_all_finite(&self.d1)) {
            return dual2_unary_slow(&self, g, g1, g2);
        }
        let g2_d1 = simd_scale_finite(&self.d1, g2);
        if !simd_all_finite(&g2_d1) {
            return dual2_unary_slow(&self, g, g1, g2);
        }
        let d1 = simd_scale_finite(&self.d1, g1);
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d2[i] = simd_bilinear_finite(&self.d2[i], g1, &self.d1, g2_d1[i]);
        }
        Self { val: g, d1, d2 }
    }
    #[inline]
    fn add_assign_in_place(&mut self, o: Self) {
        self.val += o.val;
        simd_add_assign(&mut self.d1, &o.d1);
        for i in 0..N {
            simd_add_assign(&mut self.d2[i], &o.d2[i]);
        }
    }
    #[inline]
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
    #[inline]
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
    #[inline]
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
            return dual2_mul_slow(&self, &o);
        }
        self.mul_finite(&o, self.val * o.val)
    }
}

// Within the division box all reciprocal products (including second
// partials) are normal or zero. Preserve the established evaluation order,
// repairing only the individual lanes that lose a large relative spread.
#[inline]
fn dual2_division_box<const N: usize>(a: &Dual2<N>, b: &Dual2<N>) -> Dual2<N> {
    let inv = 1.0 / b.val;
    let inv2 = inv * inv;
    let second = 2. * inv2 * inv;
    let u = b.d1.map(|d| d * -inv2 + 0.);
    let cutoff = f64::EPSILON.sqrt();
    let mut q = Dual2::from_value(a.val / b.val);
    for i in 0..N {
        let term = a.d1[i] * inv;
        let delta = term + a.val * u[i] + 0.;
        q.d1[i] = if delta.abs() < term.abs() * cutoff {
            compensated_quotient_delta(a.val, b.val, a.d1[i], b.d1[i], inv)
        } else {
            delta
        };
        let row = second * b.d1[i];
        for j in 0..N {
            let x = a.d2[i][j] * inv;
            let y = a.d1[i] * u[j];
            let z = a.d1[j] * u[i];
            let w = b.d2[i][j] * -inv2;
            let h = x + y + z + a.val * (w + row * b.d1[j] + 0.) + 0.;
            // The fifth term, 2 a b_i b_j / b³, can cancel only against these.
            let scale = x.abs() + y.abs() + z.abs() + (a.val * w).abs();
            q.d2[i][j] = if h.abs() < scale * cutoff {
                quotient_hessian_lane(a, b, i, j)
            } else {
                h
            };
        }
    }
    q
}

#[cold]
#[inline(never)]
fn dual2_division_slow<const N: usize>(a: &Dual2<N>, b: &Dual2<N>) -> Dual2<N> {
    let primal = a.val / b.val;
    if b.val == 0.0 || !b.val.is_finite() || !a.all_lanes_finite() || !b.all_lanes_finite() {
        let inv_b = 1.0 / b.val;
        let inv_b2 = inv_b * inv_b;
        let mut out = *a * b.unary(inv_b, -inv_b2, 2.0 * inv_b2 * inv_b);
        out.val = primal;
        return out;
    }

    let inv_b = 1.0 / b.val;
    let inv_b2 = inv_b * inv_b;
    let g2 = 2.0 * inv_b2 * inv_b;
    let reciprocal = b.unary(inv_b, -inv_b2, g2);
    let mut needs_scaled = !g2.is_normal() || !reciprocal.all_lanes_finite();
    for i in 0..N {
        needs_scaled |= intermediate_lost_precision(b.d1[i], -inv_b2)
            || intermediate_lost_precision(g2, b.d1[i]);
        for j in 0..N {
            needs_scaled |= intermediate_lost_precision(b.d2[i][j], -inv_b2)
                || quotient_cancelled(reciprocal.d2[i][j], -inv_b2 * b.d2[i][j])
                || product_lost_scale(b.d1[i], b.d1[j])
                || intermediate_lost_precision(g2 * b.d1[i], b.d1[j]);
        }
    }
    let mut legacy = *a * reciprocal;
    // Keep derivative fallback independent of rounding at the overflow boundary.
    if !needs_scaled && !legacy.val.is_finite() {
        legacy.val = quotient_lane([(a.val, 1.0)], b.val);
    }
    for i in 0..N {
        needs_scaled |= quotient_cancelled(legacy.d1[i], a.d1[i] * inv_b)
            || product_lost_scale(a.d1[i], reciprocal.val)
            || product_lost_scale(a.val, reciprocal.d1[i]);
        for j in 0..N {
            needs_scaled |= quotient_cancelled(legacy.d2[i][j], a.val * reciprocal.d2[i][j])
                || quotient_cancelled(legacy.d2[i][j], a.d2[i][j] * inv_b)
                || quotient_cancelled(legacy.d2[i][j], a.d1[i] * reciprocal.d1[j])
                || product_lost_scale(a.d2[i][j], reciprocal.val)
                || product_lost_scale(a.d1[i], reciprocal.d1[j])
                || product_lost_scale(a.d1[j], reciprocal.d1[i])
                || product_lost_scale(a.val, reciprocal.d2[i][j]);
        }
    }
    if !needs_scaled && legacy.all_lanes_finite() {
        return Dual2 {
            val: primal,
            ..legacy
        };
    }

    let w = ScaledJetCoeff::from_f64;
    let d1 = core::array::from_fn(|i| {
        let n = w(a.d1[i]) * b.val - w(b.d1[i]) * a.val;
        scaled_quotient_gradient(primal, b.val, a.d1[i], b.d1[i], n)
    });
    let d2 = core::array::from_fn(|i| core::array::from_fn(|j| quotient_hessian_lane(a, b, i, j)));
    Dual2 {
        val: primal,
        d1,
        d2,
    }
}

#[cold]
#[inline(never)]
fn quotient_hessian_lane<const N: usize>(a: &Dual2<N>, b: &Dual2<N>, i: usize, j: usize) -> f64 {
    // Contract the numerator of q_ij before dividing by b³. A rounded
    // gradient can be zero even when the mixed curvature is representable.
    let w = ScaledJetCoeff::from_f64;
    let b2 = w(b.val) * b.val;
    let inv_b3 = w(1.) / (b2 * b.val);
    let ab = w(a.val) * b.val;
    let mut n = WideVal::default();
    n.add_coeff_mul_f64(b2, a.d2[i][j]);
    n.add_coeff_mul_f64(-ab, b.d2[i][j]);
    n.add_coeff_mul_f64(w(-b.val) * a.d1[i], b.d1[j]);
    n.add_coeff_mul_f64(w(-b.val) * a.d1[j], b.d1[i]);
    n.add_coeff_mul_f64(w(a.val).scale_exp2(1) * b.d1[i], b.d1[j]);
    if n.is_zero() {
        0.0_f64.copysign(b.val)
    } else {
        n.mul_coeff(inv_b3).to_f64()
    }
}

#[cold]
#[inline(never)]
fn dual2_scalar_division_lanes_slow<const N: usize>(
    a: Dual2<N>,
    b: f64,
) -> ([f64; N], [[f64; N]; N]) {
    let inv = 1.0 / b;
    if b == 0.0 || !b.is_finite() || !a.all_lanes_finite() {
        let out = a * inv;
        return (out.d1, out.d2);
    }
    let needs_scaled = !inv.is_finite()
        || product_lost_scale(a.val, inv)
        || a.d1.iter().copied().any(|x| product_lost_scale(x, inv))
        || a.d2
            .iter()
            .flatten()
            .copied()
            .any(|x| product_lost_scale(x, inv));
    if !needs_scaled {
        return a.scaled_lanes(inv);
    }
    (
        a.d1.map(|x| quotient_lane([(x, 1.0)], b)),
        a.d2.map(|row| row.map(|x| quotient_lane([(x, 1.0)], b))),
    )
}

impl<const N: usize> Div for Dual2<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        // A shared nonzero jet divides to the constant one. Forming a
        // rounded reciprocal first leaves spurious first and second risk.
        if self.val == o.val
            && self.val != 0.
            && self.d1 == o.d1
            && self.d2 == o.d2
            && self.all_lanes_finite()
        {
            return Self::from_value(1.);
        }
        if dual2_division_in_fast_box(&self, &o) {
            return dual2_division_box(&self, &o);
        }
        dual2_division_slow(&self, &o)
    }
}
impl<const N: usize> Neg for Dual2<N> {
    type Output = Self;
    #[inline]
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
    #[inline]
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
    #[inline]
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
            let (d1, d2) = self.scaled_lanes(o);
            Self {
                val: self.val * o,
                d1,
                d2,
            }
        } else {
            dual2_mul_scalar_slow(&self, o)
        }
    }
}
impl<const N: usize> Div<f64> for Dual2<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: f64) -> Self {
        let val = self.val / o;
        let (d1, d2) = if dual2_scalar_division_in_fast_box(&self, o) {
            self.scaled_lanes(1.0 / o)
        } else {
            dual2_scalar_division_lanes_slow(self, o)
        };
        Self { val, d1, d2 }
    }
}
impl<const N: usize> Real for Dual2<N> {
    fn sum_product_terms(terms: &[(ScaledJetCoeff, impl AsRef<[Self]>)]) -> Self {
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

    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::from_value(v)
    }
    #[inline]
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
    fn has_extreme_derivative_lanes(&self) -> bool {
        !dual2_lanes_in_division_box(self)
    }
    #[inline]
    fn same_value_and_risk(&self, other: &Self) -> bool {
        self.val == other.val && self.d1 == other.d1 && self.d2 == other.d2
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
        for i in 0..N {
            if self.d1[i] != 0.0
                || self.d2[i].iter().any(|&v| v != 0.0)
                || (0..N).any(|j| self.d2[j][i] != 0.0)
            {
                if i >= 64 {
                    return u64::MAX;
                }
                mask |= 1u64 << i;
            }
        }
        mask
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
        dual2_exp_wide(&self, g)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        let g = self.val.exp();
        if self.val.abs() <= 500.0 && dual2_lanes_in_division_box(&self) {
            return self.unary(self.val.exp_m1(), g, g);
        }
        dual2_exp_wide(&self, self.val.exp_m1())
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
        DampedUnary::Tanh.apply(self, |v, d, h| self.unary(v, d, h))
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
        if negative_integer_power(self.val, p)
            && (!power_in_range(self.val, p, g) || !dual2_lanes_in_division_box(&self))
        {
            return power_wide(self, Self::from_value(p), g);
        }
        if self.val > 0.0 && self.val.is_finite() && p.is_finite() {
            if !power_in_range(self.val, p, g) || !dual2_lanes_in_division_box(&self) {
                return power_wide(self, Self::from_value(p), g) + Self::zero();
            }
            let x_qm1 = g / self.val;
            return self.unary(g, p * x_qm1, p * (p - 1.0) * x_qm1 / self.val);
        }
        let g1 = if self.val == 0.0 && p > 1.0 {
            0.0
        } else {
            p * self.val.powf(p - 1.0)
        };
        let g2 = if self.val == 0.0 && p > 2.0 {
            0.0
        } else {
            p * (p - 1.0) * self.val.powf(p - 2.0)
        };
        self.unary(g, g1, g2)
    }
    fn pow(self, p: Self) -> Self {
        if !p.has_nonzero_derivative_lanes() {
            return self.powf(p.val);
        }
        if negative_integer_power(self.val, p.val) {
            return power_wide(self, p, self.val.powf(p.val));
        }
        let (g, fx, fp, [fxx, fxp, fpp]) = if self.val <= 0.0 && self.val.is_finite() {
            pow_nonpositive_base_partials(self.val, p.val)
        } else if self.val > 0.0 && self.val.is_finite() && p.val.is_finite() {
            let g = self.val.powf(p.val);
            if !power_in_range(self.val, p.val, g)
                || !dual2_lanes_in_division_box(&self)
                || !dual2_lanes_in_division_box(&p)
            {
                return power_wide(self, p, g) + Self::zero();
            }
            let (fx, fp, h) = pow_positive_base_partials(self.val, p.val, g);
            (g, fx, fp, h)
        } else {
            return (p * self.ln()).exp();
        };
        let first = |w: f64, u: f64| if u == 0.0 { 0.0 } else { w * u };
        let second = |w: f64, u: f64, v: f64| {
            if u == 0.0 || v == 0.0 {
                0.0
            } else {
                (w * u) * v
            }
        };
        let d1 = core::array::from_fn(|i| first(fx, self.d1[i]) + first(fp, p.d1[i]) + 0.0);
        let d2 = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                first(fx, self.d2[i][j])
                    + first(fp, p.d2[i][j])
                    + second(fxx, self.d1[i], self.d1[j])
                    + second(fxp, self.d1[i], p.d1[j])
                    + second(fxp, self.d1[j], p.d1[i])
                    + second(fpp, p.d1[i], p.d1[j])
                    + 0.0
            })
        });
        Self { val: g, d1, d2 }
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
        DampedUnary::Erf.apply(self, |v, d, h| self.unary(v, d, h))
    }
    #[inline]
    fn erfc(self) -> Self {
        DampedUnary::Erfc.apply(self, |v, d, h| self.unary(v, d, h))
    }
    #[inline]
    fn norm_cdf(self) -> Self {
        DampedUnary::NormalCdf.apply(self, |v, d, h| self.unary(v, d, h))
    }
    #[inline]
    fn norm_pdf(self) -> Self {
        DampedUnary::NormalPdf.apply(self, |v, d, h| self.unary(v, d, h))
    }
    #[inline]
    fn min_val(self, o: Self) -> Self {
        if o.val.is_nan() || self.val <= o.val {
            self
        } else {
            o
        }
    }
    #[inline]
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
            f64::from_bits(0x7ff8_0000_0000_1234),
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
            let (m_exp, e_exp) = if x == 0. || !x.is_finite() {
                (x, 0)
            } else {
                libm::frexp(x)
            };
            assert_eq!(e_got, e_exp, "frexp exp mismatch for {x:e}");
            assert_eq!(
                m_got.to_bits(),
                m_exp.to_bits(),
                "frexp mantissa mismatch for {x:e}"
            );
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
                let coeff = exp_coefficient(val);
                if coeff.is_zero() && !seed.is_finite() {
                    assert!(got.is_nan(), "val={val:e}, seed={seed:e}: got={got:e}");
                    continue;
                }
                let mut wide = WideVal::default();
                wide.add_coeff_mul_f64(coeff, seed);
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
