use crate::scalar::Real;
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::cmp::Ordering;

fn erf0(x: f64) -> f64 {
    libm::erf(x)
}
fn cdf0(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}
fn pdf0(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

// Sum quotient-recurrence products in separate binary scales. In particular,
// neither 1/b nor a derivative times the primal quotient need be representable.
fn quotient_lane<const M: usize>(terms: [(f64, f64); M], b: f64) -> f64 {
    let mut single = None;
    for &(x, y) in &terms {
        if x != 0.0 && y != 0.0 {
            if single.is_some() {
                single = None;
                break;
            }
            single = Some((x, y));
        }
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
    let mut products = [(0.0, 0); M];
    for (out, (x, y)) in products.iter_mut().zip(terms) {
        if x == 0.0 || y == 0.0 {
            continue;
        }
        if !x.is_finite() || !y.is_finite() {
            return terms.iter().map(|(x, y)| x * y).sum::<f64>() / b;
        }
        let (mx, ex) = libm::frexp(x);
        let (my, ey) = libm::frexp(y);
        *out = (mx * my, ex + ey);
    }
    // Cancel large terms before adding smaller ones; renormalize after each sum.
    products.sort_by_key(|&(_, e)| core::cmp::Reverse(e));
    let (mut sum, mut exponent) = (0.0, 0);
    for (m, e) in products {
        if m == 0.0 {
            continue;
        }
        if sum == 0.0 {
            (sum, exponent) = (m, e);
        } else {
            let common = exponent.max(e);
            sum = libm::scalbn(sum, exponent - common) + libm::scalbn(m, e - common);
            let (mantissa, shift) = libm::frexp(sum);
            (sum, exponent) = (mantissa, common + shift);
        }
    }
    let (mb, eb) = libm::frexp(b);
    // scalbn uses staged powers of two, including for subnormal denominators.
    libm::scalbn(sum / mb, exponent - eb)
}

const DIVISION_LOWER_BITS: u64 = 0x37f0_0000_0000_0000;
const DIVISION_UPPER_BITS: u64 = 0x47f0_0000_0000_0000;
const ABS_BITS_MASK: u64 = 0x7fff_ffff_ffff_ffff;
const DIVISION_SPAN_BITS: u64 = DIVISION_UPPER_BITS - DIVISION_LOWER_BITS;

#[inline(always)]
fn denominator_in_division_box(x: f64) -> bool {
    let abs_bits = x.to_bits() & ABS_BITS_MASK;
    abs_bits.wrapping_sub(DIVISION_LOWER_BITS) <= DIVISION_SPAN_BITS
}

#[inline(always)]
fn lane_in_division_box(x: f64) -> bool {
    let abs_bits = x.to_bits() & ABS_BITS_MASK;
    (abs_bits == 0) | (abs_bits.wrapping_sub(DIVISION_LOWER_BITS) <= DIVISION_SPAN_BITS)
}

#[inline(always)]
fn dual_division_in_fast_box<const N: usize>(a: &Dual<N>, b: &Dual<N>) -> bool {
    if N == 4 {
        let ok = denominator_in_division_box(b.val)
            & lane_in_division_box(a.val)
            & lane_in_division_box(a.d[0])
            & lane_in_division_box(a.d[1])
            & lane_in_division_box(a.d[2])
            & lane_in_division_box(a.d[3])
            & lane_in_division_box(b.d[0])
            & lane_in_division_box(b.d[1])
            & lane_in_division_box(b.d[2])
            & lane_in_division_box(b.d[3]);
        return ok;
    }
    let mut valid = denominator_in_division_box(b.val) & lane_in_division_box(a.val);
    for i in 0..N {
        valid &= lane_in_division_box(a.d[i]);
        valid &= lane_in_division_box(b.d[i]);
    }
    valid
}

#[inline(always)]
fn dual2_division_in_fast_box<const N: usize>(a: &Dual2<N>, b: &Dual2<N>) -> bool {
    let mut valid = denominator_in_division_box(b.val) & lane_in_division_box(a.val);
    for i in 0..N {
        valid &= lane_in_division_box(a.d1[i]);
        valid &= lane_in_division_box(b.d1[i]);
        for j in 0..N {
            valid &= lane_in_division_box(a.d2[i][j]);
            valid &= lane_in_division_box(b.d2[i][j]);
        }
    }
    valid
}

#[inline(always)]
fn dual_scalar_division_in_fast_box<const N: usize>(a: &Dual<N>, b: f64) -> bool {
    let mut valid = denominator_in_division_box(b) & lane_in_division_box(a.val);
    for &lane in &a.d {
        valid &= lane_in_division_box(lane);
    }
    valid
}

#[inline(always)]
fn dual2_scalar_division_in_fast_box<const N: usize>(a: &Dual2<N>, b: f64) -> bool {
    let mut valid = denominator_in_division_box(b) & lane_in_division_box(a.val);
    for i in 0..N {
        valid &= lane_in_division_box(a.d1[i]);
        for &lane in &a.d2[i] {
            valid &= lane_in_division_box(lane);
        }
    }
    valid
}

#[inline]
fn product_lost_scale(a: f64, b: f64) -> bool {
    a != 0.0 && b != 0.0 && {
        let product = a * b;
        product == 0.0 || !product.is_finite()
    }
}

#[cold]
#[inline(never)]
fn dual_division_slow<const N: usize>(a: Dual<N>, b: Dual<N>) -> Dual<N> {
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
        return Dual {
            val: a.val * inv,
            d,
        };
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
            val: a.val * inv,
            d: direct,
        };
    }

    let val = quotient_lane([(a.val, 1.0)], b.val);
    let d = core::array::from_fn(|i| quotient_lane([(a.d[i], 1.0), (-val, b.d[i])], b.val));
    Dual { val, d }
}

#[cold]
#[inline(never)]
fn dual_scalar_division_slow<const N: usize>(a: Dual<N>, b: f64) -> Dual<N> {
    if b == 0.0 || !b.is_finite() || !a.all_lanes_finite() {
        return a * (1.0 / b);
    }
    let inv = 1.0 / b;
    let needs_scaled = !inv.is_finite()
        || product_lost_scale(a.val, inv)
        || a.d.iter().copied().any(|x| product_lost_scale(x, inv));
    if !needs_scaled {
        return a * inv;
    }
    Dual {
        val: quotient_lane([(a.val, 1.0)], b),
        d: a.d.map(|x| quotient_lane([(x, 1.0)], b)),
    }
}

#[repr(C, align(32))]
#[derive(Copy, Clone, Debug)]
pub struct Dual<const N: usize> {
    pub val: f64,
    pub d: [f64; N],
}
impl<const N: usize> Default for Dual<N> {
    fn default() -> Self {
        Self {
            val: 0.0,
            d: [0.0; N],
        }
    }
}
impl<const N: usize> PartialEq for Dual<N> {
    /// Equality of an AD scalar is equality of its primal value.  This keeps
    /// `PartialEq` consistent with `PartialOrd`: derivative lanes are
    /// metadata, not part of the mathematical scalar being compared.
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val
    }
}
impl<const N: usize> PartialOrd for Dual<N> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        self.val.partial_cmp(&o.val)
    }
}
impl<const N: usize> fmt::Display for Dual<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.val)
    }
}
impl<const N: usize> Dual<N> {
    pub fn new(val: f64, index: usize) -> Self {
        Self::variable(val, index)
    }
    pub fn seed(val: f64, index: usize) -> Self {
        Self::variable(val, index)
    }

    /// Fallible variable seeding for callers whose lane index is dynamic.
    ///
    /// The legacy [`Self::variable`] constructor remains allocation-free and
    /// preserves its compatibility behavior for out-of-range indices.
    pub fn try_variable(val: f64, index: usize) -> Option<Self> {
        (index < N).then(|| Self::variable(val, index))
    }

    /// Seed one derivative lane. An out-of-range index preserves the legacy
    /// constant result; use [`Self::try_variable`] when the index is dynamic.
    pub fn variable(val: f64, index: usize) -> Self {
        let mut d = [0.0; N];
        if index < N {
            d[index] = 1.0;
        }
        Self { val, d }
    }
    pub fn from_value(val: f64) -> Self {
        Self { val, d: [0.0; N] }
    }
    #[inline]
    fn scale(&self, v: f64, s: f64) -> Self {
        let mut d = [0.0; N];
        for (out, &x) in d.iter_mut().zip(self.d.iter()) {
            // An inactive lane must remain inactive even when the scalar
            // derivative is infinite (e.g. 0^p at p < 1).  IEEE 754's
            // 0*inf is NaN, so explicitly preserve zero lanes.
            *out = if x == 0.0 { 0.0 } else { x * s };
        }
        Self { val: v, d }
    }
    #[inline]
    fn unary(self, g: f64, g1: f64) -> Self {
        self.scale(g, g1)
    }
}
impl<const N: usize> Add for Dual<N> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        let mut d = [0.0; N];
        for i in 0..N {
            d[i] = self.d[i] + o.d[i];
        }
        Self {
            val: self.val + o.val,
            d,
        }
    }
}
impl<const N: usize> Sub for Dual<N> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        let mut d = [0.0; N];
        for i in 0..N {
            d[i] = self.d[i] - o.d[i];
        }
        Self {
            val: self.val - o.val,
            d,
        }
    }
}
impl<const N: usize> Mul for Dual<N> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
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
    }
}
impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        if dual_division_in_fast_box(&self, &o) {
            let inv_b = 1.0 / o.val;
            let d =
                core::array::from_fn(|i| (self.d[i] * o.val - self.val * o.d[i]) * inv_b * inv_b);
            return Self {
                val: self.val * inv_b,
                d,
            };
        }
        dual_division_slow(self, o)
    }
}
impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    fn neg(self) -> Self {
        let mut d = [0.0; N];
        for i in 0..N {
            d[i] = -self.d[i];
        }
        Self { val: -self.val, d }
    }
}
impl<const N: usize> Add<f64> for Dual<N> {
    type Output = Self;
    fn add(self, o: f64) -> Self {
        Self {
            val: self.val + o,
            d: self.d,
        }
    }
}
impl<const N: usize> Sub<f64> for Dual<N> {
    type Output = Self;
    fn sub(self, o: f64) -> Self {
        Self {
            val: self.val - o,
            d: self.d,
        }
    }
}
impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Self;
    fn mul(self, o: f64) -> Self {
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
    }
}
impl<const N: usize> Div<f64> for Dual<N> {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: f64) -> Self {
        if dual_scalar_division_in_fast_box(&self, o) {
            self * (1.0 / o)
        } else {
            dual_scalar_division_slow(self, o)
        }
    }
}
impl<const N: usize> AddAssign for Dual<N> {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o
    }
}
impl<const N: usize> SubAssign for Dual<N> {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o
    }
}
impl<const N: usize> MulAssign for Dual<N> {
    fn mul_assign(&mut self, o: Self) {
        *self = *self * o
    }
}
impl<const N: usize> DivAssign for Dual<N> {
    fn div_assign(&mut self, o: Self) {
        *self = *self / o
    }
}
impl<const N: usize> Real for Dual<N> {
    fn from_f64(v: f64) -> Self {
        Self::from_value(v)
    }
    fn val(self) -> f64 {
        self.val
    }
    fn all_lanes_finite(&self) -> bool {
        self.val.is_finite() && self.d.iter().all(|x| x.is_finite())
    }
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.d.iter().any(|&x| x != 0.0)
    }
    fn abs(self) -> Self {
        let s = if self.val >= 0.0 { 1.0 } else { -1.0 };
        self.unary(self.val.abs(), s)
    }
    fn sqrt(self) -> Self {
        let g = self.val.sqrt();
        if g == 0.0 {
            // The classical derivative is singular at the origin.  Returning
            // the finite subgradient keeps AD expressions well-defined for
            // non-negative quantities that can legitimately hit zero.
            self.unary(g, 0.0)
        } else {
            self.unary(g, 0.5 / g)
        }
    }
    fn exp(self) -> Self {
        let g = self.val.exp();
        self.unary(g, g)
    }
    fn ln(self) -> Self {
        self.unary(self.val.ln(), 1.0 / self.val)
    }
    fn sin(self) -> Self {
        self.unary(self.val.sin(), self.val.cos())
    }
    fn cos(self) -> Self {
        self.unary(self.val.cos(), -self.val.sin())
    }
    fn tan(self) -> Self {
        let c = self.val.cos();
        self.unary(self.val.tan(), 1.0 / (c * c))
    }
    fn atan(self) -> Self {
        self.unary(self.val.atan(), 1.0 / (1.0 + self.val * self.val))
    }
    fn sinh(self) -> Self {
        self.unary(self.val.sinh(), self.val.cosh())
    }
    fn cosh(self) -> Self {
        self.unary(self.val.cosh(), self.val.sinh())
    }
    fn tanh(self) -> Self {
        let g = self.val.tanh();
        self.unary(g, 1.0 - g * g)
    }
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
        let g = self.val.powf(p);
        let g1 = if self.val == 0.0 && p > 1.0 {
            0.0
        } else {
            p * self.val.powf(p - 1.0)
        };
        self.unary(g, g1)
    }
    fn pow(self, p: Self) -> Self {
        // A constant exponent can use the guarded scalar-power path.  In
        // particular this avoids evaluating ln(0) and 0.powf(-1) for the
        // common x^0/x^1/x^2 cases.
        if p.d.iter().all(|&x| x == 0.0) {
            return self.powf(p.val);
        }
        if self.val == 0.0 {
            return self.powf(p.val);
        }
        let g = self.val.powf(p.val);
        let ln_x = self.val.ln();
        let mut d = [0.0; N];
        for i in 0..N {
            let a = if p.d[i] == 0.0 { 0.0 } else { p.d[i] * ln_x };
            let b = if self.d[i] == 0.0 {
                0.0
            } else {
                p.val * self.d[i] / self.val
            };
            let q = a + b;
            d[i] = if q == 0.0 { 0.0 } else { g * q };
        }
        Self { val: g, d }
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
    fn erf(self) -> Self {
        self.unary(
            erf0(self.val),
            2.0 / std::f64::consts::PI.sqrt() * (-self.val * self.val).exp(),
        )
    }
    fn erfc(self) -> Self {
        self.unary(
            libm::erfc(self.val),
            -2.0 / std::f64::consts::PI.sqrt() * (-self.val * self.val).exp(),
        )
    }
    fn norm_cdf(self) -> Self {
        self.unary(cdf0(self.val), pdf0(self.val))
    }
    fn norm_pdf(self) -> Self {
        let p = pdf0(self.val);
        self.unary(p, -self.val * p)
    }
    fn min_val(self, o: Self) -> Self {
        if self.val <= o.val { self } else { o }
    }
    fn max_val(self, o: Self) -> Self {
        if self.val >= o.val { self } else { o }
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
    fn default() -> Self {
        Self {
            val: 0.0,
            d1: [0.0; N],
            d2: [[0.0; N]; N],
        }
    }
}
impl<const N: usize> PartialEq for Dual2<N> {
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val
    }
}
impl<const N: usize> PartialOrd for Dual2<N> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        self.val.partial_cmp(&o.val)
    }
}
impl<const N: usize> fmt::Display for Dual2<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.val)
    }
}
impl<const N: usize> Dual2<N> {
    pub fn new(val: f64, index: usize) -> Self {
        Self::variable(val, index)
    }
    pub fn seed(val: f64, index: usize) -> Self {
        Self::variable(val, index)
    }

    /// Fallible second-order variable seeding for dynamic lane indices.
    pub fn try_variable(val: f64, index: usize) -> Option<Self> {
        (index < N).then(|| Self::variable(val, index))
    }

    /// Seed one first-order derivative lane. Out-of-range indices preserve
    /// the legacy constant result; use [`Self::try_variable`] dynamically.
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
    pub fn from_value(val: f64) -> Self {
        Self {
            val,
            d1: [0.0; N],
            d2: [[0.0; N]; N],
        }
    }
    fn unary(self, g: f64, g1: f64, g2: f64) -> Self {
        let mut d1 = [0.0; N];
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d1[i] = if self.d1[i] == 0.0 {
                0.0
            } else {
                g1 * self.d1[i]
            };
            for j in 0..N {
                let first = if self.d2[i][j] == 0.0 {
                    0.0
                } else {
                    g1 * self.d2[i][j]
                };
                let second = if self.d1[i] == 0.0 || self.d1[j] == 0.0 {
                    0.0
                } else {
                    g2 * self.d1[i] * self.d1[j]
                };
                d2[i][j] = first + second;
            }
        }
        Self { val: g, d1, d2 }
    }
}
impl<const N: usize> Add for Dual2<N> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        let mut d1 = [0.0; N];
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d1[i] = self.d1[i] + o.d1[i];
            for j in 0..N {
                d2[i][j] = self.d2[i][j] + o.d2[i][j];
            }
        }
        Self {
            val: self.val + o.val,
            d1,
            d2,
        }
    }
}
impl<const N: usize> Sub for Dual2<N> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        let mut d1 = [0.0; N];
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d1[i] = self.d1[i] - o.d1[i];
            for j in 0..N {
                d2[i][j] = self.d2[i][j] - o.d2[i][j];
            }
        }
        Self {
            val: self.val - o.val,
            d1,
            d2,
        }
    }
}
impl<const N: usize> Mul for Dual2<N> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let mut d1 = [0.0; N];
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            let lhs = if self.d1[i] == 0.0 {
                0.0
            } else {
                self.d1[i] * o.val
            };
            let rhs = if o.d1[i] == 0.0 {
                0.0
            } else {
                self.val * o.d1[i]
            };
            d1[i] = lhs + rhs;
            for j in 0..N {
                let a = if self.d2[i][j] == 0.0 {
                    0.0
                } else {
                    self.d2[i][j] * o.val
                };
                let b = if self.d1[i] == 0.0 || o.d1[j] == 0.0 {
                    0.0
                } else {
                    self.d1[i] * o.d1[j]
                };
                let c = if self.d1[j] == 0.0 || o.d1[i] == 0.0 {
                    0.0
                } else {
                    self.d1[j] * o.d1[i]
                };
                let d = if o.d2[i][j] == 0.0 {
                    0.0
                } else {
                    self.val * o.d2[i][j]
                };
                d2[i][j] = a + b + c + d;
            }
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
    if b.val == 0.0 || !b.val.is_finite() || !a.all_lanes_finite() || !b.all_lanes_finite() {
        let inv_b = 1.0 / b.val;
        let inv_b2 = inv_b * inv_b;
        return a * b.unary(inv_b, -inv_b2, 2.0 * inv_b2 * inv_b);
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
    let legacy = a * reciprocal;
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
    Dual2 { val, d1, d2 }
}

#[cold]
#[inline(never)]
fn dual2_scalar_division_slow<const N: usize>(a: Dual2<N>, b: f64) -> Dual2<N> {
    if b == 0.0 || !b.is_finite() || !a.all_lanes_finite() {
        return a * (1.0 / b);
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
        val: quotient_lane([(a.val, 1.0)], b),
        d1: a.d1.map(|x| quotient_lane([(x, 1.0)], b)),
        d2: a.d2.map(|row| row.map(|x| quotient_lane([(x, 1.0)], b))),
    }
}

impl<const N: usize> Div for Dual2<N> {
    type Output = Self;
    #[inline(always)]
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
    fn neg(self) -> Self {
        let mut d1 = [0.0; N];
        let mut d2 = [[0.0; N]; N];
        for i in 0..N {
            d1[i] = -self.d1[i];
            for j in 0..N {
                d2[i][j] = -self.d2[i][j];
            }
        }
        Self {
            val: -self.val,
            d1,
            d2,
        }
    }
}
impl<const N: usize> Add<f64> for Dual2<N> {
    type Output = Self;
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
    fn mul(self, o: f64) -> Self {
        let mut d1 = self.d1;
        let mut d2 = self.d2;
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
        Self {
            val: self.val * o,
            d1,
            d2,
        }
    }
}
impl<const N: usize> Div<f64> for Dual2<N> {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: f64) -> Self {
        if dual2_scalar_division_in_fast_box(&self, o) {
            self * (1.0 / o)
        } else {
            dual2_scalar_division_slow(self, o)
        }
    }
}
impl<const N: usize> AddAssign for Dual2<N> {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o
    }
}
impl<const N: usize> SubAssign for Dual2<N> {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o
    }
}
impl<const N: usize> MulAssign for Dual2<N> {
    fn mul_assign(&mut self, o: Self) {
        *self = *self * o
    }
}
impl<const N: usize> DivAssign for Dual2<N> {
    fn div_assign(&mut self, o: Self) {
        *self = *self / o
    }
}
impl<const N: usize> Real for Dual2<N> {
    fn from_f64(v: f64) -> Self {
        Self::from_value(v)
    }
    fn val(self) -> f64 {
        self.val
    }
    fn all_lanes_finite(&self) -> bool {
        self.val.is_finite()
            && self
                .d1
                .iter()
                .chain(self.d2.iter().flatten())
                .all(|x| x.is_finite())
    }
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.d1
            .iter()
            .chain(self.d2.iter().flatten())
            .any(|&x| x != 0.0)
    }
    fn abs(self) -> Self {
        self.unary(
            self.val.abs(),
            if self.val >= 0.0 { 1.0 } else { -1.0 },
            0.0,
        )
    }
    fn sqrt(self) -> Self {
        let g = self.val.sqrt();
        if g == 0.0 {
            self.unary(g, 0.0, 0.0)
        } else {
            self.unary(g, 0.5 / g, -0.25 / (g * g * g))
        }
    }
    fn exp(self) -> Self {
        let g = self.val.exp();
        self.unary(g, g, g)
    }
    fn ln(self) -> Self {
        self.unary(self.val.ln(), 1.0 / self.val, -1.0 / (self.val * self.val))
    }
    fn sin(self) -> Self {
        let s = self.val.sin();
        self.unary(s, self.val.cos(), -s)
    }
    fn cos(self) -> Self {
        let c = self.val.cos();
        self.unary(c, -self.val.sin(), -c)
    }
    fn tan(self) -> Self {
        let c = self.val.cos();
        let g = 1.0 / (c * c);
        let t = self.val.tan();
        self.unary(t, g, 2.0 * t * g)
    }
    fn atan(self) -> Self {
        let denom = 1.0 + self.val * self.val;
        self.unary(
            self.val.atan(),
            1.0 / denom,
            -2.0 * self.val / (denom * denom),
        )
    }
    fn sinh(self) -> Self {
        let s = self.val.sinh();
        self.unary(s, self.val.cosh(), s)
    }
    fn cosh(self) -> Self {
        let c = self.val.cosh();
        self.unary(c, self.val.sinh(), c)
    }
    fn tanh(self) -> Self {
        let g = self.val.tanh();
        let sech2 = 1.0 - g * g;
        self.unary(g, sech2, -2.0 * g * sech2)
    }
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
        let g = self.val.powf(p);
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
        if p.d1.iter().all(|&x| x == 0.0) && p.d2.iter().flatten().all(|&x| x == 0.0) {
            return self.powf(p.val);
        }
        if self.val == 0.0 {
            return self.powf(p.val);
        }
        (p * self.ln()).exp()
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
    fn erf(self) -> Self {
        let e = (-self.val * self.val).exp();
        self.unary(
            erf0(self.val),
            2.0 / std::f64::consts::PI.sqrt() * e,
            -4.0 * self.val / std::f64::consts::PI.sqrt() * e,
        )
    }
    fn erfc(self) -> Self {
        let e = (-self.val * self.val).exp();
        self.unary(
            libm::erfc(self.val),
            -2.0 / std::f64::consts::PI.sqrt() * e,
            4.0 * self.val / std::f64::consts::PI.sqrt() * e,
        )
    }
    fn norm_cdf(self) -> Self {
        let p = pdf0(self.val);
        self.unary(cdf0(self.val), p, -self.val * p)
    }
    fn norm_pdf(self) -> Self {
        let p = pdf0(self.val);
        self.unary(p, -self.val * p, (self.val * self.val - 1.0) * p)
    }
    fn min_val(self, o: Self) -> Self {
        if self.val <= o.val { self } else { o }
    }
    fn max_val(self, o: Self) -> Self {
        if self.val >= o.val { self } else { o }
    }
}

// Scalar-left convenience operators used in generic formulas.
impl<const N: usize> Add<Dual<N>> for f64 {
    type Output = Dual<N>;
    fn add(self, r: Dual<N>) -> Dual<N> {
        r + self
    }
}
impl<const N: usize> Sub<Dual<N>> for f64 {
    type Output = Dual<N>;
    fn sub(self, r: Dual<N>) -> Dual<N> {
        Dual::from_value(self) - r
    }
}
impl<const N: usize> Mul<Dual<N>> for f64 {
    type Output = Dual<N>;
    fn mul(self, r: Dual<N>) -> Dual<N> {
        r * self
    }
}
impl<const N: usize> Div<Dual<N>> for f64 {
    type Output = Dual<N>;
    fn div(self, r: Dual<N>) -> Dual<N> {
        Dual::from_value(self) / r
    }
}
impl<const N: usize> Add<Dual2<N>> for f64 {
    type Output = Dual2<N>;
    fn add(self, r: Dual2<N>) -> Dual2<N> {
        r + self
    }
}
impl<const N: usize> Sub<Dual2<N>> for f64 {
    type Output = Dual2<N>;
    fn sub(self, r: Dual2<N>) -> Dual2<N> {
        Dual2::from_value(self) - r
    }
}
impl<const N: usize> Mul<Dual2<N>> for f64 {
    type Output = Dual2<N>;
    fn mul(self, r: Dual2<N>) -> Dual2<N> {
        r * self
    }
}
impl<const N: usize> Div<Dual2<N>> for f64 {
    type Output = Dual2<N>;
    fn div(self, r: Dual2<N>) -> Dual2<N> {
        Dual2::from_value(self) / r
    }
}
