use crate::dual::{frexp_bits, scalbn_bits};
use core::fmt::{Debug, Display};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use core::simd::Select;
use core::simd::Simd;
use core::simd::prelude::{SimdFloat, SimdInt, SimdOrd, SimdPartialEq, SimdPartialOrd};
use std::simd::StdFloat;

/// A double-double coefficient with an independent binary exponent.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ScaledJetCoeff {
    pub hi: f64,
    pub lo: f64,
    pub exp2: i64,
}

impl ScaledJetCoeff {
    pub const ZERO: Self = Self {
        hi: 0.0,
        lo: 0.0,
        exp2: 0,
    };

    #[inline]
    pub fn is_zero(self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }

    #[inline]
    pub fn from_f64(x: f64) -> Self {
        if x == 0.0 {
            Self::ZERO
        } else if !x.is_finite() {
            Self {
                hi: x,
                ..Self::ZERO
            }
        } else {
            let (hi, exp2) = frexp_bits(x);
            Self {
                hi,
                lo: 0.0,
                exp2: i64::from(exp2),
            }
        }
    }

    /// Coefficient `factor * exp(log)` for a binary64 first/second-order
    /// jet. Range reduction happens before the final seed multiplication.
    /// Beyond |log magnitude|=1e6 even two finite seeds cannot restore a
    /// representable nonzero result; a zero multiplier denotes a zero term.
    pub fn from_log_product(factor: f64, log: f64) -> Self {
        if factor.is_nan() || log.is_nan() {
            return Self::from_f64(f64::NAN);
        }
        if factor == 0. {
            return Self::ZERO;
        }
        if !factor.is_finite() {
            return if log == f64::NEG_INFINITY {
                Self::from_f64(f64::NAN)
            } else {
                Self::from_f64(factor)
            };
        }
        let exp_log = if log.is_finite() && log.abs() <= 1e6 {
            let k = (log * std::f64::consts::LOG2_E).round();
            let rem = (-k).mul_add(0.693_147_180_369_123_8, log) - k * 1.908_214_929_270_587_7e-10;
            Self::from_f64(rem.exp()).scale_exp2(k as i64)
        } else {
            Self::from_f64(log.exp())
        };
        if exp_log.is_zero() {
            Self::ZERO
        } else if factor == 1. {
            exp_log
        } else if factor == -1. {
            -exp_log
        } else {
            Self::from_f64(factor) * exp_log
        }
    }

    /// Normalize without overflowing the leading component. Bits below the
    /// normalized `lo` subnormal range cannot fit this shared-exponent format.
    pub fn from_dd_exp2(hi: f64, lo: f64, exp2: i64) -> Self {
        if !hi.is_finite() || !lo.is_finite() {
            return Self {
                hi: hi + lo,
                ..Self::ZERO
            };
        }
        if lo == 0.0 {
            return Self::from_f64(hi).scale_exp2(exp2);
        }
        let (_, scale) = frexp_bits(if hi.abs() >= lo.abs() { hi } else { lo });
        let (s, err) = two_sum(scalbn_bits(hi, -scale), scalbn_bits(lo, -scale));
        if s == 0.0 {
            return Self::ZERO;
        }
        let (hi, shift) = frexp_bits(s);
        Self {
            hi,
            lo: scalbn_bits(err, -shift),
            exp2: exp2.saturating_add(i64::from(scale) + i64::from(shift)),
        }
    }

    #[inline]
    pub fn scale_exp2(self, delta_exp2: i64) -> Self {
        if self.is_zero() {
            Self::ZERO
        } else if !self.hi.is_finite() {
            Self { exp2: 0, ..self }
        } else {
            Self {
                exp2: self.exp2.saturating_add(delta_exp2),
                ..self
            }
        }
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        let sum = self.hi + self.lo;
        if sum == 0. {
            return 0.;
        }
        // A normal power-of-two shift preserves rounding. At MIN_POSITIVE
        // a midpoint below the boundary could already have rounded up.
        if (-1022..=1023).contains(&self.exp2) {
            let y = scalbn_bits(sum, self.exp2 as i32);
            if y.is_finite() && y.abs() > f64::MIN_POSITIVE {
                return y;
            }
        }
        self.to_f64_wide()
    }

    fn to_f64_wide(self) -> f64 {
        let mut value = WideVal::default();
        value.add_coeff(self);
        value.to_f64()
    }
}

impl Neg for ScaledJetCoeff {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
            exp2: self.exp2,
        }
    }
}

// Keep products/differences in the coefficient domain until the final
// binary64 contraction. Inputs are normalized by the constructors.
impl Add for ScaledJetCoeff {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        if !self.hi.is_finite() || !other.hi.is_finite() {
            return Self::from_f64(self.hi + other.hi);
        }
        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }
        let (a, b) = if self.exp2 >= other.exp2 {
            (self, other)
        } else {
            (other, self)
        };
        let shift = b.exp2.saturating_sub(a.exp2);
        if shift < -1074 {
            return a;
        }
        let k = scalbn_bits(1., shift as i32);
        let (h, e) = two_sum(a.hi, b.hi * k);
        let (l, f) = two_sum(a.lo, b.lo * k);
        let (h, e) = two_sum(h, e + l);
        Self::from_dd_exp2(h, e + f, a.exp2)
    }
}
impl Sub for ScaledJetCoeff {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + -other
    }
}
impl Mul for ScaledJetCoeff {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        if !self.hi.is_finite() || !b.hi.is_finite() {
            return Self::from_f64(self.hi * b.hi);
        }
        if self.is_zero() || b.is_zero() {
            return Self::ZERO;
        }
        let (h, e) = two_prod(self.hi, b.hi);
        let (cross, low) = two_sum(self.hi * b.lo, self.lo * b.hi);
        Self::from_dd_exp2(
            h,
            (e + cross) + (low + self.lo * b.lo),
            self.exp2.saturating_add(b.exp2),
        )
    }
}
impl Mul<f64> for ScaledJetCoeff {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        self * Self::from_f64(b)
    }
}
impl Div for ScaledJetCoeff {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        if !self.hi.is_finite() || !b.hi.is_finite() || b.is_zero() {
            return Self::from_f64(self.hi / b.hi);
        }
        let q = self.hi / b.hi;
        let rem = (-q).mul_add(b.hi, self.hi) + self.lo - q * b.lo;
        Self::from_dd_exp2(q, rem / b.hi, self.exp2.saturating_sub(b.exp2))
    }
}
impl Div<f64> for ScaledJetCoeff {
    type Output = Self;
    fn div(self, d: f64) -> Self {
        self / Self::from_f64(d)
    }
}

/// An exact scaled double-double numerator divided by a positive integer denominator.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RationalJetCoeff {
    pub num: ScaledJetCoeff,
    pub denom: u64,
}

impl RationalJetCoeff {
    pub const ZERO: Self = Self {
        num: ScaledJetCoeff::ZERO,
        denom: 1,
    };

    pub fn new(num: ScaledJetCoeff, denom: u64) -> Self {
        assert!(denom != 0, "RationalJetCoeff denominator must be nonzero");
        if num.is_zero() {
            return Self::ZERO;
        }
        if !num.hi.is_finite() || !num.lo.is_finite() {
            return Self {
                num: ScaledJetCoeff {
                    hi: num.hi + num.lo,
                    ..ScaledJetCoeff::ZERO
                },
                denom: 1,
            };
        }
        let tz = denom.trailing_zeros();
        Self {
            num: num.scale_exp2(-i64::from(tz)),
            denom: denom >> tz,
        }
    }

    pub fn is_zero(self) -> bool {
        self.denom != 0 && self.num.is_zero()
    }

    #[inline]
    pub fn scale_exp2(self, delta_exp2: i64) -> Self {
        if self.denom != 0 && self.num.is_zero() {
            Self::ZERO
        } else {
            Self {
                num: self.num.scale_exp2(delta_exp2),
                denom: self.denom,
            }
        }
    }

    pub fn to_f64(self) -> f64 {
        let mut value = WideVal::default();
        value.add_rational_coeff(self);
        value.to_f64()
    }
}

impl Default for RationalJetCoeff {
    fn default() -> Self {
        Self::ZERO
    }
}

impl From<ScaledJetCoeff> for RationalJetCoeff {
    fn from(num: ScaledJetCoeff) -> Self {
        if num.is_zero() {
            Self::ZERO
        } else {
            Self { num, denom: 1 }
        }
    }
}

impl Neg for RationalJetCoeff {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            num: -self.num,
            denom: self.denom,
        }
    }
}

/// One additive contribution to a local gradient and Hessian.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Jet2Term<const M: usize> {
    pub grad: [ScaledJetCoeff; M],
    pub hess: [[ScaledJetCoeff; M]; M],
}

impl<const M: usize> Jet2Term<M> {
    pub const fn zero() -> Self {
        Self {
            grad: [ScaledJetCoeff::ZERO; M],
            hess: [[ScaledJetCoeff::ZERO; M]; M],
        }
    }
}

/// One additive rational contribution to a local gradient and Hessian.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RationalJet2Term<const M: usize> {
    pub grad: [RationalJetCoeff; M],
    pub hess: [[RationalJetCoeff; M]; M],
}

impl<const M: usize> RationalJet2Term<M> {
    pub const fn zero() -> Self {
        Self {
            grad: [RationalJetCoeff::ZERO; M],
            hess: [[RationalJetCoeff::ZERO; M]; M],
        }
    }
}

impl<const M: usize> From<Jet2Term<M>> for RationalJet2Term<M> {
    fn from(term: Jet2Term<M>) -> Self {
        Self {
            grad: term.grad.map(Into::into),
            hess: term.hess.map(|row| row.map(Into::into)),
        }
    }
}

pub(crate) fn sym_rational_hess<const M: usize>(
    term: &RationalJet2Term<M>,
    a: usize,
    b: usize,
) -> WideVal {
    let mut value = WideVal::default();
    if a == b || term.hess[a][b] == term.hess[b][a] {
        value.add_rational_coeff(term.hess[a][b]);
    } else {
        value.add_rational_coeff(term.hess[a][b].scale_exp2(-1));
        value.add_rational_coeff(term.hess[b][a].scale_exp2(-1));
    }
    value
}

#[inline(always)]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bv = s - a;
    (s, (a - (s - bv)) + (b - bv))
}

#[inline(always)]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

type Limb = (f64, i64);

#[inline(always)]
fn normalized(m: f64, e: i64) -> Limb {
    let (m, shift) = frexp_bits(m);
    (m, e.saturating_add(i64::from(shift)))
}

// Both aligned mantissas are normal, so TwoSum is exact even across cancellation.
#[inline(always)]
fn wide_two_sum(a: Limb, b: Limb) -> (Limb, Limb) {
    if a.0 == 0.0 {
        return (b, (0.0, 0));
    }
    if b.0 == 0.0 {
        return (a, (0.0, 0));
    }
    let (a, b) = if a.1 >= b.1 { (a, b) } else { (b, a) };
    let distance = i128::from(a.1) - i128::from(b.1);
    // Even toward zero from |a.0| == 0.5, b is strictly below half an ULP.
    if distance > 54 {
        return (a, b);
    }
    let scale = f64::from_bits(((1023 - distance as i64) as u64) << 52);
    let (s, err) = two_sum(a.0, b.0 * scale);
    (normalized(s, a.1), normalized(err, a.1))
}

fn trim_words(words: &mut Vec<u64>) {
    while words.last() == Some(&0) {
        words.pop();
    }
}

fn cmp_words(a: &[u64], b: &[u64]) -> core::cmp::Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

// The caller has established a >= b.
fn sub_words(a: &mut Vec<u64>, b: &[u64]) {
    let mut borrow = false;
    for (i, word) in a.iter_mut().enumerate() {
        let (diff, first) = word.overflowing_sub(b.get(i).copied().unwrap_or(0));
        let (diff, second) = diff.overflowing_sub(u64::from(borrow));
        *word = diff;
        borrow = first || second;
    }
    debug_assert!(!borrow);
    trim_words(a);
}

fn shl_words(words: &[u64], shift: usize) -> Vec<u64> {
    let offset = shift / 64;
    let bits = shift % 64;
    let mut out = vec![0; words.len() + offset + usize::from(bits != 0)];
    for (i, &word) in words.iter().enumerate() {
        out[i + offset] |= word << bits;
        if bits != 0 {
            out[i + offset + 1] |= word >> (64 - bits);
        }
    }
    trim_words(&mut out);
    out
}

fn make_words_odd(words: &mut Vec<u64>) {
    let zeros = words.iter().position(|&word| word != 0).unwrap();
    words.drain(..zeros);
    let shift = words[0].trailing_zeros();
    if shift != 0 {
        for i in 0..words.len() {
            words[i] =
                (words[i] >> shift) | (words.get(i + 1).copied().unwrap_or(0) << (64 - shift));
        }
        trim_words(words);
    }
}

fn mul_words(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0; a.len() + b.len()];
    for (i, &a) in a.iter().enumerate() {
        let mut carry = 0_u128;
        for (j, &b) in b.iter().enumerate() {
            let product = u128::from(a) * u128::from(b) + u128::from(out[i + j]) + carry;
            out[i + j] = product as u64;
            carry = product >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    trim_words(&mut out);
    out
}

fn word_bits(words: &[u64]) -> usize {
    words.last().map_or(0, |top| {
        64 * (words.len() - 1) + (64 - top.leading_zeros()) as usize
    })
}

/// Positive odd denominators stay allocation-free through 128 bits.
#[derive(Clone, Debug, PartialEq, Eq)]
enum OddDenom {
    Inline(u128),
    Big(Vec<u64>),
}

impl Default for OddDenom {
    fn default() -> Self {
        Self::Inline(1)
    }
}

impl OddDenom {
    #[inline(always)]
    fn is_one(&self) -> bool {
        matches!(self, Self::Inline(1))
    }

    fn from_words(mut words: Vec<u64>) -> Self {
        trim_words(&mut words);
        debug_assert!(!words.is_empty() && words[0] & 1 == 1);
        if words.len() <= 2 {
            Self::Inline(
                u128::from(words[0]) | (u128::from(words.get(1).copied().unwrap_or(0)) << 64),
            )
        } else {
            Self::Big(words)
        }
    }

    fn words<'a>(&'a self, inline: &'a mut [u64; 2]) -> &'a [u64] {
        match self {
            Self::Inline(n) => {
                *inline = [*n as u64, (n >> 64) as u64];
                &inline[..if inline[1] == 0 { 1 } else { 2 }]
            }
            Self::Big(words) => words,
        }
    }

    fn bits(&self) -> usize {
        match self {
            Self::Inline(n) => (128 - n.leading_zeros()) as usize,
            Self::Big(words) => word_bits(words),
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        if self.is_one() {
            return rhs.clone();
        }
        if rhs.is_one() {
            return self.clone();
        }
        if let (Self::Inline(a), Self::Inline(b)) = (self, rhs)
            && let Some(product) = a.checked_mul(*b)
        {
            return Self::Inline(product);
        }
        Self::from_words(mul_words(self.words(&mut [0; 2]), rhs.words(&mut [0; 2])))
    }

    fn gcd(&self, rhs: &Self) -> Self {
        if self.is_one() || rhs.is_one() {
            return Self::default();
        }
        if let (Self::Inline(a), Self::Inline(b)) = (self, rhs) {
            let (mut a, mut b) = (*a, *b);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            return Self::Inline(a);
        }
        let mut a = self.words(&mut [0; 2]).to_vec();
        let mut b = rhs.words(&mut [0; 2]).to_vec();
        loop {
            match cmp_words(&a, &b) {
                core::cmp::Ordering::Equal => return Self::from_words(a),
                core::cmp::Ordering::Greater => {
                    sub_words(&mut a, &b);
                    make_words_odd(&mut a);
                }
                core::cmp::Ordering::Less => {
                    sub_words(&mut b, &a);
                    make_words_odd(&mut b);
                }
            }
        }
    }

    fn div_exact(&self, divisor: &Self) -> Self {
        if divisor.is_one() {
            return self.clone();
        }
        if self == divisor {
            return Self::default();
        }
        if let (Self::Inline(a), Self::Inline(b)) = (self, divisor) {
            return Self::Inline(a / b);
        }
        let mut remainder = self.words(&mut [0; 2]).to_vec();
        let mut inline = [0; 2];
        let divisor = divisor.words(&mut inline);
        let shift = word_bits(&remainder) - word_bits(divisor);
        let mut quotient = vec![0; shift / 64 + 1];
        for bit in (0..=shift).rev() {
            let shifted = shl_words(divisor, bit);
            if cmp_words(&remainder, &shifted) != core::cmp::Ordering::Less {
                sub_words(&mut remainder, &shifted);
                quotient[bit / 64] |= 1 << (bit % 64);
            }
        }
        debug_assert!(remainder.is_empty());
        Self::from_words(quotient)
    }
}

/// Exact expansion divided by an odd integer, or an IEEE special.
/// Up to eight limbs require no allocation.
/// Limbs descend with >=54-bit gaps, except a half-ULP limb may have a 53-bit
/// gap (necessarily so for exact values such as 1 + 2^-53).
#[derive(Clone, Debug, Default)]
pub(crate) struct WideVal {
    inline: [Limb; 8],
    overflow: Vec<Limb>,
    len: usize,
    special: f64,
    denom: OddDenom,
}

impl WideVal {
    pub(crate) fn raw_parts(&self) -> (&[(f64, i64)], f64) {
        (self.limbs(), self.special)
    }

    pub(crate) fn from_raw_parts(limbs: &[(f64, i64)], special: f64) -> Self {
        let mut value = Self {
            special,
            ..Self::default()
        };
        if special == 0.0 {
            value.len = limbs.len();
            if limbs.len() <= value.inline.len() {
                value.inline[..limbs.len()].copy_from_slice(limbs);
            } else {
                value.overflow.extend_from_slice(limbs);
            }
        }
        value
    }

    pub(crate) fn denom_parts(&self) -> (u128, &[u64]) {
        match &self.denom {
            OddDenom::Inline(n) => (*n, &[]),
            OddDenom::Big(words) => (1, words),
        }
    }

    pub(crate) fn from_raw_rational_parts(
        limbs: &[Limb],
        special: f64,
        denom_inline: u128,
        denom_words: Vec<u64>,
    ) -> Self {
        let mut value = Self::from_raw_parts(limbs, special);
        value.set_denom(if denom_words.is_empty() {
            debug_assert!(denom_inline & 1 == 1);
            OddDenom::Inline(denom_inline)
        } else {
            OddDenom::from_words(denom_words)
        });
        value
    }

    #[inline(always)]
    pub(crate) fn is_dyadic(&self) -> bool {
        self.denom.is_one()
    }

    // The leading discarded limb fixes the sign of the tail. Each following
    // limb is separated by at least 53 bits, so twice its binade bounds the
    // whole remainder. The retained endpoint stays an exact expansion.
    pub(crate) fn round_outward(&mut self, keep: usize, upper: bool) {
        if let Some(&(m, e)) = self.limbs().get(keep) {
            self.truncate(keep);
            if upper == m.is_sign_positive() {
                self.add_atom(1_f64.copysign(m), e + 1);
            }
        }
    }

    fn set_denom(&mut self, denom: OddDenom) {
        self.denom = if self.len == 0 || self.special != 0.0 {
            OddDenom::default()
        } else {
            denom
        };
    }

    #[inline(always)]
    fn limbs(&self) -> &[Limb] {
        if self.len <= self.inline.len() {
            &self.inline[..self.len]
        } else {
            &self.overflow
        }
    }

    #[inline(always)]
    fn limbs_mut(&mut self) -> &mut [Limb] {
        if self.len <= self.inline.len() {
            &mut self.inline[..self.len]
        } else {
            &mut self.overflow
        }
    }

    #[inline(always)]
    fn push(&mut self, limb: Limb) {
        if self.len < self.inline.len() {
            self.inline[self.len] = limb;
        } else {
            if self.len == self.inline.len() {
                self.overflow.clear();
                self.overflow.extend_from_slice(&self.inline);
            }
            self.overflow.push(limb);
        }
        self.len += 1;
    }

    #[inline(always)]
    fn truncate(&mut self, len: usize) {
        if self.len > self.inline.len() {
            if len <= self.inline.len() {
                self.inline[..len].copy_from_slice(&self.overflow[..len]);
                self.overflow.clear();
            } else {
                self.overflow.truncate(len);
            }
        }
        self.len = len;
        if len == 0 {
            self.denom = OddDenom::default();
        }
    }

    #[inline(always)]
    pub(crate) fn is_zero(&self) -> bool {
        self.len == 0 && self.special == 0.0
    }

    pub(crate) fn from_f64(x: f64) -> Self {
        let mut value = Self::default();
        value.add_f64(x);
        value
    }

    fn add_special(&mut self, x: f64) {
        self.special += x;
        self.truncate(0);
    }

    fn add_atom(&mut self, m: f64, e: i64) {
        if m == 0.0 || self.special != 0.0 {
            return;
        }
        // The expansion is already sorted. Insert the new limb and recheck
        // only pairs affected by a carry or cancellation. A half-ULP can
        // stay separate so the final rounder can use its sticky bits.
        let q = normalized(m, e);
        if self
            .limbs()
            .last()
            .is_none_or(|tail| tail.1.saturating_sub(q.1) > 54)
        {
            self.push(q);
            return;
        }
        let len = self.len;
        let mut last = self.limbs().partition_point(|&(_, exp)| exp > q.1);
        self.push(q);
        if last < len {
            self.limbs_mut()[last..].rotate_right(1);
        }
        let mut i = last.saturating_sub(1);
        while i <= last && i + 1 < self.len {
            let a = self.limbs()[i];
            let b = self.limbs()[i + 1];
            let gap = i128::from(a.1) - i128::from(b.1);
            if gap >= 54 || (gap == 53 && b.0.abs() == 0.5) {
                i += 1;
                continue;
            }
            let (s, err) = wide_two_sum(a, b);
            last = last.max(i + 1);
            self.limbs_mut()[i] = s;
            self.limbs_mut()[i + 1] = err;
            if err.0 == 0.0 {
                self.limbs_mut().copy_within(i + 2.., i + 1);
                self.truncate(self.len - 1);
                if s.0 == 0.0 {
                    self.limbs_mut().copy_within(i + 1.., i);
                    self.truncate(self.len - 1);
                }
            }
            i = i.saturating_sub(1);
        }
    }

    pub(crate) fn add_f64(&mut self, x: f64) {
        if !self.denom.is_one() {
            self.add_assign(&Self::from_f64(x));
            return;
        }
        if x.is_finite() {
            self.add_atom(x, 0);
        } else {
            self.add_special(x);
        }
    }

    pub(crate) fn add_coeff(&mut self, c: ScaledJetCoeff) {
        if !self.denom.is_one() {
            let mut value = Self::default();
            value.add_coeff(c);
            self.add_assign(&value);
            return;
        }
        if !c.hi.is_finite() || !c.lo.is_finite() {
            self.add_special(c.hi + c.lo);
        } else {
            self.add_atom(c.hi, c.exp2);
            self.add_atom(c.lo, c.exp2);
        }
    }

    pub(crate) fn add_rational_coeff(&mut self, c: RationalJetCoeff) {
        if c.denom == 1 {
            self.add_coeff(c.num);
        } else if c.denom == 0 {
            self.add_special((c.num.hi + c.num.lo) / 0.0);
        } else {
            // Struct literals need the same normalization as the constructor.
            let c = RationalJetCoeff::new(c.num, c.denom);
            let mut value = Self::default();
            value.add_coeff(c.num);
            value.set_denom(OddDenom::Inline(u128::from(c.denom)));
            self.add_assign(&value);
        }
    }

    #[inline(always)]
    fn add_product(&mut self, a: Limb, b: Limb) {
        // Normalizing *both* operands also protects subnormal coefficient lows.
        if a.0 == 0.0 || b.0 == 0.0 {
            return;
        }
        let (ma, ea) = frexp_bits(a.0);
        let (mb, eb) = frexp_bits(b.0);
        let e = (i128::from(a.1) + i128::from(b.1) + i128::from(ea) + i128::from(eb))
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let (p, err) = two_prod(ma, mb);
        self.add_atom(p, e);
        self.add_atom(err, e);
    }

    pub(crate) fn add_coeff_mul_f64(&mut self, c: ScaledJetCoeff, u: f64) {
        if !self.denom.is_one() {
            let mut product = Self::default();
            product.add_coeff_mul_f64(c, u);
            self.add_assign(&product);
            return;
        }
        if u == 0.0 || c.is_zero() {
            return;
        }
        if !u.is_finite() || !c.hi.is_finite() || !c.lo.is_finite() {
            let mut coeff = Self::default();
            coeff.add_coeff(c);
            self.add_assign(&coeff.mul_f64(u));
        } else {
            self.add_product((c.hi, c.exp2), (u, 0));
            self.add_product((c.lo, c.exp2), (u, 0));
        }
    }

    pub(crate) fn add_coeff_mul_f64_pair(&mut self, c: ScaledJetCoeff, u: f64, v: f64) {
        if u == 0.0 || v == 0.0 || c.is_zero() {
            return;
        }
        let mut product = Self::default();
        product.add_coeff_mul_f64(c, u);
        self.add_assign(&product.mul_f64(v));
    }

    pub(crate) fn add_rational_coeff_mul_f64(&mut self, c: RationalJetCoeff, u: f64) {
        if c.denom == 1 {
            self.add_coeff_mul_f64(c.num, u);
        } else if u != 0.0 && !c.is_zero() {
            let mut coeff = Self::default();
            coeff.add_rational_coeff(c);
            self.add_assign(&coeff.mul_f64(u));
        }
    }

    pub(crate) fn add_rational_coeff_mul_f64_pair(&mut self, c: RationalJetCoeff, u: f64, v: f64) {
        if c.denom == 1 {
            self.add_coeff_mul_f64_pair(c.num, u, v);
        } else if u != 0.0 && v != 0.0 && !c.is_zero() {
            let mut product = Self::default();
            product.add_rational_coeff_mul_f64(c, u);
            self.add_assign(&product.mul_f64(v));
        }
    }

    fn sign_or_special(&self) -> f64 {
        if self.special != 0.0 {
            self.special
        } else {
            self.limbs()[0].0.signum()
        }
    }

    pub(crate) fn mul_f64(&self, w: f64) -> Self {
        let dyadic = self.denom.is_one();
        if w == 0.0 || self.is_zero() {
            return Self::default();
        }
        if !w.is_finite() || self.special != 0.0 {
            return Self::from_f64(self.sign_or_special() * w);
        }
        if w == 1.0 {
            return self.clone();
        }
        let mut result = self.mul_coeff_numerator(ScaledJetCoeff::from_f64(w));
        if !dyadic && result.len != 0 {
            result.set_denom(self.denom.clone());
        }
        result
    }

    pub(crate) fn mul_wide(&self, other: &Self) -> Self {
        let dyadic = self.denom.is_one() && other.denom.is_one();
        let mut result = self.mul_numerators(other);
        if !dyadic && result.len != 0 {
            result.set_denom(self.denom.mul(&other.denom));
        }
        result
    }

    // A dense expansion can use the same integer multiplication as the
    // denominator. Retain the sparse representation for large exponent gaps.
    fn word_base(&self) -> Option<i64> {
        let p = self.limbs().last()?.1.checked_sub(53)?;
        let bits = self.limbs()[0].1.checked_sub(p)?;
        (bits <= 2 * i64::from(u64::BITS) * self.len as i64).then_some(p)
    }

    fn dense_product(&self, other: &Self) -> Option<Self> {
        let p = self.word_base()?;
        let q = other.word_base()?;
        let base = p.checked_add(q)?;
        let (x, ex) = self.limbs()[0];
        let (y, ey) = other.limbs()[0];
        // Leave room for both 32-bit halves of the high word.
        ex.checked_add(ey)?.checked_add(64)?;
        let sign = (x * y).signum();
        let words = mul_words(&self.integer_words(p).0, &other.integer_words(q).0);
        let mut result = Self::default();
        for (i, &word) in words.iter().enumerate().rev() {
            let e = base + 64 * i as i64;
            result.add_atom(sign * (word >> 32) as f64, e + 32);
            result.add_atom(sign * f64::from(word as u32), e);
        }
        Some(result)
    }

    fn mul_numerators(&self, other: &Self) -> Self {
        let mut result = Self::default();
        if self.is_zero() || other.is_zero() {
            return result;
        }
        if self.special != 0.0 || other.special != 0.0 {
            return Self::from_f64(self.sign_or_special() * other.sign_or_special());
        }
        if self.len.max(other.len) > self.inline.len()
            && self.len.min(other.len) > 1
            && let Some(product) = self.dense_product(other)
        {
            return product;
        }
        for &a in self.limbs() {
            for &b in other.limbs() {
                result.add_product(a, b);
            }
        }
        result
    }

    pub(crate) fn mul_coeff(&self, coeff: ScaledJetCoeff) -> Self {
        let dyadic = self.denom.is_one();
        let mut result = self.mul_coeff_numerator(coeff);
        if !dyadic && result.len != 0 {
            result.set_denom(self.denom.clone());
        }
        result
    }

    fn mul_coeff_numerator(&self, coeff: ScaledJetCoeff) -> Self {
        let mut value = Self::default();
        value.add_coeff(coeff);
        self.mul_numerators(&value)
    }

    pub(crate) fn mul_rational_coeff(&self, coeff: RationalJetCoeff) -> Self {
        if coeff.denom == 1 {
            return self.mul_coeff(coeff.num);
        }
        let mut value = Self::default();
        value.add_rational_coeff(coeff);
        self.mul_wide(&value)
    }

    fn mul_scaled_f64(&self, factor: f64, exp2: i64) -> Self {
        let mut result = self.mul_f64(factor);
        for (_, e) in result.limbs_mut() {
            *e = e.saturating_add(exp2);
        }
        result
    }

    fn scale_by_odd(&mut self, factor: &OddDenom) {
        if factor.is_one() {
            return;
        }
        let denom = core::mem::take(&mut self.denom);
        if let OddDenom::Inline(k) = factor
            && *k < (1_u128 << 53)
        {
            *self = self.mul_f64(*k as f64);
        } else {
            let original = core::mem::take(self);
            for (i, &word) in factor.words(&mut [0; 2]).iter().enumerate() {
                for (chunk, offset) in [(word as u32, 0), ((word >> 32) as u32, 32)] {
                    if chunk != 0 {
                        self.add_assign(&original.mul_scaled_f64(
                            f64::from(chunk),
                            (i as i64).saturating_mul(64).saturating_add(offset),
                        ));
                    }
                }
            }
        }
        self.set_denom(denom);
    }

    pub(crate) fn add_assign(&mut self, other: &Self) {
        if other.special != 0.0 {
            self.add_special(other.special);
            return;
        }
        if self.special != 0.0 || other.is_zero() {
            return;
        }
        if self.is_zero() {
            *self = other.clone();
            return;
        }
        if self.denom == other.denom {
            self.add_numerator(other);
            self.set_denom(other.denom.clone());
            return;
        }
        let gcd = self.denom.gcd(&other.denom);
        let mul_self = other.denom.div_exact(&gcd);
        let mul_other = self.denom.div_exact(&gcd);
        let denom = self.denom.mul(&mul_self);
        self.scale_by_odd(&mul_self);
        let mut other = other.clone();
        other.scale_by_odd(&mul_other);
        self.add_numerator(&other);
        self.set_denom(denom);
    }

    fn add_numerator(&mut self, other: &Self) {
        if other.special != 0.0 {
            self.add_special(other.special);
        } else {
            for &(m, e) in other.limbs() {
                self.add_atom(m, e);
            }
        }
    }

    // Compare |tail| to 2^(unit-1), including a half-ULP followed by sticky bits.
    fn tail_cmp_half(&self, unit: i64) -> core::cmp::Ordering {
        use core::cmp::Ordering;
        let tail = &self.limbs()[1..];
        let Some(&(m, e)) = tail.first() else {
            return Ordering::Less;
        };
        match e.cmp(&unit) {
            Ordering::Equal if m.abs() == 0.5 => {
                tail.get(1).map_or(Ordering::Equal, |&(next, _)| {
                    if next.is_sign_negative() == m.is_sign_negative() {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                })
            }
            Ordering::Equal => Ordering::Greater,
            order => order,
        }
    }

    pub(crate) fn to_f64(&self) -> f64 {
        if self.denom.is_one() {
            self.to_dyadic_f64()
        } else {
            self.to_rational_f64()
        }
    }

    // |N| = M * 2^p + tail. Canonical gaps make the first fractional
    // remainder dominate every later limb, so only its sign is needed.
    fn split_integer(&self, p: i64, mut add: impl FnMut(u64, usize, bool)) -> i8 {
        let negative = self.limbs()[0].0.is_sign_negative();
        for (k, &(m, e)) in self.limbs().iter().enumerate() {
            let positive = m.is_sign_negative() == negative;
            let sign = if positive { 1 } else { -1 };
            let sig = (m.abs() * 9007199254740992.0) as u64;
            let low = i128::from(e) - 53;
            if low >= i128::from(p) {
                add(sig, (low - i128::from(p)) as usize, positive);
            } else if e <= p {
                return sign;
            } else {
                let shift = (i128::from(p) - low) as u32;
                add(sig >> shift, 0, positive);
                if sig & ((1_u64 << shift) - 1) != 0 {
                    return sign;
                }
                return self.limbs().get(k + 1).map_or(0, |&(next, _)| {
                    if next.is_sign_negative() == negative {
                        1
                    } else {
                        -1
                    }
                });
            }
        }
        0
    }

    fn integer_words(&self, p: i64) -> (Vec<u64>, i8) {
        let bits = (self.limbs()[0].1 - p) as usize;
        let mut words = vec![0_u64; (bits + 1).div_ceil(64)];
        let tau = self.split_integer(p, |sig, shift, positive| {
            // A 53-bit significand spans at most two words. An arithmetic
            // shift propagates either a carry or a borrow to the next word.
            let term = i128::from(sig) << (shift % 64);
            let mut carry = if positive { term } else { -term };
            for word in &mut words[shift / 64..] {
                carry += i128::from(*word);
                *word = carry as u64;
                carry >>= 64;
                if carry == 0 {
                    break;
                }
            }
            // The leading limb dominates every prefix.
            debug_assert_eq!(carry, 0);
        });
        trim_words(&mut words);
        (words, tau)
    }

    fn to_rational_f64(&self) -> f64 {
        if self.special != 0.0 {
            return self.special;
        }
        let Some(&(m, e)) = self.limbs().first() else {
            return 0.0;
        };
        let sign = m.to_bits() & (1 << 63);
        let d_bits = self.denom.bits();
        if i128::from(e) - (d_bits - 1) as i128 <= -1075 {
            return f64::from_bits(sign);
        }
        if i128::from(e) - 2 - d_bits as i128 >= 1024 {
            return f64::from_bits(sign | f64::INFINITY.to_bits());
        }
        let p = (i128::from(e) - 57 - d_bits as i128).max(-1077) as i64;
        let (mut q, remainder, tau) = if d_bits <= 70 {
            let mut integer = 0_i128;
            let tau = self.split_integer(p, |sig, shift, positive| {
                let term = i128::from(sig) << shift;
                integer += if positive { term } else { -term };
            });
            debug_assert!(integer > 0);
            let OddDenom::Inline(d) = self.denom else {
                unreachable!();
            };
            let integer = integer as u128;
            ((integer / d) as u64, !integer.is_multiple_of(d), tau)
        } else {
            let (mut integer, tau) = self.integer_words(p);
            let mut inline = [0; 2];
            let d = self.denom.words(&mut inline);
            let mut quotient = 0_u64;
            // M / D < 2^58, even for arbitrarily large denominators.
            for bit in (0..=58).rev() {
                let shifted = shl_words(d, bit);
                if cmp_words(&integer, &shifted) != core::cmp::Ordering::Less {
                    sub_words(&mut integer, &shifted);
                    quotient |= 1 << bit;
                }
            }
            (quotient, !integer.is_empty(), tau)
        };
        let sticky = remainder || tau != 0;
        if !remainder && tau < 0 {
            q -= 1;
        }
        if q == 0 {
            return f64::from_bits(sign);
        }
        let b = p + (63 - i64::from(q.leading_zeros()));
        if b >= 1024 {
            return f64::from_bits(sign | f64::INFINITY.to_bits());
        }
        if b < -1075 {
            return f64::from_bits(sign);
        }
        let unit = (b - 52).max(-1074);
        let shift = (unit - p) as u32;
        let mut integer = q >> shift;
        let half = 1_u64 << (shift - 1);
        let rem = q & ((1_u64 << shift) - 1);
        if rem > half || (rem == half && (sticky || integer & 1 == 1)) {
            integer += 1;
        }
        let magnitude = scalbn_bits(integer as f64, unit as i32);
        f64::from_bits(sign | magnitude.to_bits())
    }

    fn to_dyadic_f64(&self) -> f64 {
        use core::cmp::Ordering;
        if self.special != 0.0 {
            return self.special;
        }
        let Some(&(m, e)) = self.limbs().first() else {
            return 0.0;
        };
        let sign = m.to_bits() & (1 << 63);
        if e < -1074 {
            return f64::from_bits(sign);
        }
        let sig = (m.abs() * ((1_u64 << 53) as f64)) as u64;
        let tail_sign = self.limbs().get(1).map_or(Ordering::Equal, |&(t, _)| {
            if t.is_sign_negative() == m.is_sign_negative() {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        });
        // Below a binade boundary the spacing halves; do not round first to the
        // larger binade (which would double-round an opposite-sign tail).
        let borrow = sig == 1 << 52 && tail_sign == Ordering::Less;
        let binade = e.saturating_sub(i64::from(borrow));
        if binade > 1024 {
            return f64::from_bits(sign | f64::INFINITY.to_bits());
        }
        let unit = (binade - 53).max(-1074);
        let shift = unit - (e - 53);
        let mut integer;
        if shift > 0 {
            integer = sig >> shift;
            let remainder = sig & ((1_u64 << shift) - 1);
            let midpoint = 1_u64 << (shift - 1);
            let order = remainder.cmp(&midpoint).then(tail_sign);
            if order == Ordering::Greater || (order == Ordering::Equal && integer & 1 != 0) {
                integer += 1;
            }
        } else {
            integer = sig << -shift;
            let order = self.tail_cmp_half(unit);
            if order == Ordering::Greater || (order == Ordering::Equal && integer & 1 != 0) {
                if tail_sign == Ordering::Less {
                    integer -= 1;
                } else {
                    integer += 1;
                }
            }
        }
        // The integer is now exactly representable and already rounded to the
        // target grid, including carry into MIN_POSITIVE or infinity.
        let magnitude = scalbn_bits(integer as f64, unit as i32);
        f64::from_bits(sign | magnitude.to_bits())
    }
}

pub trait Real:
    Copy
    + Clone
    + Default
    + Send
    + Sync
    + PartialEq
    + PartialOrd
    + Debug
    + Display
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
    /// Add term-local products, retaining inter-term cancellation. External
    /// scalar implementations may override the ordinary local-jet fallback.
    fn sum_products<const M: usize>(terms: &[(ScaledJetCoeff, [Self; M])]) -> Self {
        Self::sum_product_terms(terms)
    }

    /// The same contraction for polynomials with terms of different degrees.
    #[doc(hidden)]
    fn sum_product_terms(terms: &[(ScaledJetCoeff, impl AsRef<[Self]>)]) -> Self {
        crate::products::fallback(terms)
    }
    /// Lift a variable-dimension local second-order jet, contracting all
    /// gradient, input-curvature, and Hessian terms in a single scale-separated
    /// wide sum per output derivative lane before rounding to `f64`.
    /// External implementations retain the ordinary Taylor fallback.
    fn lift_jet2_fn(
        inputs: &[Self],
        value: f64,
        grad: impl Fn(usize) -> ScaledJetCoeff,
        hess: impl Fn(usize, usize) -> ScaledJetCoeff,
    ) -> Self {
        let delta: Vec<_> = inputs.iter().map(|&x| x - x.val()).collect();
        let mut out = Self::from_f64(value);
        for (a, &da) in delta.iter().enumerate() {
            let ga = grad(a);
            if !ga.is_zero() {
                out += da * ga.to_f64();
            }
            if Self::needs_second_order() {
                for (b, &db) in delta.iter().enumerate() {
                    let hab = hess(a, b);
                    if !hab.is_zero() {
                        out += da * db * hab.scale_exp2(-1).to_f64();
                    }
                }
            }
        }
        out
    }

    /// Lift additive local jets without rounding their coefficients before composition.
    /// External implementations retain the ordinary second-order Taylor fallback.
    fn lift_jet2_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[Jet2Term<M>],
    ) -> Self {
        let delta = inputs.map(|x| x - x.val());
        let mut out = Self::from_f64(value);
        for term in terms {
            for (a, &da) in delta.iter().enumerate() {
                if !term.grad[a].is_zero() {
                    out += da * term.grad[a].to_f64();
                }
                for (b, &db) in delta.iter().enumerate() {
                    if !term.hess[a][b].is_zero() {
                        out += da * db * (0.5 * term.hess[a][b].to_f64());
                    }
                }
            }
        }
        out
    }

    #[inline]
    fn lift_jet2<const M: usize>(inputs: &[Self; M], value: f64, term: &Jet2Term<M>) -> Self {
        Self::lift_jet2_terms(inputs, value, core::slice::from_ref(term))
    }

    /// Lift exact rational jets, symmetrizing local mixed partials before composition.
    fn lift_jet2_rational_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[RationalJet2Term<M>],
    ) -> Self {
        let delta = inputs.map(|x| x - x.val());
        let mut out = Self::from_f64(value);
        for term in terms {
            for (a, &da) in delta.iter().enumerate() {
                if !term.grad[a].is_zero() {
                    out += da * term.grad[a].to_f64();
                }
                if !term.hess[a][a].is_zero() {
                    out += da * da * term.hess[a][a].scale_exp2(-1).to_f64();
                }
                for (b, &db) in delta.iter().enumerate().skip(a + 1) {
                    let coeff = sym_rational_hess(term, a, b);
                    if !coeff.is_zero() {
                        out += da * db * coeff.to_f64();
                    }
                }
            }
        }
        out
    }

    #[inline]
    fn lift_jet2_rational<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        term: &RationalJet2Term<M>,
    ) -> Self {
        Self::lift_jet2_rational_terms(inputs, value, core::slice::from_ref(term))
    }

    /// Highest derivative order to propagate, including outer tangents.
    /// A fixed-Jacobian implicit lift recovers one order per correction.
    #[inline(always)]
    fn derivative_order() -> usize {
        1 + usize::from(Self::needs_second_order())
    }

    /// Corrections from a solved primal when Newton differentiates the
    /// entire Jacobian. Each step doubles the order of the remaining error.
    /// With a frozen Jacobian use [`Self::derivative_order`] instead.
    #[inline(always)]
    fn newton_lift_steps() -> usize {
        (usize::BITS - Self::derivative_order().leading_zeros()) as usize
    }

    /// Whether a local analytic kernel needs at least its quadratic terms.
    #[inline(always)]
    fn needs_second_order() -> bool {
        true
    }

    /// True for a tangent over another live scalar. An analytic function
    /// evaluated this way can require derivatives beyond its local quadratic jet.
    #[inline(always)]
    fn has_nested_derivatives() -> bool {
        false
    }

    fn from_f64(v: f64) -> Self;
    fn val(self) -> f64;
    /// Forward scalars override this to inspect every stored derivative lane.
    /// For reverse scalars the default checks only the stored primal.
    #[inline(always)]
    fn all_lanes_finite(&self) -> bool {
        self.val().is_finite()
    }
    /// Optional proof of a shared recorded AD node, never inferred from
    /// matching primal values. This does not replace tape lifetime checks.
    #[inline(always)]
    fn shares_recorded_node(&self, _other: &Self) -> bool {
        false
    }
    /// Compare a mirrored input without recording arithmetic on the tape.
    /// Forward scalars compare every stored lane. Active reverse scalars
    /// must refer to the same node. Validate finiteness separately.
    #[inline]
    fn same_value_and_risk(&self, other: &Self) -> bool {
        self.val() == other.val()
            && (self.shares_recorded_node(other)
                || !(self.has_nonzero_derivative_lanes() || other.has_nonzero_derivative_lanes()))
    }
    #[inline(always)]
    fn has_nonzero_derivative_lanes(&self) -> bool {
        false
    }
    /// Whether a stored forward derivative calls for scale-aware arithmetic.
    /// This hint excludes the primal. Reverse scalars store no forward seeds.
    /// Use [`Self::all_lanes_finite`] for input validation.
    #[inline(always)]
    fn has_extreme_derivative_lanes(&self) -> bool {
        false
    }
    /// Conservative support of the derivative lanes. Return all bits when
    /// an active direction cannot be represented, including beyond lane 63.
    #[inline(always)]
    fn nonzero_derivative_lane_mask(&self) -> u64 {
        if self.has_nonzero_derivative_lanes() {
            u64::MAX
        } else {
            0
        }
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.val()
    }
    #[inline(always)]
    fn zero() -> Self {
        Self::from_f64(0.0)
    }
    #[inline(always)]
    fn one() -> Self {
        Self::from_f64(1.0)
    }
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn exp_m1(self) -> Self {
        if self.val().abs() <= 1e-3 {
            // x * (1 + x/2! + ... + x^15/16!), including the zero jet.
            let mut p = Self::one();
            for k in (2..=16).rev() {
                p = Self::one() + self * p / k as f64;
            }
            self * p
        } else {
            self.exp() - Self::one()
        }
    }
    fn ln_1p(self) -> Self {
        if self.val().abs() <= 1e-3 {
            let mut p = Self::from_f64(-1.0 / 16.0);
            for k in (1..16).rev() {
                p = self * p + if k % 2 == 0 { -1.0 } else { 1.0 } / k as f64;
            }
            self * p
        } else {
            (Self::one() + self).ln()
        }
    }
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn atan(self) -> Self;
    fn sinh(self) -> Self;
    fn cosh(self) -> Self;
    fn tanh(self) -> Self;
    fn powf(self, p: f64) -> Self;
    fn pow(self, p: Self) -> Self;
    /// Evaluate the primal as a fused multiply-add, retaining product and sum derivatives.
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn erf(self) -> Self;
    #[inline]
    fn erfc(self) -> Self {
        Self::one() - self.erf()
    }
    fn norm_cdf(self) -> Self;
    fn norm_pdf(self) -> Self;
    fn min_val(self, other: Self) -> Self;
    fn max_val(self, other: Self) -> Self;
    #[inline(always)]
    fn select_ge_zero(self, if_true: Self, if_false: Self) -> Self {
        if self.val() >= 0.0 { if_true } else { if_false }
    }
    #[inline]
    fn smooth_heaviside(self, threshold: Self, half_width: f64) -> Self {
        smooth_step::<Self, false>(self, threshold, half_width)
    }
    #[inline]
    fn smooth_heaviside_c2(self, threshold: Self, half_width: f64) -> Self {
        smooth_step::<Self, true>(self, threshold, half_width)
    }
}

#[inline]
fn smooth_step<T: Real, const C2: bool>(x: T, threshold: T, width: f64) -> T {
    let distance = x.val() - threshold.val();
    if width <= 0. {
        return if distance >= 0. { T::one() } else { T::zero() };
    }
    if distance.abs() >= width && width != f64::INFINITY {
        return if distance < 0. { T::zero() } else { T::one() };
    }
    let diff = x - threshold;
    // At the edge integrate the beta(2,2) or beta(3,3) density from the
    // nearer endpoint. Subtract before dividing to resolve the last ulp.
    if distance.abs() > width * 0.5 || width < f64::MIN_POSITIVE.sqrt() {
        let lower = distance < 0.;
        let tail = |t: T| {
            let p = if C2 {
                t * t * t * ((t * 6. - 15.) * t + 10.)
            } else {
                t * t * (T::from_f64(3.) - t * 2.)
            };
            if lower { p } else { T::one() - p }
        };
        // Apply the seed before rounding 1/width or 1/width².
        if width < f64::MIN_POSITIVE.sqrt() && !T::has_nested_derivatives() {
            let t = (width - distance.abs()) / width * 0.5;
            let z = t * (1. - t);
            let (g, h) = if C2 {
                (15. * z * z, -15. * z)
            } else {
                (3. * z, -1.5)
            };
            let grad = ScaledJetCoeff::from_f64(g) / width;
            let hess = ScaledJetCoeff::from_f64(h * (distance / width)) / width / width;
            return T::lift_jet2(
                &[diff],
                tail(T::from_f64(t)).val(),
                &Jet2Term {
                    grad: [grad],
                    hess: [[hess]],
                },
            );
        }
        let edge = if lower {
            diff + width
        } else {
            T::from_f64(width) - diff
        };
        return tail(edge / width * 0.5);
    }
    let u = diff / width;
    let u3 = u * u * u;
    if C2 {
        let u5 = u3 * u * u;
        T::from_f64(0.5) + u * (15. / 16.) - u3 * (5. / 8.) + u5 * (3. / 16.)
    } else {
        T::from_f64(0.5) + u * 0.75 - u3 * 0.25
    }
}

/// Packed quintic step and its slope in normalized coordinates. A reverse
/// evaluator can multiply by a seed before dividing the slope by the width.
#[doc(hidden)]
#[inline]
pub fn smooth_c2_simd(diff: F64x8, half_width: f64) -> (F64x8, F64x8) {
    let v = F64x8::splat;
    let (zero, one) = (v(0.), v(1.));
    if half_width <= 0. {
        return (diff.simd_ge(zero).select(one, zero), zero);
    }
    let w = v(half_width);
    let u = diff / w;
    let t = if half_width.is_infinite() {
        (one - u.abs()) * v(0.5)
    } else {
        let d = w - diff.abs();
        d.simd_le(zero).select(zero, d) / w * v(0.5)
    };
    let p = t * t * t * (v(10.) + t * (v(-15.) + t * v(6.)));
    let edge = diff.simd_lt(zero).select(p, one - p);
    let z = t * (one - t);
    let u3 = u * u * u;
    let mid = v(0.5) + u * v(15. / 16.) - u3 * v(5. / 8.) + u3 * u * u * v(3. / 16.);
    let at_edge = diff.abs().simd_gt(w * v(0.5))
        | core::simd::Mask::splat(half_width < f64::MIN_POSITIVE.sqrt());
    (at_edge.select(edge, mid), v(15.) * z * z)
}

/// Value and slope of `(x + hypot(x, width)) / 2` for a fixed smoothing
/// width. A nonpositive width selects the exact positive part with zero
/// slope at the kink. Nonfinite inputs return NaN.
#[inline]
pub fn smooth_positive_part<T: Real>(x: T, width: f64) -> (T, T) {
    if !x.val().is_finite() || !width.is_finite() {
        let nan = T::from_f64(f64::NAN);
        return (nan, nan);
    }
    if width <= 0. {
        return if x.val() > 0. {
            (x, T::one())
        } else {
            (T::zero(), T::zero())
        };
    }
    let scale = x.val().abs().max(width);
    let scaled = scale > 1e50 || width < 1e-50;
    if scaled
        || T::derivative_order() > 2
        || (T::needs_second_order() && x.val().abs() < 1e-6 * width)
    {
        return wide_positive_part(x, width, scale, scaled);
    }
    let (u, w) = (x / scale, width / scale);
    let radius = (u * u + w * w).sqrt();
    // Rationalize the smaller tail before computing either output.
    let denom = if x.val() >= 0. {
        radius + u
    } else {
        radius - u
    };
    let tail = T::from_f64(0.5 * width * w) / denom;
    let slope = T::from_f64(0.5 * w * w) / (radius * denom);
    if x.val() >= 0. {
        (x + tail, T::one() - slope)
    } else {
        (tail, slope)
    }
}

fn wide_positive_part<T: Real>(x: T, width: f64, scale: f64, scaled: bool) -> (T, T) {
    let wide = ScaledJetCoeff::from_f64;
    let r = (x.val() / scale).hypot(width / scale);
    let radius = wide(r) * scale;
    let tail = wide(width) * width * 0.5 / (radius + wide(x.val().abs()));
    let (value, slope) = if x.val() >= 0. {
        (wide(x.val()) + tail, wide(1.) - tail / radius)
    } else {
        (tail, tail / radius)
    };
    let relative = wide(width) / radius;
    let curvature = relative * relative * 0.5 / radius;
    let (v, g) = if scaled {
        (value.to_f64(), slope.to_f64())
    } else {
        // The extra derivative work must not move either scalar by one ulp.
        smooth_positive_part(x.val(), width)
    };
    if T::derivative_order() > 2 {
        // For f = (x + r)/2 and r² = x² + w², r² f″ + x f′ − f = 0.
        // Factor f″/r^(2n) out of higher derivatives before matching powers.
        let dx = x - x.val();
        let (u, w) = (wide(x.val()) / scale, wide(width) / scale);
        let square = u * u + w * w;
        let (mut prev, mut poly) = (wide(0.), wide(1.));
        let (mut c, mut factor) = (slope, curvature);
        let mut f = Vec::with_capacity(T::derivative_order());
        let mut df = Vec::with_capacity(T::derivative_order());
        for n in 1..=T::derivative_order() {
            let power = vec![dx; n];
            let k = n as f64;
            f.push((c, power.clone()));
            df.push((poly * factor, power));
            c = poly * factor / (k + 1.);
            factor = factor / square / scale / (k + 1.);
            let next = -poly * (2. * k + 1.) * u - prev * square * (k * k - 1.);
            (prev, poly) = (poly, next);
        }
        return (
            T::from_f64(v) + T::sum_product_terms(&f),
            T::from_f64(g) + T::sum_product_terms(&df),
        );
    }
    let third = curvature * wide(x.val()) * -3. / radius / radius;
    let lift = |v, g, h| {
        T::lift_jet2(
            &[x],
            v,
            &Jet2Term {
                grad: [g],
                hess: [[h]],
            },
        )
    };
    (lift(v, slope, curvature), lift(g, curvature, third))
}

/// Normalized log-sum-exp minimum. Zero temperature selects the first
/// minimum. At every positive temperature, ties receive equal weight.
pub fn smooth_min_slice<T: Real>(xs: &[T], temperature: f64) -> T {
    let first = *xs
        .first()
        .expect("smooth_min_slice requires a non-empty slice");
    if !temperature.is_finite() {
        return T::from_f64(f64::NAN);
    }
    let m = xs.iter().copied().skip(1).fold(first, |a, b| a.min_val(b));
    if temperature <= 0. || xs.len() == 1 {
        return m;
    }
    if T::derivative_order() > 0
        && (T::derivative_order() > 2
            || !(f64::MIN_POSITIVE.sqrt()..=f64::MAX.sqrt()).contains(&temperature)
            || xs.iter().any(|x| (x.val() - m.val()) / temperature > 700.))
        && xs.iter().any(|x| x.has_nonzero_derivative_lanes())
    {
        // Avoid forming a Hessian scaled by 1/τ² before multiplying by τ.
        // Merge each weight with the preceding group. This keeps both the
        // number of tape nodes and the local Hessian storage linear.
        let values: Vec<_> = xs.iter().map(|x| x.val()).collect();
        let value = smooth_min_slice(&values, temperature);
        let mut acc = T::from_f64(value);
        let mut mass = ScaledJetCoeff::ZERO;
        let mass_of = |x: T| {
            let gap = m.val() - x.val();
            let log_weight = if gap.is_infinite() {
                m.val() / temperature - x.val() / temperature
            } else {
                gap / temperature
            };
            if log_weight.abs() < 0.5 {
                ScaledJetCoeff::from_f64(1.) + ScaledJetCoeff::from_f64(log_weight.exp_m1())
            } else {
                ScaledJetCoeff::from_log_product(1., log_weight)
            }
        };
        let mut iter = xs.iter().copied().peekable();
        while let Some(x) = iter.next() {
            let mut weight = mass_of(x);
            if !x.has_nonzero_derivative_lanes() {
                // Combine consecutive constants before rounding the active jet.
                while let Some(next) = iter.next_if(|y| !y.has_nonzero_derivative_lanes()) {
                    weight = weight + mass_of(next);
                }
            }
            if weight.is_zero() {
                continue;
            }
            let sum = mass + weight;
            let (a, b) = (mass / sum, weight / sum);
            let h = a * b / temperature;
            if T::derivative_order() > 2 {
                // In the gap z = x − acc the new weight satisfies τ b′ = b² − b.
                // Integrate its Taylor coefficients once to recover the soft minimum.
                let (u, v) = (acc - value, x - x.val());
                let mut terms = vec![(a, vec![u]), (b, vec![v])];
                let mut coeff = vec![b, -h];
                // Opposite seeds can overflow before multiplication by the weight.
                let half_gap = v * 0.5 - u * 0.5;
                for n in 2..=T::derivative_order() {
                    terms.push((
                        coeff[n - 1].scale_exp2(n as i64) / n as f64,
                        vec![half_gap; n],
                    ));
                    let mut next = (b - a) * coeff[n - 1];
                    for j in 1..n - 1 {
                        next = next + coeff[j] * coeff[n - 1 - j];
                    }
                    coeff.push(next / temperature / n as f64);
                }
                acc = T::from_f64(value) + T::sum_product_terms(&terms);
                mass = sum;
                continue;
            }
            acc = T::lift_jet2(
                &[acc, x],
                value,
                &Jet2Term {
                    grad: [a, b],
                    hess: [[-h, h], [h, -h]],
                },
            );
            mass = sum;
        }
        return acc;
    }
    let n = xs.len() as f64;
    // At |x|/τ <= ε, the next cumulant is below roundoff in the variance
    // correction. Divide once to retain curvature even if 1/τ² underflows.
    if xs
        .iter()
        .all(|x| x.val().abs() <= f64::EPSILON * temperature)
    {
        let mean = xs.iter().copied().fold(T::zero(), |a, x| a + x) / n;
        let scaled_variance = xs.iter().fold(T::zero(), |a, &x| {
            let d = x - mean;
            a + d * (d / temperature)
        }) / n;
        return mean - scaled_variance * 0.5;
    }
    let tau = T::from_f64(temperature);
    // At high temperatures exp(z) can round to one for every observation.
    let close = xs.iter().all(|x| x.val() - m.val() <= 0.5 * temperature);
    let mean = xs
        .iter()
        .copied()
        .map(|x| {
            let z = if (x.val() - m.val()).is_infinite() {
                m / tau - x / tau
            } else {
                -(x - m) / tau
            };
            if close { z.exp_m1() } else { z.exp() }
        })
        .fold(T::zero(), |a, x| a + x)
        / n;
    let log_mean = if close { mean.ln_1p() } else { mean.ln() };
    if (temperature * log_mean.val()).is_infinite() {
        (-tau).mul_add(log_mean, m)
    } else {
        m - tau * log_mean
    }
}

/// Fallible service-boundary variant of [`smooth_min_slice`].
pub fn try_smooth_min_slice<T: Real>(xs: &[T], temperature: f64) -> Option<T> {
    crate::TapeScope::rollback_on_err(|| -> Result<T, ()> {
        if xs.is_empty()
            || !temperature.is_finite()
            || temperature < 0.0
            || xs.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(());
        }
        let out = smooth_min_slice(xs, temperature);
        out.all_lanes_finite().then_some(out).ok_or(())
    })
    .ok()
}

pub trait SimdReal: Copy + Clone + Send + Sync + Debug {
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn norm_cdf(self) -> Self;
    fn erfc(self) -> Self;
    fn norm_pdf(self) -> Self;
    fn select_ge_zero(self, t: Self, f: Self) -> Self;
}
pub type F64x4 = Simd<f64, 4>;
pub type F64x8 = Simd<f64, 8>;

impl Real for f64 {
    fn sum_product_terms(terms: &[(ScaledJetCoeff, impl AsRef<[Self]>)]) -> Self {
        crate::products::primal(terms)
    }
    #[inline(always)]
    fn derivative_order() -> usize {
        0
    }
    #[inline(always)]
    fn needs_second_order() -> bool {
        false
    }
    #[inline(always)]
    fn lift_jet2_fn(
        _inputs: &[Self],
        value: f64,
        _grad: impl Fn(usize) -> ScaledJetCoeff,
        _hess: impl Fn(usize, usize) -> ScaledJetCoeff,
    ) -> Self {
        value
    }
    #[inline(always)]
    fn lift_jet2_terms<const M: usize>(
        _inputs: &[Self; M],
        value: f64,
        _terms: &[Jet2Term<M>],
    ) -> Self {
        value
    }

    #[inline(always)]
    fn lift_jet2_rational_terms<const M: usize>(
        _inputs: &[Self; M],
        value: f64,
        _terms: &[RationalJet2Term<M>],
    ) -> Self {
        value
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn val(self) -> f64 {
        self
    }
    #[inline(always)]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    #[inline(always)]
    fn exp(self) -> Self {
        self.exp()
    }
    #[inline(always)]
    fn ln(self) -> Self {
        self.ln()
    }
    #[inline(always)]
    fn exp_m1(self) -> Self {
        self.exp_m1()
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        self.ln_1p()
    }
    #[inline(always)]
    fn sin(self) -> Self {
        self.sin()
    }
    #[inline(always)]
    fn cos(self) -> Self {
        self.cos()
    }
    #[inline(always)]
    fn tan(self) -> Self {
        self.tan()
    }
    #[inline(always)]
    fn atan(self) -> Self {
        self.atan()
    }
    #[inline(always)]
    fn sinh(self) -> Self {
        self.sinh()
    }
    #[inline(always)]
    fn cosh(self) -> Self {
        self.cosh()
    }
    #[inline(always)]
    fn tanh(self) -> Self {
        self.tanh()
    }
    #[inline(always)]
    fn powf(self, p: f64) -> Self {
        self.powf(p)
    }
    #[inline(always)]
    fn pow(self, p: Self) -> Self {
        self.powf(p)
    }
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self.mul_add(a, b)
    }
    #[inline(always)]
    fn erf(self) -> Self {
        libm::erf(self)
    }
    #[inline(always)]
    fn erfc(self) -> Self {
        libm::erfc(self)
    }
    #[inline(always)]
    fn norm_cdf(self) -> Self {
        crate::dual::cdf0(self)
    }
    #[inline(always)]
    fn norm_pdf(self) -> Self {
        crate::dual::pdf0(self)
    }
    #[inline(always)]
    fn min_val(self, o: Self) -> Self {
        self.min(o)
    }
    #[inline(always)]
    fn max_val(self, o: Self) -> Self {
        self.max(o)
    }
}

#[inline(always)]
fn simd_exp<const N: usize>(x: Simd<f64, N>) -> Simd<f64, N> {
    // Cody--Waite range reduction followed by Estrin evaluation of the degree-13
    // Taylor polynomial on [-ln(2)/2, ln(2)/2].
    // Split 2^k into normal powers so only the final scaling can under/overflow.
    // Avoid StdFloat::mul_add, which scalarizes without target-feature=+fma.
    const LOG2_E: f64 = std::f64::consts::LOG2_E;
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 3 * 2^51
    let original = x;
    let nan = original.simd_ne(original);
    let pos_inf = original.simd_eq(Simd::splat(f64::INFINITY));
    let neg_inf = original.simd_eq(Simd::splat(f64::NEG_INFINITY));
    let x = original.simd_clamp(Simd::splat(-746.0), Simd::splat(710.0));
    let u = x * Simd::splat(LOG2_E) + Simd::splat(MAGIC);
    let k = u - Simd::splat(MAGIC);
    let r = (x - k * Simd::splat(0.6931471803691238)) - k * Simd::splat(1.9082149292705877e-10);

    let r2 = r * r;
    let r4 = r2 * r2;
    let p23 = Simd::splat(0.5) + r * Simd::splat(1.0 / 6.0);
    let p45 = Simd::splat(1.0 / 24.0) + r * Simd::splat(1.0 / 120.0);
    let p67 = Simd::splat(1.0 / 720.0) + r * Simd::splat(1.0 / 5_040.0);
    let p89 = Simd::splat(1.0 / 40_320.0) + r * Simd::splat(1.0 / 362_880.0);
    let p10_11 = Simd::splat(1.0 / 3_628_800.0) + r * Simd::splat(1.0 / 39_916_800.0);
    let p12_13 = Simd::splat(1.0 / 479_001_600.0) + r * Simd::splat(1.0 / 6_227_020_800.0);
    let p47 = p45 + r2 * p67;
    let p8_11 = p89 + r2 * p10_11;
    let p = Simd::splat(1.0) + (r + r2 * (p23 + r2 * (p47 + r4 * (p8_11 + r4 * p12_13))));

    let k_i: Simd<i64, N> = k.cast();
    let k1 = k_i.simd_clamp(Simd::splat(-512), Simd::splat(512));
    let k2 = (k_i - k1).simd_clamp(Simd::splat(-512), Simd::splat(512));
    let k3 = k_i - k1 - k2;
    let pow2 =
        |k: Simd<i64, N>| Simd::<f64, N>::from_bits((k + Simd::splat(1023)).cast::<u64>() << 52);
    let scaled = ((p * pow2(k3)) * pow2(k1)) * pow2(k2);
    let finite_result = original.simd_lt(Simd::splat(-745.1332191019412)).select(
        Simd::splat(0.0),
        original
            .simd_gt(Simd::splat(f64::MAX.ln()))
            .select(Simd::splat(f64::INFINITY), scaled),
    );
    let special = pos_inf.select(
        Simd::splat(f64::INFINITY),
        neg_inf.select(Simd::splat(0.0), finite_result),
    );
    nan.select(Simd::splat(f64::NAN), special)
}

// Vectorized fdlibm rational approximation; all range selection and polynomial
// arithmetic stays in SIMD lanes (no scalar extraction or libm calls).
#[inline(always)]
fn simd_horner<const N: usize>(x: Simd<f64, N>, c: &[f64]) -> Simd<f64, N> {
    let mut y = Simd::splat(*c.last().unwrap_or(&0.0));
    for &a in c[..c.len().saturating_sub(1)].iter().rev() {
        y = y * x + Simd::splat(a);
    }
    y
}
#[rustfmt::skip]
const ERF_PP: [f64; 5] = [0.12837916709551256, -0.3250421072470015, -0.02848174957559851, -0.005770270296489442, -2.3763016656650163e-5];
#[rustfmt::skip]
const ERF_QQ: [f64; 6] = [1.0, 0.39791722395915535, 0.0650222499887673, 0.005081306281875766, 0.00013249473800432164, -3.960228278775368e-6];

/// Pure-SIMD FDLIBM rational `erfc` (`<= 2 ULP` across normal and subnormal binary64 inputs).
#[inline(always)]
pub(crate) fn simd_erfc_exact<const N: usize>(x: Simd<f64, N>) -> Simd<f64, N> {
    const ERX: f64 = 0.8450629115104675;
    #[rustfmt::skip]
    const PA: [f64; 7] = [-0.0023621185607526594, 0.41485611868374833, -0.3722078760357013, 0.31834661990116175, -0.11089469428239668, 0.035478304325618236, -0.002166375594868791];
    #[rustfmt::skip]
    const QA: [f64; 7] = [1.0, 0.10642088040084423, 0.540397917702171, 0.07182865441419627, 0.12617121980876164, 0.01363708391202905, 0.011984499846799107];
    #[rustfmt::skip]
    const RA: [f64; 8] = [-0.009864944034847148, -0.6938585727071818, -10.558626225323291, -62.375332450326006, -162.39666946257347, -184.60509290671104, -81.2874355063066, -9.814329344169145];
    #[rustfmt::skip]
    const SA: [f64; 9] = [1.0, 19.651271667439257, 137.65775414351904, 434.56587747522923, 645.3872717332679, 429.00814002756783, 108.63500554177944, 6.570249770319282, -0.0604244152148581];
    #[rustfmt::skip]
    const RB: [f64; 7] = [-0.0098649429247001, -0.799283237680523, -17.757954917754752, -160.63638485582192, -637.5664433683896, -1025.0951316110772, -483.5191916086514];
    #[rustfmt::skip]
    const SB: [f64; 8] = [1.0, 30.33806074348246, 325.7925129965739, 1536.729586084437, 3199.8582195085955, 2553.0504064331644, 474.52854120695537, -22.44095244658582];

    let zero = Simd::splat(0.0);
    let one = Simd::splat(1.0);
    let two = Simd::splat(2.0);
    let nan = x.simd_ne(x);
    let pos_inf = x.simd_eq(Simd::splat(f64::INFINITY));
    let neg_inf = x.simd_eq(Simd::splat(f64::NEG_INFINITY));
    let ax = x.abs();
    let z2 = ax * ax;

    let small = one - (x + x * simd_horner(z2, &ERF_PP) / simd_horner(z2, &ERF_QQ));
    let s = ax - one;
    let bridge = (one - Simd::splat(ERX)) - simd_horner(s, &PA) / simd_horner(s, &QA);

    let tail_ax = ax.simd_clamp(Simd::splat(1.25), Simd::splat(28.0));
    let inv = one / (tail_ax * tail_ax);
    let ratio = inv.simd_lt(Simd::splat(0.1225)).select(
        simd_horner(inv, &RB) / simd_horner(inv, &SB),
        simd_horner(inv, &RA) / simd_horner(inv, &SA),
    );
    let z = Simd::from_bits(tail_ax.to_bits() & Simd::<u64, N>::splat(0xffff_ffff_0000_0000));
    let exp_hi = simd_exp(-z * z - Simd::splat(0.5625));
    let exp_lo = simd_exp((z - tail_ax) * (z + tail_ax) + ratio);
    let tail = ax
        .simd_ge(Simd::splat(28.0))
        .select(zero, (exp_hi * exp_lo) / tail_ax);

    let outer_pos = ax.simd_lt(Simd::splat(1.25)).select(bridge, tail);
    let outer = x.simd_ge(zero).select(outer_pos, two - outer_pos);
    let finite = ax.simd_lt(Simd::splat(0.84375)).select(small, outer);
    let special = pos_inf.select(zero, neg_inf.select(two, finite));
    nan.select(Simd::splat(f64::NAN), special)
}

/// Pure-SIMD FDLIBM rational `erf` (`<= 2 ULP` across normal and subnormal binary64 inputs).
#[inline(always)]
pub(crate) fn simd_erf_exact<const N: usize>(x: Simd<f64, N>) -> Simd<f64, N> {
    let one = Simd::splat(1.0);
    let nan = x.simd_ne(x);
    let ax = x.abs();
    let z2 = ax * ax;
    let small = x + x * simd_horner(z2, &ERF_PP) / simd_horner(z2, &ERF_QQ);
    let tail_mag = one - simd_erfc_exact(ax);
    let tail = x.is_sign_negative().select(-tail_mag, tail_mag);
    let finite = ax.simd_lt(Simd::splat(0.84375)).select(small, tail);
    nan.select(Simd::splat(f64::NAN), finite)
}
macro_rules! impl_simd_real {
    ($lanes:literal) => {
        impl SimdReal for Simd<f64, $lanes> {
            #[inline(always)]
            fn exp(self) -> Self {
                simd_exp(self)
            }
            #[inline(always)]
            fn ln(self) -> Self {
                StdFloat::ln(self)
            }
            #[inline(always)]
            fn sqrt(self) -> Self {
                StdFloat::sqrt(self)
            }
            #[inline(always)]
            fn norm_cdf(self) -> Self {
                Simd::splat(0.5)
                    * simd_erfc_exact(-self * Simd::splat(std::f64::consts::FRAC_1_SQRT_2))
            }
            #[inline(always)]
            fn erfc(self) -> Self {
                simd_erfc_exact(self)
            }
            #[inline(always)]
            fn norm_pdf(self) -> Self {
                Simd::splat((2.0 * std::f64::consts::PI).sqrt().recip())
                    * simd_exp(Simd::splat(-0.5) * self * self)
            }
            #[inline(always)]
            fn select_ge_zero(self, t: Self, f: Self) -> Self {
                self.simd_ge(Simd::splat(0.0)).select(t, f)
            }
        }
    };
}
impl_simd_real!(4);
impl_simd_real!(8);

#[cfg(test)]
mod wide_tests {
    use super::*;

    #[test]
    fn wide_two_sum_matches_libm_at_alignment_boundaries() {
        let mantissas = [
            0.5,
            -0.5,
            0.5 + f64::EPSILON * 0.5,
            -(0.5 + f64::EPSILON * 0.5),
            1.0 - f64::EPSILON * 0.5,
            -(1.0 - f64::EPSILON * 0.5),
        ];
        let reference_normalized = |m, e: i64| {
            let (m, shift) = libm::frexp(m);
            (m.to_bits(), e.saturating_add(i64::from(shift)))
        };
        for distance in [0, 1, 53, 54, 55, 56, 900, 901] {
            for ma in mantissas {
                for mb in mantissas {
                    let a = (ma, 0);
                    let b = (mb, -i64::from(distance));
                    for (a, b) in [(a, b), (b, a)] {
                        let (s, err) = wide_two_sum(a, b);
                        let (hi, lo) = if a.1 >= b.1 { (a, b) } else { (b, a) };
                        let (expected_s, expected_err) =
                            two_sum(hi.0, libm::scalbn(lo.0, -distance));
                        assert_eq!(
                            [(s.0.to_bits(), s.1), (err.0.to_bits(), err.1)],
                            [
                                reference_normalized(expected_s, hi.1),
                                reference_normalized(expected_err, hi.1),
                            ],
                            "a = {a:?}, b = {b:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn raw_snapshots_preserve_all_limbs_exponents_and_special_bits() {
        let mut limbs = vec![(0.5, i64::MAX)];
        limbs.extend((0..64).map(|i| (-0.75, 32_000 - i * 1000)));
        limbs.push((0.5, i64::MIN));
        for len in [0, 1, 8, 9, limbs.len()] {
            let value = WideVal::from_raw_parts(&limbs[..len], 0.0);
            assert_eq!(value.raw_parts(), (&limbs[..len], 0.0));
            assert_eq!(value.overflow.is_empty(), len <= 8);
        }
        for special in [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0123_4567_89ab),
        ] {
            let value = WideVal::from_raw_parts(&limbs, special);
            assert!(value.raw_parts().0.is_empty());
            assert_eq!(value.raw_parts().1.to_bits(), special.to_bits());
            assert_eq!(value.len, 0);
            assert_eq!(value.overflow.capacity(), 0);
        }
    }

    fn assert_inline_canonical(value: &WideVal) {
        assert_eq!(value.overflow.capacity(), 0);
        for &(m, _) in value.limbs() {
            assert!((0.5..1.0).contains(&m.abs()));
        }
        for pair in value.limbs().windows(2) {
            let gap = pair[0].1 - pair[1].1;
            assert!(gap >= 54 || (gap == 53 && pair[1].0.abs() == 0.5));
        }
    }

    #[test]
    fn in_place_growth_preserves_spilled_limbs_and_reuses_capacity() {
        let limbs = (0..65).map(|i| (0.5, i * 1000)).collect::<Vec<_>>();
        let mut value = WideVal::default();
        for &(m, e) in &limbs {
            value.add_atom(m, e);
        }
        assert_eq!(
            value.limbs(),
            limbs.iter().rev().copied().collect::<Vec<_>>()
        );
        let capacity = value.overflow.capacity();
        for i in (8..limbs.len()).rev() {
            value.add_atom(-limbs[i].0, limbs[i].1);
        }
        assert_eq!(value.len, 8);
        assert!(value.overflow.is_empty());
        for _ in 0..16 {
            value.add_atom(limbs[8].0, limbs[8].1);
            assert_eq!(value.len, 9);
            value.add_atom(-limbs[8].0, limbs[8].1);
            assert_eq!(value.len, 8);
            assert_eq!(value.overflow.capacity(), capacity);
        }
        for &(m, e) in &limbs[..8] {
            value.add_atom(-m, e);
        }
        assert!(value.is_zero());
        assert_eq!(value.overflow.capacity(), capacity);
    }

    #[test]
    fn geometric_sum_cancels_across_spilled_limbs() {
        // (1-r) sum_{i=0}^{36} r^i = 1-r^37. Insert out of order and
        // cancel the leading one before checking the last term.
        for shift in [52, 53, 54, 128, 300] {
            let [negative, positive] = [-1.0_f64, 1.0].map(|sign| {
                let mut sum = WideVal::default();
                for i in 0..37 {
                    let k = (17 * i) % 37;
                    sum.add_atom(sign.powi(k), -i64::from(k) * shift);
                }
                let mut factor = WideVal::from_f64(1.);
                factor.add_atom(-sign, -shift);
                let mut tail = sum.mul_wide(&factor);
                tail.add_f64(-1.);
                assert_eq!(tail.limbs(), &[(-sign * 0.5, 1 - 37 * shift)]);
                sum
            });
            // S(r) S(-r) (1-r²) = 1-r^74 exercises two long factors.
            let mut factor = WideVal::from_f64(1.);
            factor.add_atom(-1., -2 * shift);
            let mut tail = positive.mul_wide(&negative).mul_wide(&factor);
            tail.add_f64(-1.);
            assert_eq!(tail.limbs(), &[(-0.5, 1 - 74 * shift)]);
        }
    }

    #[test]
    fn carries_recompress_adjacent_errors_without_allocating() {
        let atoms = [
            (0.8509325552808245, -27),
            (0.6106197852663316, -121),
            (0.8020029668723186, -42),
            (0.9064650150406962, -135),
            (-0.7220116655862562, -54),
            (-0.6978007013840319, -62),
            (-0.9684766578892108, -81),
        ];
        let mut sum = WideVal::default();
        for (m, e) in atoms {
            sum.add_atom(m, e);
            assert_inline_canonical(&sum);
        }
        for (m, e) in atoms.into_iter().rev() {
            sum.add_atom(-m, e);
            assert_inline_canonical(&sum);
        }
        assert!(sum.is_zero());
    }

    #[test]
    fn exact_products_match_integer_oracle_without_allocating() {
        let mut state = 0x1533_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..128 {
            let mut value = WideVal::default();
            let mut integer = 0_i128;
            for _ in 0..8 {
                let sig = (next() & ((1 << 52) - 1)) | (1 << 52);
                let u = next() & ((1 << 24) - 1);
                let v = next() & ((1 << 24) - 1);
                let exponent = (next() % 12) as i64;
                let sign = if next() & 1 == 0 { 1 } else { -1 };
                let c = ScaledJetCoeff {
                    hi: sign as f64 * sig as f64 * libm::scalbn(1.0, -53),
                    lo: 0.0,
                    exp2: exponent,
                };
                value.add_coeff_mul_f64_pair(c, u as f64, v as f64);
                integer += (i128::from(sig) * i128::from(u) * i128::from(v) * sign) << exponent;
                assert_inline_canonical(&value);
                assert_eq!(value.to_f64(), integer as f64 * libm::scalbn(1.0, -53));
            }
        }
    }

    fn rational(num: f64, exp2: i64, denom: u64) -> RationalJetCoeff {
        RationalJetCoeff::new(ScaledJetCoeff::from_f64(num).scale_exp2(exp2), denom)
    }

    #[test]
    fn rational_subnormal_ties_even_and_forward_seed_contractions() {
        use crate::{Dual, Dual2};
        for (numerator, bits) in [(1.0, 0), (3.0, 2), (5.0, 2), (15.0, 8)] {
            for sign in [-1.0, 1.0] {
                let expected = bits | if sign < 0.0 { 1 << 63 } else { 0 };
                // Keep the odd divisor, including when the exact quotient is dyadic.
                let coeff = rational(sign * 3.0 * numerator, -1075, 3);
                assert_eq!(coeff.to_f64().to_bits(), expected);
                assert_eq!(
                    rational(sign * numerator, -1074, 2).to_f64().to_bits(),
                    expected
                );
                let term = RationalJet2Term {
                    grad: [coeff],
                    hess: [[coeff]],
                };
                let d = Dual::<1>::lift_jet2_rational(&[Dual::variable(0.0, 0)], 7.0, &term);
                let dd = Dual2::<1>::lift_jet2_rational(&[Dual2::variable(0.0, 0)], 7.0, &term);
                assert_eq!(d.d[0].to_bits(), expected);
                assert_eq!(dd.d1[0].to_bits(), expected);
                assert_eq!(dd.d2[0][0].to_bits(), expected);
            }
        }
        let s = scalbn_bits(3.0, -538);
        for factor in [1.0, 1.5] {
            // Both products contract before the only rounding step.
            let term = RationalJet2Term {
                grad: [rational(6.0 * factor, -538, 3)],
                hess: [[rational(2.0, 0, 3)]],
            };
            let d = Dual::lift_jet2_rational(&[Dual { val: 0.0, d: [s] }], 0.0, &term);
            let dd = Dual2::lift_jet2_rational(
                &[Dual2 {
                    val: 0.0,
                    d1: [s, factor * s],
                    d2: [[0.0; 2]; 2],
                }],
                0.0,
                &term,
            );
            assert_eq!(d.d[0].to_bits(), 2);
            assert_eq!(dd.d1[0].to_bits(), 2);
            assert_eq!(dd.d2[0][1].to_bits(), 2);
        }
    }

    #[test]
    fn rational_midpoints_resolve_signed_remote_tails_for_inline_and_big_divisors() {
        let denominators = [
            OddDenom::Inline(3),
            OddDenom::Inline((1 << 69) + 1),
            OddDenom::Inline((1 << 70) + 1),
            OddDenom::Inline(u128::MAX),
            OddDenom::Inline(u128::MAX).mul(&OddDenom::Inline(u128::from(u64::MAX - 2))),
        ];
        for denom in denominators {
            for sign in [-1.0, 1.0] {
                for odd_ulp in [false, true] {
                    let mut midpoint = WideVal::from_f64(sign);
                    if odd_ulp {
                        midpoint.add_coeff(ScaledJetCoeff::from_f64(sign).scale_exp2(-52));
                    }
                    midpoint.add_coeff(ScaledJetCoeff::from_f64(sign).scale_exp2(-53));
                    midpoint.scale_by_odd(&denom);
                    midpoint.set_denom(denom.clone());
                    for tail_sign in [-1.0, 0.0, 1.0] {
                        let mut perturbed = midpoint.clone();
                        // Numerator-only perturbation, much smaller than any binary64 ULP.
                        perturbed.add_atom(sign * tail_sign, -5000);
                        let up = if odd_ulp {
                            tail_sign >= 0.0
                        } else {
                            tail_sign > 0.0
                        };
                        let expected = sign
                            * f64::from_bits(1.0f64.to_bits() + u64::from(odd_ulp) + u64::from(up));
                        assert_eq!(
                            perturbed.to_f64().to_bits(),
                            expected.to_bits(),
                            "{denom:?}, {odd_ulp}, {tail_sign}"
                        );
                    }
                }
            }
            for (num, exp) in [
                (1.0, -1075),
                (3.0, -1075),
                (5.0, -1075),
                (15.0, -1075),
                (1.0, -1022),
                (1.0, 1024),
                (1.0, i64::MIN),
                (1.0, i64::MAX),
            ] {
                let mut value = WideVal::default();
                value.add_coeff(ScaledJetCoeff::from_f64(num).scale_exp2(exp));
                let expected = value.to_f64();
                // Saturating exponents describe the endpoint itself, not an exact product.
                if exp != i64::MAX {
                    value.scale_by_odd(&denom);
                }
                value.set_denom(denom.clone());
                assert_eq!(value.to_f64().to_bits(), expected.to_bits());
            }
        }
        // The literal 3*(1+2^-53), rather than a pre-rounded floating product.
        let mut exact = WideVal::default();
        exact.add_rational_coeff(RationalJetCoeff::new(
            ScaledJetCoeff::from_dd_exp2(3.0, scalbn_bits(3.0, -53), 0),
            3,
        ));
        assert_eq!(exact.to_f64(), 1.0);
        exact.add_rational_coeff(rational(1.0, -5000, 3));
        assert_eq!(exact.to_f64(), 1.0f64.next_up());
        exact.add_rational_coeff(rational(-2.0, -5000, 3));
        assert_eq!(exact.to_f64(), 1.0);
    }

    #[test]
    fn rational_rounding_at_binary64_range_and_binade_boundaries() {
        let denominators = [
            OddDenom::Inline(3),
            OddDenom::Inline(u128::MAX).mul(&OddDenom::Inline(u128::from(u64::MAX - 2))),
        ];
        for denom in denominators {
            for (hi, half, exp, expected) in [
                (
                    1.0,
                    -1.0,
                    -54,
                    [
                        1.0f64.next_down().to_bits(),
                        1.0f64.to_bits(),
                        1.0f64.to_bits(),
                    ],
                ),
                (
                    f64::MIN_POSITIVE,
                    -1.0,
                    -1075,
                    [(1 << 52) - 1, 1 << 52, 1 << 52],
                ),
                (
                    f64::MAX,
                    1.0,
                    970,
                    [
                        f64::MAX.to_bits(),
                        f64::INFINITY.to_bits(),
                        f64::INFINITY.to_bits(),
                    ],
                ),
                (f64::from_bits(1), -1.0, -1075, [0, 0, 1]),
                (f64::from_bits(1), 1.0, -1075, [1, 2, 2]),
            ] {
                let mut midpoint = WideVal::from_f64(hi);
                midpoint.add_coeff(ScaledJetCoeff::from_f64(half).scale_exp2(exp));
                midpoint.scale_by_odd(&denom);
                midpoint.set_denom(denom.clone());
                for (tail, bits) in [-1.0, 0.0, 1.0].into_iter().zip(expected) {
                    let mut value = midpoint.clone();
                    value.add_atom(tail, -5000);
                    assert_eq!(value.to_f64().to_bits(), bits);
                    assert_eq!(value.mul_f64(-1.0).to_f64().to_bits(), bits | (1 << 63));
                }
            }
        }
    }

    #[test]
    fn rational_full_width_denominators_scale_losslessly_and_cancel() {
        let denominators = [u64::MAX, u64::MAX - 2, u64::MAX - 4];
        let mut sum = WideVal::default();
        let mut product = WideVal::from_f64(1.0);
        for (i, d) in denominators.into_iter().enumerate() {
            let num = ScaledJetCoeff::from_dd_exp2(
                scalbn_bits(f64::from((d >> 32) as u32), 32),
                f64::from(d as u32),
                0,
            );
            assert_eq!(RationalJetCoeff::new(num, d).to_f64(), 1.0);
            let mut fraction = WideVal::default();
            fraction.add_rational_coeff(rational(1.0, 0, d));
            assert_eq!(fraction.mul_coeff(num).to_f64(), 1.0);
            sum.add_assign(&fraction);
            product = product.mul_wide(&fraction);
            assert_eq!(matches!(sum.denom, OddDenom::Big(_)), i == 2);
            assert_eq!(matches!(product.denom, OddDenom::Big(_)), i == 2);
        }
        assert_eq!(sum.to_f64(), scalbn_bits(3.0, -64));
        // Same-denominator addition must neither multiply denominators nor lose cancellation.
        let doubled = sum.mul_f64(2.0);
        let mut merged = sum.clone();
        merged.add_assign(&sum);
        assert_eq!(merged.denom, sum.denom);
        assert_eq!(merged.raw_parts(), doubled.raw_parts());
        merged.add_assign(&doubled.mul_f64(-1.0));
        assert!(merged.is_zero() && merged.denom.is_one());
        for d in denominators {
            product.scale_by_odd(&OddDenom::Inline(u128::from(d)));
        }
        assert_eq!(product.to_f64(), 1.0);
        let saved = WideVal::from_raw_rational_parts(
            product.limbs(),
            0.0,
            product.denom_parts().0,
            product.denom_parts().1.to_vec(),
        );
        assert_eq!(saved.denom, product.denom);
        assert_eq!(saved.raw_parts(), product.raw_parts());
        // A Big LCM with a shared Big factor exercises exact big GCD and division.
        let mut x = sum.clone();
        let y = sum.mul_wide(&WideVal::from_f64(2.0).mul_rational_coeff(rational(1.0, 0, 7)));
        x.add_assign(&y);
        let mut expected = sum.mul_f64(9.0);
        expected = expected.mul_rational_coeff(rational(1.0, 0, 7));
        assert_eq!(x.to_f64().to_bits(), expected.to_f64().to_bits());
        x.add_special(f64::INFINITY);
        assert!(x.denom.is_one() && x.len == 0);
    }

    #[test]
    fn rational_literal_normalization_specials_and_dyadic_allocation_fast_path() {
        assert_eq!(RationalJetCoeff::default(), RationalJetCoeff::ZERO);
        assert_eq!(
            RationalJetCoeff::from(ScaledJetCoeff::ZERO),
            RationalJetCoeff::ZERO
        );
        for denom in [4, 6] {
            let coeff = RationalJetCoeff {
                num: ScaledJetCoeff::from_f64(3.0),
                denom,
            };
            assert_eq!(coeff.to_f64(), 3.0 / denom as f64);
            assert_eq!(coeff.scale_exp2(2).to_f64(), 12.0 / denom as f64);
            assert_eq!((-coeff).to_f64(), -3.0 / denom as f64);
        }
        for num in [
            0.0,
            -0.0,
            2.0,
            -2.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let coeff = RationalJetCoeff {
                num: ScaledJetCoeff::from_f64(num),
                denom: 0,
            };
            assert!(!coeff.is_zero());
            assert_eq!(coeff.scale_exp2(2).denom, 0);
            let expected = num / 0.0;
            let got = coeff.to_f64();
            assert!(got.is_nan() && expected.is_nan() || got.to_bits() == expected.to_bits());
            let mut masked = WideVal::default();
            masked.add_rational_coeff_mul_f64(coeff, 0.0);
            assert!(masked.is_zero());
            let mut special = WideVal::default();
            special.add_rational_coeff(RationalJetCoeff::new(ScaledJetCoeff::from_f64(num), 6));
            assert!(special.denom.is_one() || num.is_finite() && num != 0.0);
        }
        assert!(
            std::panic::catch_unwind(|| RationalJetCoeff::new(ScaledJetCoeff::ZERO, 0)).is_err()
        );
        let mut dyadic = WideVal::from_f64(1.0);
        for _ in 0..16 {
            dyadic.add_f64(2.0);
            dyadic.add_coeff(ScaledJetCoeff::from_f64(3.0));
            dyadic = dyadic.mul_coeff(ScaledJetCoeff::from_f64(0.5));
            dyadic = dyadic.mul_wide(&WideVal::from_f64(2.0));
            assert!(dyadic.denom.is_one());
            assert_eq!(dyadic.overflow.capacity(), 0);
        }
        let term = RationalJet2Term::<1>::zero();
        assert_eq!(
            f64::lift_jet2_rational(&[f64::NAN], -0.0, &term).to_bits(),
            (-0.0f64).to_bits()
        );
    }
}
