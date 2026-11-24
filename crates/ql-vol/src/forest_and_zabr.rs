//! Nonlinear-heat diamond-forest smile expansion (Bourgey & Gatheral, `arXiv:2609.17869v1`),
//! order-5 magic-strike variance/gamma/power swap fixed points (`arXiv:2609.33913`),
//! and arbitrage-free shifted ZABR exact ODE + implicit Dupire M-matrix PDE.

use crate::bachelier::bachelier_price;
use crate::black::{VolError, black76_undiscounted};
use crate::sabr::normal_sabr_z_over_chi;
use implied_vol::{DefaultSpecialFn, ImpliedBlackVolatility, ImpliedNormalVolatility};
use ql_ad::{Real, try_ift_lift_1d};
use ql_math::{brent_solve, solve_tridiagonal};
use std::collections::BTreeMap;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};
use std::sync::LazyLock;

// ============================================================================
// 1. Exact i128 Rational Arithmetic & Polynomials over Q[zeta, theta]
// ============================================================================

#[inline]
const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Exact reduced rational number `num / den` (`den > 0`, `gcd(|num|, den) == 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ForestRational {
    pub num: i128,
    pub den: i128,
}

impl Default for ForestRational {
    fn default() -> Self {
        Self::ZERO
    }
}

impl ForestRational {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };

    #[inline]
    pub fn new(num: i128, den: i128) -> Self {
        assert!(den != 0, "ForestRational denominator must be nonzero");
        if num == 0 {
            return Self::ZERO;
        }
        let sign = if (num < 0) ^ (den < 0) {
            -1_i128
        } else {
            1_i128
        };
        let un = num.unsigned_abs();
        let ud = den.unsigned_abs();
        let g = gcd_u128(un, ud);
        Self {
            num: sign * ((un / g) as i128),
            den: (ud / g) as i128,
        }
    }

    #[inline]
    pub const fn from_int(n: i128) -> Self {
        Self { num: n, den: 1 }
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    #[inline]
    pub const fn is_positive(self) -> bool {
        self.num > 0
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        (self.num as f64) / (self.den as f64)
    }
}

impl PartialOrd for ForestRational {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ForestRational {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let g = gcd_u128(self.den.unsigned_abs(), other.den.unsigned_abs()) as i128;
        let lhs = self.num * (other.den / g);
        let rhs = other.num * (self.den / g);
        lhs.cmp(&rhs)
    }
}

impl Neg for ForestRational {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}

impl Add for ForestRational {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        if self.num == 0 {
            return rhs;
        }
        if rhs.num == 0 {
            return self;
        }
        let g = gcd_u128(self.den.unsigned_abs(), rhs.den.unsigned_abs()) as i128;
        let d1 = self.den / g;
        let d2 = rhs.den / g;
        let num = self.num * d2 + rhs.num * d1;
        let den = d1 * rhs.den;
        Self::new(num, den)
    }
}

impl AddAssign for ForestRational {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for ForestRational {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl SubAssign for ForestRational {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for ForestRational {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        if self.num == 0 || rhs.num == 0 {
            return Self::ZERO;
        }
        let g1 = gcd_u128(self.num.unsigned_abs(), rhs.den.unsigned_abs()) as i128;
        let g2 = gcd_u128(rhs.num.unsigned_abs(), self.den.unsigned_abs()) as i128;
        Self {
            num: (self.num / g1) * (rhs.num / g2),
            den: (self.den / g2) * (rhs.den / g1),
        }
    }
}

impl Div for ForestRational {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        assert!(rhs.num != 0, "division by zero in ForestRational");
        let recip = if rhs.num > 0 {
            Self {
                num: rhs.den,
                den: rhs.num,
            }
        } else {
            Self {
                num: -rhs.den,
                den: -rhs.num,
            }
        };
        self * recip
    }
}

#[inline]
fn factorial_i128(n: usize) -> i128 {
    let mut acc = 1_i128;
    for k in 2..=n {
        acc *= k as i128;
    }
    acc
}

/// Exact bivariate rational polynomial in `Q[zeta, theta]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ForestPolynomial {
    terms: BTreeMap<(usize, usize), ForestRational>,
}

impl ForestPolynomial {
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    pub fn one() -> Self {
        Self::constant(ForestRational::ONE)
    }

    pub fn constant(c: ForestRational) -> Self {
        let mut terms = BTreeMap::new();
        if !c.is_zero() {
            terms.insert((0, 0), c);
        }
        Self { terms }
    }

    pub fn monomial(zeta_pow: usize, theta_pow: usize, c: ForestRational) -> Self {
        let mut terms = BTreeMap::new();
        if !c.is_zero() {
            terms.insert((zeta_pow, theta_pow), c);
        }
        Self { terms }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    #[inline]
    pub fn terms(&self) -> &BTreeMap<(usize, usize), ForestRational> {
        &self.terms
    }

    #[inline]
    pub fn coeff(&self, zeta_pow: usize, theta_pow: usize) -> ForestRational {
        self.terms
            .get(&(zeta_pow, theta_pow))
            .copied()
            .unwrap_or(ForestRational::ZERO)
    }

    pub fn scale(&self, factor: ForestRational) -> Self {
        if factor.is_zero() {
            return Self::zero();
        }
        let mut terms = BTreeMap::new();
        for (&exp, &c) in &self.terms {
            let v = c * factor;
            if !v.is_zero() {
                terms.insert(exp, v);
            }
        }
        Self { terms }
    }

    pub fn pow(&self, mut exp: usize) -> Self {
        let mut result = Self::one();
        let mut base = self.clone();
        while exp > 0 {
            if exp & 1 == 1 {
                result = &result * &base;
            }
            exp >>= 1;
            if exp > 0 {
                base = &base * &base;
            }
        }
        result
    }

    pub fn d_zeta(&self, times: usize) -> Self {
        let mut cur = self.clone();
        for _ in 0..times {
            let mut next = BTreeMap::new();
            for (&(zp, tp), &c) in &cur.terms {
                if zp > 0 {
                    let v = c * ForestRational::from_int(zp as i128);
                    if !v.is_zero() {
                        next.insert((zp - 1, tp), v);
                    }
                }
            }
            cur = Self { terms: next };
            if cur.is_zero() {
                break;
            }
        }
        cur
    }

    pub fn d_theta(&self) -> Self {
        let mut next = BTreeMap::new();
        for (&(zp, tp), &c) in &self.terms {
            if tp > 0 {
                let v = c * ForestRational::from_int(tp as i128);
                if !v.is_zero() {
                    next.insert((zp, tp - 1), v);
                }
            }
        }
        Self { terms: next }
    }

    /// Applies the backward-heat operator `(d_theta + 1/2 d_zeta^2) P`.
    pub fn heat_operator(&self) -> Self {
        let half = ForestRational::new(1, 2);
        &self.d_theta() + &self.d_zeta(2).scale(half)
    }

    pub fn at_theta_zero(&self) -> Self {
        let mut next = BTreeMap::new();
        for (&(zp, tp), &c) in &self.terms {
            if tp == 0 {
                next.insert((zp, 0), c);
            }
        }
        Self { terms: next }
    }

    pub fn min_theta_power(&self) -> Option<usize> {
        self.terms.keys().map(|&(_, tp)| tp).min()
    }

    pub fn max_zeta_power(&self) -> Option<usize> {
        self.terms.keys().map(|&(zp, _)| zp).max()
    }

    /// Homogeneous backward-heat operator `exp(-theta/2 * d_zeta^2) B(zeta)` on `theta`-free `B`.
    pub fn heat_transform(&self) -> Result<Self, VolError> {
        let mut out = Self::zero();
        for (&(zp, tp), &c) in &self.terms {
            if tp != 0 {
                return Err(VolError::InvalidInput);
            }
            let p_fact = factorial_i128(zp);
            for m in 0..=(zp / 2) {
                let sign = if m % 2 == 1 { -1_i128 } else { 1_i128 };
                let num = sign * p_fact;
                let den = (1_i128 << m) * factorial_i128(m) * factorial_i128(zp - 2 * m);
                let mult = ForestRational::new(num, den);
                out = &out + &Self::monomial(zp - 2 * m, m, c * mult);
            }
        }
        Ok(out)
    }

    /// Exact terminating Duhamel polynomial solver for `(d_theta + 1/2 d_zeta^2) P = Q`
    /// with zero boundary `P(zeta, 0) = 0`.
    pub fn solve_zero_boundary(&self) -> Self {
        let mut out = Self::zero();
        for (&(zp, tp), &c) in &self.terms {
            let p_fact = factorial_i128(zp);
            let q_fact = factorial_i128(tp);
            for m in 0..=(zp / 2) {
                let sign = if m % 2 == 1 { -1_i128 } else { 1_i128 };
                let num = sign * p_fact * q_fact;
                let den = (1_i128 << m) * factorial_i128(zp - 2 * m) * factorial_i128(tp + m + 1);
                let mult = ForestRational::new(num, den);
                out = &out + &Self::monomial(zp - 2 * m, tp + m + 1, c * mult);
            }
        }
        out
    }

    /// Evaluates `P(zeta, theta)` in any `T: Real` scalar/AD type.
    pub fn eval_real<T: Real>(&self, zeta: T, theta: T) -> T {
        if self.terms.is_empty() {
            return T::zero();
        }
        let max_z = self.terms.keys().map(|&(z, _)| z).max().unwrap_or(0);
        let max_t = self.terms.keys().map(|&(_, t)| t).max().unwrap_or(0);
        let mut z_pows = Vec::with_capacity(max_z + 1);
        z_pows.push(T::one());
        for i in 0..max_z {
            z_pows.push(z_pows[i] * zeta);
        }
        let mut t_pows = Vec::with_capacity(max_t + 1);
        t_pows.push(T::one());
        for j in 0..max_t {
            t_pows.push(t_pows[j] * theta);
        }
        let mut acc = T::zero();
        for (&(zp, tp), &c) in &self.terms {
            acc += (z_pows[zp] * t_pows[tp]) * (c.num as f64) / (c.den as f64);
        }
        acc
    }
}

impl Add for &ForestPolynomial {
    type Output = ForestPolynomial;
    fn add(self, rhs: Self) -> ForestPolynomial {
        let mut terms = self.terms.clone();
        for (&exp, &c) in &rhs.terms {
            let updated = terms.get(&exp).copied().unwrap_or(ForestRational::ZERO) + c;
            if updated.is_zero() {
                terms.remove(&exp);
            } else {
                terms.insert(exp, updated);
            }
        }
        ForestPolynomial { terms }
    }
}

impl Sub for &ForestPolynomial {
    type Output = ForestPolynomial;
    fn sub(self, rhs: Self) -> ForestPolynomial {
        let mut terms = self.terms.clone();
        for (&exp, &c) in &rhs.terms {
            let updated = terms.get(&exp).copied().unwrap_or(ForestRational::ZERO) - c;
            if updated.is_zero() {
                terms.remove(&exp);
            } else {
                terms.insert(exp, updated);
            }
        }
        ForestPolynomial { terms }
    }
}

impl Mul for &ForestPolynomial {
    type Output = ForestPolynomial;
    fn mul(self, rhs: Self) -> ForestPolynomial {
        if self.is_zero() || rhs.is_zero() {
            return ForestPolynomial::zero();
        }
        let mut terms: BTreeMap<(usize, usize), ForestRational> = BTreeMap::new();
        for (&(z1, t1), &c1) in &self.terms {
            for (&(z2, t2), &c2) in &rhs.terms {
                let exp = (z1 + z2, t1 + t2);
                let updated = terms.get(&exp).copied().unwrap_or(ForestRational::ZERO) + c1 * c2;
                if updated.is_zero() {
                    terms.remove(&exp);
                } else {
                    terms.insert(exp, updated);
                }
            }
        }
        ForestPolynomial { terms }
    }
}

// ============================================================================
// 2. Diamond Trees, Forest Monomials & Bourgey-Gatheral Order-6 Table
// ============================================================================

/// Canonical binary/unary diamond tree built from the variance contract `M` and log-spot `X`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiamondTree {
    /// Variance contract leaf `M_t(T) = int_t^T xi_t(u) du` (order 0).
    VarianceLeaf,
    /// Unary spot-diamond `(child ⋄ X)` (increments order by 1).
    SpotDiamond(Box<DiamondTree>),
    /// Canonical commutative binary diamond `(left ⋄ right)` with `left <= right` (increments order by 2).
    BinaryDiamond(Box<DiamondTree>, Box<DiamondTree>),
}

impl DiamondTree {
    #[inline]
    pub fn variance() -> Self {
        Self::VarianceLeaf
    }

    #[inline]
    pub fn unary(child: DiamondTree) -> Self {
        Self::SpotDiamond(Box::new(child))
    }

    #[inline]
    pub fn binary(a: DiamondTree, b: DiamondTree) -> Self {
        if a <= b {
            Self::BinaryDiamond(Box::new(a), Box::new(b))
        } else {
            Self::BinaryDiamond(Box::new(b), Box::new(a))
        }
    }

    /// Perturbative forest order `ell = 2*m + x - 2`.
    pub fn order(&self) -> usize {
        match self {
            Self::VarianceLeaf => 0,
            Self::SpotDiamond(c) => c.order() + 1,
            Self::BinaryDiamond(l, r) => l.order() + r.order() + 2,
        }
    }

    /// Returns `(m_leaves, x_leaves)`.
    pub fn leaves(&self) -> (usize, usize) {
        match self {
            Self::VarianceLeaf => (1, 0),
            Self::SpotDiamond(c) => {
                let (m, x) = c.leaves();
                (m, x + 1)
            }
            Self::BinaryDiamond(l, r) => {
                let (ml, xl) = l.leaves();
                let (mr, xr) = r.leaves();
                (ml + mr, xl + xr)
            }
        }
    }

    /// Counts binary nodes whose two child subtrees are identical (`w_tau = 2^{-s(tau)}`).
    pub fn symmetric_nodes(&self) -> u32 {
        match self {
            Self::VarianceLeaf => 0,
            Self::SpotDiamond(c) => c.symmetric_nodes(),
            Self::BinaryDiamond(l, r) => {
                l.symmetric_nodes() + r.symmetric_nodes() + u32::from(l == r)
            }
        }
    }

    /// Symmetry factor `w_tau = 2^{-s(tau)}`.
    pub fn symmetry_weight(&self) -> ForestRational {
        ForestRational::new(1, 1_i128 << self.symmetric_nodes())
    }

    /// Postfix tree identifier matching Bourgey & Gatheral (`"M"`, `"MXd"`, `"MMd"`, `"MXdXd"`, ...).
    pub fn postfix_name(&self) -> String {
        match self {
            Self::VarianceLeaf => "M".to_string(),
            Self::SpotDiamond(c) => format!("{}Xd", c.postfix_name()),
            Self::BinaryDiamond(l, r) => format!("{}{}d", l.postfix_name(), r.postfix_name()),
        }
    }
}

/// Sorted commutative product of positive-order diamond trees.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ForestMonomial(pub Vec<DiamondTree>);

impl ForestMonomial {
    pub fn new(mut trees: Vec<DiamondTree>) -> Self {
        trees.sort();
        Self(trees)
    }

    pub fn single(tree: DiamondTree) -> Self {
        Self(vec![tree])
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn total_order(&self) -> usize {
        self.0.iter().map(DiamondTree::order).sum()
    }
}

type ForestMap = BTreeMap<ForestMonomial, ForestPolynomial>;

fn forest_add_into(dst: &mut ForestMap, src: &ForestMap) {
    for (mono, poly) in src {
        let updated = match dst.get(mono) {
            Some(existing) => existing + poly,
            None => poly.clone(),
        };
        if updated.is_zero() {
            dst.remove(mono);
        } else {
            dst.insert(mono.clone(), updated);
        }
    }
}

fn forest_scale(src: &ForestMap, poly: &ForestPolynomial) -> ForestMap {
    let mut out = ForestMap::new();
    if poly.is_zero() {
        return out;
    }
    for (mono, coeff) in src {
        let prod = coeff * poly;
        if !prod.is_zero() {
            out.insert(mono.clone(), prod);
        }
    }
    out
}

fn forest_multiply(left: &ForestMap, right: &ForestMap) -> ForestMap {
    let mut out = ForestMap::new();
    for (m1, c1) in left {
        for (m2, c2) in right {
            let prod = c1 * c2;
            if prod.is_zero() {
                continue;
            }
            let mut merged = Vec::with_capacity(m1.0.len() + m2.0.len());
            merged.extend_from_slice(&m1.0);
            merged.extend_from_slice(&m2.0);
            merged.sort();
            let key = ForestMonomial(merged);
            let updated = match out.get(&key) {
                Some(existing) => existing + &prod,
                None => prod,
            };
            if updated.is_zero() {
                out.remove(&key);
            } else {
                out.insert(key, updated);
            }
        }
    }
    out
}

fn forest_d_zeta(src: &ForestMap) -> ForestMap {
    let mut out = ForestMap::new();
    for (mono, coeff) in src {
        let d = coeff.d_zeta(1);
        if !d.is_zero() {
            out.insert(mono.clone(), d);
        }
    }
    out
}

fn forest_heat_op(src: &ForestMap) -> ForestMap {
    let mut out = ForestMap::new();
    for (mono, coeff) in src {
        let d = coeff.heat_operator();
        if !d.is_zero() {
            out.insert(mono.clone(), d);
        }
    }
    out
}

/// Precomputed universal rational prefactor table for the Bourgey-Gatheral forest smile expansion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForestPolynomialTable {
    max_order: usize,
    trees_by_order: Vec<BTreeMap<DiamondTree, ForestRational>>,
    boundaries_by_order: Vec<ForestMap>,
    sources_by_order: Vec<ForestMap>,
    coefficients_by_order: Vec<ForestMap>,
}

static ORDER_6_TABLE: LazyLock<ForestPolynomialTable> = LazyLock::new(|| {
    ForestPolynomialTable::generate(6).expect("order-6 Bourgey-Gatheral table must build")
});

impl ForestPolynomialTable {
    /// Returns the lazily cached universal order-6 rational forest prefactor table.
    pub fn order_6() -> &'static Self {
        &ORDER_6_TABLE
    }

    /// Solves the Bourgey-Gatheral nonlinear backward-heat PDE in exact `i128` rationals
    /// up to `max_order` (`1..=8`).
    pub fn generate(max_order: usize) -> Result<Self, VolError> {
        if max_order == 0 || max_order > 8 {
            return Err(VolError::InvalidInput);
        }

        // 1. Generate diamond trees and exact symmetry weights w_tau = 2^{-s(tau)}.
        let mut trees_by_order: Vec<BTreeMap<DiamondTree, ForestRational>> =
            Vec::with_capacity(max_order + 1);
        let mut order0 = BTreeMap::new();
        order0.insert(DiamondTree::variance(), ForestRational::ONE);
        trees_by_order.push(order0);

        let half = ForestRational::new(1, 2);
        for ell in 1..=max_order {
            let mut cur: BTreeMap<DiamondTree, ForestRational> = BTreeMap::new();
            for (tree, &w) in &trees_by_order[ell - 1] {
                let u = DiamondTree::unary(tree.clone());
                *cur.entry(u).or_insert(ForestRational::ZERO) += w;
            }
            if ell >= 2 {
                for j in 0..=(ell - 2) {
                    let left_ord = ell - 2 - j;
                    let right_ord = j;
                    for (lt, &lw) in &trees_by_order[left_ord] {
                        for (rt, &rw) in &trees_by_order[right_ord] {
                            let b = DiamondTree::binary(lt.clone(), rt.clone());
                            *cur.entry(b).or_insert(ForestRational::ZERO) += half * lw * rw;
                        }
                    }
                }
            }
            trees_by_order.push(cur);
        }

        // Basis polynomials in Q[zeta, theta]:
        let one = ForestPolynomial::one();
        let zeta = ForestPolynomial::monomial(1, 0, ForestRational::ONE);
        let theta = ForestPolynomial::monomial(0, 1, ForestRational::ONE);
        let neg_theta = theta.scale(ForestRational::from_int(-1));
        let kappa = &zeta - &ForestPolynomial::constant(half);
        let neg_kappa = kappa.scale(ForestRational::from_int(-1));
        let neg_quarter_kappa2 = (&kappa * &kappa).scale(ForestRational::new(-1, 4));
        let quarter_theta = theta.scale(ForestRational::new(1, 4));
        let sixteenth = ForestPolynomial::constant(ForestRational::new(1, 16));
        let lambda = (&zeta * &(&zeta - &one)).scale(half);

        // 2. Single-tree boundary data at theta = 0: w_tau * lambda^(m - 1) * zeta^x.
        let mut boundaries_by_order: Vec<ForestMap> = Vec::with_capacity(max_order + 1);
        boundaries_by_order.push(ForestMap::new());
        for trees in trees_by_order.iter().skip(1) {
            let mut bmap = ForestMap::new();
            for (tree, &w) in trees {
                let (m_leaves, x_leaves) = tree.leaves();
                let r_poly = (&lambda.pow(m_leaves - 1) * &zeta.pow(x_leaves)).scale(w);
                bmap.insert(ForestMonomial::single(tree.clone()), r_poly);
            }
            boundaries_by_order.push(bmap);
        }

        // 3. Triangular order-by-order Duhamel + homogeneous heat recursion.
        let mut forest_one = ForestMap::new();
        forest_one.insert(ForestMonomial::default(), one);

        let mut coefficients_by_order: Vec<ForestMap> = Vec::with_capacity(max_order + 1);
        coefficients_by_order.push(ForestMap::new());
        let mut sources_by_order: Vec<ForestMap> = Vec::with_capacity(max_order + 1);
        sources_by_order.push(ForestMap::new());
        let mut reciprocal: Vec<ForestMap> = Vec::with_capacity(max_order);
        reciprocal.push(forest_one);

        for ell in 1..=max_order {
            let mut derivs: Vec<ForestMap> = Vec::with_capacity(ell);
            derivs.push(ForestMap::new());
            for coeff_i in coefficients_by_order.iter().take(ell).skip(1) {
                derivs.push(forest_d_zeta(coeff_i));
            }

            let mut recip_sq: Vec<ForestMap> = Vec::with_capacity(ell.saturating_sub(1));
            for m in 0..ell.saturating_sub(1) {
                let mut sq_m = ForestMap::new();
                for a in 0..=m {
                    let prod = forest_multiply(&reciprocal[a], &reciprocal[m - a]);
                    forest_add_into(&mut sq_m, &prod);
                }
                recip_sq.push(sq_m);
            }

            let mut source = ForestMap::new();
            for i in 1..ell {
                for j in 1..=(ell - i) {
                    let m = ell - i - j;
                    let d_prod = forest_multiply(&derivs[i], &derivs[j]);

                    let t1 =
                        forest_scale(&forest_multiply(&d_prod, &recip_sq[m]), &neg_quarter_kappa2);
                    forest_add_into(&mut source, &t1);

                    let t2 =
                        forest_scale(&forest_multiply(&d_prod, &reciprocal[m]), &quarter_theta);
                    forest_add_into(&mut source, &t2);

                    let c_d = forest_multiply(&coefficients_by_order[i], &derivs[j]);
                    let t3 = forest_scale(&forest_multiply(&c_d, &reciprocal[m]), &neg_kappa);
                    forest_add_into(&mut source, &t3);

                    if m == 0 {
                        let t4 = forest_scale(&d_prod, &sixteenth);
                        forest_add_into(&mut source, &t4);
                    }
                }
            }

            let mut coeff_ell = ForestMap::new();
            for (mono, bpoly) in &boundaries_by_order[ell] {
                let hp = bpoly.heat_transform()?;
                if !hp.is_zero() {
                    coeff_ell.insert(mono.clone(), hp);
                }
            }
            let mut solved_src = ForestMap::new();
            for (mono, spoly) in &source {
                let zp = spoly.solve_zero_boundary();
                if !zp.is_zero() {
                    solved_src.insert(mono.clone(), zp);
                }
            }
            forest_add_into(&mut coeff_ell, &solved_src);

            sources_by_order.push(source);
            coefficients_by_order.push(coeff_ell);

            if ell < max_order {
                let mut r_acc = ForestMap::new();
                for i in 1..=ell {
                    let prod = forest_multiply(&coefficients_by_order[i], &reciprocal[ell - i]);
                    forest_add_into(&mut r_acc, &prod);
                }
                reciprocal.push(forest_scale(&r_acc, &neg_theta));
            }
        }

        Ok(Self {
            max_order,
            trees_by_order,
            boundaries_by_order,
            sources_by_order,
            coefficients_by_order,
        })
    }

    #[inline]
    pub fn max_order(&self) -> usize {
        self.max_order
    }

    #[inline]
    pub fn trees_at_order(&self, ell: usize) -> Option<&BTreeMap<DiamondTree, ForestRational>> {
        self.trees_by_order.get(ell)
    }

    #[inline]
    pub fn boundaries_at_order(&self, ell: usize) -> Option<&ForestMap> {
        self.boundaries_by_order.get(ell)
    }

    #[inline]
    pub fn sources_at_order(&self, ell: usize) -> Option<&ForestMap> {
        self.sources_by_order.get(ell)
    }

    #[inline]
    pub fn coefficients_at_order(&self, ell: usize) -> Option<&ForestMap> {
        self.coefficients_by_order.get(ell)
    }

    /// Computes the exact rational PDE residual `(d_theta + 1/2 d_zeta^2) Sigma_ell - RHS_ell`.
    /// Every nonzero entry cancels identically, returning an empty map.
    pub fn pde_residual_at_order(&self, ell: usize) -> Result<ForestMap, VolError> {
        if ell == 0 || ell > self.max_order {
            return Err(VolError::InvalidInput);
        }
        let mut res = forest_heat_op(&self.coefficients_by_order[ell]);
        let neg_one = ForestPolynomial::constant(ForestRational::from_int(-1));
        let neg_src = forest_scale(&self.sources_by_order[ell], &neg_one);
        forest_add_into(&mut res, &neg_src);
        Ok(res)
    }

    /// Verifies PDE residuals, `theta = 0` boundaries, Proposition 3.8 degree/positivity,
    /// and the original exponential moment-matching identity (Eq. 2.11) across `1..=max_order`.
    pub fn verify_all(&self) -> Result<(), VolError> {
        for ell in 1..=self.max_order {
            if !self.pde_residual_at_order(ell)?.is_empty() {
                return Err(VolError::SolverFailed);
            }
            let mut init = ForestMap::new();
            for (mono, poly) in &self.coefficients_by_order[ell] {
                let b = poly.at_theta_zero();
                if !b.is_zero() {
                    init.insert(mono.clone(), b);
                }
            }
            if init != self.boundaries_by_order[ell] {
                return Err(VolError::SolverFailed);
            }
            for (mono, poly) in &self.coefficients_by_order[ell] {
                let j_minus_1 = mono.len().saturating_sub(1);
                if poly.min_theta_power().unwrap_or(0) < j_minus_1 {
                    return Err(VolError::SolverFailed);
                }
                if poly.max_zeta_power() != Some(ell) {
                    return Err(VolError::SolverFailed);
                }
                let mut leading_count = 0_usize;
                for (&(zp, tp), &val) in poly.terms() {
                    if zp == ell {
                        leading_count += 1;
                        let sign = if j_minus_1 % 2 == 1 { -1_i128 } else { 1_i128 };
                        if tp != j_minus_1 || !(val * ForestRational::from_int(sign)).is_positive()
                        {
                            return Err(VolError::SolverFailed);
                        }
                    }
                }
                if leading_count != 1 {
                    return Err(VolError::SolverFailed);
                }
            }
        }

        // Independent moment-matching check: B[(exp(psi_tilde) - 1)/lambda] == sum Sigma^n/n! B[lambda^(n-1)].
        let size = self.max_order + 1;
        let one = ForestPolynomial::one();
        let zeta = ForestPolynomial::monomial(1, 0, ForestRational::ONE);
        let lambda = (&zeta * &(&zeta - &one)).scale(ForestRational::new(1, 2));
        let mut forest_one = ForestMap::new();
        forest_one.insert(ForestMonomial::default(), one);

        let mul_series = |a: &[ForestMap], b: &[ForestMap]| -> Vec<ForestMap> {
            let mut prod = vec![ForestMap::new(); size];
            for i in 0..size {
                for j in 0..(size - i) {
                    let p = forest_multiply(&a[i], &b[j]);
                    forest_add_into(&mut prod[i + j], &p);
                }
            }
            prod
        };

        let mut b_pow = vec![ForestMap::new(); size];
        b_pow[0] = forest_one.clone();
        let mut c_pow = vec![ForestMap::new(); size];
        c_pow[0] = forest_one;
        let mut lhs = vec![ForestMap::new(); size];
        let mut rhs = vec![ForestMap::new(); size];

        for n in 1..size {
            b_pow = mul_series(&b_pow, &self.boundaries_by_order);
            c_pow = mul_series(&c_pow, &self.coefficients_by_order);
            let factor = lambda
                .pow(n - 1)
                .scale(ForestRational::new(1, factorial_i128(n)));
            let heat_factor = factor.heat_transform()?;
            for ell in n..size {
                let scaled_b = forest_scale(&b_pow[ell], &factor);
                let mut heated_b = ForestMap::new();
                for (mono, poly) in &scaled_b {
                    let hp = poly.heat_transform()?;
                    if !hp.is_zero() {
                        heated_b.insert(mono.clone(), hp);
                    }
                }
                forest_add_into(&mut lhs[ell], &heated_b);
                let scaled_c = forest_scale(&c_pow[ell], &heat_factor);
                forest_add_into(&mut rhs[ell], &scaled_c);
            }
        }
        for ell in 1..size {
            if lhs[ell] != rhs[ell] {
                return Err(VolError::SolverFailed);
            }
        }
        Ok(())
    }
}

// ============================================================================
// 3. Forward-Variance Diamond Models & Smile Evaluation
// ============================================================================

/// Trait supplying the variance contract `M(T)` and diamond-tree expectations `I(tau)` at `t = 0`.
pub trait ForwardVarianceDiamondModel<T: Real> {
    /// Total variance contract `M(T) = int_0^T xi_0(u) du`.
    fn total_variance(&self, t: T) -> T;

    /// Evaluates a single positive-order (or order-0) diamond tree at maturity `t`.
    fn eval_tree(&self, tree: &DiamondTree, t: T) -> T;
}

/// Evaluates the Bourgey-Gatheral forest expansion of total implied variance `Sigma(k, T)`
/// across `log_moneyness` (`k = ln(K / F)`) through perturbative order `order` (`1..=table.max_order()`).
pub fn evaluate_forest_total_variance<T: Real, M: ForwardVarianceDiamondModel<T>>(
    model: &M,
    t: T,
    log_moneyness: &[T],
    order: usize,
    table: &ForestPolynomialTable,
) -> Result<Vec<T>, VolError> {
    if order == 0
        || order > table.max_order
        || !t.all_lanes_finite()
        || t.val() <= 0.0
        || log_moneyness.iter().any(|k| !k.all_lanes_finite())
    {
        return Err(VolError::InvalidInput);
    }

    let m_var = model.total_variance(t);
    if !m_var.all_lanes_finite() || m_var.val() <= 0.0 {
        return Err(VolError::InvalidInput);
    }

    // Evaluate each distinct diamond tree up to `order` once and share across all strikes.
    let mut tree_vals: BTreeMap<DiamondTree, T> = BTreeMap::new();
    for ell in 1..=order {
        if let Some(tmap) = table.trees_at_order(ell) {
            for tree in tmap.keys() {
                let v = model.eval_tree(tree, t);
                if !v.all_lanes_finite() {
                    return Err(VolError::SolverFailed);
                }
                tree_vals.insert(tree.clone(), v);
            }
        }
    }

    let mut mono_vals_by_order: Vec<Vec<(T, &ForestPolynomial)>> = Vec::with_capacity(order);
    for ell in 1..=order {
        let cmap = table
            .coefficients_at_order(ell)
            .ok_or(VolError::InvalidInput)?;
        let mut pairs = Vec::with_capacity(cmap.len());
        for (mono, poly) in cmap {
            let mut prod = T::one();
            for tree in &mono.0 {
                prod *= *tree_vals.get(tree).ok_or(VolError::SolverFailed)?;
            }
            pairs.push((prod, poly));
        }
        mono_vals_by_order.push(pairs);
    }

    let theta = T::one() / m_var;
    let half = T::from_f64(0.5);
    let mut out = Vec::with_capacity(log_moneyness.len());
    for &k in log_moneyness {
        let zeta = half + k * theta;
        let mut sigma = m_var;
        for pairs in &mono_vals_by_order {
            for &(mono_val, poly) in pairs {
                sigma += mono_val * poly.eval_real(zeta, theta);
            }
        }
        out.push(sigma);
    }
    Ok(out)
}

/// Evaluates Black-76 implied volatility `sqrt(Sigma(k, T) / T)` from the Bourgey-Gatheral forest expansion.
pub fn evaluate_forest_implied_vol<T: Real, M: ForwardVarianceDiamondModel<T>>(
    model: &M,
    t: T,
    log_moneyness: &[T],
    order: usize,
    table: &ForestPolynomialTable,
) -> Result<Vec<T>, VolError> {
    let tot_vars = evaluate_forest_total_variance(model, t, log_moneyness, order, table)?;
    let mut vols = Vec::with_capacity(tot_vars.len());
    for w in tot_vars {
        if w.val() <= 0.0 || !w.all_lanes_finite() {
            return Err(VolError::SolverFailed);
        }
        vols.push((w / t).sqrt());
    }
    Ok(vols)
}

// ----------------------------------------------------------------------------
// 3A. 1F / 2F Markovian Bergomi Diamond Model (Exact Bivariate OU Polynomial Solver)
// ----------------------------------------------------------------------------

const OU_POLY_DEG: usize = 6;
const OU_BASIS_LEN: usize = (OU_POLY_DEG + 1) * (OU_POLY_DEG + 2) / 2; // 28
const OU_TIME_GRID: usize = 24;

#[inline]
const fn bi_idx(a: usize, b: usize) -> usize {
    let s = a + b;
    s * (s + 1) / 2 + b
}

#[derive(Clone)]
struct BivPoly<T: Real> {
    c: [T; OU_BASIS_LEN],
}

impl<T: Real> BivPoly<T> {
    #[inline]
    fn zero() -> Self {
        Self {
            c: [T::zero(); OU_BASIS_LEN],
        }
    }

    ///Truncated series of `scale * exp(a1 * x1 + a2 * x2)` up to `a + b <= OU_POLY_DEG`.
    fn exp_linear(scale: T, a1: T, a2: T) -> Self {
        let mut p1 = [T::zero(); OU_POLY_DEG + 1];
        let mut p2 = [T::zero(); OU_POLY_DEG + 1];
        p1[0] = T::one();
        p2[0] = T::one();
        for k in 1..=OU_POLY_DEG {
            p1[k] = p1[k - 1] * a1 / (k as f64);
            p2[k] = p2[k - 1] * a2 / (k as f64);
        }
        let mut out = Self::zero();
        for a in 0..=OU_POLY_DEG {
            for b in 0..=(OU_POLY_DEG - a) {
                out.c[bi_idx(a, b)] = scale * p1[a] * p2[b];
            }
        }
        out
    }

    fn d_x1(&self) -> Self {
        let mut out = Self::zero();
        for a in 1..=OU_POLY_DEG {
            for b in 0..=(OU_POLY_DEG - a) {
                out.c[bi_idx(a - 1, b)] = self.c[bi_idx(a, b)] * (a as f64);
            }
        }
        out
    }

    fn d_x2(&self) -> Self {
        let mut out = Self::zero();
        for a in 0..=OU_POLY_DEG {
            for b in 1..=(OU_POLY_DEG - a) {
                out.c[bi_idx(a, b - 1)] = self.c[bi_idx(a, b)] * (b as f64);
            }
        }
        out
    }

    fn mul_trunc(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for a1 in 0..=OU_POLY_DEG {
            for b1 in 0..=(OU_POLY_DEG - a1) {
                let v1 = self.c[bi_idx(a1, b1)];
                let rem = OU_POLY_DEG - a1 - b1;
                for a2 in 0..=rem {
                    for b2 in 0..=(rem - a2) {
                        out.c[bi_idx(a1 + a2, b1 + b2)] += v1 * rhs.c[bi_idx(a2, b2)];
                    }
                }
            }
        }
        out
    }

    fn add_scaled(&mut self, rhs: &Self, w: f64) {
        for i in 0..OU_BASIS_LEN {
            self.c[i] += rhs.c[i] * w;
        }
    }
}

#[inline]
fn decay_ratio<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.05 {
        let mut p = T::from_f64(1.0 / 17.0);
        for n in (1..=16).rev() {
            p = T::from_f64(1.0 / (n as f64)) - x * p / ((n + 1) as f64);
        }
        p
    } else {
        -(-x).exp_m1() / x
    }
}

fn biv_normal_moments<T: Real>(v11: T, v22: T, v12: T) -> [[T; OU_POLY_DEG + 1]; OU_POLY_DEG + 1] {
    let mut m = [[T::zero(); OU_POLY_DEG + 1]; OU_POLY_DEG + 1];
    m[0][0] = T::one();
    for deg in (2..=OU_POLY_DEG).step_by(2) {
        for a in 0..=deg {
            let b = deg - a;
            if a >= 1 {
                let mut val = T::zero();
                if a >= 2 {
                    val += v11 * m[a - 2][b] * ((a - 1) as f64);
                }
                if b >= 1 {
                    val += v12 * m[a - 1][b - 1] * (b as f64);
                }
                m[a][b] = val;
            } else {
                m[0][b] = v22 * m[0][b - 2] * ((b - 1) as f64);
            }
        }
    }
    m
}

const fn binomial_table() -> [[f64; OU_POLY_DEG + 1]; OU_POLY_DEG + 1] {
    let mut bin = [[0.0; OU_POLY_DEG + 1]; OU_POLY_DEG + 1];
    let mut n = 0;
    while n <= OU_POLY_DEG {
        bin[n][0] = 1.0;
        bin[n][n] = 1.0;
        let mut k = 1;
        while k < n {
            bin[n][k] = bin[n - 1][k - 1] + bin[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    bin
}

/// Exact degree-3+ composite Newton-Cotes / Gregory quadrature weights on `m >= 1` uniform steps.
fn composite_gregory_weights(m: usize) -> Vec<f64> {
    match m {
        0 => vec![0.0],
        1 => vec![0.5, 0.5],
        2 => vec![1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0],
        3 => vec![0.375, 1.125, 1.125, 0.375],
        4 => vec![
            14.0 / 45.0,
            64.0 / 45.0,
            24.0 / 45.0,
            64.0 / 45.0,
            14.0 / 45.0,
        ],
        _ => {
            let mut w = vec![1.0; m + 1];
            w[0] = 3.0 / 8.0;
            w[1] = 7.0 / 6.0;
            w[2] = 23.0 / 24.0;
            w[m - 2] = 23.0 / 24.0;
            w[m - 1] = 7.0 / 6.0;
            w[m] = 3.0 / 8.0;
            w
        }
    }
}

/// 1-Factor / 2-Factor Markovian Bergomi model implementing `ForwardVarianceDiamondModel<T>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bergomi2FDiamondModel<T: Real = f64> {
    pub xi0: T,
    pub omega: T,
    pub theta: T,
    pub k1: T,
    pub k2: T,
    pub rho12: T,
    pub rho_s1: T,
    pub rho_s2: T,
}

impl<T: Real> Bergomi2FDiamondModel<T> {
    /// Constructs a 1-factor Markovian Bergomi model (`theta = 0`).
    pub fn one_factor(xi0: T, omega: T, k1: T, rho: T) -> Self {
        Self {
            xi0,
            omega,
            theta: T::zero(),
            k1,
            k2: k1,
            rho12: T::zero(),
            rho_s1: rho,
            rho_s2: T::zero(),
        }
    }

    fn normalized_weights(&self) -> (T, T) {
        let one_m_th = T::one() - self.theta;
        let norm2 = one_m_th * one_m_th
            + self.theta * self.theta
            + T::from_f64(2.0) * self.rho12 * self.theta * one_m_th;
        let norm = norm2.max_val(T::from_f64(1e-24)).sqrt();
        (self.omega * one_m_th / norm, self.omega * self.theta / norm)
    }

    fn eval_tree_state(&self, tree: &DiamondTree, ctx: &Bergomi2FGridCtx<T>) -> Vec<BivPoly<T>> {
        let n = OU_TIME_GRID;
        match tree {
            DiamondTree::VarianceLeaf => ctx.leaf_m.clone(),
            DiamondTree::SpotDiamond(child) => {
                let child_f = self.eval_tree_state(child, ctx);
                let mut cov_density = Vec::with_capacity(n + 1);
                for s_idx in 0..=n {
                    let dx1 = child_f[s_idx].d_x1();
                    let dx2 = child_f[s_idx].d_x2();
                    let mut comb = BivPoly::zero();
                    for idx in 0..OU_BASIS_LEN {
                        comb.c[idx] = self.rho_s1 * dx1.c[idx] + self.rho_s2 * dx2.c[idx];
                    }
                    cov_density.push(ctx.sqrt_xi_diag[s_idx].mul_trunc(&comb));
                }
                ctx.integrate_conditional(&cov_density)
            }
            DiamondTree::BinaryDiamond(left, right) => {
                let lf = self.eval_tree_state(left, ctx);
                let rf = if left == right {
                    lf.clone()
                } else {
                    self.eval_tree_state(right, ctx)
                };
                let mut cov_density = Vec::with_capacity(n + 1);
                for s_idx in 0..=n {
                    let lx1 = lf[s_idx].d_x1();
                    let lx2 = lf[s_idx].d_x2();
                    let rx1 = rf[s_idx].d_x1();
                    let rx2 = rf[s_idx].d_x2();
                    let p11 = lx1.mul_trunc(&rx1);
                    let p22 = lx2.mul_trunc(&rx2);
                    let p12 = lx1.mul_trunc(&rx2);
                    let p21 = lx2.mul_trunc(&rx1);
                    let mut g = BivPoly::zero();
                    for idx in 0..OU_BASIS_LEN {
                        g.c[idx] = p11.c[idx] + p22.c[idx] + self.rho12 * (p12.c[idx] + p21.c[idx]);
                    }
                    cov_density.push(g);
                }
                ctx.integrate_conditional(&cov_density)
            }
        }
    }
}

struct Bergomi2FGridCtx<T: Real> {
    dt: T,
    e1_pow: Vec<[T; OU_POLY_DEG + 1]>,
    e2_pow: Vec<[T; OU_POLY_DEG + 1]>,
    inc_mom: Vec<[[T; OU_POLY_DEG + 1]; OU_POLY_DEG + 1]>,
    quad_weights: Vec<Vec<f64>>,
    bin: [[f64; OU_POLY_DEG + 1]; OU_POLY_DEG + 1],
    leaf_m: Vec<BivPoly<T>>,
    sqrt_xi_diag: Vec<BivPoly<T>>,
}

impl<T: Real> Bergomi2FGridCtx<T> {
    fn build(model: &Bergomi2FDiamondModel<T>, t: T) -> Self {
        let n = OU_TIME_GRID;
        let dt = t / (n as f64);
        let (w1, w2) = model.normalized_weights();
        let bin = binomial_table();

        let mut e1_step = Vec::with_capacity(n + 1);
        let mut e2_step = Vec::with_capacity(n + 1);
        let mut e1_pow = Vec::with_capacity(n + 1);
        let mut e2_pow = Vec::with_capacity(n + 1);
        let mut v11_t = Vec::with_capacity(n + 1);
        let mut v22_t = Vec::with_capacity(n + 1);
        let mut v12_t = Vec::with_capacity(n + 1);
        let mut inc_mom = Vec::with_capacity(n + 1);
        let mut quad_weights = Vec::with_capacity(n + 1);

        for d in 0..=n {
            let tau = dt * (d as f64);
            let e1 = (-model.k1 * tau).exp();
            let e2 = (-model.k2 * tau).exp();
            e1_step.push(e1);
            e2_step.push(e2);

            let mut p1 = [T::one(); OU_POLY_DEG + 1];
            let mut p2 = [T::one(); OU_POLY_DEG + 1];
            for k in 1..=OU_POLY_DEG {
                p1[k] = p1[k - 1] * e1;
                p2[k] = p2[k - 1] * e2;
            }
            e1_pow.push(p1);
            e2_pow.push(p2);

            let v11 = tau * decay_ratio(model.k1 * tau * 2.0);
            let v22 = tau * decay_ratio(model.k2 * tau * 2.0);
            let v12 = model.rho12 * tau * decay_ratio((model.k1 + model.k2) * tau);
            v11_t.push(v11);
            v22_t.push(v22);
            v12_t.push(v12);
            inc_mom.push(biv_normal_moments(v11, v22, v12));
            quad_weights.push(composite_gregory_weights(d));
        }

        let sqrt_xi0 = model.xi0.sqrt();
        let mut sqrt_xi_diag = Vec::with_capacity(n + 1);
        for ti in 0..=n {
            let var_t = w1 * w1 * v11_t[ti] + w2 * w2 * v22_t[ti] + w1 * w2 * v12_t[ti] * 2.0;
            let scale = sqrt_xi0 * (-var_t * 0.25).exp();
            sqrt_xi_diag.push(BivPoly::exp_linear(scale, w1 * 0.5, w2 * 0.5));
        }

        let mut leaf_m = Vec::with_capacity(n + 1);
        for ti in 0..=n {
            let rem = n - ti;
            if rem == 0 {
                leaf_m.push(BivPoly::zero());
                continue;
            }
            let qw = &quad_weights[rem];
            let mut acc = BivPoly::zero();
            for (off, &w_q) in qw.iter().enumerate() {
                let a1 = w1 * e1_step[off];
                let a2 = w2 * e2_step[off];
                let var_tu = a1 * a1 * v11_t[ti] + a2 * a2 * v22_t[ti] + a1 * a2 * v12_t[ti] * 2.0;
                let scale = model.xi0 * (-var_tu * 0.5).exp();
                let term = BivPoly::exp_linear(scale, a1, a2);
                acc.add_scaled(&term, w_q);
            }
            for v in &mut acc.c {
                *v *= dt;
            }
            leaf_m.push(acc);
        }

        Self {
            dt,
            e1_pow,
            e2_pow,
            inc_mom,
            quad_weights,
            bin,
            leaf_m,
            sqrt_xi_diag,
        }
    }

    fn conditional_expectation(&self, g: &BivPoly<T>, d_steps: usize) -> BivPoly<T> {
        if d_steps == 0 {
            return g.clone();
        }
        let e1p = &self.e1_pow[d_steps];
        let e2p = &self.e2_pow[d_steps];
        let mom = &self.inc_mom[d_steps];
        let mut out = BivPoly::zero();
        for a in 0..=OU_POLY_DEG {
            for b in 0..=(OU_POLY_DEG - a) {
                let coeff = g.c[bi_idx(a, b)];
                for p in 0..=a {
                    let ma = a - p;
                    let ca = self.bin[a][p];
                    for q in 0..=b {
                        let mb = b - q;
                        if (ma + mb) % 2 == 1 {
                            continue;
                        }
                        let comb = ca * self.bin[b][q];
                        out.c[bi_idx(p, q)] += coeff * (e1p[p] * e2p[q] * mom[ma][mb]) * comb;
                    }
                }
            }
        }
        out
    }

    fn integrate_conditional(&self, density: &[BivPoly<T>]) -> Vec<BivPoly<T>> {
        let n = OU_TIME_GRID;
        let mut out = Vec::with_capacity(n + 1);
        for ti in 0..=n {
            let rem = n - ti;
            if rem == 0 {
                out.push(BivPoly::zero());
                continue;
            }
            let qw = &self.quad_weights[rem];
            let mut acc = BivPoly::zero();
            for (off, &w_q) in qw.iter().enumerate() {
                let cond = self.conditional_expectation(&density[ti + off], off);
                acc.add_scaled(&cond, w_q);
            }
            for v in &mut acc.c {
                *v *= self.dt;
            }
            out.push(acc);
        }
        out
    }
}

impl<T: Real> ForwardVarianceDiamondModel<T> for Bergomi2FDiamondModel<T> {
    fn total_variance(&self, t: T) -> T {
        self.xi0 * t
    }

    fn eval_tree(&self, tree: &DiamondTree, t: T) -> T {
        if matches!(tree, DiamondTree::VarianceLeaf) {
            return self.xi0 * t;
        }
        let ctx = Bergomi2FGridCtx::build(self, t);
        let state = self.eval_tree_state(tree, &ctx);
        // At t = 0, (X_{1,0}, X_{2,0}) = (0, 0), which is the constant term (0, 0).
        state[0].c[bi_idx(0, 0)]
    }
}

// ----------------------------------------------------------------------------
// 3B. Rough Bergomi Diamond Model (Singularity-Removed Feynman-Tree Quadrature)
// ----------------------------------------------------------------------------

const GL2_UNIT_NODES: [f64; 2] = [0.21132486540518713, 0.7886751345948129];
const GL2_UNIT_WEIGHTS: [f64; 2] = [0.5, 0.5];

const GL3_UNIT_NODES: [f64; 3] = [0.11270166537925831, 0.5, 0.8872983346207417];
const GL3_UNIT_WEIGHTS: [f64; 3] = [0.2777777777777778, 0.4444444444444444, 0.2777777777777778];

const GL4_UNIT_NODES: [f64; 4] = [
    0.06943184420297371,
    0.33000947820757187,
    0.6699905217924281,
    0.9305681557970263,
];
const GL4_UNIT_WEIGHTS: [f64; 4] = [
    0.17392742256872692,
    0.3260725774312731,
    0.3260725774312731,
    0.17392742256872692,
];

const GL6_UNIT_NODES: [f64; 6] = [
    0.03376524289842399,
    0.16939530676686775,
    0.38069040695840156,
    0.6193095930415985,
    0.8306046932331323,
    0.966234757101576,
];
const GL6_UNIT_WEIGHTS: [f64; 6] = [
    0.08566224618958517,
    0.1803807865240693,
    0.23395696728634552,
    0.23395696728634552,
    0.1803807865240693,
    0.08566224618958517,
];

const GL8_UNIT_NODES: [f64; 8] = [
    0.019855071751231884,
    0.10166676129318663,
    0.2372337950418355,
    0.4082826787521751,
    0.591_717_321_247_825,
    0.7627662049581645,
    0.8983332387068134,
    0.9801449282487681,
];
const GL8_UNIT_WEIGHTS: [f64; 8] = [
    0.05061426814518813,
    0.11119051722668723,
    0.15685332293894364,
    0.181341891689181,
    0.181341891689181,
    0.15685332293894364,
    0.11119051722668723,
    0.05061426814518813,
];

#[derive(Clone, Debug)]
enum FlatNodeKind {
    Spot {
        parent: Option<usize>,
        child: usize,
    },
    Binary {
        parent: Option<usize>,
        left: usize,
        right: usize,
    },
    LeafM {
        parent: usize,
    },
}

#[derive(Clone, Debug)]
struct FlatDiamondPlan {
    nodes: Vec<FlatNodeKind>,
    subtree_var_sources: Vec<Vec<(usize, f64)>>,
    all_var_sources: Vec<(usize, usize, f64)>, // (time_node_idx, birth_node_idx, exponent_p)
}

impl FlatDiamondPlan {
    fn compile(tree: &DiamondTree) -> Self {
        let mut nodes = Vec::new();
        fn build_rec(
            t: &DiamondTree,
            parent: Option<usize>,
            nodes: &mut Vec<FlatNodeKind>,
        ) -> usize {
            let idx = nodes.len();
            match t {
                DiamondTree::VarianceLeaf => {
                    let p = parent.expect("VarianceLeaf inside positive-order tree has a parent");
                    nodes.push(FlatNodeKind::LeafM { parent: p });
                    idx
                }
                DiamondTree::SpotDiamond(c) => {
                    nodes.push(FlatNodeKind::Spot { parent, child: 0 });
                    let c_idx = build_rec(c, Some(idx), nodes);
                    nodes[idx] = FlatNodeKind::Spot {
                        parent,
                        child: c_idx,
                    };
                    idx
                }
                DiamondTree::BinaryDiamond(l, r) => {
                    nodes.push(FlatNodeKind::Binary {
                        parent,
                        left: 0,
                        right: 0,
                    });
                    let l_idx = build_rec(l, Some(idx), nodes);
                    let r_idx = build_rec(r, Some(idx), nodes);
                    nodes[idx] = FlatNodeKind::Binary {
                        parent,
                        left: l_idx,
                        right: r_idx,
                    };
                    idx
                }
            }
        }
        build_rec(tree, None, &mut nodes);

        let n = nodes.len();
        let mut subtree_var_sources = vec![Vec::new(); n];
        let mut all_var_sources = Vec::new();
        for idx in (0..n).rev() {
            match nodes[idx] {
                FlatNodeKind::LeafM { parent } => {
                    subtree_var_sources[idx].push((idx, 1.0));
                    all_var_sources.push((idx, parent, 1.0));
                }
                FlatNodeKind::Spot { child, .. } => {
                    let mut v = subtree_var_sources[child].clone();
                    v.push((idx, 0.5));
                    subtree_var_sources[idx] = v;
                    all_var_sources.push((idx, idx, 0.5));
                }
                FlatNodeKind::Binary { left, right, .. } => {
                    let mut v = subtree_var_sources[left].clone();
                    v.extend_from_slice(&subtree_var_sources[right]);
                    subtree_var_sources[idx] = v;
                }
            }
        }
        Self {
            nodes,
            subtree_var_sources,
            all_var_sources,
        }
    }
}

/// Rough Bergomi forward-variance model `d xi_t(u) / xi_t(u) = eta sqrt(2H) (u - t)^(H - 1/2) dW_t`
/// implementing `ForwardVarianceDiamondModel<T>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoughBergomiDiamondModel<T: Real = f64> {
    pub xi0: T,
    pub eta: T,
    pub rho: T,
    pub hurst: T,
}

impl<T: Real> RoughBergomiDiamondModel<T> {
    #[inline]
    fn kernel_raw(&self, s: T, u: T, eta_sqrt_2h: T, hm_half: T) -> T {
        eta_sqrt_2h * (u - s).max_val(T::from_f64(1e-30)).pow(hm_half)
    }

    /// Computes `int_0^a K(v, t1) * K(v, t2) dv` for `0 <= a <= min(t1, t2)` with exact singularity removal.
    fn kernel_cov_integral(&self, a: T, t1: T, t2: T, use_gl2: bool) -> T {
        if a.val() <= 0.0 {
            return T::zero();
        }
        let h2 = self.hurst * 2.0;
        let eta2 = self.eta * self.eta;
        if (t1 - t2).val().abs() <= 1e-15 {
            let rem = (t1 - a).max_val(T::zero());
            let rem_pow = if rem.val() <= 1e-30 {
                T::zero()
            } else {
                rem.pow(h2)
            };
            return eta2 * (t1.pow(h2) - rem_pow);
        }
        let (ta, tb) = if t1.val() <= t2.val() {
            (t1, t2)
        } else {
            (t2, t1)
        };
        let hp_half = self.hurst + 0.5;
        let hm_half = self.hurst - 0.5;
        let inv_hp = T::one() / hp_half;
        let rem = (ta - a).max_val(T::zero());
        let a0 = if rem.val() <= 1e-30 {
            T::zero()
        } else {
            rem.pow(hp_half)
        };
        let a1 = ta.pow(hp_half);
        let span = a1 - a0;
        let diff_tb_ta = tb - ta;
        let (nodes, weights): (&[f64], &[f64]) = if use_gl2 {
            (&GL2_UNIT_NODES, &GL2_UNIT_WEIGHTS)
        } else {
            (&GL4_UNIT_NODES, &GL4_UNIT_WEIGHTS)
        };
        let mut quad = T::zero();
        for (&z, &wz) in nodes.iter().zip(weights.iter()) {
            let w_val = (a0 + span * z).max_val(T::from_f64(1e-30)).pow(inv_hp);
            quad += (diff_tb_ta + w_val).pow(hm_half) * wz;
        }
        eta2 * h2 * (span * inv_hp) * quad
    }
}

impl<T: Real> ForwardVarianceDiamondModel<T> for RoughBergomiDiamondModel<T> {
    fn total_variance(&self, t: T) -> T {
        self.xi0 * t
    }

    fn eval_tree(&self, tree: &DiamondTree, t: T) -> T {
        let ord = tree.order();
        if ord == 0 {
            return self.xi0 * t;
        }
        let plan = FlatDiamondPlan::compile(tree);
        let n_vars = plan.nodes.len();
        let (znodes, zweights): (&[f64], &[f64]) = match ord {
            1 => (&GL8_UNIT_NODES, &GL8_UNIT_WEIGHTS),
            2 => (&GL6_UNIT_NODES, &GL6_UNIT_WEIGHTS),
            3 | 4 => (&GL4_UNIT_NODES, &GL4_UNIT_WEIGHTS),
            _ => (&GL3_UNIT_NODES, &GL3_UNIT_WEIGHTS),
        };
        let use_gl2_cov = ord >= 5;

        let (m_leaves, x_leaves) = tree.leaves();
        let base_xi_prefactor = self.xi0.powf(m_leaves as f64 + 0.5 * (x_leaves as f64));
        let hp_half = self.hurst + 0.5;
        let hm_half = self.hurst - 0.5;
        let inv_hp = T::one() / hp_half;
        let eta_sqrt_2h = self.eta * (self.hurst * 2.0).sqrt();

        // Precompute z^(1 / (H + 1/2)) and z^(1 / (H + 1/2) - 1) / (H + 1/2) so each
        // interval [lo, T] removes the (u - lo)^(H - 1/2) singularity identically!
        // Specifically, for u = lo + (T - lo) * z^(1 / (H + 1/2)):
        // du = (T - lo) * (1 / (H + 1/2)) * z^(1/(H + 1/2) - 1) dz.
        let mut z_pow_inv_hp = Vec::with_capacity(znodes.len());
        let mut z_jac_factor = Vec::with_capacity(znodes.len());
        let jac_exp = inv_hp - T::one();
        for (&z, &w) in znodes.iter().zip(zweights.iter()) {
            let z_t = T::from_f64(z);
            z_pow_inv_hp.push(z_t.pow(inv_hp));
            z_jac_factor.push(z_t.pow(jac_exp) * inv_hp * w);
        }

        let mut times = vec![T::zero(); n_vars];

        #[allow(clippy::too_many_arguments)]
        fn integrate_rec<T: Real>(
            idx: usize,
            n_vars: usize,
            plan: &FlatDiamondPlan,
            model: &RoughBergomiDiamondModel<T>,
            t_mat: T,
            eta_sqrt_2h: T,
            hm_half: T,
            z_pow_inv_hp: &[T],
            z_jac_factor: &[T],
            use_gl2_cov: bool,
            times: &mut [T],
        ) -> T {
            if idx == n_vars {
                let mut prod = T::one();
                for (v_idx, kind) in plan.nodes.iter().enumerate() {
                    let sv = times[v_idx];
                    match *kind {
                        FlatNodeKind::LeafM { .. } => {}
                        FlatNodeKind::Spot { child, .. } => {
                            let mut ksum = T::zero();
                            for &(src_idx, p_q) in &plan.subtree_var_sources[child] {
                                ksum += model.kernel_raw(sv, times[src_idx], eta_sqrt_2h, hm_half)
                                    * p_q;
                            }
                            prod *= model.rho * ksum;
                        }
                        FlatNodeKind::Binary { left, right, .. } => {
                            let mut lsum = T::zero();
                            for &(src_idx, p_q) in &plan.subtree_var_sources[left] {
                                lsum += model.kernel_raw(sv, times[src_idx], eta_sqrt_2h, hm_half)
                                    * p_q;
                            }
                            let rsum = if left == right {
                                lsum
                            } else {
                                let mut s = T::zero();
                                for &(src_idx, p_q) in &plan.subtree_var_sources[right] {
                                    s += model.kernel_raw(sv, times[src_idx], eta_sqrt_2h, hm_half)
                                        * p_q;
                                }
                                s
                            };
                            prod *= lsum * rsum;
                        }
                    }
                }
                let mut exponent = T::zero();
                let sources = &plan.all_var_sources;
                for i in 0..sources.len() {
                    let (ti_idx, bi_idx, pi) = sources[i];
                    let ti = times[ti_idx];
                    let bi = times[bi_idx];
                    let cov_ii = model.kernel_cov_integral(bi, ti, ti, use_gl2_cov);
                    exponent += cov_ii * (0.5 * (pi * pi - pi));
                    for &(tj_idx, bj_idx, pj) in sources.iter().skip(i + 1) {
                        let tj = times[tj_idx];
                        let bj = times[bj_idx];
                        let b_min = bi.min_val(bj);
                        let cov_ij = model.kernel_cov_integral(b_min, ti, tj, use_gl2_cov);
                        exponent += cov_ij * (pi * pj);
                    }
                }
                return prod * exponent.exp();
            }

            let lo = match plan.nodes[idx] {
                FlatNodeKind::Spot { parent: None, .. }
                | FlatNodeKind::Binary { parent: None, .. } => T::zero(),
                FlatNodeKind::Spot {
                    parent: Some(p), ..
                }
                | FlatNodeKind::Binary {
                    parent: Some(p), ..
                }
                | FlatNodeKind::LeafM { parent: p } => times[p],
            };
            let span = t_mat - lo;
            if span.val() <= 1e-30 {
                return T::zero();
            }
            let mut acc = T::zero();
            for q in 0..z_pow_inv_hp.len() {
                times[idx] = lo + span * z_pow_inv_hp[q];
                let sub = integrate_rec(
                    idx + 1,
                    n_vars,
                    plan,
                    model,
                    t_mat,
                    eta_sqrt_2h,
                    hm_half,
                    z_pow_inv_hp,
                    z_jac_factor,
                    use_gl2_cov,
                    times,
                );
                acc += sub * (span * z_jac_factor[q]);
            }
            acc
        }

        base_xi_prefactor
            * integrate_rec(
                0,
                n_vars,
                &plan,
                self,
                t,
                eta_sqrt_2h,
                hm_half,
                &z_pow_inv_hp,
                &z_jac_factor,
                use_gl2_cov,
                &mut times,
            )
    }
}

// ============================================================================
// 4. Order-5 Magic-Strike Variance, Gamma & Power Swap Fixed Points
// ============================================================================

/// Attainable swap contract selector for Bourgey & Gatheral's magic-strike fixed-point map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MagicSwapKind<T: Real = f64> {
    /// Total variance swap `M = E[int_0^T V_t dt]` (`p = 0`, stencil centered at `-x / 2`).
    VarianceSwap,
    /// Total gamma swap `G = E[int_0^T (S_t / F_0) V_t dt]` (`p = 1`, stencil centered at `+x / 2`).
    GammaSwap,
    /// Implied power variance `W_p` (`p in [0, 1]`, stencil centered at `(p - 1/2) * x`).
    PowerSwap(T),
}

/// Solver tolerances for the primal magic-strike fixed-point iteration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagicSwapConfig {
    pub tol: f64,
    pub max_iter: usize,
    pub relax: f64,
}

impl Default for MagicSwapConfig {
    fn default() -> Self {
        Self {
            tol: 1e-13,
            max_iter: 300,
            relax: 0.8,
        }
    }
}

#[inline]
fn extract_power_param<T: Real>(kind: MagicSwapKind<T>) -> Result<T, VolError> {
    match kind {
        MagicSwapKind::VarianceSwap => Ok(T::zero()),
        MagicSwapKind::GammaSwap => Ok(T::one()),
        MagicSwapKind::PowerSwap(p) => {
            if !p.all_lanes_finite() || !(0.0..=1.0).contains(&p.val()) {
                return Err(VolError::InvalidInput);
            }
            Ok(p)
        }
    }
}

/// Evaluates the Bourgey-Gatheral normalized magic-strike fixed-point map `Phi_p^(order)(x; f)`
/// (`order in 1..=5`) for any total-implied-variance smile `tot_impvar(k) = sigma_BS^2(k, T) * T`.
pub fn magic_strike_fixed_point_map<T: Real, F: Fn(T) -> T>(
    x: T,
    tot_impvar: &F,
    kind: MagicSwapKind<T>,
    order: usize,
) -> Result<T, VolError> {
    if !(1..=5).contains(&order) || !x.all_lanes_finite() || x.val() <= 0.0 {
        return Err(VolError::InvalidInput);
    }
    let p = extract_power_param(kind)?;
    let half = T::from_f64(0.5);
    let center = (p - half) * x;
    let d0 = tot_impvar(center);
    if !d0.all_lanes_finite() {
        return Err(VolError::SolverFailed);
    }
    if order == 1 {
        return Ok(d0);
    }

    let h = x.sqrt();
    let f_p1 = tot_impvar(center + h);
    let f_m1 = tot_impvar(center - h);
    if !f_p1.all_lanes_finite() || !f_m1.all_lanes_finite() {
        return Err(VolError::SolverFailed);
    }
    let d1 = (f_p1 - f_m1) / (h * 2.0);
    let d2 = (f_p1 + f_m1 - d0 * 2.0) / (x * 2.0);

    let lambda_p = p * (p - T::one()) * 0.5;
    let q = p * 2.0 - T::one();
    let omega = lambda_p * x;
    let one_plus_omega = T::one() + omega;

    let d1_2 = d1 * d1;
    let p2 = d0 + x * d2 + one_plus_omega * d1_2 * 0.5;
    if order == 2 {
        return Ok(p2);
    }

    let d1_3 = d1_2 * d1;
    let p3 = p2 + q * (x * d2 * d1 + one_plus_omega * d1_3 * 0.25);
    if order == 3 {
        return Ok(p3);
    }

    let h2 = h * 2.0;
    let f_p2 = tot_impvar(center + h2);
    let f_m2 = tot_impvar(center - h2);
    if !f_p2.all_lanes_finite() || !f_m2.all_lanes_finite() {
        return Err(VolError::SolverFailed);
    }
    let d3 = (f_p2 - f_p1 * 2.0 + f_m1 * 2.0 - f_m2) / (x * h * 12.0);
    // Exact Bourgey-Gatheral unit-stencil normalization: denominator is 12 * spacing^2 = 12 * x.
    let d4 = (f_p2 - f_p1 * 4.0 - f_m1 * 4.0 + f_m2 + d0 * 6.0) / (x * 12.0);

    let d1_4 = d1_2 * d1_2;
    let d2_2 = d2 * d2;
    let omega2 = omega * omega;
    let p4 = p3
        + x * d4
        + (omega * 2.0 + 5.0) * x * d3 * d1
        + (omega + 2.0) * x * d2_2
        + (x * 0.75 + omega * 10.5 + omega2 + 2.5) * d2 * d1_2
        + (lambda_p * 11.0 + (lambda_p * 10.0 + 1.0) * omega + 1.0) * d1_4 * 0.125;
    if order == 4 {
        return Ok(p4);
    }

    let d1_5 = d1_4 * d1;
    let p5 = p4
        + q * (x * d4 * d1 * 2.5
            + x * x * d3 * d2 * 5.0
            + (omega * 4.5 + 10.5) * x * d3 * d1_2
            + (omega * 4.5 + 10.0) * x * d2_2 * d1
            + (x * 0.5 + omega * 12.0 + omega2 * 1.5 + 4.5) * d2 * d1_3
            + (lambda_p * 17.0 + (lambda_p * 14.0 + 1.0) * omega + 1.0) * d1_5 * 0.0625);
    Ok(p5)
}

fn solve_primal_magic_fixed_point<F: Fn(f64) -> f64>(
    f_val: &F,
    p_val: f64,
    order: usize,
    seed: f64,
    cfg: &MagicSwapConfig,
) -> Result<f64, VolError> {
    let kind_val = MagicSwapKind::PowerSwap(p_val);
    let mut y = seed.ln();
    let mut damping = cfg.relax.clamp(0.05, 1.0);
    let mut converged_x = None;

    for _ in 0..cfg.max_iter {
        let x = y.exp();
        let cand = match magic_strike_fixed_point_map(x, f_val, kind_val, order) {
            Ok(v) if v.is_finite() && v > 0.0 => v,
            _ => {
                damping *= 0.5;
                if damping < 1e-4 {
                    break;
                }
                continue;
            }
        };
        let y_new = (1.0 - damping) * y + damping * cand.ln();
        let x_new = y_new.exp();
        if !x_new.is_finite() || x_new <= 0.0 {
            damping *= 0.5;
            if damping < 1e-4 {
                break;
            }
            continue;
        }
        if (x_new - x).abs() <= cfg.tol * (1.0 + x_new) {
            converged_x = Some(x_new);
            break;
        }
        y = y_new;
    }

    let mut x_curr = converged_x.unwrap_or_else(|| y.exp());
    // Polish with damped secant steps on R(x) = x - Phi_p^(order)(x) to machine precision.
    let res_fn = |xv: f64| -> Option<f64> {
        let phi = magic_strike_fixed_point_map(xv, f_val, kind_val, order).ok()?;
        (phi.is_finite() && phi > 0.0).then_some(xv - phi)
    };
    let mut x_prev = x_curr * (1.0 - 1e-6);
    if let (Some(mut r_prev), Some(mut r_curr)) = (res_fn(x_prev), res_fn(x_curr)) {
        for _ in 0..20 {
            if r_curr.abs() <= 1e-15 * (1.0 + x_curr) {
                break;
            }
            let denom = r_curr - r_prev;
            if denom.abs() <= 1e-30 {
                break;
            }
            let step = r_curr * (x_curr - x_prev) / denom;
            let cand = x_curr - step.clamp(-0.5 * x_curr, 0.5 * x_curr);
            if cand <= 0.0 || !cand.is_finite() {
                break;
            }
            let Some(r_next) = res_fn(cand) else {
                break;
            };
            x_prev = x_curr;
            r_prev = r_curr;
            x_curr = cand;
            r_curr = r_next;
        }
    }

    let final_res = res_fn(x_curr).ok_or(VolError::SolverFailed)?;
    if !x_curr.is_finite() || x_curr <= 0.0 || final_res.abs() > 1e-9 * (1.0 + x_curr) {
        return Err(VolError::SolverFailed);
    }
    Ok(x_curr)
}

/// Solves `x* = Phi_p^(order)(x*; tot_impvar)` (`order in 1..=5`) in primal `f64`
/// and lifts `x*` to `T: Real` in a single step via `ql_ad::try_ift_lift_1d`.
pub fn solve_magic_strike_swap<T: Real, F: Fn(T) -> T>(
    tot_impvar: F,
    kind: MagicSwapKind<T>,
    order: usize,
    atm_guess: f64,
) -> Result<T, VolError> {
    solve_magic_strike_swap_with_config(
        tot_impvar,
        kind,
        order,
        atm_guess,
        &MagicSwapConfig::default(),
    )
}

/// Configurable variant of [`solve_magic_strike_swap`].
pub fn solve_magic_strike_swap_with_config<T: Real, F: Fn(T) -> T>(
    tot_impvar: F,
    kind: MagicSwapKind<T>,
    order: usize,
    atm_guess: f64,
    cfg: &MagicSwapConfig,
) -> Result<T, VolError> {
    if !(1..=5).contains(&order)
        || !atm_guess.is_finite()
        || atm_guess <= 0.0
        || !cfg.tol.is_finite()
        || cfg.tol <= 0.0
        || cfg.max_iter == 0
    {
        return Err(VolError::InvalidInput);
    }
    let p = extract_power_param(kind)?;
    let p_val = p.val();
    let f_val = |k: f64| tot_impvar(T::from_f64(k)).val();

    // Order continuation (1 -> ... -> order) stabilizes higher-order gamma/power fixed points.
    let mut seed = atm_guess;
    if p_val > 0.0 && order > 1 {
        for sub_ord in 1..order {
            if let Ok(x_sub) = solve_primal_magic_fixed_point(&f_val, p_val, sub_ord, seed, cfg) {
                seed = x_sub;
            }
        }
    }
    let x_star = solve_primal_magic_fixed_point(&f_val, p_val, order, seed, cfg)?;

    // Evaluate R_x (retaining full parameter AD tangents in `T` for exact mixed Hessian R_{x,theta})
    // via 4-point O(h^4) central stencil and scalar curvature R_{xx} via 7-point O(h^6) central stencil.
    let eval_res_t = |xv: T| -> Result<T, VolError> {
        let phi =
            magic_strike_fixed_point_map(xv, &tot_impvar, MagicSwapKind::PowerSwap(p), order)?;
        Ok(xv - phi)
    };

    let hx = 2e-3 * x_star;
    let r_p2 = eval_res_t(T::from_f64(x_star + 2.0 * hx))?;
    let r_p1 = eval_res_t(T::from_f64(x_star + hx))?;
    let r_m1 = eval_res_t(T::from_f64(x_star - hx))?;
    let r_m2 = eval_res_t(T::from_f64(x_star - 2.0 * hx))?;
    let f_x = (-r_p2 + r_p1 * 8.0 - r_m1 * 8.0 + r_m2) / (12.0 * hx);

    let hxx = 1e-2 * x_star;
    let res_val = |xv: f64| -> Result<f64, VolError> {
        let phi = magic_strike_fixed_point_map(xv, &f_val, MagicSwapKind::PowerSwap(p_val), order)?;
        Ok(xv - phi)
    };
    let v0 = res_val(x_star)?;
    let vp1 = res_val(x_star + hxx)?;
    let vm1 = res_val(x_star - hxx)?;
    let vp2 = res_val(x_star + 2.0 * hxx)?;
    let vm2 = res_val(x_star - 2.0 * hxx)?;
    let vp3 = res_val(x_star + 3.0 * hxx)?;
    let vm3 = res_val(x_star - 3.0 * hxx)?;
    let f_xx = (2.0 * (vp3 + vm3) - 27.0 * (vp2 + vm2) + 270.0 * (vp1 + vm1) - 490.0 * v0)
        / (180.0 * hxx * hxx);

    let mut eval_err = None;
    let lifted = try_ift_lift_1d(
        x_star,
        |x| match eval_res_t(x) {
            Ok(r) => r,
            Err(e) => {
                eval_err = Some(e);
                T::from_f64(f64::NAN)
            }
        },
        f_x,
        f_xx,
    )
    .map_err(|_| eval_err.unwrap_or(VolError::SolverFailed))?;

    Ok(lifted)
}

// ============================================================================
// 5. Arbitrage-Free Shifted ZABR Exact ODE & Implicit Dupire M-Matrix PDE
// ============================================================================

/// Parameters for the displaced ZABR stochastic volatility model:
/// `dS_t = (S_t + shift)^beta * z_t * dW_t`, `dz_t = nu * z_t^gamma * dZ_t`, `z_0 = alpha`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZabrFullParams<T: Real = f64> {
    pub alpha: T,
    pub beta: T,
    pub nu: T,
    pub rho: T,
    pub gamma: T,
    pub shift: T,
}

/// Output of [`solve_zabr_dupire_smile`] across requested strikes and the underlying Dupire grid.
#[derive(Clone, Debug, PartialEq)]
pub struct ZabrDupireResult<T: Real = f64> {
    pub strikes: Vec<T>,
    pub undiscounted_calls: Vec<T>,
    pub normal_vols: Vec<T>,
    pub shifted_black_vols: Vec<T>,
    pub effective_local_vols: Vec<T>,
    pub ode_normal_vols: Vec<T>,
    pub grid_strikes: Vec<T>,
    pub grid_calls: Vec<T>,
    pub grid_densities: Vec<T>,
    pub min_butterfly_second_diff: T,
}

fn validate_zabr_inputs<T: Real>(params: &ZabrFullParams<T>, forward: T) -> Result<(), VolError> {
    if [
        params.alpha,
        params.beta,
        params.nu,
        params.rho,
        params.gamma,
        params.shift,
        forward,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        return Err(VolError::InvalidInput);
    }
    if params.alpha.val() <= 0.0
        || !(0.0..=1.0).contains(&params.beta.val())
        || params.nu.val() < 0.0
        || params.rho.val().abs() >= 1.0
        || params.gamma.val() < 0.0
        || (forward + params.shift).val() <= 0.0
    {
        return Err(VolError::InvalidInput);
    }
    Ok(())
}

/// Smooth CEV chord integral `int_{k_shift}^{f_shift} s^(-beta) ds` free of `beta -> 1` and `k -> f` cancellation.
#[inline]
fn cev_integral_chord<T: Real>(f_shift: T, k_shift: T, beta: T) -> T {
    let diff = f_shift - k_shift;
    let h = diff / k_shift;
    let log_fk = if h.val().abs() <= 1e-3 {
        h.ln_1p()
    } else {
        (f_shift / k_shift).ln()
    };
    let one_m_b = T::one() - beta;
    let x = one_m_b * log_fk;
    let exprel = if x.val().abs() <= 0.05 {
        let mut p = T::one();
        for n in (2..=17).rev() {
            p = T::one() + x * p / (n as f64);
        }
        p
    } else {
        x.exp_m1() / x
    };
    k_shift.pow(one_m_b) * log_fk * exprel
}

/// Andreasen-Huge ZABR ODE right-hand side `dx / dtau = F(tau, x)` in normalized variables
/// `tau = (1 / alpha) * int_{K+d}^{F+d} s^(-beta) ds` and `eps = nu * alpha^(gamma - 1)`.
#[inline]
fn zabr_ode_rhs<T: Real>(tau: T, x: T, eps: T, rho: T, gamma: T) -> T {
    let gm2 = gamma - 2.0;
    let om_g = T::one() - gamma;
    let q = gm2 * eps * tau;
    let p = om_g * eps;
    let a = T::one() + rho * q * 2.0 + q * q;
    let b = p * (rho + q) * 2.0;
    let c = p * p;
    let disc = (b * b * x * x - a * (c * x * x - T::one()) * 4.0).max_val(T::from_f64(1e-28));
    (-b * x + disc.sqrt()) / (a * 2.0)
}

#[inline]
fn rk4_zabr_segment<T: Real>(
    tau0: T,
    tau1: T,
    mut x: T,
    eps: T,
    rho: T,
    gamma: T,
    substeps: usize,
) -> T {
    let dt = (tau1 - tau0) / (substeps as f64);
    let mut t = tau0;
    for _ in 0..substeps {
        let half_dt = dt * 0.5;
        let k1 = zabr_ode_rhs(t, x, eps, rho, gamma);
        let k2 = zabr_ode_rhs(t + half_dt, x + k1 * half_dt, eps, rho, gamma);
        let k3 = zabr_ode_rhs(t + half_dt, x + k2 * half_dt, eps, rho, gamma);
        let k4 = zabr_ode_rhs(t + dt, x + k3 * dt, eps, rho, gamma);
        x += (k1 + (k2 + k3) * 2.0 + k4) * (dt / 6.0);
        t += dt;
    }
    x
}

type ZabrOdeStrip<T> = (Vec<T>, Vec<T>, Vec<T>);

/// Integrates the ZABR ODE across an arbitrary slice of strikes, returning `(x(K), v_loc(K), sigma_N_ode(K))`.
fn solve_zabr_ode_strip<T: Real>(
    params: &ZabrFullParams<T>,
    forward: T,
    strikes: &[T],
) -> Result<ZabrOdeStrip<T>, VolError> {
    validate_zabr_inputs(params, forward)?;
    let n = strikes.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let f_shift = forward + params.shift;
    let mut taus = Vec::with_capacity(n);
    let mut k_shifts = Vec::with_capacity(n);
    for &k in strikes {
        if !k.all_lanes_finite() {
            return Err(VolError::InvalidInput);
        }
        let ks = k + params.shift;
        if ks.val() <= 0.0 {
            return Err(VolError::InvalidInput);
        }
        k_shifts.push(ks);
        taus.push(cev_integral_chord(f_shift, ks, params.beta) / params.alpha);
    }

    let eps = params.nu * params.alpha.pow(params.gamma - T::one());
    let gamma_is_one =
        (params.gamma.val() - 1.0).abs() <= 1e-12 && !params.gamma.has_nonzero_derivative_lanes();

    let mut x_vals = vec![T::zero(); n];
    let mut loc_vols = Vec::with_capacity(n);
    let mut ode_nvols = Vec::with_capacity(n);

    if gamma_is_one {
        for i in 0..n {
            let tau = taus[i];
            let z = eps * tau;
            let z_over_chi = normal_sabr_z_over_chi(z, params.rho);
            x_vals[i] = tau / z_over_chi;
            let j = (T::one() - params.rho * z * 2.0 + z * z)
                .max_val(T::from_f64(1e-28))
                .sqrt();
            loc_vols.push(params.alpha * k_shifts[i].pow(params.beta) * j);
        }
    } else {
        // Sort indices by primal `tau.val()` so we march monotonically outward from `tau = 0` (`K = F`)
        // in both positive (`K < F`) and negative (`K > F`) directions, sharing state across strikes.
        let mut order_idx: Vec<usize> = (0..n).collect();
        order_idx.sort_by(|&a, &b| taus[a].val().total_cmp(&taus[b].val()));
        let split = order_idx.partition_point(|&idx| taus[idx].val() < 0.0);

        // Positive tau branch (`tau >= 0`, ascending from 0.0)
        let mut tau_prev = T::zero();
        let mut x_prev = T::zero();
        for &idx in &order_idx[split..] {
            let tau_target = taus[idx];
            let span = (tau_target.val() - tau_prev.val()).abs();
            let substeps = ((span * eps.val().max(0.25) * 16.0).ceil() as usize).clamp(8, 96);
            let x_cur = rk4_zabr_segment(
                tau_prev,
                tau_target,
                x_prev,
                eps,
                params.rho,
                params.gamma,
                substeps,
            );
            x_vals[idx] = x_cur;
            tau_prev = tau_target;
            x_prev = x_cur;
        }

        // Negative tau branch (`tau < 0`, descending from 0.0)
        tau_prev = T::zero();
        x_prev = T::zero();
        for &idx in order_idx[..split].iter().rev() {
            let tau_target = taus[idx];
            let span = (tau_target.val() - tau_prev.val()).abs();
            let substeps = ((span * eps.val().max(0.25) * 16.0).ceil() as usize).clamp(8, 96);
            let x_cur = rk4_zabr_segment(
                tau_prev,
                tau_target,
                x_prev,
                eps,
                params.rho,
                params.gamma,
                substeps,
            );
            x_vals[idx] = x_cur;
            tau_prev = tau_target;
            x_prev = x_cur;
        }

        for i in 0..n {
            let f_rhs = zabr_ode_rhs(taus[i], x_vals[i], eps, params.rho, params.gamma);
            loc_vols.push(params.alpha * k_shifts[i].pow(params.beta) / f_rhs);
        }
    }

    let atm_nvol = params.alpha * f_shift.pow(params.beta);
    for i in 0..n {
        let fk_diff = forward - strikes[i];
        let nvol = if fk_diff.val().abs() <= 1e-12 * f_shift.val().max(1.0)
            && !fk_diff.has_nonzero_derivative_lanes()
        {
            atm_nvol
        } else if fk_diff.val().abs() <= 1e-7 * f_shift.val().max(1.0) {
            // Smooth removable-singularity series around K -> F:
            // x(tau) = tau + 1/2 * F_tau(0, 0) * tau^2 + ..., with F_tau(0,0) = -rho * eps.
            let tau = taus[i];
            let chord_nvol = fk_diff / tau;
            let z = eps * tau;
            if gamma_is_one {
                chord_nvol * normal_sabr_z_over_chi(z, params.rho)
            } else {
                // Direct second-order RK4 ratio (fk_diff / tau) * (tau / x) when tau != 0, else atm_nvol.
                if tau.val().abs() <= 1e-15 {
                    atm_nvol
                } else {
                    fk_diff / x_vals[i]
                }
            }
        } else {
            fk_diff / x_vals[i]
        };
        ode_nvols.push(nvol);
    }

    Ok((x_vals, loc_vols, ode_nvols))
}

/// Evaluates the exact Andreasen-Huge ZABR effective local normal volatility across `strikes`.
pub fn zabr_effective_local_vol<T: Real>(
    params: &ZabrFullParams<T>,
    forward: T,
    strikes: &[T],
) -> Result<Vec<T>, VolError> {
    if strikes.is_empty() {
        return Err(VolError::InvalidInput);
    }
    let (_, loc_vols, _) = solve_zabr_ode_strip(params, forward, strikes)?;
    Ok(loc_vols)
}

fn primal_implied_normal_vol(
    forward: f64,
    strike: f64,
    expiry: f64,
    otm_price: f64,
    is_call: bool,
) -> Result<f64, VolError> {
    if otm_price <= 0.0 {
        return Err(VolError::SolverFailed);
    }
    let mut sigma = if let Some(v) = ImpliedNormalVolatility::builder()
        .forward(forward)
        .strike(strike)
        .expiry(expiry)
        .option_price(otm_price)
        .is_call(is_call)
        .build()
        .and_then(|x| x.calculate::<DefaultSpecialFn>())
        && v.is_finite()
        && v > 0.0
    {
        v
    } else {
        let lo = 1e-12_f64;
        let mut hi = ((otm_price + (forward - strike).abs()) * 4.0 / expiry.sqrt()).max(1e-2);
        for _ in 0..32 {
            if bachelier_price(forward, strike, hi, expiry, 1.0, is_call) > otm_price {
                break;
            }
            hi *= 2.0;
        }
        brent_solve(
            |v| bachelier_price(forward, strike, v, expiry, 1.0, is_call) - otm_price,
            lo,
            hi,
            1e-15,
            120,
        )
        .map_err(|_| VolError::SolverFailed)?
    };
    // Polish `sigma` to machine precision (~1e-16) so Dual2 IFT evaluates `vega`/`volga` at exact root.
    let sq = expiry.sqrt();
    for _ in 0..3 {
        let err = bachelier_price(forward, strike, sigma, expiry, 1.0, is_call) - otm_price;
        let d = (forward - strike) / (sigma * sq);
        let vega = sq * d.norm_pdf();
        if vega <= 1e-24 {
            break;
        }
        let next = sigma - err / vega;
        if next > 0.0 && next.is_finite() {
            sigma = next;
        }
    }
    Ok(sigma)
}

fn lift_bachelier_otm_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    otm_price: T,
    is_call: bool,
) -> Result<T, VolError> {
    let sigma = primal_implied_normal_vol(
        forward.val(),
        strike.val(),
        expiry.val(),
        otm_price.val(),
        is_call,
    )?;
    let ss = T::from_f64(sigma);
    let sq = expiry.sqrt();
    let d = (forward - strike) / (ss * sq);
    let vega = sq * d.norm_pdf();
    let volga = (vega * d * d / ss).val();
    try_ift_lift_1d(
        sigma,
        |v| bachelier_price(forward, strike, v, expiry, T::one(), is_call) - otm_price,
        vega,
        volga,
    )
    .map_err(|_| VolError::SolverFailed)
}

fn primal_implied_black_vol(
    forward: f64,
    strike: f64,
    expiry: f64,
    otm_price: f64,
    is_call: bool,
) -> Result<f64, VolError> {
    if otm_price <= 0.0 {
        return Err(VolError::SolverFailed);
    }
    let mut sigma = if let Some(v) = ImpliedBlackVolatility::builder()
        .forward(forward)
        .strike(strike)
        .expiry(expiry)
        .option_price(otm_price)
        .is_call(is_call)
        .build()
        .and_then(|x| x.calculate::<DefaultSpecialFn>())
        && v.is_finite()
        && v > 0.0
    {
        v
    } else {
        let lo = 1e-12_f64;
        let mut hi = 4.0 / expiry.sqrt().max(1e-2);
        for _ in 0..32 {
            if black76_undiscounted(forward, strike, hi, expiry, is_call) > otm_price {
                break;
            }
            hi *= 2.0;
        }
        brent_solve(
            |v| black76_undiscounted(forward, strike, v, expiry, is_call) - otm_price,
            lo,
            hi,
            1e-15,
            120,
        )
        .map_err(|_| VolError::SolverFailed)?
    };
    let sq = expiry.sqrt();
    let log_fk = (forward / strike).ln();
    for _ in 0..3 {
        let err = black76_undiscounted(forward, strike, sigma, expiry, is_call) - otm_price;
        let d1 = (log_fk + 0.5 * sigma * sigma * expiry) / (sigma * sq);
        let vega = forward * d1.norm_pdf() * sq;
        if vega <= 1e-24 {
            break;
        }
        let next = sigma - err / vega;
        if next > 0.0 && next.is_finite() {
            sigma = next;
        }
    }
    Ok(sigma)
}

fn lift_shifted_black_otm_vol<T: Real>(
    f_shift: T,
    k_shift: T,
    expiry: T,
    otm_price: T,
    is_call: bool,
) -> Result<T, VolError> {
    let sigma = primal_implied_black_vol(
        f_shift.val(),
        k_shift.val(),
        expiry.val(),
        otm_price.val(),
        is_call,
    )?;
    let ss = T::from_f64(sigma);
    let sq = expiry.sqrt();
    let d1 = ((f_shift / k_shift).ln() + T::from_f64(0.5) * ss * ss * expiry) / (ss * sq);
    let vega = f_shift * d1.norm_pdf() * sq;
    let volga = (vega * d1 * (d1 - ss * sq) / ss).val();
    try_ift_lift_1d(
        sigma,
        |v| black76_undiscounted(f_shift, k_shift, v, expiry, is_call) - otm_price,
        vega,
        volga,
    )
    .map_err(|_| VolError::SolverFailed)
}

/// Solves the arbitrage-free ZABR smile via exact ZABR ODE local volatility and the implicit
/// 1-step Dupire M-matrix tridiagonal system `(I - T * L) V = T * L * (F - K)_+`
/// (`C_i = (F - K_i)_+ + V_i`, `V_0 = V_{G-1} = 0`), lifting implied Bachelier normal and
/// shifted Black-76 volatilities in one step via `ql_ad::try_ift_lift_1d`.
pub fn solve_zabr_dupire_smile<T: Real>(
    params: &ZabrFullParams<T>,
    forward: T,
    expiry: T,
    strikes: &[T],
    grid_size: usize,
) -> Result<ZabrDupireResult<T>, VolError> {
    solve_zabr_dupire_smile_steps(params, forward, expiry, strikes, grid_size, 1)
}

/// Multi-step implicit Dupire M-matrix generalization of [`solve_zabr_dupire_smile`]
/// (`n_time_steps = 1` recovers the exact Andreasen-Huge 1-step implicit Dupire solver;
/// larger `n_time_steps` converge in time to the exact CEV/ZABR Dupire PDE while preserving
/// unconditional M-matrix butterfly convexity `Delta_K^2 C_i >= 0`).
pub fn solve_zabr_dupire_smile_steps<T: Real>(
    params: &ZabrFullParams<T>,
    forward: T,
    expiry: T,
    strikes: &[T],
    grid_size: usize,
    n_time_steps: usize,
) -> Result<ZabrDupireResult<T>, VolError> {
    validate_zabr_inputs(params, forward)?;
    if !expiry.all_lanes_finite()
        || expiry.val() <= 0.0
        || strikes.is_empty()
        || grid_size < 11
        || n_time_steps == 0
    {
        return Err(VolError::InvalidInput);
    }

    let f_tilde = forward + params.shift;
    let mut k_tilde_min = f_tilde;
    let mut k_tilde_max = f_tilde;
    for &k in strikes {
        if !k.all_lanes_finite() {
            return Err(VolError::InvalidInput);
        }
        let kt = k + params.shift;
        if kt.val() <= 0.0 {
            return Err(VolError::InvalidInput);
        }
        k_tilde_min = k_tilde_min.min_val(kt);
        k_tilde_max = k_tilde_max.max_val(kt);
    }

    // Build an AD-consistent, forward-anchored displaced mesh K_i = F + (i - i_F) * dk
    // where `dk: T` retains full `T: Real` sensitivities so AD matches central FD identically,
    // K_{i_F} == F identically (zero intrinsic kink!), and K_0 + d > 0.
    let sq_exp = expiry.sqrt();
    let sigma_n = (params.alpha * f_tilde.pow(params.beta) * sq_exp).max_val(T::from_f64(1e-6));
    let eps = params.nu * params.alpha.pow(params.gamma - T::one());
    let wing_boost = T::one() + eps * sq_exp * 1.5;

    let min_pos_floor = T::from_f64(1e-6).min_val(k_tilde_min * 0.05);
    let tilde_lo_target = (f_tilde - sigma_n * 8.0)
        .min_val(k_tilde_min - sigma_n * 4.0)
        .min_val(k_tilde_min * 0.5)
        .max_val(min_pos_floor);
    let tilde_hi_target = (f_tilde + sigma_n * wing_boost * 10.0)
        .max_val(k_tilde_max + sigma_n * wing_boost * 6.0)
        .max_val(k_tilde_max * 1.5);

    let g = grid_size;
    let l_left_raw = (f_tilde - tilde_lo_target).max_val(T::from_f64(1e-8));
    let l_right_raw = (tilde_hi_target - f_tilde).max_val(T::from_f64(1e-8));
    let min_idx = 2_usize;
    let max_idx = g - 3;
    let raw_if = ((g - 1) as f64 * l_left_raw.val() / (l_left_raw.val() + l_right_raw.val()))
        .floor() as usize;
    let (i_f, dk): (usize, T) = if raw_if < min_idx {
        let i_f = min_idx;
        let dk_right = l_right_raw / ((g - 1 - i_f) as f64);
        let dk_max_safe = (f_tilde - min_pos_floor) / (i_f as f64);
        (
            i_f,
            dk_right.min_val(dk_max_safe).max_val(T::from_f64(1e-9)),
        )
    } else if raw_if > max_idx {
        let i_f = max_idx;
        (i_f, l_left_raw / (i_f as f64))
    } else {
        let i_f = raw_if;
        (i_f, l_left_raw / (i_f as f64))
    };

    let mut grid_strikes = Vec::with_capacity(g);
    for i in 0..g {
        let offset = dk * ((i as isize - i_f as isize) as f64);
        grid_strikes.push(forward + offset);
    }

    // Integrate exact ZABR ODE on the PDE mesh and on requested strikes.
    let (_, grid_loc_vols, _) = solve_zabr_ode_strip(params, forward, &grid_strikes)?;
    let (_, effective_local_vols, ode_normal_vols) =
        solve_zabr_ode_strip(params, forward, strikes)?;

    // Time-value formulation: C_i = phi_i + V_i, where phi_i = (F - K_i)_+ = max(i_F - i, 0) * dk.
    // Discrete second difference of phi_i is dk at i == i_F and 0 elsewhere!
    // Each implicit step solves (I - dt * L) V^(m) = V^(m-1) + dt * L * phi, with V_0 = V_{g-1} = 0.
    let n_int = g - 2; // interior indices 1..=g-2 (mapped to 0..n_int)
    let dt = expiry / (n_time_steps as f64);
    let inv_dk2 = T::one() / (dk * dk);
    let half_dt_inv_dk2 = dt * inv_dk2 * 0.5;

    let mut lower = vec![T::zero(); n_int.saturating_sub(1)];
    let mut diag = vec![T::one(); n_int];
    let mut upper = vec![T::zero(); n_int.saturating_sub(1)];
    let mut a_coeff = vec![T::zero(); g];

    for m in 0..n_int {
        let gi = m + 1;
        let lv = grid_loc_vols[gi];
        let a_i = half_dt_inv_dk2 * lv * lv;
        a_coeff[gi] = a_i;
        diag[m] = T::one() + a_i * 2.0;
        if m > 0 {
            lower[m - 1] = -a_i;
        }
        if m + 1 < n_int {
            upper[m] = -a_i;
        }
    }

    let mut v_int = vec![T::zero(); n_int];
    let mut rhs = vec![T::zero(); n_int];
    let mut scratch = vec![T::zero(); n_int];
    let dirac_source = a_coeff[i_f] * dk;
    for _ in 0..n_time_steps {
        rhs.copy_from_slice(&v_int);
        rhs[i_f - 1] += dirac_source;
        solve_tridiagonal(&lower, &diag, &upper, &rhs, &mut v_int, &mut scratch);
    }

    let mut grid_calls = Vec::with_capacity(g);
    for i in 0..g {
        let phi_i = if i < i_f {
            dk * ((i_f - i) as f64)
        } else {
            T::zero()
        };
        let v_i = if i == 0 || i == g - 1 {
            T::zero()
        } else {
            v_int[i - 1]
        };
        grid_calls.push(v_i + phi_i);
    }

    let mut grid_densities = vec![T::zero(); g];
    let mut min_butterfly_second_diff = T::from_f64(f64::INFINITY);
    for i in 1..(g - 1) {
        let d2c = grid_calls[i + 1] - grid_calls[i] * 2.0 + grid_calls[i - 1];
        min_butterfly_second_diff = min_butterfly_second_diff.min_val(d2c);
        grid_densities[i] = d2c * inv_dk2;
    }

    // Evaluate C^2 variation-diminishing cubic B-spline over `grid_calls` at each requested strike.
    // Because d2c >= 0 at every node, C_tilde''(K) = (1 - u)*p_i + u*p_{i+1} >= 0 everywhere on R,
    // C_tilde is C^2 smooth across knots (exact Dual2 Greeks wrt forward & strike), and by Jensen's
    // inequality C_tilde(K) > (F - K)_+ strictly!
    let get_ctrl = |idx: isize| -> T {
        if idx < 0 {
            grid_calls[0] * 2.0 - grid_calls[1]
        } else if (idx as usize) >= g {
            grid_calls[g - 1] * 2.0 - grid_calls[g - 2]
        } else {
            grid_calls[idx as usize]
        }
    };

    let f_shift = forward + params.shift;
    let mut undiscounted_calls = Vec::with_capacity(strikes.len());
    let mut normal_vols = Vec::with_capacity(strikes.len());
    let mut shifted_black_vols = Vec::with_capacity(strikes.len());

    for &k in strikes {
        let s_coord = (k - forward) / dk + (i_f as f64);
        let cell = (s_coord.val().floor() as isize).clamp(0, (g - 2) as isize);
        let u = s_coord - (cell as f64);
        let om_u = T::one() - u;
        let u2 = u * u;
        let u3 = u2 * u;
        let w_m1 = om_u * om_u * om_u / 6.0;
        let w_0 = (u3 * 3.0 - u2 * 6.0 + 4.0) / 6.0;
        let w_p1 = (-u3 * 3.0 + u2 * 3.0 + u * 3.0 + 1.0) / 6.0;
        let w_p2 = u3 / 6.0;

        let call_k = get_ctrl(cell - 1) * w_m1
            + get_ctrl(cell) * w_0
            + get_ctrl(cell + 1) * w_p1
            + get_ctrl(cell + 2) * w_p2;
        undiscounted_calls.push(call_k);

        let is_call = k.val() >= forward.val();
        let otm_price = if is_call {
            call_k
        } else {
            // Exact affine put-call parity P(K) = C(K) - (F - K) avoids ITM intrinsic cancellation.
            call_k - (forward - k)
        };
        let k_shift = k + params.shift;
        normal_vols.push(lift_bachelier_otm_vol(
            forward, k, expiry, otm_price, is_call,
        )?);
        shifted_black_vols.push(lift_shifted_black_otm_vol(
            f_shift, k_shift, expiry, otm_price, is_call,
        )?);
    }

    Ok(ZabrDupireResult {
        strikes: strikes.to_vec(),
        undiscounted_calls,
        normal_vols,
        shifted_black_vols,
        effective_local_vols,
        ode_normal_vols,
        grid_strikes,
        grid_calls,
        grid_densities,
        min_butterfly_second_diff,
    })
}
