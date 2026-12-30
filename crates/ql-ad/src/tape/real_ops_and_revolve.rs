use super::arena_core::{ACTIVE, ArenaTape, CONST_IDX, SECOND_ORDER_DEMAND, TapeScope, TapeVar};
use crate::dual::{
    DampedUnary, atan_jet2, frexp_bits, negative_integer_power, pow_nonpositive_base_partials,
    pow_positive_base_partials, power_in_range, power_wide, sqrt_jet2,
};
use crate::scalar::{Jet2Term, RationalJet2Term, Real, ScaledJetCoeff};
use std::cell::Cell;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[inline(always)]
fn record(f: impl FnOnce(&mut ArenaTape) -> TapeVar) -> TapeVar {
    ACTIVE.with_borrow_mut(|slot| {
        f(slot
            .as_mut()
            .expect("attempted to operate on TapeVar without an active tape"))
    })
}

#[inline(always)]
fn active_binary(a: TapeVar<f64>, b: TapeVar<f64>, v: f64, wa: f64, wb: f64) -> TapeVar<f64> {
    active_binary_with_hessian(a, b, v, wa, wb, [0.0; 3])
}
#[inline(always)]
fn active_binary_with_hessian(
    a: TapeVar<f64>,
    b: TapeVar<f64>,
    v: f64,
    wa: f64,
    wb: f64,
    hessian: [f64; 3],
) -> TapeVar<f64> {
    if a.idx == CONST_IDX && b.idx == CONST_IDX {
        return TapeVar::from_f64(v);
    }
    record(|t| t.record_binary_with_hessian(a, b, v, wa, wb, hessian))
}
#[inline(always)]
fn active_unary(a: TapeVar<f64>, v: f64, w: f64) -> TapeVar<f64> {
    active_unary_with_hessian(a, v, w, 0.0)
}
#[inline(always)]
fn active_unary_with_hessian(a: TapeVar<f64>, v: f64, w: f64, h_ll: f64) -> TapeVar<f64> {
    if a.idx == CONST_IDX {
        return TapeVar::from_f64(v);
    }
    record(|t| t.record_unary_with_hessian(a, v, w, h_ll))
}

#[inline]
pub(super) fn div_partials_normal(a: TapeVar<f64>, b: TapeVar<f64>, hessian: bool) -> bool {
    let a_active = a.idx != CONST_IDX;
    let b_active = b.idx != CONST_IDX;
    let wa = 1.0 / b.val;
    let b2 = b.val * b.val;
    let wb = -a.val / b2;
    let h_ab = -1.0 / b2;
    let b3 = b2 * b.val;
    let h_bb = 2.0 * a.val / b3;
    // A zero-numerator repair must not discard an active mixed partial when b3 underflows.
    let a_ok = !a_active
        || (wa.is_normal()
            && (!(hessian && b_active) || (b2.is_normal() && h_ab.is_normal() && b3 != 0.0)));
    let b_ok = !b_active
        || a.val == 0.0
        || (b2.is_normal() && wb.is_normal() && (!hessian || (b3.is_normal() && h_bb.is_normal())));
    a_ok && b_ok
}

// Keep local partials wide until they contract with the incoming jets.
#[cold]
#[inline(never)]
pub(super) fn div_jet2(a: f64, b: f64) -> [Jet2Term<2>; 2] {
    // Share 1/b² across both gradients and the mixed derivative.
    // Split the reciprocal so each part times a or b is itself exact.
    let inv2 = ScaledJetCoeff::from_f64(1.) / (ScaledJetCoeff::from_f64(b) * b);
    let twice_q = (ScaledJetCoeff::from_f64(a) / b).scale_exp2(1);
    [inv2.hi, inv2.lo].map(|part| {
        let d = ScaledJetCoeff::from_f64(part).scale_exp2(inv2.exp2);
        Jet2Term {
            grad: [d * b, -d * a],
            hess: [[ScaledJetCoeff::ZERO, -d], [-d, d * twice_q]],
        }
    })
}

#[cold]
#[inline(never)]
fn tape_div_scalar_wide(a: TapeVar<f64>, b: f64) -> TapeVar<f64> {
    let (m, e) = frexp_bits(b);
    let term = Jet2Term {
        grad: [ScaledJetCoeff::from_f64(1.0 / m).scale_exp2(-i64::from(e))],
        hess: [[ScaledJetCoeff::ZERO]],
    };
    TapeVar::lift_jet2(&[a], a.val / b, &term)
}

#[cold]
#[inline(never)]
fn scalar_div_tape_wide(a: f64, b: TapeVar<f64>) -> TapeVar<f64> {
    let terms = div_jet2(a, b.val).map(|div| Jet2Term {
        grad: [div.grad[1]],
        hess: [[div.hess[1][1]]],
    });
    TapeVar::lift_jet2_terms(&[b], a / b.val, &terms)
}

#[inline]
pub(super) fn ln_partials_normal(u: f64, hessian: bool) -> bool {
    let w = 1.0 / u;
    let u2 = u * u;
    let h = -1.0 / u2;
    w.is_normal() && (!hessian || (u2.is_normal() && h.is_normal()))
}

#[cold]
#[inline(never)]
pub(super) fn ln_jet2(u: f64) -> Jet2Term<1> {
    let (m, e) = frexp_bits(u);
    let e = i64::from(e);
    Jet2Term {
        grad: [ScaledJetCoeff::from_f64(1.0 / m).scale_exp2(-e)],
        hess: [[ScaledJetCoeff::from_f64(-1.0 / (m * m)).scale_exp2(-2 * e)]],
    }
}

#[cold]
#[inline(never)]
fn tape_ln_wide(a: TapeVar<f64>, value: f64, u: f64) -> TapeVar<f64> {
    TapeVar::lift_jet2(&[a], value, &ln_jet2(u))
}

#[inline]
fn sqrt_partials_normal(g: f64, hessian: bool) -> bool {
    let w = 0.5 / g;
    if !hessian {
        return w.is_normal();
    }
    let g3 = (g * g) * g;
    let h = -0.25 / g3;
    w.is_normal() && g3.is_normal() && h.is_normal()
}

#[cold]
#[inline(never)]
fn tape_sqrt_wide(a: TapeVar<f64>, g: f64) -> TapeVar<f64> {
    TapeVar::lift_jet2(&[a], g, &sqrt_jet2(a.val))
}

#[inline]
fn atan_partials_normal(x: f64, hessian: bool) -> bool {
    let denom = 1.0 + x * x;
    let w = 1.0 / denom;
    if !hessian {
        return denom.is_normal() && w.is_normal();
    }
    if x == 0.0 {
        return true;
    }
    let denom2 = denom * denom;
    let h = (-2.0 * x) / denom2;
    denom.is_normal() && w.is_normal() && denom2.is_normal() && h.is_normal()
}

#[cold]
#[inline(never)]
fn tape_atan_wide(a: TapeVar<f64>) -> TapeVar<f64> {
    TapeVar::lift_jet2(&[a], a.val.atan(), &atan_jet2(a.val))
}

impl fmt::Display for TapeVar<f64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.val)
    }
}
impl PartialEq for TapeVar<f64> {
    fn eq(&self, o: &Self) -> bool {
        self.val == o.val
    }
}
impl PartialOrd for TapeVar<f64> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        self.val.partial_cmp(&o.val)
    }
}
impl Add for TapeVar<f64> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        active_binary(self, o, self.val + o.val, 1.0, 1.0)
    }
}
impl Sub for TapeVar<f64> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        active_binary(self, o, self.val - o.val, 1.0, -1.0)
    }
}
impl Mul for TapeVar<f64> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        active_binary_with_hessian(self, o, self.val * o.val, o.val, self.val, [0.0, 1.0, 0.0])
    }
}
impl Div for TapeVar<f64> {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        if self.idx == CONST_IDX && o.idx == CONST_IDX {
            return Self::from_f64(self.val / o.val);
        }
        record(|t| t.record_division(self, o, Self::needs_second_order()))
    }
}
impl Neg for TapeVar<f64> {
    type Output = Self;
    fn neg(self) -> Self {
        active_unary(self, -self.val, -1.0)
    }
}
impl Add<f64> for TapeVar<f64> {
    type Output = Self;
    fn add(self, o: f64) -> Self {
        active_unary(self, self.val + o, 1.0)
    }
}
impl Sub<f64> for TapeVar<f64> {
    type Output = Self;
    fn sub(self, o: f64) -> Self {
        active_unary(self, self.val - o, 1.0)
    }
}
impl Mul<f64> for TapeVar<f64> {
    type Output = Self;
    fn mul(self, o: f64) -> Self {
        active_unary(self, self.val * o, o)
    }
}
impl Div<f64> for TapeVar<f64> {
    type Output = Self;
    fn div(self, o: f64) -> Self {
        if self.idx != CONST_IDX
            && self.val.is_finite()
            && o.is_finite()
            && o != 0.0
            && !(1.0 / o).is_normal()
        {
            return tape_div_scalar_wide(self, o);
        }
        active_unary(self, self.val / o, 1.0 / o)
    }
}
impl AddAssign for TapeVar<f64> {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o
    }
}
impl SubAssign for TapeVar<f64> {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o
    }
}
impl MulAssign for TapeVar<f64> {
    fn mul_assign(&mut self, o: Self) {
        *self = *self * o
    }
}
impl DivAssign for TapeVar<f64> {
    fn div_assign(&mut self, o: Self) {
        *self = *self / o
    }
}
impl Add<TapeVar<f64>> for f64 {
    type Output = TapeVar<f64>;
    fn add(self, o: TapeVar<f64>) -> TapeVar<f64> {
        o + self
    }
}
impl Sub<TapeVar<f64>> for f64 {
    type Output = TapeVar<f64>;
    fn sub(self, o: TapeVar<f64>) -> TapeVar<f64> {
        active_unary(o, self - o.val, -1.0)
    }
}
impl Mul<TapeVar<f64>> for f64 {
    type Output = TapeVar<f64>;
    fn mul(self, o: TapeVar<f64>) -> TapeVar<f64> {
        o * self
    }
}
impl Div<TapeVar<f64>> for f64 {
    type Output = TapeVar<f64>;
    fn div(self, o: TapeVar<f64>) -> TapeVar<f64> {
        if o.idx != CONST_IDX && self.is_finite() && o.val.is_finite() && o.val != 0.0 {
            let b2 = o.val * o.val;
            let b3 = b2 * o.val;
            if self == 0.0 {
                if b2 == 0.0 || b3 == 0.0 {
                    return active_unary_with_hessian(o, self / o.val, 0.0, 0.0);
                }
            } else {
                let w = -self / b2;
                let h = 2.0 * self / b3;
                let hessian = TapeVar::<f64>::needs_second_order();
                if !(b2.is_normal()
                    && w.is_normal()
                    && (!hessian || (b3.is_normal() && h.is_normal())))
                {
                    return scalar_div_tape_wide(self, o);
                }
            }
        }
        active_unary_with_hessian(
            o,
            self / o.val,
            -self / (o.val * o.val),
            2.0 * self / (o.val * o.val * o.val),
        )
    }
}
impl Real for TapeVar<f64> {
    fn sum_product_terms(terms: &[(ScaledJetCoeff, impl AsRef<[Self]>)]) -> Self {
        let value = crate::products::primal(terms);
        if terms
            .iter()
            .flat_map(|(_, x)| x.as_ref())
            .all(|x| x.idx == CONST_IDX)
        {
            Self::from_f64(value)
        } else {
            TapeScope::with_active(|t| t.record_product_sum(terms, value))
        }
    }
    #[inline]
    fn needs_second_order() -> bool {
        SECOND_ORDER_DEMAND.with(Cell::get)
    }
    fn lift_jet2_fn(
        inputs: &[Self],
        value: f64,
        grad: impl Fn(usize) -> ScaledJetCoeff,
        hess: impl Fn(usize, usize) -> ScaledJetCoeff,
    ) -> Self {
        if inputs.iter().all(|x| x.idx == CONST_IDX) {
            return Self::from_f64(value);
        }
        // A callback can close the active guard. Use the same borrow boundary
        // as other user callbacks while preserving the original derivative order.
        let second_order = Self::needs_second_order();
        TapeScope::try_with_active(|t| {
            SECOND_ORDER_DEMAND.with(|d| d.set(second_order));
            t.record_jet2_fn(inputs, value, grad, hess)
        })
        .expect("attempted to operate on TapeVar without an active tape")
    }

    fn lift_jet2_rational_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[RationalJet2Term<M>],
    ) -> Self {
        if inputs.iter().all(|x| x.idx == CONST_IDX) {
            return Self::from_f64(value);
        }
        record(|t| t.record_jet2_rational_terms(inputs, value, terms))
    }

    fn lift_jet2_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[Jet2Term<M>],
    ) -> Self {
        if inputs.iter().all(|x| x.idx == CONST_IDX) {
            return Self::from_f64(value);
        }
        record(|t| t.record_jet2_terms(inputs, value, terms))
    }

    fn from_f64(v: f64) -> Self {
        TapeVar {
            val: v,
            idx: CONST_IDX,
            tape_id: 0,
        }
    }
    fn val(self) -> f64 {
        self.val
    }
    fn shares_recorded_node(&self, other: &Self) -> bool {
        self.idx != CONST_IDX
            && self.idx == other.idx
            && self.tape_id == other.tape_id
            && self.val.to_bits() == other.val.to_bits()
    }
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.idx != CONST_IDX
    }
    fn abs(self) -> Self {
        active_unary(
            self,
            self.val.abs(),
            if self.val >= 0.0 { 1.0 } else { -1.0 },
        )
    }
    fn sqrt(self) -> Self {
        let g = self.val.sqrt();
        if self.idx != CONST_IDX
            && self.val > 0.0
            && self.val.is_finite()
            && !sqrt_partials_normal(g, Self::needs_second_order())
        {
            return tape_sqrt_wide(self, g);
        }
        let w = if g == 0.0 { 0.0 } else { 0.5 / g };
        let h = if g == 0.0 { 0.0 } else { -0.25 / (g * g * g) };
        active_unary_with_hessian(self, g, w, h)
    }
    fn exp(self) -> Self {
        if self.idx == CONST_IDX {
            Self::from_f64(self.val.exp())
        } else {
            record(|t| t.exp(self))
        }
    }
    fn exp_m1(self) -> Self {
        let value = self.val.exp_m1();
        if self.idx == CONST_IDX {
            Self::from_f64(value)
        } else {
            record(|t| t.record_exp(self, value, self.val.exp()))
        }
    }
    fn ln(self) -> Self {
        if self.idx != CONST_IDX
            && self.val > 0.0
            && self.val.is_finite()
            && !ln_partials_normal(self.val, Self::needs_second_order())
        {
            return tape_ln_wide(self, self.val.ln(), self.val);
        }
        active_unary_with_hessian(
            self,
            self.val.ln(),
            1.0 / self.val,
            -1.0 / (self.val * self.val),
        )
    }
    fn ln_1p(self) -> Self {
        let x1 = 1.0 + self.val;
        if self.idx != CONST_IDX
            && x1 > 0.0
            && x1.is_finite()
            && !ln_partials_normal(x1, Self::needs_second_order())
        {
            return tape_ln_wide(self, self.val.ln_1p(), x1);
        }
        active_unary_with_hessian(self, self.val.ln_1p(), 1.0 / x1, -1.0 / (x1 * x1))
    }
    fn sin(self) -> Self {
        active_unary_with_hessian(self, self.val.sin(), self.val.cos(), -self.val.sin())
    }
    fn cos(self) -> Self {
        active_unary_with_hessian(self, self.val.cos(), -self.val.sin(), -self.val.cos())
    }
    fn tan(self) -> Self {
        let c = self.val.cos();
        let t = self.val.tan();
        let w = 1.0 / (c * c);
        active_unary_with_hessian(self, t, w, 2.0 * t * w)
    }
    fn atan(self) -> Self {
        if self.idx != CONST_IDX
            && self.val.is_finite()
            && !atan_partials_normal(self.val, Self::needs_second_order())
        {
            return tape_atan_wide(self);
        }
        let d = 1.0 + self.val * self.val;
        active_unary_with_hessian(self, self.val.atan(), 1.0 / d, -2.0 * self.val / (d * d))
    }
    fn sinh(self) -> Self {
        active_unary_with_hessian(self, self.val.sinh(), self.val.cosh(), self.val.sinh())
    }
    fn cosh(self) -> Self {
        active_unary_with_hessian(self, self.val.cosh(), self.val.sinh(), self.val.cosh())
    }
    fn tanh(self) -> Self {
        DampedUnary::Tanh.apply(self, |v, d, h| active_unary_with_hessian(self, v, d, h))
    }
    fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return TapeVar::from_f64(1.0);
        }
        if p == 1.0 {
            return self;
        }
        if p == 2.0 {
            return self * self;
        }
        let g = self.val.powf(p);
        if self.idx == CONST_IDX {
            return Self::from_f64(g);
        }
        if negative_integer_power(self.val, p) && !power_in_range(self.val, p, g) {
            return power_wide(self, Self::from_f64(p), g);
        }
        if self.val > 0.0 && self.val.is_finite() && p.is_finite() {
            if !power_in_range(self.val, p, g) {
                return power_wide(self, Self::from_f64(p), g);
            }
            let x_qm1 = g / self.val;
            return active_unary_with_hessian(
                self,
                g,
                p * x_qm1,
                p * (p - 1.0) * (x_qm1 / self.val),
            );
        }
        let w = if self.val == 0.0 && p > 1.0 {
            0.0
        } else {
            p * self.val.powf(p - 1.0)
        };
        let h = if self.val == 0.0 && p > 2.0 {
            0.0
        } else {
            p * (p - 1.0) * self.val.powf(p - 2.0)
        };
        active_unary_with_hessian(self, g, w, h)
    }
    fn pow(self, p: Self) -> Self {
        if p.idx == CONST_IDX {
            return self.powf(p.val);
        }
        if negative_integer_power(self.val, p.val) {
            return power_wide(self, p, self.val.powf(p.val));
        }
        let (g, fx, fp, hessian) = if self.val <= 0.0 && self.val.is_finite() {
            pow_nonpositive_base_partials(self.val, p.val)
        } else if self.val > 0.0 && self.val.is_finite() && p.val.is_finite() {
            let g = self.val.powf(p.val);
            if !power_in_range(self.val, p.val, g) {
                return power_wide(self, p, g);
            }
            let (fx, fp, h) = pow_positive_base_partials(self.val, p.val, g);
            if self.idx == CONST_IDX {
                return active_unary_with_hessian(p, g, fp, h[2]);
            }
            (g, fx, fp, h)
        } else {
            return (p * self.ln()).exp();
        };
        active_binary_with_hessian(self, p, g, fx, fp, hessian)
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        let value = self.val.mul_add(a.val, b.val);
        if self.idx == CONST_IDX && a.idx == CONST_IDX {
            return active_binary(self * a, b, value, 1.0, 1.0);
        }
        record(|t| {
            // Validate before the product can reuse a discarded addend's slot.
            t.check_parent(&b);
            let product = t.mul(self, a);
            t.record_binary(product, b, value, 1.0, 1.0)
        })
    }
    fn erf(self) -> Self {
        DampedUnary::Erf.apply(self, |v, d, h| active_unary_with_hessian(self, v, d, h))
    }
    fn erfc(self) -> Self {
        DampedUnary::Erfc.apply(self, |v, d, h| active_unary_with_hessian(self, v, d, h))
    }
    fn norm_cdf(self) -> Self {
        DampedUnary::NormalCdf.apply(self, |v, d, h| active_unary_with_hessian(self, v, d, h))
    }
    fn norm_pdf(self) -> Self {
        DampedUnary::NormalPdf.apply(self, |v, d, h| active_unary_with_hessian(self, v, d, h))
    }
    fn min_val(self, o: Self) -> Self {
        if o.val.is_nan() || self.val <= o.val {
            self
        } else {
            o
        }
    }
    fn max_val(self, o: Self) -> Self {
        if o.val.is_nan() || self.val >= o.val {
            self
        } else {
            o
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SavineRevolveCheckpointSpec<T: Real = f64> {
    /// Known path length. Values below two select two steps.
    pub num_time_steps: usize,
    /// Saved states including the initial spot, clamped to 1 through n−1.
    pub num_checkpoints: usize,
    pub initial_spot: T,
    pub drift_rate: T,
    pub volatility: T,
    pub mean_reversion_kappa: T,
    pub dt: T,
    pub strike: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavineRevolveCheckpointReport<T: Real = f64> {
    pub terminal_option_payoff_value: T,
    pub checkpointed_delta: T,
    pub checkpointed_vega: T,
    pub checkpointed_rho: T,
    pub full_tape_reference_delta: T,
    pub full_tape_reference_vega: T,
    pub max_adjoint_discrepancy: T,
    /// Least t such that binomial(c+t, t) covers the n steps.
    pub revolve_repetition_tier_t: usize,
    /// End of the initial forward advance, measured from step zero.
    pub first_revolve_checkpoint_step: usize,
    /// Full path states divided by the peak number of replay checkpoints.
    pub memory_compression_ratio: T,
}

// Griewank & Walther, Algorithm 799. Write B(c,t)=C(c+t,t). The prefix keeps
// between B(c,t−2) and B(c,t−1) steps. Leave B(c−1,t−1)+B(c−2,t−1)
// in the suffix when the last tier is only partially occupied.
fn revolve_split(n: usize, c: usize) -> (usize, usize) {
    if c == 1 {
        return (n - 1, n - 1);
    }
    if c >= n - 1 {
        return (1, 1);
    }
    let (mut lower, mut upper) = (0u128, 1u128);
    let mut tier = 1u128;
    loop {
        // upper < n, so the capacity recurrence fits u128.
        let capacity = upper + upper * c as u128 / tier;
        if capacity >= n as u128 {
            let right = upper - lower;
            let spare = right * (c - 1) as u128 / (tier + c as u128 - 2);
            let split = (n as u128)
                .saturating_sub(right + spare)
                .clamp(lower.max(1), upper);
            return (tier as usize, split as usize);
        }
        (lower, upper) = (upper, capacity);
        tier += 1;
    }
}

// Restore the latest checkpoint, advancing only as far as the next
// unswept state. A consumed checkpoint frees a slot for its left subtree.
fn revolve_states<T: Copy>(
    n: usize,
    c: usize,
    initial: T,
    step: impl Fn(T, usize) -> T,
) -> impl Iterator<Item = (usize, T)> {
    let mut saved = Vec::with_capacity(c);
    saved.push((0, initial));
    (0..n).rev().map(move |end| {
        let (mut begin, mut state) = *saved.last().unwrap();
        if begin == end {
            saved.pop();
        }
        while begin < end {
            let available = c + 1 - saved.len();
            let next = begin + revolve_split(end + 1 - begin, available).1;
            for i in begin..next {
                state = step(state, i);
            }
            if next != end {
                saved.push((next, state));
            }
            begin = next;
        }
        (end, state)
    })
}

/// Compare a full path with [offline Revolve](https://doi.org/10.1145/347837.347846).
/// Each step has equal cost and reuses the draw indexed by its absolute step.
/// For n steps and c checkpoint slots the replay advances n·t − C(c+t,t−1)
/// times before the final step. One slot costs n(n−1)/2 advances.
///
/// The compression ratio excludes temporary values, the independent full
/// reference and any outer AD recording. An enclosing reverse tape records
/// replayed operations too. Size both budgets for the requested path length.
pub fn execute_savine_revolve_checkpointed_adjoint<T: Real>(
    s: &SavineRevolveCheckpointSpec<T>,
) -> SavineRevolveCheckpointReport<T> {
    let n = s.num_time_steps.max(2);
    let c = s.num_checkpoints.clamp(1, n - 1);
    let (tier, first) = revolve_split(n, c);
    // The state is homogeneous in initial spot. Use relative units when
    // kappa times spot or the cubic denominator of a second partial leaves
    // range. Smoothing and the cash Greeks still use the original units.
    let spot = s.initial_spot.val();
    let relative = spot.is_finite()
        && spot != 0.
        && (!(spot * spot * spot).is_normal()
            || !(s.mean_reversion_kappa.val() * spot).is_finite());
    let anchor = if relative {
        T::one()
    } else {
        T::from_f64(spot)
    };
    // Differentiate the homogeneous scale once. Propagating the same
    // spot seed through every state and anchor cancels large curvatures.
    let scale = s.initial_spot / anchor;
    let dt = s.dt;
    let sqrt_dt = dt.sqrt();
    let half_variance = T::from_f64(0.5) * s.volatility * s.volatility;
    let vol_step = s.volatility * sqrt_dt;
    let vol_drift = -s.volatility * dt;
    let draw = |i: usize| {
        let j = (i + 1) as f64;
        (0.73 * j).sin() + 0.5 * (1.19 * (j * j)).cos()
    };
    let step = |sn: T, i: usize| {
        let e = ((s.drift_rate - s.mean_reversion_kappa * (sn - anchor) / anchor - half_variance)
            * dt
            + vol_step * draw(i))
        .exp();
        sn * e
    };
    let mut states = Vec::with_capacity(n);
    let mut x = anchor;
    for i in 0..n {
        states.push(x);
        x = step(x, i);
    }
    let df = (-s.drift_rate * T::from_f64(n as f64) * dt).exp();
    let track_carry = T::derivative_order() != 0 && x.val() * scale.val() >= s.strike.val();
    let seed = [T::one(), T::zero(), T::zero(), T::zero()];
    // Sweep log discounted spot to keep rate drift and discount from cancelling.
    let reverse = |[active, vega, rho, carry]: [T; 4], (i, sn): (usize, T)| {
        let z = draw(i);
        let reversion = s.mean_reversion_kappa * sn / anchor * dt;
        // Direct rate dependence of discounted log state at step i
        // comes only from exp(r * t_i) in the reversion term.
        [
            active * (T::one() - reversion),
            vega + active * (vol_drift + sqrt_dt * z),
            rho - active * reversion * (dt * i as f64),
            if track_carry {
                carry
                    + (-s.mean_reversion_kappa * (sn - anchor) / anchor - half_variance) * dt
                    + vol_step * z
            } else {
                carry
            },
        ]
    };
    let finish = |x: T, [_, vega, rho, carry]: [T; 4]| {
        let term = dt * n as f64;
        // A terminal stock or strike times duration may exceed f64 before
        // applying the discount and delta. Rescale the smoothing width too.
        let cash = x.val() * scale.val();
        let bound = (term.val().abs() + rho.val().abs()).max(1.);
        let unit = if (cash.abs().max(s.strike.val().abs()) * bound).is_finite() {
            1.
        } else {
            let peak = (frexp_bits(x.val()).1 + frexp_bits(scale.val()).1)
                .max(frexp_bits(s.strike.val()).1);
            crate::dual::scalbn_bits(1., (peak + frexp_bits(bound).1 - 1022).clamp(0, 1023))
        };
        let (terminal, strike, discount) = if unit == 1. {
            (x * scale, s.strike, df)
        } else {
            (x * (scale / unit), s.strike / unit, df * unit)
        };
        let width = 1e-4 / unit;
        let spread = terminal - strike;
        let (call, delta) = crate::smooth_positive_part(spread, width);
        let spot_risk = (x / anchor) * (delta * df);
        // Keep the smoothing correction when the leading rate terms cancel.
        let (price_risk, rate_risk) = if spread.val() >= 0. {
            // S δ − call = δ (K − width² / (2 call)).
            let tail = T::from_f64(0.5 * width) * (T::from_f64(width) / call);
            let drift = terminal.mul_add(rho, strike * term);
            let rate_risk = delta * (drift - tail * term);
            if track_carry {
                // In the money, the discounted stock is often many orders
                // larger than the strike. Differentiate its carry directly.
                let centered = |v: T| v - v.val();
                let growth = centered(carry).exp() * ((x.val() / anchor.val()) * df.val());
                let stock = (s.initial_spot / unit) * growth;
                let cash_risk = |base: f64, v: T| T::from_f64(base) + centered(v) * unit;
                let pv = cash_risk(
                    call.val() * discount.val(),
                    stock + (tail * 0.5 - strike) * df,
                );
                let ds = T::from_f64(spot_risk.val()) + centered(delta * growth);
                let dv = cash_risk(
                    discount.val() * (terminal.val() * delta.val()) * vega.val(),
                    delta * stock * vega,
                );
                let dr = cash_risk(
                    rate_risk.val() * discount.val(),
                    delta * (stock * rho + (strike - tail) * df * term),
                );
                return (pv, ds, dv, dr);
            }
            (terminal * delta, rate_risk)
        } else {
            // Call = δ * radius. The slope alone may underflow.
            let radius = call * 2. - spread;
            let drift = terminal.mul_add(rho, terminal * term) + spread * term;
            (
                call * (terminal / radius),
                call * ((drift - call * 2. * term) / radius),
            )
        };
        (
            call * discount,
            spot_risk,
            discount * price_risk * vega,
            discount * rate_risk,
        )
    };
    let (payoff, full_delta, av, ar) =
        finish(x, states.into_iter().enumerate().rev().fold(seed, reverse));
    let mut replay = revolve_states(n, c, anchor, step).peekable();
    let terminal = step(replay.peek().unwrap().1, n - 1);
    let (_, cp_delta, cv, cr) = finish(terminal, replay.fold(seed, reverse));
    let discrepancy = (cp_delta - full_delta)
        .abs()
        .max_val((cv - av).abs())
        .max_val((cr - ar).abs());
    SavineRevolveCheckpointReport {
        terminal_option_payoff_value: payoff,
        checkpointed_delta: cp_delta,
        checkpointed_vega: cv,
        checkpointed_rho: cr,
        full_tape_reference_delta: full_delta,
        full_tape_reference_vega: av,
        max_adjoint_discrepancy: discrepancy,
        revolve_repetition_tier_t: tier,
        first_revolve_checkpoint_step: first,
        memory_compression_ratio: T::from_f64(n as f64 / c as f64),
    }
}
