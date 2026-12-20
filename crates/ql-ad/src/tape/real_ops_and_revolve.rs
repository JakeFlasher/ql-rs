use super::arena_core::{ACTIVE, CONST_IDX, SECOND_ORDER_DEMAND, TapeScope, TapeVar};
use crate::dual::{atan_jet2, pow_nonpositive_base_partials, sqrt_jet2};
use crate::scalar::{Jet2Term, RationalJet2Term, Real, ScaledJetCoeff};
use std::cell::Cell;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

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
        return TapeVar {
            val: v,
            idx: CONST_IDX,
            tape_id: 0,
        };
    }
    ACTIVE.with(|cell| {
        if let Some(t) = cell.borrow_mut().as_mut() {
            t.record_binary_with_hessian(a, b, v, wa, wb, hessian)
        } else if a.idx != CONST_IDX || b.idx != CONST_IDX {
            panic!("attempted to operate on TapeVar without an active tape")
        } else {
            TapeVar {
                val: v,
                idx: CONST_IDX,
                tape_id: 0,
            }
        }
    })
}
#[inline(always)]
fn active_unary(a: TapeVar<f64>, v: f64, w: f64) -> TapeVar<f64> {
    active_unary_with_hessian(a, v, w, 0.0)
}
#[inline(always)]
fn active_unary_with_hessian(a: TapeVar<f64>, v: f64, w: f64, h_ll: f64) -> TapeVar<f64> {
    if a.idx == CONST_IDX {
        return TapeVar {
            val: v,
            idx: CONST_IDX,
            tape_id: 0,
        };
    }
    ACTIVE.with(|cell| {
        if let Some(t) = cell.borrow_mut().as_mut() {
            t.record_unary_with_hessian(a, v, w, h_ll)
        } else {
            panic!("attempted to operate on TapeVar without an active tape")
        }
    })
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
pub(super) fn div_jet2(a: f64, b: f64) -> Jet2Term<2> {
    let (mb, eb) = libm::frexp(b);
    let eb = i64::from(eb);
    let wa = ScaledJetCoeff::from_f64(1.0 / mb).scale_exp2(-eb);
    let h_ab = ScaledJetCoeff::from_f64(-1.0 / (mb * mb)).scale_exp2(-2 * eb);
    let (wb, h_bb) = if a == 0.0 {
        (ScaledJetCoeff::ZERO, ScaledJetCoeff::ZERO)
    } else {
        let (ma, ea) = libm::frexp(a);
        let ea = i64::from(ea);
        (
            ScaledJetCoeff::from_f64(-ma / (mb * mb)).scale_exp2(ea - 2 * eb),
            ScaledJetCoeff::from_f64((2.0 * ma) / (mb * mb * mb)).scale_exp2(ea - 3 * eb),
        )
    };
    Jet2Term {
        grad: [wa, wb],
        hess: [[ScaledJetCoeff::ZERO, h_ab], [h_ab, h_bb]],
    }
}

#[cold]
#[inline(never)]
fn tape_div_wide(a: TapeVar<f64>, b: TapeVar<f64>) -> TapeVar<f64> {
    TapeVar::lift_jet2(&[a, b], a.val / b.val, &div_jet2(a.val, b.val))
}

#[cold]
#[inline(never)]
fn tape_div_scalar_wide(a: TapeVar<f64>, b: f64) -> TapeVar<f64> {
    let (m, e) = libm::frexp(b);
    let term = Jet2Term {
        grad: [ScaledJetCoeff::from_f64(1.0 / m).scale_exp2(-i64::from(e))],
        hess: [[ScaledJetCoeff::ZERO]],
    };
    TapeVar::lift_jet2(&[a], a.val / b, &term)
}

#[cold]
#[inline(never)]
fn scalar_div_tape_wide(a: f64, b: TapeVar<f64>) -> TapeVar<f64> {
    let div = div_jet2(a, b.val);
    let term = Jet2Term {
        grad: [div.grad[1]],
        hess: [[div.hess[1][1]]],
    };
    TapeVar::lift_jet2(&[b], a / b.val, &term)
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
    let (m, e) = libm::frexp(u);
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
        if self.val.is_finite() && o.val.is_finite() && o.val != 0.0 {
            if !div_partials_normal(self, o, Self::needs_second_order()) {
                return tape_div_wide(self, o);
            }
            if self.val == 0.0 {
                let b2 = o.val * o.val;
                let b3 = b2 * o.val;
                if b2 == 0.0 || b3 == 0.0 {
                    return active_binary_with_hessian(
                        self,
                        o,
                        self.val / o.val,
                        1.0 / o.val,
                        0.0,
                        [0.0; 3],
                    );
                }
            }
        }
        active_binary_with_hessian(
            self,
            o,
            self.val / o.val,
            1.0 / o.val,
            -self.val / (o.val * o.val),
            [
                0.0,
                -1.0 / (o.val * o.val),
                2.0 * self.val / (o.val * o.val * o.val),
            ],
        )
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
    fn sum_products<const M: usize>(terms: &[(ScaledJetCoeff, [Self; M])]) -> Self {
        let value = crate::products::primal(terms);
        if terms
            .iter()
            .flat_map(|(_, x)| x)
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
        ACTIVE.with(|cell| {
            cell.borrow_mut()
                .as_mut()
                .expect("attempted to operate on TapeVar without an active tape")
                .record_jet2_rational_terms(inputs, value, terms)
        })
    }

    fn lift_jet2_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[Jet2Term<M>],
    ) -> Self {
        if inputs.iter().all(|x| x.idx == CONST_IDX) {
            return Self::from_f64(value);
        }
        ACTIVE.with(|cell| {
            cell.borrow_mut()
                .as_mut()
                .expect("attempted to operate on TapeVar without an active tape")
                .record_jet2_terms(inputs, value, terms)
        })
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
        let g = self.val.exp();
        active_unary_with_hessian(self, g, g, g)
    }
    fn exp_m1(self) -> Self {
        let g = self.val.exp();
        active_unary_with_hessian(self, self.val.exp_m1(), g, g)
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
        let g = self.val.tanh();
        let w = 1.0 - g * g;
        active_unary_with_hessian(self, g, w, -2.0 * g * w)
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
        if self.val == 0.0 {
            let g = self.val.powf(p);
            let w = if p > 1.0 {
                0.0
            } else {
                p * self.val.powf(p - 1.0)
            };
            let h = if p > 2.0 {
                0.0
            } else {
                p * (p - 1.0) * self.val.powf(p - 2.0)
            };
            return active_unary_with_hessian(self, g, w, h);
        }
        let g = self.val.powf(p);
        let x_qm1 = if self.val >= f64::MIN_POSITIVE
            && g.is_finite()
            && g >= f64::MIN_POSITIVE
            && p.is_finite()
        {
            g / self.val
        } else {
            self.val.powf(p - 1.0)
        };
        let w = p * x_qm1;
        let h = if self.val >= f64::MIN_POSITIVE && x_qm1.is_finite() && x_qm1 >= f64::MIN_POSITIVE
        {
            p * (p - 1.0) * (x_qm1 / self.val)
        } else {
            p * (p - 1.0) * self.val.powf(p - 2.0)
        };
        active_unary_with_hessian(self, g, w, h)
    }
    fn pow(self, p: Self) -> Self {
        if p.idx == CONST_IDX {
            return self.powf(p.val);
        }
        if self.val <= 0.0 && self.val.is_finite() {
            let (g, fx, fp, hess) = pow_nonpositive_base_partials(self.val, p.val);
            let hessian = if Self::needs_second_order() {
                hess
            } else {
                [0.0; 3]
            };
            return active_binary_with_hessian(self, p, g, fx, fp, hessian);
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
            let ln_x = x.ln();
            let fp = g * ln_x;
            if self.idx == CONST_IDX {
                let fpp = if Self::needs_second_order() {
                    fp * ln_x
                } else {
                    0.0
                };
                if g.is_finite()
                    && fp.is_finite()
                    && (!Self::needs_second_order() || fpp.is_finite())
                {
                    return active_unary_with_hessian(p, g, fp, fpp);
                }
                return (p * self.ln()).exp();
            }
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
            let hessian = if Self::needs_second_order() {
                let fxx = if q == 0.0 || q == 1.0 {
                    0.0
                } else if q == 2.0 {
                    2.0
                } else if x >= f64::MIN_POSITIVE && x_qm1.is_finite() && x_qm1 >= f64::MIN_POSITIVE
                {
                    q * (q - 1.0) * (x_qm1 / x)
                } else {
                    q * (q - 1.0) * x.powf(q - 2.0)
                };
                let fxp = x_qm1 * q.mul_add(ln_x, 1.0);
                let fpp = fp * ln_x;
                [fxx, fxp, fpp]
            } else {
                [0.0; 3]
            };
            if g.is_finite()
                && fx.is_finite()
                && fp.is_finite()
                && (!Self::needs_second_order() || hessian.iter().all(|h| h.is_finite()))
            {
                return active_binary_with_hessian(self, p, g, fx, fp, hessian);
            }
        }
        (p * self.ln()).exp()
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
    fn erf(self) -> Self {
        let g = (2.0 / std::f64::consts::PI.sqrt()) * (-self.val * self.val).exp();
        active_unary_with_hessian(self, libm::erf(self.val), g, -2.0 * self.val * g)
    }
    fn erfc(self) -> Self {
        let g = (2.0 / std::f64::consts::PI.sqrt()) * (-self.val * self.val).exp();
        active_unary_with_hessian(self, libm::erfc(self.val), -g, 2.0 * self.val * g)
    }
    fn norm_cdf(self) -> Self {
        let phi = (-0.5 * self.val * self.val).exp() / (2.0 * std::f64::consts::PI).sqrt();
        active_unary_with_hessian(
            self,
            0.5 * libm::erfc(-self.val * std::f64::consts::FRAC_1_SQRT_2),
            phi,
            -self.val * phi,
        )
    }
    fn norm_pdf(self) -> Self {
        let p = (-0.5 * self.val * self.val).exp() / (2.0 * std::f64::consts::PI).sqrt();
        active_unary_with_hessian(self, p, -self.val * p, (self.val * self.val - 1.0) * p)
    }
    fn min_val(self, o: Self) -> Self {
        if self.val <= o.val { self } else { o }
    }
    fn max_val(self, o: Self) -> Self {
        if self.val >= o.val { self } else { o }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SavineRevolveCheckpointSpec<T: Real = f64> {
    pub num_time_steps: usize,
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
    pub revolve_repetition_tier_t: usize,
    pub first_revolve_checkpoint_step: usize,
    pub memory_compression_ratio: T,
}
pub fn execute_savine_revolve_checkpointed_adjoint<T: Real>(
    s: &SavineRevolveCheckpointSpec<T>,
) -> SavineRevolveCheckpointReport<T> {
    let n = s.num_time_steps.max(2);
    let c = s.num_checkpoints.clamp(1, n);
    // Griewank--Walther binomial Revolve schedule.  The repetition tier t is
    // the smallest integer with beta(c,t) >= n, beta(c,t)=C(c+t,t).
    fn beta(c: usize, t: usize) -> usize {
        let mut b = 1usize;
        for k in 1..=t {
            b = b.saturating_mul(c.saturating_add(k)) / k;
        }
        b
    }
    let mut tier = 0usize;
    while beta(c, tier) < n {
        tier += 1;
    }
    // First split is beta(c-1,t)=C(c-1+t,t), clamped to the interior.
    let first = beta(c.saturating_sub(1), tier).clamp(1, n - 1);
    let dt = s.dt;
    let sqrt_dt = dt.sqrt();
    let step = |sn: T, i: usize| -> (T, T, T, T, T) {
        let z = (0.73 * (i + 1) as f64).sin() + 0.5 * (1.19 * ((i + 1) * (i + 1)) as f64).cos();
        let e = ((s.drift_rate
            - s.mean_reversion_kappa * (sn - s.initial_spot) / s.initial_spot
            - T::from_f64(0.5) * s.volatility * s.volatility)
            * dt
            + s.volatility * sqrt_dt * z)
            .exp();
        let out = sn * e;
        let ds = e * (T::one() - s.mean_reversion_kappa * sn / s.initial_spot * dt);
        let dr = out * dt;
        let dv = out * (-s.volatility * dt + sqrt_dt * z);
        let d0 = out * s.mean_reversion_kappa * sn / (s.initial_spot * s.initial_spot) * dt;
        (out, ds, dr, dv, d0)
    };
    let mut states = Vec::with_capacity(n + 1);
    let mut x = s.initial_spot;
    states.push(x);
    for i in 0..n {
        x = step(x, i).0;
        states.push(x);
    }
    // Griewank--Walther binomial Revolve forward checkpoint recurrence.  The
    // cursor advances through the complete [0,n) interval; in particular the
    // final segment is no longer silently omitted when `n` is not itself a
    // checkpoint index.
    let mut checkpoint_indices = vec![0usize];
    let mut cur = 0usize;
    for rem_c in (1..c).rev() {
        if cur + 1 >= n {
            break;
        }
        let rem_steps = n - cur;
        let mut t_rem = 0usize;
        while beta(rem_c + 1, t_rem) < rem_steps {
            t_rem += 1;
        }
        let adv = if cur == 0 {
            first
        } else {
            beta(rem_c, t_rem).clamp(1, rem_steps - 1)
        };
        cur += adv;
        checkpoint_indices.push(cur);
    }
    let checkpoints: Vec<T> = checkpoint_indices.iter().map(|&i| states[i]).collect();
    let y = x - s.strike;
    let root = (y * y + T::from_f64(1e-8)).sqrt();
    let df = (-s.drift_rate * T::from_f64(n as f64) * dt).exp();
    let payoff = T::from_f64(0.5) * (y + root) * df;
    let terminal_adj = T::from_f64(0.5) * (T::one() + y / root) * df;
    let mut a_s = terminal_adj;
    let mut a0 = T::zero();
    let mut av = T::zero();
    let mut ar = -T::from_f64(n as f64) * dt * payoff;
    for i in (0..n).rev() {
        let sn = states[i];
        let (_, ds, dr, dv, d0) = step(sn, i);
        ar += a_s * dr;
        av += a_s * dv;
        a0 += a_s * d0;
        a_s *= ds;
    }
    let full_delta = a_s + a0;
    let mut cs = terminal_adj;
    let mut c0 = T::zero();
    let mut cv = T::zero();
    let mut cr = -T::from_f64(n as f64) * dt * payoff;
    // Re-simulate each exact Revolve segment and sweep its adjoint in reverse.
    let blk = n.div_ceil(checkpoint_indices.len().max(1));
    let mut local = vec![T::zero(); blk + 1];
    for seg in (0..checkpoint_indices.len()).rev() {
        let begin = checkpoint_indices[seg];
        let end = if seg + 1 < checkpoint_indices.len() {
            checkpoint_indices[seg + 1]
        } else {
            n
        };
        if local.len() < end - begin + 1 {
            local.resize(end - begin + 1, T::zero());
        }
        let mut z = checkpoints[seg];
        local[0] = z;
        for i in begin..end {
            z = step(z, i).0;
            local[i - begin + 1] = z;
        }
        for off in (0..end - begin).rev() {
            let i = begin + off;
            let (_, ds, dr, dv, d0) = step(local[off], i);
            cr += cs * dr;
            cv += cs * dv;
            c0 += cs * d0;
            cs *= ds;
        }
    }
    let cp_delta = cs + c0;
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
