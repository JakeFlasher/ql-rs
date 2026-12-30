//! A forward derivative over a live pricing scalar.

use crate::{
    Jet2Term, Real, ScaledJetCoeff as Wide,
    dual::{
        GAUSSIAN_DIRECT_LIMIT, exp_coefficient, lane_in_division_box, negative_integer_power,
        pow_nonpositive_base_partials, power_in_range, power_jet, quotient_cancelled,
    },
};
use std::cmp::Ordering;
use std::f64::consts::FRAC_2_SQRT_PI;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// One directional derivative over a live scalar for implicit calibration.
/// Comparisons use the primal value. Each tangent adds one derivative order.
/// `FORCE_SECOND_ORDER` still requests at least two passes on a passive base.
///
/// Local quadratic lifts differentiate the supplied quadratic. A third
/// derivative of an underlying function requires its actual expression,
/// as in ordinary scalar arithmetic and [`crate::sum_products`]. Rational
/// coefficients use [`Real::lift_jet2_rational_terms`]'s Taylor fallback.
#[derive(Copy, Clone, Debug, Default)]
pub struct Jet1<T: Real, const FORCE_SECOND_ORDER: bool = false> {
    /// Value with its original sensitivity lanes.
    pub v: T,
    /// Tangent in the additional direction.
    pub dv: T,
}
impl<T: Real, const D2: bool> Jet1<T, D2> {
    #[inline]
    pub fn constant(v: T) -> Self {
        Self { v, dv: T::zero() }
    }
    #[inline]
    pub fn variable(v: T) -> Self {
        Self { v, dv: T::one() }
    }

    #[inline]
    fn product_tangent(&self, a: &Self, add: Option<&Self>) -> T {
        let pair = self.dv * a.v + self.v * a.dv;
        let dv = if let Some(b) = add { pair + b.dv } else { pair };
        if dv.all_lanes_finite()
            || !self.all_lanes_finite()
            || !a.all_lanes_finite()
            || add.is_some_and(|b| !b.all_lanes_finite())
        {
            return dv;
        }
        let one = Wide::from_f64(1.);
        T::sum_products(&[
            (one, [self.dv, a.v]),
            (one, [self.v, a.dv]),
            (one, [add.map_or_else(T::zero, |b| b.dv), T::one()]),
        ])
    }

    #[cold]
    fn normalized_quotient_tangent(self, r: Self) -> T {
        // Contract a'b − ab' before rounding a/b. Normalize b² to one
        // so a subnormal result survives its first binary64 rounding.
        let b = r.v.val();
        let w = Wide::from_f64(1.) / (Wide::from_f64(b) * b);
        let n = T::sum_products(&[(w, [self.dv, r.v]), (-w, [self.v, r.dv])]);
        if n.val() == 0. && !n.has_nonzero_derivative_lanes() {
            return n;
        }
        n / T::sum_products(&[(w, [r.v, r.v])])
    }

    #[inline]
    fn exp_tangent(self, exp: impl FnOnce() -> T) -> T {
        let x = self.v.val();
        if x < -600. || x > 700. && x.is_finite() {
            Self::exp_product(self.v, self.dv, 1.)
        } else {
            exp() * self.dv
        }
    }

    // Scale the exponential before the seed contracts with its value,
    // gradient and Hessian. An underflowed primal can still have live risk.
    #[cold]
    fn exp_product(log: T, seed: T, factor: f64) -> T {
        if log.val() == f64::NEG_INFINITY {
            return T::zero();
        }
        let weight = exp_coefficient(log.val()) * factor;
        T::sum_products(&[(weight, [(log - log.val()).exp(), seed])])
    }

    fn erf_tangent(self, factor: f64) -> T {
        let x = self.v.val().abs();
        if x > 100. {
            T::zero()
        } else if x > 24. {
            Self::exp_product(-self.v * self.v, self.dv, factor)
        } else {
            (-self.v * self.v).exp() * factor * self.dv
        }
    }

    fn gaussian_tangent(self, pdf: bool) -> T {
        if self.v.val().abs() > 100. {
            return T::zero();
        }
        let log = self.v * (-0.5) * self.v;
        let weight = exp_coefficient(log.val()) / std::f64::consts::TAU.sqrt();
        let factor = if pdf { -self.v } else { T::one() };
        T::sum_products(&[(weight, [(log - log.val()).exp(), factor, self.dv])])
    }

    // Lift f_x dx + f_y dy with both seeds live. Symmetric partials
    // are indexed by the number of y derivatives. Keep each directional
    // term separate so even a vanishing tangent can have nonzero risk.
    #[cold]
    fn binary_tangent(self, y: Self, grad: [Wide; 2], hess: [Wide; 3], third: [Wide; 4]) -> T {
        let d = [self.dv.val(), y.dv.val()];
        let z = Wide::ZERO;
        let weighted = |c: Wide, i: usize| if d[i] == 0. { z } else { c * d[i] };
        let terms = [0, 1].map(|i| {
            let mut jet = Jet2Term {
                grad: [z; 4],
                hess: [[z; 4]; 4],
            };
            jet.grad[i + 2] = grad[i];
            for j in 0..2 {
                jet.grad[j] = weighted(hess[i + j], i);
                jet.hess[i + 2][j] = hess[i + j];
                jet.hess[j][i + 2] = hess[i + j];
                for k in 0..2 {
                    jet.hess[j][k] = weighted(third[i + j + k], i);
                }
            }
            jet
        });
        let value = (weighted(grad[0], 0) + weighted(grad[1], 1)).to_f64();
        T::lift_jet2_terms(&[self.v, y.v, self.dv, y.dv], value, &terms)
    }

    #[cold]
    fn power_tangent(self, exp: Self, value: f64) -> T {
        let (x, p) = (self.v.val(), exp.v.val());
        let c = Wide::from_f64;
        if T::derivative_order() > 2 {
            if x == 0. && p >= 1. && p.fract() == 0. && !exp.has_nonzero_derivative_lanes() {
                return self.v.powf(p - 1.) * self.dv * p;
            }
            if x > 0. || negative_integer_power(x, p) && !exp.has_nonzero_derivative_lanes() {
                // Differentiate the live change in log magnitude. The scalar
                // power retains the sign and exponent outside binary64.
                let scale = crate::dual::power_coefficient(x, p, value);
                let u = T::sum_products(&[(c(1.) / x, [self.v - x])]);
                let shift = u.ln_1p();
                let log = x.abs().ln();
                let factor = (exp.v * shift + (exp.v - p) * log).exp();
                return T::sum_products(&[
                    (scale / x, [factor, self.dv, exp.v, T::one() / (u + 1.)]),
                    (scale, [factor, exp.dv, shift + log, T::one()]),
                ]);
            }
        }
        if x <= 0. && !negative_integer_power(x, p) {
            let (_, fx, fp, [fxx, fxp, fpp]) = pow_nonpositive_base_partials(x, p);
            let fxxx = if p == 0. || p == 1. || p == 2. || (x == 0. && p > 3.) {
                0.
            } else {
                p * (p - 1.) * (p - 2.) * x.powf(p - 3.)
            };
            // Right limits of the mixed partials at the zero boundary.
            let (fxxp, fxpp, fppp) = if x < 0. {
                (f64::NAN, f64::NAN, f64::NAN)
            } else if p > 2. {
                (0., 0., 0.)
            } else if p > 1. {
                (f64::NEG_INFINITY, 0., 0.)
            } else if p > 0. {
                (f64::INFINITY, f64::INFINITY, 0.)
            } else {
                (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY)
            };
            return self.binary_tangent(
                exp,
                [fx, fp].map(c),
                [fxx, fxp, fpp].map(c),
                [fxxx, fxxp, fxpp, fppp].map(c),
            );
        }
        let (jet, px) = power_jet(x, p, value);
        let [fx, fp] = jet.grad;
        let [[fxx, fxp], [_, fpp]] = jet.hess;
        let l = x.ln();
        self.binary_tangent(
            exp,
            [fx, fp],
            [fxx, fxp, fpp],
            [
                fxx * (p - 2.) / x,
                (px * (c(p) * 2. - c(1.)) / x) + fxx * l,
                px * l * (c(2.) + c(p) * l),
                fpp * l,
            ],
        )
    }

    // Keep fixed arrays on the usual path. A polynomial can mix degrees.
    fn product_rule<F: AsRef<[Self]>, V: AsMut<[T]> + Clone>(
        terms: &[(Wide, F)],
        base: impl Fn(&F) -> V,
        sum: impl Fn(&[(Wide, V)]) -> T,
    ) -> Self {
        let mut values = Vec::with_capacity(terms.len());
        let mut tangents = Vec::new();
        for (scale, factors) in terms {
            let v = base(factors);
            for (i, x) in factors.as_ref().iter().enumerate() {
                if x.dv.val() != 0.0 || x.dv.has_nonzero_derivative_lanes() {
                    let mut product = v.clone();
                    product.as_mut()[i] = x.dv;
                    tangents.push((*scale, product));
                }
            }
            values.push((*scale, v));
        }
        Self {
            v: sum(&values),
            dv: sum(&tangents),
        }
    }

    // D(gradient · δ + δᵀ H δ / 2) at the current primal. Keep coefficients
    // scaled through multiplication by the seed, including both mixed terms.
    fn local_tangent(
        inputs: &[Self],
        count: usize,
        grad: impl Fn(usize, usize) -> Wide,
        hess: impl Fn(usize, usize, usize) -> Wide,
    ) -> T {
        let mut terms = Vec::new();
        for (i, &Self { dv, .. }) in inputs.iter().enumerate() {
            if dv.val() == 0.0 && !dv.has_nonzero_derivative_lanes() {
                continue;
            }
            for k in 0..count {
                let g = grad(k, i);
                if !g.is_zero() {
                    terms.push((g, [dv, T::one()]));
                }
                for (j, x) in inputs.iter().enumerate() {
                    if !x.v.has_nonzero_derivative_lanes() {
                        continue;
                    }
                    let h = hess(k, i, j);
                    let ht = if i == j { h } else { hess(k, j, i) };
                    if h.is_zero() && ht.is_zero() {
                        continue;
                    }
                    let factors = [dv, x.v - x.v.val()];
                    if h == ht {
                        terms.push((h, factors));
                    } else {
                        terms.push((h.scale_exp2(-1), factors));
                        terms.push((ht.scale_exp2(-1), factors));
                    }
                }
            }
        }
        T::sum_products(&terms)
    }
}
impl<T: Real, const D2: bool> PartialEq for Jet1<T, D2> {
    fn eq(&self, o: &Self) -> bool {
        self.v.val() == o.v.val()
    }
}
impl<T: Real, const D2: bool> PartialOrd for Jet1<T, D2> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        self.v.val().partial_cmp(&o.v.val())
    }
}
impl<T: Real, const D2: bool> fmt::Display for Jet1<T, D2> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.v)
    }
}
impl<T: Real, const D2: bool> Neg for Jet1<T, D2> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            dv: -self.dv,
        }
    }
}

macro_rules! impl_jet1_assign {
    ($tr:ident, $m:ident, $op:tt) => {
        impl<T: Real, const D2: bool> $tr for Jet1<T, D2> {
            fn $m(&mut self, r: Self) { *self = *self $op r; }
        }
    };
}
impl<T: Real, const D2: bool> Add for Jet1<T, D2> {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        Self {
            v: self.v + r.v,
            dv: self.dv + r.dv,
        }
    }
}
impl<T: Real, const D2: bool> Sub for Jet1<T, D2> {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Self {
            v: self.v - r.v,
            dv: self.dv - r.dv,
        }
    }
}
impl<T: Real, const D2: bool> Mul for Jet1<T, D2> {
    type Output = Self;
    fn mul(self, r: Self) -> Self {
        Self {
            v: self.v * r.v,
            dv: self.product_tangent(&r, None),
        }
    }
}
impl<T: Real, const D2: bool> Div for Jet1<T, D2> {
    type Output = Self;
    fn div(self, r: Self) -> Self {
        let q = self.v / r.v;
        let ordinary = [self.v, r.v, self.dv, r.dv, q]
            .into_iter()
            .all(|v| lane_in_division_box(v.val()));
        let da = self.dv.val();
        let cancels = quotient_cancelled(da - q.val() * r.dv.val(), da);
        let valid = self.v.val().is_finite() && r.v.val().is_finite() && r.v.val() != 0.;
        let dv = if valid && (cancels && da.is_finite() || !ordinary && T::derivative_order() > 2) {
            self.normalized_quotient_tangent(r)
        } else if !ordinary && valid {
            let z = Wide::ZERO;
            let b = r.v.val();
            let inv = Wide::from_f64(1.) / b;
            let q = Wide::from_f64(self.v.val()) / b;
            let inv2 = inv * inv;
            self.binary_tangent(
                r,
                [inv, -q * inv],
                [z, -inv2, q * inv2 * 2.],
                [z, z, inv2 * inv * 2., q * inv2 * inv * (-6.)],
            )
        } else {
            (self.dv - q * r.dv) / r.v
        };
        Self { v: q, dv }
    }
}
impl<T: Real, const D2: bool> Add<f64> for Jet1<T, D2> {
    type Output = Self;
    fn add(self, r: f64) -> Self {
        Self {
            v: self.v + r,
            dv: self.dv,
        }
    }
}
impl<T: Real, const D2: bool> Sub<f64> for Jet1<T, D2> {
    type Output = Self;
    fn sub(self, r: f64) -> Self {
        Self {
            v: self.v - r,
            dv: self.dv,
        }
    }
}
impl<T: Real, const D2: bool> Mul<f64> for Jet1<T, D2> {
    type Output = Self;
    fn mul(self, r: f64) -> Self {
        Self {
            v: self.v * r,
            dv: self.dv * r,
        }
    }
}
impl<T: Real, const D2: bool> Div<f64> for Jet1<T, D2> {
    type Output = Self;
    fn div(self, r: f64) -> Self {
        Self {
            v: self.v / r,
            dv: self.dv / r,
        }
    }
}
impl_jet1_assign!(AddAssign, add_assign, +);
impl_jet1_assign!(SubAssign, sub_assign, -);
impl_jet1_assign!(MulAssign, mul_assign, *);
impl_jet1_assign!(DivAssign, div_assign, /);

impl<T: Real, const D2: bool> Real for Jet1<T, D2> {
    fn has_nested_derivatives() -> bool {
        true
    }
    fn derivative_order() -> usize {
        (T::derivative_order() + 1).max(if D2 { 2 } else { 1 })
    }
    fn needs_second_order() -> bool {
        Self::derivative_order() >= 2
    }
    fn from_f64(x: f64) -> Self {
        Self::constant(T::from_f64(x))
    }
    fn val(self) -> f64 {
        self.v.val()
    }
    fn all_lanes_finite(&self) -> bool {
        self.v.all_lanes_finite() && self.dv.all_lanes_finite()
    }
    fn same_value_and_risk(&self, other: &Self) -> bool {
        self.v.same_value_and_risk(&other.v) && self.dv.same_value_and_risk(&other.dv)
    }
    fn has_extreme_derivative_lanes(&self) -> bool {
        self.v.has_extreme_derivative_lanes()
            || !lane_in_division_box(self.dv.val())
            || self.dv.has_extreme_derivative_lanes()
    }
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.v.has_nonzero_derivative_lanes()
            || self.dv.val() != 0.0
            || self.dv.has_nonzero_derivative_lanes()
    }
    fn lift_jet2_fn(
        inputs: &[Self],
        value: f64,
        grad: impl Fn(usize) -> Wide,
        hess: impl Fn(usize, usize) -> Wide,
    ) -> Self {
        let xs: Vec<_> = inputs.iter().map(|x| x.v).collect();
        Self {
            v: T::lift_jet2_fn(&xs, value, &grad, &hess),
            dv: Self::local_tangent(inputs, 1, |_, i| grad(i), |_, i, j| hess(i, j)),
        }
    }

    fn lift_jet2_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[Jet2Term<M>],
    ) -> Self {
        Self {
            v: T::lift_jet2_terms(&inputs.map(|x| x.v), value, terms),
            dv: Self::local_tangent(
                inputs,
                terms.len(),
                |k, i| terms[k].grad[i],
                |k, i, j| terms[k].hess[i][j],
            ),
        }
    }

    fn sum_products<const M: usize>(terms: &[(Wide, [Self; M])]) -> Self {
        Self::product_rule(terms, |xs| xs.map(|x| x.v), T::sum_products)
    }

    fn sum_product_terms(terms: &[(Wide, impl AsRef<[Self]>)]) -> Self {
        Self::product_rule(
            terms,
            |xs| xs.as_ref().iter().map(|x| x.v).collect::<Vec<_>>(),
            T::sum_product_terms,
        )
    }

    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        let dv = if self.v.val() == 0.0 {
            self.dv * 0.0
        } else {
            self.dv / (s * 2.0)
        };
        Self { v: s, dv }
    }
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            dv: self.exp_tangent(|| e),
        }
    }
    fn exp_m1(self) -> Self {
        Self {
            v: self.v.exp_m1(),
            dv: self.exp_tangent(|| self.v.exp()),
        }
    }
    fn ln(self) -> Self {
        Self {
            v: self.v.ln(),
            dv: self.dv / self.v,
        }
    }
    fn ln_1p(self) -> Self {
        Self {
            v: self.v.ln_1p(),
            dv: self.dv / (T::one() + self.v),
        }
    }
    fn sin(self) -> Self {
        Self {
            v: self.v.sin(),
            dv: self.v.cos() * self.dv,
        }
    }
    fn cos(self) -> Self {
        Self {
            v: self.v.cos(),
            dv: -self.v.sin() * self.dv,
        }
    }
    fn tan(self) -> Self {
        let c = self.v.cos();
        Self {
            v: self.v.tan(),
            dv: self.dv / (c * c),
        }
    }
    fn atan(self) -> Self {
        Self {
            v: self.v.atan(),
            dv: if self.v.val().abs() > 1e100 {
                (self.dv / self.v) / (self.v + T::one() / self.v)
            } else {
                self.dv / (T::one() + self.v * self.v)
            },
        }
    }
    fn sinh(self) -> Self {
        Self {
            v: self.v.sinh(),
            dv: self.v.cosh() * self.dv,
        }
    }
    fn cosh(self) -> Self {
        Self {
            v: self.v.cosh(),
            dv: self.v.sinh() * self.dv,
        }
    }
    fn tanh(self) -> Self {
        let th = self.v.tanh();
        Self {
            v: th,
            dv: if self.v.val().abs() < 2. {
                (T::one() - th * th) * self.dv
            } else {
                let log = self.v.abs() * (-2.);
                let den = log.exp() + 1.;
                if log.val() < -600. {
                    Self::exp_product(log, self.dv, 4.) / (den * den)
                } else {
                    log.exp() * (4.) / (den * den) * self.dv
                }
            },
        }
    }
    fn erf(self) -> Self {
        Self {
            v: self.v.erf(),
            dv: self.erf_tangent(FRAC_2_SQRT_PI),
        }
    }
    fn erfc(self) -> Self {
        Self {
            v: self.v.erfc(),
            dv: self.erf_tangent(-FRAC_2_SQRT_PI),
        }
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self {
            v: self.v.mul_add(a.v, b.v),
            dv: self.product_tangent(&a, Some(&b)),
        }
    }
    fn norm_cdf(self) -> Self {
        Self {
            v: self.v.norm_cdf(),
            dv: if self.v.val().abs() > GAUSSIAN_DIRECT_LIMIT {
                self.gaussian_tangent(false)
            } else {
                self.v.norm_pdf() * self.dv
            },
        }
    }
    fn norm_pdf(self) -> Self {
        let p = self.v.norm_pdf();
        Self {
            v: p,
            dv: if self.v.val().abs() > GAUSSIAN_DIRECT_LIMIT {
                self.gaussian_tangent(true)
            } else {
                -(self.v * p) * self.dv
            },
        }
    }
    fn abs(self) -> Self {
        if self.v.val() < 0.0 { -self } else { self }
    }
    fn max_val(self, o: Self) -> Self {
        if o.v.val().is_nan() || self.v.val() >= o.v.val() {
            self
        } else {
            o
        }
    }
    fn min_val(self, o: Self) -> Self {
        if o.v.val().is_nan() || self.v.val() <= o.v.val() {
            self
        } else {
            o
        }
    }
    fn pow(self, exp: Self) -> Self {
        if !exp.has_nonzero_derivative_lanes() {
            return self.powf(exp.val());
        }
        let v = self.v.pow(exp.v);
        let x = self.v.val();
        let y = exp.v.val();
        let dv = if x.is_finite()
            && y.is_finite()
            && (x <= 0.
                || !power_in_range(x, y, v.val())
                || !lane_in_division_box(self.dv.val())
                || !lane_in_division_box(exp.dv.val()))
        {
            self.power_tangent(exp, v.val())
        } else {
            v * (exp.dv * self.v.ln() + exp.v * self.dv / self.v)
        };
        Self { v, dv }
    }
    fn powf(self, exp: f64) -> Self {
        if exp == 0.0 {
            Self::one()
        } else if exp == 1.0 {
            self
        } else if exp == 2.0 {
            if lane_in_division_box(self.v.val()) && lane_in_division_box(self.dv.val()) {
                self * self
            } else {
                Self {
                    v: self.v * self.v,
                    dv: T::sum_products(&[(Wide::from_f64(2.), [self.v, self.dv])]),
                }
            }
        } else {
            let v = self.v.powf(exp);
            let x = self.v.val();
            let dv = if x.is_finite()
                && exp.is_finite()
                && !v.val().is_nan()
                && !power_in_range(x, exp, v.val())
            {
                self.power_tangent(Self::from_f64(exp), v.val())
            } else {
                self.v.powf(exp - 1.) * exp * self.dv
            };
            Self { v, dv }
        }
    }
}
