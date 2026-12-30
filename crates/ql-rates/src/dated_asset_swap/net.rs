//! Keep small income and price points separate from the rounded gross
//! principal until legal cash has been netted or an affine root extracted.
use super::AssetSwapFair;
use ql_ad::Real;
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Amount<T: Real>(T, T);
impl<T: Real> Amount<T> {
    pub(super) fn of(x: T) -> Self {
        Self(x, T::zero())
    }
    pub(super) fn zero() -> Self {
        Self::of(T::zero())
    }
    pub(super) fn primal(self) -> f64 {
        self.0.val() + self.1.val()
    }
    pub(super) fn value(self) -> T {
        if self.finite()
            && (self.0.has_nonzero_derivative_lanes() || self.1.has_nonzero_derivative_lanes())
        {
            let one = ql_ad::ScaledJetCoeff::from_f64(1.0);
            return T::lift_jet2(
                &[self.0, self.1],
                self.primal(),
                &ql_ad::Jet2Term {
                    grad: [one, one],
                    ..ql_ad::Jet2Term::zero()
                },
            );
        }
        self.0 + self.1
    }
    pub(super) fn finite(self) -> bool {
        self.0.all_lanes_finite() && self.1.all_lanes_finite()
    }
    fn sum(a: T, b: T) -> Self {
        let s = a + b;
        let v = s - a;
        Self(s, (a - (s - v)) + (b - v))
    }
    fn two_prod(a: T, b: T) -> Self {
        let h = a * b;
        let err = if a.has_nonzero_derivative_lanes() || b.has_nonzero_derivative_lanes() {
            let one = ql_ad::ScaledJetCoeff::from_f64(1.);
            T::sum_products(&[(one, [a, b]), (-one, [h, T::one()])])
        } else {
            T::from_f64(a.val().mul_add(b.val(), -h.val()))
        };
        Self(h, err)
    }
    pub(super) fn times(self, x: T) -> Self {
        let Self(h, e) = Self::two_prod(self.0, x);
        Self::sum(h, e + self.1 * x)
    }
    // Sum a funded coupon and retain its residual until the principal
    // exchanges have been netted. Individual products may exceed f64.
    pub(super) fn funded(self, lines: impl IntoIterator<Item = (Self, T, T)>) -> Self {
        let one = ql_ad::ScaledJetCoeff::from_f64(1.);
        let mut terms = Vec::new();
        for (ann, rate, gearing) in lines {
            for n in [self.0, self.1] {
                if n.val() == 0. && !n.has_nonzero_derivative_lanes() {
                    continue;
                }
                for a in [ann.0, ann.1] {
                    if a.val() != 0. || a.has_nonzero_derivative_lanes() {
                        terms.push((one, [n, a, rate, gearing]));
                    }
                }
            }
        }
        let hi = T::sum_products(&terms);
        if !hi.all_lanes_finite() {
            return Self::of(hi);
        }
        terms.push((-one, [hi, T::one(), T::one(), T::one()]));
        Self(hi, T::sum_products(&terms))
    }

    pub(super) fn over(self, x: T) -> Self {
        let q = self.0 / x;
        if !q.all_lanes_finite() {
            return Self::of(q);
        }
        let Self(p, e) = Self::two_prod(q, x);
        Self::sum(q, ((self.0 - p) - e + self.1) / x)
    }
    pub(super) fn root(self, slope: Self, valid: impl FnOnce(f64) -> bool) -> AssetSwapFair<T> {
        if slope.primal() == 0. {
            return AssetSwapFair::Unidentifiable;
        }
        let q = self.0 / slope.0;
        if !q.all_lanes_finite() {
            return AssetSwapFair::Inadmissible;
        }
        let correction = (self - slope.times(q)).value() / slope.value();
        let x = q + correction;
        if x.all_lanes_finite() && valid(x.val()) {
            AssetSwapFair::Value(x)
        } else {
            AssetSwapFair::Inadmissible
        }
    }
}
impl<T: Real> std::ops::Add for Amount<T> {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        let Self(h, e) = Self::sum(self.0, r.0);
        let Self(l, f) = Self::sum(self.1, r.1);
        let Self(h, e) = Self::sum(h, e + l);
        Self::sum(h, e + f)
    }
}
impl<T: Real> std::ops::Sub for Amount<T> {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        self + Self(-r.0, -r.1)
    }
}
// An expansion product sums the contributions of both limbs.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<T: Real> std::ops::Mul for Amount<T> {
    type Output = Self;
    fn mul(self, r: Self) -> Self {
        self.times(r.0) + self.times(r.1)
    }
}

impl Amount<f64> {
    pub(super) fn lift<T: Real>(self) -> Amount<T> {
        Amount(T::from_f64(self.0), T::from_f64(self.1))
    }
}
