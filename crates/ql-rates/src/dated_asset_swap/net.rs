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
    pub(super) fn value(self) -> T {
        if self.finite()
            && (self.0.has_nonzero_derivative_lanes() || self.1.has_nonzero_derivative_lanes())
        {
            let one = ql_ad::ScaledJetCoeff::from_f64(1.0);
            return T::lift_jet2(
                &[self.0, self.1],
                self.0.val() + self.1.val(),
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
        const SPLIT: f64 = 134_217_729.0;
        let h = a * b;
        let ca = a * SPLIT;
        let cb = b * SPLIT;
        let err = if ca.all_lanes_finite() && cb.all_lanes_finite() {
            let a_hi = ca - (ca - a);
            let a_lo = a - a_hi;
            let b_hi = cb - (cb - b);
            let b_lo = b - b_hi;
            let err = ((a_hi * b_hi - h) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
            if err.all_lanes_finite() {
                err
            } else {
                T::from_f64(a.val().mul_add(b.val(), -h.val()))
            }
        } else {
            T::from_f64(a.val().mul_add(b.val(), -h.val()))
        };
        Self(h, err)
    }
    pub(super) fn times(self, x: T) -> Self {
        let Self(h, e) = Self::two_prod(self.0, x);
        Self::sum(h, e + self.1 * x)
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
        if slope.0.val() + slope.1.val() == 0. {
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
