use ql_ad::Real;
use std::cmp::Ordering;
use std::f64::consts::FRAC_2_SQRT_PI;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// One forward tangent over a live scalar for implicit calibration sensitivities.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Jet1<T: Real, const FORCE_SECOND_ORDER: bool> {
    pub(crate) v: T,
    pub(crate) dv: T,
}
impl<T: Real, const D2: bool> Jet1<T, D2> {
    #[inline]
    pub(crate) fn constant(v: T) -> Self {
        Self { v, dv: T::zero() }
    }
    #[inline]
    pub(crate) fn variable(v: T) -> Self {
        Self { v, dv: T::one() }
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
            dv: self.dv * r.v + self.v * r.dv,
        }
    }
}
impl<T: Real, const D2: bool> Div for Jet1<T, D2> {
    type Output = Self;
    fn div(self, r: Self) -> Self {
        let q = self.v / r.v;
        Self {
            v: q,
            dv: (self.dv - q * r.dv) / r.v,
        }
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
    fn needs_second_order() -> bool {
        D2 || T::needs_second_order()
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
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.v.has_nonzero_derivative_lanes()
            || self.dv.val() != 0.0
            || self.dv.has_nonzero_derivative_lanes()
    }
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        let dv = if self.v.val() == 0.0
            && !self.dv.has_nonzero_derivative_lanes()
            && self.dv.val() == 0.0
        {
            T::zero()
        } else {
            self.dv / (s * 2.0)
        };
        Self { v: s, dv }
    }
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            dv: e * self.dv,
        }
    }
    fn exp_m1(self) -> Self {
        Self {
            v: self.v.exp_m1(),
            dv: self.v.exp() * self.dv,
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
            dv: self.dv / (T::one() + self.v * self.v),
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
            dv: (T::one() - th * th) * self.dv,
        }
    }
    fn erf(self) -> Self {
        Self {
            v: self.v.erf(),
            dv: (-(self.v * self.v)).exp() * FRAC_2_SQRT_PI * self.dv,
        }
    }
    fn erfc(self) -> Self {
        Self {
            v: self.v.erfc(),
            dv: (-(self.v * self.v)).exp() * (-FRAC_2_SQRT_PI) * self.dv,
        }
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
    fn norm_cdf(self) -> Self {
        Self {
            v: self.v.norm_cdf(),
            dv: self.v.norm_pdf() * self.dv,
        }
    }
    fn norm_pdf(self) -> Self {
        let p = self.v.norm_pdf();
        Self {
            v: p,
            dv: -(self.v * p) * self.dv,
        }
    }
    fn abs(self) -> Self {
        if self.v.val() < 0.0 { -self } else { self }
    }
    fn max_val(self, o: Self) -> Self {
        if self.v.val() >= o.v.val() { self } else { o }
    }
    fn min_val(self, o: Self) -> Self {
        if self.v.val() <= o.v.val() { self } else { o }
    }
    fn pow(self, exp: Self) -> Self {
        let p = self.v.pow(exp.v);
        Self {
            v: p,
            dv: p * (exp.dv * self.v.ln() + exp.v * self.dv / self.v),
        }
    }
    fn powf(self, exp: f64) -> Self {
        if exp == 0.0 {
            Self::one()
        } else {
            Self {
                v: self.v.powf(exp),
                dv: self.v.powf(exp - 1.0) * exp * self.dv,
            }
        }
    }
}
