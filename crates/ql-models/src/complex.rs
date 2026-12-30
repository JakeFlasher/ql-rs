use ql_ad::Real;
use std::ops::{Add, Div, Mul, Neg, Sub};
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Complex<T: Real> {
    pub re: T,
    pub im: T,
}
impl<T: Real> Complex<T> {
    pub fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
    pub fn from_real(re: T) -> Self {
        Self { re, im: T::zero() }
    }
    pub fn from_f64(re: f64, im: f64) -> Self {
        Self {
            re: T::from_f64(re),
            im: T::from_f64(im),
        }
    }
    pub fn i() -> Self {
        Self::from_f64(0., 1.)
    }
    pub fn zero() -> Self {
        Self::from_real(T::zero())
    }
    pub fn one() -> Self {
        Self::from_real(T::one())
    }
    pub fn norm_sqr(self) -> T {
        self.re * self.re + self.im * self.im
    }
    // Scale only where a direct square can overflow or lose precision to underflow.
    // The common factor cancels, so it can be passive even for active coordinates.
    #[inline]
    fn rescaled(self) -> Option<(Self, T)> {
        let m = self.re.val().abs().max(self.im.val().abs());
        if (1e-150..=1e150).contains(&m) || m == 0. || !m.is_finite() {
            None
        } else {
            let scale = T::from_f64(m);
            Some((self / scale, scale))
        }
    }
    pub fn abs(self) -> T {
        match self.rescaled() {
            Some((z, scale)) => z.norm_sqr().sqrt() * scale,
            None => self.norm_sqr().sqrt(),
        }
    }
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    pub fn exp(self) -> Self {
        let r = self.re.exp();
        Self::new(r * self.im.cos(), r * self.im.sin())
    }
    pub fn sqrt(self) -> Self {
        if self.re.val() == 0. && self.im.val() == 0. {
            return Self::zero();
        }
        let dominant = |z: Self| {
            let a = if z.re.val() >= 0. { z.re } else { -z.re };
            ((z.norm_sqr().sqrt() + a) * 0.5).sqrt()
        };
        let u = match self.rescaled() {
            Some((z, scale)) => dominant(z) * scale.sqrt(),
            None => dominant(self),
        };
        if self.re.val() >= 0. {
            Self::new(u, self.im / (u * 2.))
        } else {
            let sign = if self.im.val() >= 0. { 1. } else { -1. };
            let v = u * sign;
            Self::new(self.im / (v * 2.), v)
        }
    }
    pub fn arg(self) -> T {
        if self.im.val().abs() > self.re.val().abs() {
            // Use the bounded ratio even for active points close to the imaginary axis.
            let vertical = std::f64::consts::FRAC_PI_2.copysign(self.im.val());
            T::from_f64(vertical) - (self.re / self.im).atan()
        } else {
            let atan_ratio = (self.im / self.re).atan();
            if self.re.val() > 0. {
                atan_ratio
            } else if self.im.val() >= 0. {
                atan_ratio + std::f64::consts::PI
            } else {
                atan_ratio - std::f64::consts::PI
            }
        }
    }
    pub fn ln(self) -> Self {
        match self.rescaled() {
            Some((z, scale)) => Self::new(z.norm_sqr().ln() * 0.5 + scale.ln(), z.arg()),
            None => Self::new(self.norm_sqr().sqrt().ln(), self.arg()),
        }
    }
}
impl<T: Real> Add for Complex<T> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}
impl<T: Real> Sub for Complex<T> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}
impl<T: Real> Mul for Complex<T> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl<T: Real> Div for Complex<T> {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let quotient = |a: Self, b: Self| {
            let d = b.norm_sqr();
            Self::new(
                (a.re * b.re + a.im * b.im) / d,
                (a.im * b.re - a.re * b.im) / d,
            )
        };
        if let Some((b, scale)) = o.rescaled() {
            // A representable quotient may still overflow the two-term numerator.
            if scale.val() < 1.
                && self.re.val().abs().max(self.im.val().abs()) > (f64::MAX / 2.) * scale.val()
            {
                return quotient(self, b) / scale;
            }
            quotient(self / scale, b)
        } else if let Some((a, scale)) = self.rescaled() {
            quotient(a, o) * scale
        } else {
            quotient(self, o)
        }
    }
}
impl<T: Real> Neg for Complex<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}
impl<T: Real> Add<T> for Complex<T> {
    type Output = Self;
    fn add(self, x: T) -> Self {
        Self::new(self.re + x, self.im)
    }
}
impl<T: Real> Sub<T> for Complex<T> {
    type Output = Self;
    fn sub(self, x: T) -> Self {
        Self::new(self.re - x, self.im)
    }
}
impl<T: Real> Mul<T> for Complex<T> {
    type Output = Self;
    fn mul(self, x: T) -> Self {
        Self::new(self.re * x, self.im * x)
    }
}
impl<T: Real> Div<T> for Complex<T> {
    type Output = Self;
    fn div(self, x: T) -> Self {
        Self::new(self.re / x, self.im / x)
    }
}
