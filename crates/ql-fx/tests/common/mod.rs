#![allow(dead_code)]

use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_time::Date;

pub fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

pub fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{actual} vs {expected} (tol {tol})"
    );
}

pub struct SlopedCurve<T: Real> {
    pub origin: Date,
    pub r: T,
    pub s: f64,
}

impl<T: Real> YieldTermStructure<T> for SlopedCurve<T> {
    fn reference_date(&self) -> Date {
        self.origin
    }
    fn discount_factor(&self, t: f64) -> T {
        (-(self.r + self.s * t) * t).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        self.r + self.s * t
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        self.r + 2.0 * self.s * t
    }
}
