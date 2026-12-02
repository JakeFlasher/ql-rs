#![allow(dead_code)]

use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_time::Date;

pub fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

pub fn ymd(y: i32, m: u8, day: u8) -> Date {
    d(y, m, day)
}

pub fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual} != expected {expected} (diff {}, tol {tol})",
        (actual - expected).abs()
    );
}

pub fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() < tol,
        "actual {actual} != expected {expected} (diff {}, tol {tol})",
        (actual - expected).abs()
    );
}

#[derive(Clone, Copy, Debug)]
pub struct Curve<T = f64> {
    pub origin: Date,
    pub r: T,
    pub slope: f64,
}

impl<T> Curve<T> {
    pub fn new(origin: Date, r: T, slope: f64) -> Self {
        Self { origin, r, slope }
    }

    pub fn flat(origin: Date, r: T) -> Self {
        Self {
            origin,
            r,
            slope: 0.0,
        }
    }
}

impl<T: Real> YieldTermStructure<T> for Curve<T> {
    fn reference_date(&self) -> Date {
        self.origin
    }
    fn discount_factor(&self, t: f64) -> T {
        (-(self.r + 0.5 * self.slope * t) * t).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        self.r + 0.5 * self.slope * t
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        self.r + self.slope * t
    }
}
