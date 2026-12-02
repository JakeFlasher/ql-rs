#![allow(dead_code)]

use ql_time::Date;

pub fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

pub fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "actual={actual} vs expected={expected} (diff={}, tol={tol})",
        (actual - expected).abs()
    );
}
