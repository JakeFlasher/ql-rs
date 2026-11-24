use ql_ad::Real;
pub trait LevyModel<T: Real> {
    /// Certify a point strictly inside the exponential-moment strip.
    /// `None` means unknown, not unbounded; invalid process parameters are errors.
    fn exponential_moment_is_finite(&self, _beta: f64) -> Result<Option<bool>, &'static str> {
        Ok(None)
    }
    fn martingale_compensator(&self) -> T;
    fn char_exponent(&self, u: T) -> (T, T);
    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T);
    fn cumulants(&self, rate: T, div_yield: T, expiry: T) -> (T, T, T);
}
pub mod cgmy;
pub mod cos;
pub mod fft;
pub mod kou;
pub mod merton;
pub mod proj;
pub mod vg;
pub use cgmy::*;
pub use cos::*;
pub use fft::*;
pub use kou::*;
pub use merton::*;
pub use proj::*;
pub use vg::*;
