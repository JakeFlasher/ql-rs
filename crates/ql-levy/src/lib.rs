#![feature(min_specialization, portable_simd)]
use ql_ad::Real;
pub trait LevyModel<T: Real> {
    /// Certify a point strictly inside the exponential-moment strip.
    /// `None` means unknown, not unbounded; invalid process parameters are errors.
    fn exponential_moment_is_finite(&self, _beta: f64) -> Result<Option<bool>, &'static str> {
        Ok(None)
    }
    /// Exact unsquared diffusion volatility $\sigma \ge 0$ for pure-Gaussian models.
    #[doc(hidden)]
    fn gaussian_diffusion_vol(&self) -> Option<T> {
        None
    }
    fn martingale_compensator(&self) -> T;
    fn char_exponent(&self, u: T) -> (T, T);
    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T);
    fn cumulants(&self, rate: T, div_yield: T, expiry: T) -> (T, T, T);
}

#[inline]
pub(crate) fn intrinsic_value<T: Real>(
    spot: T,
    strike: T,
    option_type: ql_instruments::OptionType,
) -> T {
    if option_type.is_call() {
        (spot - strike).max_val(T::zero())
    } else {
        (strike - spot).max_val(T::zero())
    }
}

pub(crate) fn intrinsic_strip<T: Real>(
    spot: T,
    strikes: &[T],
    option_type: ql_instruments::OptionType,
) -> Vec<T> {
    strikes
        .iter()
        .map(|&k| intrinsic_value(spot, k, option_type))
        .collect()
}
pub mod cgmy;
pub mod cos;
pub mod fft;
pub mod kou;
pub mod merton;
pub mod multi_asset_fourier;
pub mod proj;
pub mod time_changed_and_sato;
pub mod vg;
pub use cgmy::*;
pub use cos::*;
pub use fft::*;
pub use kou::*;
pub use merton::*;
pub use multi_asset_fourier::*;
pub use proj::*;
pub use time_changed_and_sato::*;
pub use vg::*;
