#![feature(min_specialization, portable_simd)]
use ql_ad::Real;

// Evaluate sigma² z²/2. Extreme units can make either square unrepresentable
// even when the dimensionless loading sigma z is ordinary.
#[inline]
fn diffusion_exponent<T: Real>(
    sigma: T,
    z: time_changed_and_sato::Cx<T>,
) -> time_changed_and_sato::Cx<T> {
    let s = sigma.val();
    let f = z.re.val().abs().max(z.im.val().abs());
    if (s == 0. || (1e-150..=1e150).contains(&s)) && (f == 0. || (1e-150..=1e150).contains(&f)) {
        z.mul(z).scale(sigma * sigma * 0.5)
    } else {
        let w = z.scale(sigma);
        time_changed_and_sato::Cx::new((w.re - w.im) * (w.re * 0.5 + w.im * 0.5), w.re * w.im)
    }
}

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
    /// Exact conditional Gaussian law at a fixed jump count, when available.
    #[doc(hidden)]
    fn conditional_merton(&self) -> Option<MertonJumpDiffusion<T>> {
        None
    }
    /// Optional terminal law for resolving narrow conditional distributions.
    #[doc(hidden)]
    fn conditional_component(&self) -> Option<LevyComponent<T>> {
        self.conditional_merton().map(Into::into)
    }
    /// Real part of psi(beta + i u) - psi(beta) under an exponential tilt.
    /// The optional direct form avoids subtracting two large stock moments.
    #[doc(hidden)]
    fn tilted_real_exponent(&self, u: T, _beta: T) -> Option<T> {
        self.gaussian_diffusion_vol().map(|sigma| {
            let v = sigma * u;
            -v * v * 0.5
        })
    }
    /// Optional pricing exponent with the linear jump mean subtracted.
    /// The matching martingale compensator is computed from its stock moment.
    #[doc(hidden)]
    fn centered_exponent(&self, _u: T, _beta: T) -> Option<(T, T)> {
        None
    }
    /// Optional centered Sato increment for nearby scales a <= b. With
    /// z = eta + i*u and K(z) = log E[exp(z X_1)], return the real and
    /// imaginary parts of K(b*z) - K(a*z) - step*z*K'(0). The caller
    /// computes step = b - a before rounding the two scales separately.
    /// Return None to use the difference of the marginal pricing exponents.
    #[doc(hidden)]
    fn centered_increment(&self, u: T, eta: T, a: T, b: T, step: T) -> Option<(T, T)> {
        let sigma = self.gaussian_diffusion_vol()?;
        let z = time_changed_and_sato::Cx::new(eta, u);
        let diffusion = diffusion_exponent(sigma, z).scale(step * (a + b));
        Some((diffusion.re, diffusion.im))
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
