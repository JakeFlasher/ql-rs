//! Foundational equity, dividend, dilution, corporate-action, parity,
//! American/exotic option, volatility-smile, variance-swap, and
//! stochastic-volatility / jump-diffusion analytics.

mod american_and_exotic_options;
mod dividends_dilution_and_parity;
mod smile_replication_and_varswap;
mod stochastic_vol_jump_and_fourier;

pub use american_and_exotic_options::*;
pub use dividends_dilution_and_parity::*;
pub use smile_replication_and_varswap::*;
pub use stochastic_vol_jump_and_fourier::*;

fn bs_call_put(s: f64, k: f64, t: f64, r: f64, b: f64, sigma: f64) -> (f64, f64) {
    let df = (-r * t).exp();
    let fwd = s * ((r - b) * t).exp();
    let vol_sqrt_t = sigma * t.sqrt();
    let d1 = ((fwd / k).ln() + 0.5 * sigma * sigma * t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let call = df
        * (fwd * ql_math::distributions::norm_cdf(d1) - k * ql_math::distributions::norm_cdf(d2));
    let put = df
        * (k * ql_math::distributions::norm_cdf(-d2) - fwd * ql_math::distributions::norm_cdf(-d1));
    (call, put)
}
