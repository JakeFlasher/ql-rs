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

fn bs_call_put(s: f64, k: f64, t: f64, r: f64, q: f64, sigma: f64) -> (f64, f64) {
    let price = |call| ql_vol::black_scholes_price(s, k, sigma, t, r, q, call);
    (price(true), price(false))
}
