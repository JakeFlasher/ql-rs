//! Fixed-income, credit-affine, convertible-indenture, and structural bond analytics.

pub mod convertible_indentures;
pub mod core_bonds;
mod fixed_bond_helper;
pub use fixed_bond_helper::FixedBondCurveHelper;
mod fixed_schedule;
pub use fixed_schedule::FixedBondPayments;
pub mod credit_affine_models;
pub mod dated_fixed;
pub mod spreads_repo_futures;
pub mod structural_literature;

pub use convertible_indentures::*;
pub use core_bonds::*;
pub use credit_affine_models::*;
pub use dated_fixed::*;
pub use spreads_repo_futures::*;
pub use structural_literature::*;

use ql_math::norm_cdf;

pub(crate) fn brc_log_price_ratio(numerator: f64, denominator: f64) -> f64 {
    let ratio = numerator / denominator;
    if ratio.is_finite() && ratio > 0.0 {
        ratio.ln()
    } else {
        numerator.ln() - denominator.ln()
    }
}

pub(crate) fn de_spiegeleer_bsm_call(
    spot: f64,
    strike: f64,
    dividend_yield: f64,
    maturity: f64,
    risk_free_rate: f64,
    volatility: f64,
) -> f64 {
    let sigma_sqrt_t = volatility * maturity.sqrt();
    let d1 = (brc_log_price_ratio(spot, strike)
        + (risk_free_rate - dividend_yield + 0.5 * volatility * volatility) * maturity)
        / sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;
    spot * (-dividend_yield * maturity).exp() * norm_cdf(d1)
        - strike * (-risk_free_rate * maturity).exp() * norm_cdf(d2)
}

pub(crate) fn cont_annuity(rate: f64, t: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let x = rate * t;
    if x.abs() < 1e-4 {
        t * (1.0 - 0.5 * x + x.powi(2) / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
    } else {
        -(-x).exp_m1() / rate
    }
}
