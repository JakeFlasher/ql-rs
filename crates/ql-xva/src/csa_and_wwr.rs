//! Collateralized CSA, wrong-way risk, funding BSDE, margin/clearing/capital,
//! and bilateral close-out XVA engines.

use ql_ad::Real;

mod bilateral_closeout_and_swaps;
mod collateral_csa_mpor;
mod funding_bsde_xva;
mod margin_clearing_capital;
mod wrong_way_and_contagion;

pub use bilateral_closeout_and_swaps::*;
pub use collateral_csa_mpor::*;
pub use funding_bsde_xva::*;
pub use margin_clearing_capital::*;
pub use wrong_way_and_contagion::*;

// Flat continuously paid amount, including the removable pole at r + λ = 0.
pub(crate) fn annuity<T: Real>(rate: T, maturity: T) -> T {
    if rate.val() * maturity.val() == f64::INFINITY {
        return T::one() / rate;
    }
    maturity * ql_math::ou_moments::decay_ratio(rate * maturity)
}

fn default_probability<T: Real>(hazard: T, maturity: T) -> T {
    crate::metrics::default_mass(T::one(), hazard * maturity)
}

fn diffusion<T: Real>(sigma: T, time: T) -> T {
    if time.val() == 0. {
        T::zero()
    } else {
        sigma * time.sqrt()
    }
}

fn probability_positive<T: Real>(mean: T, width: T) -> T {
    if width.val() > 0. && mean.val().abs() < 80. * width.val() {
        (mean / width).norm_cdf()
    } else if mean.val() == 0. {
        T::from_f64(0.5)
    } else {
        T::from_f64(f64::from(mean.val() > 0.))
    }
}

// E[min(X⁺, h)] from a call spread on the smaller tail.
fn capped_epe<T: Real>(mean: T, width: T, h: T) -> T {
    if h.val() < 1e-7 * width.val() {
        // Integral of P(V > k) from zero to h for a narrow spread.
        h * probability_positive(mean - h * 0.5, width)
    } else if mean.val() > h.val() * 0.5 {
        h + (crate::bachelier_pos_mean(-mean, width) - crate::bachelier_pos_mean(h - mean, width))
    } else {
        crate::bachelier_pos_mean(mean, width) - crate::bachelier_pos_mean(mean - h, width)
    }
}

// Price the smaller tail once. Put-call parity preserves the signed mark
// in cost × E[X⁺] − benefit × E[X⁻] even when the two tails round together.
fn gaussian_charge<T: Real>(mean: T, width: T) -> impl Fn(T, T) -> T {
    let positive = mean.val() >= 0.;
    let minor = if positive { -mean } else { mean };
    let premium = if width.val() == 0. && mean.val() == 0. {
        minor * 0.5
    } else {
        crate::bachelier_pos_mean(minor, width)
    };
    move |cost, benefit| {
        let slope = if positive { cost } else { benefit };
        slope * mean + (cost - benefit) * premium
    }
}

// (Time, remaining fraction, discount) for the four equal exposure periods.
// The remaining fraction also applies to an infinitesimal maturity.
fn midpoints<T: Real>(rate: T, maturity: T) -> impl Iterator<Item = (T, f64, T)> {
    [0.125, 0.375, 0.625, 0.875].into_iter().map(move |f| {
        let t = maturity * f;
        (t, 1.0 - f, (-rate * t).exp())
    })
}

// An empty comparison with no underlying exposure has neutral multiplier.
pub(crate) fn exposure_multiplier<T: Real>(base: T, adjusted: T) -> T {
    if base.val() == 0.0 && adjusted.val() == 0.0 {
        T::one()
    } else {
        adjusted / base
    }
}
