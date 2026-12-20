//! Dated tenor-basis smile transport for IBOR optionlets and European swaptions.
//!
//! Implements the frozen multiplicative-basis short-to-long optionlet smile
//! Jacobian and correlation transport together with the three-swap affine
//! terminal swap-rate (TSR) swaption smile transport of Schlenkrich & Ursachi
//! (2015), with strict calendar/tenor, positive-semidefinite correlation, full
//! Jacobian rank, and future-start level-notional swap checks.

pub mod optionlet;
pub mod swaption;

pub use optionlet::*;
pub use swaption::*;

use crate::{
    DatedCapFloorError, DatedSwaptionError, OptionletSurfaceError, SwaptionMatrixError,
    SwaptionVolQuote,
};
use ql_ad::Real;
use ql_curves::{DatedCashflowError, RateIndexError};
use ql_instruments::{DatedIborError, IborCouponError};
use ql_time::{Date, Period, TimeError};
use ql_vol::{OptionletError, OptionletModel};
use thiserror::Error;

/// Typed errors for dated tenor-basis optionlet and swaption smile transport.
#[derive(Debug, Error)]
pub enum TenorVolError {
    #[error("tenor transport requires term IBOR indices with whole-month tenors")]
    InvalidIndex,
    #[error(
        "target tenor ({target_months}M) must be an integer multiple of base tenor ({base_months}M)"
    )]
    IncompatibleTenors {
        base_months: i32,
        target_months: i32,
    },
    #[error("smile transport requires a strictly future fixing/exercise date, got {0:?}")]
    NonFutureFixing(Date),
    #[error("accrual fraction and gross deposit factors must be finite and strictly positive")]
    InvalidAccrual,
    #[error("component correlation matrix must be finite, unit-diagonal, symmetric, and PSD")]
    InvalidCorrelation,
    #[error("swaption transport requires a future-starting swap on or after as-of and exercise")]
    SeasonedSwap,
    #[error("swaption transport requires a strictly positive level notional across all coupons")]
    AmortizingNotional,
    #[error(
        "swaption transport payment dates do not match the configured payment lag or convention"
    )]
    UnsupportedPaymentLag,
    #[error("affine terminal swap-rate denominator is singular or unidentifiable")]
    UnidentifiableTsr,
    #[error("affine basis slope 1 + lambda must be finite and strictly positive")]
    InvalidSlope,
    #[error("fixed-leg annuities and scaling ratio must be finite and strictly positive")]
    InvalidAnnuity,
    #[error("base or transported annual volatility must be finite and nonnegative")]
    InvalidVolatility,
    #[error("calibration targets do not locally identify (rho_inf, beta) at full rank")]
    RankDeficient,
    #[error("correlation calibration failed to converge within quote tolerance")]
    NoConvergence,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Swap(#[from] DatedIborError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    SwaptionMatrix(#[from] SwaptionMatrixError),
    #[error(transparent)]
    OptionletSurface(#[from] OptionletSurfaceError),
    #[error(transparent)]
    CapFloor(#[from] DatedCapFloorError),
    #[error(transparent)]
    Swaption(#[from] DatedSwaptionError),
}

pub(crate) fn month_tenor(p: Period) -> Result<i32, TenorVolError> {
    crate::positive_period_months(p).ok_or(TenorVolError::InvalidIndex)
}

pub(crate) fn check_divisible_months(
    base: Period,
    target: Period,
) -> Result<(i32, i32), TenorVolError> {
    let b = month_tenor(base)?;
    let t = month_tenor(target)?;
    if t < b || t % b != 0 {
        return Err(TenorVolError::IncompatibleTenors {
            base_months: b,
            target_months: t,
        });
    }
    Ok((b, t))
}

/// Convert a base quote (`Normal` or `ShiftedLognormal`) at `(forward, strike, expiry)`
/// to an equivalent **annual Bachelier normal volatility** by matching undiscounted
/// option price, preserving 1st- and 2nd-order AD (`Dual` / `Dual2`) sensitivities
/// via two Implicit Function Theorem Newton steps where smooth.
pub fn to_normal_annual_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: f64,
    quote: SwaptionVolQuote<T>,
) -> Result<T, TenorVolError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !forward.all_lanes_finite()
            || !strike.all_lanes_finite()
            || !expiry.is_finite()
            || expiry <= 0.
            || !quote.volatility.all_lanes_finite()
            || quote.volatility.val() < 0.
        {
            return Err(TenorVolError::InvalidVolatility);
        }
        match quote.model {
            OptionletModel::Normal => Ok(quote.volatility),
            OptionletModel::ShiftedLognormal { shift } => {
                let f_s = forward + shift;
                let k_s = strike + shift;
                if !shift.all_lanes_finite()
                    || shift.val() < 0.
                    || !f_s.all_lanes_finite()
                    || !k_s.all_lanes_finite()
                    || f_s.val() <= 0.
                    || k_s.val() < 0.
                {
                    return Err(OptionletError::InvalidInput.into());
                }
                if k_s.val() == 0. {
                    if k_s.has_nonzero_derivative_lanes()
                        || quote.volatility.has_nonzero_derivative_lanes()
                    {
                        return Err(OptionletError::NotIdentified.into());
                    }
                    return Ok(T::zero());
                }
                let diff = forward - strike;
                if quote.volatility.val() == 0. {
                    if !quote.volatility.has_nonzero_derivative_lanes() {
                        return Ok(T::zero());
                    }
                    if diff.val() == 0. && !diff.has_nonzero_derivative_lanes() {
                        // Exact ATM right-derivative limit sigma_N / sigma_LN -> F + shift as sigma_LN -> 0+.
                        return Ok(f_s * quote.volatility);
                    }
                    return Err(OptionletError::NotIdentified.into());
                }
                let call = strike.val() >= forward.val();
                let price =
                    quote
                        .model
                        .unit_price(forward, strike, expiry, quote.volatility, call)?;
                let s0 = OptionletModel::Normal.implied_vol(
                    forward.val(),
                    strike.val(),
                    expiry,
                    price.val(),
                    call,
                )?;
                if !forward.has_nonzero_derivative_lanes()
                    && !strike.has_nonzero_derivative_lanes()
                    && !price.has_nonzero_derivative_lanes()
                {
                    return Ok(T::from_f64(s0));
                }
                if s0 == 0. {
                    return Err(OptionletError::NotIdentified.into());
                }
                let sqrt_t = expiry.sqrt();
                let inv_sqrt_2pi = std::f64::consts::TAU.sqrt().recip();
                let mut s = T::from_f64(s0);
                for _ in 0..2 {
                    let model_p =
                        OptionletModel::Normal.unit_price(forward, strike, expiry, s, call)?;
                    let z = diff / (s * sqrt_t);
                    let vega = (-z * z * 0.5).exp() * (sqrt_t * inv_sqrt_2pi);
                    if !vega.all_lanes_finite() || vega.val() <= 0. {
                        return Err(OptionletError::NotIdentified.into());
                    }
                    s -= (model_p - price) / vega;
                }
                if !s.all_lanes_finite() || s.val() < 0. {
                    return Err(TenorVolError::InvalidVolatility);
                }
                Ok(s)
            }
        }
    })
}
