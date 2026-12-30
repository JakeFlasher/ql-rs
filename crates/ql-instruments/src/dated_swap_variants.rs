//! Dated swap variants: [`DatedZeroCouponSwap`], [`DatedMultipleResetsSwap`],
//! [`DatedMultipleResetsSwapRateHelper`], [`DatedArithmeticAverageOis`],
//! [`DatedArithmeticOisRateHelper`], [`DatedBmaSwap`], [`DatedBmaSwapRateHelper`],
//! and [`DatedFrozenBmaCoupon`].

mod arithmetic_ois_bma;
mod frozen_bma_coupon;
mod multiple_resets;

pub use arithmetic_ois_bma::*;
pub use frozen_bma_coupon::*;
pub use multiple_resets::*;

use crate::{IborCouponError, OvernightCouponError};
use ql_curves::{DatedCashflowError, InterestRateError, RateIndexError};
use ql_time::TimeError;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum DatedSwapVariantError {
    #[error("invalid swap schedule, coupon period, or contractual terms")]
    InvalidTerms,
    #[error("invalid swap valuation input, non-positive compound factor, or non-finite result")]
    InvalidValue,
    #[error("no finite unique par spread in the positive-growth domain")]
    NoParSpread,
    #[error("future nonlinear triggered coupon requires an explicit joint rate law")]
    MissingJointLaw,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Rate(#[from] InterestRateError),
    #[error(transparent)]
    Ibor(#[from] IborCouponError),
    #[error(transparent)]
    Overnight(#[from] OvernightCouponError),
}

impl From<DatedCashflowError> for DatedSwapVariantError {
    fn from(err: DatedCashflowError) -> Self {
        match err {
            DatedCashflowError::Terms => Self::InvalidTerms,
            DatedCashflowError::Value => Self::InvalidValue,
            DatedCashflowError::Calendar(e) => Self::Calendar(e),
        }
    }
}

// Accrued cash needs the index only if its level or gearing risk is live.
// Full coupon reports still require the observed or projected index rate.
fn accrued_cash<T: ql_ad::Real>(
    fraction: f64,
    notional: f64,
    gearing: T,
    spread: T,
    matching_index: bool,
    coupon_rate: impl FnOnce() -> Result<T, DatedSwapVariantError>,
) -> Result<T, DatedSwapVariantError> {
    if !notional.is_finite()
        || notional < 0.
        || !gearing.all_lanes_finite()
        || !spread.all_lanes_finite()
    {
        return Err(DatedSwapVariantError::InvalidTerms);
    }
    if !matching_index {
        return Err(RateIndexError::WrongHistory.into());
    }
    let rate = if gearing.val() == 0. && !gearing.has_nonzero_derivative_lanes() {
        spread
    } else {
        coupon_rate()?
    };
    let cash = crate::overnight_coupon::scaled_cash(rate, fraction, notional);
    cash.all_lanes_finite()
        .then_some(cash)
        .ok_or(DatedSwapVariantError::InvalidValue)
}
