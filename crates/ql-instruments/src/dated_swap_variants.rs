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
