//! Checked unit-notional option prices and annual implied volatilities.
use crate::{bachelier_price, implied_normal_vol};
use ql_ad::{Real, TapeScope};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OptionletModel<T: Real = f64> {
    Normal,
    ShiftedLognormal { shift: T },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum OptionletError {
    #[error("invalid optionlet rate, time, volatility or displacement")]
    InvalidInput,
    #[error("price is outside the finite-volatility range")]
    PriceBounds,
    #[error("optionlet price does not identify volatility")]
    NotIdentified,
    #[error("unrepresentable price or implied volatility")]
    Numerical,
}

impl<T: Real> OptionletModel<T> {
    fn coordinates(self, f: T, k: T) -> Result<(T, T), OptionletError> {
        if !f.all_lanes_finite() || !k.all_lanes_finite() {
            return Err(OptionletError::InvalidInput);
        }
        match self {
            Self::Normal => Ok((f, k)),
            Self::ShiftedLognormal { shift } => {
                let (f, k) = (f + shift, k + shift);
                if !shift.all_lanes_finite()
                    || shift.val() < 0.
                    || !f.all_lanes_finite()
                    || !k.all_lanes_finite()
                    || f.val() <= 0.
                    || k.val() < 0.
                {
                    Err(OptionletError::InvalidInput)
                } else {
                    Ok((f, k))
                }
            }
        }
    }
    /// No discount, notional or accrual factor is included.
    pub fn unit_price(
        self,
        forward: T,
        strike: T,
        time: f64,
        vol: T,
        call: bool,
    ) -> Result<T, OptionletError> {
        TapeScope::rollback_on_err(|| {
            if !time.is_finite() || time < 0. || !vol.all_lanes_finite() || vol.val() < 0. {
                return Err(OptionletError::InvalidInput);
            }
            let (f, k) = self.coordinates(forward, strike)?;
            let t = T::from_f64(time);
            let price = match self {
                Self::Normal => bachelier_price(f, k, vol, t, T::one(), call),
                Self::ShiftedLognormal { .. } => {
                    crate::black::black76_with_difference(f, k, forward - strike, vol, t, call)
                }
            };
            (price.all_lanes_finite() && price.val() >= 0.)
                .then_some(price)
                .ok_or(OptionletError::Numerical)
        })
    }
}
impl OptionletModel<f64> {
    /// Invert an undiscounted price. Zero time and a zero displaced strike
    /// have no identifiable volatility; intrinsic at a regular expiry maps to zero.
    pub fn implied_vol(
        self,
        forward: f64,
        strike: f64,
        time: f64,
        price: f64,
        call: bool,
    ) -> Result<f64, OptionletError> {
        let (f, k) = self.coordinates(forward, strike)?;
        if !time.is_finite() || time < 0. || !price.is_finite() {
            return Err(OptionletError::InvalidInput);
        }
        let d = forward - strike;
        let intrinsic = (if call { d } else { -d }).max(0.);
        if price < intrinsic {
            return Err(OptionletError::PriceBounds);
        }
        if time == 0. || (matches!(self, Self::ShiftedLognormal { .. }) && k == 0.) {
            return if price == intrinsic {
                Err(OptionletError::NotIdentified)
            } else {
                Err(OptionletError::PriceBounds)
            };
        }
        if matches!(self, Self::ShiftedLognormal { .. }) && price >= if call { f } else { k } {
            return Err(OptionletError::PriceBounds);
        }
        if price == intrinsic {
            return Ok(0.);
        }
        let iv = match self {
            Self::Normal => implied_normal_vol(f, k, time, price, call),
            Self::ShiftedLognormal { .. } => {
                crate::black::implied_black_with_difference(f, k, d, time, price, call)
            }
        }
        .map_err(|_| OptionletError::Numerical)?;
        (iv.is_finite() && iv >= 0.)
            .then_some(iv)
            .ok_or(OptionletError::Numerical)
    }
}
