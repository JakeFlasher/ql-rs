//! Checked unit-notional option prices and annual implied volatilities.
use crate::bachelier_price;
use crate::implied::{Distribution, Otm, discounted_atm_inverse};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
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
        self.discounted_price(forward, strike, None, time, vol, T::one(), call)
    }

    /// Undiscounted option value with an independently evaluated forward minus
    /// strike. Supply the same economic difference, including its derivatives,
    /// when rounded gross or displaced levels no longer distinguish the two.
    pub fn unit_price_with_difference(
        self,
        forward: T,
        strike: T,
        gap: T,
        time: f64,
        vol: T,
        call: bool,
    ) -> Result<T, OptionletError> {
        self.discounted_price(forward, strike, Some(gap), time, vol, T::one(), call)
    }

    /// Include a nonnegative cash annuity in the option kernel. Extreme
    /// tails can be representable in cash units even when the unit price
    /// vanishes. A supplied gap has the same convention as `unit_price_with_difference`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn discounted_price(
        self,
        forward: T,
        strike: T,
        gap: Option<T>,
        time: f64,
        vol: T,
        cash: T,
        call: bool,
    ) -> Result<T, OptionletError> {
        TapeScope::rollback_on_err(|| {
            if !vol.all_lanes_finite()
                || vol.val() < 0.
                || !cash.all_lanes_finite()
                || cash.val() < 0.
            {
                return Err(OptionletError::InvalidInput);
            }
            let option = self.otm(forward, strike, gap, time)?;
            let (f, k, t) = (option.forward, option.strike, option.expiry);
            let price = match option.law {
                Distribution::Normal => bachelier_price(f, k, vol, t, cash, call),
                Distribution::Black { gap } => {
                    crate::black::black76_price_with_difference(f, k, gap, vol, t, cash, call)
                }
            };
            (price.all_lanes_finite() && price.val() >= 0.)
                .then_some(price)
                .ok_or(OptionletError::Numerical)
        })
    }

    fn otm(
        self,
        forward: T,
        strike: T,
        gap: Option<T>,
        time: f64,
    ) -> Result<Otm<T>, OptionletError> {
        if !time.is_finite() || time < 0. || gap.is_some_and(|x| !x.all_lanes_finite()) {
            return Err(OptionletError::InvalidInput);
        }
        let (f, k) = self.coordinates(forward, strike)?;
        let (f, k, law) = match (self, gap) {
            (Self::Normal, Some(d)) => (d, T::zero(), Distribution::Normal),
            (Self::Normal, None) => (f, k, Distribution::Normal),
            (Self::ShiftedLognormal { .. }, _) => (
                f,
                k,
                Distribution::Black {
                    gap: gap.unwrap_or_else(|| forward - strike),
                },
            ),
        };
        Ok(Otm {
            law,
            forward: f,
            strike: k,
            expiry: T::from_f64(time),
            discount: T::one(),
            premium: T::zero(),
            call: gap.map_or(forward.val() <= strike.val(), |d| d.val() <= 0.),
        })
    }

    /// Invert a discounted optionlet in the original cash units. The optional
    /// gap has the same meaning as in `discounted_price`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn implied_from_discounted_price(
        self,
        forward: T,
        strike: T,
        gap: Option<T>,
        time: f64,
        price: T,
        discount: T,
        call: bool,
    ) -> Result<T, OptionletError> {
        self.solve_discounted([forward, strike], gap, time, [price, discount], call, |q| {
            q.implied_vol(0)
        })
    }

    pub(crate) fn solve_discounted(
        self,
        [forward, strike]: [T; 2],
        gap: Option<T>,
        time: f64,
        [price, discount]: [T; 2],
        call: bool,
        solve: impl FnOnce(Otm<T>) -> Result<T, crate::VolError>,
    ) -> Result<T, OptionletError> {
        TapeScope::rollback_on_err(|| {
            if !price.all_lanes_finite() || !discount.all_lanes_finite() || discount.val() <= 0. {
                return Err(OptionletError::InvalidInput);
            }
            let mut option = self.otm(forward, strike, gap, time)?;
            let (a, b) = gap.map_or((forward, strike), |d| (d, T::zero()));
            let (long, short) = if call { (a, b) } else { (b, a) };
            let d = long.val() - short.val();
            let intrinsic = if d == f64::INFINITY {
                // In the normal law an undiscounted spread can overflow.
                ((Wide::from_f64(long.val()) - Wide::from_f64(short.val())) * discount.val())
                    .to_f64()
            } else {
                discount.val() * d.max(0.)
            };
            let black = matches!(self, Self::ShiftedLognormal { .. });
            if time == 0. || black && option.strike.val() == 0. {
                return if price.val() == intrinsic {
                    Err(OptionletError::NotIdentified)
                } else {
                    Err(OptionletError::PriceBounds)
                };
            }
            let cap = if call { option.forward } else { option.strike };
            if price.val() < intrinsic
                || black && price.val() > 0. && price.val() >= discount.val() * cap.val()
            {
                return Err(OptionletError::PriceBounds);
            }
            if price.val() == intrinsic {
                if d == 0. {
                    return discounted_atm_inverse(
                        black.then_some(option.forward),
                        option.expiry,
                        price,
                        discount,
                    )
                    .map_err(|_| OptionletError::Numerical);
                }
                // Away from ATM the zero-volatility quote has zero vega.
                let residual = if d > 0. {
                    let one = Wide::from_f64(1.);
                    T::sum_products(&[
                        (one, [price, T::one()]),
                        (-one, [discount, long]),
                        (one, [discount, short]),
                    ])
                } else {
                    price
                };
                return if residual.has_nonzero_derivative_lanes() {
                    Err(OptionletError::NotIdentified)
                } else {
                    Ok(T::zero())
                };
            }
            option.discount = discount;
            (option.premium, option.call) =
                crate::black::quoted_time_value(a, b, discount, price, call);
            let iv = if let Self::ShiftedLognormal { shift } = self
                && option.near_black_cap(option.premium.val() / discount.val())
            {
                let gap = Wide::from_f64(a.val()) - Wide::from_f64(b.val());
                let cap =
                    Wide::from_f64(forward.val().min(strike.val())) + Wide::from_f64(shift.val());
                option.implied_black_near_cap(price, call, gap, cap)
            } else {
                solve(option)
            }
            .map_err(|_| OptionletError::Numerical)?;
            (iv.all_lanes_finite() && iv.val() >= 0.)
                .then_some(iv)
                .ok_or(OptionletError::Numerical)
        })
    }
}
impl OptionletModel<f64> {
    /// Raw model OTM value and annual vega before cash scaling. The low
    /// limb retains the tail relative to the rounded shifted level.
    /// At zero volatility and fixed ATM use the right derivative.
    #[doc(hidden)]
    pub fn time_value_and_vega(
        self,
        forward: f64,
        strike: f64,
        time: f64,
        vol: f64,
    ) -> Result<(Wide, Wide), OptionletError> {
        if !vol.is_finite() || vol < 0. {
            return Err(OptionletError::InvalidInput);
        }
        let option = self.otm(forward, strike, None, time)?;
        let black = matches!(self, Self::ShiftedLognormal { .. });
        if black && option.strike == 0. {
            return Ok((Wide::ZERO, Wide::ZERO));
        }
        if time == 0. || vol == 0. || (!black && forward == strike) {
            let slope = if forward == strike {
                let level = if black { option.forward } else { 1. };
                Wide::from_f64(0_f64.norm_pdf()) * level * time.sqrt()
            } else {
                Wide::ZERO
            };
            return Ok((slope * vol, slope));
        }
        // A central normal price needs only the price and slope. Outside
        // this range retain the scaled Gaussian tail before cash weighting.
        if !black && (forward - strike).abs() <= 2. * vol * time.sqrt() {
            let (price, _, _, vega, ..) =
                crate::bachelier_greeks(forward, strike, vol, time, 1., option.call);
            if price.is_normal() && vega.is_normal() {
                return Ok((Wide::from_f64(price), Wide::from_f64(vega)));
            }
        }
        let p = option.partials(vol);
        if !p.price.hi.is_finite() || p.price.hi < 0. || !p.vega.hi.is_finite() {
            return Err(OptionletError::Numerical);
        }
        Ok((p.price, p.vega * time.sqrt()))
    }

    /// Invert a raw OTM value from `time_value_and_vega`, including a
    /// tail smaller than a displacement rounding error. Use
    /// `implied_from_discounted_price` for market cash quotes.
    #[doc(hidden)]
    pub fn implied_from_time_value(
        self,
        forward: f64,
        strike: f64,
        time: f64,
        premium: Wide,
    ) -> Result<f64, OptionletError> {
        let unit = premium.to_f64();
        let option = self.otm(forward, strike, None, time)?;
        if premium.is_zero() || unit.is_normal() && !option.near_black_cap(unit) {
            return self.implied_vol(forward, strike, time, unit, forward <= strike);
        }
        if !premium.hi.is_finite() {
            return Err(OptionletError::InvalidInput);
        }
        if premium.hi < 0.
            || time == 0.
            || (matches!(self, Self::ShiftedLognormal { .. })
                && (premium - Wide::from_f64(option.forward.min(option.strike))).hi >= 0.)
        {
            return Err(OptionletError::PriceBounds);
        }
        crate::implied::solve_scaled(premium, None, |v| option.partials(v))
            .map_err(|_| OptionletError::Numerical)
    }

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
        self.implied_from_discounted_price(forward, strike, None, time, price, 1., call)
    }
}
