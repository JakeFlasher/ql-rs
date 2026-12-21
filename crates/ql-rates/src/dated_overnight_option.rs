//! A global strike on the final annualized overnight rate, not on daily fixings.
use crate::{DatedCapFloorStrike as Strike, OptionletError, OptionletModel};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_instruments::{
    CashflowDiscount, DatedCashflowError, IndexMarket, OvernightCoupon, OvernightCouponError,
    SwapValuationDates,
};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OvernightOptionPosition {
    /// Underlying plus the floor and minus the cap (when present).
    Covered,
    /// A single cap or floor is long the option. A collar is long the floor, short the cap.
    Naked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OvernightVolInput {
    /// Annualized volatility of the aggregate rate, quoted at the last actual fixing date.
    Effective,
    /// Instantaneous volatility before accrual, with linear decay across the original fixing window.
    Instantaneous,
}

#[derive(Clone, Copy, Debug)]
pub struct OvernightOptionVol<'a, T: Real = f64> {
    pub model: OptionletModel<T>,
    pub input: OvernightVolInput,
    pub reference_date: Date,
    pub clock: &'a DayCounter,
}

#[derive(Debug, PartialEq, Error)]
pub enum OvernightOptionError {
    #[error("invalid global overnight option terms")]
    InvalidTerms,
    #[error("invalid settlement, reporting or volatility dates")]
    InvalidDates,
    #[error("unrepresentable global overnight option value")]
    InvalidValue,
    #[error(transparent)]
    Coupon(#[from] OvernightCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedOvernightOption<T: Real = f64> {
    coupon: OvernightCoupon,
    notional: f64,
    gearing: T,
    spread: T,
    strikes: Strike<T>,
    position: OvernightOptionPosition,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OvernightOptionCash<T: Real = f64> {
    /// None when the contractual bounds alone fix the cash amount.
    pub underlying_rate: Option<T>,
    /// True when no unresolved fixing is needed, including a fixed payoff.
    /// An unpublished fixing with zero model time is not a historical print.
    pub all_known: bool,
    pub rate: T,
    pub amount: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OvernightOptionValue<T: Real = f64> {
    /// Absent if the investor does not own this coupon's cash.
    pub cash: Option<OvernightOptionCash<T>>,
    pub npv: T,
}

impl<T: Real> DatedOvernightOption<T> {
    /// Bounds apply to the net paid coupon rate. For a spread compounded daily,
    /// the quoted global model fixes its effective spread and requires unit gearing.
    pub fn new(
        coupon: OvernightCoupon,
        notional: f64,
        gearing: T,
        spread: T,
        strikes: Strike<T>,
        position: OvernightOptionPosition,
    ) -> Result<Self, OvernightOptionError> {
        let valid_strikes = match strikes {
            Strike::Cap(k) | Strike::Floor(k) => k.all_lanes_finite(),
            Strike::Collar { cap, floor } => {
                cap.all_lanes_finite() && floor.all_lanes_finite() && cap.val() >= floor.val()
            }
        };
        if !valid_strikes
            || !notional.is_finite()
            || notional <= 0.
            || !gearing.all_lanes_finite()
            || gearing.val() == 0.
            || !spread.all_lanes_finite()
            || (coupon.convention().daily_spread
                && (gearing.val() != 1. || gearing.has_nonzero_derivative_lanes()))
        {
            return Err(OvernightOptionError::InvalidTerms);
        }
        Ok(Self {
            coupon,
            notional,
            gearing,
            spread,
            strikes,
            position,
        })
    }

    fn variance_horizon(
        &self,
        as_of: Date,
        vol: OvernightOptionVol<'_, T>,
    ) -> Result<Option<(Date, f64)>, OvernightOptionError> {
        let resets = self.coupon.resets();
        let first = resets[0].observation.fixing_date;
        let last = resets[resets.len() - 1].observation.fixing_date;
        if last <= as_of || last <= vol.reference_date {
            return Ok(None);
        }
        let time = |d| vol.clock.year_fraction(vol.reference_date, d, None, None);
        let t1 = time(last);
        if !t1.is_finite() || t1 < 0. {
            return Err(OvernightOptionError::InvalidDates);
        }
        if t1 == 0. {
            return Ok(None);
        }
        if vol.input == OvernightVolInput::Effective {
            return Ok(Some((last, t1)));
        }
        let t0 = time(first);
        if !t0.is_finite() || t0 > t1 {
            return Err(OvernightOptionError::InvalidDates);
        }
        let u = t0.max(0.);
        // Integral of squared decay from the volatility reference date, not
        // from the first unpublished observation. A single fixing has no decay interval.
        let t = if t1 == t0 {
            t1
        } else {
            u + (t1 - u) / 3. * ((t1 - u) / (t1 - t0)).powi(2)
        };
        Ok(Some((first.max(vol.reference_date.add_days(1)), t)))
    }

    /// Hypothetical cash, without payment entitlement. Payoff vol is looked up
    /// at the effective index strike. No vol or displaced-domain checks apply
    /// when the fixing is known or no modeled time remains.
    pub fn cash<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        vol: OvernightOptionVol<'_, T>,
        lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<OvernightOptionCash<T>, OvernightOptionError> {
        TapeScope::rollback_on_err(|| self.cash_inner(market, vol, lookup))
    }

    fn cash_inner<F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        vol: OvernightOptionVol<'_, T>,
        mut lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<OvernightOptionCash<T>, OvernightOptionError> {
        if let Strike::Collar { floor, cap } = self.strikes
            && self.position == OvernightOptionPosition::Covered
            && floor.val() == cap.val()
            && !floor.has_nonzero_derivative_lanes()
            && !cap.has_nonzero_derivative_lanes()
        {
            let amount = floor * self.coupon.accrual_fraction() * self.notional;
            if !amount.all_lanes_finite() {
                return Err(OvernightOptionError::InvalidValue);
            }
            return Ok(OvernightOptionCash {
                underlying_rate: None,
                all_known: true,
                rate: floor,
                amount,
            });
        }
        let (plain, all_known) =
            self.coupon
                .value_with_status(market, 1., self.gearing, self.spread)?;
        let horizon = if all_known {
            None
        } else {
            self.variance_horizon(market.as_of, vol)?
        };
        let rate = plain.rate;
        let mut option = |strike: T, cap: bool| -> Result<T, OvernightOptionError> {
            let Some((date, t)) = horizon else {
                return Ok((if cap { rate - strike } else { strike - rate }).max_val(T::zero()));
            };
            let k = (strike - plain.effective_spread) / self.gearing;
            if !k.all_lanes_finite() {
                return Err(OvernightOptionError::InvalidTerms);
            }
            let sigma = lookup(date, k)?;
            Ok(self.gearing.abs()
                * vol.model.unit_price(
                    plain.effective_index_rate,
                    k,
                    t,
                    sigma,
                    cap == (self.gearing.val() > 0.),
                )?)
        };
        let covered = self.position == OvernightOptionPosition::Covered;
        let option_rate = match (self.strikes, covered, horizon) {
            (Strike::Cap(k), true, None) => rate.min_val(k),
            (Strike::Floor(k), true, None) => rate.max_val(k),
            (Strike::Collar { cap, floor }, true, None) => rate.max_val(floor).min_val(cap),
            (Strike::Cap(k), true, _) => rate - option(k, true)?,
            (Strike::Floor(k), true, _) => rate + option(k, false)?,
            (Strike::Cap(k), false, _) => option(k, true)?,
            (Strike::Floor(k), false, _) => option(k, false)?,
            (Strike::Collar { cap, floor }, _, _) => {
                (if covered { rate } else { T::zero() })
                    + (option(floor, false)? - option(cap, true)?)
            }
        };
        let amount = option_rate * self.coupon.accrual_fraction() * self.notional;
        if !option_rate.all_lanes_finite() || !amount.all_lanes_finite() {
            return Err(OvernightOptionError::InvalidValue);
        }
        Ok(OvernightOptionCash {
            underlying_rate: Some(rate),
            all_known,
            rate: option_rate,
            amount,
        })
    }

    /// PV to the coupon holder at the reporting date; settled/ex-coupon cash
    /// is excluded before any fixing, discount factor or volatility is needed.
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        vol: OvernightOptionVol<'_, T>,
        lookup: impl FnMut(Date, T) -> Result<T, OptionletError>,
    ) -> Result<OvernightOptionValue<T>, OvernightOptionError> {
        if !dates.valid(market.as_of, discount.reference_date()) {
            return Err(OvernightOptionError::InvalidDates);
        }
        let pay = self.coupon.payment_date();
        if !dates.entitled(pay)
            || self
                .coupon
                .ex_coupon_date()
                .is_some_and(|d| d <= dates.settlement)
        {
            return Ok(OvernightOptionValue {
                cash: None,
                npv: T::zero(),
            });
        }
        TapeScope::rollback_on_err(|| {
            let cash = self.cash_inner(market, vol, lookup)?;
            let npv = cash.amount
                * CashflowDiscount::new(discount, discount_clock, dates.npv_date)?.at(pay)?;
            if !npv.all_lanes_finite() {
                return Err(OvernightOptionError::InvalidValue);
            }
            Ok(OvernightOptionValue {
                cash: Some(cash),
                npv,
            })
        })
    }
}
