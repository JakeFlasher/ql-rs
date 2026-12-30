//! Dated term-IBOR coupons. Forecast deposits and contractual accruals have
//! separate dates and clocks. A historical fixing is never shortened for a stub.
use crate::OvernightMarket;
use crate::overnight_coupon::scaled_cash;
use ql_ad::{Real, TapeScope};
use ql_curves::{RateIndex, RateIndexError, YieldTermStructure, forecast_log_growth};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, TimeError};
use std::sync::Arc;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IborCouponForecast {
    /// Forecast to the next coupon's fixing value date.
    #[default]
    AtPar,
    /// Forecast the full deposit with the index tenor.
    Indexed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IborCouponConvention {
    pub fixing_days: Option<u32>,
    pub fixing_convention: BusinessDayConvention,
    pub in_arrears: bool,
    pub forecast: IborCouponForecast,
}

impl Default for IborCouponConvention {
    fn default() -> Self {
        Self {
            fixing_days: None,
            fixing_convention: BusinessDayConvention::Preceding,
            in_arrears: false,
            forecast: IborCouponForecast::AtPar,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IborVarianceModel<T: Real = f64> {
    Normal,
    ShiftedLognormal { displacement: T },
}

/// Optionlet variance at the fixing date and unadjusted forecast, from the
/// valuation date; this is total variance, not annual volatility. Black76
/// adjusts only arrears coupons. A supplied correlation selects QuantLib's
/// bivariate timing correction, also for advance coupons with payment delay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IborTiming<T: Real = f64> {
    pub total_variance: T,
    pub model: IborVarianceModel<T>,
    pub payment_correlation: Option<T>,
}

impl<T: Real> IborTiming<T> {
    fn validate(&self) -> Result<(), IborCouponError> {
        if !self.total_variance.all_lanes_finite()
            || self.total_variance.val() < 0.
            || self
                .payment_correlation
                .is_some_and(|c| !c.all_lanes_finite() || c.val().abs() > 1.)
            || matches!(self.model,IborVarianceModel::ShiftedLognormal{displacement:d} if !d.all_lanes_finite())
        {
            return Err(IborCouponError::InvalidTiming);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum IborCouponError {
    #[error("invalid coupon, reference or deposit period")]
    InvalidPeriod,
    #[error("term IBOR index required")]
    InvalidIndex,
    #[error("invalid coupon input or nonfinite valuation")]
    InvalidValue,
    #[error("unfixed in-arrears coupon requires an optionlet timing model")]
    MissingTimingModel,
    #[error("invalid optionlet timing adjustment inputs")]
    InvalidTiming,
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IborCouponValue<T: Real = f64> {
    pub fixing: T,
    pub adjusted_fixing: T,
    pub rate: T,
    pub amount: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IborCoupon {
    index: Arc<RateIndex>,
    start: Date,
    end: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    coupon_dc: DayCounter,
    reference: (Date, Date),
    accrual: f64,
    fixing: Date,
    value: Date,
    maturity: Date,
    forecast_end: Date,
    forecast_tau: f64,
    index_tau: f64,
    in_arrears: bool,
}

impl IborCoupon {
    pub fn resolve(
        index: Arc<RateIndex>,
        start: Date,
        end: Date,
        payment: Date,
        coupon_dc: DayCounter,
        reference: Option<(Date, Date)>,
        convention: IborCouponConvention,
    ) -> Result<Self, IborCouponError> {
        use BusinessDayConvention::Following;
        if index.is_overnight() {
            return Err(IborCouponError::InvalidIndex);
        }
        let reference = reference.unwrap_or((start, end));
        if start >= end || payment <= start || reference.0 >= reference.1 {
            return Err(IborCouponError::InvalidPeriod);
        }
        let accrual = coupon_dc.year_fraction(start, end, Some(reference.0), Some(reference.1));
        let calendar = index.fixing_calendar();
        let coupon_lag = i32::try_from(convention.fixing_days.unwrap_or(index.fixing_days()))
            .map_err(|_| IborCouponError::InvalidPeriod)?;
        let index_lag =
            i32::try_from(index.fixing_days()).map_err(|_| IborCouponError::InvalidIndex)?;
        let fixing = calendar.try_advance(
            if convention.in_arrears { end } else { start },
            Period::Days(-coupon_lag),
            convention.fixing_convention,
            false,
        )?;
        if !calendar.is_business_day(fixing) {
            return Err(RateIndexError::InvalidFixingDate(fixing).into());
        }
        // The coupon cache uses the fixing calendar here, not the standalone
        // index's joint-calendar spot roll (notably historical USD LIBOR).
        let value = calendar.try_advance(fixing, Period::Days(index_lag), Following, false)?;
        let maturity = index.maturity_date(value)?;
        let forecast_end =
            if convention.forecast == IborCouponForecast::Indexed || convention.in_arrears {
                maturity
            } else {
                let next_fix = calendar.try_advance(
                    end,
                    Period::Days(-coupon_lag),
                    convention.fixing_convention,
                    false,
                )?;
                let next_val =
                    calendar.try_advance(next_fix, Period::Days(index_lag), Following, false)?;
                next_val.max(Date::from_days(
                    value.days().checked_add(1).ok_or(TimeError::OutOfRange)?,
                ))
            };
        let tau = |d| index.day_counter().year_fraction(value, d, None, None);
        let forecast_tau = tau(forecast_end);
        let index_tau = tau(maturity);
        if ![accrual, forecast_tau, index_tau]
            .iter()
            .all(|&t| t.is_finite() && t > 0.)
        {
            return Err(IborCouponError::InvalidPeriod);
        }
        Ok(Self {
            index,
            start,
            end,
            payment,
            ex_coupon: None,
            coupon_dc,
            reference,
            accrual,
            fixing,
            value,
            maturity,
            forecast_end,
            forecast_tau,
            index_tau,
            in_arrears: convention.in_arrears,
        })
    }

    pub fn with_ex_coupon_date(mut self, date: Date) -> Result<Self, IborCouponError> {
        if date > self.payment {
            return Err(IborCouponError::InvalidPeriod);
        }
        self.ex_coupon = Some(date);
        Ok(self)
    }
    pub fn fixing_date(&self) -> Date {
        self.fixing
    }
    pub fn fixing_value_date(&self) -> Date {
        self.value
    }
    pub fn fixing_maturity_date(&self) -> Date {
        self.maturity
    }
    pub fn fixing_end_date(&self) -> Date {
        self.forecast_end
    }
    pub fn payment_date(&self) -> Date {
        self.payment
    }
    pub fn accrual_start(&self) -> Date {
        self.start
    }
    pub fn accrual_end(&self) -> Date {
        self.end
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.accrual
    }
    pub fn ex_coupon_date(&self) -> Option<Date> {
        self.ex_coupon
    }
    pub fn index(&self) -> &RateIndex {
        &self.index
    }

    fn validate<T: Real, C: ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<(), IborCouponError> {
        if &*self.index != market.history.index() {
            return Err(RateIndexError::WrongHistory.into());
        }
        if !notional.is_finite()
            || notional < 0.
            || !gearing.all_lanes_finite()
            || gearing.val() == 0.
            || !spread.all_lanes_finite()
        {
            return Err(IborCouponError::InvalidValue);
        }
        Ok(())
    }

    pub(crate) fn fixings<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        timing: impl FnOnce() -> Option<IborTiming<T>>,
    ) -> Result<(T, T), IborCouponError> {
        if let Some(x) = self.index.historical_fixing(
            self.fixing,
            market.as_of,
            market.policy,
            market.history,
        )? {
            let f = T::from_f64(x);
            return Ok((f, f));
        }
        let f = forecast_log_growth(
            self.value,
            self.forecast_end,
            market.forward,
            market.curve_clock,
        )?
        .exp_m1()
            / self.forecast_tau;
        if !f.all_lanes_finite() {
            return Err(IborCouponError::InvalidValue);
        }
        if self.payment == self.maturity || self.fixing <= market.as_of {
            return Ok((f, f));
        }
        let timing = timing();
        if let Some(v) = timing {
            v.validate()?;
        }
        if !self.in_arrears && timing.is_none_or(|t| t.payment_correlation.is_none()) {
            return Ok((f, f));
        }
        let v = timing.ok_or(IborCouponError::MissingTimingModel)?;
        let loading = |fix: T| match v.model {
            IborVarianceModel::Normal => Ok(T::one()),
            IborVarianceModel::ShiftedLognormal { displacement }
                if (fix + displacement).val() >= 0. =>
            {
                Ok(fix + displacement)
            }
            _ => Err(IborCouponError::InvalidTiming),
        };
        let load = loading(f)?;
        let ratio = |rate: T, tau: f64| -> Result<T, IborCouponError> {
            let den = rate.mul_add(T::from_f64(tau), T::one());
            if !den.all_lanes_finite() || den.val() <= 0. {
                return Err(IborCouponError::InvalidTiming);
            }
            Ok(T::from_f64(tau) / den)
        };
        let mut adj = if v.payment_correlation.is_some() && self.payment >= self.maturity {
            T::zero()
        } else {
            load * load * ratio(f, self.index_tau)?
        };
        if let Some(corr) = v.payment_correlation {
            let base = if self.payment >= self.maturity {
                self.maturity
            } else {
                self.value
            };
            if self.payment > base {
                let tau2 = self
                    .index
                    .day_counter()
                    .year_fraction(base, self.payment, None, None);
                if !tau2.is_finite() || tau2 < 0. {
                    return Err(IborCouponError::InvalidTiming);
                }
                if tau2 > 0. {
                    let f2 = forecast_log_growth(
                        base,
                        self.payment,
                        market.forward,
                        market.curve_clock,
                    )?
                    .exp_m1()
                        / tau2;
                    adj -= corr * load * loading(f2)? * ratio(f2, tau2)?;
                }
            }
        }
        let adjusted = v.total_variance.mul_add(adj, f);
        if !adjusted.all_lanes_finite() {
            return Err(IborCouponError::InvalidTiming);
        }
        Ok((f, adjusted))
    }

    pub fn value<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<IborCouponValue<T>, IborCouponError> {
        self.value_with_timing(market, notional, gearing, spread, None)
    }
    pub fn value_with_timing<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
        timing: Option<IborTiming<T>>,
    ) -> Result<IborCouponValue<T>, IborCouponError> {
        TapeScope::rollback_on_err(|| {
            self.validate(market, notional, gearing, spread)?;
            let (fixing, adjusted_fixing) = self.fixings(market, || timing)?;
            let rate = gearing.mul_add(adjusted_fixing, spread);
            let amount = scaled_cash(rate, self.accrual, notional);
            if !rate.all_lanes_finite() || !amount.all_lanes_finite() {
                return Err(IborCouponError::InvalidValue);
            }
            Ok(IborCouponValue {
                fixing,
                adjusted_fixing,
                rate,
                amount,
            })
        })
    }

    /// Signed accrued coupon fraction, including ex-coupon treatment, without fixing lookup.
    pub fn signed_accrual_fraction(&self, date: Date) -> Result<Option<f64>, IborCouponError> {
        ql_curves::ex_coupon_accrual_fraction(
            date,
            self.start,
            self.end,
            self.payment,
            self.ex_coupon,
            &self.coupon_dc,
            self.reference,
        )
        .map_err(|_| IborCouponError::InvalidPeriod)
    }

    pub fn accrued_amount<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        date: Date,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<T, IborCouponError> {
        self.accrued_amount_with_timing(date, market, notional, gearing, spread, None)
    }
    pub fn accrued_amount_with_timing<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        date: Date,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
        timing: Option<IborTiming<T>>,
    ) -> Result<T, IborCouponError> {
        TapeScope::rollback_on_err(|| {
            self.validate(market, notional, gearing, spread)?;
            let Some(fraction) = self.signed_accrual_fraction(date)? else {
                return Ok(T::zero());
            };
            let (_, adjusted) = self.fixings(market, || timing)?;
            let amount = scaled_cash(gearing.mul_add(adjusted, spread), fraction, notional);
            if !amount.all_lanes_finite() {
                return Err(IborCouponError::InvalidValue);
            }
            Ok(amount)
        })
    }
}
