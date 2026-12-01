//! Overnight futures quoted in price points, 100 times one minus the annual rate.
//! Reference periods are half open. A fixing spanning a holiday is weighted
//! only for its days inside the contract, even when its full deposit is projected.
use crate::{
    OvernightAveraging, OvernightConvention, OvernightCoupon, OvernightCouponError, OvernightMarket,
};
use ql_ad::{Dual, Real};
use ql_curves::{
    DiscountCurve, FixingBasis, FixingPolicy, IndexFixings, RateIndex, SingleCurveHelper,
    TodayFixing, YieldTermStructure,
};
use ql_time::{Date, DayCounter, TimeError};
use std::{any::Any, sync::Arc};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SofrFutureTenor {
    Monthly,
    Quarterly,
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum OvernightFutureError {
    #[error("overnight futures require a same-day-value overnight index")]
    InvalidIndex,
    #[error("invalid or non-finite futures quote/adjustment")]
    InvalidQuote,
    #[error("the futures reference period or publication window is still open")]
    NotSettled,
    #[error("expired futures cannot determine a curve pillar")]
    Expired,
    #[error(transparent)]
    Coupon(#[from] OvernightCouponError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedOvernightFuture {
    coupon: OvernightCoupon,
}

impl DatedOvernightFuture {
    pub fn try_new(
        index: Arc<RateIndex>,
        start: Date,
        end: Date,
        averaging: OvernightAveraging,
    ) -> Result<Self, OvernightFutureError> {
        if !index.is_overnight() || index.fixing_days() != 0 {
            return Err(OvernightFutureError::InvalidIndex);
        }
        let basis = index.day_counter().clone();
        Ok(Self {
            coupon: OvernightCoupon::resolve(
                index,
                start,
                end,
                end,
                basis,
                OvernightConvention {
                    averaging,
                    ..Default::default()
                },
            )?,
        })
    }

    /// SOFR reference **start** month. The monthly contract uses all calendar
    /// days in that month; quarterly runs third Wednesday to third Wednesday.
    pub fn sofr(
        year: i32,
        start_month: u8,
        tenor: SofrFutureTenor,
    ) -> Result<Self, OvernightFutureError> {
        use OvernightAveraging::{Arithmetic, Compounded};
        let start = match tenor {
            SofrFutureTenor::Monthly => Date::from_ymd(year, start_month, 1)?,
            SofrFutureTenor::Quarterly => Date::imm_date(year, start_month)?,
        };
        let months = match tenor {
            SofrFutureTenor::Monthly => 1,
            SofrFutureTenor::Quarterly => 3,
        };
        let next = (i32::from(start_month) - 1) + months;
        let year = year.checked_add(next / 12).ok_or(TimeError::OutOfRange)?;
        let month = (next % 12 + 1) as u8;
        let (end, mode) = match tenor {
            SofrFutureTenor::Monthly => (Date::from_ymd(year, month, 1)?, Arithmetic),
            SofrFutureTenor::Quarterly => (Date::imm_date(year, month)?, Compounded),
        };
        Self::try_new(Arc::new(RateIndex::sofr()), start, end, mode)
    }
    pub fn start_date(&self) -> Date {
        self.coupon.accrual_start()
    }
    pub fn maturity_date(&self) -> Date {
        self.coupon.accrual_end()
    }
    /// If maturity is on a holiday the rate for that final stub can depend
    /// on a later underlying deposit maturity.
    pub fn latest_relevant_date(&self) -> Date {
        self.maturity_date()
            .max(self.coupon.latest_observation_maturity())
    }

    /// Realized/projected reference rate, before the supplied convexity adjustment.
    pub fn rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
    ) -> Result<T, OvernightFutureError> {
        Ok(self.coupon.value(market, 1., T::one(), T::zero())?.rate)
    }
    /// Unrounded live price, not a discounted cash NPV. With the ordinary
    /// ex-maturity convention the instrument value is zero at and after maturity.
    pub fn price<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        convexity: T,
        include_maturity: bool,
    ) -> Result<T, OvernightFutureError> {
        if !convexity.all_lanes_finite() {
            return Err(OvernightFutureError::InvalidQuote);
        }
        if market.as_of > self.maturity_date()
            || (market.as_of == self.maturity_date() && !include_maturity)
        {
            return Ok(T::zero());
        }
        let quote = (T::one() - (self.rate(market)? + convexity)) * 100.;
        quote
            .all_lanes_finite()
            .then_some(quote)
            .ok_or(OvernightFutureError::InvalidQuote)
    }
    /// Final unrounded price from fixings only, without a model convexity
    /// adjustment. The curve is not used. On publication day a fixing is required.
    pub fn final_settlement_price<C: YieldTermStructure<f64> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
    ) -> Result<f64, OvernightFutureError> {
        let last = self
            .coupon
            .resets()
            .last()
            .expect("resolved coupon has resets")
            .observation;
        let last_event = match market.policy.basis {
            FixingBasis::FixingDate => last.fixing_date,
            FixingBasis::PublicationDate => last.publication_date,
        };
        if market.as_of < self.maturity_date() || market.as_of < last_event {
            return Err(OvernightFutureError::NotSettled);
        }
        let settled = OvernightMarket {
            policy: FixingPolicy {
                today: TodayFixing::Require,
                ..market.policy
            },
            ..*market
        };
        let price = 100. * (1. - self.rate(&settled)?);
        price
            .is_finite()
            .then_some(price)
            .ok_or(OvernightFutureError::InvalidQuote)
    }
}

/// Calibrate the projection curve to a native futures price (e.g. 97.25, not 0.9725).
#[derive(Clone, Debug)]
pub struct OvernightFutureRateHelper {
    future: DatedOvernightFuture,
    as_of: Date,
    history: IndexFixings,
    policy: FixingPolicy,
    curve_clock: DayCounter,
    quote: f64,
    convexity: f64,
}

impl OvernightFutureRateHelper {
    pub fn try_new(
        future: DatedOvernightFuture,
        as_of: Date,
        history: IndexFixings,
        policy: FixingPolicy,
        curve_clock: DayCounter,
        quote: f64,
        convexity: f64,
    ) -> Result<Self, OvernightFutureError> {
        if !quote.is_finite() || !convexity.is_finite() {
            return Err(OvernightFutureError::InvalidQuote);
        }
        if as_of >= future.maturity_date() {
            return Err(OvernightFutureError::Expired);
        }
        Ok(Self {
            future,
            as_of,
            history,
            policy,
            curve_clock,
            quote,
            convexity,
        })
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.future.latest_relevant_date()
    }
    pub fn implied_quote<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, OvernightFutureError> {
        let market = OvernightMarket {
            as_of: self.as_of,
            history: &self.history,
            policy: self.policy,
            forward: curve,
            curve_clock: &self.curve_clock,
        };
        self.future
            .price(&market, T::from_f64(self.convexity), false)
    }
    pub fn residual<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, OvernightFutureError> {
        let x = self.implied_quote(curve)? - self.quote;
        x.all_lanes_finite()
            .then_some(x)
            .ok_or(OvernightFutureError::InvalidQuote)
    }
}
impl SingleCurveHelper for OvernightFutureRateHelper {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.curve_clock
            .year_fraction(reference_date, self.latest_relevant_date(), None, None)
    }
    fn quote_value(&self) -> f64 {
        self.quote
    }
    fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
        self.residual(c).unwrap_or(f64::NAN)
    }
    fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(c)
            .unwrap_or_else(|_| Dual::from_value(f64::NAN))
    }
}
