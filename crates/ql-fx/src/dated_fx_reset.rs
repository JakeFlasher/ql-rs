//! Mark-to-market FX-resetting and FX-linked cashflows and legs
//! (`ql/experimental/fx/fxresetcashflows.cpp`).

use crate::dated_fx_forward::{flat_carry, flat_span};
use crate::dated_xccy::coupon::Coupon;
use crate::dated_xccy::{net_principal, positive};
use crate::{DatedXccyError, DatedXccyReset, FxFixings, FxPair, XccyCouponConvention, XccyLeg};
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_curves::{
    CashflowDiscount, Compounding, FixedCouponPeriod, InterestRate, RateIndex, SwapPayment,
    SwapValuationDates, TodayFixing, YieldTermStructure,
};
use ql_instruments::{IborCoupon, IndexMarket, OvernightCoupon};
use ql_math::scaled_math::mul_ratio;
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, Preceding},
    Date, DayCounter, Period, Schedule,
};
use std::sync::Arc;

/// Contractual FX observation resetting a cross-currency notional (`QuantLib::FxReset`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FxResetObservation {
    pub fixing_date: Date,
    pub value_date: Date,
}

impl FxResetObservation {
    pub fn try_new(fixing_date: Date, value_date: Date) -> Result<Self, DatedXccyError> {
        if fixing_date > value_date {
            return Err(DatedXccyError::InvalidTerms);
        }
        Ok(Self {
            fixing_date,
            value_date,
        })
    }
}

/// Convention deriving FX-reset observations from accrual boundary value dates
/// (`QuantLib::FxResetConvention`).
#[derive(Clone, Debug)]
pub struct FxResetConvention {
    fixing_days: u32,
    fixing_calendar: Option<Arc<BitsetCalendar>>,
}

impl FxResetConvention {
    pub fn new(
        fixing_days: u32,
        fixing_calendar: Option<Arc<BitsetCalendar>>,
    ) -> Result<Self, DatedXccyError> {
        if fixing_days > 0 && fixing_calendar.is_none() {
            return Err(DatedXccyError::InvalidTerms);
        }
        Ok(Self {
            fixing_days,
            fixing_calendar,
        })
    }

    pub fn zero_lag() -> Self {
        Self {
            fixing_days: 0,
            fixing_calendar: None,
        }
    }

    pub fn fixing_days(&self) -> u32 {
        self.fixing_days
    }

    pub fn fixing_calendar(&self) -> Option<&BitsetCalendar> {
        self.fixing_calendar.as_deref()
    }

    /// Derive the `(fixing_date, value_date)` observation for `value_date`.
    pub fn reset(&self, value_date: Date) -> Result<FxResetObservation, DatedXccyError> {
        if self.fixing_days == 0 {
            return Ok(FxResetObservation {
                fixing_date: value_date,
                value_date,
            });
        }
        let lag = i32::try_from(self.fixing_days).map_err(|_| DatedXccyError::InvalidTerms)?;
        let cal = self
            .fixing_calendar
            .as_ref()
            .ok_or(DatedXccyError::InvalidTerms)?;
        let fixing_date = cal.try_advance(value_date, Period::Days(-lag), Preceding, false)?;
        FxResetObservation::try_new(fixing_date, value_date)
    }

    /// Derive the FX spot settlement `value_date` associated with `fixing_date`.
    pub fn value_date(&self, fixing_date: Date) -> Result<Date, DatedXccyError> {
        if self.fixing_days == 0 {
            return Ok(fixing_date);
        }
        let lag = i32::try_from(self.fixing_days).map_err(|_| DatedXccyError::InvalidTerms)?;
        let cal = self
            .fixing_calendar
            .as_ref()
            .ok_or(DatedXccyError::InvalidTerms)?;
        Ok(cal.try_advance(fixing_date, Period::Days(lag), Following, false)?)
    }
}

/// Discounting FX-reset market (`QuantLib::DiscountingFxResetPricer`).
///
/// Historical observations on or before `as_of` resolve from `fx_history` under `fx_today`;
/// future observations project `S_0 * D_f(value_date) / D_d(value_date)` off the two CSA
/// discount curves anchored at `spot_date`.
pub struct DiscountingFxResetMarket<'a, T: Real = f64> {
    pub as_of: Date,
    pub base_discount: &'a dyn YieldTermStructure<T>,
    pub base_discount_clock: &'a DayCounter,
    pub quote_discount: &'a dyn YieldTermStructure<T>,
    pub quote_discount_clock: &'a DayCounter,
    /// Quote currency per unit of base currency, delivered on `spot_date`.
    pub spot: T,
    pub spot_date: Date,
    pub fx_history: &'a FxFixings,
    pub fx_today: TodayFixing,
}

#[derive(Clone, Copy)]
struct ResetQuote<T> {
    quote_per_base: T,
    projected_to: Option<Date>,
}

impl<T: Real> ResetQuote<T> {
    fn cash(self, leg: XccyLeg, face: f64) -> T {
        match leg {
            XccyLeg::Quote => self.quote_per_base * face,
            XccyLeg::Base => mul_ratio(T::one(), T::from_f64(face), self.quote_per_base),
        }
    }

    fn report(
        self,
        leg: XccyLeg,
        observation: FxResetObservation,
        face: f64,
    ) -> Result<DatedXccyReset<T>, DatedXccyError> {
        Ok(DatedXccyReset {
            fixing_date: observation.fixing_date,
            value_date: observation.value_date,
            quote_per_base: self.quote_per_base,
            notional: positive(self.cash(leg, face))?,
        })
    }
}

impl<T: Real> DiscountingFxResetMarket<'_, T> {
    fn reset_notional(
        &self,
        pair: &FxPair,
        leg: XccyLeg,
        reset: FxResetObservation,
        foreign_notional: f64,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            positive(self.quote(pair, reset)?.cash(leg, foreign_notional))
        })
    }

    fn validate(&self, pair: &FxPair) -> Result<(), DatedXccyError> {
        if self.fx_history.pair() != pair {
            return Err(DatedXccyError::WrongPair);
        }
        if !self.spot.all_lanes_finite()
            || self.spot.val() <= 0.0
            || self.spot_date < self.as_of
            || self.spot_date < self.base_discount.reference_date()
            || self.spot_date < self.quote_discount.reference_date()
        {
            return Err(DatedXccyError::InvalidMarket);
        }
        Ok(())
    }

    /// Forward FX rate (in units of `resettable_leg` currency per unit of the constant leg's
    /// currency) for settlement on `date`, without consulting `fx_history`.
    pub fn forward_fx(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        date: Date,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate(pair)?;
            let quote_per_base = crate::dated_xccy::projected_fx(
                self.spot,
                self.spot_date,
                date,
                (self.base_discount, self.base_discount_clock),
                (self.quote_discount, self.quote_discount_clock),
            )?;
            match resettable_leg {
                XccyLeg::Quote => Ok(quote_per_base),
                XccyLeg::Base => positive(T::one() / quote_per_base),
            }
        })
    }

    /// FX rate in units of `resettable_leg` currency per unit of constant-leg currency for `reset`:
    /// historical fixing on/before `as_of` (governed by `fx_today`), or forward projection to
    /// `reset.value_date` after `as_of`.
    pub fn fx_rate(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        reset: FxResetObservation,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            positive(self.quote(pair, reset)?.cash(resettable_leg, 1.))
        })
    }

    fn quote(
        &self,
        pair: &FxPair,
        reset: FxResetObservation,
    ) -> Result<ResetQuote<T>, DatedXccyError> {
        self.validate(pair)?;
        FxResetObservation::try_new(reset.fixing_date, reset.value_date)?;
        match self
            .fx_history
            .known(reset.fixing_date, self.as_of, self.fx_today)?
        {
            Some(rate) => Ok(ResetQuote {
                quote_per_base: T::from_f64(rate),
                projected_to: None,
            }),
            None => Ok(ResetQuote {
                quote_per_base: self.forward_fx(pair, XccyLeg::Quote, reset.value_date)?,
                projected_to: Some(reset.value_date),
            }),
        }
    }

    // Keep forward points and inverse-quote changes before rounding the two outrights.
    fn roll(&self, leg: XccyLeg, face: f64, previous: ResetQuote<T>, current: ResetQuote<T>) -> T {
        let (a, b) = (previous.quote_per_base, current.quote_per_base);
        let direct = || match leg {
            XccyLeg::Quote => (a - b) * face,
            XccyLeg::Base => {
                let (large, small) = if a.val() >= b.val() { (a, b) } else { (b, a) };
                mul_ratio(T::from_f64(face), (b - a) / large, small)
            }
        };
        // Rewrite the roll as a signed face times forward minus strike.
        let (start, end, spot, strike, signed) = match (previous.projected_to, current.projected_to)
        {
            (Some(start), Some(end)) => (start, end, a, a, -face),
            (Some(end), None) => (self.spot_date, end, self.spot, b, face),
            (None, Some(end)) => (self.spot_date, end, self.spot, a, -face),
            (None, None) => return direct(),
        };
        let Some(carry) = flat_carry(
            flat_span(self.quote_discount, self.quote_discount_clock, start, end),
            flat_span(self.base_discount, self.base_discount_clock, start, end),
        ) else {
            return direct();
        };
        if carry.val().abs() >= 0.5 || (spot.val() - strike.val()).abs() > 0.5 * strike.val() {
            return direct();
        }
        match leg {
            XccyLeg::Quote => {
                let scale = Wide::from_f64(signed);
                T::sum_products(&[
                    (scale, [spot, carry.exp_m1()]),
                    (scale, [spot - strike, T::one()]),
                ])
            }
            XccyLeg::Base => {
                let gap = (-carry).exp_m1() + (strike - spot) / strike;
                mul_ratio(T::from_f64(signed), gap, spot)
            }
        }
    }
}

/// Netted or gross FX-resetting notional exchange (`QuantLib::FxResetNotionalExchange`).
///
/// Pays `+foreign_notional * FX(previous_reset) - foreign_notional * FX(current_reset)` on
/// `payment_date` in the resettable (domestic) currency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxResetNotionalExchange {
    pub payment_date: Date,
    pub foreign_notional: f64,
    pub previous_reset: Option<FxResetObservation>,
    pub current_reset: Option<FxResetObservation>,
}

struct ExchangeValue<T> {
    previous: Option<ResetQuote<T>>,
    current: Option<ResetQuote<T>>,
    amount: T,
}

#[derive(Clone, Copy)]
struct Advance<T> {
    date: Date,
    face: f64,
    quote: ResetQuote<T>,
    df: T,
}

impl<T: Real> Advance<T> {
    fn repaid(
        self,
        market: &DiscountingFxResetMarket<'_, T>,
        leg: XccyLeg,
        end: Date,
        quote: ResetQuote<T>,
        df: T,
    ) -> T {
        let base = (market.base_discount, market.base_discount_clock);
        let quote_curve = (market.quote_discount, market.quote_discount_clock);
        let ((curve, clock), (other, other_clock)) = match leg {
            XccyLeg::Quote => (quote_curve, base),
            XccyLeg::Base => (base, quote_curve),
        };
        if self.quote.projected_to == quote.projected_to
            && self.quote.quote_per_base.val() == quote.quote_per_base.val()
        {
            // A netted chain can have finite payments even when a gross
            // intermediate notional exceeds the currency scalar's range.
            let change = net_principal(
                curve,
                clock,
                Some((self.date, T::one(), self.df)),
                Some((end, T::one(), df)),
            );
            return match leg {
                XccyLeg::Quote => {
                    T::sum_products(&[(Wide::from_f64(self.face), [quote.quote_per_base, change])])
                }
                XccyLeg::Base => mul_ratio(T::from_f64(self.face), change, quote.quote_per_base),
            };
        }
        // When each reset pays on its own value date, F(d) D_dom(d)
        // equals F(npv) D_for(d). Only foreign funding carry remains.
        if quote.projected_to == Some(end)
            && let Some((r, t)) = flat_span(other, other_clock, self.date, end)
            && (r.val() * t).abs() < 0.5
        {
            if self.quote.projected_to == Some(self.date) {
                return self.quote.cash(leg, self.face) * (self.df * (-r * t).exp_m1());
            }
            if self.date == market.spot_date {
                // A fixed first exchange remains independent of live spot,
                // even if the two published levels happen to coincide.
                let spot = ResetQuote {
                    quote_per_base: market.spot,
                    projected_to: Some(self.date),
                };
                let difference = market.roll(leg, self.face, spot, self.quote);
                return spot
                    .cash(leg, self.face)
                    .mul_add((-r * t).exp_m1(), difference)
                    * self.df;
            }
        }
        let n = self.quote.cash(leg, self.face);
        let start = Some((self.date, n, self.df));
        let change = market.roll(leg, self.face, quote, self.quote);
        if change.val().abs() <= 0.5 * n.val().abs()
            && (df.val() - self.df.val()).abs() < 0.5 * self.df.val()
        {
            change.mul_add(df, net_principal(curve, clock, start, Some((end, n, df))))
        } else {
            net_principal(
                curve,
                clock,
                start,
                Some((end, quote.cash(leg, self.face), df)),
            )
        }
    }
}

impl FxResetNotionalExchange {
    pub fn try_new(
        payment_date: Date,
        foreign_notional: f64,
        previous_reset: Option<FxResetObservation>,
        current_reset: Option<FxResetObservation>,
    ) -> Result<Self, DatedXccyError> {
        let exchange = Self {
            payment_date,
            foreign_notional,
            previous_reset,
            current_reset,
        };
        exchange.validate()?;
        Ok(exchange)
    }

    fn validate(&self) -> Result<(), DatedXccyError> {
        if !self.foreign_notional.is_finite()
            || self.foreign_notional == 0.
            || (self.previous_reset.is_none() && self.current_reset.is_none())
        {
            return Err(DatedXccyError::InvalidTerms);
        }
        for r in self.previous_reset.into_iter().chain(self.current_reset) {
            FxResetObservation::try_new(r.fixing_date, r.value_date)?;
        }
        Ok(())
    }

    pub fn amount<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        market: &DiscountingFxResetMarket<'_, T>,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| Ok(self.resolve(pair, resettable_leg, market)?.amount))
    }

    fn resolve<T: Real>(
        &self,
        pair: &FxPair,
        leg: XccyLeg,
        market: &DiscountingFxResetMarket<'_, T>,
    ) -> Result<ExchangeValue<T>, DatedXccyError> {
        let face = self.foreign_notional;
        if !face.is_finite() || face == 0. {
            return Err(DatedXccyError::InvalidTerms);
        }
        let quote = |r| market.quote(pair, r);
        let previous = self.previous_reset.map(quote).transpose()?;
        let current = self.current_reset.map(quote).transpose()?;
        let amount = match (previous, current) {
            (Some(a), Some(b)) => market.roll(leg, face, a, b),
            (Some(a), None) => a.cash(leg, face),
            (None, Some(b)) => b.cash(leg, -face),
            (None, None) => return Err(DatedXccyError::InvalidTerms),
        };
        amount
            .all_lanes_finite()
            .then_some(ExchangeValue {
                previous,
                current,
                amount,
            })
            .ok_or(DatedXccyError::InvalidValue)
    }
}

/// FX-resetting fixed-rate coupon whose domestic notional is `foreign_notional * FX(reset)`.
#[derive(Clone, Debug, PartialEq)]
pub struct FxResetFixedCoupon {
    pub period: FixedCouponPeriod,
    pub foreign_notional: f64,
    pub rate: f64,
    pub accrual_clock: DayCounter,
    pub compounding: Compounding,
    pub ex_coupon_date: Option<Date>,
    pub reset: FxResetObservation,
}

impl FxResetFixedCoupon {
    pub fn try_new(
        period: FixedCouponPeriod,
        foreign_notional: f64,
        rate: f64,
        accrual_clock: DayCounter,
        compounding: Compounding,
        ex_coupon_date: Option<Date>,
        reset: FxResetObservation,
    ) -> Result<Self, DatedXccyError> {
        let coupon = Self {
            period,
            foreign_notional,
            rate,
            accrual_clock,
            compounding,
            ex_coupon_date,
            reset,
        };
        coupon.validate()?;
        Ok(coupon)
    }

    fn validate(&self) -> Result<(), DatedXccyError> {
        let p = self.period;
        if !self.foreign_notional.is_finite()
            || self.foreign_notional <= 0.0
            || !self.rate.is_finite()
            || !p.fraction.is_finite()
            || p.fraction <= 0.0
            || p.accrual_start >= p.accrual_end
            || p.reference_start >= p.reference_end
            || p.payment_date <= p.accrual_start
            || self.ex_coupon_date.is_some_and(|ex| ex > p.payment_date)
            || matches!(
                self.compounding,
                Compounding::SimpleThenCompounded(_) | Compounding::CompoundedThenSimple(_)
            )
        {
            return Err(DatedXccyError::InvalidTerms);
        }
        FxResetObservation::try_new(self.reset.fixing_date, self.reset.value_date)?;
        InterestRate::try_new(self.rate, self.accrual_clock.clone(), self.compounding)?;
        Ok(())
    }

    fn cash<T: Real>(&self, notional: T, rate: T, tau: f64) -> Result<T, DatedXccyError> {
        let quote = InterestRate::try_new(rate, self.accrual_clock.clone(), self.compounding)?;
        let cash = if rate.val().abs() < f64::MIN_POSITIVE / f64::EPSILON {
            // Keep the rate annualized until the face and short accrual are combined.
            let simple = quote
                .equivalent_rate(Compounding::Simple, T::from_f64(tau))?
                .rate();
            T::sum_products(&[(Wide::from_f64(tau), [notional, simple])])
        } else {
            let g = match self.compounding {
                Compounding::Simple => rate * tau,
                Compounding::Continuous => (rate * tau).exp_m1(),
                Compounding::Compounded(freq) => {
                    let m = freq.periods_per_year() as f64;
                    let log_base = if (rate.val() / m) < -0.5 {
                        ((rate + m) / m).ln()
                    } else {
                        (rate / m).ln_1p()
                    };
                    (log_base * (m * tau)).exp_m1()
                }
                Compounding::SimpleThenCompounded(_) | Compounding::CompoundedThenSimple(_) => {
                    return Err(DatedXccyError::InvalidTerms);
                }
            };
            notional * g
        };
        cash.all_lanes_finite()
            .then_some(cash)
            .ok_or(DatedXccyError::InvalidValue)
    }

    pub fn notional<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        market: &DiscountingFxResetMarket<'_, T>,
    ) -> Result<T, DatedXccyError> {
        market.reset_notional(pair, resettable_leg, self.reset, self.foreign_notional)
    }

    pub fn amount<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        market: &DiscountingFxResetMarket<'_, T>,
    ) -> Result<T, DatedXccyError> {
        self.amount_with_rate(pair, resettable_leg, market, T::from_f64(self.rate))
    }

    pub fn amount_with_rate<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        market: &DiscountingFxResetMarket<'_, T>,
        rate: T,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n = self.notional(pair, resettable_leg, market)?;
            self.cash(n, rate, self.period.fraction)
        })
    }

    pub fn accrued_amount<T: Real>(
        &self,
        date: Date,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        market: &DiscountingFxResetMarket<'_, T>,
        rate_override: Option<T>,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let Some(tau) = ql_curves::ex_coupon_accrual_fraction(
                date,
                self.period.accrual_start,
                self.period.accrual_end,
                self.period.payment_date,
                self.ex_coupon_date,
                &self.accrual_clock,
                (self.period.reference_start, self.period.reference_end),
            )
            .map_err(|_| DatedXccyError::InvalidTerms)?
            else {
                return Ok(T::zero());
            };
            let r = rate_override.unwrap_or_else(|| T::from_f64(self.rate));
            if r.val() == 0. && !r.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            let n = self.notional(pair, resettable_leg, market)?;
            Ok(self.cash(n, r, tau.abs())? * tau.signum())
        })
    }
}

/// Underlying floating-rate coupon wrapped by [`FxResetFloatingCoupon`].
#[derive(Clone, Debug, PartialEq)]
pub enum FxResetUnderlyingCoupon {
    Ibor(IborCoupon),
    Overnight(OvernightCoupon),
}

impl FxResetUnderlyingCoupon {
    fn into_coupon(self) -> Coupon {
        match self {
            Self::Ibor(c) => Coupon::Ibor(c),
            Self::Overnight(c) => Coupon::Overnight(c),
        }
    }
}

/// FX-resetting floating-rate coupon (`QuantLib::FxResetCoupon`).
/// Reset and value dates can differ. The FX and rate markets must share an
/// as-of date so neither input can use fixings published after valuation.
#[derive(Clone, Debug, PartialEq)]
pub struct FxResetFloatingCoupon {
    coupon: Coupon,
    pub foreign_notional: f64,
    pub gearing: f64,
    pub spread: f64,
    pub reset: FxResetObservation,
}

impl FxResetFloatingCoupon {
    pub fn try_new(
        underlying: FxResetUnderlyingCoupon,
        foreign_notional: f64,
        gearing: f64,
        spread: f64,
        reset: FxResetObservation,
    ) -> Result<Self, DatedXccyError> {
        let coupon = Self {
            coupon: underlying.into_coupon(),
            foreign_notional,
            gearing,
            spread,
            reset,
        };
        coupon.validate()?;
        Ok(coupon)
    }

    fn validate(&self) -> Result<(), DatedXccyError> {
        if !self.foreign_notional.is_finite()
            || self.foreign_notional <= 0.0
            || !self.gearing.is_finite()
            || !self.spread.is_finite()
        {
            return Err(DatedXccyError::InvalidTerms);
        }
        FxResetObservation::try_new(self.reset.fixing_date, self.reset.value_date)?;
        Ok(())
    }

    pub fn payment_date(&self) -> Date {
        self.coupon.payment_date()
    }
    pub fn accrual_start(&self) -> Date {
        self.coupon.accrual_start()
    }
    pub fn accrual_end(&self) -> Date {
        self.coupon.accrual_end()
    }
    pub fn ex_coupon_date(&self) -> Option<Date> {
        self.coupon.ex_coupon_date()
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.coupon.accrual_fraction()
    }
    pub fn fx_reset_date(&self) -> Date {
        self.reset.fixing_date
    }
    pub fn fx_reset_value_date(&self) -> Date {
        self.reset.value_date
    }

    pub fn notional<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        market: &DiscountingFxResetMarket<'_, T>,
    ) -> Result<T, DatedXccyError> {
        market.reset_notional(pair, resettable_leg, self.reset, self.foreign_notional)
    }

    pub fn amount<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        fx_market: &DiscountingFxResetMarket<'_, T>,
        rate_market: &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
    ) -> Result<T, DatedXccyError> {
        self.amount_with_spread(
            pair,
            resettable_leg,
            fx_market,
            rate_market,
            T::from_f64(self.gearing),
            T::from_f64(self.spread),
        )
    }

    pub fn amount_with_spread<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        fx_market: &DiscountingFxResetMarket<'_, T>,
        rate_market: &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
        gearing: T,
        spread: T,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if rate_market.as_of != fx_market.as_of {
                return Err(DatedXccyError::InvalidMarket);
            }
            let n = self.notional(pair, resettable_leg, fx_market)?;
            let unit = self.coupon.unit_amount(rate_market, gearing, spread)?;
            let out = n * unit;
            out.all_lanes_finite()
                .then_some(out)
                .ok_or(DatedXccyError::InvalidValue)
        })
    }

    pub fn accrued_amount<T: Real>(
        &self,
        date: Date,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        fx_market: &DiscountingFxResetMarket<'_, T>,
        rate_market: &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
        spread_override: Option<T>,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if rate_market.as_of != fx_market.as_of {
                return Err(DatedXccyError::InvalidMarket);
            }
            if date <= self.accrual_start()
                || date > self.payment_date()
                || (date >= self.accrual_end()
                    && self.ex_coupon_date().is_some_and(|ex| ex <= date))
            {
                return Ok(T::zero());
            }
            let s = spread_override.unwrap_or_else(|| T::from_f64(self.spread));
            let unit = self
                .coupon
                .unit_accrued_amount(date, rate_market, self.gearing, s)?;
            // Distinct dates can still span zero accrual. An active spread
            // at zero, however, retains its sensitivity to the FX notional.
            if unit.val() == 0. && !unit.has_nonzero_derivative_lanes() {
                return Ok(T::zero());
            }
            let n = self.notional(pair, resettable_leg, fx_market)?;
            let out = n * unit;
            out.all_lanes_finite()
                .then_some(out)
                .ok_or(DatedXccyError::InvalidValue)
        })
    }
}

/// Individual FX-linked or FX-resetting cashflow on a [`DatedFxResetLeg`].
#[derive(Clone, Debug, PartialEq)]
pub enum FxLinkedCashFlow {
    /// Single signed foreign cashflow `foreign_amount * FX(reset)` paid on `payment_date`.
    Simple {
        payment_date: Date,
        foreign_amount: f64,
        reset: FxResetObservation,
    },
    /// Netted or gross FX-resetting principal exchange (`+N_f * FX(prev) - N_f * FX(curr)`).
    NotionalExchange(FxResetNotionalExchange),
    /// FX-linked fixed-rate coupon.
    FixedCoupon(FxResetFixedCoupon),
    /// FX-linked IBOR or compounded/averaged overnight coupon.
    FloatingCoupon(FxResetFloatingCoupon),
}

impl FxLinkedCashFlow {
    pub fn payment_date(&self) -> Date {
        match self {
            Self::Simple { payment_date, .. } => *payment_date,
            Self::NotionalExchange(ex) => ex.payment_date,
            Self::FixedCoupon(c) => c.period.payment_date,
            Self::FloatingCoupon(c) => c.payment_date(),
        }
    }

    pub fn amount<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        fx_market: &DiscountingFxResetMarket<'_, T>,
        rate_market: Option<&IndexMarket<'_, dyn YieldTermStructure<T> + '_>>,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| match self {
            Self::Simple {
                foreign_amount,
                reset,
                ..
            } => {
                if !foreign_amount.is_finite() {
                    return Err(DatedXccyError::InvalidTerms);
                }
                let out = fx_market
                    .quote(pair, *reset)?
                    .cash(resettable_leg, *foreign_amount);
                out.all_lanes_finite()
                    .then_some(out)
                    .ok_or(DatedXccyError::InvalidValue)
            }
            Self::NotionalExchange(ex) => ex.amount(pair, resettable_leg, fx_market),
            Self::FixedCoupon(c) => c.amount(pair, resettable_leg, fx_market),
            Self::FloatingCoupon(c) => {
                let m = rate_market.ok_or(DatedXccyError::InvalidMarket)?;
                c.amount(pair, resettable_leg, fx_market, m)
            }
        })
    }
}

/// Principal-exchange structure for a mark-to-market [`DatedFxResetLeg`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FxPrincipalExchangeMode {
    /// Standard QuantLib MtM netted exchanges: `-N_f * FX(r_0)` at inception,
    /// `+N_f * (FX(r_{i-1}) - FX(r_i))` at each interior reset value date, and
    /// `+N_f * FX(r_{n-1})` at maturity.
    #[default]
    Netted,
    /// Explicit gross MtM roll flows per period: `-N_f * FX(r_i)` at period start and
    /// `+N_f * FX(r_i)` at period end (identical PV to [`Self::Netted`] when adjacent
    /// boundaries coincide).
    GrossMtmRoll,
    /// FX-linked start/end exchanges per period where period start pays `-N_f * FX(r_start_i)`
    /// and period end receives `+N_f * FX(r_end_i)` fixed off `accrual_end_i`.
    StartAndEndReset,
    /// Coupon-only FX-linked leg with no principal exchanges.
    None,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedFxResetLegValue<T: Real = f64> {
    /// Total PV in the resettable (domestic) leg's currency at `dates.npv_date`.
    pub npv: T,
    /// Total PV converted to the constant (foreign) currency at `dates.npv_date`.
    pub npv_constant_ccy: T,
    /// Coupon-only PV in the resettable currency at `dates.npv_date`.
    pub coupon_npv: T,
    /// Principal-exchange PV in the resettable currency at `dates.npv_date`.
    pub principal_npv: T,
    /// Unsigned discounted FX-resetting accrual annuity `sum_i N_f * FX(r_i) * tau_i * DF(pay_i)`
    /// in the resettable currency.
    pub annuity: T,
    /// Entitled coupon FX resets in accrual order.
    pub resets: Vec<DatedXccyReset<T>>,
    /// Entitled undiscounted cashflow `(payment_date, amount_in_resettable_ccy)` entries.
    pub cashflows: Vec<(Date, T)>,
}

/// Resolved mark-to-market FX-resetting / FX-linked cashflow leg.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedFxResetLeg {
    pair: FxPair,
    resettable_leg: XccyLeg,
    flows: Vec<FxLinkedCashFlow>,
    last_pay: Date,
    latest: Date,
}

fn assemble_principal_and_coupon_flows<C>(
    foreign_notional: f64,
    schedule: &Schedule,
    principal_payment: SwapPayment<'_>,
    coupons: Vec<C>,
    fx_convention: &FxResetConvention,
    mode: FxPrincipalExchangeMode,
    mut make_coupon: impl FnMut(
        usize,
        C,
        FxResetObservation,
    ) -> Result<FxLinkedCashFlow, DatedXccyError>,
) -> Result<Vec<FxLinkedCashFlow>, DatedXccyError> {
    let dates = schedule.dates();
    let n = coupons.len();
    let initial_date = principal_payment.pay(dates[0])?;
    let final_date = principal_payment.pay(dates[n])?;
    let exchange = |payment_date, previous_reset, current_reset| {
        FxLinkedCashFlow::NotionalExchange(FxResetNotionalExchange {
            payment_date,
            foreign_notional,
            previous_reset,
            current_reset,
        })
    };
    let capacity = match mode {
        FxPrincipalExchangeMode::None => n,
        FxPrincipalExchangeMode::Netted => 2 * n + 1,
        _ => 3 * n,
    };
    let mut flows = Vec::with_capacity(capacity);
    let mut previous = None;
    for (i, coupon) in coupons.into_iter().enumerate() {
        let reset = fx_convention.reset(dates[i])?;
        if mode != FxPrincipalExchangeMode::None {
            let pay = if i == 0 { initial_date } else { dates[i] };
            flows.push(exchange(pay, previous, Some(reset)));
        }
        flows.push(make_coupon(i, coupon, reset)?);
        match mode {
            FxPrincipalExchangeMode::Netted => previous = Some(reset),
            FxPrincipalExchangeMode::None => (),
            FxPrincipalExchangeMode::GrossMtmRoll | FxPrincipalExchangeMode::StartAndEndReset => {
                let pay = if i + 1 == n { final_date } else { dates[i + 1] };
                let close = if mode == FxPrincipalExchangeMode::StartAndEndReset {
                    fx_convention.reset(dates[i + 1])?
                } else {
                    reset
                };
                flows.push(exchange(pay, Some(close), None));
            }
        }
    }
    if previous.is_some() {
        flows.push(exchange(final_date, previous, None));
    }
    Ok(flows)
}

impl DatedFxResetLeg {
    pub fn from_cashflows(
        pair: FxPair,
        resettable_leg: XccyLeg,
        mut flows: Vec<FxLinkedCashFlow>,
    ) -> Result<Self, DatedXccyError> {
        flows.sort_by_key(FxLinkedCashFlow::payment_date);
        let last_pay = flows
            .last()
            .ok_or(DatedXccyError::InvalidTerms)?
            .payment_date();
        let mut latest = last_pay;
        for f in &flows {
            match f {
                FxLinkedCashFlow::Simple {
                    reset,
                    foreign_amount,
                    ..
                } => {
                    if !foreign_amount.is_finite() {
                        return Err(DatedXccyError::InvalidTerms);
                    }
                    FxResetObservation::try_new(reset.fixing_date, reset.value_date)?;
                    latest = latest.max(reset.value_date);
                }
                FxLinkedCashFlow::NotionalExchange(ex) => {
                    ex.validate()?;
                    if let Some(p) = ex.previous_reset {
                        latest = latest.max(p.value_date);
                    }
                    if let Some(c) = ex.current_reset {
                        latest = latest.max(c.value_date);
                    }
                }
                FxLinkedCashFlow::FixedCoupon(c) => {
                    c.validate()?;
                    latest = latest.max(c.period.accrual_end).max(c.reset.value_date);
                }
                FxLinkedCashFlow::FloatingCoupon(c) => {
                    c.validate()?;
                    latest = latest
                        .max(c.coupon.end_projection())
                        .max(c.reset.value_date);
                }
            }
        }
        Ok(Self {
            pair,
            resettable_leg,
            flows,
            last_pay,
            latest,
        })
    }

    /// Build an FX-resetting fixed-rate leg from `schedule`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_fixed_schedule(
        pair: FxPair,
        resettable_leg: XccyLeg,
        schedule: &Schedule,
        foreign_notional: f64,
        fixed_rate: f64,
        tenor: Period,
        accrual_clock: DayCounter,
        compounding: Compounding,
        coupon_payment: SwapPayment<'_>,
        principal_payment: SwapPayment<'_>,
        fx_convention: &FxResetConvention,
        exchange_mode: FxPrincipalExchangeMode,
    ) -> Result<Self, DatedXccyError> {
        if schedule.len() < 2 || !foreign_notional.is_finite() || foreign_notional <= 0.0 {
            return Err(DatedXccyError::InvalidTerms);
        }
        // Validate the hybrid frequency even on a one-coupon schedule.
        InterestRate::try_new(0., accrual_clock.clone(), compounding)?;
        let periods = coupon_payment.fixed_accruals(schedule, tenor, &accrual_clock)?;
        let total_periods = periods.len();
        let flows = assemble_principal_and_coupon_flows(
            foreign_notional,
            schedule,
            principal_payment,
            periods,
            fx_convention,
            exchange_mode,
            |i, period, reset| {
                let cpn_comp = match compounding {
                    Compounding::SimpleThenCompounded(_) if i == 0 => Compounding::Simple,
                    Compounding::CompoundedThenSimple(_) if i + 1 == total_periods => {
                        Compounding::Simple
                    }
                    Compounding::SimpleThenCompounded(f) | Compounding::CompoundedThenSimple(f) => {
                        Compounding::Compounded(f)
                    }
                    other => other,
                };
                Ok(FxLinkedCashFlow::FixedCoupon(FxResetFixedCoupon {
                    period,
                    foreign_notional,
                    rate: fixed_rate,
                    accrual_clock: accrual_clock.clone(),
                    compounding: cpn_comp,
                    ex_coupon_date: None,
                    reset,
                }))
            },
        )?;
        Self::from_cashflows(pair, resettable_leg, flows)
    }

    /// Build an FX-resetting IBOR or overnight floating-rate leg from `schedule`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_floating_schedule<C: Into<XccyCouponConvention>>(
        pair: FxPair,
        resettable_leg: XccyLeg,
        schedule: &Schedule,
        foreign_notional: f64,
        index: Arc<RateIndex>,
        tenor: Period,
        accrual_clock: DayCounter,
        coupon_convention: C,
        gearing: f64,
        spread: f64,
        coupon_payment: SwapPayment<'_>,
        principal_payment: SwapPayment<'_>,
        fx_convention: &FxResetConvention,
        exchange_mode: FxPrincipalExchangeMode,
    ) -> Result<Self, DatedXccyError> {
        if schedule.len() < 2
            || !foreign_notional.is_finite()
            || foreign_notional <= 0.0
            || !gearing.is_finite()
            || !spread.is_finite()
        {
            return Err(DatedXccyError::InvalidTerms);
        }
        let conv = coupon_convention.into();
        let bdc = match conv {
            XccyCouponConvention::Ibor(_) => schedule.convention,
            XccyCouponConvention::Overnight(_) => coupon_payment.convention,
        };
        let refs = schedule.floating_coupon_reference_periods(tenor, bdc)?;
        let coupons = schedule
            .dates()
            .windows(2)
            .zip(refs)
            .map(|(w, r)| {
                Coupon::resolve(
                    index.clone(),
                    w,
                    coupon_payment.pay(w[1])?,
                    accrual_clock.clone(),
                    conv,
                    r,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let flows = assemble_principal_and_coupon_flows(
            foreign_notional,
            schedule,
            principal_payment,
            coupons,
            fx_convention,
            exchange_mode,
            |_, coupon, reset| {
                Ok(FxLinkedCashFlow::FloatingCoupon(FxResetFloatingCoupon {
                    coupon,
                    foreign_notional,
                    gearing,
                    spread,
                    reset,
                }))
            },
        )?;
        Self::from_cashflows(pair, resettable_leg, flows)
    }

    pub fn pair(&self) -> &FxPair {
        &self.pair
    }
    pub fn resettable_leg(&self) -> XccyLeg {
        self.resettable_leg
    }
    pub fn flows(&self) -> &[FxLinkedCashFlow] {
        &self.flows
    }
    pub fn last_payment_date(&self) -> Date {
        self.last_pay
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    /// Value a fixed-only / principal-exchange [`DatedFxResetLeg`] without requiring a rate index market.
    pub fn price_fixed<T: Real>(
        &self,
        fx_market: &DiscountingFxResetMarket<'_, T>,
        dates: SwapValuationDates,
        fixed_rate_override: Option<T>,
    ) -> Result<DatedFxResetLegValue<T>, DatedXccyError> {
        self.evaluate(fx_market, None, dates, fixed_rate_override, None)
    }

    /// Value any [`DatedFxResetLeg`] (fixed, IBOR, or overnight coupons plus FX-resetting exchanges).
    pub fn price<T: Real>(
        &self,
        fx_market: &DiscountingFxResetMarket<'_, T>,
        rate_market: Option<&IndexMarket<'_, dyn YieldTermStructure<T> + '_>>,
        dates: SwapValuationDates,
        spread_override: Option<T>,
    ) -> Result<DatedFxResetLegValue<T>, DatedXccyError> {
        self.evaluate(fx_market, rate_market, dates, None, spread_override)
    }

    fn evaluate<T: Real>(
        &self,
        fx_market: &DiscountingFxResetMarket<'_, T>,
        rate_market: Option<&IndexMarket<'_, dyn YieldTermStructure<T> + '_>>,
        dates: SwapValuationDates,
        fixed_rate_override: Option<T>,
        spread_override: Option<T>,
    ) -> Result<DatedFxResetLegValue<T>, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            fx_market.validate(&self.pair)?;
            if !dates.valid(fx_market.as_of, fx_market.base_discount.reference_date())
                || !dates.valid(fx_market.as_of, fx_market.quote_discount.reference_date())
                || rate_market.is_some_and(|m| m.as_of != fx_market.as_of)
                || fixed_rate_override.is_some_and(|r| !r.all_lanes_finite())
                || spread_override.is_some_and(|s| !s.all_lanes_finite())
            {
                return Err(DatedXccyError::InvalidMarket);
            }

            let (disc_curve, disc_clock) = match self.resettable_leg {
                XccyLeg::Base => (fx_market.base_discount, fx_market.base_discount_clock),
                XccyLeg::Quote => (fx_market.quote_discount, fx_market.quote_discount_clock),
            };
            let mut disc = None;

            let mut coupon_npv = T::zero();
            let mut principal_npv = T::zero();
            let mut advance: Option<Advance<T>> = None;
            let mut annuity = T::zero();
            let mut resets = Vec::new();
            let mut cashflows = Vec::new();

            for f in &self.flows {
                let pay = f.payment_date();
                let ex = match f {
                    FxLinkedCashFlow::FixedCoupon(c) => c.ex_coupon_date,
                    FxLinkedCashFlow::FloatingCoupon(c) => c.ex_coupon_date(),
                    _ => None,
                };
                if !dates.entitled_coupon(pay, ex) {
                    continue;
                }
                if disc.is_none() {
                    disc = Some(CashflowDiscount::new(
                        disc_curve,
                        disc_clock,
                        dates.npv_date,
                    )?);
                }
                let df = disc.as_ref().unwrap().at(pay)?;
                let (mut face, mut value) = match f {
                    FxLinkedCashFlow::NotionalExchange(x) => (
                        x.foreign_notional,
                        x.resolve(&self.pair, self.resettable_leg, fx_market)?,
                    ),
                    FxLinkedCashFlow::Simple {
                        foreign_amount,
                        reset,
                        ..
                    } => {
                        let quote = fx_market.quote(&self.pair, *reset)?;
                        (
                            -*foreign_amount,
                            ExchangeValue {
                                previous: None,
                                current: Some(quote),
                                amount: quote.cash(self.resettable_leg, *foreign_amount),
                            },
                        )
                    }
                    FxLinkedCashFlow::FixedCoupon(c) => {
                        let reset = fx_market.quote(&self.pair, c.reset)?.report(
                            self.resettable_leg,
                            c.reset,
                            c.foreign_notional,
                        )?;
                        let n = reset.notional;
                        let r = fixed_rate_override.unwrap_or_else(|| T::from_f64(c.rate));
                        let amt = c.cash(n, r, c.period.fraction)?;
                        coupon_npv += amt * df;
                        annuity += n * (df * c.period.fraction);
                        resets.push(reset);
                        cashflows.push((pay, amt));
                        continue;
                    }
                    FxLinkedCashFlow::FloatingCoupon(c) => {
                        let m = rate_market.ok_or(DatedXccyError::InvalidMarket)?;
                        let reset = fx_market.quote(&self.pair, c.reset)?.report(
                            self.resettable_leg,
                            c.reset,
                            c.foreign_notional,
                        )?;
                        let n = reset.notional;
                        let s = spread_override.unwrap_or_else(|| T::from_f64(c.spread));
                        let unit = c.coupon.unit_amount(m, T::from_f64(c.gearing), s)?;
                        let amt = n * unit;
                        coupon_npv += amt * df;
                        annuity += n * (df * c.accrual_fraction());
                        resets.push(reset);
                        cashflows.push((pay, amt));
                        continue;
                    }
                };
                cashflows.push((pay, value.amount));

                // Pair each live advance with its repayment, including a
                // repayment embedded in a netted interior roll.
                if let Some(start) = advance.take() {
                    if start.face == -face {
                        std::mem::swap(&mut value.previous, &mut value.current);
                        face = -face;
                    }
                    if let Some(previous) = value.previous
                        && start.face == face
                    {
                        principal_npv +=
                            start.repaid(fx_market, self.resettable_leg, pay, previous, df);
                        value.previous = None;
                    } else {
                        principal_npv -=
                            start.quote.cash(self.resettable_leg, start.face) * start.df;
                    }
                }
                if value.previous.is_some() {
                    principal_npv += value.amount * df;
                } else {
                    advance = value.current.map(|quote| Advance {
                        date: pay,
                        face,
                        quote,
                        df,
                    });
                }
            }

            if let Some(start) = advance {
                principal_npv -= start.quote.cash(self.resettable_leg, start.face) * start.df;
            }
            let npv = coupon_npv + principal_npv;
            let npv_constant_ccy = if cashflows.is_empty() {
                T::zero()
            } else {
                let quote_per_base =
                    fx_market.forward_fx(&self.pair, XccyLeg::Quote, dates.npv_date)?;
                match self.resettable_leg {
                    XccyLeg::Base => npv * quote_per_base,
                    XccyLeg::Quote => npv / quote_per_base,
                }
            };

            if ![npv, npv_constant_ccy, coupon_npv, principal_npv, annuity]
                .iter()
                .all(|v| v.all_lanes_finite())
                || resets
                    .iter()
                    .any(|r| !r.quote_per_base.all_lanes_finite() || !r.notional.all_lanes_finite())
                || cashflows.iter().any(|(_, a)| !a.all_lanes_finite())
            {
                return Err(DatedXccyError::InvalidValue);
            }

            Ok(DatedFxResetLegValue {
                npv,
                npv_constant_ccy,
                coupon_npv,
                principal_npv,
                annuity,
                resets,
                cashflows,
            })
        })
    }
}
