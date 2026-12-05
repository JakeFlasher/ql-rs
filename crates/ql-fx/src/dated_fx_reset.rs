//! Mark-to-market FX-resetting and FX-linked cashflows and legs
//! (`ql/experimental/fx/fxresetcashflows.cpp`).

use crate::dated_xccy::coupon::Coupon;
use crate::dated_xccy::positive;
use crate::{DatedXccyError, DatedXccyReset, FxFixings, FxPair, XccyCouponConvention, XccyLeg};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, Compounding, FixedCouponPeriod, InterestRate, RateIndex, SwapPayment,
    SwapValuationDates, TodayFixing, YieldTermStructure,
};
use ql_instruments::{IborCoupon, IndexMarket, OvernightCoupon};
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

impl<T: Real> DiscountingFxResetMarket<'_, T> {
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
            let quote_per_base = if date == self.spot_date {
                self.spot
            } else {
                let b = CashflowDiscount::new(
                    self.base_discount,
                    self.base_discount_clock,
                    self.spot_date,
                )?
                .at(date)?;
                let q = CashflowDiscount::new(
                    self.quote_discount,
                    self.quote_discount_clock,
                    self.spot_date,
                )?
                .at(date)?;
                positive(self.spot * (b / q))?
            };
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
            self.validate(pair)?;
            if let Some(hist_q_per_b) =
                self.fx_history
                    .known(reset.fixing_date, self.as_of, self.fx_today)?
            {
                let v = match resettable_leg {
                    XccyLeg::Quote => T::from_f64(hist_q_per_b),
                    XccyLeg::Base => T::from_f64(1.0 / hist_q_per_b),
                };
                return positive(v);
            }
            self.forward_fx(pair, resettable_leg, reset.value_date)
        })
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

impl FxResetNotionalExchange {
    pub fn try_new(
        payment_date: Date,
        foreign_notional: f64,
        previous_reset: Option<FxResetObservation>,
        current_reset: Option<FxResetObservation>,
    ) -> Result<Self, DatedXccyError> {
        if !foreign_notional.is_finite()
            || foreign_notional == 0.0
            || (previous_reset.is_none() && current_reset.is_none())
        {
            return Err(DatedXccyError::InvalidTerms);
        }
        Ok(Self {
            payment_date,
            foreign_notional,
            previous_reset,
            current_reset,
        })
    }

    pub fn amount<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        market: &DiscountingFxResetMarket<'_, T>,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let mut amt = T::zero();
            if let Some(prev) = self.previous_reset {
                amt += market.fx_rate(pair, resettable_leg, prev)? * self.foreign_notional;
            }
            if let Some(curr) = self.current_reset {
                amt -= market.fx_rate(pair, resettable_leg, curr)? * self.foreign_notional;
            }
            amt.all_lanes_finite()
                .then_some(amt)
                .ok_or(DatedXccyError::InvalidValue)
        })
    }
}

fn fixed_growth_minus_one<T: Real>(
    rate: T,
    tau: f64,
    clock: &DayCounter,
    compounding: Compounding,
) -> Result<T, DatedXccyError> {
    let _ = InterestRate::try_new(rate, clock.clone(), compounding)?;
    let g = match compounding {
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
    g.all_lanes_finite()
        .then_some(g)
        .ok_or(DatedXccyError::InvalidValue)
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
        if !foreign_notional.is_finite()
            || foreign_notional <= 0.0
            || !rate.is_finite()
            || !period.fraction.is_finite()
            || period.fraction <= 0.0
            || ex_coupon_date.is_some_and(|ex| ex > period.payment_date)
            || matches!(
                compounding,
                Compounding::SimpleThenCompounded(_) | Compounding::CompoundedThenSimple(_)
            )
        {
            return Err(DatedXccyError::InvalidTerms);
        }
        let _ = InterestRate::try_new(rate, accrual_clock.clone(), compounding)?;
        Ok(Self {
            period,
            foreign_notional,
            rate,
            accrual_clock,
            compounding,
            ex_coupon_date,
            reset,
        })
    }

    pub fn notional<T: Real>(
        &self,
        pair: &FxPair,
        resettable_leg: XccyLeg,
        market: &DiscountingFxResetMarket<'_, T>,
    ) -> Result<T, DatedXccyError> {
        positive(market.fx_rate(pair, resettable_leg, self.reset)? * self.foreign_notional)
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
            let g = fixed_growth_minus_one(
                rate,
                self.period.fraction,
                &self.accrual_clock,
                self.compounding,
            )?;
            let out = n * g;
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
        market: &DiscountingFxResetMarket<'_, T>,
        rate_override: Option<T>,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if date <= self.period.accrual_start || date > self.period.payment_date {
                return Ok(T::zero());
            }
            let stop = date.min(self.period.accrual_end);
            let is_ex = self.ex_coupon_date.is_some_and(|ex| ex <= date);
            let (a, b, sign) = if is_ex {
                (stop, self.period.accrual_end, -1.0)
            } else {
                (self.period.accrual_start, stop, 1.0)
            };
            if a == b {
                return Ok(T::zero());
            }
            let tau = self.accrual_clock.year_fraction(
                a,
                b,
                Some(self.period.reference_start),
                Some(self.period.reference_end),
            );
            if !tau.is_finite() || tau < 0.0 {
                return Err(DatedXccyError::InvalidTerms);
            }
            if tau == 0.0 {
                return Ok(T::zero());
            }
            let n = self.notional(pair, resettable_leg, market)?;
            let r = rate_override.unwrap_or_else(|| T::from_f64(self.rate));
            let g = fixed_growth_minus_one(r, tau, &self.accrual_clock, self.compounding)?;
            let out = (n * g) * sign;
            out.all_lanes_finite()
                .then_some(out)
                .ok_or(DatedXccyError::InvalidValue)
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
    fn as_coupon(&self) -> Coupon {
        match self {
            Self::Ibor(c) => Coupon::Ibor(c.clone()),
            Self::Overnight(c) => Coupon::Overnight(c.clone()),
        }
    }
}

/// FX-resetting floating-rate coupon (`QuantLib::FxResetCoupon`).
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
        if !foreign_notional.is_finite()
            || foreign_notional <= 0.0
            || !gearing.is_finite()
            || !spread.is_finite()
        {
            return Err(DatedXccyError::InvalidTerms);
        }
        Ok(Self {
            coupon: underlying.as_coupon(),
            foreign_notional,
            gearing,
            spread,
            reset,
        })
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
        positive(market.fx_rate(pair, resettable_leg, self.reset)? * self.foreign_notional)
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
            let n = self.notional(pair, resettable_leg, fx_market)?;
            let s = spread_override.unwrap_or_else(|| T::from_f64(self.spread));
            let unit =
                self.coupon
                    .unit_accrued_amount(date, rate_market, T::from_f64(self.gearing), s)?;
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
                let out = fx_market.fx_rate(pair, resettable_leg, *reset)? * *foreign_amount;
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

fn assemble_principal_and_coupon_flows<F>(
    foreign_notional: f64,
    (initial_date, final_date): (Date, Date),
    accrual_starts: &[Date],
    accrual_ends: &[Date],
    fx_convention: &FxResetConvention,
    exchange_mode: FxPrincipalExchangeMode,
    mut make_coupon: F,
) -> Result<Vec<FxLinkedCashFlow>, DatedXccyError>
where
    F: FnMut(usize, FxResetObservation) -> Result<FxLinkedCashFlow, DatedXccyError>,
{
    let n = accrual_starts.len();
    let mut resets = Vec::with_capacity(n);
    for &s in accrual_starts {
        resets.push(fx_convention.reset(s)?);
    }
    let mut flows = Vec::with_capacity(2 * n + 2);
    match exchange_mode {
        FxPrincipalExchangeMode::Netted => {
            let mut prev = None;
            for (i, &r) in resets.iter().enumerate() {
                let ex_date = if prev.is_some() {
                    r.value_date
                } else {
                    initial_date
                };
                flows.push(FxLinkedCashFlow::NotionalExchange(
                    FxResetNotionalExchange::try_new(ex_date, foreign_notional, prev, Some(r))?,
                ));
                flows.push(make_coupon(i, r)?);
                prev = Some(r);
            }
            flows.push(FxLinkedCashFlow::NotionalExchange(
                FxResetNotionalExchange::try_new(final_date, foreign_notional, prev, None)?,
            ));
        }
        FxPrincipalExchangeMode::GrossMtmRoll => {
            for (i, &r) in resets.iter().enumerate() {
                let start_pay = if i == 0 { initial_date } else { r.value_date };
                let end_pay = if i + 1 < n {
                    resets[i + 1].value_date
                } else {
                    final_date
                };
                flows.push(FxLinkedCashFlow::NotionalExchange(
                    FxResetNotionalExchange::try_new(start_pay, foreign_notional, None, Some(r))?,
                ));
                flows.push(make_coupon(i, r)?);
                flows.push(FxLinkedCashFlow::NotionalExchange(
                    FxResetNotionalExchange::try_new(end_pay, foreign_notional, Some(r), None)?,
                ));
            }
        }
        FxPrincipalExchangeMode::StartAndEndReset => {
            for (i, &r_start) in resets.iter().enumerate() {
                let start_pay = if i == 0 {
                    initial_date
                } else {
                    r_start.value_date
                };
                let r_end = fx_convention.reset(accrual_ends[i])?;
                let end_pay = if i + 1 < n {
                    r_end.value_date
                } else {
                    final_date
                };
                flows.push(FxLinkedCashFlow::NotionalExchange(
                    FxResetNotionalExchange::try_new(
                        start_pay,
                        foreign_notional,
                        None,
                        Some(r_start),
                    )?,
                ));
                flows.push(make_coupon(i, r_start)?);
                flows.push(FxLinkedCashFlow::NotionalExchange(
                    FxResetNotionalExchange::try_new(end_pay, foreign_notional, Some(r_end), None)?,
                ));
            }
        }
        FxPrincipalExchangeMode::None => {
            for (i, &r) in resets.iter().enumerate() {
                flows.push(make_coupon(i, r)?);
            }
        }
    }
    flows.sort_by_key(FxLinkedCashFlow::payment_date);
    Ok(flows)
}

impl DatedFxResetLeg {
    pub fn from_cashflows(
        pair: FxPair,
        resettable_leg: XccyLeg,
        mut flows: Vec<FxLinkedCashFlow>,
    ) -> Result<Self, DatedXccyError> {
        if flows.is_empty() {
            return Err(DatedXccyError::InvalidTerms);
        }
        flows.sort_by_key(FxLinkedCashFlow::payment_date);
        let mut last_pay = flows[0].payment_date();
        let mut latest = last_pay;
        for f in &flows {
            last_pay = last_pay.max(f.payment_date());
            match f {
                FxLinkedCashFlow::Simple { reset, .. } => {
                    latest = latest.max(reset.value_date);
                }
                FxLinkedCashFlow::NotionalExchange(ex) => {
                    if let Some(p) = ex.previous_reset {
                        latest = latest.max(p.value_date);
                    }
                    if let Some(c) = ex.current_reset {
                        latest = latest.max(c.value_date);
                    }
                }
                FxLinkedCashFlow::FixedCoupon(c) => {
                    latest = latest.max(c.period.accrual_end).max(c.reset.value_date);
                }
                FxLinkedCashFlow::FloatingCoupon(c) => {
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
            latest: latest.max(last_pay),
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
        let periods = coupon_payment.fixed_accruals(schedule, tenor, &accrual_clock)?;
        let starts = periods.iter().map(|p| p.accrual_start).collect::<Vec<_>>();
        let ends = periods.iter().map(|p| p.accrual_end).collect::<Vec<_>>();
        let initial_date = principal_payment.pay(schedule.dates()[0])?;
        let final_date = principal_payment.pay(*schedule.dates().last().unwrap())?;
        let total_periods = periods.len();
        let flows = assemble_principal_and_coupon_flows(
            foreign_notional,
            (initial_date, final_date),
            &starts,
            &ends,
            fx_convention,
            exchange_mode,
            |i, reset| {
                let cpn_comp = match compounding {
                    Compounding::SimpleThenCompounded(f) => {
                        if i == 0 {
                            Compounding::Simple
                        } else {
                            Compounding::Compounded(f)
                        }
                    }
                    Compounding::CompoundedThenSimple(f) => {
                        if i + 1 == total_periods {
                            Compounding::Simple
                        } else {
                            Compounding::Compounded(f)
                        }
                    }
                    other => other,
                };
                Ok(FxLinkedCashFlow::FixedCoupon(FxResetFixedCoupon::try_new(
                    periods[i],
                    foreign_notional,
                    fixed_rate,
                    accrual_clock.clone(),
                    cpn_comp,
                    None,
                    reset,
                )?))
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
        let starts = coupons
            .iter()
            .map(Coupon::accrual_start)
            .collect::<Vec<_>>();
        let ends = coupons.iter().map(Coupon::accrual_end).collect::<Vec<_>>();
        let initial_date = principal_payment.pay(schedule.dates()[0])?;
        let final_date = principal_payment.pay(*schedule.dates().last().unwrap())?;
        let flows = assemble_principal_and_coupon_flows(
            foreign_notional,
            (initial_date, final_date),
            &starts,
            &ends,
            fx_convention,
            exchange_mode,
            |i, reset| {
                Ok(FxLinkedCashFlow::FloatingCoupon(FxResetFloatingCoupon {
                    coupon: coupons[i].clone(),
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
            let disc = CashflowDiscount::new(disc_curve, disc_clock, dates.npv_date)?;

            let mut coupon_npv = T::zero();
            let mut principal_npv = T::zero();
            let mut annuity = T::zero();
            let mut resets = Vec::new();
            let mut cashflows = Vec::new();

            let record_reset = |reset: FxResetObservation,
                                notional: T,
                                fx_reset_per_const: T|
             -> DatedXccyReset<T> {
                let quote_per_base = match self.resettable_leg {
                    XccyLeg::Quote => fx_reset_per_const,
                    XccyLeg::Base => T::one() / fx_reset_per_const,
                };
                DatedXccyReset {
                    fixing_date: reset.fixing_date,
                    value_date: reset.value_date,
                    quote_per_base,
                    notional,
                }
            };

            for f in &self.flows {
                let pay = f.payment_date();
                if !dates.entitled(pay) {
                    continue;
                }
                let df = disc.at(pay)?;
                match f {
                    FxLinkedCashFlow::Simple { .. } | FxLinkedCashFlow::NotionalExchange(_) => {
                        let amt =
                            f.amount(&self.pair, self.resettable_leg, fx_market, rate_market)?;
                        principal_npv += amt * df;
                        cashflows.push((pay, amt));
                    }
                    FxLinkedCashFlow::FixedCoupon(c) => {
                        if c.ex_coupon_date.is_some_and(|ex| ex <= dates.settlement) {
                            continue;
                        }
                        let fx = fx_market.fx_rate(&self.pair, self.resettable_leg, c.reset)?;
                        let n = positive(fx * c.foreign_notional)?;
                        let r = fixed_rate_override.unwrap_or_else(|| T::from_f64(c.rate));
                        let g = fixed_growth_minus_one(
                            r,
                            c.period.fraction,
                            &c.accrual_clock,
                            c.compounding,
                        )?;
                        let amt = n * g;
                        coupon_npv += amt * df;
                        annuity += n * (df * c.period.fraction);
                        resets.push(record_reset(c.reset, n, fx));
                        cashflows.push((pay, amt));
                    }
                    FxLinkedCashFlow::FloatingCoupon(c) => {
                        if c.ex_coupon_date().is_some_and(|ex| ex <= dates.settlement) {
                            continue;
                        }
                        let m = rate_market.ok_or(DatedXccyError::InvalidMarket)?;
                        let fx = fx_market.fx_rate(&self.pair, self.resettable_leg, c.reset)?;
                        let n = positive(fx * c.foreign_notional)?;
                        let s = spread_override.unwrap_or_else(|| T::from_f64(c.spread));
                        let unit = c.coupon.unit_amount(m, T::from_f64(c.gearing), s)?;
                        let amt = n * unit;
                        coupon_npv += amt * df;
                        annuity += n * (df * c.accrual_fraction());
                        resets.push(record_reset(c.reset, n, fx));
                        cashflows.push((pay, amt));
                    }
                }
            }

            let npv = coupon_npv + principal_npv;
            let npv_constant_ccy = if cashflows.is_empty() {
                T::zero()
            } else {
                npv / fx_market.forward_fx(&self.pair, self.resettable_leg, dates.npv_date)?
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
