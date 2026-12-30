//! Dated IBOR and overnight cross-currency basis swaps. FX is quote currency per unit of base;
//! projected resets use collateral discount curves, not the coupon projection curves.
pub(crate) mod coupon;
use coupon::{Coupon, LegValue};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, InterestRateError, RateIndex, SwapPayment,
    SwapValuationDates, TodayFixing, YieldTermStructure,
};
use ql_instruments::{
    IborCouponConvention, IborCouponError, IndexMarket, OvernightConvention, OvernightCouponError,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention::Preceding, Date, DayCounter, Period, Schedule, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FxPair {
    base: String,
    quote: String,
}
impl FxPair {
    pub fn new(base: impl Into<String>, quote: impl Into<String>) -> Result<Self, DatedXccyError> {
        let (base, quote) = (base.into(), quote.into());
        if base.trim().is_empty()
            || quote.trim().is_empty()
            || base != base.trim()
            || quote != quote.trim()
            || base.eq_ignore_ascii_case(&quote)
        {
            return Err(DatedXccyError::InvalidTerms);
        }
        Ok(Self { base, quote })
    }
    pub fn base(&self) -> &str {
        &self.base
    }
    pub fn quote(&self) -> &str {
        &self.quote
    }
}
#[derive(Clone, Debug)]
pub struct FxFixings {
    pair: FxPair,
    values: Vec<(Date, f64)>,
}
impl FxFixings {
    pub fn new(pair: FxPair, mut fixings: Vec<(Date, f64)>) -> Result<Self, DatedXccyError> {
        fixings.sort_by_key(|r| r.0);
        if fixings.windows(2).any(|w| w[0].0 == w[1].0)
            || fixings.iter().any(|(_, s)| !s.is_finite() || *s <= 0.)
        {
            return Err(DatedXccyError::InvalidMarket);
        }
        Ok(Self {
            pair,
            values: fixings,
        })
    }
    pub fn pair(&self) -> &FxPair {
        &self.pair
    }
    pub fn known(
        &self,
        date: Date,
        today: Date,
        policy: TodayFixing,
    ) -> Result<Option<f64>, DatedXccyError> {
        if date > today || date == today && policy == TodayFixing::Forecast {
            return Ok(None);
        }
        let x = self
            .values
            .binary_search_by_key(&date, |r| r.0)
            .ok()
            .map(|i| self.values[i].1);
        if x.is_none() && (date < today || policy == TodayFixing::Require) {
            return Err(DatedXccyError::MissingFx(date));
        }
        Ok(x)
    }
}
#[derive(Debug, Error, PartialEq)]
pub enum DatedXccyError {
    #[error("invalid cross-currency swap terms")]
    InvalidTerms,
    #[error("invalid FX market, fixing history, or valuation dates")]
    InvalidMarket,
    #[error("FX fixing history belongs to another pair")]
    WrongPair,
    #[error("missing historical FX fixing on {0}")]
    MissingFx(Date),
    #[error("unrepresentable FX rate, cashflow, or swap value")]
    InvalidValue,
    #[error(transparent)]
    Date(#[from] TimeError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Overnight(#[from] OvernightCouponError),
    #[error("daily-compounded spread could not be fitted on its positive-growth domain")]
    FairSpread,
}

impl From<InterestRateError> for DatedXccyError {
    fn from(error: InterestRateError) -> Self {
        match error {
            InterestRateError::InvalidFrequency
            | InterestRateError::MixedCompounding
            | InterestRateError::InvalidPeriod => Self::InvalidTerms,
            InterestRateError::NonFinite | InterestRateError::InvalidFactor => Self::InvalidValue,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XccyLeg {
    Base,
    Quote,
}

#[derive(Debug, Clone, Copy)]
pub enum XccyCouponConvention {
    Ibor(IborCouponConvention),
    Overnight(OvernightConvention),
}
impl From<IborCouponConvention> for XccyCouponConvention {
    fn from(c: IborCouponConvention) -> Self {
        Self::Ibor(c)
    }
}
impl From<OvernightConvention> for XccyCouponConvention {
    fn from(c: OvernightConvention) -> Self {
        Self::Overnight(c)
    }
}

pub struct DatedXccyLegTerms<'a, C = IborCouponConvention> {
    pub index: Arc<RateIndex>,
    pub tenor: Period,
    pub accrual_clock: DayCounter,
    pub coupon_convention: C,
    pub coupon_payment: SwapPayment<'a>,
    pub principal_payment: SwapPayment<'a>,
    pub gearing: f64,
}
pub enum XccyNotionals<'a> {
    Constant {
        base: f64,
        quote: f64,
    },
    /// Intermediate notional exchanges are on the FX value date (accrual start);
    /// the leg's principal convention applies only to initial and final exchanges.
    Reset {
        leg: XccyLeg,
        constant_notional: f64,
        fixing_days: u32,
        fixing_calendar: &'a BitsetCalendar,
    },
}
pub struct DatedXccyTerms<'a, B = IborCouponConvention, Q = IborCouponConvention> {
    pub pair: FxPair,
    pub receive: XccyLeg,
    pub notionals: XccyNotionals<'a>,
    pub base: DatedXccyLegTerms<'a, B>,
    pub quote: DatedXccyLegTerms<'a, Q>,
}

/// Both discount curves must reflect the same collateral agreement. The two index
/// markets independently supply local IBOR fixings and forecasts. No FX/rate convexity is added.
pub struct DatedXccyMarket<'a, T: Real = f64> {
    pub base_rates: IndexMarket<'a, dyn YieldTermStructure<T> + 'a>,
    pub quote_rates: IndexMarket<'a, dyn YieldTermStructure<T> + 'a>,
    pub base_discount: &'a dyn YieldTermStructure<T>,
    pub base_discount_clock: &'a DayCounter,
    pub quote_discount: &'a dyn YieldTermStructure<T>,
    pub quote_discount_clock: &'a DayCounter,
    /// Quote currency per unit base, for delivery on spot_date.
    pub spot: T,
    pub spot_date: Date,
    pub fx_history: &'a FxFixings,
    pub fx_today: TodayFixing,
}
impl<T: Real> DatedXccyMarket<'_, T> {
    fn fx(&self, pair: &FxPair, date: Date) -> Result<T, DatedXccyError> {
        if &self.fx_history.pair != pair {
            return Err(DatedXccyError::WrongPair);
        }
        if !self.spot.all_lanes_finite()
            || self.spot.val() <= 0.
            || self.spot_date < self.base_rates.as_of
        {
            return Err(DatedXccyError::InvalidMarket);
        }
        projected_fx(
            self.spot,
            self.spot_date,
            date,
            (self.base_discount, self.base_discount_clock),
            (self.quote_discount, self.quote_discount_clock),
        )
    }
}

pub(crate) fn projected_fx<T: Real>(
    spot: T,
    spot_date: Date,
    date: Date,
    base: (&dyn YieldTermStructure<T>, &DayCounter),
    quote: (&dyn YieldTermStructure<T>, &DayCounter),
) -> Result<T, DatedXccyError> {
    if date == spot_date {
        return Ok(spot);
    }
    let b = CashflowDiscount::new(base.0, base.1, spot_date)?.at(date)?;
    let q = CashflowDiscount::new(quote.0, quote.1, spot_date)?.at(date)?;
    positive(crate::fx_forward_rate(spot, q, b))
}

// Each end is (payment date, native amount, discount to the NPV date).
// Match each advance to its repayment before adding the smaller coupons.
pub(crate) fn net_principal<T: Real>(
    curve: &dyn YieldTermStructure<T>,
    clock: &DayCounter,
    advance: Option<(Date, T, T)>,
    repayment: Option<(Date, T, T)>,
) -> T {
    match (advance, repayment) {
        (Some((a, n0, p0)), Some((b, n1, p1))) => {
            if (p1.val() - p0.val()).abs() < 0.5 * p0.val()
                && (n1.val() - n0.val()).abs() <= 0.5 * n0.val().abs()
            {
                let change = if let Some(rate) = curve.flat_zero_rate() {
                    let time = |date| ql_curves::curve_time(clock, curve.reference_date(), date);
                    p0 * (rate * (time(a) - time(b))).exp_m1()
                } else {
                    p1 - p0
                };
                n0.mul_add(change, (n1 - n0) * p1)
            } else {
                n1 * p1 - n0 * p0
            }
        }
        (Some((_, n, p)), None) => -n * p,
        (None, Some((_, n, p))) => n * p,
        (None, None) => T::zero(),
    }
}

pub(crate) fn positive<T: Real>(v: T) -> Result<T, DatedXccyError> {
    if v.all_lanes_finite() && v.val() > 0. {
        Ok(v)
    } else {
        Err(DatedXccyError::InvalidValue)
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedXccyReset<T: Real = f64> {
    pub fixing_date: Date,
    pub value_date: Date,
    pub quote_per_base: T,
    /// In the resettable leg's own currency.
    pub notional: T,
}
#[derive(Debug, Clone)]
pub struct DatedXccyValue<T: Real = f64> {
    /// Total in quote currency, at the NPV date.
    pub npv: T,
    /// Signed leg PVs in their respective currencies.
    pub base_leg_native: T,
    pub quote_leg_native: T,
    /// Signed base leg converted to quote currency at the reporting date.
    pub base_leg_pv: T,
    pub fair_base_spread: Option<T>,
    pub fair_quote_spread: Option<T>,
    /// Resets of entitled coupons, in accrual order.
    pub resets: Vec<DatedXccyReset<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FloatingLeg {
    pub(crate) coupons: Vec<Coupon>,
    pub(crate) initial: Date,
    pub(crate) final_date: Date,
    gearing: f64,
}
impl FloatingLeg {
    pub(crate) fn build<C: Into<XccyCouponConvention>>(
        s: &Schedule,
        t: DatedXccyLegTerms<'_, C>,
        start: Date,
        end: Date,
    ) -> Result<Self, DatedXccyError> {
        if !t.gearing.is_finite() {
            return Err(DatedXccyError::InvalidTerms);
        }
        let convention = t.coupon_convention.into();
        let bdc = match convention {
            XccyCouponConvention::Ibor(_) => s.convention,
            XccyCouponConvention::Overnight(_) => t.coupon_payment.convention,
        };
        let rr = s.floating_coupon_reference_periods(t.tenor, bdc)?;
        let coupons = s
            .dates()
            .windows(2)
            .zip(rr)
            .map(|(w, r)| {
                Coupon::resolve(
                    t.index.clone(),
                    w,
                    t.coupon_payment.pay(w[1])?,
                    t.accrual_clock.clone(),
                    convention,
                    r,
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            coupons,
            initial: t.principal_payment.pay(start)?,
            final_date: t.principal_payment.pay(end)?,
            gearing: t.gearing,
        })
    }

    pub(crate) fn value<T: Real>(
        &self,
        index: &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
        (disc, clock): (&dyn YieldTermStructure<T>, &DayCounter),
        dates: SwapValuationDates,
        sign: f64,
        obs: Option<&[(Date, Date)]>,
        mut notional: impl FnMut(usize, bool) -> Result<T, DatedXccyError>,
    ) -> Result<LegValue<'_, T>, DatedXccyError> {
        let mut inner = Vec::new();
        let mut net = T::zero();
        let mut annuity = T::zero();
        let mut df = None;
        let mut discount = |pay| -> Result<T, DatedXccyError> {
            if df.is_none() {
                df = Some(CashflowDiscount::new(disc, clock, dates.npv_date)?);
            }
            Ok(df.as_ref().unwrap().at(pay)?)
        };
        let mut advance = if dates.entitled(self.initial) {
            Some((self.initial, notional(0, false)?, discount(self.initial)?))
        } else {
            None
        };
        for (i, c) in self.coupons.iter().enumerate() {
            if let Some(o) = obs
                && i > 0
                && dates.entitled(o[i].1)
            {
                let old = notional(i - 1, false)?;
                let new = notional(i, false)?;
                let p = discount(o[i].1)?;
                net += net_principal(disc, clock, advance, Some((o[i].1, old, p)));
                advance = Some((o[i].1, new, p));
            }
            if dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
                let n = notional(i, true)?;
                let p = discount(c.payment_date())?;
                if let Coupon::Overnight(on) = c
                    && on.convention().daily_spread
                {
                    if self.gearing != 0. {
                        inner.push((on, n * p * sign));
                    }
                } else {
                    net += n * c.zero_spread(index, self.gearing)? * p;
                    annuity += n * c.accrual_fraction() * p;
                }
            }
        }
        let repayment = if dates.entitled(self.final_date) {
            Some((
                self.final_date,
                notional(self.coupons.len() - 1, false)?,
                discount(self.final_date)?,
            ))
        } else {
            None
        };
        net += net_principal(disc, clock, advance, repayment);
        Ok(LegValue {
            base: net * sign,
            annuity: annuity * sign,
            inner,
            gearing: self.gearing,
            has_cash: df.is_some(),
        })
    }
}
#[derive(Clone, Debug)]
enum Notionals {
    Constant([f64; 2]),
    Reset {
        leg: XccyLeg,
        constant: f64,
        dates: Vec<(Date, Date)>,
    },
}

#[derive(Clone, Debug)]
pub struct DatedXccySwap {
    pair: FxPair,
    receive: XccyLeg,
    base: FloatingLeg,
    quote: FloatingLeg,
    notionals: Notionals,
    start: Date,
    end: Date,
    last_pay: Date,
    latest: Date,
}
impl DatedXccySwap {
    pub fn from_schedules(
        base: &Schedule,
        quote: &Schedule,
        t: DatedXccyTerms<'_>,
    ) -> Result<Self, DatedXccyError> {
        Self::from_mixed_schedules(base, quote, t)
    }
    /// Each convention determines the native coupon kernel for that leg; overnight
    /// payment tenor is the schedule tenor, not the term of the daily rate index.
    pub fn from_mixed_schedules<B: Into<XccyCouponConvention>, Q: Into<XccyCouponConvention>>(
        base: &Schedule,
        quote: &Schedule,
        t: DatedXccyTerms<'_, B, Q>,
    ) -> Result<Self, DatedXccyError> {
        if base.len() < 2 || quote.len() < 2 {
            return Err(DatedXccyError::InvalidTerms);
        }
        let start = base.dates()[0].min(quote.dates()[0]);
        let end = base.dates()[base.len() - 1].max(quote.dates()[quote.len() - 1]);
        let b = FloatingLeg::build(base, t.base, start, end)?;
        let q = FloatingLeg::build(quote, t.quote, start, end)?;
        let valid = |n: f64| n.is_finite() && n > 0.;
        let notionals = match t.notionals {
            XccyNotionals::Constant { base, quote } if valid(base) && valid(quote) => {
                Notionals::Constant([base, quote])
            }
            XccyNotionals::Reset {
                leg,
                constant_notional,
                fixing_days,
                fixing_calendar,
            } if valid(constant_notional) => {
                let lag = i32::try_from(fixing_days).map_err(|_| DatedXccyError::InvalidTerms)?;
                let dates = if leg == XccyLeg::Base { &b } else { &q }
                    .coupons
                    .iter()
                    .map(|c| {
                        let v = c.accrual_start();
                        let f = if lag == 0 {
                            v
                        } else {
                            fixing_calendar.try_advance(v, Period::Days(-lag), Preceding, false)?
                        };
                        Ok((f, v))
                    })
                    .collect::<Result<_, TimeError>>()?;
                Notionals::Reset {
                    leg,
                    constant: constant_notional,
                    dates,
                }
            }
            _ => return Err(DatedXccyError::InvalidTerms),
        };
        let mut last_pay = b.final_date.max(q.final_date).max(b.initial).max(q.initial);
        if let Notionals::Reset { dates, .. } = &notionals {
            for &(_, value) in dates.iter().skip(1) {
                last_pay = last_pay.max(value);
            }
        }
        let mut latest = end;
        for c in b.coupons.iter().chain(&q.coupons) {
            last_pay = last_pay.max(c.payment_date());
            latest = latest.max(c.end_projection());
        }
        Ok(Self {
            pair: t.pair,
            receive: t.receive,
            base: b,
            quote: q,
            notionals,
            start,
            end,
            last_pay,
            latest: latest.max(last_pay),
        })
    }
    pub fn effective_date(&self) -> Date {
        self.start
    }
    pub fn maturity_date(&self) -> Date {
        self.end
    }
    pub fn last_payment_date(&self) -> Date {
        self.last_pay
    }
    /// Includes deposit ends used for index projection, not just collateral discounting.
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }
    pub fn pair(&self) -> &FxPair {
        &self.pair
    }

    /// Booked PV in quote currency, without finding hypothetical replacement spreads.
    pub fn npv<T: Real>(
        &self,
        market: &DatedXccyMarket<'_, T>,
        dates: SwapValuationDates,
        base_spread: T,
        quote_spread: T,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            Ok(self
                .evaluate(market, dates, base_spread, quote_spread, false)?
                .npv)
        })
    }

    pub fn price<T: Real>(
        &self,
        market: &DatedXccyMarket<'_, T>,
        dates: SwapValuationDates,
        base_spread: T,
        quote_spread: T,
    ) -> Result<DatedXccyValue<T>, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.evaluate(market, dates, base_spread, quote_spread, true)
        })
    }

    fn evaluate<T: Real>(
        &self,
        market: &DatedXccyMarket<'_, T>,
        dates: SwapValuationDates,
        base_spread: T,
        quote_spread: T,
        with_quotes: bool,
    ) -> Result<DatedXccyValue<T>, DatedXccyError> {
        let asof = market.base_rates.as_of;
        if market.quote_rates.as_of != asof
            || !dates.valid(asof, market.base_discount.reference_date())
            || !dates.valid(asof, market.quote_discount.reference_date())
            || !base_spread.all_lanes_finite()
            || !quote_spread.all_lanes_finite()
        {
            return Err(DatedXccyError::InvalidMarket);
        }
        let mut resets = Vec::new();
        let mut leg = |name: XccyLeg| -> Result<LegValue<'_, T>, DatedXccyError> {
            let leg = if name == XccyLeg::Base {
                &self.base
            } else {
                &self.quote
            };
            let sign = if self.receive == name { 1. } else { -1. };
            let (index, disc, clock) = match name {
                XccyLeg::Base => (
                    &market.base_rates,
                    market.base_discount,
                    market.base_discount_clock,
                ),
                XccyLeg::Quote => (
                    &market.quote_rates,
                    market.quote_discount,
                    market.quote_discount_clock,
                ),
            };
            let (constant, obs) = match &self.notionals {
                Notionals::Constant(ns) => (ns[usize::from(name == XccyLeg::Quote)], None),
                Notionals::Reset {
                    leg: which,
                    constant,
                    dates,
                } => (*constant, (*which == name).then_some(dates.as_slice())),
            };
            let mut cache = vec![None; obs.map_or(0, |x| x.len())];
            let notional = |i: usize, report: bool| -> Result<T, DatedXccyError> {
                let Some(o) = obs else {
                    return Ok(T::from_f64(constant));
                };
                let r = match cache[i] {
                    Some(r) => r,
                    None => {
                        let (fixing_date, value_date) = o[i];
                        if market.fx_history.pair != self.pair {
                            return Err(DatedXccyError::WrongPair);
                        }
                        let fx =
                            match market
                                .fx_history
                                .known(fixing_date, asof, market.fx_today)?
                            {
                                Some(x) => T::from_f64(x),
                                None => market.fx(&self.pair, value_date)?,
                            };
                        let n = positive(if name == XccyLeg::Quote {
                            fx * constant
                        } else {
                            T::from_f64(constant) / fx
                        })?;
                        let r = DatedXccyReset {
                            fixing_date,
                            value_date,
                            quote_per_base: fx,
                            notional: n,
                        };
                        cache[i] = Some(r);
                        r
                    }
                };
                if report && with_quotes {
                    resets.push(r);
                }
                Ok(r.notional)
            };
            leg.value(index, (disc, clock), dates, sign, obs, notional)
        };
        let bc = leg(XccyLeg::Base)?;
        let qc = leg(XccyLeg::Quote)?;
        let b = bc.pv(&market.base_rates, base_spread)?;
        let q = qc.pv(&market.quote_rates, quote_spread)?;
        let fx = if bc.has_cash {
            market.fx(&self.pair, dates.npv_date)?
        } else {
            T::one()
        };
        let converted = b * fx;
        let npv = converted + q;
        if ![
            bc.base, bc.annuity, qc.base, qc.annuity, b, q, converted, npv,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(DatedXccyError::InvalidValue);
        }
        let (fair_b, fair_q) = if with_quotes {
            let b = bc.fair(&market.base_rates, base_spread, q, fx)?;
            let q = qc.fair(&market.quote_rates, quote_spread, converted, T::one())?;
            if [b, q].into_iter().flatten().any(|x| !x.all_lanes_finite()) {
                return Err(DatedXccyError::InvalidValue);
            }
            (b, q)
        } else {
            (None, None)
        };
        Ok(DatedXccyValue {
            npv,
            base_leg_native: b,
            quote_leg_native: q,
            base_leg_pv: converted,
            fair_base_spread: fair_b,
            fair_quote_spread: fair_q,
            resets,
        })
    }
}
