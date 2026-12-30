//! Dated cash entitlement and relative discount factors.
use crate::curves::{YieldTermStructure, curve_time};
use ql_ad::{Real, TapeScope};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError,
};
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum DatedCashflowError {
    #[error("invalid cashflow terms or discount time")]
    Terms,
    #[error("invalid discount factor or cashflow value")]
    Value,
    #[error(transparent)]
    Calendar(TimeError),
}
impl From<TimeError> for DatedCashflowError {
    fn from(e: TimeError) -> Self {
        Self::Calendar(e)
    }
}

/// Elapsed coupon fraction through payment, or the negative remaining fraction
/// from the ex-coupon date. A zero accrual needs no fixing and returns `None`.
pub fn ex_coupon_accrual_fraction(
    date: Date,
    start: Date,
    end: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    coupon_dc: &DayCounter,
    reference: (Date, Date),
) -> Result<Option<f64>, DatedCashflowError> {
    if start >= end
        || payment <= start
        || reference.0 >= reference.1
        || ex_coupon.is_some_and(|ex| ex > payment)
    {
        return Err(DatedCashflowError::Terms);
    }
    if date <= start || date > payment {
        return Ok(None);
    }
    let stop = date.min(end);
    let is_ex = ex_coupon.is_some_and(|ex| ex <= date);
    let (a, b) = if is_ex { (stop, end) } else { (start, stop) };
    if a == b {
        return Ok(None);
    }
    let raw = coupon_dc.year_fraction(a, b, Some(reference.0), Some(reference.1));
    if !raw.is_finite() || raw < 0. {
        return Err(DatedCashflowError::Terms);
    }
    Ok((raw > 0.).then_some(if is_ex { -raw } else { raw }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapValuationDates {
    pub settlement: Date,
    pub npv_date: Date,
    pub include_settlement_payments: bool,
}
impl SwapValuationDates {
    pub fn at(date: Date) -> Self {
        Self {
            settlement: date,
            npv_date: date,
            include_settlement_payments: false,
        }
    }
    /// Whether a payment belongs to the trade at settlement (before ex-coupon adjustments).
    pub fn entitled(self, d: Date) -> bool {
        d > self.settlement || self.include_settlement_payments && d == self.settlement
    }

    /// Coupon entitlement ends on the ex-date, even if settlement-day
    /// payments are included. Principal exchanges use [`Self::entitled`].
    pub fn entitled_coupon(self, payment: Date, ex_coupon: Option<Date>) -> bool {
        self.entitled(payment) && ex_coupon.is_none_or(|ex| ex > self.settlement)
    }

    /// Settlement cannot precede valuation; neither cash reporting date can precede the discount origin.
    pub fn valid(self, as_of: Date, reference: Date) -> bool {
        self.settlement >= as_of && self.settlement >= reference && self.npv_date >= reference
    }
}

/// Discount cash at payment dates into units of the chosen NPV date.
pub struct CashflowDiscount<'a, T: Real, C: ?Sized> {
    curve: &'a C,
    clock: &'a DayCounter,
    numeraire: T,
    numeraire_time: f64,
}
impl<'a, T: Real, C: YieldTermStructure<T> + ?Sized> CashflowDiscount<'a, T, C> {
    fn time(c: &C, dc: &DayCounter, d: Date) -> Result<f64, DatedCashflowError> {
        let origin = c.reference_date();
        let t = curve_time(dc, origin, d);
        (d >= origin && t.is_finite() && t >= 0.)
            .then_some(t)
            .ok_or(DatedCashflowError::Terms)
    }

    fn positive(value: T) -> Result<T, DatedCashflowError> {
        (value.all_lanes_finite() && value.val() > 0.)
            .then_some(value)
            .ok_or(DatedCashflowError::Value)
    }

    pub fn new(c: &'a C, dc: &'a DayCounter, d: Date) -> Result<Self, DatedCashflowError> {
        let numeraire_time = Self::time(c, dc, d)?;
        let numeraire =
            TapeScope::rollback_on_err(|| Self::positive(c.discount_factor(numeraire_time)))?;
        Ok(Self {
            curve: c,
            clock: dc,
            numeraire,
            numeraire_time,
        })
    }
    pub fn at(&self, date: Date) -> Result<T, DatedCashflowError> {
        let t = Self::time(self.curve, self.clock, date)?;
        // Distinct dates can still have equal curve times. Entitlement is
        // decided on the dates, but the discount ratio is exactly one.
        if t == self.numeraire_time {
            return Ok(T::one());
        }
        TapeScope::rollback_on_err(|| {
            let d = Self::positive(self.curve.discount_factor(t))?;
            if d.val().is_subnormal() || self.numeraire.val().is_subnormal() {
                let growth = crate::log_discount_ratio(
                    self.curve,
                    t,
                    d,
                    self.numeraire_time,
                    self.numeraire,
                );
                return Self::positive(growth.exp());
            }
            Self::positive(d / self.numeraire)
        })
    }

    /// Discount notional times each entitled contractual accrual fraction.
    pub fn fixed_annuity(
        &self,
        leg: &[(Date, f64)],
        notional: f64,
        dates: SwapValuationDates,
    ) -> Result<T, DatedCashflowError> {
        self.fixed_annuity_on(leg.iter().copied(), notional, dates)
    }
    /// The same annuity for resolved coupons stored in another representation.
    pub fn fixed_annuity_on(
        &self,
        leg: impl IntoIterator<Item = (Date, f64)>,
        notional: f64,
        dates: SwapValuationDates,
    ) -> Result<T, DatedCashflowError> {
        TapeScope::rollback_on_err(|| {
            if !notional.is_finite() || notional < 0. {
                return Err(DatedCashflowError::Terms);
            }
            let mut a = T::zero();
            for (pay, tau) in leg {
                if !tau.is_finite() || tau < 0. {
                    return Err(DatedCashflowError::Terms);
                }
                if dates.entitled(pay) {
                    let scale = ql_ad::ScaledJetCoeff::from_f64(tau) * notional;
                    a += T::sum_products(&[(scale, [self.at(pay)?])]);
                }
            }
            a.all_lanes_finite()
                .then_some(a)
                .ok_or(DatedCashflowError::Value)
        })
    }
}

/// Contractual fixed coupon; rate and notional are applied at valuation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedCouponPeriod {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub reference_start: Date,
    pub reference_end: Date,
    pub payment_date: Date,
    pub fraction: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct SwapPayment<'a> {
    pub calendar: &'a BitsetCalendar,
    pub convention: BusinessDayConvention,
    pub lag_business_days: u32,
}
impl SwapPayment<'_> {
    pub fn pay(self, end: Date) -> Result<Date, DatedCashflowError> {
        let lag = i32::try_from(self.lag_business_days).map_err(|_| DatedCashflowError::Terms)?;
        Ok(self
            .calendar
            .try_advance(end, Period::Days(lag), self.convention, false)?)
    }

    /// Each entry is a payment date and contractual coupon year fraction.
    pub fn fixed_periods(
        self,
        s: &Schedule,
        tenor: Period,
        dc: &DayCounter,
    ) -> Result<Vec<(Date, f64)>, DatedCashflowError> {
        Ok(self
            .fixed_accruals(s, tenor, dc)?
            .into_iter()
            .map(|p| (p.payment_date, p.fraction))
            .collect())
    }

    pub fn fixed_accruals(
        self,
        s: &Schedule,
        tenor: Period,
        dc: &DayCounter,
    ) -> Result<Vec<FixedCouponPeriod>, DatedCashflowError> {
        s.dates()
            .windows(2)
            .zip(s.coupon_reference_periods(tenor)?)
            .map(|(w, (a, b))| {
                let pay = self.pay(w[1])?;
                let tau = dc.year_fraction(w[0], w[1], Some(a), Some(b));
                if pay <= w[0] || !tau.is_finite() || tau <= 0. {
                    return Err(DatedCashflowError::Terms);
                }
                Ok(FixedCouponPeriod {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    reference_start: a,
                    reference_end: b,
                    payment_date: pay,
                    fraction: tau,
                })
            })
            .collect()
    }
}

/// An exogenous discount curve is held constant when differentiating trial
/// projection nodes. A single-curve helper instead uses the live trial twice.
pub struct FrozenDiscount<'a>(pub &'a dyn YieldTermStructure<f64>);
impl<T: Real> YieldTermStructure<T> for FrozenDiscount<'_> {
    fn flat_zero_rate(&self) -> Option<T> {
        self.0.flat_zero_rate().map(T::from_f64)
    }
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> T {
        T::from_f64(self.0.forward_rate(d1, d2, dc))
    }
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> T {
        T::from_f64(self.0.discount_factor(t))
    }
    fn zero_rate(&self, t: f64) -> T {
        T::from_f64(self.0.zero_rate(t))
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        T::from_f64(self.0.instantaneous_forward(t))
    }
    fn integration_knots(&self) -> &[f64] {
        self.0.integration_knots()
    }
}
