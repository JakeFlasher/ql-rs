use crate::legs::ResolvedCouponLeg;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, TimeError,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SwapType {
    Payer,
    Receiver,
}
#[derive(Debug, Clone, PartialEq)]
pub struct VanillaSwapSpec {
    pub effective_date: Date,
    pub termination_date: Date,
    pub notional: f64,
    pub fixed_rate_or_coupon: f64,
    pub fixed_tenor: Period,
    pub float_tenor: Period,
    pub calendar: Arc<BitsetCalendar>,
    pub bdc: BusinessDayConvention,
    pub fixed_dc: DayCounter,
    pub float_dc: DayCounter,
    pub swap_type: SwapType,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedVanillaSwap {
    pub fixed_leg: ResolvedCouponLeg,
    pub floating_leg: ResolvedCouponLeg,
    pub swap_type: SwapType,
}
fn leg_from_schedule(
    s: &ql_time::Schedule,
    ref_date: Date,
    notional: f64,
    rate: f64,
    dc: DayCounter,
) -> ResolvedCouponLeg {
    let mut l = ResolvedCouponLeg::default();
    if s.dates.len() < 2 {
        return l;
    }
    let n = s.dates.len() - 1;
    l.payment_dates = Vec::with_capacity(n);
    l.accrual_start_dates = Vec::with_capacity(n);
    l.accrual_end_dates = Vec::with_capacity(n);
    l.fixing_dates = Vec::with_capacity(n);
    l.year_fractions = Vec::with_capacity(n);
    l.notionals = Vec::with_capacity(n);
    l.rates_or_spreads = Vec::with_capacity(n);
    l.gearings = Vec::with_capacity(n);
    l.payment_times = Vec::with_capacity(n);
    l.accrual_start_times = Vec::with_capacity(n);
    l.accrual_end_times = Vec::with_capacity(n);
    let mut prev_t = dc.year_fraction(ref_date, s.dates[0], None, None);
    for i in 1..s.dates.len() {
        let a = s.dates[i - 1];
        let b = s.dates[i];
        let tau = dc.year_fraction(a, b, Some(a), Some(b));
        let payment_time = dc.year_fraction(ref_date, b, None, None);
        l.payment_dates.push(b);
        l.accrual_start_dates.push(a);
        l.accrual_end_dates.push(b);
        l.fixing_dates.push(a);
        l.year_fractions.push(tau);
        l.notionals.push(notional);
        l.rates_or_spreads.push(rate);
        l.gearings.push(1.0);
        l.payment_times.push(payment_time);
        l.accrual_start_times.push(prev_t);
        l.accrual_end_times.push(payment_time);
        prev_t = payment_time;
    }
    l.day_counter = Some(dc);
    l
}

fn forward_schedule(
    effective_date: Date,
    termination_date: Date,
    tenor: Period,
    calendar: Arc<BitsetCalendar>,
    bdc: BusinessDayConvention,
) -> ScheduleBuilder {
    ScheduleBuilder::new(effective_date, termination_date, tenor, calendar)
        .convention(bdc)
        .rule(DateGenerationRule::Forward)
}

impl VanillaSwapSpec {
    fn schedule(&self, tenor: Period) -> ScheduleBuilder {
        forward_schedule(
            self.effective_date,
            self.termination_date,
            tenor,
            self.calendar.clone(),
            self.bdc,
        )
    }
    /// Resolve index-aware cashflows on the same schedules. Supply the contractual
    /// fixed rate when pricing; historical fixings and both curve clocks are explicit.
    pub fn try_resolve_dated(
        &self,
        index: Arc<ql_curves::RateIndex>,
        coupon_convention: crate::IborCouponConvention,
    ) -> Result<crate::DatedIborSwap, crate::DatedIborError> {
        let payment = crate::SwapPayment {
            calendar: &self.calendar,
            convention: self.bdc,
            lag_business_days: 0,
        };
        crate::DatedIborSwap::from_schedules(
            &self.schedule(self.fixed_tenor).try_build()?,
            &self.schedule(self.float_tenor).try_build()?,
            crate::DatedIborSwapTerms {
                side: self.swap_type,
                notional: self.notional,
                index,
                fixed_tenor: self.fixed_tenor,
                float_tenor: self.float_tenor,
                fixed_clock: self.fixed_dc.clone(),
                float_clock: self.float_dc.clone(),
                fixed_payment: payment,
                float_payment: payment,
                coupon_convention,
            },
        )
    }
    /// Legacy projection-only valuation: precomputed times assume the pricing
    /// curves share this reference date. Use `try_resolve_dated` for seasoned trades.
    pub fn resolve(self, reference_date: Date) -> ResolvedVanillaSwap {
        self.try_resolve(reference_date).expect("valid schedule")
    }

    /// Resolve a projection-only swap, returning any schedule construction error.
    pub fn try_resolve(self, reference_date: Date) -> Result<ResolvedVanillaSwap, TimeError> {
        let fs = self.schedule(self.fixed_tenor).try_build()?;
        let fl = (self.float_tenor != self.fixed_tenor)
            .then(|| self.schedule(self.float_tenor).try_build())
            .transpose()?;
        Ok(ResolvedVanillaSwap {
            fixed_leg: leg_from_schedule(
                &fs,
                reference_date,
                self.notional,
                self.fixed_rate_or_coupon,
                self.fixed_dc,
            ),
            floating_leg: leg_from_schedule(
                fl.as_ref().unwrap_or(&fs),
                reference_date,
                self.notional,
                0.0,
                self.float_dc,
            ),
            swap_type: self.swap_type,
        })
    }
}
impl ResolvedVanillaSwap {
    pub fn npv<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        forward: &impl YieldTermStructure<T>,
    ) -> T {
        let cutoff = Some(discount.reference_date());
        let x = self.fixed_leg.fixed_pv(discount, cutoff);
        let y = self
            .floating_leg
            .floating_pv(discount, forward, cutoff, true);
        if matches!(self.swap_type, SwapType::Payer) {
            y - x
        } else {
            x - y
        }
    }
    pub fn annuity<T: Real>(&self, discount: &impl YieldTermStructure<T>) -> T {
        Self::leg_annuity(&self.fixed_leg, discount)
    }
    fn leg_annuity<T: Real>(leg: &ResolvedCouponLeg, discount: &impl YieldTermStructure<T>) -> T {
        leg.entitled_rows(Some(discount.reference_date()))
            .fold(T::zero(), |pv, i| {
                pv + T::from_f64(leg.notionals[i] * leg.year_fractions[i])
                    * discount.discount_factor(leg.payment_times[i])
            })
    }
    pub fn fair_rate<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        forward: &impl YieldTermStructure<T>,
    ) -> T {
        self.floating_leg
            .floating_pv(discount, forward, Some(discount.reference_date()), true)
            / self.annuity(discount)
    }
    /// Uniform floating spread replacing the existing coupon spreads; the fixed leg is held unchanged.
    pub fn fair_spread<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        forward: &impl YieldTermStructure<T>,
    ) -> T {
        let cutoff = Some(discount.reference_date());
        let fixed = self.fixed_leg.fixed_pv(discount, cutoff);
        let unspread = self
            .floating_leg
            .floating_pv(discount, forward, cutoff, false);
        (fixed - unspread) / Self::leg_annuity(&self.floating_leg, discount)
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct OisSwapSpec {
    pub effective_date: Date,
    pub termination_date: Date,
    pub notional: f64,
    pub fixed_rate_or_coupon: f64,
    pub tenor: Period,
    pub calendar: Arc<BitsetCalendar>,
    pub bdc: BusinessDayConvention,
    pub fixed_dc: DayCounter,
    pub float_dc: DayCounter,
    pub swap_type: SwapType,
}
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedOisSwap {
    pub inner: ResolvedVanillaSwap,
}
impl OisSwapSpec {
    pub fn resolve(self, reference_date: Date) -> ResolvedOisSwap {
        let v = VanillaSwapSpec {
            effective_date: self.effective_date,
            termination_date: self.termination_date,
            notional: self.notional,
            fixed_rate_or_coupon: self.fixed_rate_or_coupon,
            fixed_tenor: self.tenor,
            float_tenor: self.tenor,
            calendar: self.calendar.clone(),
            bdc: self.bdc,
            fixed_dc: self.fixed_dc,
            float_dc: self.float_dc,
            swap_type: self.swap_type,
        };
        ResolvedOisSwap {
            inner: v.resolve(reference_date),
        }
    }
}
impl ResolvedOisSwap {
    pub fn npv<T: Real>(&self, curve: &impl YieldTermStructure<T>) -> T {
        self.inner.npv(curve, curve)
    }
    pub fn fair_rate<T: Real>(&self, curve: &impl YieldTermStructure<T>) -> T {
        self.inner.fair_rate(curve, curve)
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct BasisSwapSpec {
    pub effective_date: Date,
    pub termination_date: Date,
    pub notional: f64,
    pub tenor1: Period,
    pub tenor2: Period,
    pub spread: f64,
    pub calendar: Arc<BitsetCalendar>,
    pub bdc: BusinessDayConvention,
    pub day_counter: DayCounter,
    pub swap_type: SwapType,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedBasisSwap {
    pub leg1: ResolvedCouponLeg,
    pub leg2: ResolvedCouponLeg,
    pub swap_type: SwapType,
}
impl BasisSwapSpec {
    pub fn resolve(&self, reference_date: Date) -> ResolvedBasisSwap {
        let s1 = forward_schedule(
            self.effective_date,
            self.termination_date,
            self.tenor1,
            self.calendar.clone(),
            self.bdc,
        )
        .build();
        let s2 = forward_schedule(
            self.effective_date,
            self.termination_date,
            self.tenor2,
            self.calendar.clone(),
            self.bdc,
        )
        .build();
        ResolvedBasisSwap {
            leg1: leg_from_schedule(
                &s1,
                reference_date,
                self.notional,
                self.spread,
                self.day_counter.clone(),
            ),
            leg2: leg_from_schedule(
                &s2,
                reference_date,
                self.notional,
                0.0,
                self.day_counter.clone(),
            ),
            swap_type: self.swap_type,
        }
    }
}
impl ResolvedBasisSwap {
    pub fn npv<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        fwd1: &impl YieldTermStructure<T>,
        fwd2: &impl YieldTermStructure<T>,
    ) -> T {
        let cutoff = Some(discount.reference_date());
        let a = self.leg1.floating_pv(discount, fwd1, cutoff, true);
        let b = self.leg2.floating_pv(discount, fwd2, cutoff, true);
        if matches!(self.swap_type, SwapType::Payer) {
            a - b
        } else {
            b - a
        }
    }
}
