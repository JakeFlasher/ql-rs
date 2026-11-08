use crate::legs::ResolvedCouponLeg;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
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

fn build_forward_schedule(
    effective_date: Date,
    termination_date: Date,
    tenor: Period,
    calendar: Arc<BitsetCalendar>,
    bdc: BusinessDayConvention,
) -> ql_time::Schedule {
    ScheduleBuilder::new(effective_date, termination_date, tenor, calendar)
        .convention(bdc)
        .rule(DateGenerationRule::Forward)
        .build()
}

impl VanillaSwapSpec {
    pub fn resolve(self, reference_date: Date) -> ResolvedVanillaSwap {
        let fs = build_forward_schedule(
            self.effective_date,
            self.termination_date,
            self.fixed_tenor,
            self.calendar.clone(),
            self.bdc,
        );
        let fl = build_forward_schedule(
            self.effective_date,
            self.termination_date,
            self.float_tenor,
            self.calendar.clone(),
            self.bdc,
        );
        ResolvedVanillaSwap {
            fixed_leg: leg_from_schedule(
                &fs,
                reference_date,
                self.notional,
                self.fixed_rate_or_coupon,
                self.fixed_dc,
            ),
            floating_leg: leg_from_schedule(&fl, reference_date, self.notional, 0.0, self.float_dc),
            swap_type: self.swap_type,
        }
    }
}
impl ResolvedVanillaSwap {
    pub fn npv<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        forward: &impl YieldTermStructure<T>,
    ) -> T {
        let x = self.fixed_leg.npv_fixed_leg(discount);
        let y = self.floating_leg.npv_floating_leg(discount, forward);
        if matches!(self.swap_type, SwapType::Payer) {
            y - x
        } else {
            x - y
        }
    }
    pub fn annuity<T: Real>(&self, discount: &impl YieldTermStructure<T>) -> T {
        let mut x = T::zero();
        for i in 0..self.fixed_leg.cashflow_len() {
            x += T::from_f64(self.fixed_leg.notionals[i] * self.fixed_leg.year_fractions[i])
                * discount.discount_factor(self.fixed_leg.payment_times[i]);
        }
        x
    }
    pub fn fair_rate<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        forward: &impl YieldTermStructure<T>,
    ) -> T {
        self.floating_leg.npv_floating_leg(discount, forward) / self.annuity(discount)
    }
    pub fn fair_spread<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        forward: &impl YieldTermStructure<T>,
    ) -> T {
        self.fair_rate(discount, forward)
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
        let s1 = build_forward_schedule(
            self.effective_date,
            self.termination_date,
            self.tenor1,
            self.calendar.clone(),
            self.bdc,
        );
        let s2 = build_forward_schedule(
            self.effective_date,
            self.termination_date,
            self.tenor2,
            self.calendar.clone(),
            self.bdc,
        );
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
        let a = self.leg1.npv_floating_leg(discount, fwd1);
        let b = self.leg2.npv_floating_leg(discount, fwd2);
        if matches!(self.swap_type, SwapType::Payer) {
            a - b
        } else {
            b - a
        }
    }
}
