//! Swaps on dated term IBOR fixings. Projection, discount, and accrual clocks are independent.
use crate::dated_swap_helper::{discounted_accrual, net_coupon_cash};
use crate::{
    IborCoupon, IborCouponConvention, IborCouponError, IborTiming, IndexMarket, SwapPayment,
    SwapType, SwapValuationDates,
};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, DatedCashflowError};
use ql_curves::{RateIndex, YieldTermStructure};
use ql_time::{Date, DayCounter, Period, Schedule, TimeError};
use std::sync::Arc;
use thiserror::Error;

pub struct DatedIborSwapTerms<'a> {
    pub side: SwapType,
    pub notional: f64,
    pub index: Arc<RateIndex>,
    pub fixed_tenor: Period,
    pub float_tenor: Period,
    pub fixed_clock: DayCounter,
    pub float_clock: DayCounter,
    pub fixed_payment: SwapPayment<'a>,
    pub float_payment: SwapPayment<'a>,
    pub coupon_convention: IborCouponConvention,
}

#[derive(Debug, Error, PartialEq)]
pub enum DatedIborError {
    #[error("invalid swap dates, rate or notional")]
    InvalidTerms,
    #[error("unrepresentable swap value or discount factor")]
    InvalidValue,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
}

impl From<DatedCashflowError> for DatedIborError {
    fn from(error: DatedCashflowError) -> Self {
        match error {
            DatedCashflowError::Terms => Self::InvalidTerms,
            DatedCashflowError::Value => Self::InvalidValue,
            DatedCashflowError::Calendar(e) => Self::Calendar(e),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedIborSwap {
    side: SwapType,
    notional: f64,
    fixed_clock: DayCounter,
    fixed_tenor: Period,
    fixed: Vec<ql_curves::FixedCouponPeriod>,
    floating: Vec<IborCoupon>,
    latest: Date,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedIborValue<T: Real = f64> {
    pub npv: T,
    pub fixed_leg_npv: T,
    pub floating_leg_npv: T,
    /// Unsigned discounted accrual amounts per unit annual rate.
    pub fixed_annuity: T,
    pub floating_annuity: T,
    pub fair_fixed_rate: Option<T>,
    pub fair_spread: Option<T>,
}

/// Resolve one term-IBOR leg, preserving the floating schedule's reference
/// periods for stub coupons. A single date defines a principal-only leg.
pub fn resolve_ibor_leg(
    schedule: &Schedule,
    tenor: Period,
    accrual_clock: &DayCounter,
    payment: SwapPayment<'_>,
    index: Arc<RateIndex>,
    convention: IborCouponConvention,
) -> Result<Vec<IborCoupon>, DatedIborError> {
    if schedule.len() == 1 && schedule.is_regular().is_empty() {
        return Ok(Vec::new());
    }
    let refs = schedule.floating_coupon_reference_periods(tenor, schedule.convention)?;
    schedule
        .dates()
        .windows(2)
        .zip(refs)
        .map(|(w, reference)| {
            Ok(IborCoupon::resolve(
                index.clone(),
                w[0],
                w[1],
                payment.pay(w[1])?,
                accrual_clock.clone(),
                Some(reference),
                convention,
            )?)
        })
        .collect()
}

// A passive zero gearing pays only the spread. A seeded zero needs
// the adjusted index for its gearing sensitivity.
pub(crate) fn ibor_leg_value<T: Real, F: YieldTermStructure<T> + ?Sized>(
    coupons: &[IborCoupon],
    market: &IndexMarket<'_, F>,
    dates: SwapValuationDates,
    gearing: T,
    pv01: impl Fn(&IborCoupon) -> Result<T, DatedCashflowError>,
    mut timing: impl FnMut(&IborCoupon) -> Option<IborTiming<T>>,
) -> Result<(T, T), DatedIborError> {
    let project = gearing.val() != 0. || gearing.has_nonzero_derivative_lanes();
    let mut base = T::zero();
    let mut annuity = T::zero();
    for c in coupons {
        if dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
            let amount = pv01(c)?;
            if project {
                let (_, adjusted) = c.fixings(market, || timing(c))?;
                base += (gearing * adjusted) * amount;
            }
            annuity += amount;
        }
    }
    Ok((base, annuity))
}

impl DatedIborSwap {
    pub fn from_schedules(
        fixed: &Schedule,
        float: &Schedule,
        terms: DatedIborSwapTerms<'_>,
    ) -> Result<Self, DatedIborError> {
        if !terms.notional.is_finite() || terms.notional <= 0. {
            return Err(DatedIborError::InvalidTerms);
        }
        let fix =
            terms
                .fixed_payment
                .fixed_accruals(fixed, terms.fixed_tenor, &terms.fixed_clock)?;
        let floating = resolve_ibor_leg(
            float,
            terms.float_tenor,
            &terms.float_clock,
            terms.float_payment,
            terms.index,
            terms.coupon_convention,
        )?;
        if floating.is_empty() {
            return Err(TimeError::InvalidSchedule("invalid accrual schedule").into());
        }
        let mut latest = fixed
            .dates()
            .last()
            .zip(float.dates().last())
            .map(|(&x, &y)| x.max(y))
            .ok_or(DatedIborError::InvalidTerms)?;
        for p in &fix {
            latest = latest.max(p.payment_date);
        }
        for c in &floating {
            latest = latest.max(c.payment_date()).max(c.fixing_end_date());
        }
        Ok(Self {
            side: terms.side,
            notional: terms.notional,
            fixed_clock: terms.fixed_clock,
            fixed_tenor: terms.fixed_tenor,
            fixed: fix,
            floating,
            latest,
        })
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }
    pub fn fixed_clock(&self) -> &DayCounter {
        &self.fixed_clock
    }
    pub fn fixed_tenor(&self) -> Period {
        self.fixed_tenor
    }
    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn fixed_leg(&self) -> &[ql_curves::FixedCouponPeriod] {
        &self.fixed
    }
    /// Unit *annual rate* coupons, including contractual notional and stub references.
    pub fn fixed_unit_leg(&self) -> impl ExactSizeIterator<Item = crate::YieldCashflow> + '_ {
        self.fixed.iter().map(|p| crate::YieldCashflow {
            payment_date: p.payment_date,
            amount: p.fraction * self.notional,
            coupon: Some(crate::YieldCouponDates {
                accrual_start: p.accrual_start,
                reference_start: p.reference_start,
                reference_end: p.reference_end,
                ex_coupon_date: None,
            }),
        })
    }
    pub fn floating_leg(&self) -> &[IborCoupon] {
        &self.floating
    }
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        gearing: T,
        spread: T,
    ) -> Result<DatedIborValue<T>, DatedIborError> {
        self.price_with_timing(
            market,
            discount,
            discount_clock,
            dates,
            fixed_rate,
            gearing,
            spread,
            |_| None,
        )
    }
    /// Timing variances are supplied in coupon fixing units; settled cashflows
    /// do not request either market inputs or historical observations.
    #[allow(clippy::too_many_arguments)]
    pub fn price_with_timing<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        gearing: T,
        spread: T,
        timing: impl FnMut(&IborCoupon) -> Option<IborTiming<T>>,
    ) -> Result<DatedIborValue<T>, DatedIborError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(market.as_of, discount.reference_date())
                || ![fixed_rate, gearing, spread]
                    .iter()
                    .all(|v| v.all_lanes_finite())
            {
                return Err(DatedIborError::InvalidTerms);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let fixed_annuity = disc.fixed_annuity_on(
                self.fixed.iter().map(|p| (p.payment_date, p.fraction)),
                self.notional,
                dates,
            )?;
            let (float_base, floating_annuity) = ibor_leg_value(
                &self.floating,
                market,
                dates,
                gearing,
                |c| {
                    Ok(discounted_accrual(
                        disc.at(c.payment_date())?,
                        c.accrual_fraction(),
                        self.notional,
                    ))
                },
                timing,
            )?;
            let fixed_cash = fixed_annuity * fixed_rate;
            let float_cash = float_base + floating_annuity * spread;
            let sign = if self.side == SwapType::Payer {
                1.
            } else {
                -1.
            };
            let npv = net_coupon_cash(
                (float_base, spread, floating_annuity),
                (T::zero(), fixed_rate, fixed_annuity),
            ) * sign;
            let fair_fixed_rate = (fixed_annuity.val() > 0.).then(|| float_cash / fixed_annuity);
            let fair_spread =
                (floating_annuity.val() > 0.).then(|| (fixed_cash - float_base) / floating_annuity);
            if ![npv, float_cash, fixed_cash, fixed_annuity, floating_annuity]
                .iter()
                .all(|v| v.all_lanes_finite())
                || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
                || fair_spread.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(DatedIborError::InvalidValue);
            }
            Ok(DatedIborValue {
                npv,
                fixed_leg_npv: fixed_cash * (-sign),
                floating_leg_npv: float_cash * sign,
                fixed_annuity,
                floating_annuity,
                fair_fixed_rate,
                fair_spread,
            })
        })
    }
}

crate::dated_swap_helper::dated_swap_rate_helper!(
    DatedIborSwapRateHelper,
    DatedIborSwap,
    DatedIborError
);
