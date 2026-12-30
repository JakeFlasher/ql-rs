use ql_ad::Real;
use ql_curves::{Compounding, InterestRate, InterestRateError};
use ql_time::{Date, DayCounter};

/// Coupon dates used by the yield day counter; the reference period can differ
/// from the accrual period on a stub.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YieldCouponDates {
    pub accrual_start: Date,
    pub reference_start: Date,
    pub reference_end: Date,
    pub ex_coupon_date: Option<Date>,
}

/// A resolved, signed cash amount. Use `coupon: None` for principal or a simple payment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YieldCashflow<T = f64> {
    pub payment_date: Date,
    pub amount: T,
    pub coupon: Option<YieldCouponDates>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum YieldCashflowError {
    #[error("invalid payment order or coupon dates")]
    InvalidDates,
    #[error("nonfinite cashflow amount or present value")]
    NonFinite,
    #[error(transparent)]
    Rate(#[from] InterestRateError),
}

impl<T: Real> YieldCashflow<T> {
    pub(crate) fn validate(&self, prior: Option<Date>) -> Result<(), YieldCashflowError> {
        let pay = self.payment_date;
        if prior.is_some_and(|d| d > pay)
            || self.coupon.is_some_and(|c| {
                c.reference_start >= c.reference_end
                    || c.accrual_start > pay
                    || c.ex_coupon_date.is_some_and(|d| d > pay)
            })
        {
            return Err(YieldCashflowError::InvalidDates);
        }
        if !self.amount.all_lanes_finite() {
            return Err(YieldCashflowError::NonFinite);
        }
        Ok(())
    }
}

/// Yield timing for an ordered, validated cashflow leg.
impl<T> YieldCashflow<T> {
    /// Whether settlement is on or after the coupon's ex-date. Payment-date
    /// entitlement is checked separately.
    pub fn is_ex_coupon(&self, settlement: Date) -> bool {
        self.coupon
            .and_then(|c| c.ex_coupon_date)
            .is_some_and(|d| d <= settlement)
    }

    /// Discount time since the preceding remaining payment, or the NPV
    /// date `origin` for the first step. Tied payments share a discount factor.
    pub fn step_time(&self, dc: &DayCounter, last: Date, origin: Date) -> f64 {
        if last == self.payment_date {
            return 0.;
        }
        if let Some(c) = self.coupon {
            let fraction = |from, to| {
                dc.year_fraction(from, to, Some(c.reference_start), Some(c.reference_end))
            };
            if last != c.accrual_start {
                // For non-additive counters the remaining coupon time is the
                // whole coupon period less the portion elapsed, not yearFraction(last,pay).
                return fraction(c.accrual_start, self.payment_date)
                    - fraction(c.accrual_start, last);
            }
            return fraction(last, self.payment_date);
        }
        let reference = if last == origin {
            self.payment_date.add_months(-12, false)
        } else {
            last
        };
        dc.year_fraction(
            last,
            self.payment_date,
            Some(reference),
            Some(self.payment_date),
        )
    }
}

/// Tied payments have no discount step. An ex-coupon payment has no amount,
/// but still advances the interval and the hybrid compounding convention.
pub(crate) fn for_each_yield_step<T: Real>(
    flows: &[YieldCashflow<T>],
    yield_rate: &InterestRate<T>,
    settlement: Date,
    npv_date: Date,
    include_settlement_flows: bool,
    mut visit: impl FnMut(Option<(&InterestRate<T>, f64)>, Option<T>) -> Result<(), InterestRateError>,
) -> Result<(), YieldCashflowError> {
    let Some(final_flow) = flows.last() else {
        return Ok(());
    };
    use Compounding::{CompoundedThenSimple, SimpleThenCompounded};
    let comp = yield_rate.compounding();
    let dc = yield_rate.day_counter();
    let hybrids = match comp {
        SimpleThenCompounded(f) | CompoundedThenSimple(f) => Some((
            InterestRate::try_new(yield_rate.rate(), dc.clone(), Compounding::Simple)?,
            InterestRate::try_new(yield_rate.rate(), dc.clone(), Compounding::Compounded(f)),
        )),
        _ => None,
    };
    let mut prior_flow = None;
    let mut last = npv_date;
    let mut first = true;
    for flow in flows {
        let pay = flow.payment_date;
        flow.validate(prior_flow)?;
        prior_flow = Some(pay);
        if pay < settlement || (pay == settlement && !include_settlement_flows) {
            continue;
        }
        if pay < last {
            return Err(YieldCashflowError::InvalidDates);
        }
        let step = if pay == last {
            None
        } else {
            let rate = if let Some((simple, periodic)) = &hybrids {
                if (matches!(comp, SimpleThenCompounded(_)) && first)
                    || (matches!(comp, CompoundedThenSimple(_)) && pay == final_flow.payment_date)
                {
                    simple
                } else {
                    periodic.as_ref().map_err(|e| *e)?
                }
            } else {
                yield_rate
            };
            Some((rate, flow.step_time(dc, last, npv_date)))
        };
        visit(
            step,
            (!flow.is_ex_coupon(settlement)).then_some(flow.amount),
        )?;
        first = false;
        last = pay;
    }
    Ok(())
}

/// NPV on `npv_date`, using successive payment intervals for discounting. Settlement
/// controls entitlement, independently of the NPV date. Payments must be ordered;
/// ties retain caller order. An ex-coupon amount is zero but still ends its interval.
/// For hybrid yields the simple exception applies to the first remaining flow or
/// the final payment date, respectively, not to intervals of a particular length.
pub fn try_cashflows_npv_at_yield<T: Real>(
    flows: &[YieldCashflow<T>],
    yield_rate: &InterestRate<T>,
    settlement: Date,
    npv_date: Date,
    include_settlement_flows: bool,
) -> Result<T, YieldCashflowError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let mut discount = T::one();
        let mut total = T::zero();
        for_each_yield_step(
            flows,
            yield_rate,
            settlement,
            npv_date,
            include_settlement_flows,
            |step, amount| {
                if let Some((rate, dt)) = step {
                    discount *= rate.discount_factor(T::from_f64(dt))?;
                    if !discount.all_lanes_finite() || discount.val() <= 0.0 {
                        return Err(InterestRateError::InvalidFactor);
                    }
                }
                if let Some(amount) = amount {
                    total += amount * discount;
                }
                Ok(())
            },
        )?;
        if total.all_lanes_finite() {
            Ok(total)
        } else {
            Err(YieldCashflowError::NonFinite)
        }
    })
}
