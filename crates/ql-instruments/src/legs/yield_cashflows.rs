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

pub(crate) fn step_time<T>(
    flow: &YieldCashflow<T>,
    dc: &DayCounter,
    last: Date,
    origin: Date,
) -> f64 {
    if let Some(c) = flow.coupon {
        let fraction =
            |from, to| dc.year_fraction(from, to, Some(c.reference_start), Some(c.reference_end));
        if last != c.accrual_start {
            // For non-additive counters the remaining coupon time is the
            // whole coupon period less the portion elapsed, not yearFraction(last,pay).
            return fraction(c.accrual_start, flow.payment_date) - fraction(c.accrual_start, last);
        }
        return fraction(last, flow.payment_date);
    }
    let reference = if last == origin {
        flow.payment_date.add_months(-12, false)
    } else {
        last
    };
    dc.year_fraction(
        last,
        flow.payment_date,
        Some(reference),
        Some(flow.payment_date),
    )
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
        let Some(final_flow) = flows.last() else {
            return Ok(T::zero());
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
        let mut discount = T::one();
        let mut total = T::zero();
        for flow in flows {
            let pay = flow.payment_date;
            if prior_flow.is_some_and(|d| d > pay)
                || flow.coupon.is_some_and(|c| {
                    c.reference_start >= c.reference_end
                        || c.accrual_start > pay
                        || c.ex_coupon_date.is_some_and(|d| d > pay)
                })
            {
                return Err(YieldCashflowError::InvalidDates);
            }
            if !flow.amount.all_lanes_finite() {
                return Err(YieldCashflowError::NonFinite);
            }
            prior_flow = Some(pay);
            if pay < settlement || (pay == settlement && !include_settlement_flows) {
                continue;
            }
            if pay < last {
                return Err(YieldCashflowError::InvalidDates);
            }
            if pay != last {
                let rate = if let Some((simple, periodic)) = &hybrids {
                    if (matches!(comp, SimpleThenCompounded(_)) && first)
                        || (matches!(comp, CompoundedThenSimple(_))
                            && pay == final_flow.payment_date)
                    {
                        simple
                    } else {
                        periodic.as_ref().map_err(|e| *e)?
                    }
                } else {
                    yield_rate
                };
                discount *=
                    rate.discount_factor(T::from_f64(step_time(flow, dc, last, npv_date)))?;
                if !discount.all_lanes_finite() || discount.val() <= 0.0 {
                    return Err(InterestRateError::InvalidFactor.into());
                }
            }
            if flow
                .coupon
                .and_then(|c| c.ex_coupon_date)
                .is_none_or(|d| d > settlement)
            {
                total += flow.amount * discount;
            }
            first = false;
            last = pay;
        }
        if total.all_lanes_finite() {
            Ok(total)
        } else {
            Err(YieldCashflowError::NonFinite)
        }
    })
}
