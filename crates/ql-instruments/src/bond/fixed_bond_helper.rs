//! Settlement-price quote for a log-linear discount-curve bootstrap.
use super::{DatedBondPrice, DatedFixedBond, DatedFixedBondError};
use ql_ad::{Real, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, InterestRateError, YieldTermStructure};
use ql_time::{Date, DayCounter};

/// A settled bond quote in price points per 100 outstanding face, not a yield.
/// The curve clock is shared by all helpers on the curve and is independent
/// of the coupon day counter. The pillar is the last payment date.
#[derive(Clone, Debug, PartialEq)]
pub struct FixedBondCurveHelper {
    settlement: Date,
    latest_payment: Date,
    curve_clock: DayCounter,
    payments_per_100: Vec<(Date, f64)>,
    accrued_deduction: f64,
    quote: f64,
}

impl FixedBondCurveHelper {
    pub fn try_new(
        bond: &DatedFixedBond,
        settlement: Date,
        curve_clock: DayCounter,
        quote: DatedBondPrice,
    ) -> Result<Self, DatedFixedBondError> {
        let face = bond.outstanding_face(settlement)?;
        let (quote, accrued_deduction) = match quote {
            DatedBondPrice::Clean(q) => (q, bond.accrued_per_100(settlement)?),
            DatedBondPrice::Dirty(q) => (q, 0.0),
        };
        if !quote.is_finite() {
            return Err(DatedFixedBondError::NonFinite);
        }
        let flows = bond.cashflows();
        let latest_payment = flows
            .last()
            .ok_or(DatedFixedBondError::NotTradable)?
            .payment_date;
        let mut payments_per_100 = Vec::new();
        for flow in bond.entitled_cashflows(settlement)? {
            let amount = ql_math::scaled_math::mul_ratio(flow.amount, 100., face);
            if !amount.is_finite() {
                return Err(DatedFixedBondError::NonFinite);
            }
            payments_per_100.push((flow.payment_date, amount));
        }
        Ok(Self {
            settlement,
            latest_payment,
            curve_clock,
            payments_per_100,
            accrued_deduction,
            quote,
        })
    }

    pub fn latest_payment_date(&self) -> Date {
        self.latest_payment
    }

    pub fn implied_quote<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedFixedBondError> {
        TapeScope::rollback_on_err(|| {
            let map_error = |e| match e {
                DatedCashflowError::Value => {
                    DatedFixedBondError::Rate(InterestRateError::InvalidFactor)
                }
                _ => DatedFixedBondError::InvalidDates,
            };
            let disc = CashflowDiscount::new(curve, &self.curve_clock, self.settlement)
                .map_err(map_error)?;
            let mut dirty = T::zero();
            for &(date, amount) in &self.payments_per_100 {
                dirty += disc.at(date).map_err(map_error)? * amount;
            }
            let value = dirty - self.accrued_deduction;
            value
                .all_lanes_finite()
                .then_some(value)
                .ok_or(DatedFixedBondError::NonFinite)
        })
    }

    pub fn residual<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedFixedBondError> {
        TapeScope::rollback_on_err(|| {
            let r = self.implied_quote(curve)? - self.quote;
            r.all_lanes_finite()
                .then_some(r)
                .ok_or(DatedFixedBondError::NonFinite)
        })
    }
}

crate::dated_swap_helper::impl_single_curve_helper!(
    FixedBondCurveHelper,
    clock: curve_clock,
    pillar: |s| s.latest_payment
);
