//! Settlement-price quote for a log-linear discount-curve bootstrap.
use super::{DatedBondPrice, DatedFixedBond, DatedFixedBondError};
use ql_ad::{Dual, Real};
use ql_curves::{DiscountCurve, InterestRateError, SingleCurveHelper, YieldTermStructure};
use ql_time::{Date, DayCounter};
use std::any::Any;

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
        for flow in &flows[flows.partition_point(|cf| cf.payment_date <= settlement)..] {
            if flow
                .coupon
                .and_then(|c| c.ex_coupon_date)
                .is_some_and(|ex| settlement >= ex)
            {
                continue;
            }
            let amount = (flow.amount / face) * 100.0;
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
        let reference = curve.reference_date();
        if reference > self.settlement {
            return Err(DatedFixedBondError::InvalidDates);
        }
        let df = |date| {
            let t = self.curve_clock.year_fraction(reference, date, None, None);
            if !t.is_finite() || t < 0.0 {
                return Err(DatedFixedBondError::InvalidDates);
            }
            let d = curve.discount_factor(t);
            if !d.all_lanes_finite() || d.val() <= 0.0 {
                return Err(InterestRateError::InvalidFactor.into());
            }
            Ok(d)
        };
        let settlement_df = df(self.settlement)?;
        let mut dirty = T::zero();
        for &(date, amount) in &self.payments_per_100 {
            dirty += (df(date)? / settlement_df) * amount;
        }
        let value = dirty - self.accrued_deduction;
        value
            .all_lanes_finite()
            .then_some(value)
            .ok_or(DatedFixedBondError::NonFinite)
    }

    pub fn residual<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedFixedBondError> {
        let r = self.implied_quote(curve)? - self.quote;
        r.all_lanes_finite()
            .then_some(r)
            .ok_or(DatedFixedBondError::NonFinite)
    }
}

impl SingleCurveHelper for FixedBondCurveHelper {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.curve_clock
            .year_fraction(reference_date, self.latest_payment, None, None)
    }
    fn quote_value(&self) -> f64 {
        self.quote
    }
    fn residual_curve(&self, curve: &DiscountCurve<f64>) -> f64 {
        self.residual(curve).unwrap_or(f64::NAN)
    }
    fn residual_curve_dual(&self, curve: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(curve)
            .unwrap_or_else(|_| Dual::from_value(f64::NAN))
    }
}
