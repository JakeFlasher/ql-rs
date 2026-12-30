//! Bond cash for a financed holding. Dates and original face are contractual;
//! indexed/floating amounts are marked only after the holder is determined.
use crate::{DatedFixedBond, DatedFixedBondError};
use ql_ad::Real;
use ql_time::Date;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BondIncomeKind {
    Coupon {
        accrual_end: Date,
        ex_coupon_date: Option<Date>,
    },
    Principal {
        face_repaid: f64,
    },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondIncomeDate {
    pub payment_date: Date,
    pub kind: BondIncomeKind,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondIncomeMark<T: Real = f64> {
    /// Nominal settlement currency, not a price per 100.
    pub amount: T,
    /// Coupon-only annuity times 1bp in nominal currency; zero for principal.
    pub coupon_bps: T,
}

pub trait BondIncomeSource<T: Real> {
    type Error;
    /// Stable source order. The index of a descriptor is its `cash_at` handle.
    fn cash_dates(&self) -> Vec<BondIncomeDate>;
    fn outstanding_face(&self, date: Date) -> Result<f64, Self::Error>;
    /// Signed nominal accrued per 100 outstanding, including ex-coupon effects.
    fn accrued_per_100(&mut self, date: Date) -> Result<T, Self::Error>;
    fn cash_at(&mut self, index: usize) -> Result<BondIncomeMark<T>, Self::Error>;
    /// Cash-only observation. A coupon with zero gearing or fixed rate can
    /// be known even when its hypothetical +1bp mark requires a fixing.
    fn amount_at(&mut self, index: usize) -> Result<T, Self::Error> {
        self.cash_at(index).map(|m| m.amount)
    }
    /// Nominal price points per real price point at delivery; None when not applicable.
    fn nominal_per_real(&mut self, _date: Date) -> Result<Option<T>, Self::Error> {
        Ok(None)
    }
    fn valuation_date(&self) -> Option<Date> {
        None
    }
}

impl<T: Real> BondIncomeSource<T> for &DatedFixedBond {
    type Error = DatedFixedBondError;
    fn cash_dates(&self) -> Vec<BondIncomeDate> {
        self.fixed_coupons()
            .iter()
            .map(|c| BondIncomeDate {
                payment_date: c.payment_date,
                kind: BondIncomeKind::Coupon {
                    accrual_end: c.accrual_end,
                    ex_coupon_date: c.ex_coupon_date,
                },
            })
            .chain(self.principal_payments().iter().map(|p| BondIncomeDate {
                payment_date: p.payment_date,
                kind: BondIncomeKind::Principal {
                    face_repaid: p.face_repaid,
                },
            }))
            .collect()
    }
    fn outstanding_face(&self, date: Date) -> Result<f64, Self::Error> {
        DatedFixedBond::outstanding_face(self, date)
    }
    fn accrued_per_100(&mut self, date: Date) -> Result<T, Self::Error> {
        DatedFixedBond::accrued_per_100(self, date).map(T::from_f64)
    }
    fn amount_at(&mut self, i: usize) -> Result<T, Self::Error> {
        let coupons = self.fixed_coupons();
        let amount = if let Some(c) = coupons.get(i) {
            c.interest(c.accrual_start, c.accrual_end)?
        } else {
            self.principal_payments()
                .get(i - coupons.len())
                .ok_or(DatedFixedBondError::InvalidDates)?
                .amount
        };
        Ok(T::from_f64(amount))
    }
    fn cash_at(&mut self, i: usize) -> Result<BondIncomeMark<T>, Self::Error> {
        let amount = self.amount_at(i)?;
        let bps = if let Some(c) = self.fixed_coupons().get(i) {
            let tau = c.rate.day_counter().year_fraction(
                c.accrual_start,
                c.accrual_end,
                Some(c.reference_start),
                Some(c.reference_end),
            );
            c.notional * 0.0001 * tau
        } else {
            0.
        };
        if !bps.is_finite() || bps < 0. {
            return Err(DatedFixedBondError::InvalidNotional);
        }
        Ok(BondIncomeMark {
            amount,
            coupon_bps: T::from_f64(bps),
        })
    }
}

#[inline]
pub(crate) fn entitled_on_bond(flow: &crate::YieldCashflow<f64>, settlement: Date) -> bool {
    owned_on(
        flow.payment_date,
        flow.coupon.and_then(|c| c.ex_coupon_date),
        settlement,
    )
}
pub(crate) fn owned_on(payment: Date, ex: Option<Date>, date: Date) -> bool {
    payment > date && ex.is_none_or(|ex| ex > date)
}
