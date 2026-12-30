use super::{DatedFloatingBondError, DatedFloatingRateBond, FloatingBondCouponKind};
use crate::{
    BondIncomeDate, BondIncomeKind, BondIncomeMark, BondIncomeSource, IndexMarket,
    OvernightCouponError,
};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_time::Date;

struct FloatingIncome<'a, 'b, F: ?Sized> {
    bond: &'a DatedFloatingRateBond,
    market: &'a IndexMarket<'b, F>,
}

impl DatedFloatingRateBond {
    /// Project this bond against its own index market. An asset swap's
    /// financing leg can have a completely different index, clock and curve.
    pub fn income_source<'a, 'b: 'a, T: Real + 'a, F: YieldTermStructure<T> + ?Sized + 'a>(
        &'a self,
        market: &'a IndexMarket<'b, F>,
    ) -> impl BondIncomeSource<T, Error = DatedFloatingBondError> + 'a {
        FloatingIncome { bond: self, market }
    }
}
impl<T: Real, F: YieldTermStructure<T> + ?Sized> BondIncomeSource<T> for FloatingIncome<'_, '_, F> {
    type Error = DatedFloatingBondError;
    fn cash_dates(&self) -> Vec<BondIncomeDate> {
        self.bond
            .coupons()
            .iter()
            .map(|c| BondIncomeDate {
                payment_date: c.payment_date(),
                kind: BondIncomeKind::Coupon {
                    accrual_end: c.accrual_end(),
                    ex_coupon_date: c.ex_coupon_date(),
                },
            })
            .chain(
                self.bond
                    .principal_payments()
                    .iter()
                    .map(|p| BondIncomeDate {
                        payment_date: p.payment_date,
                        kind: BondIncomeKind::Principal {
                            face_repaid: p.face_repaid,
                        },
                    }),
            )
            .collect()
    }
    fn outstanding_face(&self, date: Date) -> Result<f64, Self::Error> {
        self.bond.outstanding_face(date)
    }
    fn accrued_per_100(&mut self, date: Date) -> Result<T, Self::Error> {
        self.bond.accrued_per_100(date, self.market)
    }
    fn amount_at(&mut self, i: usize) -> Result<T, Self::Error> {
        if let Some(c) = self.bond.coupons().get(i) {
            c.amount(self.market)
        } else {
            self.bond
                .principal_payments()
                .get(i - self.bond.coupons().len())
                .map(|p| T::from_f64(p.amount))
                .ok_or(DatedFloatingBondError::InvalidDates)
        }
    }
    fn cash_at(&mut self, i: usize) -> Result<BondIncomeMark<T>, Self::Error> {
        let Some(c) = self.bond.coupons().get(i) else {
            let p = self
                .bond
                .principal_payments()
                .get(i - self.bond.coupons().len())
                .ok_or(DatedFloatingBondError::InvalidDates)?;
            return Ok(BondIncomeMark {
                amount: T::from_f64(p.amount),
                coupon_bps: T::zero(),
            });
        };
        ql_ad::TapeScope::rollback_on_err(|| {
            let (amount, coupon_bps) = match &c.coupon {
                FloatingBondCouponKind::Overnight(o) if o.convention().daily_spread => {
                    if !c.notional.is_finite()
                        || c.notional < 0.0
                        || !c.gearing.is_finite()
                        || !c.spread.is_finite()
                    {
                        return Err(OvernightCouponError::InvalidValue.into());
                    }
                    if c.gearing == 0. {
                        (c.amount(self.market)?, T::zero())
                    } else {
                        let acc = o.daily_spread_accrual(self.market)?;
                        let spread = T::from_f64(c.spread);
                        (
                            (acc.cash_jet(spread)?.0 * c.gearing) * c.notional,
                            (acc.cash_change(spread, 0.0001)? * c.gearing) * c.notional,
                        )
                    }
                }
                _ => (
                    c.amount(self.market)?,
                    T::from_f64(c.coupon.accrual_fraction() * (c.notional * 0.0001)),
                ),
            };
            if !amount.all_lanes_finite() || !coupon_bps.all_lanes_finite() {
                return Err(DatedFloatingBondError::NonFinite);
            }
            Ok(BondIncomeMark { amount, coupon_bps })
        })
    }
    fn valuation_date(&self) -> Option<Date> {
        Some(self.market.as_of)
    }
}
