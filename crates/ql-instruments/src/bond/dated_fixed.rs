//! Settlement-aware fixed coupon and redemption prices. Prices are per 100
//! outstanding face; the discounted cash amount is in currency units.

use crate::cashflow_analytics::{solve_cashflow_rate, try_lift_cashflow_rate};
use crate::overnight_coupon::scaled_cash;
use crate::{YieldCashflow, YieldCashflowError, YieldCouponDates, try_cashflows_npv_at_yield};
use ql_ad::{Dual2, Real};
use ql_curves::{Compounding, InterestRate, InterestRateError};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq)]
pub struct DatedFixedCoupon {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub reference_start: Date,
    pub reference_end: Date,
    pub payment_date: Date,
    pub ex_coupon_date: Option<Date>,
    pub notional: f64,
    pub rate: InterestRate<f64>,
}

impl DatedFixedCoupon {
    pub(crate) fn interest(&self, from: Date, to: Date) -> Result<f64, DatedFixedBondError> {
        if from == to {
            return Ok(0.0);
        }
        let t = self.rate.day_counter().year_fraction(
            from,
            to,
            Some(self.reference_start),
            Some(self.reference_end),
        );
        // The equivalent simple rate retains small coupon interest that would
        // be lost on subtracting one from a rounded compound factor.
        let simple = self.rate.equivalent_rate(Compounding::Simple, t)?.rate();
        finite(scaled_cash(simple, t, self.notional))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedPrincipal {
    pub payment_date: Date,
    pub face_repaid: f64,
    pub amount: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DatedBondPrice<T = f64> {
    Clean(T),
    Dirty(T),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedBondValuation {
    pub currency_npv: f64,
    pub accrued_per_100: f64,
    pub dirty_per_100: f64,
    pub clean_per_100: f64,
    /// Minus the first yield derivative of the dirty price divided by dirty price.
    pub modified_duration: f64,
    /// Second yield derivative of the dirty price divided by dirty price.
    pub convexity: f64,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum DatedFixedBondError {
    #[error("invalid coupon or redemption dates")]
    InvalidDates,
    #[error("invalid coupon notional or principal payment")]
    InvalidNotional,
    #[error("bond is not tradable at settlement")]
    NotTradable,
    #[error("non-finite price, sensitivity or cash amount")]
    NonFinite,
    #[error("yield inversion requires a positive dirty price and non-negative entitled payments")]
    InvalidYieldTarget,
    #[error("no finite unique yield or requested price accuracy not attained")]
    NoYield,
    #[error("risk cannot be normalized by a zero price")]
    ZeroPrice,
    #[error(transparent)]
    Rate(#[from] InterestRateError),
    #[error(transparent)]
    Cashflow(#[from] YieldCashflowError),
}

fn finite(v: f64) -> Result<f64, DatedFixedBondError> {
    v.is_finite()
        .then_some(v)
        .ok_or(DatedFixedBondError::NonFinite)
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedFixedBond {
    issue_date: Date,
    coupons: Vec<DatedFixedCoupon>,
    principal: Vec<DatedPrincipal>,
    flows: Vec<YieldCashflow>,
}

impl DatedFixedBond {
    /// Coupons precede principal on shared payment dates. Coupon reference and
    /// ex dates are explicit; yield conventions do not alter coupon amounts.
    pub fn try_new(
        issue_date: Date,
        coupons: Vec<DatedFixedCoupon>,
        principal: Vec<DatedPrincipal>,
    ) -> Result<Self, DatedFixedBondError> {
        let end = principal
            .last()
            .ok_or(DatedFixedBondError::InvalidNotional)?
            .payment_date;
        if principal
            .windows(2)
            .any(|p| p[0].payment_date > p[1].payment_date)
            || coupons
                .windows(2)
                .any(|p| p[0].payment_date > p[1].payment_date)
        {
            return Err(DatedFixedBondError::InvalidDates);
        }
        let mut flows = Vec::with_capacity(coupons.len() + principal.len());
        for c in &coupons {
            if c.accrual_start >= c.accrual_end
                || c.accrual_start > c.payment_date
                || c.payment_date <= issue_date
                || c.payment_date > end
                || c.reference_start >= c.reference_end
                || c.ex_coupon_date.is_some_and(|d| d > c.payment_date)
            {
                return Err(DatedFixedBondError::InvalidDates);
            }
            if !c.notional.is_finite() || c.notional <= 0.0 {
                return Err(DatedFixedBondError::InvalidNotional);
            }
            flows.push(YieldCashflow {
                payment_date: c.payment_date,
                amount: c.interest(c.accrual_start, c.accrual_end)?,
                coupon: Some(YieldCouponDates {
                    accrual_start: c.accrual_start,
                    reference_start: c.reference_start,
                    reference_end: c.reference_end,
                    ex_coupon_date: c.ex_coupon_date,
                }),
            });
        }
        for p in &principal {
            if p.payment_date <= issue_date {
                return Err(DatedFixedBondError::InvalidDates);
            }
            if !p.face_repaid.is_finite()
                || p.face_repaid <= 0.0
                || !p.amount.is_finite()
                || p.amount < 0.0
            {
                return Err(DatedFixedBondError::InvalidNotional);
            }
            flows.push(YieldCashflow {
                payment_date: p.payment_date,
                amount: p.amount,
                coupon: None,
            });
        }
        finite(principal.iter().map(|p| p.face_repaid).sum())?;
        flows.sort_by_key(|f| f.payment_date);
        Ok(Self {
            issue_date,
            coupons,
            principal,
            flows,
        })
    }

    pub fn issue_date(&self) -> Date {
        self.issue_date
    }
    pub fn fixed_coupons(&self) -> &[DatedFixedCoupon] {
        &self.coupons
    }
    pub fn principal_payments(&self) -> &[DatedPrincipal] {
        &self.principal
    }

    pub fn cashflows(&self) -> &[YieldCashflow] {
        &self.flows
    }

    /// Nominal cash owned by a buyer at settlement, in contractual
    /// order. Excludes settled payments and already detached coupons.
    pub fn entitled_cashflows(
        &self,
        settlement: Date,
    ) -> Result<impl Iterator<Item = &YieldCashflow> + '_, DatedFixedBondError> {
        self.outstanding_face(settlement)?;
        Ok(self
            .flows
            .iter()
            .filter(move |f| crate::bond_income::entitled_on_bond(f, settlement)))
    }

    pub fn outstanding_face(&self, settlement: Date) -> Result<f64, DatedFixedBondError> {
        let i = self
            .principal
            .partition_point(|p| p.payment_date <= settlement);
        if settlement < self.issue_date || i == self.principal.len() {
            return Err(DatedFixedBondError::NotTradable);
        }
        Ok(self.principal[i..].iter().map(|p| p.face_repaid).sum())
    }

    /// Face just before redemption (including principal due that day), and
    /// contractual accrued interest in currency. Unlike market accrued, this
    /// does not subtract detached coupons. A coupon paid on the redemption
    /// day is handled by the indenture's coupon rule, not added as accrued.
    pub fn redemption_basis(&self, date: Date) -> Result<(f64, f64), DatedFixedBondError> {
        let i = self.principal.partition_point(|p| p.payment_date < date);
        if date < self.issue_date || i == self.principal.len() {
            return Err(DatedFixedBondError::NotTradable);
        }
        let face = finite(self.principal[i..].iter().map(|p| p.face_repaid).sum())?;
        let mut accrued = 0.;
        for c in self
            .coupons
            .iter()
            .filter(|c| c.accrual_start < date && c.payment_date > date)
        {
            accrued += c.interest(c.accrual_start, date.min(c.accrual_end))?;
        }
        Ok((face, finite(accrued)?))
    }

    pub fn accrued_per_100(&self, settlement: Date) -> Result<f64, DatedFixedBondError> {
        let face = self.outstanding_face(settlement)?;
        let i = self.flows.partition_point(|p| p.payment_date <= settlement);
        let next = self.flows[i].payment_date;
        let first = self.coupons.partition_point(|c| c.payment_date < next);
        let mut total = 0.0;
        for c in self.coupons[first..]
            .iter()
            .take_while(|c| c.payment_date == next)
        {
            if settlement > c.accrual_start {
                total += if c.ex_coupon_date.is_some_and(|d| d <= settlement) {
                    -c.interest(settlement, settlement.max(c.accrual_end))?
                } else {
                    c.interest(c.accrual_start, settlement.min(c.accrual_end))?
                };
            }
        }
        finite(ql_math::scaled_math::mul_ratio(100., total, face))
    }

    // Work in points for quote and inverse calculations. A raw cash
    // derivative can overflow even with finite price and duration.
    pub(crate) fn remaining_flows<T: Real>(
        &self,
        settlement: Date,
        per_100_face: Option<f64>,
    ) -> Vec<YieldCashflow<T>> {
        let start = self.flows.partition_point(|p| p.payment_date <= settlement);
        self.flows[start..]
            .iter()
            .map(|f| YieldCashflow {
                payment_date: f.payment_date,
                coupon: f.coupon,
                // A detached coupon still ends its yield interval. Its
                // earlier notional need not fit in units of remaining face.
                amount: if f.is_ex_coupon(settlement) {
                    T::zero()
                } else {
                    T::from_f64(per_100_face.map_or(f.amount, |face| {
                        ql_math::scaled_math::mul_ratio(f.amount, 100., face)
                    }))
                },
            })
            .collect()
    }

    fn yield_jet(
        &self,
        settlement: Date,
        face: f64,
        rate: &InterestRate<f64>,
    ) -> Result<Dual2<1>, DatedFixedBondError> {
        let y = InterestRate::try_new(
            Dual2::variable(rate.rate(), 0),
            rate.day_counter().clone(),
            rate.compounding(),
        )?;
        let flows = self.remaining_flows(settlement, Some(face));
        Ok(try_cashflows_npv_at_yield(
            &flows, &y, settlement, settlement, false,
        )?)
    }

    pub fn price_at_yield(
        &self,
        settlement: Date,
        rate: &InterestRate<f64>,
    ) -> Result<DatedBondValuation, DatedFixedBondError> {
        let face = self.outstanding_face(settlement)?;
        let accrued = self.accrued_per_100(settlement)?;
        let dirty = self.yield_jet(settlement, face, rate)?;
        if dirty.val == 0.0 {
            return Err(DatedFixedBondError::ZeroPrice);
        }
        Ok(DatedBondValuation {
            currency_npv: finite(ql_math::scaled_math::mul_ratio(dirty.val, face, 100.))?,
            dirty_per_100: dirty.val,
            clean_per_100: finite(dirty.val - accrued)?,
            accrued_per_100: accrued,
            modified_duration: finite(-dirty.d1[0] / dirty.val)?,
            convexity: finite(dirty.d2[0][0] / dirty.val)?,
        })
    }

    /// Yield matching the quoted clean or dirty price. The inverse requires
    /// nonnegative entitled flows and a strictly decreasing price at the root.
    /// Quote sensitivities use the implicit function theorem, not solver iterations.
    pub fn yield_from_price<T: Real>(
        &self,
        settlement: Date,
        price: DatedBondPrice<T>,
        dc: DayCounter,
        comp: Compounding,
    ) -> Result<T, DatedFixedBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            use DatedFixedBondError::{InvalidYieldTarget, NoYield};
            let face = self.outstanding_face(settlement)?;
            let dirty = match price {
                DatedBondPrice::Clean(p) => p + self.accrued_per_100(settlement)?,
                DatedBondPrice::Dirty(p) => p,
            };
            if !dirty.all_lanes_finite() || dirty.val() <= 0.0 {
                return Err(InvalidYieldTarget);
            }
            if self.entitled_cashflows(settlement)?.any(|p| p.amount < 0.) {
                return Err(InvalidYieldTarget);
            }
            let flows = self.remaining_flows::<f64>(settlement, Some(face));
            let residual = |r: f64| -> Result<f64, DatedFixedBondError> {
                let y = InterestRate::try_new(r, dc.clone(), comp)?;
                let pv = try_cashflows_npv_at_yield(&flows, &y, settlement, settlement, false)?;
                finite(pv - dirty.val())
            };
            let at_zero = residual(0.0)?;
            let repricing_tol = 1e-11 * dirty.val();
            let (root, _) = solve_cashflow_rate(
                at_zero,
                true,
                (comp != Compounding::Continuous).then_some(repricing_tol),
                NoYield,
                residual,
            )?;
            let y = InterestRate::try_new(root, dc, comp)?;
            let jet = self.yield_jet(settlement, face, &y)?;
            let (pr, d1, d2) = (jet.val, jet.d1[0], jet.d2[0][0]);
            if !(d1 < 0.0 && d1.is_finite() && d2.is_finite())
                || (pr - dirty.val()).abs() > repricing_tol
            {
                return Err(NoYield);
            }
            // Residual is centered only after independently checking price in quote units.
            try_lift_cashflow_rate(
                root,
                || T::from_f64(dirty.val()) - dirty,
                T::from_f64(d1),
                d2,
                |r| {
                    let flows = self.remaining_flows(settlement, Some(face));
                    let rate = InterestRate::try_new(r, y.day_counter().clone(), comp)?;
                    let pv =
                        try_cashflows_npv_at_yield(&flows, &rate, settlement, settlement, false)?;
                    Ok(pv - dirty)
                },
                |_| NoYield,
            )
        })
    }
}
