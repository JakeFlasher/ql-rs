//! Settlement-aware fixed coupon and redemption prices. Prices are per 100
//! outstanding face; the discounted cash amount is in currency units.

use crate::{YieldCashflow, YieldCashflowError, YieldCouponDates, try_cashflows_npv_at_yield};
use ql_ad::{Dual2, Real, try_ift_lift_1d};
use ql_curves::{Compounding, InterestRate, InterestRateError};
use ql_math::brent_solve;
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
        finite(self.notional * (simple * t))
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
        finite((total / face) * 100.0)
    }

    fn yield_jet(
        &self,
        settlement: Date,
        rate: &InterestRate<f64>,
    ) -> Result<Dual2<1>, DatedFixedBondError> {
        let y = InterestRate::try_new(
            Dual2::variable(rate.rate(), 0),
            rate.day_counter().clone(),
            rate.compounding(),
        )?;
        let start = self.flows.partition_point(|p| p.payment_date <= settlement);
        let flows: Vec<_> = self.flows[start..]
            .iter()
            .map(|f| YieldCashflow {
                payment_date: f.payment_date,
                coupon: f.coupon,
                amount: Dual2::from_value(f.amount),
            })
            .collect();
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
        let npv = self.yield_jet(settlement, rate)?;
        if npv.val == 0.0 {
            return Err(DatedFixedBondError::ZeroPrice);
        }
        let dirty = finite((npv.val / face) * 100.0)?;
        Ok(DatedBondValuation {
            currency_npv: npv.val,
            dirty_per_100: dirty,
            clean_per_100: finite(dirty - accrued)?,
            accrued_per_100: accrued,
            modified_duration: finite(-npv.d1[0] / npv.val)?,
            convexity: finite(npv.d2[0][0] / npv.val)?,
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
            let first = self.flows.partition_point(|p| p.payment_date <= settlement);
            let flows = &self.flows[first..];
            if flows.iter().any(|p| {
                p.amount < 0.0
                    && p.coupon
                        .and_then(|c| c.ex_coupon_date)
                        .is_none_or(|d| settlement < d)
            }) {
                return Err(InvalidYieldTarget);
            }
            let residual = |r: f64| -> Result<f64, DatedFixedBondError> {
                let y = InterestRate::try_new(r, dc.clone(), comp)?;
                let pv = try_cashflows_npv_at_yield(flows, &y, settlement, settlement, false)?;
                finite((pv / face) * 100.0 - dirty.val())
            };
            let at_zero = residual(0.0)?;
            let root = if at_zero == 0.0 {
                0.0
            } else {
                // Bisection up to an inadmissible probe recovers the valid side
                // of simple/periodic poles without hard-coding a yield floor.
                let mut good = 0.0;
                let mut trial = 0.0625_f64.copysign(at_zero);
                let mut invalid = None;
                let mut bracket = None;
                for _ in 0..1150 {
                    if !trial.is_finite() || trial == good {
                        break;
                    }
                    match residual(trial) {
                        Ok(v) if v == 0.0 || v.is_sign_positive() != at_zero.is_sign_positive() => {
                            bracket = Some((good.min(trial), good.max(trial)));
                            break;
                        }
                        Ok(_) => good = trial,
                        Err(_) => invalid = Some(trial),
                    }
                    trial = invalid.map_or(2.0 * trial, |bad| good + 0.5 * (bad - good));
                }
                let (a, b) = bracket.ok_or(NoYield)?;
                brent_solve(|x| residual(x).unwrap_or(f64::NAN), a, b, 0.0, 160)
                    .map_err(|_| NoYield)?
            };
            let y = InterestRate::try_new(root, dc, comp)?;
            let jet = self.yield_jet(settlement, &y)?;
            let pr = (jet.val / face) * 100.;
            let d1 = (jet.d1[0] / face) * 100.;
            let d2 = (jet.d2[0][0] / face) * 100.;
            if !(d1 < 0.0 && d1.is_finite() && d2.is_finite())
                || (pr - dirty.val()).abs() > 1e-11 * dirty.val()
            {
                return Err(NoYield);
            }
            // Residual is centered only after independently checking price in quote units.
            try_ift_lift_1d(
                root,
                |_| T::from_f64(dirty.val()) - dirty,
                T::from_f64(d1),
                d2,
            )
            .map_err(|_| NoYield)
        })
    }
}
