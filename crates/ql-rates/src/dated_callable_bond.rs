//! Callable/puttable fixed cash under one-factor Hull–White. Notice fixes a
//! later redemption; prices per 100 at settlement are not reference-date NPVs.
use crate::{
    HwSwaptionGrid,
    conditional_callable::FinalExercise,
    dated_hw_swaption::{expectation, transition, unit_var},
};
use ql_ad::{Real, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, YieldTermStructure};
use ql_instruments::{DatedBondPrice, DatedFixedBond, DatedFixedBondError, YieldCashflow};
use ql_models::HullWhite1F;
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondNoticeState {
    Open,
    Waived,
    Called,
    Put,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CouponAtRedemption {
    PaidSeparately,
    IncludedInPrice,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondCallPut<T: Real = f64> {
    pub notice: Date,
    pub redemption: Date,
    pub call: Option<DatedBondPrice<T>>,
    pub put: Option<DatedBondPrice<T>>,
    /// A coupon detached strictly before redemption remains owed even under
    /// IncludedInPrice; the same-day rule applies to coupons not yet vested.
    pub coupon: CouponAtRedemption,
    pub state: BondNoticeState,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CallableBondRollback {
    /// Exact conditional integration at the last notice if the cancelled basket is monotone.
    ConditionalFinal,
    /// Conditional last notice plus intragrid exercise intersections on earlier
    /// notices. Each state cell models the three alternatives as separate lines.
    #[default]
    SplitExerciseCells,
    /// Piecewise-linear Gaussian rollback on every notice, including the last.
    Grid,
}
#[derive(Clone, Copy, Debug)]
pub struct CallableBondMarket<'a, T: Real = f64> {
    pub as_of: Date,
    pub settlement: Date,
    pub model: HullWhite1F<T>,
    pub model_clock: &'a DayCounter,
    pub curve_clock: &'a DayCounter,
    pub grid: HwSwaptionGrid,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallableBondValue<T: Real = f64> {
    pub currency_npv: T,
    pub straight_npv: T,
    pub clean_per_100: T,
    pub dirty_per_100: T,
    pub accrued_per_100: f64,
}
#[derive(Debug, Error)]
pub enum DatedCallableBondError {
    #[error("invalid callable bond right, strike, grid or market")]
    InvalidTerms,
    #[error("missing or inconsistent call/put decision at notice {0}")]
    UnresolvedNotice(Date),
    #[error("bond already redeemed or delivery at settlement is uncertain")]
    NotDeliverable,
    #[error("invalid or non-increasing model time")]
    InvalidClock,
    #[error("undefined transverse risk at a tied exercise mesh branch")]
    ExerciseKink,
    #[error("nonfinite callable bond cash or price")]
    Numerical,
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}
#[derive(Clone, Debug)]
pub struct DatedCallableBond<T: Real = f64> {
    bond: DatedFixedBond,
    rights: Vec<BondCallPut<T>>,
}
fn finite<T: Real>(x: T) -> Result<T, DatedCallableBondError> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(DatedCallableBondError::Numerical)
}
pub(crate) fn contract_cash<T: Real>(p: DatedBondPrice<T>, face: f64, accrued: f64) -> T {
    match p {
        DatedBondPrice::Clean(k) => k * (face / 100.) + accrued,
        DatedBondPrice::Dirty(k) => k * (face / 100.),
    }
}
pub(crate) fn cancelled<T: Real>(f: &YieldCashflow, r: &BondCallPut<T>) -> bool {
    f.payment_date >= r.redemption
        && !f.coupon.is_some_and(|c| {
            c.ex_coupon_date.is_some_and(|e| e < r.redemption)
                || f.payment_date == r.redemption && r.coupon == CouponAtRedemption::PaidSeparately
        })
}
impl<T: Real> DatedCallableBond<T> {
    pub fn new(
        bond: DatedFixedBond,
        rights: Vec<BondCallPut<T>>,
    ) -> Result<Self, DatedCallableBondError> {
        TapeScope::rollback_on_err(|| {
            use DatedCallableBondError as E;
            if rights
                .windows(2)
                .any(|w| w[0].notice >= w[1].notice || w[0].redemption > w[1].redemption)
            {
                return Err(E::InvalidTerms);
            }
            for r in &rights {
                if r.notice > r.redemption
                    || r.call.is_none() && r.put.is_none()
                    || r.state == BondNoticeState::Called && r.call.is_none()
                    || r.state == BondNoticeState::Put && r.put.is_none()
                {
                    return Err(E::InvalidTerms);
                }
                bond.redemption_basis(r.notice)?;
                let (face, ai) = bond.redemption_basis(r.redemption)?;
                for p in [r.call, r.put].into_iter().flatten() {
                    let k = match p {
                        DatedBondPrice::Clean(k) | DatedBondPrice::Dirty(k) => k,
                    };
                    if !k.all_lanes_finite()
                        || k.val() < 0.
                        || finite(contract_cash(p, face, ai))?.val() < 0.
                    {
                        return Err(E::InvalidTerms);
                    }
                }
                if let (Some(c), Some(p)) = (r.call, r.put)
                    && contract_cash(p, face, ai).val() > contract_cash(c, face, ai).val()
                {
                    return Err(E::InvalidTerms);
                }
            }
            Ok(Self { bond, rights })
        })
    }
    pub fn bond(&self) -> &DatedFixedBond {
        &self.bond
    }
    pub fn rights(&self) -> &[BondCallPut<T>] {
        &self.rights
    }
    pub fn maturity(&self) -> Date {
        self.bond
            .cashflows()
            .last()
            .expect("validated principal")
            .payment_date
    }
    /// Spread is continuous per model-year from settlement to each cash date.
    /// The grid evolves the embedded adjustment, not the entire straight bond.
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        m: CallableBondMarket<'_, T>,
        curve: &D,
        spread: T,
    ) -> Result<CallableBondValue<T>, DatedCallableBondError> {
        self.price_with_mode(m, curve, spread, CallableBondRollback::SplitExerciseCells)
    }
    pub fn price_with_mode<D: YieldTermStructure<T> + ?Sized>(
        &self,
        m: CallableBondMarket<'_, T>,
        curve: &D,
        spread: T,
        mode: CallableBondRollback,
    ) -> Result<CallableBondValue<T>, DatedCallableBondError> {
        TapeScope::rollback_on_err(|| self.price_with_mode_inner(m, curve, spread, mode))
    }
    fn price_with_mode_inner<D: YieldTermStructure<T> + ?Sized>(
        &self,
        m: CallableBondMarket<'_, T>,
        curve: &D,
        spread: T,
        mode: CallableBondRollback,
    ) -> Result<CallableBondValue<T>, DatedCallableBondError> {
        use DatedCallableBondError as E;
        let (model, grid) = (m.model, m.grid);
        if !spread.all_lanes_finite() || m.settlement < m.as_of || m.as_of < curve.reference_date()
        {
            return Err(E::InvalidTerms);
        }
        let face = self.bond.outstanding_face(m.settlement)?;
        let ai = self.bond.accrued_per_100(m.settlement)?;
        let discount = CashflowDiscount::new(curve, m.curve_clock, m.as_of)?;
        let time = |d| {
            let t = m.model_clock.year_fraction(m.as_of, d, None, None);
            if !t.is_finite() || t < 0. || d > m.as_of && t == 0. {
                Err(E::InvalidClock)
            } else {
                Ok(t)
            }
        };
        let settle = time(m.settlement)?;
        let at = |d| -> Result<T, E> {
            let x = finite(discount.at(d)? * (-spread * (time(d)? - settle)).exp())?;
            if x.val() > 0. {
                Ok(x)
            } else {
                Err(E::Numerical)
            }
        };
        let settle_df = discount.at(m.settlement)?;
        let mut cash = Vec::new();
        let mut straight = T::zero();
        for f in self.bond.cashflows().iter().filter(|f| {
            f.payment_date > m.settlement
                && !f
                    .coupon
                    .is_some_and(|c| c.ex_coupon_date.is_some_and(|e| m.settlement >= e))
        }) {
            let pv = at(f.payment_date)? * f.amount;
            cash.push((f, time(f.payment_date)?, pv));
            straight += pv;
        }
        finite(straight)?;
        let report = |pv| -> Result<_, E> {
            let dirty = finite(pv / settle_df * (100. / face))?;
            Ok(CallableBondValue {
                currency_npv: finite(pv)?,
                straight_npv: straight,
                dirty_per_100: dirty,
                clean_per_100: finite(dirty - ai)?,
                accrued_per_100: ai,
            })
        };
        // Resolve actual prior decisions before any future optimal stopping.
        let mut open = Vec::new();
        let mut known = None;
        for r in &self.rights {
            match r.state {
                BondNoticeState::Waived if r.notice <= m.as_of => {}
                BondNoticeState::Open if known.is_some() => {}
                BondNoticeState::Open if r.notice >= m.as_of => {
                    if r.redemption <= m.settlement {
                        return Err(E::NotDeliverable);
                    }
                    open.push(r);
                }
                BondNoticeState::Called | BondNoticeState::Put
                    if r.notice <= m.as_of && known.is_none() =>
                {
                    if r.redemption <= m.settlement {
                        return Err(E::NotDeliverable);
                    }
                    known = Some(r);
                }
                _ => return Err(E::UnresolvedNotice(r.notice)),
            }
        }
        if let Some(r) = known {
            let k = if r.state == BondNoticeState::Called {
                r.call
            } else {
                r.put
            }
            .ok_or(E::InvalidTerms)?;
            let (face, accrued) = self.bond.redemption_basis(r.redemption)?;
            let retained = cash
                .iter()
                .filter(|(f, _, _)| !cancelled(f, r))
                .fold(T::zero(), |sum, x| sum + x.2);
            return report(retained + at(r.redemption)? * contract_cash(k, face, accrued));
        }
        if open.is_empty() {
            return report(straight);
        }
        if ![model.a, model.sigma]
            .into_iter()
            .all(|x| x.all_lanes_finite() && x.val() >= 0.)
            || grid.points < 3
            || !grid.std_devs.is_finite()
            || grid.std_devs <= 0.
            || model.sigma.val() == 0. && model.sigma.has_nonzero_derivative_lanes()
        {
            return Err(E::InvalidTerms);
        }
        let terminal = time(self.maturity())?;
        let step = 2. * grid.std_devs / (grid.points - 1) as f64;
        if !step.is_finite() || step <= 0. {
            return Err(E::InvalidTerms);
        }
        let mut last_conditional = None;
        let mut later = None;
        let mut next: Vec<T> = Vec::new();
        let mut envelope = crate::callable_cells::Envelope::default();
        for r in open.into_iter().rev() {
            let t = time(r.notice)?;
            let redemption = time(r.redemption)?;
            if redemption < t
                || r.redemption > r.notice && redemption <= t
                || later.is_some_and(|l| l <= t)
            {
                return Err(E::InvalidClock);
            }
            let (face, accrued) = self.bond.redemption_basis(r.redemption)?;
            let c = r.call.map(|k| contract_cash(k, face, accrued));
            let p = r.put.map(|k| contract_cash(k, face, accrued));
            let dev = if t == 0. {
                T::zero()
            } else {
                model.sigma * unit_var(&model, t).sqrt()
            };
            let b = model.b_factor(t, terminal);
            let load = |u| (b - model.b_factor(t, u)) * dev;
            let mut terms: Vec<_> = cash
                .iter()
                .filter(|(f, _, _)| cancelled(f, r))
                .map(|&(_, u, pv)| (pv, load(u)))
                .collect();
            let load = load(redemption);
            let sale = at(r.redemption)?;
            if later.is_none() && mode != CallableBondRollback::Grid && dev.val() > 0. {
                last_conditional =
                    FinalExercise::prepare(&terms, (sale, load), c, p, grid.std_devs)?;
                if last_conditional.is_some() {
                    later = Some(t);
                    continue;
                }
            }
            for (pv, l) in &mut terms {
                *pv *= (-*l * *l * 0.5).exp();
            }
            let sale = sale * (-load * load * 0.5).exp();
            let trans = later.and_then(|l| transition(&model, t, l));
            let n = if t == 0. || model.sigma.val() == 0. {
                1
            } else {
                grid.points
            };
            let mut values = Vec::new();
            values.try_reserve_exact(n).map_err(|_| E::InvalidTerms)?;
            let split = mode == CallableBondRollback::SplitExerciseCells && n > 1;
            let mut cells = crate::callable_cells::Envelope::default();
            let mut previous = None;
            for j in 0..n {
                let z = if n == 1 {
                    0.
                } else {
                    step.mul_add(j as f64, -grid.std_devs)
                };
                let v = if let Some(f) = &last_conditional {
                    let (rho, sd) = trans.ok_or(E::InvalidClock)?;
                    f.expectation(rho * z, sd)?
                } else if next.len() == 1 {
                    next[0]
                } else if let Some((rho, sd)) = trans {
                    finite(if envelope.is_empty() {
                        expectation(&next, grid, step, rho * z, sd)
                    } else {
                        envelope.expectation(rho * z, sd)
                    })?
                } else {
                    T::zero()
                };
                let replaced = finite(
                    terms
                        .iter()
                        .fold(T::zero(), |u, &(q, l)| u + q * (l * z).exp()),
                )?;
                let d = finite(sale * (load * z).exp())?;
                let branches = crate::callable_cells::Branches {
                    cont: v,
                    put: p.map(|k| finite(k.mul_add(d, -replaced))).transpose()?,
                    call: c.map(|k| finite(k.mul_add(d, -replaced))).transpose()?,
                };
                if split {
                    if let Some((a, l)) = previous {
                        cells.extend(a, z, l, branches)?;
                    }
                    previous = Some((z, branches));
                }
                values.push(branches.value());
            }
            last_conditional = None;
            envelope = cells;
            next = values;
            later = Some(t);
        }
        let adj = if let Some(f) = last_conditional {
            f.expectation(T::zero(), T::one())?
        } else if next.len() == 1 {
            next[0]
        } else if !envelope.is_empty() {
            envelope.expectation(T::zero(), T::one())
        } else {
            expectation(&next, grid, step, T::zero(), T::one())
        };
        report(straight + adj)
    }
}
