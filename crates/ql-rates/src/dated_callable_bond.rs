//! Callable/puttable fixed cash under one-factor Hull–White. Notice fixes a
//! later redemption; prices per 100 at settlement are not reference-date NPVs.
use crate::{
    HwSwaptionGrid,
    conditional_callable::FinalExercise,
    dated_hw_swaption::{LinearWeights, expectation, transition, unit_var},
};
use ql_ad::{Real, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, YieldTermStructure, curve_time};
use ql_instruments::{DatedBondPrice, DatedFixedBond, DatedFixedBondError, YieldCashflow};
use ql_math::scaled_math::mul_ratio;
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
    let cash = |k| mul_ratio(k, T::from_f64(face), T::from_f64(100.));
    match p {
        DatedBondPrice::Clean(k) => cash(k) + accrued,
        DatedBondPrice::Dirty(k) => cash(k),
    }
}
pub(crate) fn points<T: Real>(cash: T, face: f64) -> T {
    mul_ratio(cash, T::from_f64(100.), T::from_f64(face))
}
pub(crate) fn cancelled<T: Real>(f: &YieldCashflow, r: &BondCallPut<T>) -> bool {
    f.payment_date >= r.redemption
        && !f.coupon.is_some_and(|c| {
            c.ex_coupon_date.is_some_and(|e| e < r.redemption)
                || f.payment_date == r.redemption && r.coupon == CouponAtRedemption::PaidSeparately
        })
}
type ResolvedRights<'a, T> = (Vec<&'a BondCallPut<T>>, Option<&'a BondCallPut<T>>);

pub(crate) fn resolve_open_or_known<T: Real>(
    rights: &[BondCallPut<T>],
    as_of: Date,
    settlement: Date,
) -> Result<ResolvedRights<'_, T>, DatedCallableBondError> {
    let mut open = Vec::new();
    let mut known = None;
    for r in rights {
        match r.state {
            BondNoticeState::Waived if r.notice <= as_of => {}
            BondNoticeState::Open if known.is_some() => {}
            BondNoticeState::Open if r.notice >= as_of => {
                if r.redemption <= settlement {
                    return Err(DatedCallableBondError::NotDeliverable);
                }
                open.push(r);
            }
            BondNoticeState::Called | BondNoticeState::Put
                if r.notice <= as_of && known.is_none() =>
            {
                if r.redemption <= settlement {
                    return Err(DatedCallableBondError::NotDeliverable);
                }
                known = Some(r);
            }
            _ => return Err(DatedCallableBondError::UnresolvedNotice(r.notice)),
        }
    }
    Ok((open, known))
}

#[derive(Clone, Copy)]
pub(crate) enum GaussianModel<'a, T: Real> {
    HullWhite(Date, &'a DayCounter, HullWhite1F<T>),
    Gsr(&'a crate::DatedGsrModel<T>),
}
impl<T: Real> GaussianModel<'_, T> {
    fn deviation(&self, t: f64) -> T {
        if t == 0. {
            return T::zero();
        }
        match self {
            Self::HullWhite(_, _, m) => m.sigma * unit_var(m, t).sqrt(),
            Self::Gsr(m) => {
                let y = m.state_variance(t);
                if y.val() == 0. { T::zero() } else { y.sqrt() }
            }
        }
    }

    fn loading(&self, t: f64, end: f64) -> T {
        match self {
            Self::HullWhite(_, _, m) => m.b_factor(t, end),
            Self::Gsr(m) => m.g_factor(t, end),
        }
    }

    fn transition(&self, t: f64, next: f64) -> Option<(T, T)> {
        match self {
            Self::HullWhite(_, _, m) => transition(m, t, next),
            Self::Gsr(m) => m.standardized_transition(t, next),
        }
    }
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
        TapeScope::rollback_on_err(|| {
            self.gaussian_value(
                GaussianModel::HullWhite(m.as_of, m.model_clock, m.model),
                m.settlement,
                curve,
                m.curve_clock,
                spread,
                (m.grid, mode),
            )
        })
    }
    pub(crate) fn gaussian_value<D: YieldTermStructure<T> + ?Sized>(
        &self,
        model: GaussianModel<'_, T>,
        settlement: Date,
        curve: &D,
        curve_clock: &DayCounter,
        spread: T,
        (grid, mode): (HwSwaptionGrid, CallableBondRollback),
    ) -> Result<CallableBondValue<T>, DatedCallableBondError> {
        use DatedCallableBondError as E;
        let (as_of, model_clock) = match model {
            GaussianModel::HullWhite(date, clock, _) => (date, clock),
            GaussianModel::Gsr(gsr) => (gsr.reference_date(), gsr.model_clock()),
        };
        if !spread.all_lanes_finite() || settlement < as_of || as_of < curve.reference_date() {
            return Err(E::InvalidTerms);
        }
        let face = self.bond.outstanding_face(settlement)?;
        let ai = self.bond.accrued_per_100(settlement)?;
        let discount = CashflowDiscount::new(curve, curve_clock, as_of)?;
        let time = |d| {
            let t = curve_time(model_clock, as_of, d);
            if !t.is_finite() || t < 0. || d > as_of && t == 0. {
                Err(E::InvalidClock)
            } else {
                Ok(t)
            }
        };
        let settle = time(settlement)?;
        let at = |d| -> Result<T, E> {
            let x = finite(discount.at(d)? * (-spread * (time(d)? - settle)).exp())?;
            if x.val() > 0. {
                Ok(x)
            } else {
                Err(E::Numerical)
            }
        };
        let settle_df = discount.at(settlement)?;
        let mut cash = Vec::new();
        let mut straight = T::zero();
        for f in self.bond.entitled_cashflows(settlement)? {
            let pv = at(f.payment_date)? * f.amount;
            cash.push((f, time(f.payment_date)?, pv));
            straight += pv;
        }
        finite(straight)?;
        let report = |pv| -> Result<_, E> {
            let dirty = finite(points(pv / settle_df, face))?;
            Ok(CallableBondValue {
                currency_npv: finite(pv)?,
                straight_npv: straight,
                dirty_per_100: dirty,
                clean_per_100: finite(dirty - ai)?,
                accrued_per_100: ai,
            })
        };
        let (open, known) = resolve_open_or_known(&self.rights, as_of, settlement)?;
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
        if let GaussianModel::HullWhite(_, _, m) = model
            && (![m.a, m.sigma]
                .into_iter()
                .all(|x| x.all_lanes_finite() && x.val() >= 0.)
                || m.sigma.val() == 0. && m.sigma.has_nonzero_derivative_lanes()
                || !crate::GsrSwaptionGrid::from_hw_grid(grid).valid_for::<T>())
        {
            return Err(E::InvalidTerms);
        }
        let terminal = time(self.maturity())?;
        let step = 2. * grid.std_devs / (grid.points - 1) as f64;
        let mut base = straight;
        let mut root_weights = None;
        let mut last_conditional = None;
        let mut later = None;
        let mut next: Vec<T> = Vec::new();
        let mut envelope = crate::callable_cells::Envelope::default();
        for (i, r) in open.into_iter().enumerate().rev() {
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
            // Converting the same quote twice would create independent tape nodes.
            let p = match (r.call, r.put) {
                (Some(DatedBondPrice::Clean(a)), Some(DatedBondPrice::Clean(b)))
                | (Some(DatedBondPrice::Dirty(a)), Some(DatedBondPrice::Dirty(b)))
                    if a.same_value_and_risk(&b) =>
                {
                    c
                }
                (_, put) => put.map(|k| contract_cash(k, face, accrued)),
            };
            let dev = finite(model.deviation(t))?;
            // Use the contractual terminal bond as numeraire. The variance,
            // transition and G factors do not require rebinding a GSR curve.
            let b = model.loading(t, terminal);
            let loading = |u| (b - model.loading(t, u)) * dev;
            let load = loading(redemption);
            // Same-date payments share one loading, including on a reverse tape.
            let mut last = (r.redemption, load);
            let mut terms: Vec<_> = cash
                .iter()
                .filter(|(f, _, _)| cancelled(f, r))
                .map(|&(f, u, pv)| {
                    if f.payment_date != last.0 {
                        last = (f.payment_date, loading(u));
                    }
                    (pv, last.1)
                })
                .collect();
            let sale = at(r.redemption)?;
            let retained = || {
                cash.iter()
                    .filter(|(f, _, _)| !cancelled(f, r))
                    .fold(T::zero(), |sum, x| sum + x.2)
            };
            if later.is_none() && mode != CallableBondRollback::Grid && dev.val() > 0. {
                // In the analytic integral either parity representation has
                // the same expectation. Use the smaller of the two options.
                let center = c.filter(|k| {
                    i == 0 && k.val() * sale.val() < terms.iter().map(|(v, _)| v.val()).sum::<f64>()
                });
                last_conditional = FinalExercise::prepare(
                    &terms,
                    (sale, load),
                    c,
                    p,
                    grid.std_devs,
                    center.is_some(),
                )?;
                if last_conditional.is_some() {
                    if let Some(k) = center {
                        base = finite(k.mul_add(sale, retained()))?;
                    }
                    later = Some(t);
                    continue;
                }
            }
            let trans = later.and_then(|l| model.transition(t, l));
            let n = if dev.val() == 0. { 1 } else { grid.points };
            let mut values = Vec::new();
            values.try_reserve_exact(n).map_err(|_| E::InvalidTerms)?;
            // The first grid call can replace almost the entire straight PV.
            // Compare cash levels there for all strikes. Normalize each bond
            // against the same linear grid so that its integral is today's PV.
            let levels = i == 0 && c.is_some();
            if levels {
                base = retained();
            }
            if levels && n > 1 {
                let mut weights = LinearWeights::for_grid(grid, step).ok_or(E::InvalidTerms)?;
                weights.set(T::zero(), T::one());
                root_weights = Some(weights);
            }
            let mut scale = |pv: T, l: T| -> Result<T, E> {
                if let Some(weights) = &root_weights {
                    if l.val() == 0. && !l.has_nonzero_derivative_lanes() {
                        return Ok(pv);
                    }
                    values
                        .extend((0..n).map(|j| (l * step.mul_add(j as f64, -grid.std_devs)).exp()));
                    let average = weights.expectation(&values);
                    values.clear();
                    finite(pv / finite(average)?)
                } else {
                    Ok(pv * (-l * l * 0.5).exp())
                }
            };
            for (pv, l) in &mut terms {
                *pv = scale(*pv, *l)?;
            }
            let sale = scale(sale, load)?;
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
                    finite(if !envelope.is_empty() {
                        envelope.expectation(rho * z, sd)
                    } else if sd.val() == 0. {
                        let x = ((rho * z + grid.std_devs) / step)
                            .max_val(T::zero())
                            .min_val(T::from_f64((next.len() - 1) as f64));
                        let i = (x.val().floor() as usize).min(next.len() - 2);
                        (x - i as f64).mul_add(next[i + 1] - next[i], next[i])
                    } else {
                        expectation(&next, grid, step, rho * z, sd)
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
                let (cont, offset) = if levels {
                    (finite(v + replaced)?, T::zero())
                } else {
                    (v, replaced)
                };
                let branches = crate::callable_cells::Branches {
                    cont,
                    put: p.map(|k| finite(k.mul_add(d, -offset))).transpose()?,
                    call: c.map(|k| finite(k.mul_add(d, -offset))).transpose()?,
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
        } else if let Some(weights) = root_weights {
            weights.expectation(&next)
        } else {
            expectation(&next, grid, step, T::zero(), T::one())
        };
        report(base + adj)
    }
}
