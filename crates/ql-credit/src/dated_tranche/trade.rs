use super::{TrancheError, TrancheHistory, TrancheLossLaw, finite};
use crate::ProtectionSide;
use ql_ad::{Real, ScaledJetCoeff as Scaled, TapeScope};
use ql_curves::{
    CashflowDiscount, FixedCouponPeriod, SwapPayment, SwapValuationDates, YieldTermStructure,
};
use ql_time::{Date, DayCounter, Period, Schedule};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Included};

type Result<T> = std::result::Result<T, TrancheError>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SyntheticTrancheTerms<T: Real = f64> {
    pub attachment: T,
    pub detachment: T,
    /// Multiplier on original pool face, not on surviving collateral.
    pub participation: T,
    pub side: ProtectionSide,
    /// Both boundary dates are covered. Earlier losses still erode the layer.
    pub protection_start: Date,
    pub protection_end: Date,
    pub running_spread: T,
    /// Positive means paid by the buyer, on the original tranche notional.
    pub upfront_fraction: T,
    pub upfront_date: Date,
    pub accrual_on_default: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrancheProtectionTiming {
    /// Integer-day midpoint; a one-day (l,r] cell pays on r.
    DayMidpoint,
    CellEnd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranchePremiumTiming {
    /// Full coupon, on accrual-end outstanding notional, at the actual payment date.
    Scheduled,
    /// Approximate continuous installments by end-cell cash on surviving notional;
    /// the last installment retains the contractual coupon payment date.
    CellEnd,
}

#[derive(Clone, Copy, Debug)]
pub struct TrancheGrid<'a> {
    pub protection: TrancheProtectionTiming,
    pub premium: TranchePremiumTiming,
    pub max_step_days: Option<u32>,
    /// Additional model boundaries, e.g. hazard pillars.
    pub knots: &'a [Date],
}

impl Default for TrancheGrid<'_> {
    fn default() -> Self {
        Self {
            protection: TrancheProtectionTiming::DayMidpoint,
            premium: TranchePremiumTiming::Scheduled,
            max_step_days: None,
            knots: &[],
        }
    }
}

#[derive(Clone, Debug)]
pub struct DatedSyntheticTranche<T: Real = f64> {
    periods: Vec<FixedCouponPeriod>,
    accrual_clock: DayCounter,
    terms: SyntheticTrancheTerms<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedTrancheValue<T: Real = f64> {
    /// Only NPV changes sign with side. Leg amounts follow buyer-receives
    /// protection / buyer-pays-premium (an explicitly negative fee remains negative).
    pub npv: T,
    pub original_notional: T,
    /// Original layer less all losses fixed by the valuation date; this is
    /// the collateral balance, not an unpaid cash claim or a maturity fixing.
    pub remaining_notional: T,
    pub known_protection_pv: T,
    pub projected_protection_pv: T,
    pub scheduled_annuity: T,
    pub default_accrual_annuity: T,
    pub risky_annuity: T,
    pub scheduled_premium_pv: T,
    pub accrual_on_default_pv: T,
    pub upfront_pv: T,
    pub fair_running_spread: Option<T>,
    pub fair_upfront_fraction: Option<T>,
}

impl<T: Real> DatedSyntheticTranche<T> {
    pub fn new(
        schedule: &Schedule,
        tenor: Period,
        accrual_clock: DayCounter,
        payment: SwapPayment<'_>,
        terms: SyntheticTrancheTerms<T>,
    ) -> Result<Self> {
        Self::from_periods(
            payment.fixed_accruals(schedule, tenor, &accrual_clock)?,
            accrual_clock,
            terms,
        )
    }

    pub fn from_periods(
        periods: Vec<FixedCouponPeriod>,
        accrual_clock: DayCounter,
        terms: SyntheticTrancheTerms<T>,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            if periods.is_empty() {
                return Err(TrancheError::Shape);
            }
            if terms.protection_start > terms.protection_end
                || periods
                    .windows(2)
                    .any(|p| p[0].accrual_end > p[1].accrual_start)
                || periods.iter().any(|p| {
                    p.accrual_start >= p.accrual_end
                        || p.accrual_end > p.payment_date
                        || p.reference_start >= p.reference_end
                        || !(p.fraction.is_finite() && p.fraction > 0.)
                })
            {
                return Err(TrancheError::Date);
            }
            let a = terms.attachment;
            let d = terms.detachment;
            if ![
                a,
                d,
                terms.participation,
                terms.running_spread,
                terms.upfront_fraction,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
                || a.val() < 0.
                || d.val() > 1.
                || d.val() <= a.val()
                || terms.participation.val() <= 0.
            {
                return Err(TrancheError::Domain);
            }
            Ok(Self {
                periods,
                accrual_clock,
                terms,
            })
        })
    }

    pub fn periods(&self) -> &[FixedCouponPeriod] {
        &self.periods
    }
    pub fn terms(&self) -> &SyntheticTrancheTerms<T> {
        &self.terms
    }

    /// Forecast protection settles at its grid representative. A recorded
    /// default instead pays its own allocated tranche write-down at the
    /// recorded settlement date. Premium notional is loss-only (not a
    /// zero-recovery principal or top-down amortization convention).
    pub fn price<D: YieldTermStructure<T> + ?Sized, L: TrancheLossLaw<T> + ?Sized>(
        &self,
        history: &TrancheHistory<T>,
        law: &L,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        grid: TrancheGrid<'_>,
    ) -> Result<DatedTrancheValue<T>> {
        TapeScope::rollback_on_err(|| {
            let t = history.as_of();
            if law.reference_date() != t || !dates.valid(t, discount.reference_date()) {
                return Err(TrancheError::Date);
            }
            if grid.max_step_days == Some(0) {
                return Err(TrancheError::Domain);
            }
            let tr = self.terms;
            let a = tr.attachment;
            let d = tr.detachment;
            let width = d - a;
            // Work in larger units for subnormal layer widths so that
            // discounting or prorating a coupon preserves its fractional cash.
            let scale = if width.val().is_subnormal() {
                f64::from_bits((1023 + 128) << 52)
            } else {
                1.
            };
            let expand = |v: T| if scale == 1. { v } else { v * scale };
            let (lo, hi) = history.residual_strikes(t, a, d)?;
            let balance = remaining_width(width, lo, hi);
            let mut losses = FutureLoss {
                date: t,
                law,
                lo,
                hi,
                balance,
                values: BTreeMap::new(),
            };
            let discount = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let start = Date::from_days(tr.protection_start.days().saturating_sub(1));
            // Settlement filters the already-specified installment cash dates. It must
            // never introduce a new installment or restart the coupon's day grid.
            let installment_knots: BTreeSet<_> = grid.knots.iter().copied().collect();
            let mut knots = installment_knots.clone();
            knots.extend([t, dates.settlement, start, tr.protection_end]);
            for p in &self.periods {
                knots.extend([p.accrual_start, p.accrual_end, p.payment_date]);
            }

            if tr.accrual_on_default && grid.premium == TranchePremiumTiming::CellEnd {
                for p in &self.periods {
                    if p.accrual_end > t && p.accrual_start < tr.protection_end {
                        visit_cells(
                            p.accrual_start,
                            p.accrual_end,
                            &installment_knots,
                            grid.max_step_days,
                            |_, r| {
                                if r > t && r < tr.protection_end {
                                    knots.insert(r);
                                }
                                Ok(())
                            },
                        )?;
                    }
                }
            }
            let (mut known, mut projected, mut scheduled, mut accrual) =
                (T::zero(), T::zero(), T::zero(), T::zero());
            for (i, e) in history.events().iter().enumerate() {
                if e.event < tr.protection_start
                    || e.event > tr.protection_end
                    || !dates.entitled(e.settlement)
                {
                    continue;
                }
                let alloc = history.event_allocation(i, a, d)?;
                let claim = discount.at(e.settlement)? * expand(alloc);
                known += claim;
                if tr.accrual_on_default
                    && let Some(p) = self.period_containing(e.event)
                {
                    let begin = if grid.premium == TranchePremiumTiming::CellEnd {
                        previous_cell_start(
                            p.accrual_start,
                            e.event,
                            &installment_knots,
                            grid.max_step_days,
                        )
                    } else {
                        p.accrual_start
                    };
                    accrual += claim * (self.accrued(p, e.event)? - self.accrued(p, begin)?);
                }
            }
            if tr.protection_end > t && balance.val() > 0. {
                visit_cells(
                    t.max(start),
                    tr.protection_end,
                    &knots,
                    grid.max_step_days,
                    |l, r| {
                        let event = match grid.protection {
                            TrancheProtectionTiming::DayMidpoint => {
                                let days = i64::from(r.days()) - i64::from(l.days());
                                Date::from_days((i64::from(l.days()) + (days / 2).max(1)) as i32)
                            }
                            TrancheProtectionTiming::CellEnd => r,
                        };
                        if !dates.entitled(event) {
                            return Ok(());
                        }
                        let before = losses.at(l)?;
                        let increment = loss_increment(before, losses.at(r)?);
                        let claim = discount.at(event)? * expand(increment);
                        projected += claim;
                        if tr.accrual_on_default
                            && let Some(p) = self.period_containing(r)
                        {
                            let begin = if grid.premium == TranchePremiumTiming::CellEnd {
                                previous_cell_start(
                                    p.accrual_start,
                                    event,
                                    &installment_knots,
                                    grid.max_step_days,
                                )
                            } else {
                                p.accrual_start
                            };
                            accrual +=
                                claim * (self.accrued(p, event)? - self.accrued(p, begin)?);
                        }
                        Ok(())
                    },
                )?;
            }
            let mut outstanding = |date: Date| -> Result<T> {
                if date < t {
                    let (l, h) = history.residual_strikes(date, a, d)?;
                    Ok(remaining_width(width, l, h))
                } else {
                    Ok(losses.at(date)?.1)
                }
            };
            for p in &self.periods {
                if !dates.entitled(p.payment_date) {
                    continue;
                }
                match grid.premium {
                    TranchePremiumTiming::Scheduled => {
                        scheduled += discount.at(p.payment_date)?
                            * expand(outstanding(p.accrual_end)?)
                            * p.fraction;
                    }
                    TranchePremiumTiming::CellEnd => visit_cells(
                        p.accrual_start,
                        p.accrual_end,
                        &installment_knots,
                        grid.max_step_days,
                        |l, r| {
                            let pay = if r == p.accrual_end {
                                p.payment_date
                            } else {
                                r
                            };
                            if dates.entitled(pay) {
                                let fraction = self.accrued(p, r)? - self.accrued(p, l)?;
                                if fraction < 0. {
                                    return Err(TrancheError::Date);
                                }
                                scheduled += discount.at(pay)? * expand(outstanding(r)?) * fraction;
                            }
                            Ok(())
                        },
                    )?,
                }
            }
            let upfront_df = if dates.entitled(tr.upfront_date) {
                Some(discount.at(tr.upfront_date)?)
            } else {
                None
            };
            // Form the signed claim from separate protection and premium
            // terms. A fee can offset only one of the two protection amounts.
            let face = history.pool_notional();
            let part = tr.participation;
            let (one, zero) = (T::one(), T::zero());
            let unit = Scaled::from_f64(1. / scale);
            let width = expand(width);
            let annuity = finite(scheduled + accrual)?;
            let df = upfront_df.unwrap_or(zero);
            let flows = |k: Scaled, rate: T, fee: T| {
                [
                    (k, [known, one, one]),
                    (k, [projected, one, one]),
                    (-k, [scheduled, rate, one]),
                    (-k, [accrual, rate, one]),
                    (-k, [width, df, fee]),
                ]
            };
            let with_face = |(k, [x, y, z]): (Scaled, [T; 3])| (k, [face, part, x, y, z]);
            let cash = |x, y, z| finite(T::sum_products(&[with_face((unit, [x, y, z]))]));
            let net = finite(T::sum_products(
                &flows(unit, tr.running_spread, tr.upfront_fraction).map(with_face),
            ))?;
            // Normalize numerator and denominator together before division.
            let quote = |x: T, y: T, rate, fee| {
                let k = Scaled::from_f64(1.) / x.val() / y.val();
                finite(T::sum_products(&flows(k, rate, fee)) / T::sum_products(&[(k, [x, y])]))
            };
            let fair_running_spread = (annuity.val() > 0.)
                .then(|| quote(annuity, one, zero, tr.upfront_fraction))
                .transpose()?;
            let fair_upfront_fraction = upfront_df
                .map(|df| quote(width, df, tr.running_spread, zero))
                .transpose()?;
            Ok(DatedTrancheValue {
                npv: if tr.side == ProtectionSide::Buyer {
                    net
                } else {
                    -net
                },
                original_notional: cash(width, one, one)?,
                remaining_notional: cash(expand(balance), one, one)?,
                known_protection_pv: cash(known, one, one)?,
                projected_protection_pv: cash(projected, one, one)?,
                scheduled_annuity: cash(scheduled, one, one)?,
                default_accrual_annuity: cash(accrual, one, one)?,
                risky_annuity: cash(annuity, one, one)?,
                scheduled_premium_pv: cash(scheduled, tr.running_spread, one)?,
                accrual_on_default_pv: cash(accrual, tr.running_spread, one)?,
                upfront_pv: cash(width, df, tr.upfront_fraction)?,
                fair_running_spread,
                fair_upfront_fraction,
            })
        })
    }

    fn period_containing(&self, date: Date) -> Option<&FixedCouponPeriod> {
        self.periods
            .get(self.periods.partition_point(|p| p.accrual_end < date))
            .filter(|p| p.accrual_start < date)
    }
    fn accrued(&self, p: &FixedCouponPeriod, date: Date) -> Result<f64> {
        if date <= p.accrual_start {
            return Ok(0.);
        }
        if date >= p.accrual_end {
            return Ok(p.fraction);
        }
        let yf = |d| {
            self.accrual_clock.year_fraction(
                p.accrual_start,
                d,
                Some(p.reference_start),
                Some(p.reference_end),
            )
        };
        let x = yf(date) / yf(p.accrual_end);
        if !(0.0..=1.0).contains(&x) {
            return Err(TrancheError::Date);
        }
        Ok(x * p.fraction)
    }
}

fn remaining_width<T: Real>(original: T, a: T, d: T) -> T {
    if a.val() > 0. { original } else { d }
}

struct FutureLoss<'a, T: Real, L: ?Sized> {
    date: Date,
    law: &'a L,
    lo: T,
    hi: T,
    balance: T,
    values: BTreeMap<Date, (T, T)>,
}
// Both reported losses can equal the full width while the surviving
// notionals still differ. Use the smaller of the two cumulative amounts.
fn loss_increment<T: Real>(before: (T, T), after: (T, T)) -> T {
    if before.1.val() < after.0.val() {
        before.1 - after.1
    } else {
        after.0 - before.0
    }
}
impl<T: Real, L: TrancheLossLaw<T> + ?Sized> FutureLoss<'_, T, L> {
    fn at(&mut self, date: Date) -> Result<(T, T)> {
        if date < self.date {
            return Err(TrancheError::Date);
        }
        if self.balance.val() == 0. || date == self.date {
            return Ok((T::zero(), self.balance));
        }
        if let Some(&v) = self.values.get(&date) {
            return Ok(v);
        }
        if self.values.is_empty() {
            let anchor = finite(self.law.expected_layer_loss(self.date, self.lo, self.hi)?)?;
            if anchor.val() != 0.0 {
                return Err(TrancheError::InconsistentLoss);
            }
        }
        let (loss, remaining) = self
            .law
            .expected_layer_loss_and_balance(date, self.lo, self.hi)?;
        let (loss, remaining) = (finite(loss)?, finite(remaining)?);
        let width = self.hi.val() - self.lo.val();
        if loss.val() < 0.
            || loss.val() > self.balance.val()
            || remaining.val() < 0.
            || ((loss.val() + remaining.val()) - width).abs() > 64. * f64::EPSILON * width
        {
            return Err(TrancheError::InconsistentLoss);
        }
        let v = (
            loss,
            if loss.val() <= 0.5 * self.balance.val() {
                self.balance - loss
            } else {
                remaining
            },
        );
        let decreasing = |(l0, r0): (T, T), (l1, r1): (T, T)| {
            l0.val() > l1.val() || (r0.val() < l1.val() && r0.val() < r1.val())
        };
        if self
            .values
            .range(..date)
            .next_back()
            .is_some_and(|(_, &before)| decreasing(before, v))
            || self
                .values
                .range(date..)
                .next()
                .is_some_and(|(_, &after)| decreasing(v, after))
        {
            return Err(TrancheError::InconsistentLoss);
        }
        self.values.insert(date, v);
        Ok(v)
    }
}

fn visit_cells(
    start: Date,
    end: Date,
    knots: &BTreeSet<Date>,
    max_days: Option<u32>,
    mut visit: impl FnMut(Date, Date) -> Result<()>,
) -> Result<()> {
    if start >= end {
        return Ok(());
    }
    let mut l = start;
    for &stop in knots
        .range((Excluded(start), Excluded(end)))
        .chain(std::iter::once(&end))
    {
        while l < stop {
            let r = max_days.map_or(stop, |k| {
                Date::from_days(
                    (i64::from(l.days()) + i64::from(k)).min(i64::from(stop.days())) as i32,
                )
            });
            visit(l, r)?;
            l = r;
        }
    }
    Ok(())
}
fn previous_cell_start(
    start: Date,
    end: Date,
    knots: &BTreeSet<Date>,
    max_days: Option<u32>,
) -> Date {
    let base = knots
        .range((Included(start), Excluded(end)))
        .next_back()
        .copied()
        .unwrap_or(start);
    max_days.map_or(base, |step| {
        let offset = i64::from(end.days()) - i64::from(base.days()) - 1;
        let d = i64::from(step);
        Date::from_days((i64::from(base.days()) + (offset / d) * d) as i32)
    })
}
