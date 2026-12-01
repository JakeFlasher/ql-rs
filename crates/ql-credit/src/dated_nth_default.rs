//! Dated basket protection on the kth default. Future dependence is the
//! supplied valuation-date law of the surviving names, not an implicit update
//! of a pre-default factor distribution.
use crate::{
    BespokeCopulaError, FactorCopulaFamily, MoRankSettlement, ProtectionSide, RankDefaultModel,
    SurvivalProbabilityCurve, bespoke_copula::RankPath,
};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FixedCouponPeriod, SwapPayment, SwapValuationDates,
    YieldTermStructure,
};
use ql_time::{Date, DayCounter, Period, Schedule};
use thiserror::Error;

#[derive(Clone, Copy, Debug)]
pub enum RankNameStatus<'a, T: Real = f64> {
    Alive {
        curve: &'a SurvivalProbabilityCurve<T>,
        clock: &'a DayCounter,
    },
    /// Unique order within a day resolves simultaneous realized prints. The
    /// recovery in the name's claim is the realized one for this event.
    Defaulted {
        event: Date,
        order: u32,
        settlement: Date,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct RankName<'a, T: Real = f64> {
    pub status: RankNameStatus<'a, T>,
    pub recovery: T,
    /// Applies to the contractual notional if this name triggers; never
    /// renormalized after another name defaults. One for a unit CDS claim.
    pub claim_multiplier: T,
}
#[derive(Clone, Copy, Debug)]
pub struct RankCreditTerms<T: Real = f64> {
    pub rank: usize,
    pub side: ProtectionSide,
    pub notional: T,
    pub running_spread: T,
    /// Unconditional fee paid by the protection buyer (negative if received).
    pub upfront_fraction: T,
    pub upfront_date: Date,
    pub accrual_on_default: bool,
}
#[derive(Clone, Debug)]
pub struct DatedNthDefault<T: Real = f64> {
    periods: Vec<FixedCouponPeriod>,
    accrual_clock: DayCounter,
    terms: RankCreditTerms<T>,
}
#[derive(Clone, Copy, Debug)]
pub struct RankCreditMarket<'a, T: Real = f64> {
    pub as_of: Date,
    pub dates: SwapValuationDates,
    pub discount_clock: &'a DayCounter,
    /// In original name order, skipping recorded defaults.
    pub surviving_copula: &'a FactorCopulaFamily<T>,
    /// End-of-cell default-time quadrature; coupon/start/end dates are always exact.
    pub max_step_days: u32,
    pub default_payment: SwapPayment<'a>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedNthValue<T: Real = f64> {
    /// Signed currency PVs from the contractual side. The premium leg below
    /// contains scheduled coupons only; default accrual and upfront are separate.
    pub protection: T,
    pub scheduled_premium: T,
    pub default_accrual: T,
    pub upfront: T,
    pub npv: T,
    /// Currency per unit annual spread, positive for either contractual side.
    pub risky_annuity: T,
    pub fair_running_spread: Option<T>,
    pub fair_upfront: Option<T>,
    pub trigger_probability: T,
}
#[derive(Debug, Error)]
pub enum DatedNthError {
    #[error("invalid rank, default history, cash, date or curve")]
    InvalidTerms,
    #[error(transparent)]
    Law(#[from] BespokeCopulaError),
    #[error(transparent)]
    Cash(#[from] DatedCashflowError),
}
impl<T: Real> DatedNthDefault<T> {
    pub fn new(
        schedule: &Schedule,
        tenor: Period,
        accrual_clock: DayCounter,
        payment: SwapPayment<'_>,
        terms: RankCreditTerms<T>,
    ) -> Result<Self, DatedNthError> {
        if terms.rank == 0
            || !terms.notional.all_lanes_finite()
            || terms.notional.val() <= 0.
            || !terms.running_spread.all_lanes_finite()
            || !terms.upfront_fraction.all_lanes_finite()
        {
            return Err(DatedNthError::InvalidTerms);
        }
        let periods = payment.fixed_accruals(schedule, tenor, &accrual_clock)?;
        if periods.is_empty()
            || periods.iter().any(|p| {
                p.accrual_end > p.payment_date
                    || p.accrual_start >= p.accrual_end
                    || !(p.fraction.is_finite() && p.fraction > 0.)
            })
        {
            return Err(DatedNthError::InvalidTerms);
        }
        Ok(Self {
            periods,
            accrual_clock,
            terms,
        })
    }
    pub fn periods(&self) -> &[FixedCouponPeriod] {
        &self.periods
    }
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        names: &[RankName<'_, T>],
        m: RankCreditMarket<'_, T>,
        discount: &D,
    ) -> Result<DatedNthValue<T>, DatedNthError> {
        self.price_with_model(names, m, discount, RankDefaultModel::default())
    }
    /// Realized ties always follow their published within-day order; for
    /// future systemic shocks this selects the contractual allocation.
    pub fn price_with_mo_settlement<D: YieldTermStructure<T> + ?Sized>(
        &self,
        names: &[RankName<'_, T>],
        m: RankCreditMarket<'_, T>,
        discount: &D,
        mo_settlement: MoRankSettlement,
    ) -> Result<DatedNthValue<T>, DatedNthError> {
        self.price_with_model(
            names,
            m,
            discount,
            RankDefaultModel {
                mo_settlement,
                ..RankDefaultModel::default()
            },
        )
    }
    /// Price using the supplied within-period default and common-shock cash laws.
    pub fn price_with_model<D: YieldTermStructure<T> + ?Sized>(
        &self,
        names: &[RankName<'_, T>],
        m: RankCreditMarket<'_, T>,
        discount: &D,
        model: RankDefaultModel,
    ) -> Result<DatedNthValue<T>, DatedNthError> {
        use DatedNthError::InvalidTerms;
        let t = self.terms;
        if t.rank > names.len() || !m.dates.valid(m.as_of, discount.reference_date()) {
            return Err(InvalidTerms);
        }
        let mut events = Vec::new();
        let mut alive = Vec::new();
        for n in names {
            if !n.recovery.all_lanes_finite()
                || !(0. ..=1.).contains(&n.recovery.val())
                || !n.claim_multiplier.all_lanes_finite()
                || n.claim_multiplier.val() < 0.
            {
                return Err(InvalidTerms);
            }
            let loss = n.claim_multiplier * (T::one() - n.recovery);
            match n.status {
                RankNameStatus::Alive { curve, clock } => alive.push((curve, clock, loss)),
                RankNameStatus::Defaulted {
                    event,
                    order,
                    settlement,
                } => {
                    if event > m.as_of || settlement < event {
                        return Err(InvalidTerms);
                    }
                    events.push((event, order, settlement, loss));
                }
            }
        }
        events.sort_by_key(|v| (v.0, v.1));
        if events
            .windows(2)
            .any(|w| w[0].0 == w[1].0 && w[0].1 == w[1].1)
        {
            return Err(InvalidTerms);
        }
        let cash = CashflowDiscount::new(discount, m.discount_clock, m.dates.npv_date)?;
        let df = |date| {
            if m.dates.entitled(date) {
                cash.at(date)
            } else {
                Ok(T::zero())
            }
        };
        let (mut prot, mut fee, mut aod) = (T::zero(), T::zero(), T::zero());
        let accr = |p: &FixedCouponPeriod, d: Date| {
            self.accrual_clock.year_fraction(
                p.accrual_start,
                d,
                Some(p.reference_start),
                Some(p.reference_end),
            )
        };
        let maturity = self.periods.last().expect("validated schedule").accrual_end;
        let triggered = events.get(t.rank - 1);
        let mut prob = T::zero();
        if let Some(&(hit, _, settled, loss)) = triggered {
            if hit <= maturity {
                prob = T::one();
            }
            for p in &self.periods {
                if hit > p.accrual_end {
                    fee += df(p.payment_date)? * p.fraction;
                } else if hit >= p.accrual_start {
                    let x = df(settled)?;
                    prot = x * loss;
                    if t.accrual_on_default {
                        aod = x * accr(p, hit);
                    }
                    break;
                } else {
                    break;
                }
            }
        } else {
            let mut cursor = m.as_of;
            let mut path = None;
            let mut origins = Vec::new();
            if maturity > m.as_of {
                if m.max_step_days == 0 {
                    return Err(InvalidTerms);
                }
                for (c, clock, _) in &alive {
                    c.validate_nodes().map_err(|_| InvalidTerms)?;
                    let base = clock.year_fraction(c.reference_date, m.as_of, None, None);
                    if m.as_of < c.reference_date || !base.is_finite() || base < 0. {
                        return Err(InvalidTerms);
                    }
                    origins.push(base);
                }
                path = Some(RankPath::new(
                    t.rank - events.len(),
                    m.surviving_copula,
                    alive.iter().map(|x| x.2).collect(),
                    model,
                )?);
            }
            for p in &self.periods {
                if p.accrual_end <= m.as_of {
                    fee += df(p.payment_date)? * p.fraction;
                    continue;
                }
                let law = path.as_mut().ok_or(InvalidTerms)?;
                let mut advance = |from: Date, to: Date| -> Result<_, DatedNthError> {
                    let times = alive
                        .iter()
                        .map(|(c, dc, _)| {
                            (
                                dc.year_fraction(c.reference_date, from, None, None),
                                dc.year_fraction(c.reference_date, to, None, None),
                            )
                        })
                        .collect::<Vec<_>>();
                    let mut cuts = Vec::new();
                    for ((c, _, _), &(l, h)) in alive.iter().zip(&times) {
                        if !l.is_finite() || !h.is_finite() || l < 0. || h < l {
                            return Err(InvalidTerms);
                        }
                        if h > l {
                            for &knot in &c.pillar_times {
                                if l < knot && knot < h {
                                    cuts.push((knot - l) / (h - l));
                                }
                            }
                        }
                    }
                    Ok(law.advance_partitioned(cuts, |u| {
                        Ok(alive
                            .iter()
                            .zip(&origins)
                            .zip(&times)
                            .map(|(((c, _, _), &origin), &(l, h))| {
                                c.conditional_default_probability(
                                    origin,
                                    if u == 1. { h } else { (h - l).mul_add(u, l) },
                                )
                            })
                            .collect())
                    })?)
                };
                if cursor < p.accrual_start {
                    advance(cursor, p.accrual_start)?;
                    cursor = p.accrual_start;
                }
                while cursor < p.accrual_end {
                    let remaining = i64::from(p.accrual_end.days()) - i64::from(cursor.days());
                    let dt = remaining
                        .min(i64::from(m.max_step_days))
                        .min(i64::from(i32::MAX)) as i32;
                    let end = cursor.add_days(dt);
                    let step = advance(cursor, end)?;
                    let pay = m.default_payment.pay(end)?;
                    if pay < end {
                        return Err(InvalidTerms);
                    }
                    let discount = df(pay)?;
                    prot += discount * step.loss;
                    if t.accrual_on_default {
                        aod += discount * step.increment * accr(p, end);
                    }
                    if end == p.accrual_end {
                        fee += df(p.payment_date)? * step.survival * p.fraction;
                    }
                    prob = step.tail;
                    cursor = end;
                }
            }
        }
        let up = df(t.upfront_date)?;
        let ann = (fee + aod) * t.notional;
        let sign = if t.side == ProtectionSide::Buyer {
            1.
        } else {
            -1.
        };
        let signed = t.notional * sign;
        let v = DatedNthValue {
            protection: signed * prot,
            scheduled_premium: -signed * fee * t.running_spread,
            default_accrual: -signed * aod * t.running_spread,
            upfront: -signed * up * t.upfront_fraction,
            npv: signed * (prot - (fee + aod) * t.running_spread - up * t.upfront_fraction),
            risky_annuity: ann,
            fair_running_spread: ((fee + aod).val() > 0.)
                .then(|| (prot - up * t.upfront_fraction) / (fee + aod)),
            fair_upfront: (up.val() > 0.).then(|| (prot - (fee + aod) * t.running_spread) / up),
            trigger_probability: prob,
        };
        if [
            v.protection,
            v.scheduled_premium,
            v.default_accrual,
            v.upfront,
            v.npv,
            v.risky_annuity,
            v.trigger_probability,
        ]
        .iter()
        .chain(v.fair_running_spread.iter())
        .chain(v.fair_upfront.iter())
        .any(|x| !x.all_lanes_finite())
        {
            return Err(InvalidTerms);
        }
        Ok(v)
    }
}
