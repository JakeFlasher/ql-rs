//! Dated basket protection on the kth default. Future dependence is the
//! supplied valuation-date law of the surviving names, not an implicit update
//! of a pre-default factor distribution.
use crate::{
    BespokeCopulaError, DatedSpotRankPanel, FactorCopulaFamily, MoRankSettlement, ProtectionSide,
    RankDefaultModel, SpotRankTie, SurvivalProbabilityCurve, bespoke_copula::RankPath,
};
use ql_ad::{Real, ScaledJetCoeff as Scaled, TapeScope};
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
/// Settlement and discounting of a contract on an existing dated spot panel.
#[derive(Clone, Copy, Debug)]
pub struct SpotRankMarket<'a> {
    pub dates: SwapValuationDates,
    pub discount_clock: &'a DayCounter,
    pub default_payment: SwapPayment<'a>,
    pub tie: SpotRankTie,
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
        TapeScope::rollback_on_err(|| {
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
        TapeScope::rollback_on_err(|| {
            use DatedNthError::InvalidTerms;
            let t = self.terms;
            if t.rank > names.len() || !m.dates.valid(m.as_of, discount.reference_date()) {
                return Err(InvalidTerms);
            }
            let mut events = Vec::new();
            let mut alive = Vec::new();
            let unit = Scaled::from_f64(1.);
            for n in names {
                if !n.recovery.all_lanes_finite()
                    || !(0. ..=1.).contains(&n.recovery.val())
                    || !n.claim_multiplier.all_lanes_finite()
                    || n.claim_multiplier.val() < 0.
                {
                    return Err(InvalidTerms);
                }
                match n.status {
                    RankNameStatus::Alive { curve, clock } => {
                        alive.push((curve, clock, n.claim_multiplier, T::one() - n.recovery))
                    }
                    RankNameStatus::Defaulted {
                        event,
                        order,
                        settlement,
                    } => {
                        if event > m.as_of || settlement < event {
                            return Err(InvalidTerms);
                        }
                        events.push((event, order, settlement, n));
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
            let mut cash = RankCash::new(self, discount, m.discount_clock, m.dates)?;
            let maturity = self.periods.last().expect("validated schedule").accrual_end;
            let mut prob = T::zero();
            let mut mark_scale = unit;
            if let Some(&(hit, _, settlement, name)) = events.get(t.rank - 1) {
                let (p, df) = cash.observed_hit(hit, settlement)?;
                return cash.finish(
                    p,
                    unit,
                    [name.claim_multiplier, T::one() - name.recovery, df],
                );
            } else {
                let mut cursor = m.as_of;
                let mut path = None;
                let mut origins = Vec::new();
                if maturity > m.as_of {
                    if m.max_step_days == 0 {
                        return Err(InvalidTerms);
                    }
                    for (c, clock, _, _) in &alive {
                        c.validate_nodes().map_err(|_| InvalidTerms)?;
                        let base = clock.year_fraction(c.reference_date, m.as_of, None, None);
                        if m.as_of < c.reference_date || !base.is_finite() || base < 0. {
                            return Err(InvalidTerms);
                        }
                        origins.push(base);
                    }
                    // Preserve tiny marked losses through the rank recursion.
                    // A common binary scale leaves both probabilities and ties intact.
                    let mut largest = 0_f64;
                    let mut tiny = false;
                    for &(_, _, claim, lgd) in &alive {
                        let amount = claim.val() * lgd.val();
                        largest = largest.max(amount);
                        tiny |= claim.val() > 0. && lgd.val() > 0. && amount < f64::MIN_POSITIVE;
                    }
                    if tiny {
                        let shift = (1023 - Scaled::from_f64(largest).exp2).clamp(0, 128);
                        mark_scale = unit.scale_exp2(shift);
                    }
                    let marks = alive
                        .iter()
                        .map(|&(_, _, claim, lgd)| {
                            if mark_scale == unit {
                                claim * lgd
                            } else {
                                T::sum_products(&[(mark_scale, [claim, lgd])])
                            }
                        })
                        .collect();
                    path = Some(RankPath::new(
                        t.rank - events.len(),
                        m.surviving_copula,
                        marks,
                        model,
                    )?);
                }
                for p in &self.periods {
                    if p.accrual_end <= m.as_of {
                        cash.coupon(p, T::one())?;
                        continue;
                    }
                    let law = path.as_mut().ok_or(InvalidTerms)?;
                    let mut advance = |from: Date, to: Date| -> Result<_, DatedNthError> {
                        let times = alive
                            .iter()
                            .map(|(c, dc, _, _)| {
                                (
                                    dc.year_fraction(c.reference_date, from, None, None),
                                    dc.year_fraction(c.reference_date, to, None, None),
                                )
                            })
                            .collect::<Vec<_>>();
                        let mut cuts = Vec::new();
                        for ((c, _, _, _), &(l, h)) in alive.iter().zip(&times) {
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
                                .map(|(((c, _, _, _), &origin), &(l, h))| {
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
                        cash.hit(p, end, pay, step.increment, step.loss)?;
                        if end == p.accrual_end {
                            cash.coupon(p, step.survival)?;
                        }
                        prob = step.tail;
                        cursor = end;
                    }
                }
            }
            let prot = cash.prot;
            cash.finish(prob, unit / mark_scale, [prot, T::one(), T::one()])
        })
    }
}

impl DatedNthDefault<f64> {
    /// Prices the original kth default using the panel's marked survivors and
    /// published history. A future trigger pays on its crossing date (the end
    /// of its calendar day) with contractual settlement lag, not a grid date.
    pub fn price_spot<D: YieldTermStructure<f64> + ?Sized>(
        &self,
        panel: &DatedSpotRankPanel,
        claim_multipliers: &[f64],
        m: SpotRankMarket<'_>,
        discount: &D,
    ) -> Result<DatedNthValue, DatedNthError> {
        use DatedNthError::InvalidTerms;
        let as_of = panel.as_of();
        let k = self.terms.rank;
        if k > panel.name_count()
            || claim_multipliers.len() != panel.name_count()
            || claim_multipliers.iter().any(|&v| !v.is_finite() || v < 0.)
            || !m.dates.valid(as_of, discount.reference_date())
        {
            return Err(InvalidTerms);
        }
        let mut cash = RankCash::new(self, discount, m.discount_clock, m.dates)?;
        let mut protection = Scaled::ZERO;
        if let Some(hit) = panel.observed().get(k - 1) {
            let (p, df) = cash.observed_hit(hit.event, hit.settlement)?;
            protection =
                Scaled::from_f64(hit.loss_given_default) * claim_multipliers[hit.issuer] * df;
            return cash.finish(p, protection, [1.; 3]);
        }
        let maturity = self.periods.last().expect("validated schedule").accrual_end;
        if maturity > panel.horizon() {
            return Err(InvalidTerms);
        }
        let distribution = panel
            .additional_rank(k - panel.observed().len(), m.tie)
            .map_err(|_| InvalidTerms)?;
        let events = distribution.events();
        let mut cursor = 0;
        let mut p_hit = 0.;
        for cp in &self.periods {
            if cp.accrual_end <= as_of {
                cash.coupon(cp, 1.)?;
                continue;
            }
            // Events through a forward start knock out the coupon without a
            // protection payment. After start each winning event belongs to
            // exactly one (accrual_start, accrual_end] period.
            while cursor < events.len() && events[cursor].date <= cp.accrual_end {
                let date = events[cursor].date;
                let start = cursor;
                let mut dp = 0.;
                while cursor < events.len() && events[cursor].date == date {
                    dp += events[cursor].probability;
                    cursor += 1;
                }
                if date > cp.accrual_start {
                    let df = cash.hit(cp, date, m.default_payment.pay(date)?, dp, 0.)?;
                    for (i, e) in events[start..cursor].iter().enumerate() {
                        protection = protection
                            + distribution.marked_amount(start + i)
                                * claim_multipliers[e.issuer]
                                * df;
                    }
                }
            }
            let (tail, surv) = distribution
                .probabilities(cp.accrual_end)
                .map_err(|_| InvalidTerms)?;
            cash.coupon(cp, surv)?;
            p_hit = tail;
        }
        cash.finish(p_hit, protection, [1.; 3])
    }
}

struct RankCash<'a, T: Real, D: ?Sized> {
    trade: &'a DatedNthDefault<T>,
    discount: CashflowDiscount<'a, T, D>,
    dates: SwapValuationDates,
    prot: T,
    fee: T,
    aod: T,
}
impl<'a, T: Real, D: YieldTermStructure<T> + ?Sized> RankCash<'a, T, D> {
    fn new(
        trade: &'a DatedNthDefault<T>,
        discount: &'a D,
        clock: &'a DayCounter,
        dates: SwapValuationDates,
    ) -> Result<Self, DatedNthError> {
        Ok(Self {
            trade,
            discount: CashflowDiscount::new(discount, clock, dates.npv_date)?,
            dates,
            prot: T::zero(),
            fee: T::zero(),
            aod: T::zero(),
        })
    }
    fn df(&self, date: Date) -> Result<T, DatedNthError> {
        if self.dates.entitled(date) {
            Ok(self.discount.at(date)?)
        } else {
            Ok(T::zero())
        }
    }
    fn coupon(&mut self, cp: &FixedCouponPeriod, survival: T) -> Result<(), DatedNthError> {
        self.fee += self.df(cp.payment_date)? * survival * cp.fraction;
        Ok(())
    }
    fn hit(
        &mut self,
        cp: &FixedCouponPeriod,
        event: Date,
        settlement: Date,
        increment: T,
        loss: T,
    ) -> Result<T, DatedNthError> {
        if settlement < event {
            return Err(DatedNthError::InvalidTerms);
        }
        let x = self.df(settlement)?;
        self.prot += x * loss;
        if self.trade.terms.accrual_on_default {
            let accrued = self.trade.accrual_clock.year_fraction(
                cp.accrual_start,
                event,
                Some(cp.reference_start),
                Some(cp.reference_end),
            );
            self.aod += x * increment * accrued;
        }
        Ok(x)
    }
    fn observed_hit(&mut self, event: Date, settlement: Date) -> Result<(T, T), DatedNthError> {
        let mut df = T::zero();
        for p in &self.trade.periods {
            if event > p.accrual_end {
                self.coupon(p, T::one())?;
            } else if event > p.accrual_start {
                df = self.hit(p, event, settlement, T::one(), T::zero())?;
                break;
            } else {
                break;
            }
        }
        Ok((
            if event
                <= self
                    .trade
                    .periods
                    .last()
                    .expect("validated schedule")
                    .accrual_end
            {
                T::one()
            } else {
                T::zero()
            },
            df,
        ))
    }
    // Keep the claim, notional and quote denominators separate until the
    // requested output is formed. A unit claim may not fit in a scalar.
    fn finish(
        self,
        prob: T,
        amount: Scaled,
        factors: [T; 3],
    ) -> Result<DatedNthValue<T>, DatedNthError> {
        let t = self.trade.terms;
        let up = self.df(t.upfront_date)?;
        let signed = if t.side == ProtectionSide::Buyer {
            t.notional
        } else {
            -t.notional
        };
        let [claim, lgd, df] = factors;
        let unit = Scaled::from_f64(1.);
        let one = T::one();
        let ann = self.fee + self.aod;
        let spread = t.running_spread;
        let upfront = t.upfront_fraction;
        let premium = |x, y| T::sum_products(&[(-unit, [signed, x, y])]);
        let quote = |den: T, base: T, rate: T| {
            let k = unit / den.val();
            T::sum_products(&[(amount * k, factors), (-k, [base, rate, one])])
                / T::sum_products(&[(k, [den])])
        };
        let protection = (amount, [signed, claim, lgd, df]);
        let v = DatedNthValue {
            protection: T::sum_products(&[protection]),
            scheduled_premium: premium(self.fee, spread),
            default_accrual: premium(self.aod, spread),
            upfront: premium(up, upfront),
            npv: T::sum_products(&[
                protection,
                (-unit, [signed, self.fee, spread, one]),
                (-unit, [signed, self.aod, spread, one]),
                (-unit, [signed, up, upfront, one]),
            ]),
            risky_annuity: T::sum_products(&[
                (unit, [t.notional, self.fee]),
                (unit, [t.notional, self.aod]),
            ]),
            fair_running_spread: (ann.val() > 0.).then(|| quote(ann, up, upfront)),
            fair_upfront: (up.val() > 0.).then(|| quote(up, ann, spread)),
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
            return Err(DatedNthError::InvalidTerms);
        }
        Ok(v)
    }
}
