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
            let mut cash = RankCash::new(self, discount, m.discount_clock, m.dates)?;
            let maturity = self.periods.last().expect("validated schedule").accrual_end;
            let mut prob = T::zero();
            if let Some(&(hit, _, settlement, loss)) = events.get(t.rank - 1) {
                prob = cash.observed_hit(hit, settlement, loss)?.0;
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
                        cash.coupon(p, T::one())?;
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
                        cash.hit(p, end, pay, step.increment, step.loss)?;
                        if end == p.accrual_end {
                            cash.coupon(p, step.survival)?;
                        }
                        prob = step.tail;
                        cursor = end;
                    }
                }
            }
            cash.finish(prob)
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
            let (p, df) = cash.observed_hit(hit.event, hit.settlement, 0.)?;
            scaled_add(
                &mut protection,
                Scaled::from_f64(hit.loss_given_default),
                claim_multipliers[hit.issuer],
                df,
            );
            return cash.finish_sampled(p, protection);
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
                        scaled_add(
                            &mut protection,
                            distribution.marked_amount(start + i),
                            claim_multipliers[e.issuer],
                            df,
                        );
                    }
                }
            }
            let (tail, surv) = distribution
                .probabilities(cp.accrual_end)
                .map_err(|_| InvalidTerms)?;
            cash.coupon(cp, surv)?;
            p_hit = tail;
        }
        cash.finish_sampled(p_hit, protection)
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
    fn observed_hit(
        &mut self,
        event: Date,
        settlement: Date,
        loss: T,
    ) -> Result<(T, T), DatedNthError> {
        let mut df = T::zero();
        for p in &self.trade.periods {
            if event > p.accrual_end {
                self.coupon(p, T::one())?;
            } else if event >= p.accrual_start {
                df = self.hit(p, event, settlement, T::one(), loss)?;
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
    fn finish(self, prob: T) -> Result<DatedNthValue<T>, DatedNthError> {
        let t = self.trade.terms;
        let up = self.df(t.upfront_date)?;
        let (fee, prot, aod) = (self.fee, self.prot, self.aod);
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
            return Err(DatedNthError::InvalidTerms);
        }
        Ok(v)
    }
}

// Positive discounted claim sums are separate from coupon/fee cash. Scaling
// each operand first also covers a huge claim multiplied by a tiny discount.
fn scaled_mul(a: Scaled, b: f64) -> Scaled {
    let b = Scaled::from_f64(b);
    let hi = a.hi * b.hi;
    Scaled::from_dd_exp2(hi, a.hi.mul_add(b.hi, -hi) + a.lo * b.hi, a.exp2 + b.exp2)
}
fn scaled_div(a: Scaled, b: f64) -> f64 {
    let b = Scaled::from_f64(b);
    let hi = a.hi / b.hi;
    Scaled::from_dd_exp2(
        hi,
        ((-hi).mul_add(b.hi, a.hi) + a.lo) / b.hi,
        a.exp2 - b.exp2,
    )
    .to_f64()
}
fn scaled_add(total: &mut Scaled, mark: Scaled, claim: f64, df: f64) {
    let mut x = scaled_mul(scaled_mul(mark, claim), df);
    if x.is_zero() {
        return;
    }
    if total.is_zero() {
        *total = x;
        return;
    }
    if total.exp2 < x.exp2 {
        std::mem::swap(total, &mut x);
    }
    let ratio = 2_f64.powi((x.exp2 - total.exp2) as i32);
    let y = x.hi * ratio;
    let h = total.hi + y;
    let e = if total.hi >= y {
        (total.hi - h) + y
    } else {
        (y - h) + total.hi
    };
    *total = Scaled::from_dd_exp2(h, e + total.lo + x.lo * ratio, total.exp2);
}
impl<D: YieldTermStructure<f64> + ?Sized> RankCash<'_, f64, D> {
    fn finish_sampled(
        mut self,
        prob: f64,
        protection: Scaled,
    ) -> Result<DatedNthValue, DatedNthError> {
        let unit = protection.to_f64();
        if unit.is_normal() || protection.is_zero() {
            self.prot = unit;
            return self.finish(prob);
        }
        // A per-unit loss may round to zero even with finite cash or a
        // meaningful fair running rate. Preserve the separate binary exponent
        // until multiplication by face or division by the quoted sensitivity.
        let t = self.trade.terms;
        let ann = self.fee + self.aod;
        let up = self.df(t.upfront_date)?;
        let mut v = self.finish(prob)?;
        let pv = scaled_mul(protection, t.notional).to_f64();
        v.protection = if t.side == ProtectionSide::Buyer {
            pv
        } else {
            -pv
        };
        v.npv += v.protection;
        if let Some(q) = v.fair_running_spread.as_mut() {
            *q += scaled_div(protection, ann);
        }
        if let Some(q) = v.fair_upfront.as_mut() {
            *q += scaled_div(protection, up);
        }
        if !v.protection.is_finite()
            || !v.npv.is_finite()
            || v.fair_running_spread
                .iter()
                .chain(v.fair_upfront.iter())
                .any(|q| !q.is_finite())
        {
            Err(DatedNthError::InvalidTerms)
        } else {
            Ok(v)
        }
    }
}
