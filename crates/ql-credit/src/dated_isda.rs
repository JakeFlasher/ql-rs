//! Single-name face-value CDS with dated ACT/360 or ACT/365F coupons and ACT/365F curves.
//! The ISDA integration uses piecewise forwards, accrued premium at default,
//! immediate default settlement and the original half-day accrual bias.
mod affine;
pub use affine::*;
mod bootstrap;
pub use bootstrap::*;

use crate::{CreditError, ProtectionSide, SurvivalProbabilityCurve, interval_terms_from_values};
use ql_ad::{Real, ScaledJetCoeff as Coeff, TapeScope, sum_products};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, Schedule};

fn days(a: Date, b: Date) -> f64 {
    (i64::from(b.days()) - i64::from(a.days())) as f64
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Coupon {
    pub(crate) start: Date,
    pub(crate) end: Date,
    pub(crate) pay: Date,
    pub(crate) ref_start: Date,
    pub(crate) ref_end: Date,
    pub(crate) fraction: f64,
    pub(crate) day_counter: DayCounter,
    pub(crate) extra_last_day_365: bool,
}

impl Coupon {
    pub(crate) fn accrued_fraction(&self, d: Date) -> f64 {
        if d <= self.start || d > self.pay {
            0.0
        } else {
            let base = self.day_counter.year_fraction(
                self.start,
                d.min(self.end),
                Some(self.ref_start),
                Some(self.ref_end),
            );
            if self.extra_last_day_365 {
                base + 1.0 / 365.0
            } else {
                base
            }
        }
    }
}

/// Resolved contractual dates; cash settlement is explicit (not a rolled valuation date).
#[derive(Debug, Clone, PartialEq)]
pub struct DatedCds {
    pub(crate) trade: Date,
    pub(crate) start: Date,
    pub(crate) cash: Date,
    pub(crate) periods: Vec<Coupon>,
    pub(crate) rebate_fraction: f64,
    pub(crate) basis: f64,
}

impl DatedCds {
    /// Use the schedule boundaries for accrual and protection maturity, and
    /// the payment calendar for the separate coupon payment dates. When
    /// requested, the last coupon includes the accrual end day, including in a
    /// single-coupon contract. Use false for a one-payment QuantLib leg with
    /// ordinary ACT/360 on its first coupon.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        schedule: &Schedule,
        calendar: &BitsetCalendar,
        payment_convention: BusinessDayConvention,
        trade_date: Date,
        protection_start: Date,
        cash_settlement: Date,
        includes_last_day: bool,
        rebates_accrual: bool,
    ) -> Result<Self, CreditError> {
        Self::try_new_with_day_count(
            schedule,
            calendar,
            payment_convention,
            trade_date,
            protection_start,
            cash_settlement,
            includes_last_day,
            rebates_accrual,
            DayCounter::Act360,
        )
    }
    /// Resolve coupon and accrued-premium cash on ACT/360 or ACT/365F.
    /// The credit and funding clocks for the pricing engines remain ACT/365F.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_day_count(
        schedule: &Schedule,
        calendar: &BitsetCalendar,
        payment_convention: BusinessDayConvention,
        trade_date: Date,
        protection_start: Date,
        cash_settlement: Date,
        includes_last_day: bool,
        rebates_accrual: bool,
        coupon_clock: DayCounter,
    ) -> Result<Self, CreditError> {
        let basis = match coupon_clock {
            DayCounter::Act360 => 360.,
            DayCounter::Act365Fixed => 365.,
            _ => return Err(CreditError::InvalidInput),
        };
        let dates = schedule.dates();
        if dates.len() < 2
            || dates.windows(2).any(|w| w[0] >= w[1])
            || protection_start > dates[dates.len() - 1]
            || trade_date > dates[dates.len() - 1]
            || cash_settlement < protection_start
            || cash_settlement < trade_date
        {
            return Err(CreditError::InvalidInput);
        }
        let mut periods = Vec::with_capacity(dates.len() - 1);
        for (i, w) in dates.windows(2).enumerate() {
            let last = includes_last_day && i + 2 == dates.len();
            let pay = calendar
                .try_adjust(w[1], payment_convention)
                .map_err(|_| CreditError::InvalidInput)?;
            if pay <= w[0] || periods.last().is_some_and(|p: &Coupon| p.pay > pay) {
                return Err(CreditError::InvalidInput);
            }
            let (dc, extra_last_day_365) = match (coupon_clock.clone(), last) {
                (DayCounter::Act360, true) => (DayCounter::Act360IncludeLast, false),
                (DayCounter::Act365Fixed, true) => (DayCounter::Act365Fixed, true),
                (other, _) => (other, false),
            };
            periods.push(Coupon {
                start: w[0],
                end: w[1],
                pay,
                ref_start: w[0],
                ref_end: w[1],
                fraction: (days(w[0], w[1]) + f64::from(last)) / basis,
                day_counter: dc,
                extra_last_day_365,
            });
        }
        let mut rebate_fraction = 0.;
        if rebates_accrual && trade_date >= dates[0] {
            let ref_date = Date::from_days(
                trade_date
                    .days()
                    .checked_add(1)
                    .ok_or(CreditError::InvalidInput)?,
            );
            if let Some((i, p)) = periods.iter().enumerate().find(|(_, p)| p.pay >= ref_date) {
                let last = i + 1 == periods.len();
                if p.pay == ref_date {
                    if last {
                        rebate_fraction = p.fraction;
                    }
                } else if ref_date > p.start {
                    rebate_fraction = (days(p.start, ref_date.min(p.end))
                        + f64::from(last && includes_last_day))
                        / basis;
                }
            }
        }
        Ok(Self {
            trade: trade_date,
            start: protection_start,
            cash: cash_settlement,
            periods,
            rebate_fraction,
            basis,
        })
    }

    /// Resolve a dated CDS on arbitrary coupon and last-period day-counters
    /// (e.g. `Thirty360`, `Act360`, `Act360IncludeLast`, `Act365Fixed`, `ActActIsda`),
    /// compatible with [`crate::MidPointCdsEngine`] and [`crate::IntegralCdsEngine`]
    /// (and ISDA when the day counters are ACT/360 or ACT/365F).
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_day_counters(
        schedule: &Schedule,
        calendar: &BitsetCalendar,
        payment_convention: BusinessDayConvention,
        trade_date: Date,
        protection_start: Date,
        cash_settlement: Date,
        rebates_accrual: bool,
        day_counter: DayCounter,
        last_period_day_counter: Option<DayCounter>,
        coupon_tenor: Option<Period>,
    ) -> Result<Self, CreditError> {
        let dates = schedule.dates();
        if dates.len() < 2
            || dates.windows(2).any(|w| w[0] >= w[1])
            || protection_start > dates[dates.len() - 1]
            || trade_date > dates[dates.len() - 1]
            || cash_settlement < protection_start
            || cash_settlement < trade_date
        {
            return Err(CreditError::InvalidInput);
        }
        let refs = if let Some(tenor) = coupon_tenor {
            Some(
                schedule
                    .coupon_reference_periods(tenor)
                    .map_err(|_| CreditError::InvalidInput)?,
            )
        } else {
            None
        };
        let n_coupons = dates.len() - 1;
        let mut periods = Vec::with_capacity(n_coupons);
        for (i, w) in dates.windows(2).enumerate() {
            let pay = calendar
                .try_adjust(w[1], payment_convention)
                .map_err(|_| CreditError::InvalidInput)?;
            if pay <= w[0] || periods.last().is_some_and(|p: &Coupon| p.pay > pay) {
                return Err(CreditError::InvalidInput);
            }
            let (ref_start, ref_end) = refs.as_ref().map_or((w[0], w[1]), |r| r[i]);
            let dc = if i + 1 == n_coupons
                && n_coupons > 1
                && let Some(last_dc) = &last_period_day_counter
            {
                last_dc.clone()
            } else {
                day_counter.clone()
            };
            let fraction = dc.year_fraction(w[0], w[1], Some(ref_start), Some(ref_end));
            if !fraction.is_finite() || fraction < 0.0 {
                return Err(CreditError::InvalidInput);
            }
            periods.push(Coupon {
                start: w[0],
                end: w[1],
                pay,
                ref_start,
                ref_end,
                fraction,
                day_counter: dc,
                extra_last_day_365: false,
            });
        }
        let mut rebate_fraction = 0.0;
        if rebates_accrual && trade_date >= dates[0] {
            let ref_date = Date::from_days(
                trade_date
                    .days()
                    .checked_add(1)
                    .ok_or(CreditError::InvalidInput)?,
            );
            if let Some((i, p)) = periods.iter().enumerate().find(|(_, p)| p.pay >= ref_date) {
                if p.pay == ref_date {
                    if i + 1 == periods.len() {
                        rebate_fraction = p.fraction;
                    }
                } else if ref_date > p.start {
                    rebate_fraction = p.accrued_fraction(ref_date);
                }
            }
        }
        let last_ok = if n_coupons > 1
            && let Some(dc) = &last_period_day_counter
        {
            matches!(
                (&day_counter, dc),
                (
                    DayCounter::Act360 | DayCounter::Act360IncludeLast,
                    DayCounter::Act360 | DayCounter::Act360IncludeLast
                ) | (DayCounter::Act365Fixed, DayCounter::Act365Fixed)
            )
        } else {
            true
        };
        let basis = if last_ok {
            match day_counter {
                DayCounter::Act360 | DayCounter::Act360IncludeLast => 360.0,
                DayCounter::Act365Fixed => 365.0,
                _ => f64::NAN,
            }
        } else {
            f64::NAN
        };
        Ok(Self {
            trade: trade_date,
            start: protection_start,
            cash: cash_settlement,
            periods,
            rebate_fraction,
            basis,
        })
    }
    pub fn trade_date(&self) -> Date {
        self.trade
    }
    pub fn protection_start(&self) -> Date {
        self.start
    }
    pub fn cash_settlement(&self) -> Date {
        self.cash
    }
    pub fn maturity(&self) -> Date {
        self.periods[self.periods.len() - 1].end
    }
    pub fn latest_payment_date(&self) -> Date {
        self.periods[self.periods.len() - 1].pay
    }
    pub fn first_payment_date(&self) -> Date {
        self.periods[0].pay
    }
    pub(crate) fn option_coupons(&self) -> impl Iterator<Item = (Date, Date, Date, f64)> + '_ {
        self.periods
            .iter()
            .map(|p| (p.start, p.end, p.pay, p.fraction))
    }
    pub(crate) fn option_rebate_fraction(&self) -> f64 {
        self.rebate_fraction
    }
    pub(crate) fn coupon_basis(&self) -> f64 {
        self.basis
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum IsdaDiscount<T: Real = f64> {
    Flat(FlatForwardCurve<T>),
    /// All node times must use ACT/365 Fixed from the curve reference date.
    LogLinear(DiscountCurve<T>),
}
impl<T: Real> IsdaDiscount<T> {
    pub fn reference_date(&self) -> Date {
        match self {
            Self::Flat(c) => c.reference_date,
            Self::LogLinear(c) => c.reference_date,
        }
    }
    pub fn map<U: Real>(&self, mut f: impl FnMut(T) -> U) -> IsdaDiscount<U> {
        match self {
            Self::Flat(c) => IsdaDiscount::Flat(FlatForwardCurve::with_day_counter(
                c.reference_date,
                f(c.rate),
                c.day_counter.clone(),
            )),
            Self::LogLinear(c) => IsdaDiscount::LogLinear(DiscountCurve {
                reference_date: c.reference_date,
                times: c.times.clone(),
                discounts: c.discounts.iter().copied().map(f).collect(),
            }),
        }
    }
    pub fn discount_factor(&self, t: f64) -> T {
        match self {
            Self::Flat(c) => c.discount_factor(t),
            Self::LogLinear(c) => c.discount_factor(t),
        }
    }
    pub(crate) fn knots(&self) -> &[f64] {
        match self {
            Self::Flat(_) => &[],
            Self::LogLinear(c) => &c.times,
        }
    }
    pub(crate) fn valid(&self) -> bool {
        match self {
            Self::Flat(c) => c.rate.all_lanes_finite() && c.day_counter == DayCounter::Act365Fixed,
            Self::LogLinear(c) => {
                valid_times(&c.times)
                    && c.discounts.len() == c.times.len()
                    && c.discounts
                        .iter()
                        .all(|d| d.all_lanes_finite() && d.val() > 0.)
            }
        }
    }
}

impl<T: Real> YieldTermStructure<T> for IsdaDiscount<T> {
    fn reference_date(&self) -> Date {
        Self::reference_date(self)
    }

    fn discount_factor(&self, t: f64) -> T {
        Self::discount_factor(self, t)
    }

    fn zero_rate(&self, t: f64) -> T {
        match self {
            Self::Flat(c) => c.zero_rate(t),
            Self::LogLinear(c) => c.zero_rate(t),
        }
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        match self {
            Self::Flat(c) => c.instantaneous_forward(t),
            Self::LogLinear(c) => c.instantaneous_forward(t),
        }
    }

    fn integration_knots(&self) -> &[f64] {
        self.knots()
    }
}
fn valid_times(ts: &[f64]) -> bool {
    !ts.is_empty()
        && ts.iter().all(|&x| x > 0. && x.is_finite())
        && ts.windows(2).all(|w| w[0] < w[1])
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedCdsValue<T: Real = f64> {
    /// Leg PVs are signed from the queried protection side, in currency.
    pub protection: T,
    pub scheduled_premium: T,
    pub accrual_on_default: T,
    pub rebate: T,
    pub upfront: T,
    pub npv: T,
    /// PV per unit notional and unit running spread, before the rebate.
    pub risky_annuity: T,
    pub clean_annuity: T,
    /// Fractional par running spread (zero-upfront par instrument).
    pub fair_spread: Option<T>,
    /// Fractional clean upfront, unavailable after cash settlement.
    pub fair_upfront: Option<T>,
}

#[allow(clippy::too_many_arguments)]
pub fn price_dated_isda_cds<T: Real>(
    cds: &DatedCds,
    side: ProtectionSide,
    notional: f64,
    spread: T,
    upfront: T,
    recovery: T,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
) -> Result<DatedCdsValue<T>, CreditError> {
    price_dated_isda_cds_with_settlement_flows(
        cds, side, notional, spread, upfront, recovery, discount, credit, false,
    )
}

/// As in QuantLib's includeSettlementDateFlows setting, the flag affects both
/// step-in-date premium payments and valuation-date upfront/rebate payments.
#[allow(clippy::too_many_arguments)]
pub fn price_dated_isda_cds_with_settlement_flows<T: Real>(
    cds: &DatedCds,
    side: ProtectionSide,
    notional: f64,
    spread: T,
    upfront: T,
    recovery: T,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
    include_settlement_flows: bool,
) -> Result<DatedCdsValue<T>, CreditError> {
    price_dated_isda_cds_flags(
        cds,
        side,
        notional,
        spread,
        upfront,
        recovery,
        discount,
        credit,
        include_settlement_flows,
        include_settlement_flows,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn price_dated_isda_cds_flags<T: Real>(
    cds: &DatedCds,
    side: ProtectionSide,
    notional: f64,
    spread: T,
    upfront: T,
    recovery: T,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
    include_step_premium: bool,
    include_today_cash: bool,
) -> Result<DatedCdsValue<T>, CreditError> {
    TapeScope::rollback_on_err(|| {
        if !discount.valid()
            || !valid_times(&credit.pillar_times)
            || credit.pillar_times.len() != credit.hazard_rates.len()
            || credit
                .hazard_rates
                .iter()
                .any(|h| !h.all_lanes_finite() || h.val() < 0.)
            || credit.reference_date != discount.reference_date()
            || !notional.is_finite()
            || notional <= 0.
            || !spread.all_lanes_finite()
            || spread.val() < 0.
            || !upfront.all_lanes_finite()
            || !recovery.all_lanes_finite()
            || !(0.0..=1.0).contains(&recovery.val())
        {
            return Err(CreditError::InvalidInput);
        }
        let df = |x| {
            let p = discount.discount_factor(x);
            if !p.all_lanes_finite() || p.val() <= 0. {
                Err(CreditError::InvalidInput)
            } else {
                Ok(p)
            }
        };
        let mut knots = Vec::with_capacity(discount.knots().len() + credit.pillar_times.len());
        knots.extend_from_slice(discount.knots());
        knots.extend_from_slice(&credit.pillar_times);
        knots.sort_unstable_by(f64::total_cmp);
        knots.dedup();
        let integrate = |start: f64, end: f64, coupon_origin: f64| -> Result<(T, T), CreditError> {
            let (mut mass, mut accrual) = (T::zero(), T::zero());
            if end <= start {
                return Ok((mass, accrual));
            }
            let interior =
                &knots[knots.partition_point(|&x| x <= start)..knots.partition_point(|&x| x < end)];
            let mut a = start;
            let (mut p0, mut q0) = (df(a)?, credit.survival_probability(a));
            for b in interior.iter().copied().chain(std::iter::once(end)) {
                let (p1, q1) = (df(b)?, credit.survival_probability(b));
                let hh = credit.hazard_rate(b) * (b - a);
                let (h, aod) =
                    interval_terms_from_values([p0, p1, q0, q1, hh], a, b, coupon_origin);
                mass += h;
                accrual += aod;
                a = b;
                p0 = p1;
                q0 = q1;
            }
            if mass.all_lanes_finite() && accrual.all_lanes_finite() {
                Ok((mass, accrual))
            } else {
                Err(CreditError::InvalidInput)
            }
        };
        cds.isda_legs::<T, CreditError>(
            credit.reference_date,
            include_step_premium,
            include_today_cash,
            |pay, life, frac| Ok(df(pay)? * credit.survival_probability(life) * frac),
            |a, b, o| {
                let (m, t) = integrate(a, b, o.unwrap_or(0.))?;
                Ok(if o.is_some() { t } else { m })
            },
            df,
        )?
        .settle(
            side,
            notional,
            spread,
            upfront,
            recovery,
            cds.rebate_fraction,
            Coeff::from_f64(1.),
        )
    })
}

impl DatedCds {
    // Relative times on the ISDA credit/funding clock. In particular payment
    // survival ends on its prior day; the integration of accrued premium uses
    // the half-day offset, not the physical continuous-accrual convention.
    fn isda_legs<T: Real, E: From<CreditError>>(
        &self,
        eval: Date,
        include_step_premium: bool,
        include_today_cash: bool,
        mut scheduled: impl FnMut(f64, f64, f64) -> Result<T, E>,
        mut integrate: impl FnMut(f64, f64, Option<f64>) -> Result<T, E>,
        mut cash: impl FnMut(f64) -> Result<T, E>,
    ) -> Result<CdsLegs<T>, E> {
        if !self.basis.is_finite() {
            return Err(CreditError::InvalidInput.into());
        }
        let step = Date::from_days(
            eval.days()
                .checked_add(1)
                .ok_or(CreditError::InvalidInput)?,
        )
        .max(self.start);
        let t = |d| days(eval, d) / 365.;
        let prior = |d| (days(eval, d) - 1.) / 365.;
        let outstanding = |d, s, include| d > s || (include && d == s);
        let mass = integrate(prior(step), t(self.maturity()), None)?;
        let mut premium = T::zero();
        let mut aod = T::zero();
        for p in &self.periods {
            if outstanding(p.pay, step, include_step_premium) {
                premium += scheduled(t(p.pay), prior(p.pay), p.fraction)?;
            }
            if p.end > step {
                aod += integrate(
                    prior(p.start.max(step)),
                    prior(p.pay),
                    Some(prior(p.start) - 0.5 / 365.),
                )? * (365. / self.basis);
            }
        }
        let cash_df = if outstanding(self.cash, eval, include_today_cash) {
            Some(cash(t(self.cash))?)
        } else {
            None
        };
        Ok(CdsLegs {
            mass,
            premium,
            aod,
            cash_df,
        })
    }
}

/// Unsigned cash measures in one common normalization before contractual amounts. Price the original
/// signed cash together; netting rounded currency reports can lose the entire mark.
struct CdsLegs<T> {
    mass: T,
    premium: T,
    aod: T,
    cash_df: Option<T>,
}
fn normalizer<T: Real>(d: T) -> Coeff {
    Coeff::from_f64(1.).scale_exp2(-Coeff::from_f64(d.val()).exp2)
}
impl<T: Real> CdsLegs<T> {
    #[allow(clippy::too_many_arguments)]
    fn settle(
        self,
        side: ProtectionSide,
        notional: f64,
        spread: T,
        upfront: T,
        recovery: T,
        rebate_fraction: f64,
        to_unit: Coeff,
    ) -> Result<DatedCdsValue<T>, CreditError> {
        let Self {
            mass,
            premium,
            aod,
            cash_df,
        } = self;
        let u = Coeff::from_f64(if side == ProtectionSide::Buyer {
            notional
        } else {
            -notional
        }) * to_unit;
        let w = Coeff::from_f64(1.);
        let one = T::one();
        let df = cash_df.unwrap_or_else(T::zero);
        let rebate_rate = T::from_f64(rebate_fraction);
        let loss = |k| sum_products(&[(k, [mass, one]), (-k, [mass, recovery])]);
        let risk = [
            (w, [mass, one, one]),
            (-w, [mass, recovery, one]),
            (-w, [premium, spread, one]),
            (-w, [aod, spread, one]),
            (w, [df, spread, rebate_rate]),
        ];
        let mut flows = [(Coeff::ZERO, [one; 3]); 6];
        flows[..5].copy_from_slice(&risk);
        flows[5] = (-w, [df, upfront, one]);
        let npv = sum_products(&flows.map(|(k, f)| (k * u, f)));
        let protection = loss(u);
        let scheduled_premium = sum_products(&[(-u, [premium, spread])]);
        let accrual_on_default = sum_products(&[(-u, [aod, spread])]);
        let rebate = sum_products(&[(u, [df, spread, rebate_rate])]);
        let fee = sum_products(&[(-u, [df, upfront])]);
        let annuity = sum_products(&[(to_unit, [premium]), (to_unit, [aod])]);
        let terms = [
            (w, [premium, one]),
            (w, [aod, one]),
            (-w, [df, rebate_rate]),
        ];
        let scaled_clean = sum_products(&terms);
        let clean = sum_products(&terms.map(|(k, f)| (k * to_unit, f)));
        let fair_spread = (scaled_clean.val() > 0.).then(|| {
            let m = normalizer(scaled_clean);
            loss(m) / sum_products(&[(m, [scaled_clean])])
        });
        let fair_upfront = cash_df.map(|d| {
            let m = normalizer(d);
            sum_products(&risk.map(|(k, f)| (k * m, f))) / sum_products(&[(m, [d])])
        });
        if [
            protection,
            scheduled_premium,
            accrual_on_default,
            rebate,
            fee,
            npv,
            annuity,
            clean,
        ]
        .iter()
        .any(|v| !v.all_lanes_finite())
            || fair_spread
                .into_iter()
                .chain(fair_upfront)
                .any(|x| !x.all_lanes_finite())
        {
            return Err(CreditError::InvalidInput);
        }
        Ok(DatedCdsValue {
            protection,
            scheduled_premium,
            accrual_on_default,
            rebate,
            upfront: fee,
            npv,
            risky_annuity: annuity,
            clean_annuity: clean,
            fair_spread,
            fair_upfront,
        })
    }
}
