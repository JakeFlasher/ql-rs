//! Single-name face-value CDS with dated ACT/360 coupons and ACT/365F curves.
//! The ISDA integration uses piecewise forwards, accrued premium at default,
//! immediate default settlement and the original half-day accrual bias.
mod bootstrap;
pub use bootstrap::*;

use crate::{CreditError, ProtectionSide, SurvivalProbabilityCurve, interval_terms_from_values};
use ql_ad::Real;
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Schedule};

fn days(a: Date, b: Date) -> f64 {
    (i64::from(b.days()) - i64::from(a.days())) as f64
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Coupon {
    start: Date,
    end: Date,
    pay: Date,
    fraction: f64,
}

/// Resolved contractual dates; cash settlement is explicit (not a rolled valuation date).
#[derive(Debug, Clone, PartialEq)]
pub struct DatedCds {
    trade: Date,
    start: Date,
    cash: Date,
    periods: Vec<Coupon>,
    rebate_fraction: f64,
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
            periods.push(Coupon {
                start: w[0],
                end: w[1],
                pay,
                fraction: (days(w[0], w[1]) + f64::from(last)) / 360.,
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
                        / 360.;
                }
            }
        }
        Ok(Self {
            trade: trade_date,
            start: protection_start,
            cash: cash_settlement,
            periods,
            rebate_fraction,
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
    let eval = credit.reference_date;
    let step = Date::from_days(
        eval.days()
            .checked_add(1)
            .ok_or(CreditError::InvalidInput)?,
    )
    .max(cds.start);
    let t = |d| days(eval, d) / 365.;
    let prior = |d| (days(eval, d) - 1.) / 365.;
    let outstanding = |d, s, include| d > s || (include && d == s);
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
            let (h, aod) = interval_terms_from_values([p0, p1, q0, q1, hh], a, b, coupon_origin);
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
    let loss = integrate(prior(step), t(cds.maturity()), 0.)?.0 * (T::one() - recovery);
    let mut premium = T::zero();
    let mut aod = T::zero();
    for p in &cds.periods {
        if outstanding(p.pay, step, include_step_premium) {
            premium += df(t(p.pay))? * credit.survival_probability(prior(p.pay)) * p.fraction;
        }
        if p.end > step {
            aod += integrate(
                prior(p.start.max(step)),
                prior(p.pay),
                prior(p.start) - 0.5 / 365.,
            )?
            .1 * (365. / 360.);
        }
    }
    let cash_df = if outstanding(cds.cash, eval, include_today_cash) {
        Some(df(t(cds.cash))?)
    } else {
        None
    };
    let rebate01 = cash_df.unwrap_or_else(T::zero) * cds.rebate_fraction;
    let annuity = premium + aod;
    let clean = annuity - rebate01;
    let unit = if side == ProtectionSide::Buyer {
        notional
    } else {
        -notional
    };
    let protection = loss * unit;
    let scheduled_premium = -premium * spread * unit;
    let accrual_on_default = -aod * spread * unit;
    let rebate = rebate01 * spread * unit;
    let fee = -cash_df.unwrap_or_else(T::zero) * upfront * unit;
    let npv = protection + scheduled_premium + accrual_on_default + rebate + fee;
    let fair_spread = (clean.val() > 0.).then(|| loss / clean);
    let fair_upfront = cash_df.map(|df| (loss - spread * clean) / df);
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
