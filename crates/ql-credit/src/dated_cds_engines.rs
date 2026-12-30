//! Dated CDS pricing engines (`MidPointCdsEngine`, `IntegralCdsEngine` matching QuantLib
//! `156c70ecb` `#3076`) and multi-trait `PiecewiseDefaultCurve<T>` bootstrap with exact
//! `Dual` / `Dual2` / `TapeVar` implicit-function sensitivities.

use crate::credit_curves::{DefaultDensityInterpolation, DensityGrid};
use crate::dated_affine_survival::weighted_exp;
use crate::dated_isda::{
    CdsLegs, DatedCds, DatedCdsValue, IsdaDiscount, price_dated_isda_cds_flags,
};
use crate::{
    CreditError, DefaultProbabilityTermStructure, ProtectionSide, SurvivalProbabilityCurve,
};
use nalgebra::DMatrix;
use ql_ad::{Dual, Real, ScaledJetCoeff, TapeScope};
use ql_curves::{DiscountCurve, SwapValuationDates, YieldTermStructure};
use ql_math::brent_solve;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, cds_maturity,
};
use std::sync::Arc;

/// Alias for [`ProtectionSide`] on dated single-name CDS contracts.
pub type CdsSide = ProtectionSide;

/// Pricing parameters for [`MidPointCdsEngine`] and [`IntegralCdsEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCdsPricingSpec<T: Real = f64> {
    pub evaluation_date: Date,
    pub side: ProtectionSide,
    pub notional: f64,
    pub running_spread: T,
    pub upfront: Option<T>,
    pub recovery_rate: T,
    pub settles_accrual: bool,
    pub pays_at_default_time: bool,
}

impl<T: Real> DatedCdsPricingSpec<T> {
    pub fn standard(
        evaluation_date: Date,
        side: ProtectionSide,
        notional: f64,
        running_spread: T,
        recovery_rate: T,
    ) -> Self {
        Self {
            evaluation_date,
            side,
            notional,
            running_spread,
            upfront: None,
            recovery_rate,
            settles_accrual: true,
            pays_at_default_time: true,
        }
    }

    pub fn with_upfront(mut self, upfront: T) -> Self {
        self.upfront = Some(upfront);
        self
    }

    pub fn with_accrual_settlement(mut self, settles_accrual: bool) -> Self {
        self.settles_accrual = settles_accrual;
        self
    }

    pub fn with_payment_timing(mut self, pays_at_default_time: bool) -> Self {
        self.pays_at_default_time = pays_at_default_time;
        self
    }
}

/// Complete leg and par-quote breakdown matching `QuantLib::CreditDefaultSwap::results`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCdsEngineResult<T: Real = f64> {
    pub npv: T,
    pub default_leg_npv: T,
    pub coupon_leg_npv: T,
    pub scheduled_premium_npv: T,
    pub accrual_on_default_npv: T,
    pub upfront_npv: T,
    pub accrual_rebate_npv: T,
    /// Unsigned risky annuity per unit notional and unit running spread (`scheduled + accrual_on_default`).
    pub risky_annuity: T,
    /// Unsigned clean annuity per unit notional and unit running spread (`risky_annuity - rebate`).
    pub clean_annuity: T,
    pub fair_spread: Option<T>,
    pub fair_upfront: Option<T>,
    pub coupon_leg_bps: Option<T>,
    pub upfront_bps: Option<T>,
}

impl<T: Real> DatedCdsEngineResult<T> {
    pub fn to_dated_cds_value(self) -> DatedCdsValue<T> {
        DatedCdsValue {
            protection: self.default_leg_npv,
            scheduled_premium: self.scheduled_premium_npv,
            accrual_on_default: self.accrual_on_default_npv,
            rebate: self.accrual_rebate_npv,
            upfront: self.upfront_npv,
            npv: self.npv,
            risky_annuity: self.risky_annuity,
            clean_annuity: self.clean_annuity,
            fair_spread: self.fair_spread,
            fair_upfront: self.fair_upfront,
        }
    }
}

#[inline]
fn cashflow_has_occurred(
    cf_date: Date,
    ref_date: Date,
    today: Date,
    include_settlement_date_flows: Option<bool>,
    include_todays_cash_flows: Option<bool>,
) -> bool {
    if cf_date > ref_date {
        return false;
    }
    if cf_date < ref_date {
        return true;
    }
    let eff_include = if ref_date == today && include_todays_cash_flows.is_some() {
        include_todays_cash_flows
    } else {
        include_settlement_date_flows
    };
    !eff_include.unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
fn discrete_cds_core<S: Real>(
    cds: &DatedCds,
    spec: &DatedCdsPricingSpec<S>,
    integration_step: Option<Period>,
    settlement_date: Date,
    include_settlement_date_flows: Option<bool>,
    include_todays_cash_flows: Option<bool>,
    mut discount_at: impl FnMut(Date) -> Result<S, CreditError>,
    mut survival_at: impl FnMut(Date) -> Result<S, CreditError>,
    mut default_prob: impl FnMut(Date, Date) -> Result<S, CreditError>,
) -> Result<DatedCdsEngineResult<S>, CreditError> {
    let DatedCdsPricingSpec {
        evaluation_date: today,
        side,
        notional,
        running_spread,
        upfront,
        recovery_rate,
        settles_accrual,
        pays_at_default_time,
    } = *spec;
    if integration_step.is_some_and(|step| {
        step.compare_length(Period::Days(0)) != Some(std::cmp::Ordering::Greater)
    }) {
        return Err(CreditError::InvalidInput);
    }

    let occurred = |cf: Date, ref_d: Date| {
        cashflow_has_occurred(
            cf,
            ref_d,
            today,
            include_settlement_date_flows,
            include_todays_cash_flows,
        )
    };

    let cash = cds.cash_settlement();
    let cash_pending = !occurred(cash, settlement_date);
    let upf_pv01 = cash_pending.then(|| discount_at(cash)).transpose()?;

    let mut unit_protection_mass = S::zero();
    let mut unit_scheduled = S::zero();
    let mut unit_aod = S::zero();
    let prot_start = cds.protection_start();

    for (i, coupon) in cds.periods.iter().enumerate() {
        if occurred(coupon.pay, settlement_date) || occurred(coupon.pay, prot_start) {
            continue;
        }

        // A rolled coupon can remain payable after its protection has expired.
        let mut start = if i == 0 {
            prot_start
        } else {
            coupon.start.max(prot_start)
        }
        .max(today);

        let s_pay = survival_at(coupon.pay)?;
        let df_pay = discount_at(coupon.pay)?;
        unit_scheduled += s_pay * df_pay * coupon.fraction;

        let mut default_discount = |date| {
            if pays_at_default_time {
                discount_at(date)
            } else {
                Ok(df_pay)
            }
        };
        // Preserve the order of curve queries and recorded operations in each engine.
        while start < coupon.end {
            let (end, default_date, dp, df) = if let Some(step) = integration_step {
                let end = start.add_period(step, false).min(coupon.end);
                if end <= start {
                    return Err(CreditError::InvalidInput);
                }
                let df = default_discount(end)?;
                (end, end, default_prob(start, end)?, df)
            } else {
                let half_days = start.days().abs_diff(coupon.end.days()) / 2;
                let mid = start.add_days(half_days as i32);
                let dp = default_prob(start, coupon.end)?;
                (coupon.end, mid, dp, default_discount(mid)?)
            };
            if settles_accrual {
                let acc = if pays_at_default_time {
                    coupon.accrued_fraction(default_date)
                } else {
                    coupon.fraction
                };
                unit_aod += dp * df * acc;
            }
            unit_protection_mass += dp * df;
            start = end;
        }
    }

    let signed_notional = if side == ProtectionSide::Buyer {
        notional
    } else {
        -notional
    };
    let v = CdsLegs {
        mass: unit_protection_mass,
        premium: unit_scheduled,
        aod: unit_aod,
        cash_df: upf_pv01,
    }
    .settle(
        side,
        notional,
        running_spread,
        upfront.unwrap_or_else(S::zero),
        recovery_rate,
        cds.rebate_fraction,
        ScaledJetCoeff::from_f64(1.),
    )?;
    let coupon_leg_npv = v.scheduled_premium + v.accrual_on_default;
    // The discrete engines allow a signed par quote when the rebate exceeds
    // a nonzero risky annuity. ISDA only quotes positive clean annuities.
    let fair_spread = if v.clean_annuity.val() < 0. && v.risky_annuity.val() != 0. {
        Some(unit_protection_mass * (S::one() - recovery_rate) / v.clean_annuity)
    } else {
        v.fair_spread
    };
    let bps =
        |unit| S::sum_products(&[(ScaledJetCoeff::from_f64(-signed_notional) * 1e-4, [unit])]);
    let coupon_leg_bps = (running_spread.val() != 0.).then(|| bps(v.risky_annuity));
    let upfront_bps = upfront
        .filter(|u| u.val() != 0.)
        .map(|_| bps(upf_pv01.unwrap_or_else(S::zero)));
    if !coupon_leg_npv.all_lanes_finite()
        || fair_spread
            .into_iter()
            .chain(coupon_leg_bps)
            .chain(upfront_bps)
            .any(|x| !x.all_lanes_finite())
    {
        return Err(CreditError::InvalidInput);
    }
    Ok(DatedCdsEngineResult {
        npv: v.npv,
        default_leg_npv: v.protection,
        coupon_leg_npv,
        scheduled_premium_npv: v.scheduled_premium,
        accrual_on_default_npv: v.accrual_on_default,
        upfront_npv: v.upfront,
        accrual_rebate_npv: v.rebate,
        risky_annuity: v.risky_annuity,
        clean_annuity: v.clean_annuity,
        fair_spread,
        fair_upfront: v.fair_upfront,
        coupon_leg_bps,
        upfront_bps,
    })
}

fn validate_pricing_spec<T: Real>(spec: &DatedCdsPricingSpec<T>) -> Result<(), CreditError> {
    if !spec.notional.is_finite()
        || spec.notional <= 0.0
        || !spec.running_spread.all_lanes_finite()
        || !spec.recovery_rate.all_lanes_finite()
        || !(0.0..=1.0).contains(&spec.recovery_rate.val())
        || spec.upfront.is_some_and(|u| !u.all_lanes_finite())
    {
        return Err(CreditError::InvalidInput);
    }
    Ok(())
}

fn eval_discount_at<T: Real, Y: YieldTermStructure<T> + ?Sized>(
    discount: &Y,
    discount_clock: &DayCounter,
    d: Date,
) -> Result<T, CreditError> {
    let origin = discount.reference_date();
    if d < origin {
        return Err(CreditError::InvalidInput);
    }
    if d == origin {
        return Ok(T::one());
    }
    let t = discount_clock.year_fraction(origin, d, None, None);
    if !t.is_finite() || t < 0.0 {
        return Err(CreditError::InvalidInput);
    }
    let df = discount.discount_factor(t);
    if !df.all_lanes_finite() || df.val() <= 0.0 {
        return Err(CreditError::InvalidInput);
    }
    Ok(df)
}

fn eval_survival_at<T: Real, C: DefaultProbabilityTermStructure<T> + ?Sized>(
    credit: &C,
    credit_clock: &DayCounter,
    d: Date,
) -> Result<T, CreditError> {
    let origin = credit.reference_date();
    if d < origin {
        return Err(CreditError::InvalidInput);
    }
    if d == origin {
        return Ok(T::one());
    }
    let t = credit_clock.year_fraction(origin, d, None, None);
    if !t.is_finite() || t < 0.0 {
        return Err(CreditError::InvalidInput);
    }
    let s = credit.survival_probability(t);
    if !s.all_lanes_finite() || s.val() < 0.0 || s.val() > 1.0 + 64.0 * f64::EPSILON {
        return Err(CreditError::InvalidInput);
    }
    Ok(s)
}

fn eval_default_prob_between<T: Real, C: DefaultProbabilityTermStructure<T> + ?Sized>(
    credit: &C,
    credit_clock: &DayCounter,
    d1: Date,
    d2: Date,
) -> Result<T, CreditError> {
    let origin = credit.reference_date();
    if d1 > d2 || d2 < origin {
        return Err(CreditError::InvalidInput);
    }
    if d1 == d2 || d2 == origin {
        return Ok(T::zero());
    }
    let t1 = if d1 <= origin {
        0.0
    } else {
        let yf = credit_clock.year_fraction(origin, d1, None, None);
        if !yf.is_finite() || yf < 0.0 {
            return Err(CreditError::InvalidInput);
        }
        yf
    };
    let t2 = credit_clock.year_fraction(origin, d2, None, None);
    if !t2.is_finite() || t2 < t1 {
        return Err(CreditError::InvalidInput);
    }
    let p = credit.default_probability(t1, t2);
    let tol = 64.0 * f64::EPSILON;
    if !p.all_lanes_finite() || !(-tol..=1. + tol).contains(&p.val()) {
        return Err(CreditError::InvalidInput);
    }
    Ok(p)
}

#[allow(clippy::too_many_arguments)]
fn price_discrete_cds<
    T: Real,
    Y: YieldTermStructure<T> + ?Sized,
    C: DefaultProbabilityTermStructure<T> + ?Sized,
>(
    cds: &DatedCds,
    spec: &DatedCdsPricingSpec<T>,
    discount: &Y,
    discount_clock: &DayCounter,
    credit: &C,
    credit_clock: &DayCounter,
    integration_step: Option<Period>,
    include_settlement_date_flows: Option<bool>,
    include_todays_cash_flows: Option<bool>,
) -> Result<DatedCdsEngineResult<T>, CreditError> {
    TapeScope::rollback_on_err(|| {
        validate_pricing_spec(spec)?;
        discrete_cds_core(
            cds,
            spec,
            integration_step,
            discount.reference_date(),
            include_settlement_date_flows,
            include_todays_cash_flows,
            |d| eval_discount_at(discount, discount_clock, d),
            |d| eval_survival_at(credit, credit_clock, d),
            |d1, d2| eval_default_prob_between(credit, credit_clock, d1, d2),
        )
    })
}

/// Mid-point CDS pricing engine (`QuantLib::MidPointCdsEngine` at `156c70ecb` `#3076`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MidPointCdsEngine {
    pub include_settlement_date_flows: Option<bool>,
    pub include_todays_cash_flows: Option<bool>,
}

impl MidPointCdsEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_include_settlement_date_flows(mut self, include: Option<bool>) -> Self {
        self.include_settlement_date_flows = include;
        self
    }

    pub fn with_include_todays_cash_flows(mut self, include: Option<bool>) -> Self {
        self.include_todays_cash_flows = include;
        self
    }

    pub fn from_valuation_dates(dates: SwapValuationDates) -> Self {
        Self {
            include_settlement_date_flows: Some(dates.include_settlement_payments),
            include_todays_cash_flows: None,
        }
    }

    pub fn price<
        T: Real,
        Y: YieldTermStructure<T> + ?Sized,
        C: DefaultProbabilityTermStructure<T> + ?Sized,
    >(
        &self,
        cds: &DatedCds,
        spec: &DatedCdsPricingSpec<T>,
        discount: &Y,
        discount_clock: &DayCounter,
        credit: &C,
        credit_clock: &DayCounter,
    ) -> Result<DatedCdsEngineResult<T>, CreditError> {
        price_discrete_cds(
            cds,
            spec,
            discount,
            discount_clock,
            credit,
            credit_clock,
            None,
            self.include_settlement_date_flows,
            self.include_todays_cash_flows,
        )
    }
}

/// Discrete-step integral CDS pricing engine (`QuantLib::IntegralCdsEngine` at `156c70ecb` `#3076`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegralCdsEngine {
    pub integration_step: Period,
    pub include_settlement_date_flows: Option<bool>,
    pub include_todays_cash_flows: Option<bool>,
}

impl IntegralCdsEngine {
    pub fn new(integration_step: Period) -> Self {
        Self {
            integration_step,
            include_settlement_date_flows: None,
            include_todays_cash_flows: None,
        }
    }

    pub fn with_include_settlement_date_flows(mut self, include: Option<bool>) -> Self {
        self.include_settlement_date_flows = include;
        self
    }

    pub fn with_include_todays_cash_flows(mut self, include: Option<bool>) -> Self {
        self.include_todays_cash_flows = include;
        self
    }

    pub fn price<
        T: Real,
        Y: YieldTermStructure<T> + ?Sized,
        C: DefaultProbabilityTermStructure<T> + ?Sized,
    >(
        &self,
        cds: &DatedCds,
        spec: &DatedCdsPricingSpec<T>,
        discount: &Y,
        discount_clock: &DayCounter,
        credit: &C,
        credit_clock: &DayCounter,
    ) -> Result<DatedCdsEngineResult<T>, CreditError> {
        price_discrete_cds(
            cds,
            spec,
            discount,
            discount_clock,
            credit,
            credit_clock,
            Some(self.integration_step),
            self.include_settlement_date_flows,
            self.include_todays_cash_flows,
        )
    }
}

/// Probability trait + interpolation target for [`PiecewiseDefaultCurve`], matching
/// `QuantLib::PiecewiseDefaultCurve<Traits, Interpolator>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefaultCurveTarget {
    /// `PiecewiseDefaultCurve<SurvivalProbability, LogLinear>`
    LogLinearSurvival,
    /// `PiecewiseDefaultCurve<DefaultDensity, Linear>`
    LinearDefaultDensity,
    /// `PiecewiseDefaultCurve<DefaultDensity, BackwardFlat>`
    BackwardFlatDefaultDensity,
    /// `PiecewiseDefaultCurve<HazardRate, BackwardFlat>`
    BackwardFlatHazard,
    /// `PiecewiseDefaultCurve<HazardRate, Linear>`
    LinearHazard,
}

/// Pricing engine used by [`DatedCdsHelper`] during [`PiecewiseDefaultCurve`] bootstrap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CdsBootstrapEngine {
    #[default]
    MidPoint,
    Integral {
        step: Period,
    },
    Isda,
}

/// Market quote convention for [`DatedCdsHelper`] (fractional decimal units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DatedCdsHelperQuote<T: Real = f64> {
    ParSpread(T),
    Upfront { running_spread: f64, upfront: T },
}

impl<T: Real> DatedCdsHelperQuote<T> {
    pub fn market_quote(&self) -> T {
        match *self {
            Self::ParSpread(s) => s,
            Self::Upfront { upfront, .. } => upfront,
        }
    }

    pub fn map<U: Real>(&self, mut f: impl FnMut(T) -> U) -> DatedCdsHelperQuote<U> {
        match *self {
            Self::ParSpread(s) => DatedCdsHelperQuote::ParSpread(f(s)),
            Self::Upfront {
                running_spread,
                upfront,
            } => DatedCdsHelperQuote::Upfront {
                running_spread,
                upfront: f(upfront),
            },
        }
    }
}

/// Dated CDS bootstrap helper (`QuantLib::SpreadCdsHelper` & `QuantLib::UpfrontCdsHelper`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedCdsHelper<T: Real = f64> {
    pub cds: DatedCds,
    pub quote: DatedCdsHelperQuote<T>,
    pub recovery_rate: T,
    pub settles_accrual: bool,
    pub pays_at_default_time: bool,
    pub engine: CdsBootstrapEngine,
}

impl<T: Real> DatedCdsHelper<T> {
    pub fn new(
        cds: DatedCds,
        quote: DatedCdsHelperQuote<T>,
        recovery_rate: T,
        engine: CdsBootstrapEngine,
    ) -> Self {
        Self {
            cds,
            quote,
            recovery_rate,
            settles_accrual: true,
            pays_at_default_time: true,
            engine,
        }
    }

    pub fn with_accrual_settlement(mut self, settles_accrual: bool) -> Self {
        self.settles_accrual = settles_accrual;
        self
    }

    pub fn with_payment_timing(mut self, pays_at_default_time: bool) -> Self {
        self.pays_at_default_time = pays_at_default_time;
        self
    }

    /// Construct a spread-quoted CDS helper matching `QuantLib::SpreadCdsHelper`.
    #[allow(clippy::too_many_arguments)]
    pub fn spread_cds(
        evaluation_date: Date,
        running_spread: T,
        tenor: Period,
        settlement_days: i32,
        calendar: Arc<BitsetCalendar>,
        coupon_tenor: Period,
        payment_convention: BusinessDayConvention,
        rule: DateGenerationRule,
        day_counter: DayCounter,
        last_period_day_counter: Option<DayCounter>,
        recovery_rate: T,
        settles_accrual: bool,
        pays_at_default_time: bool,
        rebates_accrual: bool,
        engine: CdsBootstrapEngine,
    ) -> Result<Self, CreditError> {
        let cds = build_quantlib_helper_cds(
            evaluation_date,
            tenor,
            settlement_days,
            calendar,
            coupon_tenor,
            payment_convention,
            rule,
            day_counter,
            last_period_day_counter,
            rebates_accrual,
            None,
        )?;
        Ok(Self {
            cds,
            quote: DatedCdsHelperQuote::ParSpread(running_spread),
            recovery_rate,
            settles_accrual,
            pays_at_default_time,
            engine,
        })
    }

    /// Construct an upfront-quoted CDS helper matching `QuantLib::UpfrontCdsHelper`.
    #[allow(clippy::too_many_arguments)]
    pub fn upfront_cds(
        evaluation_date: Date,
        upfront: T,
        running_spread: f64,
        tenor: Period,
        settlement_days: i32,
        upfront_settlement_days: i32,
        calendar: Arc<BitsetCalendar>,
        coupon_tenor: Period,
        payment_convention: BusinessDayConvention,
        rule: DateGenerationRule,
        day_counter: DayCounter,
        last_period_day_counter: Option<DayCounter>,
        recovery_rate: T,
        settles_accrual: bool,
        pays_at_default_time: bool,
        rebates_accrual: bool,
        engine: CdsBootstrapEngine,
    ) -> Result<Self, CreditError> {
        if upfront_settlement_days < 0 {
            return Err(CreditError::InvalidInput);
        }
        let upfront_date = calendar
            .try_advance(
                evaluation_date,
                Period::Days(upfront_settlement_days),
                payment_convention,
                false,
            )
            .map_err(|_| CreditError::InvalidInput)?;
        let cds = build_quantlib_helper_cds(
            evaluation_date,
            tenor,
            settlement_days,
            calendar,
            coupon_tenor,
            payment_convention,
            rule,
            day_counter,
            last_period_day_counter,
            rebates_accrual,
            Some(upfront_date),
        )?;
        Ok(Self {
            cds,
            quote: DatedCdsHelperQuote::Upfront {
                running_spread,
                upfront,
            },
            recovery_rate,
            settles_accrual,
            pays_at_default_time,
            engine,
        })
    }

    pub fn pillar_date(&self) -> Result<Date, CreditError> {
        let pay = self.cds.latest_payment_date();
        match self.engine {
            CdsBootstrapEngine::MidPoint | CdsBootstrapEngine::Integral { .. } => Ok(pay),
            CdsBootstrapEngine::Isda => {
                let d = pay.days().checked_add(1).ok_or(CreditError::InvalidInput)?;
                Ok(Date::from_days(d))
            }
        }
    }

    pub fn map<U: Real>(&self, mut f: impl FnMut(T) -> U) -> DatedCdsHelper<U> {
        DatedCdsHelper {
            cds: self.cds.clone(),
            quote: self.quote.map(&mut f),
            recovery_rate: f(self.recovery_rate),
            settles_accrual: self.settles_accrual,
            pays_at_default_time: self.pays_at_default_time,
            engine: self.engine,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_quantlib_helper_cds(
    evaluation_date: Date,
    tenor: Period,
    settlement_days: i32,
    calendar: Arc<BitsetCalendar>,
    coupon_tenor: Period,
    payment_convention: BusinessDayConvention,
    rule: DateGenerationRule,
    day_counter: DayCounter,
    last_period_day_counter: Option<DayCounter>,
    rebates_accrual: bool,
    explicit_upfront_date: Option<Date>,
) -> Result<DatedCds, CreditError> {
    let protection_start = evaluation_date
        .try_add_period(Period::Days(settlement_days), false)
        .map_err(|_| CreditError::InvalidInput)?;
    let post_big_bang = matches!(rule, DateGenerationRule::Cds | DateGenerationRule::Cds2015);
    let start_date = if post_big_bang {
        protection_start
    } else {
        calendar
            .try_adjust(protection_start, payment_convention)
            .map_err(|_| CreditError::InvalidInput)?
    };
    let end_date = if matches!(
        rule,
        DateGenerationRule::Cds2015 | DateGenerationRule::Cds | DateGenerationRule::OldCds
    ) {
        cds_maturity(evaluation_date, tenor, rule)
            .ok()
            .flatten()
            .ok_or(CreditError::InvalidInput)?
    } else {
        protection_start
            .try_add_period(tenor, false)
            .map_err(|_| CreditError::InvalidInput)?
    };
    let schedule = ScheduleBuilder::new(start_date, end_date, coupon_tenor, calendar.clone())
        .rule(rule)
        .convention(payment_convention)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .try_build()
        .map_err(|_| CreditError::InvalidInput)?;
    let trade_date = if post_big_bang {
        protection_start
    } else {
        protection_start
            .try_add_period(Period::Days(-1), false)
            .map_err(|_| CreditError::InvalidInput)?
    };
    let cash_settlement = match explicit_upfront_date {
        Some(d) => d,
        None => calendar
            .try_advance(trade_date, Period::Days(3), payment_convention, false)
            .map_err(|_| CreditError::InvalidInput)?,
    };
    DatedCds::try_new_with_day_counters(
        &schedule,
        &calendar,
        payment_convention,
        trade_date,
        protection_start,
        cash_settlement,
        rebates_accrual,
        day_counter,
        last_period_day_counter,
        Some(coupon_tenor),
    )
}

// Borrowed by curve queries, root trials and the quote Jacobian.
#[derive(Clone, Copy)]
struct DefaultNodes<'a, T: Real> {
    reference_date: Date,
    target: DefaultCurveTarget,
    times: &'a [f64],
    values: &'a [T],
}

impl<T: Real> DefaultNodes<'_, T> {
    fn density(&self) -> Option<DensityGrid<'_, T>> {
        let interpolation = match self.target {
            DefaultCurveTarget::BackwardFlatDefaultDensity => {
                DefaultDensityInterpolation::BackwardFlat
            }
            DefaultCurveTarget::LinearDefaultDensity => DefaultDensityInterpolation::Linear,
            _ => return None,
        };
        Some(DensityGrid {
            times: self.times,
            densities: self.values,
            interpolation,
        })
    }

    // An exhausted density curve cannot condition on survival. Discard its
    // integration nodes when returning the undefined ratio.
    fn density_denominator(&self, t: f64) -> Option<T> {
        TapeScope::rollback_on_err(|| {
            let s = self.survival_probability(t);
            (s.val() > 0. && s.all_lanes_finite())
                .then_some(s)
                .ok_or(())
        })
        .ok()
    }

    fn validate(&self) -> Result<(), CreditError> {
        if self
            .values
            .iter()
            .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
        {
            return Err(CreditError::InvalidInput);
        }
        if self.target == DefaultCurveTarget::LogLinearSurvival
            && (self.values[0].val() > 1.0
                || self.values[self.values.len() - 1].val() <= 0.0
                || self.values.windows(2).any(|w| w[0].val() < w[1].val()))
        {
            return Err(CreditError::InvalidInput);
        }
        if let Some(grid) = self.density() {
            TapeScope::probe(|| {
                grid.integral(0., self.times[self.times.len() - 1])
                    .check()
                    .map(|_| ())
            })?;
        }
        Ok(())
    }

    fn log_hazard(&self, i: usize) -> T {
        let (t0, s0) = if i == 0 {
            (0.0, T::one())
        } else {
            (self.times[i - 1], self.values[i - 1])
        };
        let s1 = self.values[i];
        let log_ratio = if (s1.val() - s0.val()).abs() <= 0.5 * s0.val() {
            ((s1 - s0) / s0).ln_1p()
        } else {
            s1.ln() - s0.ln()
        };
        -log_ratio / (self.times[i] - t0)
    }

    fn as_hazard_curve(&self) -> Result<SurvivalProbabilityCurve<T>, CreditError> {
        let hazards = match self.target {
            DefaultCurveTarget::BackwardFlatHazard => self.values.to_vec(),
            DefaultCurveTarget::LogLinearSurvival => {
                (0..self.values.len()).map(|i| self.log_hazard(i)).collect()
            }
            _ => return Err(CreditError::InvalidInput),
        };
        SurvivalProbabilityCurve::try_new(self.reference_date, self.times.to_vec(), hazards)
    }

    // Average the linear interpolation weights at both ends. This also handles
    // adjacent floating-point times that have no representable midpoint.
    fn segment_rate(&self, i: usize, lo: f64, hi: f64) -> T {
        let j = i.min(self.values.len() - 1);
        match self.target {
            DefaultCurveTarget::LogLinearSurvival => self.log_hazard(j),
            DefaultCurveTarget::LinearHazard if i > 0 && i < self.times.len() => {
                let (a, b) = (self.times[i - 1], self.times[i]);
                let left = ((b - lo) / (b - a)).midpoint((b - hi) / (b - a));
                let right = ((lo - a) / (b - a)).midpoint((hi - a) / (b - a));
                self.values[i - 1] * left + self.values[i] * right
            }
            _ => self.values[j],
        }
    }

    // Integrate hazard locally. Subtracting rounded survivals loses small default masses.
    fn integral(&self, mut lo: f64, hi: f64) -> T {
        let mut sum = T::zero();
        let mut i = self.times.partition_point(|&t| t <= lo);
        while lo < hi {
            let right = self.times.get(i).copied().unwrap_or(hi).min(hi);
            sum += self.segment_rate(i, lo, right) * (right - lo);
            lo = right;
            i += 1;
        }
        sum
    }

    fn probability(&self, lo: f64, hi: f64, conditional: bool) -> T {
        if lo < 0.0 || lo > hi || lo.is_nan() || hi.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if lo == hi {
            return T::zero();
        }
        if !hi.is_finite() {
            return T::from_f64(f64::NAN);
        }
        if let Some(grid) = self.density() {
            if conditional {
                let Some(s0) = self.density_denominator(lo) else {
                    return T::from_f64(f64::NAN);
                };
                grid.conditional_mass(lo, hi, s0).min_val(T::one())
            } else {
                grid.integral(lo, hi)
                    .resolved()
                    .min_val(self.survival_probability(lo))
            }
        } else {
            let pd = -(-self.integral(lo, hi)).exp_m1();
            if conditional {
                pd
            } else {
                self.survival_probability(lo) * pd
            }
        }
    }
}

impl<T: Real> DefaultProbabilityTermStructure<T> for DefaultNodes<'_, T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn survival_probability(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::one();
        }
        if !t.is_finite() {
            return T::from_f64(f64::NAN);
        }
        if self.target == DefaultCurveTarget::LogLinearSurvival {
            let i = self.times.partition_point(|&x| x <= t);
            let (start, s0) = if i == 0 {
                (0.0, T::one())
            } else {
                (self.times[i - 1], self.values[i - 1])
            };
            if t == start {
                return s0;
            }
            return s0 * (-self.log_hazard(i.min(self.values.len() - 1)) * (t - start)).exp();
        }
        if let Some(grid) = self.density() {
            grid.integral(0., t).survival().max_val(T::zero())
        } else {
            (-self.integral(0., t)).exp()
        }
    }
    fn hazard_rate(&self, t: f64) -> T {
        if t.is_nan() || t < 0.0 {
            return T::from_f64(f64::NAN);
        }
        let i = self.times.partition_point(|&x| x < t);
        let Some(grid) = self.density() else {
            return self.segment_rate(i, t, t);
        };
        let Some(s) = self.density_denominator(t) else {
            return T::from_f64(f64::NAN);
        };
        grid.hazard(i, t, s)
    }
    fn default_density(&self, t: f64) -> T {
        if t.is_nan() || t < 0.0 {
            return T::from_f64(f64::NAN);
        }
        if let Some(grid) = self.density() {
            let i = self.times.partition_point(|&x| x < t);
            // After flat extrapolation has consumed all mass, survival is
            // constant at zero. Retain the left limit at the endpoint.
            if i == self.times.len()
                && TapeScope::probe(|| grid.integral(0., t).survival().val() < 0.)
            {
                return T::zero();
            }
            grid.at(i, t)
        } else if !t.is_finite() {
            T::from_f64(f64::NAN)
        } else {
            let hazard = self.hazard_rate(t);
            if self.target == DefaultCurveTarget::LogLinearSurvival
                && let Ok(i) = self.times.binary_search_by(|x| x.total_cmp(&t))
            {
                return self.values[i] * hazard;
            }
            weighted_exp(-self.integral(0., t), hazard)
        }
    }
    fn default_probability(&self, t1: f64, t2: f64) -> T {
        if t1.is_nan() || t2.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let mass = self.probability(t1.min(t2).max(0.), t1.max(t2).max(0.), false);
        if t1 > t2 { -mass } else { mass }
    }
    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        self.probability(lo, hi, true)
    }
}

struct CalibrationPillar<'a, T: Real, Y: YieldTermStructure<T> + ?Sized> {
    helper: &'a DatedCdsHelper<T>,
    discount: &'a Y,
    discount_clock: &'a DayCounter,
    reference_date: Date,
    evaluation_date: Date,
    credit_clock: &'a DayCounter,
    target: DefaultCurveTarget,
    times: &'a [f64],
}

impl<T: Real, Y: YieldTermStructure<T> + ?Sized> CalibrationPillar<'_, T, Y> {
    fn implied_quote<S: Real>(
        &self,
        values: &[S],
        convert: impl Fn(T) -> S,
    ) -> Result<S, CreditError> {
        let h = self.helper;
        let credit = DefaultNodes {
            reference_date: self.reference_date,
            target: self.target,
            times: self.times,
            values,
        };
        credit.validate()?;
        let (running, is_upfront) = match h.quote {
            DatedCdsHelperQuote::ParSpread(_) => (0.01, false),
            DatedCdsHelperQuote::Upfront { running_spread, .. } => (running_spread, true),
        };
        let spread = S::from_f64(running);
        let recovery = convert(h.recovery_rate);
        let settlement = self.discount.reference_date();
        let (fair_spread, fair_upfront) = match h.engine {
            CdsBootstrapEngine::Isda => {
                if *self.credit_clock != DayCounter::Act365Fixed
                    || *self.discount_clock != DayCounter::Act365Fixed
                    || self.evaluation_date != self.reference_date
                    || self.evaluation_date != settlement
                    || !h.settles_accrual
                    || !h.pays_at_default_time
                {
                    return Err(CreditError::InvalidInput);
                }
                let v = crate::dated_isda::price_isda_with_discount(
                    &h.cds,
                    ProtectionSide::Buyer,
                    1.0,
                    spread,
                    S::zero(),
                    recovery,
                    self.discount.integration_knots(),
                    |t| convert(self.discount.discount_factor(t)),
                    &credit.as_hazard_curve()?,
                    false,
                    is_upfront,
                )?;
                (v.fair_spread, v.fair_upfront)
            }
            engine => {
                let step = if let CdsBootstrapEngine::Integral { step } = engine {
                    Some(step)
                } else {
                    None
                };
                let spec = DatedCdsPricingSpec::standard(
                    self.evaluation_date,
                    ProtectionSide::Buyer,
                    1.0,
                    spread,
                    recovery,
                )
                .with_accrual_settlement(h.settles_accrual)
                .with_payment_timing(h.pays_at_default_time);
                let v = discrete_cds_core(
                    &h.cds,
                    &spec,
                    step,
                    settlement,
                    None,
                    is_upfront.then_some(true),
                    |d| eval_discount_at(self.discount, self.discount_clock, d).map(&convert),
                    |d| eval_survival_at(&credit, self.credit_clock, d),
                    |d1, d2| eval_default_prob_between(&credit, self.credit_clock, d1, d2),
                )?;
                (v.fair_spread, v.fair_upfront)
            }
        };
        if is_upfront {
            fair_upfront.ok_or(CreditError::InvalidInput)
        } else {
            fair_spread.ok_or(CreditError::ZeroRiskyAnnuity)
        }
    }

    fn fit(&self, primal: &mut Vec<f64>, lifted: &mut Vec<T>) -> Result<(), CreditError> {
        let k = primal.len();
        let dt = self.times[k] - if k == 0 { 0.0 } else { self.times[k - 1] };
        let quote = self.helper.quote.market_quote();
        // Keep all detached solves and slope queries off the caller's tape.
        let (root, slope) = TapeScope::probe(|| {
            let mut trial = primal.clone();
            trial.push(0.);
            let residual = |candidate| {
                trial[k] = candidate;
                Ok(self.implied_quote(&trial, T::val)? - quote.val())
            };
            let root = solve_pillar_primal(self.target, k, dt, self.times, primal, residual)?;
            let mut nodes: Vec<_> = primal.iter().copied().map(Dual::<1>::from_value).collect();
            nodes.push(Dual::variable(root, 0));
            let imp = self.implied_quote(&nodes, |x| Dual::from_value(x.val()))?;
            let slope = imp.d[0];
            if !slope.is_finite() || slope.abs() <= f64::MIN_POSITIVE * root.abs().max(1.0) {
                return Err(CreditError::Solver("singular credit IFT Jacobian".into()));
            }
            Ok((root, slope))
        })?;

        // Measure the residual on the contract's scale, with allowance for
        // rounding the fitted node (particularly a survival near one).
        let scale = match self.helper.quote {
            DatedCdsHelperQuote::ParSpread(_) => quote.val().abs(),
            DatedCdsHelperQuote::Upfront { running_spread, .. } => {
                running_spread.max(quote.val().abs())
            }
        };
        let node_resolution = root.abs() * f64::EPSILON + f64::from_bits(1);
        let tolerance = 1e-12 * scale + 8. * (node_resolution * slope.abs());
        lifted.push(T::from_f64(root));
        let node = ql_ad::try_ift_lift_1d_fallible(
            root,
            slope,
            |candidate| {
                lifted[k] = candidate;
                let error = self.implied_quote(lifted, std::convert::identity)? - quote;
                if !error.all_lanes_finite() || error.val().abs() > tolerance {
                    return Err(CreditError::Solver("CDS helper did not reprice".into()));
                }
                Ok(error - error.val())
            },
            |e| CreditError::Solver(e.to_string()),
        )?;
        lifted[k] = node;
        primal.push(root);
        Ok(())
    }
}

/// Bootstrapped piecewise default-probability term structure (`QuantLib::PiecewiseDefaultCurve`)
/// supporting all QuantLib probability/interpolator pairs and exact `Dual`/`Dual2`/`TapeVar` sensitivities.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseDefaultCurve<T: Real = f64> {
    reference_date: Date,
    day_counter: DayCounter,
    target: DefaultCurveTarget,
    pillar_dates: Vec<Date>,
    pillar_times: Vec<f64>,
    nodes: Vec<T>,
}

/// Primal bootstrap output bundled with `QuantLib::PiecewiseDefaultCurve::jacobian()` (`dq / dtheta`)
/// and `inverseJacobian()` (`dtheta / dq`).
#[derive(Clone, Debug)]
pub struct PiecewiseDefaultCurveCalibration {
    pub curve: PiecewiseDefaultCurve<f64>,
    pub implied_quotes: Vec<f64>,
    pub jacobian: DMatrix<f64>,
    pub inverse_jacobian: DMatrix<f64>,
}

impl<T: Real> PiecewiseDefaultCurve<T> {
    pub fn try_new(
        reference_date: Date,
        day_counter: DayCounter,
        target: DefaultCurveTarget,
        pillar_dates: Vec<Date>,
        nodes: Vec<T>,
    ) -> Result<Self, CreditError> {
        TapeScope::rollback_on_err(|| {
            if pillar_dates.is_empty()
                || pillar_dates.len() != nodes.len()
                || pillar_dates[0] <= reference_date
                || pillar_dates.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(CreditError::InvalidInput);
            }
            let mut pillar_times = Vec::with_capacity(pillar_dates.len());
            let mut prev_t = 0.0;
            for &d in &pillar_dates {
                let yf = day_counter.year_fraction(reference_date, d, None, None);
                if !yf.is_finite() || yf <= prev_t {
                    return Err(CreditError::InvalidInput);
                }
                pillar_times.push(yf);
                prev_t = yf;
            }
            DefaultNodes {
                reference_date,
                target,
                times: &pillar_times,
                values: &nodes,
            }
            .validate()?;
            Ok(Self {
                reference_date,
                day_counter,
                target,
                pillar_dates,
                pillar_times,
                nodes,
            })
        })
    }

    pub fn reference_date(&self) -> Date {
        self.reference_date
    }

    pub fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    pub fn target(&self) -> DefaultCurveTarget {
        self.target
    }

    pub fn pillar_dates(&self) -> &[Date] {
        &self.pillar_dates
    }

    pub fn pillar_times(&self) -> &[f64] {
        &self.pillar_times
    }

    /// Calibrated pillar nodes (`S_1..S_n` for `LogLinearSurvival`, `p_1..p_n` for `*DefaultDensity`,
    /// `h_1..h_n` for `*Hazard`).
    pub fn nodes(&self) -> &[T] {
        &self.nodes
    }

    pub fn survival_probability_at_date(&self, d: Date) -> Result<T, CreditError> {
        TapeScope::rollback_on_err(|| eval_survival_at(self, &self.day_counter, d))
    }

    pub fn default_probability_between_dates(&self, d1: Date, d2: Date) -> Result<T, CreditError> {
        TapeScope::rollback_on_err(|| eval_default_prob_between(self, &self.day_counter, d1, d2))
    }

    /// Convert `LogLinearSurvival` or `BackwardFlatHazard` into an exact [`SurvivalProbabilityCurve`]
    /// (compatible with `IsdaCdsEngine` / [`price_dated_isda_cds`](crate::price_dated_isda_cds)).
    pub fn to_survival_probability_curve(
        &self,
    ) -> Result<SurvivalProbabilityCurve<T>, CreditError> {
        TapeScope::rollback_on_err(|| self.node_view().as_hazard_curve())
    }

    fn node_view(&self) -> DefaultNodes<'_, T> {
        DefaultNodes {
            reference_date: self.reference_date,
            target: self.target,
            times: &self.pillar_times,
            values: &self.nodes,
        }
    }

    /// Sequentially bootstrap a dated default curve from ordered spread- or upfront-quoted
    /// [`DatedCdsHelper`] instruments, lifting every pillar root via exact implicit differentiation
    /// for `f64`, `Dual<N>`, `Dual2<N>`, and `TapeVar<f64>`.
    pub fn bootstrap<Y: YieldTermStructure<T> + ?Sized>(
        reference_date: Date,
        evaluation_date: Date,
        day_counter: DayCounter,
        target: DefaultCurveTarget,
        helpers: &[DatedCdsHelper<T>],
        discount: &Y,
        discount_clock: &DayCounter,
    ) -> Result<Self, CreditError> {
        TapeScope::rollback_on_err(|| {
            if helpers.is_empty() {
                return Err(CreditError::InvalidInput);
            }
            let mut pillar_dates = Vec::with_capacity(helpers.len());
            let mut pillar_times = Vec::with_capacity(helpers.len());
            let mut prev_date = reference_date;
            let mut prev_time = 0.0;

            for h in helpers {
                let mq = h.quote.market_quote();
                if !mq.all_lanes_finite()
                    || !h.recovery_rate.all_lanes_finite()
                    || !(0.0..1.0).contains(&h.recovery_rate.val())
                {
                    return Err(CreditError::InvalidInput);
                }
                if let DatedCdsHelperQuote::ParSpread(s) = h.quote
                    && s.val() < 0.0
                {
                    return Err(CreditError::InvalidInput);
                }
                if let DatedCdsHelperQuote::Upfront { running_spread, .. } = h.quote
                    && (!running_spread.is_finite() || running_spread < 0.0)
                {
                    return Err(CreditError::InvalidInput);
                }
                let p_date = h.pillar_date()?;
                // Later pillars must not change this helper's protection leg.
                if p_date <= prev_date || p_date < h.cds.maturity() {
                    return Err(CreditError::InvalidInput);
                }
                let yf = day_counter.year_fraction(reference_date, p_date, None, None);
                if !yf.is_finite() || yf <= prev_time {
                    return Err(CreditError::InvalidInput);
                }
                pillar_dates.push(p_date);
                pillar_times.push(yf);
                prev_date = p_date;
                prev_time = yf;
            }

            let mut primal_nodes = Vec::with_capacity(helpers.len());
            let mut lifted_nodes = Vec::with_capacity(helpers.len());
            for (k, helper) in helpers.iter().enumerate() {
                let pillar = CalibrationPillar {
                    helper,
                    discount,
                    discount_clock,
                    reference_date,
                    evaluation_date,
                    credit_clock: &day_counter,
                    target,
                    times: &pillar_times[..=k],
                };
                pillar.fit(&mut primal_nodes, &mut lifted_nodes)?;
            }
            Self::try_new(
                reference_date,
                day_counter,
                target,
                pillar_dates,
                lifted_nodes,
            )
        })
    }
}

impl PiecewiseDefaultCurve<f64> {
    /// Bootstrap a `PiecewiseDefaultCurve<f64>` together with its exact lower-triangular
    /// quote-vs-node Jacobian `J_{ij} = d(implied_quote_i) / d(node_j)` and `J^{-1} = d(node) / d(quote)`.
    pub fn bootstrap_with_jacobian<Y: YieldTermStructure<f64> + ?Sized>(
        reference_date: Date,
        evaluation_date: Date,
        day_counter: DayCounter,
        target: DefaultCurveTarget,
        helpers: &[DatedCdsHelper<f64>],
        discount: &Y,
        discount_clock: &DayCounter,
    ) -> Result<PiecewiseDefaultCurveCalibration, CreditError> {
        let curve = Self::bootstrap(
            reference_date,
            evaluation_date,
            day_counter.clone(),
            target,
            helpers,
            discount,
            discount_clock,
        )?;
        let n = helpers.len();
        let mut dual_nodes: Vec<Dual<1>> =
            curve.nodes.iter().copied().map(Dual::from_value).collect();
        let mut jacobian = DMatrix::<f64>::zeros(n, n);
        let mut implied_quotes = vec![0.0; n];

        for j in 0..n {
            dual_nodes[j].d[0] = 1.0;
            for (i, h) in helpers.iter().enumerate().skip(j) {
                let pillar = CalibrationPillar {
                    helper: h,
                    discount,
                    discount_clock,
                    reference_date,
                    evaluation_date,
                    credit_clock: &day_counter,
                    target,
                    times: &curve.pillar_times[..=i],
                };
                let imp = pillar.implied_quote(&dual_nodes[..=i], Dual::from_value)?;
                if i == j {
                    implied_quotes[i] = imp.val;
                }
                jacobian[(i, j)] = imp.d[0];
            }
            dual_nodes[j].d[0] = 0.0;
        }

        let mut inverse_jacobian = DMatrix::<f64>::zeros(n, n);
        for i in 0..n {
            let diag = jacobian[(i, i)];
            if !diag.is_finite() || diag.abs() <= f64::MIN_POSITIVE {
                return Err(CreditError::Solver(
                    "singular PiecewiseDefaultCurve Jacobian".into(),
                ));
            }
            for j in 0..=i {
                let corr: f64 = (j..i)
                    .map(|m| jacobian[(i, m)] * inverse_jacobian[(m, j)])
                    .sum();
                let v = (f64::from(i == j) - corr) / diag;
                if !v.is_finite() {
                    return Err(CreditError::Solver("non-finite inverse Jacobian".into()));
                }
                inverse_jacobian[(i, j)] = v;
            }
        }

        Ok(PiecewiseDefaultCurveCalibration {
            curve,
            implied_quotes,
            jacobian,
            inverse_jacobian,
        })
    }
}

fn solve_pillar_primal(
    target: DefaultCurveTarget,
    k: usize,
    dt_k: f64,
    times_slice: &[f64],
    prior_nodes: &[f64],
    mut residual: impl FnMut(f64) -> Result<f64, CreditError>,
) -> Result<f64, CreditError> {
    let (lo, hi, offset) = match target {
        DefaultCurveTarget::LogLinearSurvival => {
            let s_max = if k == 0 { 1.0 } else { prior_nodes[k - 1] };
            // At S_k = s_max (zero incremental hazard), implied quote is minimal.
            let f_hi = residual(s_max)?;
            if f_hi == 0. {
                return Ok(s_max);
            }
            if f_hi > 0.0 {
                return Err(CreditError::Solver(
                    "CDS quote below nonnegative hazard branch".into(),
                ));
            }
            // Decrease S_k = s_max * exp(-h_max * dt_k) until residual(s_lo) >= 0.
            let mut h_cap = 0.5_f64;
            let mut hi = s_max;
            let lo;
            loop {
                let cand = s_max * (-h_cap * dt_k).exp();
                if cand <= f64::MIN_POSITIVE {
                    return Err(CreditError::Solver(
                        "survival probability underflowed without bracketing quote".into(),
                    ));
                }
                let f_lo = residual(cand)?;
                if f_lo >= 0.0 {
                    lo = cand;
                    break;
                }
                hi = cand;
                h_cap *= 2.0;
                if h_cap > 1e4 {
                    return Err(CreditError::Solver(
                        "LogLinearSurvival root not bracketed".into(),
                    ));
                }
            }
            (lo, hi, 0.)
        }
        DefaultCurveTarget::BackwardFlatHazard | DefaultCurveTarget::LinearHazard => {
            let f0 = residual(0.0)?;
            if f0 == 0. {
                return Ok(0.0);
            }
            if f0 > 0.0 {
                return Err(CreditError::Solver(
                    "CDS quote below nonnegative hazard branch".into(),
                ));
            }
            let mut lo = 0.0;
            let mut hi = if k == 0 {
                0.02
            } else {
                prior_nodes[k - 1].max(0.02)
            };
            loop {
                let fh = residual(hi)?;
                if fh >= 0.0 {
                    break;
                }
                lo = hi;
                hi *= 2.0;
                if !hi.is_finite() || hi > 1e4 {
                    return Err(CreditError::Solver("hazard rate root not bracketed".into()));
                }
            }
            (lo, hi, 0.)
        }
        DefaultCurveTarget::BackwardFlatDefaultDensity
        | DefaultCurveTarget::LinearDefaultDensity => {
            // The rounded quotient can itself be the last valid density,
            // for instance 1/3 on a three-year pillar.
            let w = ScaledJetCoeff::from_f64;
            let prior = DensityGrid {
                times: &times_slice[..k],
                densities: prior_nodes,
                interpolation: if target == DefaultCurveTarget::BackwardFlatDefaultDensity {
                    DefaultDensityInterpolation::BackwardFlat
                } else {
                    DefaultDensityInterpolation::Linear
                },
            };
            let left = prior.times.last().copied().unwrap_or(0.);
            let rem = w(1.) - prior.integral(0., left).value;
            let dt = w(times_slice[k]) - w(left);
            let limit = if target == DefaultCurveTarget::BackwardFlatDefaultDensity || k == 0 {
                rem / dt
            } else {
                (rem * 2.) / dt - w(prior_nodes[k - 1])
            };
            let p_sup = limit.to_f64();
            if !p_sup.is_finite() || p_sup <= 0.0 {
                return Err(CreditError::Solver(
                    "default density exhausted survival probability before pillar".into(),
                ));
            }
            let f0 = residual(0.0)?;
            if f0 == 0. {
                return Ok(0.0);
            }
            if f0 > 0.0 {
                return Err(CreditError::Solver(
                    "CDS quote below nonnegative default-density branch".into(),
                ));
            }
            // Stay strictly inside the survivable interval without excluding
            // representable positive tails by a fixed safety margin.
            let mut ceiling = if (limit - w(p_sup)).hi > 0. {
                p_sup.next_up()
            } else {
                p_sup
            };
            let mut lo = 0.0;
            let mut hi = prior_nodes
                .last()
                .copied()
                .unwrap_or(0.)
                .max(0.02)
                .min(0.5 * ceiling);
            loop {
                if hi <= lo || hi >= ceiling {
                    return Err(CreditError::Solver(
                        "default density root not bracketed before survival exhaustion".into(),
                    ));
                }
                match residual(hi) {
                    Ok(value) if value >= 0. => break,
                    Ok(_) => lo = hi,
                    Err(CreditError::InvalidInput | CreditError::ZeroRiskyAnnuity) if lo > 0. => {
                        ceiling = hi
                    }
                    Err(err) => return Err(err),
                }
                hi = (2. * lo).min(lo.midpoint(ceiling));
            }
            // Near exhaustion, one ULP of density can represent a large
            // fraction of the remaining survival. Resolve the local offset.
            (0., hi - lo, lo)
        }
    };
    brent_solve(
        |x| residual(offset + x).unwrap_or(f64::NAN),
        lo,
        hi,
        0.,
        300,
    )
    .map(|x| offset + x)
    .map_err(|e| CreditError::Solver(e.to_string()))
}

impl<T: Real> DefaultProbabilityTermStructure<T> for PiecewiseDefaultCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }
    fn survival_probability(&self, t: f64) -> T {
        self.node_view().survival_probability(t)
    }
    fn hazard_rate(&self, t: f64) -> T {
        self.node_view().hazard_rate(t)
    }
    fn default_density(&self, t: f64) -> T {
        self.node_view().default_density(t)
    }
    fn default_probability(&self, t1: f64, t2: f64) -> T {
        self.node_view().default_probability(t1, t2)
    }
    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        self.node_view().conditional_default_probability(lo, hi)
    }
}

/// Bridge helper pricing an ISDA benchmark via [`IsdaDiscount`] on a [`PiecewiseDefaultCurve`].
#[allow(clippy::too_many_arguments)]
pub fn price_dated_isda_cds_on_piecewise<T: Real>(
    cds: &DatedCds,
    side: ProtectionSide,
    notional: f64,
    spread: T,
    upfront: T,
    recovery: T,
    discount: &IsdaDiscount<T>,
    credit: &PiecewiseDefaultCurve<T>,
    include_settlement_flows: bool,
) -> Result<DatedCdsValue<T>, CreditError> {
    TapeScope::rollback_on_err(|| {
        if *credit.day_counter() != DayCounter::Act365Fixed {
            return Err(CreditError::InvalidInput);
        }
        let sp = credit.to_survival_probability_curve()?;
        price_dated_isda_cds_flags(
            cds,
            side,
            notional,
            spread,
            upfront,
            recovery,
            discount,
            &sp,
            include_settlement_flows,
            include_settlement_flows,
        )
    })
}

/// Convenience helper converting an explicit dated discount factor table (`dates[0] == reference_date`,
/// `dfs[0] == 1.0`) into a [`DiscountCurve`] on `day_counter`.
pub fn dated_discount_curve_from_dates<T: Real>(
    dates: &[Date],
    dfs: &[T],
    day_counter: &DayCounter,
) -> Result<DiscountCurve<T>, CreditError> {
    if dates.len() < 2
        || dates.len() != dfs.len()
        || !dfs[0].all_lanes_finite()
        || (dfs[0].val() - 1.0).abs() > 1e-14
        || dates.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(CreditError::InvalidInput);
    }
    let origin = dates[0];
    let times = dates[1..]
        .iter()
        .map(|&d| day_counter.year_fraction(origin, d, None, None))
        .collect();
    DiscountCurve::try_new(origin, times, dfs[1..].to_vec()).map_err(|_| CreditError::InvalidInput)
}
