//! Dated CDS pricing engines (`MidPointCdsEngine`, `IntegralCdsEngine` matching QuantLib
//! `156c70ecb` `#3076`) and multi-trait `PiecewiseDefaultCurve<T>` bootstrap with exact
//! `Dual` / `Dual2` / `TapeVar` implicit-function sensitivities.

use crate::dated_isda::{DatedCds, DatedCdsValue, IsdaDiscount, price_dated_isda_cds_flags};
use crate::{
    CreditError, DefaultProbabilityTermStructure, ProtectionSide, SurvivalProbabilityCurve,
};
use nalgebra::DMatrix;
use ql_ad::{Dual, Dual2, Real, TapeScope, try_ift_lift_1d};
use ql_curves::{DiscountCurve, SwapValuationDates, YieldTermStructure};
use ql_math::brent_solve;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, cds_maturity,
};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};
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

/// First-order tangent jet over any scalar `S` (`T` during 2nd-order IFT lift) so exact
/// mixed partial derivatives `d^2 R / (d theta_k d param)` require zero finite differences.
#[derive(Clone, Copy, Debug)]
struct Jet1<S: Copy> {
    v: S,
    dv: S,
}

impl<T: Real> Jet1<T> {
    #[inline]
    fn constant(v: T) -> Self {
        Self { v, dv: T::zero() }
    }

    #[inline]
    fn variable(v: f64) -> Self {
        Self {
            v: T::from_f64(v),
            dv: T::one(),
        }
    }

    #[inline]
    fn zero() -> Self {
        Self::constant(T::zero())
    }

    #[inline]
    fn one() -> Self {
        Self::constant(T::one())
    }

    #[inline]
    fn from_f64(x: f64) -> Self {
        Self::constant(T::from_f64(x))
    }

    #[inline]
    fn val(self) -> f64 {
        self.v.val()
    }

    #[inline]
    fn all_lanes_finite(self) -> bool {
        self.v.all_lanes_finite() && self.dv.all_lanes_finite()
    }

    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            dv: e * self.dv,
        }
    }

    #[inline]
    fn ln(self) -> Self {
        Self {
            v: self.v.ln(),
            dv: self.dv / self.v,
        }
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Self {
            v: self.v.ln_1p(),
            dv: self.dv / (T::one() + self.v),
        }
    }
}

impl<T: Real> Neg for Jet1<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            dv: -self.dv,
        }
    }
}

impl<T: Real> Add for Jet1<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            dv: self.dv + rhs.dv,
        }
    }
}

impl<T: Real> AddAssign for Jet1<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.v += rhs.v;
        self.dv += rhs.dv;
    }
}

impl<T: Real> Sub for Jet1<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            dv: self.dv - rhs.dv,
        }
    }
}

impl<T: Real> Mul for Jet1<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            dv: self.dv * rhs.v + self.v * rhs.dv,
        }
    }
}

impl<T: Real> Mul<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            v: self.v * rhs,
            dv: self.dv * rhs,
        }
    }
}

impl<T: Real> Div for Jet1<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self {
            v: self.v / rhs.v,
            dv: (self.dv * rhs.v - self.v * rhs.dv) / (rhs.v * rhs.v),
        }
    }
}

impl<T: Real> Div<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self {
            v: self.v / rhs,
            dv: self.dv / rhs,
        }
    }
}

trait CdsScalar:
    Copy
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
    + Div<Output = Self>
    + Div<f64, Output = Self>
    + Neg<Output = Self>
{
    fn s_zero() -> Self;
    fn s_one() -> Self;
    fn s_from_f64(x: f64) -> Self;
    fn s_val(self) -> f64;
    fn s_finite(self) -> bool;
    fn s_exp(self) -> Self;
    fn s_ln(self) -> Self;
    fn s_ln_1p(self) -> Self;
}

impl<T: Real> CdsScalar for T {
    #[inline]
    fn s_zero() -> Self {
        T::zero()
    }
    #[inline]
    fn s_one() -> Self {
        T::one()
    }
    #[inline]
    fn s_from_f64(x: f64) -> Self {
        T::from_f64(x)
    }
    #[inline]
    fn s_val(self) -> f64 {
        self.val()
    }
    #[inline]
    fn s_finite(self) -> bool {
        self.all_lanes_finite()
    }
    #[inline]
    fn s_exp(self) -> Self {
        self.exp()
    }
    #[inline]
    fn s_ln(self) -> Self {
        self.ln()
    }
    #[inline]
    fn s_ln_1p(self) -> Self {
        self.ln_1p()
    }
}

impl<T: Real> CdsScalar for Jet1<T> {
    #[inline]
    fn s_zero() -> Self {
        Self::zero()
    }
    #[inline]
    fn s_one() -> Self {
        Self::one()
    }
    #[inline]
    fn s_from_f64(x: f64) -> Self {
        Self::from_f64(x)
    }
    #[inline]
    fn s_val(self) -> f64 {
        self.val()
    }
    #[inline]
    fn s_finite(self) -> bool {
        self.all_lanes_finite()
    }
    #[inline]
    fn s_exp(self) -> Self {
        self.exp()
    }
    #[inline]
    fn s_ln(self) -> Self {
        self.ln()
    }
    #[inline]
    fn s_ln_1p(self) -> Self {
        self.ln_1p()
    }
}

type FinalizedCdsTuple<S> = (S, S, S, S, S, S, S, S, S, Option<S>, Option<S>, Option<S>);

#[allow(clippy::too_many_arguments)]
fn finalize_cds_legs<S: CdsScalar>(
    side: ProtectionSide,
    notional: f64,
    running_spread: S,
    upfront: Option<S>,
    recovery_rate: S,
    rebate_fraction: f64,
    unit_protection_mass: S,
    unit_scheduled_premium: S,
    unit_accrual_on_default: S,
    upf_pv01: Option<S>,
    rebate_df: Option<S>,
) -> Result<FinalizedCdsTuple<S>, CreditError> {
    let one_minus_rec = S::s_one() - recovery_rate;
    let default_leg_pos = unit_protection_mass * one_minus_rec * notional;
    let scheduled_pos = running_spread * (unit_scheduled_premium * notional);
    let aod_pos = running_spread * (unit_accrual_on_default * notional);
    let coupon_leg_pos = scheduled_pos + aod_pos;

    let upfront_pos = match (upf_pv01, upfront) {
        (Some(df), Some(u)) => df * (u * notional),
        _ => S::s_zero(),
    };
    let rebate_pos = match rebate_df {
        Some(df) if rebate_fraction != 0.0 => running_spread * (df * (notional * rebate_fraction)),
        _ => S::s_zero(),
    };

    let (
        default_leg_npv,
        coupon_leg_npv,
        scheduled_npv,
        aod_npv,
        upfront_npv,
        rebate_npv,
        upf_sign,
    ) = match side {
        ProtectionSide::Seller => (
            -default_leg_pos,
            coupon_leg_pos,
            scheduled_pos,
            aod_pos,
            upfront_pos,
            -rebate_pos,
            1.0,
        ),
        ProtectionSide::Buyer => (
            default_leg_pos,
            -coupon_leg_pos,
            -scheduled_pos,
            -aod_pos,
            -upfront_pos,
            rebate_pos,
            -1.0,
        ),
    };

    let npv = default_leg_npv + coupon_leg_npv + upfront_npv + rebate_npv;
    let risky_annuity = unit_scheduled_premium + unit_accrual_on_default;
    let unit_rebate = match rebate_df {
        Some(df) if rebate_fraction != 0.0 => df * rebate_fraction,
        _ => S::s_zero(),
    };
    let clean_annuity = risky_annuity - unit_rebate;

    let fair_spread = if clean_annuity.s_val().abs() > 0.0 && risky_annuity.s_val() != 0.0 {
        if running_spread.s_val() != 0.0 {
            let denom = coupon_leg_npv + rebate_npv;
            (denom.s_val() != 0.0).then(|| (-default_leg_npv * running_spread) / denom)
        } else {
            Some((unit_protection_mass * one_minus_rec) / clean_annuity)
        }
    } else {
        None
    };

    let fair_upfront = upf_pv01.and_then(|df| {
        (df.s_val() > 0.0).then(|| {
            ((default_leg_npv + coupon_leg_npv + rebate_npv) * (-upf_sign)) / (df * notional)
        })
    });

    let coupon_leg_bps =
        (running_spread.s_val() != 0.0).then(|| (coupon_leg_npv * 1e-4) / running_spread);
    let upfront_bps = upfront
        .filter(|u| u.s_val() != 0.0)
        .map(|u| (upfront_npv * 1e-4) / u);

    if ![
        npv,
        default_leg_npv,
        coupon_leg_npv,
        scheduled_npv,
        aod_npv,
        upfront_npv,
        rebate_npv,
        risky_annuity,
        clean_annuity,
    ]
    .iter()
    .all(|v| v.s_finite())
        || fair_spread.is_some_and(|v| !v.s_finite())
        || fair_upfront.is_some_and(|v| !v.s_finite())
        || coupon_leg_bps.is_some_and(|v| !v.s_finite())
        || upfront_bps.is_some_and(|v| !v.s_finite())
    {
        return Err(CreditError::InvalidInput);
    }

    Ok((
        npv,
        default_leg_npv,
        coupon_leg_npv,
        scheduled_npv,
        aod_npv,
        upfront_npv,
        rebate_npv,
        risky_annuity,
        clean_annuity,
        fair_spread,
        fair_upfront,
        coupon_leg_bps,
    ))
}

#[allow(clippy::too_many_arguments)]
fn midpoint_core<S: CdsScalar>(
    cds: &DatedCds,
    today: Date,
    settlement_date: Date,
    side: ProtectionSide,
    notional: f64,
    running_spread: S,
    upfront: Option<S>,
    recovery_rate: S,
    settles_accrual: bool,
    pays_at_default_time: bool,
    include_settlement_date_flows: Option<bool>,
    include_todays_cash_flows: Option<bool>,
    mut discount_at: impl FnMut(Date) -> Result<S, CreditError>,
    mut survival_at: impl FnMut(Date) -> Result<S, CreditError>,
    mut default_prob: impl FnMut(Date, Date) -> Result<S, CreditError>,
) -> Result<FinalizedCdsTuple<S>, CreditError> {
    let occurred = |cf: Date, ref_d: Date| {
        cashflow_has_occurred(
            cf,
            ref_d,
            today,
            include_settlement_date_flows,
            include_todays_cash_flows,
        )
    };

    let upf_pv01 = if !occurred(cds.cash_settlement(), settlement_date) {
        Some(discount_at(cds.cash_settlement())?)
    } else {
        None
    };
    let rebate_df =
        if cds.rebate_fraction != 0.0 && !occurred(cds.cash_settlement(), settlement_date) {
            Some(discount_at(cds.cash_settlement())?)
        } else {
            None
        };

    let mut unit_protection_mass = S::s_zero();
    let mut unit_scheduled = S::s_zero();
    let mut unit_aod = S::s_zero();
    let prot_start = cds.protection_start();

    for (i, coupon) in cds.periods.iter().enumerate() {
        if occurred(coupon.pay, settlement_date) {
            continue;
        }
        if occurred(coupon.pay, prot_start) {
            continue;
        }

        let start_date = if i == 0 {
            prot_start
        } else {
            coupon.start.max(prot_start)
        };
        let end_date = coupon.end;
        let effective_start_date = if start_date <= today && today <= end_date {
            today
        } else {
            start_date
        };

        let s_pay = survival_at(coupon.pay)?;
        let df_pay = discount_at(coupon.pay)?;
        unit_scheduled += s_pay * df_pay * coupon.fraction;

        if effective_start_date < end_date {
            let mid_days =
                effective_start_date.days() + (end_date.days() - effective_start_date.days()) / 2;
            let default_date = Date::from_days(mid_days);
            let p = default_prob(effective_start_date, end_date)?;
            let df_def = if pays_at_default_time {
                discount_at(default_date)?
            } else {
                df_pay
            };
            if settles_accrual {
                let acc = if pays_at_default_time {
                    coupon.accrued_fraction(default_date)
                } else {
                    coupon.fraction
                };
                unit_aod += p * df_def * acc;
            }
            unit_protection_mass += p * df_def;
        }
    }

    finalize_cds_legs(
        side,
        notional,
        running_spread,
        upfront,
        recovery_rate,
        cds.rebate_fraction,
        unit_protection_mass,
        unit_scheduled,
        unit_aod,
        upf_pv01,
        rebate_df,
    )
}

#[allow(clippy::too_many_arguments)]
fn integral_core<S: CdsScalar>(
    cds: &DatedCds,
    integration_step: Period,
    today: Date,
    settlement_date: Date,
    side: ProtectionSide,
    notional: f64,
    running_spread: S,
    upfront: Option<S>,
    recovery_rate: S,
    settles_accrual: bool,
    pays_at_default_time: bool,
    include_settlement_date_flows: Option<bool>,
    include_todays_cash_flows: Option<bool>,
    mut discount_at: impl FnMut(Date) -> Result<S, CreditError>,
    mut survival_at: impl FnMut(Date) -> Result<S, CreditError>,
    mut default_prob: impl FnMut(Date, Date) -> Result<S, CreditError>,
) -> Result<FinalizedCdsTuple<S>, CreditError> {
    if integration_step == Period::Days(0)
        || integration_step == Period::Months(0)
        || integration_step == Period::Weeks(0)
        || integration_step == Period::Years(0)
    {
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

    let upf_pv01 = if !occurred(cds.cash_settlement(), settlement_date) {
        Some(discount_at(cds.cash_settlement())?)
    } else {
        None
    };
    let rebate_df =
        if cds.rebate_fraction != 0.0 && !occurred(cds.cash_settlement(), settlement_date) {
            Some(discount_at(cds.cash_settlement())?)
        } else {
            None
        };

    let mut unit_protection_mass = S::s_zero();
    let mut unit_scheduled = S::s_zero();
    let mut unit_aod = S::s_zero();
    let prot_start = cds.protection_start();

    for (i, coupon) in cds.periods.iter().enumerate() {
        if occurred(coupon.pay, settlement_date) {
            continue;
        }
        if occurred(coupon.pay, prot_start) {
            continue;
        }

        let start_date = if i == 0 {
            prot_start
        } else {
            coupon.start.max(prot_start)
        };
        let end_date = coupon.end;
        let effective_start_date = if start_date <= today && today <= end_date {
            today
        } else {
            start_date
        };

        let s_pay = survival_at(coupon.pay)?;
        let df_pay = discount_at(coupon.pay)?;
        unit_scheduled += s_pay * df_pay * coupon.fraction;

        if effective_start_date >= end_date {
            continue;
        }

        let mut d0 = effective_start_date;
        let mut d1 = d0.add_period(integration_step, false).min(end_date);
        if d1 <= d0 {
            return Err(CreditError::InvalidInput);
        }
        while d0 < end_date {
            let b = if pays_at_default_time {
                discount_at(d1)?
            } else {
                df_pay
            };
            let dp = default_prob(d0, d1)?;
            if settles_accrual {
                let acc = if pays_at_default_time {
                    coupon.accrued_fraction(d1)
                } else {
                    coupon.fraction
                };
                unit_aod += dp * b * acc;
            }
            unit_protection_mass += dp * b;
            d0 = d1;
            if d0 < end_date {
                let next = d0.add_period(integration_step, false).min(end_date);
                if next <= d0 {
                    return Err(CreditError::InvalidInput);
                }
                d1 = next;
            }
        }
    }

    finalize_cds_legs(
        side,
        notional,
        running_spread,
        upfront,
        recovery_rate,
        cds.rebate_fraction,
        unit_protection_mass,
        unit_scheduled,
        unit_aod,
        upf_pv01,
        rebate_df,
    )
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
    if !p.all_lanes_finite() || p.val() < -64.0 * f64::EPSILON {
        return Err(CreditError::InvalidInput);
    }
    Ok(p)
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
        TapeScope::rollback_on_err(|| {
            validate_pricing_spec(spec)?;
            let settlement_date = discount.reference_date();
            let (
                npv,
                default_leg_npv,
                coupon_leg_npv,
                scheduled_premium_npv,
                accrual_on_default_npv,
                upfront_npv,
                accrual_rebate_npv,
                risky_annuity,
                clean_annuity,
                fair_spread,
                fair_upfront,
                coupon_leg_bps,
            ) = midpoint_core(
                cds,
                spec.evaluation_date,
                settlement_date,
                spec.side,
                spec.notional,
                spec.running_spread,
                spec.upfront,
                spec.recovery_rate,
                spec.settles_accrual,
                spec.pays_at_default_time,
                self.include_settlement_date_flows,
                self.include_todays_cash_flows,
                |d| eval_discount_at(discount, discount_clock, d),
                |d| eval_survival_at(credit, credit_clock, d),
                |d1, d2| eval_default_prob_between(credit, credit_clock, d1, d2),
            )?;
            let upfront_bps = spec
                .upfront
                .filter(|u| u.val() != 0.0)
                .map(|u| upfront_npv * T::from_f64(1e-4) / u);
            Ok(DatedCdsEngineResult {
                npv,
                default_leg_npv,
                coupon_leg_npv,
                scheduled_premium_npv,
                accrual_on_default_npv,
                upfront_npv,
                accrual_rebate_npv,
                risky_annuity,
                clean_annuity,
                fair_spread,
                fair_upfront,
                coupon_leg_bps,
                upfront_bps,
            })
        })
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
        TapeScope::rollback_on_err(|| {
            validate_pricing_spec(spec)?;
            let settlement_date = discount.reference_date();
            let (
                npv,
                default_leg_npv,
                coupon_leg_npv,
                scheduled_premium_npv,
                accrual_on_default_npv,
                upfront_npv,
                accrual_rebate_npv,
                risky_annuity,
                clean_annuity,
                fair_spread,
                fair_upfront,
                coupon_leg_bps,
            ) = integral_core(
                cds,
                self.integration_step,
                spec.evaluation_date,
                settlement_date,
                spec.side,
                spec.notional,
                spec.running_spread,
                spec.upfront,
                spec.recovery_rate,
                spec.settles_accrual,
                spec.pays_at_default_time,
                self.include_settlement_date_flows,
                self.include_todays_cash_flows,
                |d| eval_discount_at(discount, discount_clock, d),
                |d| eval_survival_at(credit, credit_clock, d),
                |d1, d2| eval_default_prob_between(credit, credit_clock, d1, d2),
            )?;
            let upfront_bps = spec
                .upfront
                .filter(|u| u.val() != 0.0)
                .map(|u| upfront_npv * T::from_f64(1e-4) / u);
            Ok(DatedCdsEngineResult {
                npv,
                default_leg_npv,
                coupon_leg_npv,
                scheduled_premium_npv,
                accrual_on_default_npv,
                upfront_npv,
                accrual_rebate_npv,
                risky_annuity,
                clean_annuity,
                fair_spread,
                fair_upfront,
                coupon_leg_bps,
                upfront_bps,
            })
        })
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
    let protection_start = evaluation_date.add_days(settlement_days);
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
        protection_start.add_period(tenor, false)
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
        protection_start.add_days(-1)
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

#[inline]
fn eval_survival_from_nodes<S: CdsScalar>(
    target: DefaultCurveTarget,
    pillar_times: &[f64],
    nodes: &[S],
    t: f64,
) -> Result<S, CreditError> {
    if !t.is_finite() || t < 0.0 {
        return Err(CreditError::InvalidInput);
    }
    if t == 0.0 {
        return Ok(S::s_one());
    }
    let n = pillar_times.len().min(nodes.len());
    if n == 0 {
        return Err(CreditError::InvalidInput);
    }
    match target {
        DefaultCurveTarget::LogLinearSurvival => {
            for i in 0..n {
                let s_prev = if i == 0 { S::s_one() } else { nodes[i - 1] };
                let s_cur = nodes[i];
                let t_prev = if i == 0 { 0.0 } else { pillar_times[i - 1] };
                let t_cur = pillar_times[i];
                if s_cur.s_val() <= 0.0 || s_cur.s_val() > s_prev.s_val() {
                    return Err(CreditError::InvalidInput);
                }
                if t <= t_cur {
                    let w = (t - t_prev) / (t_cur - t_prev);
                    let log_ratio =
                        if (s_cur.s_val() - s_prev.s_val()).abs() <= 0.5 * s_prev.s_val() {
                            ((s_cur - s_prev) / s_prev).s_ln_1p()
                        } else {
                            s_cur.s_ln() - s_prev.s_ln()
                        };
                    return Ok(s_prev * (log_ratio * w).s_exp());
                }
            }
            let s_prev = if n == 1 { S::s_one() } else { nodes[n - 2] };
            let s_last = nodes[n - 1];
            let dt_last = pillar_times[n - 1] - if n == 1 { 0.0 } else { pillar_times[n - 2] };
            let log_ratio = if (s_last.s_val() - s_prev.s_val()).abs() <= 0.5 * s_prev.s_val() {
                ((s_last - s_prev) / s_prev).s_ln_1p()
            } else {
                s_last.s_ln() - s_prev.s_ln()
            };
            let h_last = -log_ratio / dt_last;
            Ok(s_last * (-h_last * (t - pillar_times[n - 1])).s_exp())
        }
        DefaultCurveTarget::BackwardFlatHazard => {
            let mut acc = S::s_zero();
            let mut left = 0.0;
            for i in 0..n {
                if nodes[i].s_val() < 0.0 {
                    return Err(CreditError::InvalidInput);
                }
                let right = pillar_times[i];
                if t <= right {
                    acc += nodes[i] * (t - left);
                    return Ok((-acc).s_exp());
                }
                acc += nodes[i] * (right - left);
                left = right;
            }
            acc += nodes[n - 1] * (t - left);
            Ok((-acc).s_exp())
        }
        DefaultCurveTarget::LinearHazard => {
            let mut acc = S::s_zero();
            let mut left = 0.0;
            for i in 0..n {
                let h0 = if i == 0 { nodes[0] } else { nodes[i - 1] };
                let h1 = nodes[i];
                if h1.s_val() < 0.0 {
                    return Err(CreditError::InvalidInput);
                }
                let right = pillar_times[i];
                let dt_seg = right - left;
                if t <= right {
                    let dt = t - left;
                    let slope = (h1 - h0) / dt_seg;
                    acc += (h0 + slope * (0.5 * dt)) * dt;
                    return Ok((-acc).s_exp());
                }
                acc += (h0 + h1) * (0.5 * dt_seg);
                left = right;
            }
            acc += nodes[n - 1] * (t - left);
            Ok((-acc).s_exp())
        }
        DefaultCurveTarget::BackwardFlatDefaultDensity
        | DefaultCurveTarget::LinearDefaultDensity => {
            let mut cum = S::s_zero();
            let mut left = 0.0;
            for i in 0..n {
                let p0 = if i == 0 { nodes[0] } else { nodes[i - 1] };
                let p1 = nodes[i];
                if p1.s_val() < 0.0 {
                    return Err(CreditError::InvalidInput);
                }
                let right = pillar_times[i];
                let dt_seg = right - left;
                if t <= right {
                    let dt = t - left;
                    let seg = if target == DefaultCurveTarget::BackwardFlatDefaultDensity {
                        p1 * dt
                    } else {
                        let slope = (p1 - p0) / dt_seg;
                        (p0 + slope * (0.5 * dt)) * dt
                    };
                    let s = S::s_one() - (cum + seg);
                    if !s.s_finite() || s.s_val() <= 0.0 {
                        return Err(CreditError::InvalidInput);
                    }
                    return Ok(s);
                }
                let seg = if target == DefaultCurveTarget::BackwardFlatDefaultDensity {
                    p1 * dt_seg
                } else {
                    (p0 + p1) * (0.5 * dt_seg)
                };
                cum += seg;
                let s_pillar = S::s_one() - cum;
                if !s_pillar.s_finite() || s_pillar.s_val() <= 0.0 {
                    return Err(CreditError::InvalidInput);
                }
                left = right;
            }
            cum += nodes[n - 1] * (t - left);
            let s = S::s_one() - cum;
            if !s.s_finite() {
                return Err(CreditError::InvalidInput);
            }
            if s.s_val() <= 0.0 {
                return Ok(S::s_zero());
            }
            Ok(s)
        }
    }
}

#[inline]
fn eval_default_prob_from_nodes<S: CdsScalar>(
    target: DefaultCurveTarget,
    pillar_times: &[f64],
    nodes: &[S],
    t1: f64,
    t2: f64,
) -> Result<S, CreditError> {
    if t2 <= t1 {
        return Ok(S::s_zero());
    }
    let s1 = eval_survival_from_nodes(target, pillar_times, nodes, t1)?;
    let s2 = eval_survival_from_nodes(target, pillar_times, nodes, t2)?;
    Ok(s1 - s2)
}

#[inline]
fn isda_interval_terms<S: CdsScalar>(
    p0: S,
    p1: S,
    q0: S,
    q1: S,
    a: f64,
    b: f64,
    coupon_start: f64,
) -> (S, S) {
    let fh = if (p0.s_val() - p1.s_val()).abs() <= 0.5 * p1.s_val() {
        ((p0 - p1) / p1).s_ln_1p()
    } else {
        p0.s_ln() - p1.s_ln()
    };
    let hh = if (q0.s_val() - q1.s_val()).abs() <= 0.5 * q1.s_val() {
        ((q0 - q1) / q1).s_ln_1p()
    } else {
        q0.s_ln() - q1.s_ln()
    };
    let x = fh + hh;
    let du = b - a;
    let tau0 = a - coupon_start;
    if x.s_val().abs() < 1e-4 {
        let hh_p0_q0 = hh * p0 * q0;
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x2 * x2;
        let poly3 = S::s_one() - x * 0.5 + x2 / 6.0 - x3 / 24.0;
        let h = hh_p0_q0 * (poly3 + x4 / 120.0);
        let aod =
            hh_p0_q0 * (poly3 * tau0 + (S::s_from_f64(0.5) - x / 3.0 + x2 / 8.0 - x3 / 30.0) * du);
        (h, aod)
    } else {
        let hh_over_x = hh / x;
        let p1_q1 = p1 * q1;
        let dpq = p0 * q0 - p1_q1;
        let h = hh_over_x * dpq;
        let aod = hh_over_x * (((dpq / x) - p1_q1) * du + dpq * tau0);
        (h, aod)
    }
}

#[allow(clippy::too_many_arguments)]
fn isda_core<S: CdsScalar>(
    cds: &DatedCds,
    eval: Date,
    notional: f64,
    running_spread: S,
    upfront: Option<S>,
    recovery_rate: S,
    include_today_cash: bool,
    discount_knots: &[f64],
    credit_knots: &[f64],
    mut discount_t: impl FnMut(f64) -> Result<S, CreditError>,
    mut survival_t: impl FnMut(f64) -> Result<S, CreditError>,
) -> Result<(Option<S>, Option<S>), CreditError> {
    if !cds.basis.is_finite() {
        return Err(CreditError::InvalidInput);
    }
    let step = Date::from_days(
        eval.days()
            .checked_add(1)
            .ok_or(CreditError::InvalidInput)?,
    )
    .max(cds.protection_start());
    let t_of = |d: Date| (i64::from(d.days()) - i64::from(eval.days())) as f64 / 365.0;
    let prior = |d: Date| (i64::from(d.days()) - i64::from(eval.days()) - 1) as f64 / 365.0;

    let mut knots = Vec::with_capacity(discount_knots.len() + credit_knots.len());
    knots.extend(
        discount_knots
            .iter()
            .copied()
            .filter(|&x| x.is_finite() && x > 0.0),
    );
    knots.extend(
        credit_knots
            .iter()
            .copied()
            .filter(|&x| x.is_finite() && x > 0.0),
    );
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*b - *a).abs() <= 1e-14);

    let integrate = |disc: &mut dyn FnMut(f64) -> Result<S, CreditError>,
                     surv: &mut dyn FnMut(f64) -> Result<S, CreditError>,
                     start: f64,
                     end: f64,
                     origin: f64|
     -> Result<(S, S), CreditError> {
        let mut mass = S::s_zero();
        let mut accrual = S::s_zero();
        if end <= start {
            return Ok((mass, accrual));
        }
        let interior =
            &knots[knots.partition_point(|&x| x <= start)..knots.partition_point(|&x| x < end)];
        let mut a = start;
        let mut p0 = disc(a)?;
        let mut q0 = surv(a)?;
        for b in interior.iter().copied().chain(std::iter::once(end)) {
            let p1 = disc(b)?;
            let q1 = surv(b)?;
            let (h, aod) = isda_interval_terms(p0, p1, q0, q1, a, b, origin);
            mass += h;
            accrual += aod;
            a = b;
            p0 = p1;
            q0 = q1;
        }
        Ok((mass, accrual))
    };

    let (unit_mass, _) = integrate(
        &mut discount_t,
        &mut survival_t,
        prior(step),
        t_of(cds.maturity()),
        0.0,
    )?;
    let mut unit_premium = S::s_zero();
    let mut unit_aod = S::s_zero();
    for p in &cds.periods {
        if p.pay > step {
            unit_premium += discount_t(t_of(p.pay))? * survival_t(prior(p.pay))? * p.fraction;
        }
        if p.end > step {
            let (_, ao) = integrate(
                &mut discount_t,
                &mut survival_t,
                prior(p.start.max(step)),
                prior(p.pay),
                prior(p.start) - 0.5 / 365.0,
            )?;
            unit_aod += ao * (365.0 / cds.basis);
        }
    }

    let cash_entitled = cds.cash > eval || (include_today_cash && cds.cash == eval);
    let cash_df = if cash_entitled {
        Some(discount_t(t_of(cds.cash))?)
    } else {
        None
    };

    let (_, _, _, _, _, _, _, _, _, fair_spread, fair_upfront, _) = finalize_cds_legs(
        ProtectionSide::Buyer,
        notional,
        running_spread,
        upfront,
        recovery_rate,
        cds.rebate_fraction,
        unit_mass,
        unit_premium,
        unit_aod,
        cash_df,
        cash_df,
    )?;
    Ok((fair_spread, fair_upfront))
}

#[allow(clippy::too_many_arguments)]
fn helper_implied_quote_scalar<S: CdsScalar>(
    cds: &DatedCds,
    quote_is_upfront: bool,
    running_spread: S,
    upfront: Option<S>,
    recovery_rate: S,
    settles_accrual: bool,
    pays_at_default_time: bool,
    engine: CdsBootstrapEngine,
    evaluation_date: Date,
    settlement_date: Date,
    credit_ref: Date,
    credit_clock: &DayCounter,
    target: DefaultCurveTarget,
    pillar_times: &[f64],
    nodes: &[S],
    discount_knots: &[f64],
    mut discount_date: impl FnMut(Date) -> Result<S, CreditError>,
    mut discount_time: impl FnMut(f64) -> Result<S, CreditError>,
) -> Result<S, CreditError> {
    let include_today = quote_is_upfront.then_some(true);
    let surv_at = |d: Date| -> Result<S, CreditError> {
        if d < credit_ref {
            return Err(CreditError::InvalidInput);
        }
        if d == credit_ref {
            return Ok(S::s_one());
        }
        let t = credit_clock.year_fraction(credit_ref, d, None, None);
        eval_survival_from_nodes(target, pillar_times, nodes, t)
    };
    let def_prob = |d1: Date, d2: Date| -> Result<S, CreditError> {
        if d1 > d2 || d2 < credit_ref {
            return Err(CreditError::InvalidInput);
        }
        if d1 == d2 || d2 == credit_ref {
            return Ok(S::s_zero());
        }
        let t1 = if d1 <= credit_ref {
            0.0
        } else {
            credit_clock.year_fraction(credit_ref, d1, None, None)
        };
        let t2 = credit_clock.year_fraction(credit_ref, d2, None, None);
        eval_default_prob_from_nodes(target, pillar_times, nodes, t1, t2)
    };

    let (fair_spread, fair_upfront) = match engine {
        CdsBootstrapEngine::MidPoint => {
            let (_, _, _, _, _, _, _, _, _, fs, fu, _) = midpoint_core(
                cds,
                evaluation_date,
                settlement_date,
                ProtectionSide::Buyer,
                100.0,
                running_spread,
                upfront,
                recovery_rate,
                settles_accrual,
                pays_at_default_time,
                None,
                include_today,
                &mut discount_date,
                surv_at,
                def_prob,
            )?;
            (fs, fu)
        }
        CdsBootstrapEngine::Integral { step } => {
            let (_, _, _, _, _, _, _, _, _, fs, fu, _) = integral_core(
                cds,
                step,
                evaluation_date,
                settlement_date,
                ProtectionSide::Buyer,
                100.0,
                running_spread,
                upfront,
                recovery_rate,
                settles_accrual,
                pays_at_default_time,
                None,
                include_today,
                &mut discount_date,
                surv_at,
                def_prob,
            )?;
            (fs, fu)
        }
        CdsBootstrapEngine::Isda => {
            if !matches!(
                target,
                DefaultCurveTarget::LogLinearSurvival | DefaultCurveTarget::BackwardFlatHazard
            ) || *credit_clock != DayCounter::Act365Fixed
                || credit_ref != evaluation_date
                || settlement_date != evaluation_date
                || !settles_accrual
                || !pays_at_default_time
            {
                return Err(CreditError::InvalidInput);
            }
            isda_core(
                cds,
                evaluation_date,
                100.0,
                running_spread,
                upfront,
                recovery_rate,
                quote_is_upfront,
                discount_knots,
                pillar_times,
                &mut discount_time,
                |t| eval_survival_from_nodes(target, pillar_times, nodes, t),
            )?
        }
    };

    if quote_is_upfront {
        fair_upfront.ok_or(CreditError::InvalidInput)
    } else {
        fair_spread.ok_or(CreditError::ZeroRiskyAnnuity)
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
                || nodes.iter().any(|x| !x.all_lanes_finite())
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
            let _ = eval_survival_from_nodes(
                target,
                &pillar_times,
                &nodes,
                pillar_times[pillar_times.len() - 1],
            )?;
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
    /// (compatible with [`IsdaCdsEngine`] / [`price_dated_isda_cds`](crate::price_dated_isda_cds)).
    pub fn to_survival_probability_curve(
        &self,
    ) -> Result<SurvivalProbabilityCurve<T>, CreditError> {
        TapeScope::rollback_on_err(|| match self.target {
            DefaultCurveTarget::BackwardFlatHazard => SurvivalProbabilityCurve::try_new(
                self.reference_date,
                self.pillar_times.clone(),
                self.nodes.clone(),
            ),
            DefaultCurveTarget::LogLinearSurvival => {
                let mut hazards = Vec::with_capacity(self.nodes.len());
                for i in 0..self.nodes.len() {
                    let s_prev = if i == 0 { T::one() } else { self.nodes[i - 1] };
                    let s_cur = self.nodes[i];
                    let dt = self.pillar_times[i]
                        - if i == 0 {
                            0.0
                        } else {
                            self.pillar_times[i - 1]
                        };
                    let log_ratio = if (s_cur.val() - s_prev.val()).abs() <= 0.5 * s_prev.val() {
                        ((s_cur - s_prev) / s_prev).ln_1p()
                    } else {
                        s_cur.ln() - s_prev.ln()
                    };
                    hazards.push((-log_ratio / dt).max_val(T::zero()));
                }
                SurvivalProbabilityCurve::try_new(
                    self.reference_date,
                    self.pillar_times.clone(),
                    hazards,
                )
            }
            _ => Err(CreditError::InvalidInput),
        })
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
            let settlement_date = discount.reference_date();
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
                if p_date <= prev_date {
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

            let discount_knots = discount.integration_knots().to_vec();
            let mut primal_nodes: Vec<f64> = Vec::with_capacity(helpers.len());
            let mut lifted_nodes: Vec<T> = Vec::with_capacity(helpers.len());

            for (k, h) in helpers.iter().enumerate() {
                let t_prev = if k == 0 { 0.0 } else { pillar_times[k - 1] };
                let t_cur = pillar_times[k];
                let dt_k = t_cur - t_prev;
                let times_slice = &pillar_times[..=k];

                let (quote_is_upfront, run_spread_f64, opt_upf_f64, target_q_f64) = match h.quote {
                    DatedCdsHelperQuote::ParSpread(s) => (false, 0.01, None, s.val()),
                    DatedCdsHelperQuote::Upfront {
                        running_spread,
                        upfront,
                    } => (true, running_spread, Some(0.01), upfront.val()),
                };
                let rec_f64 = h.recovery_rate.val();

                let eval_primal = |cand: f64| -> Result<f64, CreditError> {
                    let mut trial = Vec::with_capacity(k + 1);
                    trial.extend_from_slice(&primal_nodes);
                    trial.push(cand);
                    let imp = helper_implied_quote_scalar(
                        &h.cds,
                        quote_is_upfront,
                        run_spread_f64,
                        opt_upf_f64,
                        rec_f64,
                        h.settles_accrual,
                        h.pays_at_default_time,
                        h.engine,
                        evaluation_date,
                        settlement_date,
                        reference_date,
                        &day_counter,
                        target,
                        times_slice,
                        &trial,
                        &discount_knots,
                        |d| Ok(eval_discount_at(discount, discount_clock, d)?.val()),
                        |t| {
                            let df = discount.discount_factor(t);
                            (df.all_lanes_finite() && df.val() > 0.0)
                                .then_some(df.val())
                                .ok_or(CreditError::InvalidInput)
                        },
                    )?;
                    Ok(imp - target_q_f64)
                };

                let root = solve_pillar_primal(
                    target,
                    k,
                    dt_k,
                    &pillar_times[..=k],
                    &primal_nodes,
                    eval_primal,
                )?;

                // Exact scalar 1st & 2nd derivatives w.r.t. theta_k on primal parameters via Dual2<1>.
                let mut d2_nodes: Vec<Dual2<1>> = primal_nodes[..k]
                    .iter()
                    .copied()
                    .map(Dual2::from_value)
                    .collect();
                d2_nodes.push(Dual2::variable(root, 0));
                let imp_d2 = helper_implied_quote_scalar(
                    &h.cds,
                    quote_is_upfront,
                    Dual2::from_value(run_spread_f64),
                    opt_upf_f64.map(Dual2::from_value),
                    Dual2::from_value(rec_f64),
                    h.settles_accrual,
                    h.pays_at_default_time,
                    h.engine,
                    evaluation_date,
                    settlement_date,
                    reference_date,
                    &day_counter,
                    target,
                    times_slice,
                    &d2_nodes,
                    &discount_knots,
                    |d| {
                        Ok(Dual2::from_value(
                            eval_discount_at(discount, discount_clock, d)?.val(),
                        ))
                    },
                    |t| Ok(Dual2::from_value(discount.discount_factor(t).val())),
                )?;
                let fx0 = imp_d2.d1[0];
                let fxx = imp_d2.d2[0][0];

                let target_q_t = h.quote.market_quote();
                let run_spread_t = T::from_f64(run_spread_f64);
                let opt_upf_t = opt_upf_f64.map(T::from_f64);
                let prior_lifted = &lifted_nodes;

                let theta_lifted = if T::needs_second_order() {
                    // Exact analytical mixed partials via Jet1<T> — zero finite differences!
                    let mut jet_nodes: Vec<Jet1<T>> =
                        prior_lifted.iter().copied().map(Jet1::constant).collect();
                    jet_nodes.push(Jet1::variable(root));
                    let imp_jet = helper_implied_quote_scalar(
                        &h.cds,
                        quote_is_upfront,
                        Jet1::constant(run_spread_t),
                        opt_upf_t.map(Jet1::constant),
                        Jet1::constant(h.recovery_rate),
                        h.settles_accrual,
                        h.pays_at_default_time,
                        h.engine,
                        evaluation_date,
                        settlement_date,
                        reference_date,
                        &day_counter,
                        target,
                        times_slice,
                        &jet_nodes,
                        &discount_knots,
                        |d| {
                            Ok(Jet1::constant(eval_discount_at(
                                discount,
                                discount_clock,
                                d,
                            )?))
                        },
                        |t| {
                            let df = discount.discount_factor(t);
                            (df.all_lanes_finite() && df.val() > 0.0)
                                .then_some(Jet1::constant(df))
                                .ok_or(CreditError::InvalidInput)
                        },
                    )?;
                    let r_eval = imp_jet.v - target_q_t;
                    let f_x = imp_jet.dv;
                    try_ift_lift_1d(root, |_| r_eval, f_x, fxx)
                        .map_err(|e| CreditError::Solver(e.to_string()))?
                } else {
                    try_ift_lift_1d(
                        root,
                        |cand_t| {
                            let mut trial_t = Vec::with_capacity(k + 1);
                            trial_t.extend_from_slice(prior_lifted);
                            trial_t.push(cand_t);
                            helper_implied_quote_scalar(
                                &h.cds,
                                quote_is_upfront,
                                run_spread_t,
                                opt_upf_t,
                                h.recovery_rate,
                                h.settles_accrual,
                                h.pays_at_default_time,
                                h.engine,
                                evaluation_date,
                                settlement_date,
                                reference_date,
                                &day_counter,
                                target,
                                times_slice,
                                &trial_t,
                                &discount_knots,
                                |d| eval_discount_at(discount, discount_clock, d),
                                |t| {
                                    let df = discount.discount_factor(t);
                                    (df.all_lanes_finite() && df.val() > 0.0)
                                        .then_some(df)
                                        .ok_or(CreditError::InvalidInput)
                                },
                            )
                            .map(|imp| imp - target_q_t)
                            .unwrap_or_else(|_| T::from_f64(f64::NAN))
                        },
                        T::from_f64(fx0),
                        fxx,
                    )
                    .map_err(|e| CreditError::Solver(e.to_string()))?
                };

                primal_nodes.push(theta_lifted.val());
                lifted_nodes.push(theta_lifted);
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
        let settlement_date = discount.reference_date();
        let discount_knots = discount.integration_knots().to_vec();
        let mut dual_nodes: Vec<Dual<1>> =
            curve.nodes.iter().copied().map(Dual::from_value).collect();
        let mut jacobian = DMatrix::<f64>::zeros(n, n);
        let mut implied_quotes = vec![0.0; n];

        for j in 0..n {
            dual_nodes[j].d[0] = 1.0;
            for (i, h) in helpers.iter().enumerate().skip(j) {
                let (quote_is_upfront, run_s, opt_u) = match h.quote {
                    DatedCdsHelperQuote::ParSpread(_) => (false, 0.01, None),
                    DatedCdsHelperQuote::Upfront { running_spread, .. } => {
                        (true, running_spread, Some(0.01))
                    }
                };
                let imp = helper_implied_quote_scalar(
                    &h.cds,
                    quote_is_upfront,
                    Dual::from_value(run_s),
                    opt_u.map(Dual::from_value),
                    Dual::from_value(h.recovery_rate),
                    h.settles_accrual,
                    h.pays_at_default_time,
                    h.engine,
                    evaluation_date,
                    settlement_date,
                    reference_date,
                    &day_counter,
                    target,
                    &curve.pillar_times[..=i],
                    &dual_nodes[..=i],
                    &discount_knots,
                    |d| {
                        Ok(Dual::from_value(eval_discount_at(
                            discount,
                            discount_clock,
                            d,
                        )?))
                    },
                    |t| Ok(Dual::from_value(discount.discount_factor(t))),
                )?;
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
    match target {
        DefaultCurveTarget::LogLinearSurvival => {
            let s_max = if k == 0 { 1.0 } else { prior_nodes[k - 1] };
            // At S_k = s_max (zero incremental hazard), implied quote is minimal.
            let f_hi = residual(s_max)?;
            if f_hi.abs() <= 1e-15 {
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
            brent_solve(|s| residual(s).unwrap_or(f64::NAN), lo, hi, 1e-15, 300)
                .map_err(|e| CreditError::Solver(e.to_string()))
        }
        DefaultCurveTarget::BackwardFlatHazard | DefaultCurveTarget::LinearHazard => {
            let f0 = residual(0.0)?;
            if f0.abs() <= 1e-15 {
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
            brent_solve(|h| residual(h).unwrap_or(f64::NAN), lo, hi, 1e-15, 300)
                .map_err(|e| CreditError::Solver(e.to_string()))
        }
        DefaultCurveTarget::BackwardFlatDefaultDensity
        | DefaultCurveTarget::LinearDefaultDensity => {
            // Compute cumulative default probability up to t_{k-1}.
            let mut cum_prev = 0.0;
            for i in 0..k {
                let p0 = if i == 0 {
                    prior_nodes[0]
                } else {
                    prior_nodes[i - 1]
                };
                let p1 = prior_nodes[i];
                let dt_i = times_slice[i] - if i == 0 { 0.0 } else { times_slice[i - 1] };
                cum_prev += if target == DefaultCurveTarget::BackwardFlatDefaultDensity {
                    p1 * dt_i
                } else {
                    0.5 * (p0 + p1) * dt_i
                };
            }
            let rem = 1.0 - cum_prev;
            let p_sup = if target == DefaultCurveTarget::BackwardFlatDefaultDensity || k == 0 {
                rem / dt_k
            } else {
                (2.0 * rem) / dt_k - prior_nodes[k - 1]
            };
            if !p_sup.is_finite() || p_sup <= 0.0 {
                return Err(CreditError::Solver(
                    "default density exhausted survival probability before pillar".into(),
                ));
            }
            let f0 = residual(0.0)?;
            if f0.abs() <= 1e-15 {
                return Ok(0.0);
            }
            if f0 > 0.0 {
                return Err(CreditError::Solver(
                    "CDS quote below nonnegative default-density branch".into(),
                ));
            }
            let max_safe = p_sup * (1.0 - 1e-12);
            let mut lo = 0.0;
            let mut hi = (if k == 0 {
                0.02
            } else {
                prior_nodes[k - 1].max(0.02)
            })
            .min(0.5 * max_safe);
            let mut bracketed = false;
            for _ in 0..64 {
                if let Ok(fh) = residual(hi)
                    && fh >= 0.0
                {
                    bracketed = true;
                    break;
                }
                lo = hi;
                let next = (2.0 * hi).min(0.5 * (hi + max_safe));
                if next <= hi + 1e-15 * max_safe {
                    break;
                }
                hi = next;
            }
            if !bracketed
                && let Ok(fh) = residual(max_safe)
                && fh >= 0.0
            {
                hi = max_safe;
                bracketed = true;
            }
            if !bracketed {
                return Err(CreditError::Solver(
                    "default density root not bracketed before survival exhaustion".into(),
                ));
            }
            brent_solve(|p| residual(p).unwrap_or(f64::NAN), lo, hi, 1e-15, 300)
                .map_err(|e| CreditError::Solver(e.to_string()))
        }
    }
}

impl<T: Real> DefaultProbabilityTermStructure<T> for PiecewiseDefaultCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn survival_probability(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= 0.0 {
            return T::one();
        }
        eval_survival_from_nodes(self.target, &self.pillar_times, &self.nodes, t)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }

    fn hazard_rate(&self, t: f64) -> T {
        if t.is_nan() || t < 0.0 {
            return T::from_f64(f64::NAN);
        }
        let n = self.nodes.len();
        match self.target {
            DefaultCurveTarget::BackwardFlatHazard => {
                let idx = self.pillar_times.partition_point(|&tau| tau < t).min(n - 1);
                self.nodes[idx]
            }
            DefaultCurveTarget::LinearHazard => {
                if t == 0.0 || t <= self.pillar_times[0] {
                    return self.nodes[0];
                }
                if t >= self.pillar_times[n - 1] {
                    return self.nodes[n - 1];
                }
                let idx = self
                    .pillar_times
                    .partition_point(|&tau| tau < t)
                    .clamp(1, n - 1);
                let t0 = self.pillar_times[idx - 1];
                let t1 = self.pillar_times[idx];
                let w = (t - t0) / (t1 - t0);
                self.nodes[idx - 1] + (self.nodes[idx] - self.nodes[idx - 1]) * w
            }
            DefaultCurveTarget::LogLinearSurvival => {
                let idx = self.pillar_times.partition_point(|&tau| tau < t).min(n - 1);
                let s_prev = if idx == 0 {
                    T::one()
                } else {
                    self.nodes[idx - 1]
                };
                let s_cur = self.nodes[idx];
                let dt = self.pillar_times[idx]
                    - if idx == 0 {
                        0.0
                    } else {
                        self.pillar_times[idx - 1]
                    };
                let log_ratio = if (s_cur.val() - s_prev.val()).abs() <= 0.5 * s_prev.val() {
                    ((s_cur - s_prev) / s_prev).ln_1p()
                } else {
                    s_cur.ln() - s_prev.ln()
                };
                -log_ratio / dt
            }
            DefaultCurveTarget::BackwardFlatDefaultDensity
            | DefaultCurveTarget::LinearDefaultDensity => {
                let s = self.survival_probability(t);
                if !s.all_lanes_finite() || s.val() <= 0.0 {
                    return T::from_f64(f64::NAN);
                }
                self.default_density(t) / s
            }
        }
    }

    fn default_density(&self, t: f64) -> T {
        if t.is_nan() || t < 0.0 {
            return T::from_f64(f64::NAN);
        }
        let n = self.nodes.len();
        match self.target {
            DefaultCurveTarget::BackwardFlatDefaultDensity => {
                if t == 0.0 {
                    return self.nodes[0];
                }
                let idx = self.pillar_times.partition_point(|&tau| tau < t).min(n - 1);
                self.nodes[idx]
            }
            DefaultCurveTarget::LinearDefaultDensity => {
                if t <= self.pillar_times[0] {
                    return self.nodes[0];
                }
                if t >= self.pillar_times[n - 1] {
                    return self.nodes[n - 1];
                }
                let idx = self
                    .pillar_times
                    .partition_point(|&tau| tau < t)
                    .clamp(1, n - 1);
                let t0 = self.pillar_times[idx - 1];
                let t1 = self.pillar_times[idx];
                let w = (t - t0) / (t1 - t0);
                self.nodes[idx - 1] + (self.nodes[idx] - self.nodes[idx - 1]) * w
            }
            _ => self.survival_probability(t) * self.hazard_rate(t),
        }
    }

    fn default_probability(&self, t1: f64, t2: f64) -> T {
        if t1.is_nan() || t2.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let lo = t1.min(t2).max(0.0);
        let hi = t1.max(t2).max(0.0);
        if lo == hi {
            return T::zero();
        }
        let s_lo = self.survival_probability(lo);
        let s_hi = self.survival_probability(hi);
        let diff = s_lo - s_hi;
        if t1 > t2 { -diff } else { diff }
    }

    fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        if lo < 0.0 || hi < lo || lo.is_nan() || hi.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if hi == lo {
            return T::zero();
        }
        let s_lo = self.survival_probability(lo);
        let s_hi = self.survival_probability(hi);
        if !s_lo.all_lanes_finite() || !s_hi.all_lanes_finite() || s_lo.val() <= 0.0 {
            return T::from_f64(f64::NAN);
        }
        (s_lo - s_hi) / s_lo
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
        || (dfs[0].val() - 1.0).abs() > 1e-14
        || dates.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(CreditError::InvalidInput);
    }
    let origin = dates[0];
    let mut times = Vec::with_capacity(dates.len() - 1);
    let mut discounts = Vec::with_capacity(dates.len() - 1);
    for (&d, &df) in dates[1..].iter().zip(&dfs[1..]) {
        let yf = day_counter.year_fraction(origin, d, None, None);
        if !yf.is_finite() || yf <= 0.0 || !df.all_lanes_finite() || df.val() <= 0.0 {
            return Err(CreditError::InvalidInput);
        }
        times.push(yf);
        discounts.push(df);
    }
    Ok(DiscountCurve::new(origin, times, discounts))
}
