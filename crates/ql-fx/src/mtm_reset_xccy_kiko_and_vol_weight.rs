//! Mark-to-market FX-resettable cross-currency swaps and AD-IFT curve bootstrapping
//! (`QuantExt::CrossCcyBasisMtMResetSwap`, `CrossCcyFixFloatMtMResetSwap`,
//! `CrossCcyBasisMtMResetSwapHelper`), dated FX KIKO barrier options
//! (`OREData::FxKikoBarrierOption` plus sequential double-trigger KIKO/KOKI),
//! and a weighted FX variance clock with additive calendar events.

use crate::black_delta::log_ratio;
use crate::fx_double_barrier::{
    FxDoubleBarrierValue, exp_neg, payment_weight, split, terminal_density, terminal_forward,
    terminal_integral,
};
use crate::vv_barrier::touched;
use crate::{FxDoubleBarrier, FxOptionSide, fx_forward_rate};
use ql_ad::{Dual, Jet2Term, Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{DiscountCurve, DiscountCurveSlice, TodayFixing, YieldTermStructure, curve_time};
use ql_math::scaled_math::{mul_ratio, scaled_sqrt};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError,
};
use std::collections::BTreeMap;
use thiserror::Error;

// ============================================================================
// Part 1: MtM-Reset Cross-Currency Swaps & AD-IFT Foreign XCCY Bootstrapper
// ============================================================================

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MtmResetXccyError {
    #[error("invalid MtM-reset cross-currency swap terms: {0}")]
    InvalidTerms(&'static str),
    #[error("invalid MtM-reset cross-currency market inputs: {0}")]
    InvalidMarket(&'static str),
    #[error("missing historical FX fixing on {0}")]
    MissingFxFixing(Date),
    #[error("missing historical rate fixing on {0}")]
    MissingRateFixing(Date),
    #[error("non-positive or non-finite discount factor")]
    NonPositiveDiscountFactor,
    #[error("non-finite valuation quantity")]
    NonFiniteValue,
    #[error("no entitled coupon annuity available for fair spread/rate calculation")]
    NoEntitledAnnuity,
    #[error("invalid or non-increasing bootstrap pillar schedule")]
    InvalidPillarSchedule,
    #[error("MtM-reset XCCY bootstrap failed: {0}")]
    BootstrapFailed(&'static str),
    #[error(transparent)]
    Time(#[from] TimeError),
}

/// Swap direction for MtM-resettable cross-currency swaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtmResetXccyDirection {
    /// Pay the constant-notional foreign leg and receive the resettable domestic leg.
    PayForeignReceiveDomestic,
    /// Receive the constant-notional foreign leg and pay the resettable domestic leg.
    ReceiveForeignPayDomestic,
}

impl MtmResetXccyDirection {
    #[inline]
    fn signs(self) -> (f64, f64) {
        if self == Self::PayForeignReceiveDomestic {
            (-1.0, 1.0)
        } else {
            (1.0, -1.0)
        }
    }
}

/// Which leg carries the fixed coupon rate in [`DatedMtmResetXccyFixFloatSwap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtmResetFixedLegRole {
    ConstantForeign,
    ResettableDomestic,
}

/// Which leg carries the quoted basis spread in [`MtmResetXccyBasisHelper`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtmResetXccyBasisQuoteSide {
    ForeignLeg,
    DomesticLeg,
}

/// Resolved coupon/reset period on an MtM-reset cross-currency swap leg.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtmResetXccyPeriod {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub rate_fixing_date: Date,
    pub accrual_fraction: f64,
    pub fx_fixing_date: Option<Date>,
    pub fx_value_date: Option<Date>,
}

/// Leg schedule and fixing conventions used to resolve [`MtmResetXccyPeriod`] schedules.
#[derive(Clone, Debug)]
pub struct MtmResetLegScheduleConfig<'a> {
    pub accrual_dc: DayCounter,
    pub rate_fixing_days: u32,
    pub rate_fixing_calendar: &'a BitsetCalendar,
    pub payment_lag_days: u32,
    pub payment_calendar: &'a BitsetCalendar,
    pub payment_bdc: BusinessDayConvention,
}

/// Multi-curve market environment for pricing and bootstrapping MtM-reset cross-currency swaps.
/// FX rates are quoted in domestic currency per one unit of foreign currency.
pub struct MtmResetXccyMarket<'a, T: Real = f64> {
    pub as_of: Date,
    pub spot_date: Date,
    pub spot_fx: T,
    pub domestic_discount: &'a dyn YieldTermStructure<T>,
    pub domestic_discount_dc: DayCounter,
    pub domestic_projection: &'a dyn YieldTermStructure<T>,
    pub domestic_projection_dc: DayCounter,
    pub foreign_xccy_discount: &'a dyn YieldTermStructure<T>,
    pub foreign_xccy_discount_dc: DayCounter,
    pub foreign_projection: &'a dyn YieldTermStructure<T>,
    pub foreign_projection_dc: DayCounter,
    pub fx_fixings: &'a BTreeMap<Date, f64>,
    pub domestic_rate_fixings: &'a BTreeMap<Date, f64>,
    pub foreign_rate_fixings: &'a BTreeMap<Date, f64>,
    pub today_fixing: TodayFixing,
    pub include_settlement_payments: bool,
}

impl<'a, T: Real> MtmResetXccyMarket<'a, T> {
    fn view<'b, U: Real>(
        &'b self,
        spot_fx: U,
        curves: [&'b dyn YieldTermStructure<U>; 4],
    ) -> MtmResetXccyMarket<'b, U> {
        MtmResetXccyMarket {
            as_of: self.as_of,
            spot_date: self.spot_date,
            spot_fx,
            domestic_discount: curves[0],
            domestic_discount_dc: self.domestic_discount_dc.clone(),
            domestic_projection: curves[1],
            domestic_projection_dc: self.domestic_projection_dc.clone(),
            foreign_xccy_discount: curves[2],
            foreign_xccy_discount_dc: self.foreign_xccy_discount_dc.clone(),
            foreign_projection: curves[3],
            foreign_projection_dc: self.foreign_projection_dc.clone(),
            fx_fixings: self.fx_fixings,
            domestic_rate_fixings: self.domestic_rate_fixings,
            foreign_rate_fixings: self.foreign_rate_fixings,
            today_fixing: self.today_fixing,
            include_settlement_payments: self.include_settlement_payments,
        }
    }

    /// Return a market view with `foreign_xccy_discount` replaced by `curve`.
    pub fn with_foreign_xccy(
        &'a self,
        curve: &'a dyn YieldTermStructure<T>,
    ) -> MtmResetXccyMarket<'a, T> {
        self.view(
            self.spot_fx,
            [
                self.domestic_discount,
                self.domestic_projection,
                curve,
                self.foreign_projection,
            ],
        )
    }
}

/// Schedule and FX-reset fixing specification shared by MtM-reset XCCY swaps.
#[derive(Clone, Copy, Debug)]
pub struct MtmResetSwapScheduleSpec<'a> {
    pub foreign_schedule: &'a Schedule,
    pub foreign_cfg: &'a MtmResetLegScheduleConfig<'a>,
    pub domestic_schedule: &'a Schedule,
    pub domestic_cfg: &'a MtmResetLegScheduleConfig<'a>,
    pub fx_fixing_days: u32,
    pub fx_fixing_calendar: &'a BitsetCalendar,
}

/// 3-leg valuation decomposition matching `QuantExt::CrossCcyBasisMtMResetSwap`.
#[derive(Clone, Debug, PartialEq)]
pub struct MtmResetXccyValuation<T: Real = f64> {
    pub npv_domestic: T,
    pub npv_foreign: T,
    pub constant_leg_npv: T,
    pub constant_leg_native_npv: T,
    pub resettable_coupon_leg_npv: T,
    pub resettable_notional_leg_npv: T,
    pub fair_foreign_spread: Option<T>,
    pub fair_domestic_spread: Option<T>,
    pub fair_fixed_rate: Option<T>,
    pub reset_notionals: Vec<T>,
}

fn check_finite<T: Real>(x: T) -> Result<T, MtmResetXccyError> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(MtmResetXccyError::NonFiniteValue)
}

fn check_positive<T: Real>(x: T) -> Result<T, MtmResetXccyError> {
    (x.all_lanes_finite() && x.val() > 0.0)
        .then_some(x)
        .ok_or(MtmResetXccyError::NonPositiveDiscountFactor)
}

fn curve_df<T: Real>(
    curve: &dyn YieldTermStructure<T>,
    dc: &DayCounter,
    anchor: Date,
    target: Date,
) -> Result<T, MtmResetXccyError> {
    use MtmResetXccyError::InvalidMarket;
    let r = curve.reference_date();
    if anchor < r || target < r {
        return Err(InvalidMarket("curve reference exceeds date"));
    }
    if target == anchor {
        return Ok(T::one());
    }
    let tt = curve_time(dc, r, target);
    if !tt.is_finite() || tt < 0.0 {
        return Err(InvalidMarket("invalid curve year fraction"));
    }
    let df_t = check_positive(curve.discount_factor(tt))?;
    if anchor == r {
        return Ok(df_t);
    }
    let ta = curve_time(dc, r, anchor);
    if !ta.is_finite() || ta < 0.0 {
        return Err(InvalidMarket("invalid anchor year fraction"));
    }
    check_positive(df_t / check_positive(curve.discount_factor(ta))?)
}

fn lookup_fixing(
    hist: &BTreeMap<Date, f64>,
    fix: Date,
    as_of: Date,
    policy: TodayFixing,
    is_fx: bool,
) -> Result<Option<f64>, MtmResetXccyError> {
    if fix > as_of || (fix == as_of && policy == TodayFixing::Forecast) {
        return Ok(None);
    }
    match hist.get(&fix).copied() {
        Some(v) if v.is_finite() && (!is_fx || v > 0.0) => Ok(Some(v)),
        Some(_) => Err(MtmResetXccyError::InvalidMarket(
            "invalid historical fixing",
        )),
        None if fix < as_of || policy == TodayFixing::Require => Err(if is_fx {
            MtmResetXccyError::MissingFxFixing(fix)
        } else {
            MtmResetXccyError::MissingRateFixing(fix)
        }),
        None => Ok(None),
    }
}

impl<T: Real> MtmResetXccyMarket<'_, T> {
    fn validate(&self) -> Result<(), MtmResetXccyError> {
        use MtmResetXccyError::InvalidMarket;
        if !self.spot_fx.all_lanes_finite()
            || self.spot_fx.val() <= 0.0
            || self.spot_date < self.as_of
        {
            return Err(InvalidMarket("invalid spot FX or spot_date"));
        }
        let refs = [
            self.domestic_discount.reference_date(),
            self.domestic_projection.reference_date(),
            self.foreign_xccy_discount.reference_date(),
            self.foreign_projection.reference_date(),
        ];
        if refs.into_iter().any(|r| r > self.as_of) {
            return Err(InvalidMarket("curve reference exceeds as_of"));
        }
        Ok(())
    }

    #[inline]
    fn entitled(&self, d: Date) -> bool {
        if self.include_settlement_payments {
            d >= self.as_of
        } else {
            d > self.as_of
        }
    }

    fn df_dom(&self, anchor: Date, d: Date) -> Result<T, MtmResetXccyError> {
        curve_df(
            self.domestic_discount,
            &self.domestic_discount_dc,
            anchor,
            d,
        )
    }

    fn df_for(&self, anchor: Date, d: Date) -> Result<T, MtmResetXccyError> {
        curve_df(
            self.foreign_xccy_discount,
            &self.foreign_xccy_discount_dc,
            anchor,
            d,
        )
    }

    /// Multi-curve forward FX `X_spot * P_{f,xccy}(spot_date, d) / P_{d,disc}(spot_date, d)`.
    pub fn forward_fx(&self, value_date: Date) -> Result<T, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| self.forward_fx_inner(value_date))
    }

    fn forward_fx_inner(&self, d: Date) -> Result<T, MtmResetXccyError> {
        self.validate()?;
        if d == self.spot_date {
            return Ok(self.spot_fx);
        }
        let foreign = self.df_for(self.spot_date, d)?;
        let domestic = self.df_dom(self.spot_date, d)?;
        check_positive(fx_forward_rate(self.spot_fx, domestic, foreign))
    }

    fn has_fixed_reset(&self, core: &MtmResetScheduleCore) -> bool {
        let fixed = |p: &MtmResetXccyPeriod| {
            let live = self.entitled(p.accrual_start)
                || self.entitled(p.accrual_end)
                || self.entitled(p.payment_date);
            live && p.fx_fixing_date.is_some_and(|d| {
                (d < self.as_of || d == self.as_of && self.today_fixing != TodayFixing::Forecast)
                    && self.fx_fixings.contains_key(&d)
            })
        };
        !self.fx_fixings.is_empty() && core.domestic_periods.iter().any(fixed)
    }

    // Every projected reset and the domestic value of the foreign
    // leg have the same FX factor. A fixed reset breaks this identity.
    fn unit_spot_view(&self, core: &MtmResetScheduleCore) -> Option<MtmResetXccyMarket<'_, T>> {
        if self.spot_fx.val() == 1.
            && !self.spot_fx.has_nonzero_derivative_lanes()
            && !T::has_nested_derivatives()
        {
            return None;
        }
        if self.has_fixed_reset(core) {
            return None;
        }
        Some(self.view(
            T::one(),
            [
                self.domestic_discount,
                self.domestic_projection,
                self.foreign_xccy_discount,
                self.foreign_projection,
            ],
        ))
    }

    fn reset_fx(&self, fix: Date, val: Date) -> Result<T, MtmResetXccyError> {
        if let Some(h) = lookup_fixing(self.fx_fixings, fix, self.as_of, self.today_fixing, true)? {
            return check_positive(T::from_f64(h));
        }
        self.forward_fx_inner(val)
    }

    fn fwd_rate(
        &self,
        proj: &dyn YieldTermStructure<T>,
        dc: &DayCounter,
        hist: &BTreeMap<Date, f64>,
        p: &MtmResetXccyPeriod,
    ) -> Result<T, MtmResetXccyError> {
        if let Some(h) = lookup_fixing(
            hist,
            p.rate_fixing_date,
            self.as_of,
            self.today_fixing,
            false,
        )? {
            return Ok(T::from_f64(h));
        }
        let s = curve_df(proj, dc, self.as_of, p.accrual_start)?;
        let e = curve_df(proj, dc, self.as_of, p.accrual_end)?;
        check_finite((s - e) / e / p.accrual_fraction)
    }
}

fn resolve_periods(
    sched: &Schedule,
    cfg: &MtmResetLegScheduleConfig<'_>,
    fx: Option<(u32, &BitsetCalendar)>,
    fixed: bool,
) -> Result<Vec<MtmResetXccyPeriod>, MtmResetXccyError> {
    use BusinessDayConvention::Preceding;
    use MtmResetXccyError::InvalidTerms;
    if sched.len() < 2 {
        return Err(InvalidTerms("schedule needs >= 2 dates"));
    }
    let to_i32 = |n: u32| i32::try_from(n).map_err(|_| InvalidTerms("lag overflow"));
    let (r_lag, p_lag) = (to_i32(cfg.rate_fixing_days)?, to_i32(cfg.payment_lag_days)?);
    let fx_cfg = match fx {
        Some((d, cal)) => Some((to_i32(d)?, cal)),
        None => None,
    };
    let shift = |cal: &BitsetCalendar, d: Date, lag: i32, bdc| -> Result<Date, MtmResetXccyError> {
        Ok(if lag == 0 {
            d
        } else {
            cal.try_advance(d, Period::Days(lag), bdc, false)?
        })
    };
    // A stub accrues over part of its nominal ICMA period. The day
    // counter supplies the tenor that the resolved schedule no longer holds.
    let references = match cfg.accrual_dc {
        DayCounter::ActActIcma { frequency } => Some(if fixed {
            sched.coupon_reference_periods(frequency.into())?
        } else {
            sched.floating_coupon_reference_periods(frequency.into(), sched.convention)?
        }),
        _ => None,
    };
    sched
        .dates()
        .windows(2)
        .enumerate()
        .map(|(i, w)| {
            let (s, e) = (w[0], w[1]);
            if e <= s {
                return Err(InvalidTerms("schedule dates must increase"));
            }
            let (a, b) = references.as_ref().map_or((s, e), |r| r[i]);
            let tau = cfg.accrual_dc.year_fraction(s, e, Some(a), Some(b));
            if !tau.is_finite() || tau <= 0.0 {
                return Err(InvalidTerms("invalid accrual fraction"));
            }
            let payment_date =
                cfg.payment_calendar
                    .try_advance(e, Period::Days(p_lag), cfg.payment_bdc, false)?;
            if payment_date <= s {
                return Err(InvalidTerms("payment date must follow accrual start"));
            }
            let rate_fixing_date = shift(cfg.rate_fixing_calendar, s, -r_lag, Preceding)?;
            let (fx_fixing_date, fx_value_date) = match fx_cfg {
                Some((lag, cal)) => (Some(shift(cal, s, -lag, Preceding)?), Some(s)),
                None => (None, None),
            };
            Ok(MtmResetXccyPeriod {
                accrual_start: s,
                accrual_end: e,
                payment_date,
                rate_fixing_date,
                accrual_fraction: tau,
                fx_fixing_date,
                fx_value_date,
            })
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
struct MtmResetScheduleCore {
    foreign_periods: Vec<MtmResetXccyPeriod>,
    domestic_periods: Vec<MtmResetXccyPeriod>,
    initial_exchange_foreign: Date,
    final_exchange_foreign: Date,
}

impl MtmResetScheduleCore {
    fn resolve_checked<T: Real>(
        notional: T,
        p1: T,
        p2: T,
        spec: &MtmResetSwapScheduleSpec<'_>,
        fixed: Option<MtmResetFixedLegRole>,
    ) -> Result<Self, MtmResetXccyError> {
        if !notional.all_lanes_finite()
            || notional.val() <= 0.0
            || !p1.all_lanes_finite()
            || !p2.all_lanes_finite()
        {
            return Err(MtmResetXccyError::InvalidTerms("invalid notional or rates"));
        }
        let foreign_periods = resolve_periods(
            spec.foreign_schedule,
            spec.foreign_cfg,
            None,
            fixed == Some(MtmResetFixedLegRole::ConstantForeign),
        )?;
        let domestic_periods = resolve_periods(
            spec.domestic_schedule,
            spec.domestic_cfg,
            Some((spec.fx_fixing_days, spec.fx_fixing_calendar)),
            fixed == Some(MtmResetFixedLegRole::ResettableDomestic),
        )?;
        Ok(Self {
            initial_exchange_foreign: foreign_periods[0].accrual_start,
            final_exchange_foreign: foreign_periods.last().unwrap().accrual_end,
            foreign_periods,
            domestic_periods,
        })
    }

    fn maturity_date(&self) -> Date {
        self.foreign_periods
            .last()
            .unwrap()
            .accrual_end
            .max(self.domestic_periods.last().unwrap().accrual_end)
    }

    fn last_payment_date(&self) -> Date {
        let init = self
            .initial_exchange_foreign
            .max(self.final_exchange_foreign);
        self.foreign_periods
            .iter()
            .chain(&self.domestic_periods)
            .fold(init, |acc, p| acc.max(p.payment_date).max(p.accrual_end))
    }
}

#[derive(Clone, Copy)]
enum MtmLegKind<T: Real> {
    Float(f64, T),
    Fixed(T),
}

impl<T: Real> MtmLegKind<T> {
    fn valid(self) -> bool {
        match self {
            Self::Float(gearing, spread) => gearing.is_finite() && spread.all_lanes_finite(),
            Self::Fixed(rate) => rate.all_lanes_finite(),
        }
    }
}

fn evaluate_mtm_reset_swap<T: Real>(
    core: &MtmResetScheduleCore,
    direction: MtmResetXccyDirection,
    n_f: T,
    for_leg: MtmLegKind<T>,
    dom_leg: MtmLegKind<T>,
    mkt: &MtmResetXccyMarket<'_, T>,
) -> Result<MtmResetXccyValuation<T>, MtmResetXccyError> {
    if !n_f.all_lanes_finite() || n_f.val() <= 0. || !for_leg.valid() || !dom_leg.valid() {
        return Err(MtmResetXccyError::InvalidTerms("invalid notional or rates"));
    }
    mkt.validate()?;
    // Fair rates are per foreign unit. Apply foreign notional and,
    // where homogeneous, spot FX only to the reported cash amounts.
    let unit = mkt.unit_spot_view(core);
    let domestic = |per_unit: T| {
        if unit.is_some() {
            T::sum_products(&[(Wide::from_f64(1.), [per_unit, n_f, mkt.spot_fx])])
        } else {
            per_unit * n_f
        }
    };
    let original_spot = mkt.spot_fx;
    let mkt = unit.as_ref().unwrap_or(mkt);
    let (s_for, s_dom) = direction.signs();
    let fx_as_of = mkt.forward_fx_inner(mkt.as_of)?;
    if unit.is_some() {
        check_positive(fx_as_of * original_spot)?;
    }
    let df_for = |d| mkt.df_for(mkt.as_of, d);
    let df_dom = |d| mkt.df_dom(mkt.as_of, d);

    // Leg 0: constant-notional foreign leg (-N_f at t_0, +N_f at t_n, foreign coupons).
    let mut c_prin = T::zero();
    if mkt.entitled(core.initial_exchange_foreign) {
        c_prin -= df_for(core.initial_exchange_foreign)?;
    }
    if mkt.entitled(core.final_exchange_foreign) {
        c_prin += df_for(core.final_exchange_foreign)?;
    }
    let (mut c_flt, mut a_for) = (T::zero(), T::zero());
    for p in &core.foreign_periods {
        if mkt.entitled(p.payment_date) {
            let unit = df_for(p.payment_date)? * p.accrual_fraction;
            a_for += unit;
            if let MtmLegKind::Float(g, _) = for_leg
                && g != 0.
            {
                let l = mkt.fwd_rate(
                    mkt.foreign_projection,
                    &mkt.foreign_projection_dc,
                    mkt.foreign_rate_fixings,
                    p,
                )?;
                c_flt += unit * (l * g);
            }
        }
    }
    let (c_base_nat, constant_leg_native_npv) = match for_leg {
        MtmLegKind::Float(_, sp) => (
            (c_prin + c_flt) * s_for,
            (c_prin + c_flt + a_for * sp) * s_for,
        ),
        MtmLegKind::Fixed(r) => (c_prin * s_for, (c_prin + a_for * r) * s_for),
    };
    let constant_leg_npv = constant_leg_native_npv * fx_as_of;

    // Leg 1 (FX-linked domestic coupons) & Leg 2 (period-start -N_{d,i}, period-end +N_{d,i}).
    let (mut r_flt, mut a_dom, mut r_not) = (T::zero(), T::zero(), T::zero());
    let mut reset_notionals = Vec::with_capacity(core.domestic_periods.len());
    for p in &core.domestic_periods {
        let (se, ee, pe) = (
            mkt.entitled(p.accrual_start),
            mkt.entitled(p.accrual_end),
            mkt.entitled(p.payment_date),
        );
        if !(se || ee || pe) {
            continue;
        }
        let fx_fix = p
            .fx_fixing_date
            .ok_or(MtmResetXccyError::InvalidTerms("missing FX fixing"))?;
        let fx_val = p
            .fx_value_date
            .ok_or(MtmResetXccyError::InvalidTerms("missing FX value"))?;
        let n_d = mkt.reset_fx(fx_fix, fx_val)?;
        if unit.is_some() {
            check_positive(n_d * original_spot)?;
        }
        reset_notionals.push(check_positive(domestic(n_d))?);
        let start = if se {
            df_dom(p.accrual_start)?
        } else {
            T::zero()
        };
        let end = if ee {
            df_dom(p.accrual_end)?
        } else {
            T::zero()
        };
        r_not += n_d * (end - start);
        if pe {
            let unit = n_d * p.accrual_fraction * df_dom(p.payment_date)?;
            a_dom += unit;
            if let MtmLegKind::Float(g, _) = dom_leg
                && g != 0.
            {
                let l = mkt.fwd_rate(
                    mkt.domestic_projection,
                    &mkt.domestic_projection_dc,
                    mkt.domestic_rate_fixings,
                    p,
                )?;
                r_flt += unit * (l * g);
            }
        }
    }
    let (r_base, resettable_coupon_leg_npv) = match dom_leg {
        MtmLegKind::Float(_, sp) => (r_flt * s_dom, (r_flt + a_dom * sp) * s_dom),
        MtmLegKind::Fixed(r) => (T::zero(), a_dom * r * s_dom),
    };
    let resettable_notional_leg_npv = r_not * s_dom;
    let npv_domestic = constant_leg_npv + resettable_coupon_leg_npv + resettable_notional_leg_npv;
    let npv_foreign = npv_domestic / fx_as_of;

    let solve = |num: T, ann: T, scale: T| -> Result<Option<T>, MtmResetXccyError> {
        if ann.val() > 0.0 {
            Ok(Some(check_finite(-num / (ann * scale))?))
        } else {
            Ok(None)
        }
    };
    let solve_for = solve(
        c_base_nat * fx_as_of + resettable_coupon_leg_npv + resettable_notional_leg_npv,
        a_for,
        fx_as_of * s_for,
    )?;
    let solve_dom = solve(
        constant_leg_npv + r_base + resettable_notional_leg_npv,
        a_dom,
        T::from_f64(s_dom),
    )?;
    let (fair_foreign_spread, fair_domestic_spread, fair_fixed_rate) = match (for_leg, dom_leg) {
        (MtmLegKind::Float(..), MtmLegKind::Float(..)) => (solve_for, solve_dom, None),
        (MtmLegKind::Fixed(..), MtmLegKind::Float(..)) => (None, solve_dom, solve_for),
        (MtmLegKind::Float(..), MtmLegKind::Fixed(..)) => (solve_for, None, solve_dom),
        (MtmLegKind::Fixed(..), MtmLegKind::Fixed(..)) => (None, None, solve_for),
    };

    let npv_domestic = domestic(npv_domestic);
    let constant_leg_npv = domestic(constant_leg_npv);
    let resettable_coupon_leg_npv = domestic(resettable_coupon_leg_npv);
    let resettable_notional_leg_npv = domestic(resettable_notional_leg_npv);
    let constant_leg_native_npv = constant_leg_native_npv * n_f;
    let npv_foreign = npv_foreign * n_f;
    let vals = [
        npv_domestic,
        npv_foreign,
        constant_leg_npv,
        constant_leg_native_npv,
        resettable_coupon_leg_npv,
        resettable_notional_leg_npv,
    ];
    if !vals.iter().all(|v| v.all_lanes_finite()) {
        return Err(MtmResetXccyError::NonFiniteValue);
    }
    Ok(MtmResetXccyValuation {
        npv_domestic,
        npv_foreign,
        constant_leg_npv,
        constant_leg_native_npv,
        resettable_coupon_leg_npv,
        resettable_notional_leg_npv,
        fair_foreign_spread,
        fair_domestic_spread,
        fair_fixed_rate,
        reset_notionals,
    })
}

/// Dated mark-to-market FX-resettable cross-currency basis swap
/// (`QuantExt::CrossCcyBasisMtMResetSwap`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedMtmResetXccyBasisSwap<T: Real = f64> {
    pub direction: MtmResetXccyDirection,
    pub foreign_notional: T,
    pub foreign_spread: T,
    pub domestic_spread: T,
    pub foreign_gearing: f64,
    pub domestic_gearing: f64,
    core: MtmResetScheduleCore,
}

impl<T: Real> DatedMtmResetXccyBasisSwap<T> {
    pub fn try_new(
        direction: MtmResetXccyDirection,
        foreign_notional: T,
        foreign_spread: T,
        domestic_spread: T,
        spec: &MtmResetSwapScheduleSpec<'_>,
    ) -> Result<Self, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            let core = MtmResetScheduleCore::resolve_checked(
                foreign_notional,
                foreign_spread,
                domestic_spread,
                spec,
                None,
            )?;
            Ok(Self {
                direction,
                foreign_notional,
                foreign_spread,
                domestic_spread,
                foreign_gearing: 1.0,
                domestic_gearing: 1.0,
                core,
            })
        })
    }

    pub fn with_gearings(mut self, fg: f64, dg: f64) -> Result<Self, MtmResetXccyError> {
        if !fg.is_finite() || !dg.is_finite() {
            return Err(MtmResetXccyError::InvalidTerms("gearings must be finite"));
        }
        (self.foreign_gearing, self.domestic_gearing) = (fg, dg);
        Ok(self)
    }

    pub fn with_spreads(&self, fs: T, ds: T) -> Result<Self, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            if !fs.all_lanes_finite() || !ds.all_lanes_finite() {
                return Err(MtmResetXccyError::InvalidTerms("spreads must be finite"));
            }
            let mut copy = self.clone();
            (copy.foreign_spread, copy.domestic_spread) = (fs, ds);
            Ok(copy)
        })
    }

    pub fn foreign_periods(&self) -> &[MtmResetXccyPeriod] {
        &self.core.foreign_periods
    }
    pub fn domestic_periods(&self) -> &[MtmResetXccyPeriod] {
        &self.core.domestic_periods
    }
    pub fn maturity_date(&self) -> Date {
        self.core.maturity_date()
    }
    pub fn last_payment_date(&self) -> Date {
        self.core.last_payment_date()
    }

    fn map_scalar<U: Real>(&self, f: impl Fn(T) -> U) -> DatedMtmResetXccyBasisSwap<U> {
        DatedMtmResetXccyBasisSwap {
            direction: self.direction,
            foreign_notional: f(self.foreign_notional),
            foreign_spread: f(self.foreign_spread),
            domestic_spread: f(self.domestic_spread),
            foreign_gearing: self.foreign_gearing,
            domestic_gearing: self.domestic_gearing,
            core: self.core.clone(),
        }
    }

    pub fn price(
        &self,
        mkt: &MtmResetXccyMarket<'_, T>,
    ) -> Result<MtmResetXccyValuation<T>, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            evaluate_mtm_reset_swap(
                &self.core,
                self.direction,
                self.foreign_notional,
                MtmLegKind::Float(self.foreign_gearing, self.foreign_spread),
                MtmLegKind::Float(self.domestic_gearing, self.domestic_spread),
                mkt,
            )
        })
    }

    pub fn npv_domestic(&self, mkt: &MtmResetXccyMarket<'_, T>) -> Result<T, MtmResetXccyError> {
        Ok(self.price(mkt)?.npv_domestic)
    }

    pub fn fair_foreign_spread(
        &self,
        mkt: &MtmResetXccyMarket<'_, T>,
    ) -> Result<T, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            self.price(mkt)?
                .fair_foreign_spread
                .ok_or(MtmResetXccyError::NoEntitledAnnuity)
        })
    }

    pub fn fair_domestic_spread(
        &self,
        mkt: &MtmResetXccyMarket<'_, T>,
    ) -> Result<T, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            self.price(mkt)?
                .fair_domestic_spread
                .ok_or(MtmResetXccyError::NoEntitledAnnuity)
        })
    }
}

/// Dated mark-to-market FX-resettable fixed-vs-floating cross-currency swap
/// (`QuantExt::CrossCcyFixFloatMtMResetSwap`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedMtmResetXccyFixFloatSwap<T: Real = f64> {
    pub direction: MtmResetXccyDirection,
    pub fixed_leg_role: MtmResetFixedLegRole,
    pub foreign_notional: T,
    pub fixed_rate: T,
    pub floating_spread: T,
    pub floating_gearing: f64,
    core: MtmResetScheduleCore,
}

impl<T: Real> DatedMtmResetXccyFixFloatSwap<T> {
    pub fn try_new(
        direction: MtmResetXccyDirection,
        fixed_leg_role: MtmResetFixedLegRole,
        foreign_notional: T,
        fixed_rate: T,
        floating_spread: T,
        spec: &MtmResetSwapScheduleSpec<'_>,
    ) -> Result<Self, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            let core = MtmResetScheduleCore::resolve_checked(
                foreign_notional,
                fixed_rate,
                floating_spread,
                spec,
                Some(fixed_leg_role),
            )?;
            Ok(Self {
                direction,
                fixed_leg_role,
                foreign_notional,
                fixed_rate,
                floating_spread,
                floating_gearing: 1.0,
                core,
            })
        })
    }

    pub fn with_fixed_rate(&self, rate: T) -> Result<Self, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            if !rate.all_lanes_finite() {
                return Err(MtmResetXccyError::InvalidTerms("fixed rate must be finite"));
            }
            let mut copy = self.clone();
            copy.fixed_rate = rate;
            Ok(copy)
        })
    }

    pub fn maturity_date(&self) -> Date {
        self.core.maturity_date()
    }
    pub fn last_payment_date(&self) -> Date {
        self.core.last_payment_date()
    }

    pub fn price(
        &self,
        mkt: &MtmResetXccyMarket<'_, T>,
    ) -> Result<MtmResetXccyValuation<T>, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            let flt = MtmLegKind::Float(self.floating_gearing, self.floating_spread);
            let fix = MtmLegKind::Fixed(self.fixed_rate);
            let (for_l, dom_l) = match self.fixed_leg_role {
                MtmResetFixedLegRole::ConstantForeign => (fix, flt),
                MtmResetFixedLegRole::ResettableDomestic => (flt, fix),
            };
            evaluate_mtm_reset_swap(
                &self.core,
                self.direction,
                self.foreign_notional,
                for_l,
                dom_l,
                mkt,
            )
        })
    }

    pub fn npv_domestic(&self, mkt: &MtmResetXccyMarket<'_, T>) -> Result<T, MtmResetXccyError> {
        Ok(self.price(mkt)?.npv_domestic)
    }

    pub fn fair_fixed_rate(&self, mkt: &MtmResetXccyMarket<'_, T>) -> Result<T, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            self.price(mkt)?
                .fair_fixed_rate
                .ok_or(MtmResetXccyError::NoEntitledAnnuity)
        })
    }
}

struct ConstValueYts<'a, T: Real>(&'a dyn YieldTermStructure<T>);
impl<T: Real, U: Real> YieldTermStructure<U> for ConstValueYts<'_, T> {
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> U {
        U::from_f64(self.0.discount_factor(t).val())
    }
    fn zero_rate(&self, t: f64) -> U {
        U::from_f64(self.0.zero_rate(t).val())
    }
    fn instantaneous_forward(&self, t: f64) -> U {
        U::from_f64(self.0.instantaneous_forward(t).val())
    }
    fn integration_knots(&self) -> &[f64] {
        self.0.integration_knots()
    }
}

fn eval_trial_npv<T: Real, U: Real>(
    swap: &DatedMtmResetXccyBasisSwap<U>,
    market: &MtmResetXccyMarket<'_, T>,
    times: &[f64],
    prev_dfs: &[f64],
    y: U,
) -> Result<U, MtmResetXccyError> {
    let (dd, dp, fp) = (
        ConstValueYts(market.domestic_discount),
        ConstValueYts(market.domestic_projection),
        ConstValueYts(market.foreign_projection),
    );
    let mut dfs: Vec<U> = prev_dfs.iter().copied().map(U::from_f64).collect();
    dfs.push(check_positive(y.exp())?);
    let trial = DiscountCurveSlice::new(market.as_of, times, &dfs);
    swap.npv_domestic(&market.view(U::from_f64(market.spot_fx.val()), [&dd, &dp, &trial, &fp]))
}

fn solve_pillar_primal_and_slope<T: Real>(
    swap: &DatedMtmResetXccyBasisSwap<T>,
    market: &MtmResetXccyMarket<'_, T>,
    times: &[f64],
    prev_dfs: &[f64],
    pillar: Date,
) -> Result<(f64, f64), MtmResetXccyError> {
    use MtmResetXccyError::BootstrapFailed;
    let scale = market.spot_fx.val();
    let primal = swap.map_scalar(Real::val);
    let eval = |y| eval_trial_npv(&primal, market, times, prev_dfs, y);
    let guess = curve_df(
        market.foreign_projection,
        &market.foreign_projection_dc,
        market.as_of,
        pillar,
    )?
    .val()
    .ln();
    let f0 = eval(guess)?;
    let y = if f0.abs() <= 1e-15 * scale {
        guess
    } else {
        // Expand in log discount up to the representable positive range.
        let lower = f64::from_bits(1).ln();
        let upper = f64::MAX.ln();
        let mut step = 0.05;
        let endpoint = 'search: loop {
            let lo = (guess - step).max(lower);
            let hi = (guess + step).min(upper);
            for x in [lo, hi] {
                let v = eval(x)?;
                if v == 0. || v.is_sign_positive() != f0.is_sign_positive() {
                    break 'search x;
                }
            }
            if lo == lower && hi == upper {
                return Err(BootstrapFailed("could not bracket pillar DF"));
            }
            step *= 2.;
        };
        ql_math::try_brent_solve(eval, guess, endpoint, 1e-14, 100, |_| {
            BootstrapFailed("pillar did not converge")
        })?
    };
    let swap_d1 = swap.map_scalar(|x| Dual::<1>::from_value(x.val()));
    let fin = eval_trial_npv(&swap_d1, market, times, prev_dfs, Dual::variable(y, 0))?;
    if !fin.all_lanes_finite() || fin.val.abs() > 1e-10 * scale || fin.d[0].abs() <= 1e-14 * scale {
        return Err(BootstrapFailed("pillar did not converge"));
    }
    Ok((y, fin.d[0]))
}

/// Sequential foreign XCCY collateral discount-curve bootstrap helper from quoted MtM-reset
/// XCCY basis spreads (`QuantExt::CrossCcyBasisMtMResetSwapHelper`) with exact AD IFT lifting.
#[derive(Clone, Debug, PartialEq)]
pub struct MtmResetXccyBasisHelper<T: Real = f64> {
    swap: DatedMtmResetXccyBasisSwap<T>,
    quote_side: MtmResetXccyBasisQuoteSide,
    quote: T,
    pillar_date: Date,
}

impl<T: Real> MtmResetXccyBasisHelper<T> {
    pub fn try_new(
        swap: DatedMtmResetXccyBasisSwap<T>,
        quote_side: MtmResetXccyBasisQuoteSide,
        quote: T,
    ) -> Result<Self, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            if !quote.all_lanes_finite() {
                return Err(MtmResetXccyError::InvalidMarket(
                    "basis quote must be finite",
                ));
            }
            let swap_q = match quote_side {
                MtmResetXccyBasisQuoteSide::ForeignLeg => {
                    swap.with_spreads(quote, swap.domestic_spread)?
                }
                MtmResetXccyBasisQuoteSide::DomesticLeg => {
                    swap.with_spreads(swap.foreign_spread, quote)?
                }
            };
            let pillar_date = swap_q.last_payment_date();
            Ok(Self {
                swap: swap_q,
                quote_side,
                quote,
                pillar_date,
            })
        })
    }

    pub fn swap(&self) -> &DatedMtmResetXccyBasisSwap<T> {
        &self.swap
    }
    pub fn quote_side(&self) -> MtmResetXccyBasisQuoteSide {
        self.quote_side
    }
    pub fn quote(&self) -> T {
        self.quote
    }
    /// Contractual last payment. A fixed reset can extend the effective
    /// discount pillar to the market spot value date.
    pub fn pillar_date(&self) -> Date {
        self.pillar_date
    }
    pub fn pillar_time(&self, as_of: Date, dc: &DayCounter) -> f64 {
        curve_time(dc, as_of, self.pillar_date)
    }

    fn discount_pillar(&self, market: &MtmResetXccyMarket<'_, T>) -> Date {
        if self.pillar_date < market.spot_date && market.has_fixed_reset(&self.swap.core) {
            market.spot_date
        } else {
            self.pillar_date
        }
    }

    pub fn npv_residual(
        &self,
        market: &MtmResetXccyMarket<'_, T>,
        trial: &dyn YieldTermStructure<T>,
    ) -> Result<T, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| self.swap.npv_domestic(&market.with_foreign_xccy(trial)))
    }

    pub fn implied_quote(
        &self,
        market: &MtmResetXccyMarket<'_, T>,
        trial: &dyn YieldTermStructure<T>,
    ) -> Result<T, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| {
            let v = self.swap.price(&market.with_foreign_xccy(trial))?;
            match self.quote_side {
                MtmResetXccyBasisQuoteSide::ForeignLeg => v.fair_foreign_spread,
                MtmResetXccyBasisQuoteSide::DomesticLeg => v.fair_domestic_spread,
            }
            .ok_or(MtmResetXccyError::NoEntitledAnnuity)
        })
    }

    /// Sequentially bootstrap `P_{f,xccy}(0, T_m)` across strictly increasing pillars with
    /// exact AD IFT tangent/adjoint propagation in `T`. With a live known FX
    /// reset the first calibrated segment must include spot settlement. Otherwise
    /// later deposits can change the conversion of the already fitted trade.
    pub fn bootstrap_foreign_xccy_curve(
        helpers: &[Self],
        market: &MtmResetXccyMarket<'_, T>,
    ) -> Result<DiscountCurve<T>, MtmResetXccyError> {
        TapeScope::rollback_on_err(|| Self::bootstrap_inner(helpers, market))
    }

    fn bootstrap_inner(
        helpers: &[Self],
        market: &MtmResetXccyMarket<'_, T>,
    ) -> Result<DiscountCurve<T>, MtmResetXccyError> {
        if helpers.is_empty() {
            return Err(MtmResetXccyError::InvalidPillarSchedule);
        }
        market.validate()?;
        let mut times = Vec::with_capacity(helpers.len());
        for h in helpers {
            let tm = curve_time(
                &market.foreign_xccy_discount_dc,
                market.as_of,
                h.discount_pillar(market),
            );
            if !tm.is_finite() || tm <= 0.0 || times.last().is_some_and(|&p| tm <= p) {
                return Err(MtmResetXccyError::InvalidPillarSchedule);
            }
            let coupons = match h.quote_side {
                MtmResetXccyBasisQuoteSide::ForeignLeg => h.swap.foreign_periods(),
                MtmResetXccyBasisQuoteSide::DomesticLeg => h.swap.domestic_periods(),
            };
            if !coupons.iter().any(|p| market.entitled(p.payment_date)) {
                return Err(MtmResetXccyError::NoEntitledAnnuity);
            }
            times.push(tm);
        }

        let mut primals = Vec::with_capacity(helpers.len());
        let mut dfs = Vec::with_capacity(helpers.len());
        for (m, h) in helpers.iter().enumerate() {
            let pillar_times = &times[..=m];
            // Strip the common notional and any homogeneous FX factor
            // from both the root equation and its implicit derivatives.
            let mut swap = h.swap.clone();
            if !swap.foreign_notional.all_lanes_finite() || swap.foreign_notional.val() <= 0. {
                return Err(MtmResetXccyError::InvalidTerms("invalid foreign notional"));
            }
            swap.foreign_notional = T::one();
            let unit = market.unit_spot_view(&swap.core);
            let market = unit.as_ref().unwrap_or(market);
            let (root, slope) = TapeScope::probe(|| {
                solve_pillar_primal_and_slope(
                    &swap,
                    market,
                    pillar_times,
                    &primals,
                    h.discount_pillar(market),
                )
            })?;
            let y = ql_ad::try_ift_lift_1d_fallible(
                root,
                slope,
                |y: T| {
                    dfs.push(check_positive(y.exp())?);
                    let curve = DiscountCurveSlice::new(market.as_of, pillar_times, &dfs);
                    let residual = swap.npv_domestic(&market.with_foreign_xccy(&curve));
                    dfs.pop();
                    residual
                },
                |_| MtmResetXccyError::BootstrapFailed("pillar derivative lift failed"),
            )?;
            let df = check_positive(y.exp())?;
            primals.push(df.val());
            dfs.push(df);
        }
        DiscountCurve::try_new(market.as_of, times, dfs)
            .map_err(|_| MtmResetXccyError::BootstrapFailed("invalid bootstrapped curve nodes"))
    }
}

// ============================================================================
// Part 2: Dated FX Knock-In-Knock-Out (KIKO / KOKI) Barrier Option
// ============================================================================

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum FxKikoError {
    #[error("invalid FX KIKO barrier option terms: {0}")]
    InvalidTerms(&'static str),
    #[error("numerical failure pricing FX KIKO barrier option")]
    Numerical,
}

/// Barrier trigger ordering semantics for [`DatedFxKikoBarrierOption`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxKikoTriggerStyle {
    /// Simultaneous KIKO (`OREData::FxKikoBarrierOption`): pays iff KI is hit in `[0, T]` and
    /// KO is never hit in `[0, T]` (`SingleKO(KO) - DoubleKO(L, U)`).
    IndependentKiAndKo,
    /// Starts inactive. KO activates and tests its inclusive trigger when KI is hit.
    SequentialKiThenKo,
    /// Starts active. On KO, KI activates and can immediately restore the option.
    SequentialKoThenKi,
}

/// Dated FX Knock-In-Knock-Out barrier vanilla call/put option.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedFxKikoBarrierOption<T: Real = f64> {
    pub as_of: Date,
    pub expiry_date: Date,
    pub day_counter: DayCounter,
    pub side: FxOptionSide,
    pub trigger_style: FxKikoTriggerStyle,
    pub spot: T,
    pub strike: T,
    pub knock_in_barrier: T,
    pub knock_out_barrier: T,
    pub domestic_df: T,
    pub foreign_df: T,
    pub volatility: T,
    pub notional_foreign: T,
    pub already_knocked_in: bool,
    pub already_knocked_out: bool,
}

/// Valuation report for [`DatedFxKikoBarrierOption`] including reference barrier components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxKikoValuation<T: Real = f64> {
    pub price: T,
    pub price_per_unit_foreign: T,
    pub vanilla_price: T,
    pub single_knock_out_price: T,
    pub single_knock_in_price: T,
    pub double_knock_out_price: T,
    pub double_knock_in_price: T,
}

// A large cash amount can leave representable payoffs after the
// unscaled image itself underflows.
fn weighted_image<T: Real>(a: T, b: T, mass: T) -> (T, T) {
    if mass.val() > 1. && a.val() * b.val() > 700. {
        if a.val() * b.val() > 1500. {
            return (T::zero(), mass);
        }
        let hit = (mass.ln() - a * b).exp();
        return (hit, mass - hit);
    }
    let (hit, miss) = exp_neg(a, b);
    (mass * hit, mass * miss)
}

// Reflection conditional on the terminal log return. Distances are in
// total standard deviations, positive on the live side of each wall.
#[derive(Clone, Copy)]
struct KikoWall<T: Real> {
    distance: T,
    hit: bool,
    up: bool,
    level: T,
}
impl<T: Real> KikoWall<T> {
    fn new(s: T, h: T, up: bool, hit: bool, sd: T) -> Self {
        Self {
            distance: log_ratio(h, s).abs() / sd,
            hit,
            up,
            level: h,
        }
    }
    fn layer(self) -> T {
        if self.up {
            self.distance
        } else {
            -self.distance
        }
    }
    fn tail(self, end: T, mass: T) -> (T, T) {
        if self.hit || end.val() <= 0. {
            (mass, T::zero())
        } else {
            weighted_image(self.distance * 2., end, mass)
        }
    }
}
// Conditioning the strong Markov first-passage integral on the terminal
// value gives the Gaussian reflection at distance a+|x-A|. The image
// for visits to A then B has distance a+|A-B|+|x-B|. Factor their
// difference of squares to retain a tiny surviving premium.
fn sequential<T: Real>(
    first: KikoWall<T>,
    second: KikoWall<T>,
    gap: T,
    end: T,
    tail: (T, T),
) -> (T, T) {
    if end.val() <= 0. || touched(first.level, second.level, second.up) {
        return (T::zero(), tail.0 + tail.1);
    }
    let small = gap.min_val(end);
    let far = first.distance + gap.max_val(end);
    let (dead, live) = weighted_image(small * 2., far, tail.0);
    (live, tail.1 + dead)
}

// Conditional probability of hitting KI without hitting the opposite KO.
// Pair the reflected densities before summation. The n=0 image has the
// single KI exponent, including when both marginal KOs round to vanilla.
pub(super) fn independent<T: Real>(x: T, r: T, y: T, q: T, ko: T, mass: T) -> T {
    if q.val() <= 0. {
        return T::zero();
    }
    if y.val() <= 0. {
        return ko;
    }
    let width = x + r;
    let mut total = T::zero();
    // width > 1 in this image expansion, with image n bounded by
    // exp(-2 n² width²) times the leading density.
    let (_, cl) = exp_neg(r * 4., q);
    for n in 0..32 {
        let d = width * (n as f64);
        let (image, _) = weighted_image((x + d) * 2., y + d, mass);
        if image.val() <= f64::EPSILON * total.val() {
            break;
        }
        let w = width + d;
        let (a, al) = exp_neg(q * 2., w + x + d);
        let (b, bl) = exp_neg(r * 2., w + y + d);
        total += image * (al * bl - a * b * cl);
    }
    total
}

impl<T: Real> DatedFxKikoBarrierOption<T> {
    /// Set `domestic_df` and `foreign_df` from continuously compounded domestic/foreign rates.
    pub fn with_continuous_rates(mut self, r_dom: T, r_for: T) -> Result<Self, FxKikoError> {
        TapeScope::rollback_on_err(|| {
            if !r_dom.all_lanes_finite() || !r_for.all_lanes_finite() {
                return Err(FxKikoError::InvalidTerms("rates must be finite"));
            }
            let t = self.time_to_expiry()?;
            self.domestic_df = (-r_dom * t).exp();
            self.foreign_df = (-r_for * t).exp();
            if [self.domestic_df, self.foreign_df]
                .iter()
                .any(|df| !df.all_lanes_finite() || df.val() <= 0.)
            {
                return Err(FxKikoError::Numerical);
            }
            Ok(self)
        })
    }

    pub fn time_to_expiry(&self) -> Result<f64, FxKikoError> {
        if self.expiry_date < self.as_of {
            return Err(FxKikoError::InvalidTerms("expiry_date precedes as_of"));
        }
        let t = curve_time(&self.day_counter, self.as_of, self.expiry_date);
        if !t.is_finite() || t < 0.0 {
            return Err(FxKikoError::InvalidTerms("invalid time to expiry"));
        }
        Ok(t)
    }

    /// Prices the KIKO/KOKI barrier option inferring barrier directions from `barrier > spot`
    /// for both levels. The directions are fixed before any future activation.
    /// Use [`Self::price_with_barrier_directions`] for a seasoned option whose
    /// spot may have crossed either level.
    pub fn price(&self) -> Result<FxKikoValuation<T>, FxKikoError> {
        TapeScope::rollback_on_err(|| self.price_inner(None))
    }

    /// Prices the KIKO/KOKI barrier option with explicit barrier breach directions
    /// (`ki_is_up`: KI triggers for `spot >= knock_in_barrier`; `ko_is_up`: KO triggers for
    /// `spot >= knock_out_barrier`). A sequential second barrier is tested
    /// only from its activation, including the instant it activates.
    pub fn price_with_barrier_directions(
        &self,
        ki_is_up: bool,
        ko_is_up: bool,
    ) -> Result<FxKikoValuation<T>, FxKikoError> {
        TapeScope::rollback_on_err(|| self.price_inner(Some((ki_is_up, ko_is_up))))
    }

    fn live_prices(
        &self,
        x: KikoWall<T>,
        r: KikoWall<T>,
        sd: T,
        dbl: FxDoubleBarrierValue<T>,
    ) -> Result<[T; 5], FxKikoError> {
        use FxKikoError::Numerical;
        use FxKikoTriggerStyle::*;
        let (s, dd, df) = (self.spot, self.domestic_df, self.foreign_df);
        let (ki, ko, ki_up, ko_up) = (x.level, r.level, x.up, r.up);
        let opposite = ki_up != ko_up;
        let vanilla_u = dbl.vanilla;
        let call = self.side == FxOptionSide::Call;
        let gap = log_ratio(ki, ko).abs() / sd;
        let (_, forward) = terminal_forward(s, dd, df);
        let z = |level: T| {
            let k = if let Some(f) = forward {
                log_ratio(level, f)
            } else {
                log_ratio(level, s) - log_ratio(df, dd)
            };
            k / sd + if call { -sd * 0.5 } else { sd * 0.5 }
        };
        let (weight, post) = payment_weight(if call { s * df } else { self.strike * dd });
        let layers = Some((-x.layer(), r.layer()));
        // Center near the payoff kink to retain the full width of
        // surviving strikes only a few ULPs from the barrier.
        let strike = z(self.strike);
        let (levels, k, center) = if strike.val().abs() <= 65. {
            (
                (
                    log_ratio(ki, self.strike) / sd,
                    log_ratio(ko, self.strike) / sd,
                ),
                T::zero(),
                strike,
            )
        } else {
            ((z(ki), z(ko)), strike, T::zero())
        };
        let density = |z: T, from_ki: T, to_ko: T| {
            let y = if ki_up { -from_ki } else { from_ki };
            let q = if ko_up { to_ko } else { -to_ko };
            let mass = terminal_density(z, weight);
            let a = x.tail(y, mass);
            let b = r.tail(q, mass);
            let price = match self.trigger_style {
                IndependentKiAndKo if x.hit || r.hit || opposite && gap.val() <= 1. => T::zero(),
                IndependentKiAndKo if opposite => {
                    independent(x.distance, r.distance, y, q, b.1, mass)
                }
                IndependentKiAndKo | SequentialKiThenKo => sequential(x, r, gap, q, a).0,
                SequentialKoThenKi => sequential(r, x, gap, y, b).1,
            };
            Ok([a.0, a.1, b.1, b.0, price])
        };
        let p = terminal_integral(
            levels,
            sd,
            Some((k, call)),
            weight,
            layers,
            Some(center),
            density,
        )
        .map_err(|_| Numerical)?
        .map(|v| v * post);
        let (i, a) = split([p[0], p[1]], vanilla_u).map_err(|_| Numerical)?;
        let (o, b) = split([p[2], p[3]], vanilla_u).map_err(|_| Numerical)?;
        let primary = if self.trigger_style == IndependentKiAndKo && opposite && gap.val() <= 1. {
            // In a narrow corridor the double KO is a small fraction
            // of the surviving single KO, so direct replication is stable.
            o - dbl.knock_out
        } else {
            p[4]
        };
        Ok([i, a, o, b, primary.max_val(T::zero()).min_val(vanilla_u)])
    }

    fn price_inner(
        &self,
        explicit_dirs: Option<(bool, bool)>,
    ) -> Result<FxKikoValuation<T>, FxKikoError> {
        use FxKikoError::{InvalidTerms, Numerical};
        let t = self.time_to_expiry()?;
        let pos = [
            self.spot,
            self.strike,
            self.knock_in_barrier,
            self.knock_out_barrier,
            self.domestic_df,
            self.foreign_df,
            self.notional_foreign,
        ];
        if !pos.iter().all(|x| x.all_lanes_finite() && x.val() > 0.0) {
            return Err(InvalidTerms("inputs must be finite and positive"));
        }
        if !self.volatility.all_lanes_finite()
            || (t > 0.0 && self.volatility.val() <= 0.0)
            || (t == 0.0 && self.volatility.val() < 0.0)
        {
            return Err(InvalidTerms("volatility must be positive for t > 0"));
        }
        if self.knock_in_barrier.val() == self.knock_out_barrier.val() {
            return Err(InvalidTerms("KI and KO barriers must differ"));
        }
        if t == 0.0 && (self.domestic_df.val() != 1.0 || self.foreign_df.val() != 1.0) {
            return Err(InvalidTerms("discount factors must be 1.0 at expiry"));
        }

        use FxKikoTriggerStyle::*;
        let (ki, ko, s, dd, df) = (
            self.knock_in_barrier,
            self.knock_out_barrier,
            self.spot,
            self.domestic_df,
            self.foreign_df,
        );
        let (ki_up, ko_up) = explicit_dirs.unwrap_or((ki.val() > s.val(), ko.val() > s.val()));
        let hit_ki = self.already_knocked_in || touched(s, ki, ki_up);
        let hit_ko = self.already_knocked_out || touched(s, ko, ko_up);
        let opposite = ki_up != ko_up;
        let ki_nearer = (ki.val() < ko.val()) == ki_up;
        let dbl = FxDoubleBarrier {
            side: self.side,
            spot: s,
            strike: self.strike,
            lower: ki.min_val(ko),
            upper: ki.max_val(ko),
            time: t,
            domestic_df: dd,
            foreign_df: df,
            volatility: self.volatility,
            previously_touched: hit_ki || hit_ko,
        }
        .price()
        .map_err(|_| Numerical)?;
        let vanilla_u = dbl.vanilla;

        let sd = self.volatility * t.sqrt();
        let remote = |h: T, up: bool| {
            let sign = if up { 1. } else { -1. };
            let start = log_ratio(h.val(), s.val()) * sign;
            let end = start - log_ratio(df.val(), dd.val()) * sign;
            start > 80. * sd.val() && end > (80. + 0.5 * sd.val()) * sd.val()
        };
        let [single_ki_u, ki_out, single_ko_u, ko_in, trigger] =
            if t == 0. || (hit_ki || remote(ki, ki_up)) && (hit_ko || remote(ko, ko_up)) {
                let pair = |hit| {
                    if hit {
                        [vanilla_u, T::zero()]
                    } else {
                        [T::zero(), vanilla_u]
                    }
                };
                let [i, a] = pair(hit_ki);
                let [b, o] = pair(hit_ko);
                let p = if self.trigger_style == SequentialKoThenKi {
                    vanilla_u
                } else {
                    T::zero()
                };
                [i, a, o, b, p]
            } else {
                let x = KikoWall::new(s, ki, ki_up, hit_ki, sd);
                let r = KikoWall::new(s, ko, ko_up, hit_ko, sd);
                self.live_prices(x, r, sd, dbl)?
            };
        let (dko_u, dki_u) = if hit_ki || hit_ko || opposite {
            (dbl.knock_out, dbl.knock_in)
        } else if ki_nearer {
            (ki_out, single_ki_u)
        } else {
            (single_ko_u, ko_in)
        };
        let price_u = match self.trigger_style {
            IndependentKiAndKo if hit_ko => T::zero(),
            IndependentKiAndKo | SequentialKiThenKo if hit_ki => single_ko_u,
            SequentialKoThenKi if hit_ko => single_ki_u,
            SequentialKoThenKi if touched(ko, ki, ki_up) => vanilla_u,
            _ => trigger,
        };
        let n = self.notional_foreign;
        let scaled = [
            price_u * n,
            price_u,
            vanilla_u * n,
            single_ko_u * n,
            single_ki_u * n,
            dko_u * n,
            dki_u * n,
        ];
        if !scaled.iter().all(|x| x.all_lanes_finite()) {
            return Err(Numerical);
        }
        Ok(FxKikoValuation {
            price: scaled[0],
            price_per_unit_foreign: scaled[1],
            vanilla_price: scaled[2],
            single_knock_out_price: scaled[3],
            single_knock_in_price: scaled[4],
            double_knock_out_price: scaled[5],
            double_knock_in_price: scaled[6],
        })
    }
}

// ============================================================================
// Part 3: FX Volatility Time Weighting
// ============================================================================

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FxVolTimeWeightingError {
    #[error("invalid FX vol time weighting configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("invalid FX vol time weighting query: {0}")]
    InvalidQuery(&'static str),
    #[error("invalid pillar volatilities: {0}")]
    InvalidVolatility(&'static str),
}

/// Calendar-day variance clock. Weekday weights are Monday through Sunday.
/// On a trading-center holiday, prorate the base amount by open center
/// weight. Weekends keep their base weight. Add any event jump last.
#[derive(Clone, Debug)]
pub struct FxVolTimeWeighting {
    as_of: Date,
    day_counter: DayCounter,
    weekday_weights: [f64; 7],
    trading_centers: Vec<(BitsetCalendar, f64)>,
    total_center_weight: f64,
    events: BTreeMap<Date, f64>,
}

impl FxVolTimeWeighting {
    pub fn try_new(
        as_of: Date,
        day_counter: DayCounter,
        weekday_weights: [f64; 7],
        trading_centers: Vec<(BitsetCalendar, f64)>,
        events: BTreeMap<Date, f64>,
    ) -> Result<Self, FxVolTimeWeightingError> {
        use FxVolTimeWeightingError::InvalidConfig;
        let bad = |w: f64| !w.is_finite() || w < 0.0;
        if weekday_weights.iter().copied().any(bad)
            || trading_centers.iter().any(|(_, w)| bad(*w))
            || events.values().copied().any(bad)
        {
            return Err(InvalidConfig(
                "weights and event jumps must be finite and >= 0",
            ));
        }
        let total_center_weight: f64 = trading_centers.iter().map(|(_, w)| *w).sum();
        if !trading_centers.is_empty()
            && (!total_center_weight.is_finite() || total_center_weight <= 0.0)
        {
            return Err(InvalidConfig(
                "center weights must have a finite positive sum",
            ));
        }
        let weights = Self {
            as_of,
            day_counter,
            weekday_weights,
            trading_centers,
            total_center_weight,
            events,
        };
        if weights
            .events
            .keys()
            .any(|&date| !weights.daily_weight(date).is_finite())
        {
            return Err(InvalidConfig("non-finite daily weight on an event date"));
        }
        Ok(weights)
    }

    pub fn as_of(&self) -> Date {
        self.as_of
    }
    pub fn weekday_weights(&self) -> [f64; 7] {
        self.weekday_weights
    }

    /// Single-day variance weight accrued on civil date `date`.
    pub fn daily_weight(&self, date: Date) -> f64 {
        let wd = date.weekday();
        let base = self.weekday_weights[wd as usize];
        let scaled = if self.trading_centers.is_empty() {
            base
        } else {
            let active: f64 = self
                .trading_centers
                .iter()
                .filter(|(cal, _)| cal.is_business_day(date) || cal.is_weekend(wd))
                .map(|(_, w)| *w)
                .sum();
            mul_ratio(base, active, self.total_center_weight)
        };
        scaled + self.events.get(&date).copied().unwrap_or(0.0)
    }

    fn day_span(&self, date: Date) -> Result<i32, FxVolTimeWeightingError> {
        let span = i64::from(date.days()) - i64::from(self.as_of.days());
        if !(0..=400_000).contains(&span) {
            return Err(FxVolTimeWeightingError::InvalidQuery("date out of range"));
        }
        Ok(span as i32)
    }

    fn year_fraction(&self, date: Date) -> Result<f64, FxVolTimeWeightingError> {
        if date == self.as_of {
            return Ok(0.0);
        }
        let t = self.day_counter.year_fraction(self.as_of, date, None, None);
        t.is_finite()
            .then_some(t)
            .ok_or(FxVolTimeWeightingError::InvalidQuery(
                "non-finite year fraction",
            ))
    }

    fn finite_weight(w: f64) -> Result<f64, FxVolTimeWeightingError> {
        w.is_finite()
            .then_some(w)
            .ok_or(FxVolTimeWeightingError::InvalidQuery(
                "non-finite cumulative weight",
            ))
    }

    /// Raw cumulative day-weight sum over `(as_of, date]`.
    pub fn cumulative_weight(&self, date: Date) -> Result<f64, FxVolTimeWeightingError> {
        Self::finite_weight(
            (1..=self.day_span(date)?)
                .map(|k| self.daily_weight(self.as_of.add_days(k)))
                .sum(),
        )
    }

    /// Effective variance time in day-counter years. Civil dates sharing a year fraction
    /// (e.g. 30/360 month ends) contribute only once.
    pub fn effective_time(&self, date: Date) -> Result<f64, FxVolTimeWeightingError> {
        self.day_span(date)?;
        let ([w], _) = self.weight_intervals([self.year_fraction(date)?])?;
        Ok(w.to_f64())
    }

    /// Continuous piecewise-linear effective variance time for a calendar year fraction.
    pub fn effective_time_fraction(&self, t: f64) -> Result<f64, FxVolTimeWeightingError> {
        if !(0.0..=1000.0).contains(&t) {
            return Err(FxVolTimeWeightingError::InvalidQuery("t out of [0, 1000]"));
        }
        let ([w], _) = self.weight_intervals([t])?;
        Ok(w.to_f64())
    }

    // Visit dates once for ordered queries. Accumulate each interval
    // directly so a large earlier event cannot erase a later increment.
    fn weight_intervals<const N: usize>(
        &self,
        times: [f64; N],
    ) -> Result<([Wide; N], f64), FxVolTimeWeightingError> {
        let mut out = [Wide::ZERO; N];
        let mut i = times.partition_point(|&t| t == 0.);
        if i == N {
            return Ok((out, 0.));
        }
        let (mut prev, mut start, mut rate, mut initial) = (0., 0., 0., 0.);
        for k in 1..=400_000 {
            let d = self.as_of.add_days(k);
            let t = self.year_fraction(d)?;
            if t <= prev {
                continue;
            }
            let slope = self.daily_weight(d);
            if prev == 0. {
                initial = slope;
            }
            // Integrate a run of equal daily weights in one step.
            if slope != rate {
                out[i] = out[i] + Wide::from_f64(rate) * (prev - start);
                start = prev;
                rate = slope;
            }
            while times[i] <= t {
                out[i] = out[i] + Wide::from_f64(rate) * (times[i] - start);
                start = times[i];
                i += 1;
                if i == N {
                    Self::finite_weight(
                        out.iter().copied().fold(Wide::ZERO, |a, b| a + b).to_f64(),
                    )?;
                    return Ok((out, initial));
                }
            }
            prev = t;
        }
        Err(FxVolTimeWeightingError::InvalidQuery("t exceeds horizon"))
    }

    /// Interpolate FX Black volatility linearly in weighted total variance.
    /// The weight of the second total variance is the fraction of variance
    /// time elapsed between the pillars. If this clock stands still, use
    /// the calendar fraction. Beyond the second pillar, extend the last
    /// forward variance, treating accepted roundoff-sized negatives as zero.
    pub fn interpolate_fx_black_vol<T: Real>(
        &self,
        t1: f64,
        sigma1: T,
        t2: f64,
        sigma2: T,
        t_query: f64,
    ) -> Result<T, FxVolTimeWeightingError> {
        TapeScope::rollback_on_err(|| self.interpolate_inner(t1, sigma1, t2, sigma2, t_query))
    }

    fn interpolate_inner<T: Real>(
        &self,
        t1: f64,
        sigma1: T,
        t2: f64,
        sigma2: T,
        tq: f64,
    ) -> Result<T, FxVolTimeWeightingError> {
        use FxVolTimeWeightingError::{InvalidQuery, InvalidVolatility};
        if !t1.is_finite() || !t2.is_finite() || !tq.is_finite() || t1 < 0.0 || t2 <= t1 || tq < 0.0
        {
            return Err(InvalidQuery("require 0 <= t1 < t2 and t_query >= 0"));
        }
        if !sigma1.all_lanes_finite()
            || !sigma2.all_lanes_finite()
            || sigma1.val() < 0.0
            || sigma2.val() < 0.0
        {
            return Err(InvalidVolatility(
                "pillar vols must be finite and non-negative",
            ));
        }
        let coeff = Wide::from_f64;
        let (x, y) = (coeff(sigma1.val()), coeff(sigma2.val()));
        let (v1, v2) = (x * x * t1, y * y * t2);
        let valid = |vol: T, t| T::sum_products(&[(coeff(t), [vol, vol])]).all_lanes_finite();
        if !valid(sigma1, t1) || !valid(sigma2, t2) {
            return Err(InvalidVolatility("non-finite total variance"));
        }
        // Factor the time increment before subtraction. Adjacent knots
        // can differ by less than an ULP of total variance.
        let dv = (y - x) * (y + x) * t1 + y * y * (coeff(t2) - coeff(t1));
        if (dv + v1 * (8. * f64::EPSILON)).hi < 0. {
            return Err(InvalidVolatility(
                "negative forward variance between pillars",
            ));
        }
        if tq.max(t2) > 1000. {
            return Err(InvalidQuery("t out of [0, 1000]"));
        }
        let ([a, b, c], initial) =
            self.weight_intervals([tq.min(t1), tq.clamp(t1, t2), tq.max(t2)])?;
        let linear = |vol: T, factor: Wide| T::sum_products(&[(scaled_sqrt(factor), [vol])]);
        let out = if tq <= t1 {
            let (sig, t, total) = if t1 > 0. {
                (sigma1, t1, a + b)
            } else {
                (sigma2, t2, c)
            };
            if total.is_zero() || tq == t {
                sig
            } else if tq == 0. {
                linear(sig, coeff(initial) * t / total)
            } else {
                linear(sig, a * t / total / tq)
            }
        } else if tq <= t2 {
            let (left, right) = if (b + c).is_zero() {
                (coeff(tq) - coeff(t1), coeff(t2) - coeff(tq))
            } else {
                (b, c)
            };
            let k1 = right * t1 / (left + right) / tq;
            let k2 = left * t2 / (left + right) / tq;
            if k1.is_zero() {
                linear(sigma2, k2)
            } else if k2.is_zero() {
                linear(sigma1, k1)
            } else if x.is_zero() && y.is_zero() {
                T::zero()
            } else {
                ql_math::scaled_math::hypot(linear(sigma1, k1), linear(sigma2, k2))
            }
        } else if b.is_zero() {
            if a.is_zero() {
                sigma2
            } else {
                linear(sigma2, (a + c) * t2 / a / tq)
            }
        } else if c.is_zero() || dv.hi < 0. {
            linear(sigma2, coeff(t2) / tq)
        } else if t1 == 0. {
            linear(sigma2, (b + c) * t2 / b / tq)
        } else {
            // The final forward variance is applied over the remaining
            // weighted time. Keep the two signed coefficients on a common
            // scale even when the annualized result is very small.
            let ratio = c / b;
            let level = (v2 + dv * ratio) / tq;
            if level.hi <= 0. {
                T::zero()
            } else if T::has_nested_derivatives() {
                let u = ratio / level / tq;
                let normalized = T::sum_products(&[
                    (coeff(t2) / tq / level, [sigma2, sigma2]),
                    (u * t2, [sigma2, sigma2]),
                    (-(u * t1), [sigma1, sigma1]),
                ]);
                normalized.sqrt() * scaled_sqrt(level).to_f64()
            } else {
                let root = scaled_sqrt(level);
                let u = -(ratio * t1 / tq);
                let v = (coeff(1.) + ratio) * t2 / tq;
                let h = u * v / (level * root);
                let cross = -(h * x * y);
                T::lift_jet2(
                    &[sigma1, sigma2],
                    root.to_f64(),
                    &Jet2Term {
                        grad: [u * x / root, v * y / root],
                        hess: [[h * y * y, cross], [cross, h * x * x]],
                    },
                )
            }
        };
        out.all_lanes_finite()
            .then_some(out)
            .ok_or(InvalidVolatility("non-finite volatility"))
    }

    /// Date-based convenience wrapper for [`Self::interpolate_fx_black_vol`].
    pub fn interpolate_fx_black_vol_by_date<T: Real>(
        &self,
        d1: Date,
        sigma1: T,
        d2: Date,
        sigma2: T,
        d_query: Date,
    ) -> Result<T, FxVolTimeWeightingError> {
        TapeScope::rollback_on_err(|| {
            if d1 < self.as_of || d2 <= d1 || d_query < self.as_of {
                return Err(FxVolTimeWeightingError::InvalidQuery(
                    "require as_of <= d1 < d2 and d_query >= as_of",
                ));
            }
            self.interpolate_inner(
                self.year_fraction(d1)?,
                sigma1,
                self.year_fraction(d2)?,
                sigma2,
                self.year_fraction(d_query)?,
            )
        })
    }
}
