//! Mark-to-market FX-resettable cross-currency swaps and AD-IFT curve bootstrapping
//! (`QuantExt::CrossCcyBasisMtMResetSwap`, `CrossCcyFixFloatMtMResetSwap`,
//! `CrossCcyBasisMtMResetSwapHelper`), dated FX KIKO barrier options
//! (`OREData::FxKikoBarrierOption` plus sequential double-trigger KIKO/KOKI),
//! and calendar/event FX volatility time weighting (`QuantExt::FxVolatilityTimeWeighting`).

use crate::black_delta::log_ratio;
use crate::{FxDoubleBarrier, FxOptionSide};
use ql_ad::{Dual, Dual2, Real, TapeScope, try_ift_lift_1d};
use ql_curves::{DiscountCurve, DiscountCurveSlice, TodayFixing, YieldTermStructure};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError,
};
use ql_vol::black76_undiscounted;
use std::collections::BTreeMap;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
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
    let tt = dc.year_fraction(r, target, None, None);
    if !tt.is_finite() || tt < 0.0 {
        return Err(InvalidMarket("invalid curve year fraction"));
    }
    let df_t = check_positive(curve.discount_factor(tt))?;
    if anchor == r {
        return Ok(df_t);
    }
    let ta = dc.year_fraction(r, anchor, None, None);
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
        check_positive(
            self.spot_fx * (self.df_for(self.spot_date, d)? / self.df_dom(self.spot_date, d)?),
        )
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
        check_finite((s / e - T::one()) / p.accrual_fraction)
    }
}

fn resolve_periods(
    sched: &Schedule,
    cfg: &MtmResetLegScheduleConfig<'_>,
    fx: Option<(u32, &BitsetCalendar)>,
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
    sched
        .dates()
        .windows(2)
        .map(|w| {
            let (s, e) = (w[0], w[1]);
            if e <= s {
                return Err(InvalidTerms("schedule dates must increase"));
            }
            let tau = cfg.accrual_dc.year_fraction(s, e, Some(s), Some(e));
            if !tau.is_finite() || tau <= 0.0 {
                return Err(InvalidTerms("invalid accrual fraction"));
            }
            let payment_date = shift(cfg.payment_calendar, e, p_lag, cfg.payment_bdc)?;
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
    ) -> Result<Self, MtmResetXccyError> {
        if !notional.all_lanes_finite()
            || notional.val() <= 0.0
            || !p1.all_lanes_finite()
            || !p2.all_lanes_finite()
        {
            return Err(MtmResetXccyError::InvalidTerms("invalid notional or rates"));
        }
        let foreign_periods = resolve_periods(spec.foreign_schedule, spec.foreign_cfg, None)?;
        let domestic_periods = resolve_periods(
            spec.domestic_schedule,
            spec.domestic_cfg,
            Some((spec.fx_fixing_days, spec.fx_fixing_calendar)),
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

fn evaluate_mtm_reset_swap<T: Real>(
    core: &MtmResetScheduleCore,
    direction: MtmResetXccyDirection,
    n_f: T,
    for_leg: MtmLegKind<T>,
    dom_leg: MtmLegKind<T>,
    mkt: &MtmResetXccyMarket<'_, T>,
) -> Result<MtmResetXccyValuation<T>, MtmResetXccyError> {
    mkt.validate()?;
    let (s_for, s_dom) = direction.signs();
    let fx_as_of = mkt.forward_fx_inner(mkt.as_of)?;
    let df_for = |d| mkt.df_for(mkt.as_of, d);
    let df_dom = |d| mkt.df_dom(mkt.as_of, d);

    // Leg 0: constant-notional foreign leg (-N_f at t_0, +N_f at t_n, foreign coupons).
    let mut c_prin = T::zero();
    if mkt.entitled(core.initial_exchange_foreign) {
        c_prin -= n_f * df_for(core.initial_exchange_foreign)?;
    }
    if mkt.entitled(core.final_exchange_foreign) {
        c_prin += n_f * df_for(core.final_exchange_foreign)?;
    }
    let (mut c_flt, mut a_for) = (T::zero(), T::zero());
    for p in &core.foreign_periods {
        if mkt.entitled(p.payment_date) {
            let unit = n_f * p.accrual_fraction * df_for(p.payment_date)?;
            a_for += unit;
            if let MtmLegKind::Float(g, _) = for_leg {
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
        let n_d = check_positive(n_f * mkt.reset_fx(fx_fix, fx_val)?)?;
        reset_notionals.push(n_d);
        if se {
            r_not -= n_d * df_dom(p.accrual_start)?;
        }
        if ee {
            r_not += n_d * df_dom(p.accrual_end)?;
        }
        if pe {
            let unit = n_d * p.accrual_fraction * df_dom(p.payment_date)?;
            a_dom += unit;
            if let MtmLegKind::Float(g, _) = dom_leg {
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

/// 1D first-order scalar jet `(value, d/dy)` over `T: Real` for AD-active IFT slope lifting.
#[derive(Copy, Clone, Debug, Default)]
struct Jet1<T: Real>(T, T);

impl<T: Real> Jet1<T> {
    #[inline]
    fn c(v: T) -> Self {
        Self(v, T::zero())
    }
    #[inline]
    fn var(v: T) -> Self {
        Self(v, T::one())
    }
}

macro_rules! impl_jet1_ops {
    ($($tr:ident::$fn:ident($a:ident, $b:ident) => $body:expr;)*) => {
        $(impl<T: Real> $tr for Jet1<T> {
            type Output = Self;
            fn $fn(self, $b: Self) -> Self { let $a = self; $body }
        })*
    };
}
macro_rules! impl_jet1_f64_ops {
    ($($tr:ident::$fn:ident($a:ident, $b:ident) => $body:expr;)*) => {
        $(impl<T: Real> $tr<f64> for Jet1<T> {
            type Output = Self;
            fn $fn(self, $b: f64) -> Self { let $a = self; $body }
        })*
    };
}
macro_rules! impl_jet1_assign {
    ($($tr:ident::$fn:ident => $op:tt;)*) => {
        $(impl<T: Real> $tr for Jet1<T> {
            fn $fn(&mut self, o: Self) { *self = *self $op o; }
        })*
    };
}
impl_jet1_ops! {
    Add::add(a, b) => Self(a.0 + b.0, a.1 + b.1);
    Sub::sub(a, b) => Self(a.0 - b.0, a.1 - b.1);
    Mul::mul(a, b) => Self(a.0 * b.0, a.1 * b.0 + a.0 * b.1);
    Div::div(a, b) => { let q = a.0 / b.0; Self(q, (a.1 - q * b.1) / b.0) };
}
impl_jet1_f64_ops! {
    Add::add(a, b) => Self(a.0 + b, a.1);
    Sub::sub(a, b) => Self(a.0 - b, a.1);
    Mul::mul(a, b) => Self(a.0 * b, a.1 * b);
    Div::div(a, b) => Self(a.0 / b, a.1 / b);
}
impl_jet1_assign! { AddAssign::add_assign => +; SubAssign::sub_assign => -; MulAssign::mul_assign => *; DivAssign::div_assign => /; }
impl<T: Real> Neg for Jet1<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}
impl<T: Real> PartialEq for Jet1<T> {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl<T: Real> PartialOrd for Jet1<T> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        self.0.partial_cmp(&o.0)
    }
}
impl<T: Real> fmt::Display for Jet1<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

macro_rules! jet1_unary {
    ($($fn:ident($s:ident) => $body:expr;)*) => { $(fn $fn(self) -> Self { let $s = self; $body })* };
}
impl<T: Real> Real for Jet1<T> {
    fn needs_second_order() -> bool {
        false
    }
    fn from_f64(v: f64) -> Self {
        Self(T::from_f64(v), T::zero())
    }
    fn val(self) -> f64 {
        self.0.val()
    }
    fn all_lanes_finite(&self) -> bool {
        self.0.all_lanes_finite() && self.1.all_lanes_finite()
    }
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.0.has_nonzero_derivative_lanes() || self.1.has_nonzero_derivative_lanes()
    }
    fn powf(self, p: f64) -> Self {
        Self(
            self.0.powf(p),
            if p == 0.0 {
                T::zero()
            } else {
                self.0.powf(p - 1.0) * p * self.1
            },
        )
    }
    fn pow(self, p: Self) -> Self {
        let v = self.0.pow(p.0);
        Self(v, v * (p.1 * self.0.ln() + p.0 * self.1 / self.0))
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
    fn min_val(self, o: Self) -> Self {
        if self.0.val() <= o.0.val() { self } else { o }
    }
    fn max_val(self, o: Self) -> Self {
        if self.0.val() >= o.0.val() { self } else { o }
    }
    jet1_unary! {
        abs(s) => if s.0.val() >= 0.0 { s } else { -s };
        sqrt(s) => { let g = s.0.sqrt(); Self(g, if g.val() == 0.0 { T::zero() } else { s.1 / (g * 2.0) }) };
        exp(s) => { let e = s.0.exp(); Self(e, e * s.1) };
        ln(s) => Self(s.0.ln(), s.1 / s.0);
        sin(s) => Self(s.0.sin(), s.0.cos() * s.1);
        cos(s) => Self(s.0.cos(), -s.0.sin() * s.1);
        tan(s) => { let c = s.0.cos(); Self(s.0.tan(), s.1 / (c * c)) };
        atan(s) => Self(s.0.atan(), s.1 / (T::one() + s.0 * s.0));
        sinh(s) => Self(s.0.sinh(), s.0.cosh() * s.1);
        cosh(s) => Self(s.0.cosh(), s.0.sinh() * s.1);
        tanh(s) => { let th = s.0.tanh(); Self(th, (T::one() - th * th) * s.1) };
        erf(s) => Self(s.0.erf(), (-s.0 * s.0).exp() * std::f64::consts::FRAC_2_SQRT_PI * s.1);
        norm_cdf(s) => Self(s.0.norm_cdf(), s.0.norm_pdf() * s.1);
        norm_pdf(s) => { let p = s.0.norm_pdf(); Self(p, -s.0 * p * s.1) };
    }
}

struct ConstJetYts<'a, T: Real>(&'a dyn YieldTermStructure<T>);
impl<T: Real> YieldTermStructure<Jet1<T>> for ConstJetYts<'_, T> {
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> Jet1<T> {
        Jet1::c(self.0.discount_factor(t))
    }
    fn zero_rate(&self, t: f64) -> Jet1<T> {
        Jet1::c(self.0.zero_rate(t))
    }
    fn instantaneous_forward(&self, t: f64) -> Jet1<T> {
        Jet1::c(self.0.instantaneous_forward(t))
    }
    fn integration_knots(&self) -> &[f64] {
        self.0.integration_knots()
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

fn run_primal_without_tape<R, E, F: FnOnce() -> Result<R, E>>(f: F) -> Result<R, E> {
    let mut out: Option<Result<R, E>> = None;
    let _: Result<(), ()> = TapeScope::rollback_on_err(|| {
        out = Some(f());
        Err(())
    });
    out.expect("closure executes unconditionally")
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
    tm: f64,
    need_second_order: bool,
) -> Result<(f64, f64, f64), MtmResetXccyError> {
    use MtmResetXccyError::BootstrapFailed;
    let swap_d1 = swap.map_scalar(|x| Dual::<1>::from_value(x.val()));
    let scale = (swap.foreign_notional.val() * market.spot_fx.val()).max(1.0);
    let eval_d = |y: f64| eval_trial_npv(&swap_d1, market, times, prev_dfs, Dual::variable(y, 0));

    let y0 = market
        .foreign_projection
        .discount_factor(tm)
        .val()
        .clamp(1e-6, 1e3)
        .ln()
        .clamp(-10.0, 2.0);
    let f0 = eval_d(y0)?.val;
    let (mut lo, mut hi, mut f_lo) = (y0, y0, f0);
    if f0.abs() > 1e-15 * scale {
        let mut br = None;
        for k in 0..24u32 {
            let span = 0.05 * 2.0_f64.powi(k as i32);
            let (cl, ch) = ((y0 - span).max(-18.0), (y0 + span).min(6.0));
            let (vl, vh) = (eval_d(cl)?.val, eval_d(ch)?.val);
            if vl * f0 <= 0.0 {
                br = Some((cl, y0, vl));
                break;
            } else if f0 * vh <= 0.0 {
                br = Some((y0, ch, f0));
                break;
            } else if vl * vh <= 0.0 {
                br = Some((cl, ch, vl));
                break;
            }
        }
        (lo, hi, f_lo) = br.ok_or(BootstrapFailed("could not bracket pillar DF"))?;
    }

    let mut y = 0.5 * (lo + hi);
    for _ in 0..80 {
        let r = eval_d(y)?;
        if !r.all_lanes_finite() {
            return Err(BootstrapFailed("non-finite residual"));
        }
        if r.val.abs() <= 1e-14 * scale || (hi - lo).abs() <= 1e-14 * (1.0 + y.abs()) {
            break;
        }
        if f_lo * r.val <= 0.0 {
            hi = y;
        } else {
            lo = y;
            f_lo = r.val;
        }
        let mut next = 0.5 * (lo + hi);
        if r.d[0].abs() > 1e-15 * scale {
            let cand = y - r.val / r.d[0];
            if cand > lo && cand < hi {
                next = cand;
            }
        }
        if (next - y).abs() <= 1e-15 * (1.0 + y.abs()) && r.val.abs() <= 1e-12 * scale {
            y = next;
            break;
        }
        y = next;
    }
    let fin = eval_d(y)?;
    if !fin.all_lanes_finite() || fin.val.abs() > 1e-10 * scale || fin.d[0].abs() <= 1e-14 * scale {
        return Err(BootstrapFailed("pillar did not converge"));
    }
    let f_yy = if need_second_order {
        let swap_d2 = swap.map_scalar(|x| Dual2::<1>::from_value(x.val()));
        let fin2 = eval_trial_npv(&swap_d2, market, times, prev_dfs, Dual2::variable(y, 0))?;
        if !fin2.all_lanes_finite() {
            return Err(BootstrapFailed("non-finite second derivative"));
        }
        fin2.d2[0][0]
    } else {
        0.0
    };
    Ok((y, fin.d[0], f_yy))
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
    pub fn pillar_date(&self) -> Date {
        self.pillar_date
    }
    pub fn pillar_time(&self, as_of: Date, dc: &DayCounter) -> f64 {
        dc.year_fraction(as_of, self.pillar_date, None, None)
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
    /// exact AD IFT tangent/adjoint propagation in `T`.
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
            let tm = h.pillar_time(market.as_of, &market.foreign_xccy_discount_dc);
            if !tm.is_finite() || tm <= 0.0 || times.last().is_some_and(|&p| tm <= p) {
                return Err(MtmResetXccyError::InvalidPillarSchedule);
            }
            times.push(tm);
        }

        let need_2nd = T::needs_second_order();
        let (mut s_times, mut s_f64, mut s_t) = (
            Vec::with_capacity(helpers.len()),
            Vec::with_capacity(helpers.len()),
            Vec::with_capacity(helpers.len()),
        );
        for (m, h) in helpers.iter().enumerate() {
            let tm = times[m];
            s_times.push(tm);
            let (y_star, j_m, f_yy) = run_primal_without_tape(|| {
                solve_pillar_primal_and_slope(&h.swap, market, &s_times, &s_f64, tm, need_2nd)
            })?;
            let (r_t, f_y_t) = if need_2nd {
                let mut trial_j: Vec<Jet1<T>> = s_t.iter().copied().map(Jet1::c).collect();
                trial_j.push(Jet1::var(T::from_f64(y_star)).exp());
                let curve_j = DiscountCurveSlice::new(market.as_of, &s_times, &trial_j);
                let (dd_j, dp_j, fp_j) = (
                    ConstJetYts(market.domestic_discount),
                    ConstJetYts(market.domestic_projection),
                    ConstJetYts(market.foreign_projection),
                );
                let mkt_j = market.view(Jet1::c(market.spot_fx), [&dd_j, &dp_j, &curve_j, &fp_j]);
                let swap_j = h.swap.map_scalar(Jet1::c);
                let res_j = swap_j.npv_domestic(&mkt_j)?;
                (res_j.0, res_j.1)
            } else {
                let mut trial_t = s_t.clone();
                trial_t.push(T::from_f64(y_star.exp()));
                let curve_t = DiscountCurveSlice::new(market.as_of, &s_times, &trial_t);
                let r_t = h.swap.npv_domestic(&market.with_foreign_xccy(&curve_t))?;
                (r_t, T::from_f64(j_m))
            };
            let y_t = try_ift_lift_1d(y_star, |_| r_t, f_y_t, f_yy)
                .map_err(|_| MtmResetXccyError::BootstrapFailed("IFT lift failed"))?;
            let p_t = check_positive(y_t.exp())?;
            s_f64.push(p_t.val());
            s_t.push(p_t);
        }
        DiscountCurve::try_new(market.as_of, s_times, s_t)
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
    /// Sequential KIKO: starts inactive with only KI active; KO activates only after KI is hit.
    SequentialKiThenKo,
    /// Sequential KOKI (resurrection): starts active with KO active; KI activates only after KO.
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

fn kiko_log_mills<T: Real>(x: T) -> T {
    let mut den = x;
    for n in (1..=24).rev() {
        den = x + T::from_f64(n as f64) / den;
    }
    -den.ln()
}

fn kiko_killed<T: Real>(x: T, h: T, m: T, sd: T) -> Result<T, FxKikoError> {
    let (z, zh) = ((x - m) / sd, h / sd);
    let (zi, cdf) = (z - zh * 2.0, z.norm_cdf());
    let lr = if zi.val() < -8.0 {
        let e = zh * ((x - h) / sd) * 2.0;
        if z.val() < -8.0 {
            e + kiko_log_mills(-zi) - kiko_log_mills(-z)
        } else {
            e + kiko_log_mills(-zi) - z * z * 0.5 - 0.5 * std::f64::consts::TAU.ln() - cdf.ln()
        }
    } else {
        zh * (m / sd) * 2.0 + zi.norm_cdf().ln() - cdf.ln()
    };
    if lr.val() > 64.0 * f64::EPSILON || lr.val().is_nan() {
        return Err(FxKikoError::Numerical);
    }
    let v = cdf * (-lr.min_val(T::zero()).exp_m1());
    if v.all_lanes_finite() && (0.0..=1.0 + 1e-13).contains(&v.val()) {
        Ok(v.max_val(T::zero()).min_val(T::one()))
    } else {
        Err(FxKikoError::Numerical)
    }
}

const GL16_HALF: [(f64, f64); 8] = [
    (0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
    (0.281_603_550_779_258_9, 0.182_603_415_044_923_58),
    (0.458_016_777_657_227_37, 0.169_156_519_395_002_54),
    (0.617_876_244_402_643_8, 0.149_595_988_816_576_74),
    (0.755_404_408_355_003, 0.124_628_971_255_533_88),
    (0.865_631_202_387_831_8, 0.095_158_511_682_492_78),
    (0.944_575_023_073_232_6, 0.062_253_523_938_647_89),
    (0.989_400_934_991_649_9, 0.027_152_459_411_754_095),
];

#[derive(Clone, Copy)]
struct KikoKernel<T: Real> {
    strike: T,
    vol: T,
    is_call: bool,
}

impl<T: Real> KikoKernel<T> {
    fn single_ko(
        self,
        spot: T,
        barrier: T,
        time: T,
        dd: T,
        df: T,
        is_up: bool,
    ) -> Result<T, FxKikoError> {
        if (is_up && spot.val() >= barrier.val()) || (!is_up && spot.val() <= barrier.val()) {
            return Ok(T::zero());
        }
        if time.val() <= 0.0 {
            return Ok(if self.is_call {
                spot - self.strike
            } else {
                self.strike - spot
            }
            .max_val(T::zero()));
        }
        let (eta, phi) = (
            if is_up { 1.0 } else { -1.0 },
            if self.is_call { 1.0 } else { -1.0 },
        );
        let sd = self.vol * time.sqrt();
        if !sd.all_lanes_finite() || sd.val() <= 0.0 {
            return Err(FxKikoError::Numerical);
        }
        let (var, carry) = (sd * sd, log_ratio(df, dd));
        let (h, k) = (
            log_ratio(barrier, spot) * eta,
            log_ratio(self.strike, spot) * eta,
        );
        if self.is_call == is_up && k.val() >= h.val() {
            return Ok(T::zero());
        }
        let m0 = (carry - var * 0.5) * eta;
        let m1 = m0 + var * eta;
        let (s0, s1) = (kiko_killed(h, h, m0, sd)?, kiko_killed(h, h, m1, sd)?);
        let mass = |mu: T, at_h: T| -> Result<T, FxKikoError> {
            if self.is_call == is_up {
                Ok(at_h - kiko_killed(k, h, mu, sd)?)
            } else if k.val() >= h.val() {
                Ok(at_h)
            } else {
                kiko_killed(k, h, mu, sd)
            }
        };
        let (p0, p1) = (mass(m0, s0)?, mass(m1, s1)?);
        let (stock, bond) = (spot * df, self.strike * dd);
        let pv = stock.mul_add(p1, -bond * p0) * phi;
        if !pv.all_lanes_finite() || pv.val() < -64.0 * f64::EPSILON * (stock.val() + bond.val()) {
            return Err(FxKikoError::Numerical);
        }
        Ok(pv.max_val(T::zero()))
    }

    /// Strong-Markov reflection-density quadrature for first-hit `b1` followed by survival
    /// against `b2` on `[tau_1, T]`.
    #[allow(clippy::too_many_arguments)]
    fn seq_first_then_survive(
        self,
        spot: T,
        b1: T,
        b2: T,
        time: f64,
        dd: T,
        df: T,
        explicit_is_up_2: Option<bool>,
    ) -> Result<T, FxKikoError> {
        let is_up_2 = explicit_is_up_2.unwrap_or_else(|| b2.val() > b1.val());
        if (is_up_2 && b1.val() >= b2.val()) || (!is_up_2 && b1.val() <= b2.val()) {
            return Ok(T::zero());
        }
        let eta1 = if b1.val() > spot.val() { 1.0 } else { -1.0 };
        let a = log_ratio(b1, spot) * eta1;
        let sd_total = self.vol * time.sqrt();
        let z_min = a / sd_total;
        let alpha =
            (log_ratio(df, dd) - sd_total * sd_total * 0.5) * eta1 * a / (sd_total * sd_total);

        let (z_min_v, alpha_v) = (z_min.val(), alpha.val());
        let z_peak_v = z_min_v.max(alpha_v.abs().sqrt());
        let z_max_v = if alpha_v >= 0.0 {
            z_peak_v + 12.0
        } else {
            let abs_a = -alpha_v;
            let c = z_peak_v + abs_a / z_peak_v + 12.0;
            0.5 * (c + (c * c - 4.0 * abs_a).max(0.0).sqrt())
        };
        let u_max = (z_max_v - z_min_v).max(1e-6).sqrt();
        let u_peak = (z_peak_v - z_min_v).max(0.0).sqrt();

        let mut cuts = vec![0.0, u_max];
        cuts.extend(
            [0.005, 0.02, 0.06, 0.15, 0.35, 0.7, 1.2, 2.0, 3.0]
                .into_iter()
                .filter(|&c| c < u_max),
        );
        if u_peak > 0.0 {
            cuts.extend(
                [
                    -2.0, -1.0, -0.4, -0.15, -0.04, 0.0, 0.04, 0.15, 0.4, 1.0, 2.0,
                ]
                .into_iter()
                .map(|off| u_peak + off)
                .filter(|&c| c > 0.0 && c < u_max),
            );
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (1.0 + b.abs()));

        let inv_2pi_x4 = 4.0 / std::f64::consts::TAU.sqrt();
        let (ln_pd, ln_pf, t_c) = (dd.ln(), df.ln(), T::from_f64(time));
        let integrand = |u: f64| -> Result<T, FxKikoError> {
            let u2 = u * u;
            let z = z_min + u2;
            let arg = z - alpha / z;
            let expo = arg * arg * (-0.5);
            if expo.val() < -720.0 {
                return Ok(T::zero());
            }
            let z2 = z * z;
            let f_el = (z_min * z_min) / z2;
            let f_rem = (z_min * 2.0 + u2) * u2 / z2;
            if f_rem.val() <= 0.0 {
                return Ok(T::zero());
            }
            let s2 = self.single_ko(
                b1,
                b2,
                t_c * f_rem,
                (ln_pd * f_rem).exp(),
                (ln_pf * f_rem).exp(),
                is_up_2,
            )?;
            let term = T::from_f64(inv_2pi_x4 * u) * expo.exp() * (ln_pd * f_el).exp() * s2;
            term.all_lanes_finite()
                .then_some(term)
                .ok_or(FxKikoError::Numerical)
        };

        let mut total = T::zero();
        for panel in cuts.windows(2) {
            let (half, mid) = (0.5 * (panel[1] - panel[0]), 0.5 * (panel[1] + panel[0]));
            let mut s = T::zero();
            for &(node, w) in &GL16_HALF {
                s += (integrand(mid - half * node)? + integrand(mid + half * node)?) * w;
            }
            total += s * half;
        }
        if total.all_lanes_finite() && total.val() >= -1e-14 {
            Ok(total.max_val(T::zero()))
        } else {
            Err(FxKikoError::Numerical)
        }
    }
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
            Ok(self)
        })
    }

    pub fn time_to_expiry(&self) -> Result<f64, FxKikoError> {
        if self.expiry_date < self.as_of {
            return Err(FxKikoError::InvalidTerms("expiry_date precedes as_of"));
        }
        let t = self
            .day_counter
            .year_fraction(self.as_of, self.expiry_date, None, None);
        if !t.is_finite() || t < 0.0 {
            return Err(FxKikoError::InvalidTerms("invalid time to expiry"));
        }
        Ok(t)
    }

    /// Prices the KIKO/KOKI barrier option inferring barrier directions from `barrier > spot`
    /// (assumes spot is on the unbreached side unless `already_knocked_*` is set; for seasoned
    /// options where spot may have crossed a barrier, use [`Self::price_with_barrier_directions`]).
    pub fn price(&self) -> Result<FxKikoValuation<T>, FxKikoError> {
        TapeScope::rollback_on_err(|| self.price_inner(None))
    }

    /// Prices the KIKO/KOKI barrier option with explicit barrier breach directions
    /// (`ki_is_up`: KI triggers for `spot >= knock_in_barrier`; `ko_is_up`: KO triggers for
    /// `spot >= knock_out_barrier`), so seasoned options whose spot has crossed KO immediately
    /// evaluate to knocked-out `0.0`.
    pub fn price_with_barrier_directions(
        &self,
        ki_is_up: bool,
        ko_is_up: bool,
    ) -> Result<FxKikoValuation<T>, FxKikoError> {
        TapeScope::rollback_on_err(|| self.price_inner(Some((ki_is_up, ko_is_up))))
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

        let is_call = self.side == FxOptionSide::Call;
        let kernel = KikoKernel {
            strike: self.strike,
            vol: self.volatility,
            is_call,
        };
        let fwd = self.spot * (self.foreign_df / self.domestic_df);
        let vanilla_u = self.domestic_df
            * black76_undiscounted(fwd, self.strike, self.volatility, T::from_f64(t), is_call);
        if !vanilla_u.all_lanes_finite() || vanilla_u.val() < 0.0 {
            return Err(Numerical);
        }

        let (ki, ko, s, dd, df) = (
            self.knock_in_barrier,
            self.knock_out_barrier,
            self.spot,
            self.domestic_df,
            self.foreign_df,
        );
        let (lower, upper) = if ki.val() < ko.val() {
            (ki, ko)
        } else {
            (ko, ki)
        };
        let (ki_up, ko_up) = match explicit_dirs {
            Some((k_i, k_o)) => (k_i, k_o),
            None => (ki.val() > s.val(), ko.val() > s.val()),
        };
        let (spot_hit_ki, spot_hit_ko) = match explicit_dirs {
            Some(_) => (
                (ki_up && s.val() >= ki.val()) || (!ki_up && s.val() <= ki.val()),
                (ko_up && s.val() >= ko.val()) || (!ko_up && s.val() <= ko.val()),
            ),
            None => (s.val() == ki.val(), s.val() == ko.val()),
        };
        let (hit_ki, hit_ko) = (
            self.already_knocked_in || spot_hit_ki,
            self.already_knocked_out || spot_hit_ko,
        );
        let opposite = s.val() > lower.val() && s.val() < upper.val();
        let (d_ki, d_ko) = ((ki.val() - s.val()).abs(), (ko.val() - s.val()).abs());
        let t_ad = T::from_f64(t);

        let sko = |b: T, is_up: bool, hit: bool| -> Result<T, FxKikoError> {
            if hit {
                Ok(T::zero())
            } else {
                kernel.single_ko(s, b, t_ad, dd, df, is_up)
            }
        };
        let single_ko_u = sko(ko, ko_up, hit_ko)?;
        let single_ki_ko_u = sko(ki, ki_up, hit_ki)?;
        let single_ki_u = (vanilla_u - single_ki_ko_u).max_val(T::zero());

        let dko_u = if hit_ki || hit_ko {
            T::zero()
        } else if opposite {
            FxDoubleBarrier {
                side: self.side,
                spot: s,
                strike: self.strike,
                lower,
                upper,
                time: t,
                domestic_df: dd,
                foreign_df: df,
                volatility: self.volatility,
                previously_touched: false,
            }
            .price()
            .map_err(|_| Numerical)?
            .knock_out
        } else if d_ki < d_ko {
            single_ki_ko_u
        } else {
            single_ko_u
        };
        let dki_u = (vanilla_u - dko_u).max_val(T::zero());

        let price_u = match self.trigger_style {
            FxKikoTriggerStyle::IndependentKiAndKo => match (hit_ko, hit_ki, opposite, d_ki < d_ko)
            {
                (true, _, _, _) => T::zero(),
                (false, true, _, _) => single_ko_u,
                (false, false, true, _) => (single_ko_u - dko_u).max_val(T::zero()),
                (false, false, false, true) => (single_ko_u - single_ki_ko_u).max_val(T::zero()),
                (false, false, false, false) => T::zero(),
            },
            FxKikoTriggerStyle::SequentialKiThenKo => {
                if hit_ki {
                    if hit_ko { T::zero() } else { single_ko_u }
                } else if t == 0.0 {
                    T::zero()
                } else if !hit_ko && !opposite && d_ki < d_ko {
                    (single_ko_u - single_ki_ko_u).max_val(T::zero())
                } else {
                    kernel.seq_first_then_survive(
                        s,
                        ki,
                        ko,
                        t,
                        dd,
                        df,
                        explicit_dirs.map(|(_, k)| k),
                    )?
                }
            }
            FxKikoTriggerStyle::SequentialKoThenKi => {
                if hit_ko {
                    if hit_ki { vanilla_u } else { single_ki_u }
                } else if t == 0.0 {
                    vanilla_u
                } else {
                    let dead = if !hit_ki && !opposite && d_ko < d_ki {
                        (single_ki_ko_u - single_ko_u).max_val(T::zero())
                    } else {
                        kernel.seq_first_then_survive(
                            s,
                            ko,
                            ki,
                            t,
                            dd,
                            df,
                            explicit_dirs.map(|(k, _)| k),
                        )?
                    };
                    (vanilla_u - dead).max_val(T::zero())
                }
            }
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
// Part 3: FX Volatility Time Weighting (`QuantExt::FxVolatilityTimeWeighting`)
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

/// Calendar-day, trading-center holiday, and macro/central-bank event variance time weighting
/// (`QuantExt::FxVolatilityTimeWeighting`).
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
            base * (active / self.total_center_weight)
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
        let mut acc = 0.0;
        let mut prev_t = 0.0;
        for k in 1..=self.day_span(date)? {
            let d = self.as_of.add_days(k);
            let cur_t = self.year_fraction(d)?;
            if cur_t > prev_t {
                acc += self.daily_weight(d) * (cur_t - prev_t);
                prev_t = cur_t;
            }
        }
        Self::finite_weight(acc)
    }

    /// Continuous piecewise-linear effective variance time `w(t)` for calendar year fraction `t >= 0`.
    pub fn effective_time_fraction(&self, t: f64) -> Result<f64, FxVolTimeWeightingError> {
        let ([w], _) = self.effective_fractions([t])?;
        Ok(w)
    }

    // Visit each civil day once, even when both pillars and the query fall in the same interval.
    fn effective_fractions<const N: usize>(
        &self,
        times: [f64; N],
    ) -> Result<([f64; N], f64), FxVolTimeWeightingError> {
        use FxVolTimeWeightingError::InvalidQuery;
        if times.iter().any(|t| !(0.0..=1000.0).contains(t)) {
            return Err(InvalidQuery("t out of [0, 1000]"));
        }
        let mut order: [usize; N] = std::array::from_fn(|i| i);
        order.sort_unstable_by(|&a, &b| times[a].total_cmp(&times[b]));
        let mut out = [0.0; N];
        let mut next = order.partition_point(|&i| times[i] == 0.0);
        if next == N {
            return Ok((out, 0.0));
        }

        let (mut prev_t, mut acc, mut initial_slope) = (0.0, 0.0, 0.0);
        for k in 1..=400_000 {
            let d = self.as_of.add_days(k);
            let cur_t = self.year_fraction(d)?;
            if cur_t <= prev_t {
                continue;
            }
            let weight = self.daily_weight(d);
            if prev_t == 0.0 {
                initial_slope = weight;
            }
            while times[order[next]] <= cur_t {
                let i = order[next];
                out[i] = Self::finite_weight(acc + (times[i] - prev_t) * weight)?;
                next += 1;
                if next == N {
                    return Ok((out, initial_slope));
                }
            }
            acc += weight * (cur_t - prev_t);
            prev_t = cur_t;
        }
        Err(InvalidQuery("t exceeds horizon"))
    }

    /// Interpolate FX Black volatility linearly in weighted total variance:
    /// `sigma(t)^2 * t = sigma_1^2 * t_1 + ((w(t) - w(t_1)) / (w(t_2) - w(t_1))) * (sigma_2^2 * t_2 - sigma_1^2 * t_1)`.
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
        let (v1, v2) = (sigma1 * sigma1 * t1, sigma2 * sigma2 * t2);
        if !v1.all_lanes_finite() || !v2.all_lanes_finite() {
            return Err(InvalidVolatility("non-finite total variance"));
        }
        let variance_tol = 8.0 * f64::EPSILON * v1.val().max(v2.val());
        if v1.val() - v2.val() > variance_tol {
            return Err(InvalidVolatility(
                "negative forward variance between pillars",
            ));
        }
        let ([w1, w2, wq], initial_slope) = self.effective_fractions([t1, t2, tq])?;
        let dw = w2 - w1;
        let sqrt_var = |v: T| {
            if v.val() <= 0.0 {
                T::zero()
            } else {
                (v / tq).sqrt()
            }
        };
        let out = if tq <= 1e-14 && (t1 == 0.0 || tq < t1) {
            let (sig, tr, wr) = if t1 > 0.0 {
                (sigma1, t1, w1)
            } else {
                (sigma2, t2, w2)
            };
            if wr > 0.0 {
                sig * (initial_slope * tr / wr).max(0.0).sqrt()
            } else {
                sig
            }
        } else if tq < t1 {
            if w1 > 0.0 {
                sigma1 * T::from_f64(((t1 / tq) * (wq / w1)).max(0.0).sqrt())
            } else {
                sigma1
            }
        } else if tq <= t2 {
            let alpha = if dw > 0.0 {
                ((wq - w1) / dw).clamp(0.0, 1.0)
            } else {
                ((tq - t1) / (t2 - t1)).clamp(0.0, 1.0)
            };
            if alpha == 0.0 {
                sigma1 * T::from_f64((t1 / tq).sqrt())
            } else if alpha == 1.0 {
                sigma2 * T::from_f64((t2 / tq).sqrt())
            } else if t1 == 0.0 {
                sigma2 * T::from_f64(((t2 / tq) * alpha).max(0.0).sqrt())
            } else {
                sqrt_var(v1 * (1.0 - alpha) + v2 * alpha)
            }
        } else if dw > 0.0 {
            if t1 == 0.0 {
                sigma2 * T::from_f64(((t2 / tq) * (wq / w2)).max(0.0).sqrt())
            } else {
                sqrt_var(v2 + (v2 - v1) * ((wq - w2) / dw))
            }
        } else if w2 > 0.0 {
            sigma2 * T::from_f64(((t2 / tq) * (wq / w2)).max(0.0).sqrt())
        } else {
            sigma2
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
