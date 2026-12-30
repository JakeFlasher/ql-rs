//! Dated Bond Total Return Swaps (`QuantExt::BondTRS`, `DiscountingBondTrsEngine`) and
//! Dated Bond Repurchase Agreements (`QuantExt::BondRepo`, `AccrualBondRepoEngine`,
//! `DiscountingBondRepoEngine` / OpenGamma `Strata` repo valuation) with `<T: Real>`
//! (`f64`, `Dual`, `Dual2`, `TapeVar`) automatic differentiation and `TapeScope` error rollback.

use crate::dated_bond_option::{DatedBondOptionError, DatedBondTerms, DatedFixedBondSpec};
use ql_ad::{Real, TapeScope};
use ql_curves::{Compounding, YieldTermStructure, discount_growth, log_discount_ratio};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency, Period, TimeError,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

/// Errors returned while constructing or pricing [`DatedBondTrs`] or [`DatedBondRepo`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DatedBondTrsRepoError {
    #[error("invalid TRS, repo, valuation, payment, or bond dates")]
    InvalidDates,
    #[error("invalid notional, price, haircut, rate, spread, recovery, or non-finite input")]
    InvalidInput,
    #[error("invalid credit survival or hazard-rate curve")]
    InvalidCreditCurve,
    #[error("invalid FX quote or cross-currency market setup")]
    InvalidFxMarket,
    #[error("missing required historical bond price fixing on {0}")]
    MissingBondFixing(Date),
    #[error("missing required historical FX fixing on {0}")]
    MissingFxFixing(Date),
    #[error("missing required historical funding or repo rate fixing on {0}")]
    MissingRateFixing(Date),
    #[error("missing required funding or OIS projection curve")]
    MissingProjectionCurve,
    #[error("implied repo rate inversion failed or target lies outside valid domain")]
    ImpliedRepoSolveFailed,
    #[error(transparent)]
    BondOption(#[from] DatedBondOptionError),
    #[error(transparent)]
    Time(#[from] TimeError),
}

use DatedBondTrsRepoError as E;
type Res<T> = Result<T, DatedBondTrsRepoError>;
type CurveRef<'a, T> = (&'a dyn YieldTermStructure<T>, &'a DayCounter);

macro_rules! field_getters {
    ($( $name:ident : $ty:ty ),* $(,)?) => {
        $(pub fn $name(&self) -> $ty { self.$name })*
    };
}

macro_rules! ref_getters {
    ($( $name:ident : &$ty:ty ),* $(,)?) => {
        $(pub fn $name(&self) -> &$ty { &self.$name })*
    };
}

#[inline]
fn pos_finite<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}

fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0. && !x.has_nonzero_derivative_lanes()
}

#[inline]
fn ensure(cond: bool, err: E) -> Res<()> {
    if cond { Ok(()) } else { Err(err) }
}

#[inline]
fn check_finite<T: Real>(vals: &[T]) -> Res<()> {
    ensure(vals.iter().all(|v| v.all_lanes_finite()), E::InvalidInput)
}

#[inline]
fn advance_bdays(cal: &BitsetCalendar, date: Date, days: u32) -> Res<Date> {
    if days == 0 {
        return Ok(date);
    }
    let lag = i32::try_from(days).map_err(|_| E::InvalidInput)?;
    Ok(cal.try_advance(
        date,
        Period::Days(lag),
        BusinessDayConvention::Following,
        false,
    )?)
}

#[inline]
fn curve_df<T: Real>(c: CurveRef<'_, T>, date: Date) -> Res<(f64, T)> {
    let as_of = c.0.reference_date();
    ensure(date >= as_of, E::InvalidDates)?;
    if date == as_of {
        return Ok((0.0, T::one()));
    }
    let t = c.1.year_fraction(as_of, date, None, None);
    ensure(t.is_finite() && t >= 0.0, E::InvalidDates)?;
    let df = if t == 0.0 {
        T::one()
    } else {
        c.0.discount_factor(t)
    };
    ensure(pos_finite(df), E::InvalidInput)?;
    Ok((t, df))
}

#[inline]
fn df_at<T: Real>(c: CurveRef<'_, T>, date: Date) -> Res<T> {
    Ok(curve_df(c, date)?.1)
}

fn forward_growth<T: Real>(c: CurveRef<'_, T>, start: Date, end: Date) -> Res<T> {
    let (a, pa) = curve_df(c, start)?;
    let (b, pb) = curve_df(c, end)?;
    Ok(discount_growth(c.0, a, pa, b, pb))
}

#[inline]
fn bond_accrued_per_100(bond: &DatedBondTerms, settle: Date) -> Res<f64> {
    ensure(settle <= bond.redemption_date(), E::InvalidDates)?;
    if settle == bond.redemption_date() {
        Ok(0.0)
    } else {
        Ok(bond.accrued_per_100(settle)?)
    }
}

fn validate_repo_compounding(cmp: Compounding) -> Res<()> {
    match cmp {
        Compounding::Simple | Compounding::Continuous => Ok(()),
        Compounding::Compounded(f) if !matches!(f, Frequency::Once | Frequency::NoFrequency) => {
            Ok(())
        }
        _ => Err(E::InvalidInput),
    }
}

/// Evaluate $(F(r, \alpha), F(r, \alpha) - 1)$ without catastrophic cancellation for small $\alpha$.
fn compound_growth_and_excess<T: Real>(rate: T, alpha: f64, cmp: Compounding) -> Res<(T, T)> {
    ensure(
        rate.all_lanes_finite() && alpha.is_finite() && alpha >= 0.0,
        E::InvalidInput,
    )?;
    if alpha == 0.0 {
        return Ok((T::one(), T::zero()));
    }
    let (fac, ex) = if cmp == Compounding::Simple {
        (rate.mul_add(T::from_f64(alpha), T::one()), rate * alpha)
    } else {
        let log = match cmp {
            Compounding::Continuous => rate * alpha,
            Compounding::Compounded(f) => {
                let m = f64::from(f.periods_per_year());
                ensure(m > 0. && rate.val() > -m, E::InvalidInput)?;
                let log_base = if rate.val() < -0.5 * m {
                    ((rate + m) / m).ln()
                } else {
                    (rate / m).ln_1p()
                };
                log_base * (m * alpha)
            }
            _ => return Err(E::InvalidInput),
        };
        (log.exp(), log.exp_m1())
    };
    ensure(ex.all_lanes_finite() && pos_finite(fac), E::InvalidInput)?;
    Ok((fac, ex))
}

/// Invert $F(r, \alpha) - 1 = \Delta$ ($1 + \Delta > 0$) analytically in `<T: Real>`.
fn invert_compound_excess<T: Real>(ex: T, alpha: f64, cmp: Compounding) -> Res<T> {
    let fac = T::one() + ex;
    ensure(
        ex.all_lanes_finite() && alpha.is_finite() && alpha > 0.0 && pos_finite(fac),
        E::ImpliedRepoSolveFailed,
    )?;
    let rate = match cmp {
        Compounding::Simple => ex / alpha,
        Compounding::Continuous => ex.ln_1p() / alpha,
        Compounding::Compounded(f) => {
            let m = f.periods_per_year() as f64;
            ensure(m > 0.0, E::ImpliedRepoSolveFailed)?;
            (ex.ln_1p() / (m * alpha)).exp_m1() * m
        }
        _ => return Err(E::ImpliedRepoSolveFailed),
    };
    ensure(rate.all_lanes_finite(), E::ImpliedRepoSolveFailed)?;
    Ok(rate)
}

struct RateCtx<'a, T: Real> {
    as_of: Date,
    proj: Option<CurveRef<'a, T>>,
    hist: &'a BTreeMap<Date, T>,
    forecast_today: bool,
}

impl<T: Real> RateCtx<'_, T> {
    fn historical(&self, fix: Date) -> bool {
        fix < self.as_of
            || (fix == self.as_of && !self.forecast_today && self.hist.contains_key(&fix))
    }

    fn ibor(&self, fix: Date, s: Date, e: Date, alpha: f64) -> Res<T> {
        if self.historical(fix) {
            let &r = self.hist.get(&fix).ok_or(E::MissingRateFixing(fix))?;
            ensure(r.all_lanes_finite(), E::InvalidInput)?;
            return Ok(r);
        }
        ensure(alpha.is_finite() && alpha > 0.0, E::InvalidDates)?;
        let p = self.proj.ok_or(E::MissingProjectionCurve)?;
        Ok(forward_growth(p, s, e)? / alpha)
    }

    fn overnight_excess(
        &self,
        start: Date,
        end: Date,
        cal: &BitsetCalendar,
        dc: &DayCounter,
    ) -> Res<T> {
        if start >= end {
            return if self.proj.is_none() && start == end {
                Ok(T::zero())
            } else {
                Err(E::InvalidDates)
            };
        }
        let preceding = BusinessDayConvention::Preceding;
        let last_reset = cal.try_adjust(end, preceding)?;
        let (mut log, mut d) = (T::zero(), start);
        let mut fix = cal.try_adjust(start, preceding)?;
        while d < end {
            // Only complete forecast periods telescope. Stubs accrue the
            // preceding business day's overnight rate for the days held.
            if d == fix && d < last_reset && !self.historical(fix) {
                let p = self.proj.ok_or(E::MissingProjectionCurve)?;
                let (a, pa) = curve_df(p, d)?;
                let (b, pb) = curve_df(p, last_reset)?;
                log += log_discount_ratio(p.0, a, pa, b, pb);
                d = last_reset;
                fix = last_reset;
                continue;
            }
            let next_fix = advance_bdays(cal, fix, 1)?;
            let r_d = self.ibor(
                fix,
                fix,
                next_fix,
                dc.year_fraction(fix, next_fix, None, None),
            )?;
            let d_next = next_fix.min(end);
            let delta = dc.year_fraction(d, d_next, None, None);
            ensure(
                d_next > d && delta.is_finite() && delta > 0.0,
                E::InvalidDates,
            )?;
            let step = r_d * delta;
            ensure(step.all_lanes_finite() && step.val() > -1., E::InvalidInput)?;
            log += step.ln_1p();
            d = d_next;
            fix = next_fix;
        }
        let excess = log.exp_m1();
        ensure(
            excess.all_lanes_finite() && excess.val() > -1.,
            E::InvalidInput,
        )?;
        Ok(excess)
    }
}

// ============================================================================
// Credit Survival Curve & Parameters
// ============================================================================

/// Optional credit survival term structure for a bond reference entity.
#[derive(Clone, Debug, PartialEq)]
pub enum BondCreditCurve<T: Real = f64> {
    /// Constant continuous hazard rate $\lambda \ge 0$: $S(0, t) = e^{-\lambda t}$.
    FlatHazardRate {
        reference_date: Date,
        hazard_rate: T,
        day_counter: DayCounter,
    },
    /// Piecewise-constant hazard rates $\lambda_i \ge 0$ on $(t_{i-1}, t_i]$ ($t_0 = 0$).
    PiecewiseHazardRate {
        reference_date: Date,
        times: Vec<f64>,
        hazard_rates: Vec<T>,
        day_counter: DayCounter,
    },
    /// Log-linearly interpolated survival probabilities $S(0, t_i) \in (0, 1]$ (non-increasing).
    SurvivalProbabilities {
        reference_date: Date,
        times: Vec<f64>,
        survival_probs: Vec<T>,
        day_counter: DayCounter,
    },
}

fn valid_pos_times(times: &[f64]) -> bool {
    !times.is_empty()
        && times.iter().all(|&t| t.is_finite() && t > 0.0)
        && times.windows(2).all(|w| w[1] > w[0])
}

impl<T: Real> BondCreditCurve<T> {
    pub(crate) fn meta(&self) -> (Date, &DayCounter) {
        match self {
            Self::FlatHazardRate {
                reference_date,
                day_counter,
                ..
            }
            | Self::PiecewiseHazardRate {
                reference_date,
                day_counter,
                ..
            }
            | Self::SurvivalProbabilities {
                reference_date,
                day_counter,
                ..
            } => (*reference_date, day_counter),
        }
    }

    pub fn reference_date(&self) -> Date {
        self.meta().0
    }

    pub fn validate(&self) -> Res<()> {
        let ok = match self {
            Self::FlatHazardRate { hazard_rate, .. } => {
                hazard_rate.all_lanes_finite() && hazard_rate.val() >= 0.0
            }
            Self::PiecewiseHazardRate {
                times,
                hazard_rates,
                ..
            } => {
                valid_pos_times(times)
                    && times.len() == hazard_rates.len()
                    && hazard_rates
                        .iter()
                        .all(|h| h.all_lanes_finite() && h.val() >= 0.0)
            }
            Self::SurvivalProbabilities {
                times,
                survival_probs,
                ..
            } => {
                valid_pos_times(times)
                    && times.len() == survival_probs.len()
                    && survival_probs
                        .iter()
                        .all(|&s| pos_finite(s) && s.val() <= 1.0)
                    && survival_probs.windows(2).all(|w| w[1].val() <= w[0].val())
            }
        };
        ensure(ok, E::InvalidCreditCurve)
    }

    /// Survival probability $S(0, \text{date})$ from `reference_date` to `date`.
    pub fn survival_probability(&self, date: Date) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let (ref_date, dc) = self.meta();
            ensure(date >= ref_date, E::InvalidDates)?;
            if date == ref_date {
                return Ok(T::one());
            }
            let t = dc.year_fraction(ref_date, date, None, None);
            self.survival_at_time(t)
        })
    }

    /// The caller validates the curve once before evaluating its time grid.
    pub(crate) fn survival_at_time(&self, t: f64) -> Res<T> {
        ensure(t.is_finite() && t >= 0.0, E::InvalidDates)?;
        if t == 0. {
            return Ok(T::one());
        }
        let sp = match self {
            Self::FlatHazardRate { hazard_rate, .. } => (-(*hazard_rate) * t).exp(),
            Self::PiecewiseHazardRate {
                times,
                hazard_rates,
                ..
            } => {
                let (mut cum, mut prev) = (T::zero(), 0.0);
                for (&ti, &hi) in times.iter().zip(hazard_rates) {
                    let dt = t.min(ti) - prev;
                    if dt > 0.0 {
                        cum += hi * dt;
                        prev = t.min(ti);
                    }
                }
                if t > prev {
                    cum += *hazard_rates.last().ok_or(E::InvalidCreditCurve)? * (t - prev);
                }
                (-cum).exp()
            }
            Self::SurvivalProbabilities {
                times: ts,
                survival_probs: sp_v,
                ..
            } => {
                let n = ts.len();
                let log_s = if t <= ts[0] {
                    sp_v[0].ln() * (t / ts[0])
                } else if t >= ts[n - 1] {
                    let slope = if n == 1 {
                        sp_v[0].ln() / ts[0]
                    } else {
                        (sp_v[n - 1].ln() - sp_v[n - 2].ln()) / (ts[n - 1] - ts[n - 2])
                    };
                    sp_v[n - 1].ln() + slope * (t - ts[n - 1])
                } else {
                    let i = ts.partition_point(|&x| x <= t).saturating_sub(1);
                    let (l, r) = (sp_v[i].ln(), sp_v[i + 1].ln());
                    l + (r - l) * ((t - ts[i]) / (ts[i + 1] - ts[i]))
                };
                log_s.exp()
            }
        };
        ensure(
            pos_finite(sp) && sp.val() <= 1.0 + 1e-12,
            E::InvalidCreditCurve,
        )?;
        Ok(sp)
    }
}

/// Credit survival, recovery, and security-spread parameters for the TRS reference bond.
#[derive(Clone, Debug, PartialEq)]
pub struct BondCreditParams<T: Real = f64> {
    pub credit_curve: Option<BondCreditCurve<T>>,
    pub recovery_rate: T,
    pub security_spread: T,
    pub treat_security_spread_as_credit_spread: bool,
    pub survival_weighted_funding_return_cashflows: bool,
}

impl<T: Real> BondCreditParams<T> {
    pub fn default_free() -> Self {
        Self {
            credit_curve: None,
            recovery_rate: T::zero(),
            security_spread: T::zero(),
            treat_security_spread_as_credit_spread: false,
            survival_weighted_funding_return_cashflows: false,
        }
    }

    pub fn validate(&self, as_of: Date) -> Res<()> {
        if let Some(cc) = &self.credit_curve {
            cc.validate()?;
            ensure(cc.reference_date() == as_of, E::InvalidDates)?;
        }
        let r = self.recovery_rate;
        ensure(
            r.all_lanes_finite()
                && r.val() >= 0.0
                && r.val() < 1.0
                && self.security_spread.all_lanes_finite(),
            E::InvalidInput,
        )?;
        ensure(
            !self.treat_security_spread_as_credit_spread || self.security_spread.val() >= 0.0,
            E::InvalidCreditCurve,
        )
    }

    fn has_credit_risk(&self) -> bool {
        self.credit_curve.is_some() || self.treat_security_spread_as_credit_spread
    }

    fn effective_survival(&self, date: Date, as_of: Date, dc: &DayCounter) -> Res<T> {
        let s_base = match &self.credit_curve {
            Some(cc) => cc.survival_probability(date)?,
            None => T::one(),
        };
        if !self.treat_security_spread_as_credit_spread || date == as_of {
            return Ok(s_base);
        }
        let t = dc.year_fraction(as_of, date, None, None);
        ensure(t.is_finite() && t >= 0.0, E::InvalidDates)?;
        let s = s_base * (-(self.security_spread / (T::one() - self.recovery_rate)) * t).exp();
        ensure(s.all_lanes_finite() && s.val() > 0.0, E::InvalidCreditCurve)?;
        Ok(s)
    }

    fn effective_bond_df(&self, c: CurveRef<'_, T>, date: Date) -> Res<T> {
        let (t, df) = curve_df(c, date)?;
        if self.treat_security_spread_as_credit_spread || t == 0.0 {
            return Ok(df);
        }
        let out = df * (-(self.security_spread) * t).exp();
        ensure(out.all_lanes_finite() && out.val() > 0.0, E::InvalidInput)?;
        Ok(out)
    }
}

impl<T: Real> Default for BondCreditParams<T> {
    fn default() -> Self {
        Self::default_free()
    }
}

// ============================================================================
// Part 1: DatedBondTrs & DiscountingBondTrsEngine
// ============================================================================

/// Clean vs dirty price quotation convention for [`DatedBondTrs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondTrsPriceConvention {
    Clean,
    Dirty,
}

/// Initial bond price quote per 100 face value for [`DatedBondTrs`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BondTrsPriceQuote<T: Real = f64> {
    Clean(T),
    Dirty(T),
}

impl<T: Real> BondTrsPriceQuote<T> {
    fn clean_dirty(self, ai: f64) -> (T, T) {
        match self {
            Self::Clean(p) => (p, p + ai),
            Self::Dirty(p) => (p - ai, p),
        }
    }
}

/// One accrual and payment period on the funding leg of [`DatedBondTrs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BondTrsFundingPeriod {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub fixing_date: Date,
}

/// Funding leg rate convention for [`DatedBondTrs`].
#[derive(Clone, Debug, PartialEq)]
pub enum BondTrsFundingRate<T: Real = f64> {
    Fixed {
        fixed_rate: T,
    },
    FloatingIbor,
    FloatingOis {
        calendar: Arc<BitsetCalendar>,
        overnight_dc: DayCounter,
    },
}

/// Funding notional convention for [`DatedBondTrs`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BondTrsFundingNotional<T: Real = f64> {
    Resetting,
    InitialMarketValue,
    Fixed(T),
}

/// Funding leg specification for [`DatedBondTrs`].
#[derive(Clone, Debug, PartialEq)]
pub struct BondTrsFundingLeg<T: Real = f64> {
    pub rate: BondTrsFundingRate<T>,
    pub funding_spread: T,
    pub gearing: T,
    pub day_counter: DayCounter,
    pub notional_mode: BondTrsFundingNotional<T>,
    pub periods: Vec<BondTrsFundingPeriod>,
}

impl<T: Real> BondTrsFundingLeg<T> {
    fn validate(&self) -> Res<()> {
        ensure(!self.periods.is_empty(), E::InvalidDates)?;
        ensure(
            self.funding_spread.all_lanes_finite() && self.gearing.all_lanes_finite(),
            E::InvalidInput,
        )?;
        if let BondTrsFundingRate::Fixed { fixed_rate } = &self.rate {
            ensure(fixed_rate.all_lanes_finite(), E::InvalidInput)?;
        }
        if let BondTrsFundingNotional::Fixed(n) = self.notional_mode {
            ensure(pos_finite(n), E::InvalidInput)?;
        }
        for p in &self.periods {
            let ibor_ok = !matches!(self.rate, BondTrsFundingRate::FloatingIbor)
                || p.fixing_date <= p.payment_date;
            let a = self
                .day_counter
                .year_fraction(p.accrual_start, p.accrual_end, None, None);
            ensure(
                p.accrual_start < p.accrual_end
                    && p.payment_date > p.accrual_start
                    && ibor_ok
                    && a.is_finite()
                    && a > 0.0,
                E::InvalidDates,
            )?;
        }
        ensure(
            self.periods
                .windows(2)
                .all(|w| w[0].accrual_end <= w[1].accrual_start),
            E::InvalidDates,
        )
    }

    pub fn try_new(
        rate: BondTrsFundingRate<T>,
        funding_spread: T,
        gearing: T,
        day_counter: DayCounter,
        notional_mode: BondTrsFundingNotional<T>,
        periods: Vec<BondTrsFundingPeriod>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let leg = Self {
                rate,
                funding_spread,
                gearing,
                day_counter,
                notional_mode,
                periods,
            };
            leg.validate()?;
            Ok(leg)
        })
    }

    pub fn from_valuation_schedule(
        valuation_dates: &[Date],
        payment_dates: &[Date],
        rate: BondTrsFundingRate<T>,
        funding_spread: T,
        gearing: T,
        day_counter: DayCounter,
        notional_mode: BondTrsFundingNotional<T>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure(
                valuation_dates.len() >= 2 && payment_dates.len() == valuation_dates.len() - 1,
                E::InvalidDates,
            )?;
            let periods = valuation_dates
                .windows(2)
                .zip(payment_dates.iter().copied())
                .map(|(w, payment_date)| BondTrsFundingPeriod {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    payment_date,
                    fixing_date: w[0],
                })
                .collect();
            Self::try_new(
                rate,
                funding_spread,
                gearing,
                day_counter,
                notional_mode,
                periods,
            )
        })
    }
}

/// Cross-currency FX market data converting 1 unit of bond currency into funding currency.
/// Forward FX follows CIP: $X(T) = X_0 \cdot P_{\text{bond\_ccy}}(0, T) / P_{\text{funding\_ccy}}(0, T)$.
pub struct BondTrsFxMarket<'a, T: Real = f64> {
    pub spot_fx: T,
    pub bond_ccy_discount_curve: &'a dyn YieldTermStructure<T>,
    pub bond_ccy_curve_dc: &'a DayCounter,
    pub historical_fx_fixings: &'a BTreeMap<Date, T>,
    pub fixing_calendar: Option<&'a BitsetCalendar>,
    pub initial_fx_override: Option<T>,
}

/// Market data bundle for [`DiscountingBondTrsEngine`].
pub struct BondTrsMarket<'a, T: Real = f64> {
    pub bond_discount_curve: &'a dyn YieldTermStructure<T>,
    pub bond_curve_dc: &'a DayCounter,
    pub bond_income_curve: Option<(&'a dyn YieldTermStructure<T>, &'a DayCounter)>,
    pub funding_discount_curve: &'a dyn YieldTermStructure<T>,
    pub funding_discount_dc: &'a DayCounter,
    pub funding_projection_curve: Option<(&'a dyn YieldTermStructure<T>, &'a DayCounter)>,
    pub credit: BondCreditParams<T>,
    pub fx: Option<BondTrsFxMarket<'a, T>>,
    pub historical_bond_prices: &'a BTreeMap<Date, T>,
    pub historical_funding_fixings: &'a BTreeMap<Date, T>,
}

/// Valuation report for [`DatedBondTrs`] under [`DiscountingBondTrsEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedBondTrsValuation<T: Real = f64> {
    pub total_return_leg_npv: T,
    pub price_return_npv: T,
    pub bond_cashflows_npv: T,
    pub funding_leg_npv: T,
    pub net_npv: T,
    pub funding_annuity: T,
    pub fair_funding_spread: Option<T>,
    /// Zero after redemption, even when the swap still owes a payment.
    pub spot_bond_dirty_price: T,
    /// Zero after redemption, even when the swap still owes a payment.
    pub spot_bond_clean_price: T,
}

/// Dated Bond Total Return Swap (`QuantExt::BondTRS`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedBondTrs<T: Real = f64> {
    bond: DatedBondTerms,
    bond_calendar: Arc<BitsetCalendar>,
    bond_settlement_days: u32,
    bond_notional: T,
    initial_price: Option<BondTrsPriceQuote<T>>,
    price_convention: BondTrsPriceConvention,
    valuation_dates: Vec<Date>,
    payment_dates: Vec<Date>,
    pay_total_return_leg: bool,
    pay_bond_cashflows_immediately: bool,
    bond_cashflow_payment_lag_days: u32,
    funding_leg: BondTrsFundingLeg<T>,
}

impl<T: Real> DatedBondTrs<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        bond: DatedBondTerms,
        bond_calendar: Arc<BitsetCalendar>,
        bond_notional: T,
        initial_price: Option<BondTrsPriceQuote<T>>,
        price_convention: BondTrsPriceConvention,
        valuation_dates: Vec<Date>,
        payment_dates: Vec<Date>,
        pay_total_return_leg: bool,
        pay_bond_cashflows_immediately: bool,
        funding_leg: BondTrsFundingLeg<T>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure(pos_finite(bond_notional), E::InvalidInput)?;
            let last_val = *valuation_dates.last().ok_or(E::InvalidDates)?;
            ensure(
                valuation_dates.len() >= 2
                    && payment_dates.len() == valuation_dates.len() - 1
                    && valuation_dates.windows(2).all(|w| w[0] < w[1])
                    && payment_dates
                        .iter()
                        .enumerate()
                        .all(|(k, &p)| p >= valuation_dates[k + 1])
                    && valuation_dates[0] < bond.redemption_date()
                    && last_val <= bond.redemption_date(),
                E::InvalidDates,
            )?;
            if let Some(q) = initial_price {
                ensure(
                    pos_finite(
                        q.clean_dirty(bond_accrued_per_100(&bond, valuation_dates[0])?)
                            .1,
                    ),
                    E::InvalidInput,
                )?;
            }
            funding_leg.validate()?;
            Ok(Self {
                bond,
                bond_calendar,
                bond_settlement_days: 0,
                bond_notional,
                initial_price,
                price_convention,
                valuation_dates,
                payment_dates,
                pay_total_return_leg,
                pay_bond_cashflows_immediately,
                bond_cashflow_payment_lag_days: 0,
                funding_leg,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_from_spec(
        spec: &DatedFixedBondSpec,
        bond_notional: T,
        initial_price: Option<BondTrsPriceQuote<T>>,
        price_convention: BondTrsPriceConvention,
        valuation_dates: Vec<Date>,
        payment_dates: Vec<Date>,
        pay_total_return_leg: bool,
        pay_bond_cashflows_immediately: bool,
        funding_leg: BondTrsFundingLeg<T>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            Self::try_new(
                DatedBondTerms::try_from_spec(spec)?,
                spec.calendar.clone(),
                bond_notional,
                initial_price,
                price_convention,
                valuation_dates,
                payment_dates,
                pay_total_return_leg,
                pay_bond_cashflows_immediately,
                funding_leg,
            )
        })
    }

    pub fn with_bond_settlement_days(mut self, days: u32) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let s0 = advance_bdays(&self.bond_calendar, self.valuation_dates[0], days)?;
            let last = *self.valuation_dates.last().ok_or(E::InvalidDates)?;
            let sn = advance_bdays(&self.bond_calendar, last, days)?;
            ensure(
                s0 < self.bond.redemption_date() && sn <= self.bond.redemption_date(),
                E::InvalidDates,
            )?;
            if let Some(q) = self.initial_price {
                ensure(
                    pos_finite(q.clean_dirty(bond_accrued_per_100(&self.bond, s0)?).1),
                    E::InvalidInput,
                )?;
            }
            self.bond_settlement_days = days;
            Ok(self)
        })
    }

    pub fn with_bond_cashflow_payment_lag_days(mut self, days: u32) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let _ = i32::try_from(days).map_err(|_| E::InvalidInput)?;
            self.bond_cashflow_payment_lag_days = days;
            Ok(self)
        })
    }

    pub fn with_funding_spread(mut self, funding_spread: T) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure(funding_spread.all_lanes_finite(), E::InvalidInput)?;
            self.funding_leg.funding_spread = funding_spread;
            Ok(self)
        })
    }

    ref_getters!(
        bond: &DatedBondTerms,
        valuation_dates: &[Date],
        payment_dates: &[Date],
        funding_leg: &BondTrsFundingLeg<T>,
    );
    field_getters!(
        bond_notional: T,
        initial_price: Option<BondTrsPriceQuote<T>>,
        price_convention: BondTrsPriceConvention,
        pay_total_return_leg: bool,
        pay_bond_cashflows_immediately: bool,
    );

    pub fn price(&self, market: &BondTrsMarket<'_, T>) -> Res<DatedBondTrsValuation<T>> {
        DiscountingBondTrsEngine::default().price(self, market)
    }

    fn settle_date(&self, val_date: Date) -> Res<Date> {
        advance_bdays(&self.bond_calendar, val_date, self.bond_settlement_days)
    }
}

struct TrsCtx<'a, T: Real> {
    trs: &'a DatedBondTrs<T>,
    m: &'a BondTrsMarket<'a, T>,
    as_of: Date,
    forecast_today: bool,
}

impl<T: Real> TrsCtx<'_, T> {
    fn disc_df(&self, date: Date) -> Res<T> {
        df_at(
            (self.m.funding_discount_curve, self.m.funding_discount_dc),
            date,
        )
    }

    fn leg_surv(&self, date: Date) -> Res<T> {
        if self.m.credit.survival_weighted_funding_return_cashflows {
            self.m
                .credit
                .effective_survival(date, self.as_of, self.m.bond_curve_dc)
        } else {
            Ok(T::one())
        }
    }

    fn fx(&self, date: Date, is_v0: bool) -> Res<T> {
        let Some(fx) = &self.m.fx else {
            return Ok(T::one());
        };
        if is_v0 && let Some(init_fx) = fx.initial_fx_override {
            return Ok(init_fx);
        }
        let fix = match fx.fixing_calendar {
            Some(cal) => cal.try_adjust(date, BusinessDayConvention::Preceding)?,
            None => date,
        };
        if fix < self.as_of
            || (fix == self.as_of
                && !self.forecast_today
                && fx.historical_fx_fixings.contains_key(&fix))
        {
            let &r = fx
                .historical_fx_fixings
                .get(&fix)
                .ok_or(E::MissingFxFixing(fix))?;
            ensure(pos_finite(r), E::InvalidFxMarket)?;
            return Ok(r);
        }
        let df_b = df_at((fx.bond_ccy_discount_curve, fx.bond_ccy_curve_dc), fix)?;
        let fwd = fx.spot_fx * (df_b / self.disc_df(fix)?);
        ensure(pos_finite(fwd), E::InvalidFxMarket)?;
        Ok(fwd)
    }

    fn bond_prices(&self, val_date: Date, settle: Date, is_v0: bool) -> Res<(T, T)> {
        let ai = bond_accrued_per_100(&self.trs.bond, settle)?;
        if is_v0 && let Some(q) = self.trs.initial_price {
            let (clean, dirty) = q.clean_dirty(ai);
            let quoted = match self.trs.price_convention {
                BondTrsPriceConvention::Dirty => dirty,
                BondTrsPriceConvention::Clean => clean,
            };
            return Ok((quoted, dirty));
        }
        let hist = self.m.historical_bond_prices;
        // After the principal pass-through a default-free bond has no residual cash.
        if settle == self.trs.bond.redemption_date()
            && !self.m.credit.has_credit_risk()
            && !hist.contains_key(&val_date)
        {
            return Ok((T::zero(), T::zero()));
        }
        if val_date < self.as_of
            || (val_date == self.as_of && !self.forecast_today && hist.contains_key(&val_date))
        {
            let &h = hist.get(&val_date).ok_or(E::MissingBondFixing(val_date))?;
            ensure(h.all_lanes_finite(), E::InvalidInput)?;
            let dirty = match self.trs.price_convention {
                BondTrsPriceConvention::Dirty => h,
                BondTrsPriceConvention::Clean => h + ai,
            };
            ensure(dirty.val() >= 0.0, E::InvalidInput)?;
            return Ok((h, dirty));
        }
        let dirty = trs_unconditional_bond_dirty_price(&self.trs.bond, val_date, settle, self.m)?;
        let quoted = match self.trs.price_convention {
            BondTrsPriceConvention::Dirty => dirty,
            BondTrsPriceConvention::Clean => dirty - ai,
        };
        Ok((quoted, dirty))
    }
}

/// QuantExt-style discounting pricing engine for [`DatedBondTrs`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiscountingBondTrsEngine {
    pub forecast_todays_fixings: bool,
}

impl DiscountingBondTrsEngine {
    pub fn new(forecast_todays_fixings: bool) -> Self {
        Self {
            forecast_todays_fixings,
        }
    }

    pub fn price<T: Real>(
        &self,
        trs: &DatedBondTrs<T>,
        m: &BondTrsMarket<'_, T>,
    ) -> Res<DatedBondTrsValuation<T>> {
        TapeScope::rollback_on_err(|| self.price_inner(trs, m))
    }

    fn price_inner<T: Real>(
        &self,
        trs: &DatedBondTrs<T>,
        m: &BondTrsMarket<'_, T>,
    ) -> Res<DatedBondTrsValuation<T>> {
        let as_of = m.funding_discount_curve.reference_date();
        ensure(
            m.bond_discount_curve.reference_date() == as_of
                && m.bond_income_curve
                    .is_none_or(|(c, _)| c.reference_date() == as_of)
                && m.funding_projection_curve
                    .is_none_or(|(c, _)| c.reference_date() == as_of),
            E::InvalidDates,
        )?;
        m.credit.validate(as_of)?;
        if let Some(fx) = &m.fx {
            ensure(
                fx.bond_ccy_discount_curve.reference_date() == as_of
                    && fx.spot_fx.all_lanes_finite()
                    && fx.spot_fx.val() > 0.0
                    && fx
                        .initial_fx_override
                        .is_none_or(|x| x.all_lanes_finite() && x.val() > 0.0),
                E::InvalidFxMarket,
            )?;
        }

        let ctx = TrsCtx {
            trs,
            m,
            as_of,
            forecast_today: self.forecast_todays_fixings,
        };
        let (spot_dirty, spot_clean) = if as_of > trs.bond.redemption_date() {
            (T::zero(), T::zero())
        } else {
            let dirty = trs_unconditional_bond_dirty_price(&trs.bond, as_of, as_of, m)?;
            (dirty, dirty - bond_accrued_per_100(&trs.bond, as_of)?)
        };

        let v0 = trs.valuation_dates[0];
        let settles: Vec<Date> = trs
            .valuation_dates
            .iter()
            .map(|&v| trs.settle_date(v))
            .collect::<Res<_>>()?;
        let last_settle = *settles.last().ok_or(E::InvalidDates)?;
        ensure(
            settles[0] < trs.bond.redemption_date() && last_settle <= trs.bond.redemption_date(),
            E::InvalidDates,
        )?;

        let units = trs.bond_notional * 0.01;
        let mult = if trs.pay_total_return_leg { -1.0 } else { 1.0 };

        // 1. Price-return sub-leg (QuantExt leg #0)
        let mut has_payment = false;
        let mut price_ret_pv = T::zero();
        for k in 0..trs.payment_dates.len() {
            let pay = trs.payment_dates[k];
            if pay <= as_of {
                continue;
            }
            has_payment = true;
            let (bs, _) = ctx.bond_prices(trs.valuation_dates[k], settles[k], k == 0)?;
            let (be, _) = ctx.bond_prices(trs.valuation_dates[k + 1], settles[k + 1], false)?;
            let fxs = ctx.fx(trs.valuation_dates[k], k == 0)?;
            let fxe = if passive_zero(be) {
                T::one()
            } else {
                ctx.fx(trs.valuation_dates[k + 1], false)?
            };
            price_ret_pv +=
                units * (be * fxe - bs * fxs) * ctx.disc_df(pay)? * ctx.leg_surv(pay)?;
        }

        // 2. Bond cashflows pass-through sub-leg (QuantExt leg #1)
        let last_val = *trs.valuation_dates.last().ok_or(E::InvalidDates)?;
        let mut bond_cfs_pv = T::zero();
        for (detach, cf_date, amt) in trs.bond.cashflows_in_window(settles[0], last_settle) {
            let imm_pay = || {
                advance_bdays(
                    &trs.bond_calendar,
                    cf_date,
                    trs.bond_cashflow_payment_lag_days,
                )
            };
            let (cf_pay, cf_fx) = if trs.pay_bond_cashflows_immediately
                || (cf_date > last_val && cf_date <= last_settle)
            {
                (imm_pay()?, cf_date)
            } else {
                let idx = settles
                    .windows(2)
                    .position(|w| detach > w[0] && detach <= w[1])
                    .ok_or(E::InvalidDates)?;
                match (idx..trs.payment_dates.len()).find(|&j| trs.payment_dates[j] >= cf_date) {
                    Some(j) => (trs.payment_dates[j], trs.valuation_dates[j + 1]),
                    None => (imm_pay()?, cf_date),
                }
            };
            if cf_pay <= as_of {
                continue;
            }
            has_payment = true;
            let surv_cf = m
                .credit
                .effective_survival(cf_pay, as_of, m.bond_curve_dc)?;
            bond_cfs_pv += units * amt * ctx.fx(cf_fx, false)? * ctx.disc_df(cf_pay)? * surv_cf;
        }

        // 3. Funding leg (QuantExt leg #2)
        let fl = &trs.funding_leg;
        let proj = m
            .funding_projection_curve
            .unwrap_or((m.funding_discount_curve, m.funding_discount_dc));
        let rctx = RateCtx {
            as_of,
            proj: Some(proj),
            hist: m.historical_funding_fixings,
            forecast_today: self.forecast_todays_fixings,
        };
        let init_notional = match fl.notional_mode {
            BondTrsFundingNotional::InitialMarketValue
                if fl.periods.iter().any(|p| p.payment_date > as_of) =>
            {
                Some(units * ctx.bond_prices(v0, settles[0], true)?.1 * ctx.fx(v0, true)?)
            }
            _ => None,
        };
        let (mut fund_base_pv, mut fund_annuity) = (T::zero(), T::zero());
        for p in &fl.periods {
            if p.payment_date <= as_of {
                continue;
            }
            has_payment = true;
            let alpha = fl
                .day_counter
                .year_fraction(p.accrual_start, p.accrual_end, None, None);
            ensure(alpha.is_finite() && alpha > 0.0, E::InvalidDates)?;
            let notional = match fl.notional_mode {
                BondTrsFundingNotional::Fixed(n) => n,
                BondTrsFundingNotional::InitialMarketValue => {
                    init_notional.ok_or(E::InvalidInput)?
                }
                BondTrsFundingNotional::Resetting => {
                    let is_v0 = p.accrual_start == v0;
                    let sd = trs.settle_date(p.accrual_start)?;
                    units
                        * ctx.bond_prices(p.accrual_start, sd, is_v0)?.1
                        * ctx.fx(p.accrual_start, is_v0)?
                }
            };
            ensure(pos_finite(notional), E::InvalidInput)?;
            let idx_rate = match &fl.rate {
                _ if passive_zero(fl.gearing) => T::zero(),
                BondTrsFundingRate::Fixed { fixed_rate } => *fixed_rate,
                BondTrsFundingRate::FloatingIbor => {
                    rctx.ibor(p.fixing_date, p.accrual_start, p.accrual_end, alpha)?
                }
                BondTrsFundingRate::FloatingOis {
                    calendar,
                    overnight_dc,
                } => {
                    rctx.overnight_excess(p.accrual_start, p.accrual_end, calendar, overnight_dc)?
                        / alpha
                }
            };
            let pv01 =
                notional * alpha * ctx.disc_df(p.payment_date)? * ctx.leg_surv(p.payment_date)?;
            fund_annuity += pv01;
            fund_base_pv += pv01 * (fl.gearing * idx_rate);
        }

        ensure(
            has_payment || as_of <= trs.bond.redemption_date(),
            E::InvalidDates,
        )?;
        let fund_pv = fund_base_pv + fund_annuity * fl.funding_spread;
        let tr_pv = price_ret_pv + bond_cfs_pv;
        let fair_funding_spread = if fund_annuity.val() > 0.0 {
            let s = (tr_pv - fund_base_pv) / fund_annuity;
            ensure(s.all_lanes_finite(), E::InvalidInput)?;
            Some(s)
        } else {
            None
        };
        check_finite(&[
            tr_pv * mult,
            price_ret_pv * mult,
            bond_cfs_pv * mult,
            fund_pv * (-mult),
            (tr_pv - fund_pv) * mult,
            fund_annuity,
            spot_dirty,
            spot_clean,
        ])?;
        Ok(DatedBondTrsValuation {
            total_return_leg_npv: tr_pv * mult,
            price_return_npv: price_ret_pv * mult,
            bond_cashflows_npv: bond_cfs_pv * mult,
            funding_leg_npv: fund_pv * (-mult),
            net_npv: (tr_pv - fund_pv) * mult,
            funding_annuity: fund_annuity,
            fair_funding_spread,
            spot_bond_dirty_price: spot_dirty,
            spot_bond_clean_price: spot_clean,
        })
    }
}

fn collect_recovery_intervals(
    bond: &DatedBondTerms,
    win_start: Date,
    win_end: Date,
) -> Vec<(Date, Date)> {
    let mut out = Vec::new();
    if win_start >= win_end {
        return out;
    }
    if bond.coupons().is_empty() {
        let mut a = win_start;
        while a < win_end {
            let b = Date::from_days(a.days() + 30).min(win_end);
            out.push((a, b));
            a = b;
        }
        return out;
    }
    let mut cursor = win_start;
    for c in bond.coupons() {
        if c.accrual_end <= cursor {
            continue;
        }
        if c.accrual_start >= win_end {
            break;
        }
        if c.accrual_start > cursor {
            out.push((cursor, c.accrual_start.min(win_end)));
        }
        let (a, b) = (cursor.max(c.accrual_start), win_end.min(c.accrual_end));
        if a < b {
            out.push((a, b));
            cursor = b;
        }
    }
    if cursor < win_end {
        out.push((cursor, win_end));
    }
    out
}

/// Unconditional-on-survival forward dirty bond price per 100 face at `(npv_date, settle_date)`.
fn trs_unconditional_bond_dirty_price<T: Real>(
    bond: &DatedBondTerms,
    npv_date: Date,
    settle: Date,
    m: &BondTrsMarket<'_, T>,
) -> Res<T> {
    let bc: CurveRef<'_, T> = (m.bond_discount_curve, m.bond_curve_dc);
    let credit = &m.credit;
    let as_of = bc.0.reference_date();
    ensure(
        npv_date >= as_of && settle >= npv_date && settle <= bond.redemption_date(),
        E::InvalidDates,
    )?;

    let inc_df = |d: Date| -> Res<T> {
        match m.bond_income_curve {
            Some(c) => df_at(c, d),
            None => credit.effective_bond_df(bc, d),
        }
    };
    let s_npv = credit.effective_survival(npv_date, as_of, bc.1)?;
    let s_set = credit.effective_survival(settle, as_of, bc.1)?;
    let denom = inc_df(settle)? * (s_set / s_npv);
    ensure(
        denom.all_lanes_finite() && denom.val() > 0.0,
        E::InvalidInput,
    )?;

    let mut pv_post = T::zero();
    for (_, cf_date, amt) in bond.cashflows_in_window(settle, bond.redemption_date()) {
        pv_post += credit.effective_bond_df(bc, cf_date)?
            * credit.effective_survival(cf_date, as_of, bc.1)?
            * amt;
    }

    let dirty = if credit.has_credit_risk()
        && (credit.recovery_rate.val() > 0.0 || credit.recovery_rate.has_nonzero_derivative_lanes())
    {
        let rec_pv = |a: Date, b: Date| -> Res<T> {
            let mut acc = T::zero();
            for (u, v) in collect_recovery_intervals(bond, a, b) {
                let mid = Date::from_days(u.days() + (v.days() - u.days()) / 2);
                let dp = credit.effective_survival(u, as_of, bc.1)?
                    - credit.effective_survival(v, as_of, bc.1)?;
                acc += credit.recovery_rate
                    * bond.redemption_per_100()
                    * dp
                    * credit.effective_bond_df(bc, mid)?;
            }
            Ok(acc)
        };
        if m.bond_income_curve.is_none() && settle == npv_date {
            (pv_post + rec_pv(as_of, bond.redemption_date())?) / denom
        } else {
            let rec_post = rec_pv(npv_date, bond.redemption_date())?;
            let rec_pre = rec_pv(as_of, npv_date.min(bond.redemption_date()))?;
            let df_b_npv = credit.effective_bond_df(bc, npv_date)?;
            (pv_post + rec_post) / denom + (rec_pre / df_b_npv) * (inc_df(npv_date)? / denom)
        }
    } else {
        pv_post / denom
    };
    ensure(dirty.all_lanes_finite(), E::InvalidInput)?;
    Ok(dirty)
}

// ============================================================================
// Part 2: DatedBondRepo, AccrualBondRepoEngine & DiscountingBondRepoEngine
// ============================================================================

/// Floating benchmark type for a floating-rate [`DatedBondRepo`].
#[derive(Clone, Debug, PartialEq)]
pub enum BondRepoFloatingIndex {
    Ibor {
        fixing_date: Date,
    },
    Overnight {
        calendar: Arc<BitsetCalendar>,
        overnight_dc: DayCounter,
    },
}

/// Contractual cash-leg repo rate specification for [`DatedBondRepo`].
#[derive(Clone, Debug, PartialEq)]
pub enum BondRepoRate<T: Real = f64> {
    Fixed(T),
    Floating {
        index: BondRepoFloatingIndex,
        spread: T,
        gearing: T,
    },
}

fn validate_repo_rate<T: Real>(rate: &BondRepoRate<T>, end_date: Date) -> Res<()> {
    match rate {
        BondRepoRate::Fixed(r) => ensure(r.all_lanes_finite(), E::InvalidInput),
        BondRepoRate::Floating {
            index,
            spread,
            gearing,
        } => {
            ensure(
                spread.all_lanes_finite() && gearing.all_lanes_finite(),
                E::InvalidInput,
            )?;
            if let BondRepoFloatingIndex::Ibor { fixing_date } = index {
                ensure(*fixing_date <= end_date, E::InvalidDates)?;
            }
            Ok(())
        }
    }
}

/// Determination of the initial purchase cash $C_0$ exchanged at `start_date`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RepoPurchaseCash<T: Real = f64> {
    Explicit(T),
    /// Derived as `security_multiplier * dirty_price(start_date) * (1 - haircut)` ($h \in [0, 1)$).
    FromCollateralAndHaircut {
        haircut: T,
        historical_start_dirty_price: Option<T>,
    },
}

/// Market data bundle for [`AccrualBondRepoEngine`] and [`DiscountingBondRepoEngine`].
pub struct BondRepoMarket<'a, T: Real = f64> {
    pub bond_discount_curve: &'a dyn YieldTermStructure<T>,
    pub bond_curve_dc: &'a DayCounter,
    pub repo_discount_curve: &'a dyn YieldTermStructure<T>,
    pub repo_curve_dc: &'a DayCounter,
    pub ois_discount_curve: Option<(&'a dyn YieldTermStructure<T>, &'a DayCounter)>,
    pub floating_projection_curve: Option<(&'a dyn YieldTermStructure<T>, &'a DayCounter)>,
    pub historical_rate_fixings: &'a BTreeMap<Date, T>,
}

/// Valuation report for [`DatedBondRepo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedBondRepoValuation<T: Real = f64> {
    pub cash_leg_npv: T,
    pub cash_leg_nominal: T,
    pub cash_leg_accrual: T,
    pub security_leg_npv: T,
    pub manufactured_coupons_pv: T,
    pub net_npv: T,
    pub purchase_cash: T,
    pub effective_repo_rate: T,
    /// Zero after delivery when only a manufactured coupon remains.
    pub forward_bond_clean_price: T,
    /// Zero after delivery when only a manufactured coupon remains.
    pub forward_bond_dirty_price: T,
    pub end_date_accrued_per_100: f64,
    pub implied_repo_rate: Option<T>,
    /// Implied repo rate minus OIS benchmark rate ($r_{\text{implied}} - r_{\text{OIS}}$).
    pub specialness_spread_over_ois: Option<T>,
}

/// Dated Bond Repurchase Agreement (`QuantExt::BondRepo` / OpenGamma `Strata` repo).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedBondRepo<T: Real = f64> {
    bond: DatedBondTerms,
    start_date: Date,
    end_date: Date,
    security_multiplier: T,
    purchase_cash: RepoPurchaseCash<T>,
    repo_rate: BondRepoRate<T>,
    repo_day_counter: DayCounter,
    compounding: Compounding,
    cash_leg_pays: bool,
    pass_through_coupons: bool,
}

impl<T: Real> DatedBondRepo<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        bond: DatedBondTerms,
        start_date: Date,
        end_date: Date,
        security_multiplier: T,
        purchase_cash: RepoPurchaseCash<T>,
        repo_rate: BondRepoRate<T>,
        repo_day_counter: DayCounter,
        cash_leg_pays: bool,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let alpha = repo_day_counter.year_fraction(start_date, end_date, None, None);
            ensure(
                start_date < end_date
                    && start_date < bond.redemption_date()
                    && end_date <= bond.redemption_date()
                    && alpha.is_finite()
                    && alpha > 0.0,
                E::InvalidDates,
            )?;
            ensure(pos_finite(security_multiplier), E::InvalidInput)?;
            match purchase_cash {
                RepoPurchaseCash::Explicit(c) => ensure(pos_finite(c), E::InvalidInput)?,
                RepoPurchaseCash::FromCollateralAndHaircut {
                    haircut,
                    historical_start_dirty_price,
                } => {
                    ensure(
                        haircut.all_lanes_finite()
                            && haircut.val() >= 0.0
                            && haircut.val() < 1.0
                            && historical_start_dirty_price.is_none_or(pos_finite),
                        E::InvalidInput,
                    )?;
                }
            }
            validate_repo_rate(&repo_rate, end_date)?;
            Ok(Self {
                bond,
                start_date,
                end_date,
                security_multiplier,
                purchase_cash,
                repo_rate,
                repo_day_counter,
                compounding: Compounding::Simple,
                cash_leg_pays,
                pass_through_coupons: true,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_from_spec(
        spec: &DatedFixedBondSpec,
        start_date: Date,
        end_date: Date,
        security_multiplier: T,
        purchase_cash: RepoPurchaseCash<T>,
        repo_rate: BondRepoRate<T>,
        repo_day_counter: DayCounter,
        cash_leg_pays: bool,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            Self::try_new(
                DatedBondTerms::try_from_spec(spec)?,
                start_date,
                end_date,
                security_multiplier,
                purchase_cash,
                repo_rate,
                repo_day_counter,
                cash_leg_pays,
            )
        })
    }

    pub fn with_compounding(mut self, compounding: Compounding) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            validate_repo_compounding(compounding)?;
            self.compounding = compounding;
            Ok(self)
        })
    }

    pub fn with_pass_through_coupons(mut self, pass_through_coupons: bool) -> Self {
        self.pass_through_coupons = pass_through_coupons;
        self
    }

    pub fn with_repo_rate(mut self, repo_rate: BondRepoRate<T>) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            validate_repo_rate(&repo_rate, self.end_date)?;
            self.repo_rate = repo_rate;
            Ok(self)
        })
    }

    ref_getters!(
        bond: &DatedBondTerms,
        repo_rate: &BondRepoRate<T>,
        repo_day_counter: &DayCounter,
    );
    field_getters!(
        start_date: Date,
        end_date: Date,
        security_multiplier: T,
        compounding: Compounding,
        cash_leg_pays: bool,
        pass_through_coupons: bool,
    );
    pub fn purchase_cash_spec(&self) -> RepoPurchaseCash<T> {
        self.purchase_cash
    }

    pub fn price_accrual(&self, m: &BondRepoMarket<'_, T>) -> Res<DatedBondRepoValuation<T>> {
        AccrualBondRepoEngine::default().price(self, m)
    }
    pub fn price_discounting(&self, m: &BondRepoMarket<'_, T>) -> Res<DatedBondRepoValuation<T>> {
        DiscountingBondRepoEngine::default().price(self, m)
    }
}

macro_rules! define_repo_engine {
    ($(#[$meta:meta])* $name:ident, $is_accrual:expr) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name {
            pub include_security_leg: bool,
            pub forecast_todays_fixings: bool,
        }
        impl Default for $name {
            fn default() -> Self {
                Self::new(true)
            }
        }
        impl $name {
            pub fn new(include_security_leg: bool) -> Self {
                Self { include_security_leg, forecast_todays_fixings: false }
            }
            pub fn price<T: Real>(
                &self,
                repo: &DatedBondRepo<T>,
                m: &BondRepoMarket<'_, T>,
            ) -> Res<DatedBondRepoValuation<T>> {
                TapeScope::rollback_on_err(|| {
                    price_bond_repo_core(repo, m, $is_accrual, self.include_security_leg, self.forecast_todays_fixings)
                })
            }
        }
    };
}

define_repo_engine!(
    /// QuantExt-style accrual repo pricing engine (`QuantExt::AccrualBondRepoEngine`).
    AccrualBondRepoEngine,
    true
);
define_repo_engine!(
    /// QuantExt / OpenGamma `Strata` discounting repo pricing engine (`QuantExt::DiscountingBondRepoEngine`).
    DiscountingBondRepoEngine,
    false
);

struct RepoCollateral<T> {
    start_dirty: T,
    end_dirty: T,
    manufactured: T,
    security_pv: T,
}

// One ownership pass. A retained coupon contributes the issuer/repo
// discount difference to delivery and its full repo PV to income.
fn repo_collateral<T: Real>(
    repo: &DatedBondRepo<T>,
    m: &BondRepoMarket<'_, T>,
    df_start: T,
    df_end: T,
) -> Res<RepoCollateral<T>> {
    let bc: CurveRef<'_, T> = (m.bond_discount_curve, m.bond_curve_dc);
    let rc: CurveRef<'_, T> = (m.repo_discount_curve, m.repo_curve_dc);
    let as_of = rc.0.reference_date();
    let (start, end) = (repo.start_date, repo.end_date);
    let bond = &repo.bond;
    let mut spot = T::zero();
    let mut delivery = T::zero();
    let mut during = T::zero();
    let mut pending = T::zero();
    let mut has_pending = false;
    for (detach, pay, amount) in bond.coupons_in_window(start.min(as_of), bond.redemption_date()) {
        if pay <= as_of {
            continue;
        }
        if detach <= as_of {
            // Entitlement transferred during a seasoned repo. The claim
            // can still be outstanding after the collateral was returned.
            if repo.pass_through_coupons && detach <= end {
                pending += df_at(rc, pay)? * amount;
                has_pending = true;
            }
        } else if as_of <= end {
            let issuer = df_at(bc, pay)?;
            spot += issuer * amount;
            if detach <= end {
                let income = df_at(rc, pay)?;
                delivery += (issuer - income) * amount;
                if detach > start {
                    during += income * amount;
                }
            } else {
                delivery += issuer * amount;
            }
        }
    }
    if as_of > end {
        ensure(has_pending, E::InvalidDates)?;
    } else if as_of < bond.redemption_date() {
        let principal = df_at(bc, bond.redemption_date())? * bond.redemption_per_100();
        spot += principal;
        delivery += principal;
        ensure(pos_finite(delivery), E::InvalidInput)?;
    }
    let end_dirty = delivery / df_end;
    let start_dirty = if start > as_of {
        (delivery + during) / df_start
    } else {
        spot
    };
    check_finite(&[spot, start_dirty, end_dirty, during, pending])?;
    if start > as_of {
        ensure(start_dirty.val() > 0., E::InvalidInput)?;
    }
    let manufactured = if repo.pass_through_coupons {
        during + pending
    } else {
        T::zero()
    };
    let security_pv = if end <= as_of {
        pending
    } else if start > as_of {
        // Delivery less purchase equals minus the intervening income.
        manufactured - during
    } else if repo.pass_through_coupons {
        spot + pending
    } else {
        delivery
    };
    Ok(RepoCollateral {
        start_dirty,
        end_dirty,
        manufactured,
        security_pv,
    })
}

fn price_bond_repo_core<T: Real>(
    repo: &DatedBondRepo<T>,
    m: &BondRepoMarket<'_, T>,
    is_accrual: bool,
    include_security_leg: bool,
    forecast_today: bool,
) -> Res<DatedBondRepoValuation<T>> {
    let rc: CurveRef<'_, T> = (m.repo_discount_curve, m.repo_curve_dc);
    let as_of = rc.0.reference_date();
    ensure(
        m.bond_discount_curve.reference_date() == as_of
            && m.ois_discount_curve
                .is_none_or(|(c, _)| c.reference_date() == as_of)
            && m.floating_projection_curve
                .is_none_or(|(c, _)| c.reference_date() == as_of),
        E::InvalidDates,
    )?;
    validate_repo_compounding(repo.compounding)?;

    let mult = if repo.cash_leg_pays { -1.0 } else { 1.0 };
    let (is_fwd, is_exp) = (repo.start_date > as_of, repo.end_date <= as_of);
    let end_ai = bond_accrued_per_100(&repo.bond, repo.end_date)?;
    let (t_end, df_end) = if is_exp {
        (0., T::one())
    } else {
        curve_df(rc, repo.end_date)?
    };
    let (t_start, df_start) = if is_fwd {
        curve_df(rc, repo.start_date)?
    } else {
        (0., T::one())
    };
    let collateral = repo_collateral(repo, m, df_start, df_end)?;
    let fwd_dirty = collateral.end_dirty;
    let fwd_clean = if repo.end_date < as_of {
        T::zero()
    } else {
        fwd_dirty - end_ai
    };
    let mfg_pv = repo.security_multiplier * collateral.manufactured;
    let sec_npv = repo.security_multiplier * collateral.security_pv * (-mult);

    let c0 = match repo.purchase_cash {
        RepoPurchaseCash::Explicit(c) => c,
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut,
            historical_start_dirty_price,
        } => {
            let sd = if repo.start_date < as_of {
                historical_start_dirty_price.ok_or(E::MissingBondFixing(repo.start_date))?
            } else {
                collateral.start_dirty
            };
            repo.security_multiplier * sd * (T::one() - haircut)
        }
    };
    ensure(pos_finite(c0), E::InvalidInput)?;

    let yf = |a, b| repo.repo_day_counter.year_fraction(a, b, None, None);
    let eff_start = repo.start_date.max(as_of);
    let alpha_full = yf(repo.start_date, repo.end_date);
    let alpha_acc = if repo.start_date < as_of && !is_exp {
        yf(repo.start_date, as_of)
    } else {
        0.0
    };
    ensure(
        alpha_full.is_finite() && alpha_full > 0.0 && alpha_acc.is_finite() && alpha_acc >= 0.0,
        E::InvalidDates,
    )?;

    let proj = m.floating_projection_curve.unwrap_or(rc);
    let eff_rate = match &repo.repo_rate {
        BondRepoRate::Fixed(r) => *r,
        BondRepoRate::Floating {
            index,
            spread,
            gearing,
        } => {
            let idx = if is_exp || passive_zero(*gearing) {
                T::zero()
            } else {
                match index {
                    BondRepoFloatingIndex::Ibor { fixing_date } => {
                        let rctx = RateCtx {
                            as_of,
                            proj: Some(proj),
                            hist: m.historical_rate_fixings,
                            forecast_today,
                        };
                        rctx.ibor(
                            *fixing_date,
                            eff_start,
                            repo.end_date,
                            yf(eff_start, repo.end_date),
                        )?
                    }
                    BondRepoFloatingIndex::Overnight {
                        calendar,
                        overnight_dc,
                    } => {
                        let (on_end, on_proj, on_alpha) = if is_accrual && repo.start_date < as_of {
                            (as_of, None, alpha_acc)
                        } else {
                            (repo.end_date, Some(proj), alpha_full)
                        };
                        let rctx = RateCtx {
                            as_of,
                            proj: on_proj,
                            hist: m.historical_rate_fixings,
                            forecast_today,
                        };
                        let excess =
                            rctx.overnight_excess(repo.start_date, on_end, calendar, overnight_dc)?;
                        if on_alpha > 0.0 {
                            excess / on_alpha
                        } else {
                            T::zero()
                        }
                    }
                }
            };
            (*gearing) * idx + *spread
        }
    };

    let sec_used = if include_security_leg {
        sec_npv
    } else {
        T::zero()
    };
    let inv = |ex: T, alpha: f64| -> Res<Option<T>> {
        ((T::one() + ex).val() > 0.0)
            .then(|| invert_compound_excess(ex, alpha, repo.compounding))
            .transpose()
    };

    let (cash_nom, cash_acc, cash_npv, net_npv, implied_repo_rate) =
        if is_exp || (is_accrual && is_fwd) {
            (T::zero(), T::zero(), T::zero(), sec_used, None)
        } else {
            let alpha = if is_accrual { alpha_acc } else { alpha_full };
            let (factor, excess) = compound_growth_and_excess(eff_rate, alpha, repo.compounding)?;
            let discount = if is_accrual { T::one() } else { df_end };
            let principal_pv = c0 * discount;
            let base = if !is_fwd {
                principal_pv
            } else if (df_end.val() - df_start.val()).abs() <= f64::EPSILON.sqrt() * df_end.val() {
                // Forward carry can be material even when both discounts rounded to one.
                -principal_pv * discount_growth(rc.0, t_start, df_start, t_end, df_end)
            } else {
                c0 * (df_end - df_start)
            };
            let carry = principal_pv * excess;
            let (cash, net) = if excess.val() < -0.5 {
                // A very small positive gross repayment can round away in 1 + excess.
                let mut gross = principal_pv * factor;
                if is_fwd {
                    gross -= c0 * df_start;
                }
                (gross * mult, gross * mult + sec_used)
            } else {
                // Net matched principal first. A small interest payment can
                // be worth real cash even when the gross legs round together.
                (
                    (base + carry) * mult,
                    (base * mult + sec_used) + carry * mult,
                )
            };
            let implied = if (is_fwd || include_security_leg) && alpha > 0. {
                inv((-sec_used * mult - base) / principal_pv, alpha)?
            } else {
                None
            };
            (
                if is_fwd { T::zero() } else { c0 * mult },
                if is_accrual { carry * mult } else { T::zero() },
                cash,
                net,
                implied,
            )
        };
    let specialness_spread_over_ois = if let Some(r_imp) = implied_repo_rate {
        let oc = m
            .ois_discount_curve
            .unwrap_or((m.bond_discount_curve, m.bond_curve_dc));
        let alpha_ois = yf(eff_start, repo.end_date);
        if alpha_ois.is_finite() && alpha_ois > 0.0 {
            let excess = forward_growth(oc, eff_start, repo.end_date)?;
            let sp = r_imp - invert_compound_excess(excess, alpha_ois, repo.compounding)?;
            ensure(sp.all_lanes_finite(), E::InvalidInput)?;
            Some(sp)
        } else {
            None
        }
    } else {
        None
    };

    check_finite(&[
        cash_npv, cash_nom, cash_acc, sec_npv, mfg_pv, net_npv, c0, eff_rate, fwd_clean, fwd_dirty,
    ])?;
    Ok(DatedBondRepoValuation {
        cash_leg_npv: cash_npv,
        cash_leg_nominal: cash_nom,
        cash_leg_accrual: cash_acc,
        security_leg_npv: sec_npv,
        manufactured_coupons_pv: mfg_pv,
        net_npv,
        purchase_cash: c0,
        effective_repo_rate: eff_rate,
        forward_bond_clean_price: fwd_clean,
        forward_bond_dirty_price: fwd_dirty,
        end_date_accrued_per_100: end_ai,
        implied_repo_rate,
        specialness_spread_over_ois,
    })
}
