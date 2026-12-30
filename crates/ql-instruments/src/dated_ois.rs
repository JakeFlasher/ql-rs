//! Dated fixed versus overnight-indexed swaps. Rates and spreads are annual decimal rates.

mod build;
pub use build::*;

use crate::{
    OvernightConvention, OvernightCoupon, OvernightCouponError, OvernightMarket, SwapType,
    dated_swap_helper::discounted_accrual, overnight_coupon::scaled_cash,
};
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError, RateIndex,
    YieldTermStructure,
};
use ql_math::{
    scaled_math::{log_ratio, scaled_exp, scaled_ln_1p, scaled_mul_ratio},
    solve_monotone_spread_brent,
};
use ql_time::{Date, DayCounter, Period, Schedule, TimeError};
use std::sync::Arc;
use thiserror::Error;

pub use ql_curves::{SwapPayment as OisPayment, SwapValuationDates as OisValuationDates};

pub struct DatedOisTerms<'a> {
    pub side: SwapType,
    pub notional: f64,
    pub index: Arc<RateIndex>,
    pub fixed_tenor: Period,
    pub overnight_tenor: Period,
    pub fixed_clock: DayCounter,
    pub overnight_clock: DayCounter,
    pub fixed_payment: OisPayment<'a>,
    pub overnight_payment: OisPayment<'a>,
    pub overnight_convention: OvernightConvention,
}

#[derive(Debug, Error, PartialEq)]
pub enum DatedOisError {
    #[error("invalid OIS dates, coupon terms or notional")]
    InvalidTerms,
    #[error("invalid discount factor or nonfinite OIS value")]
    InvalidValue,
    #[error("overnight spread root not identified in the positive-growth domain")]
    NoParSpread,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Coupon(#[from] OvernightCouponError),
}

impl From<DatedCashflowError> for DatedOisError {
    fn from(error: DatedCashflowError) -> Self {
        match error {
            DatedCashflowError::Terms => Self::InvalidTerms,
            DatedCashflowError::Value => Self::InvalidValue,
            DatedCashflowError::Calendar(e) => Self::Calendar(e),
        }
    }
}

impl From<InterestRateError> for DatedOisError {
    fn from(error: InterestRateError) -> Self {
        match error {
            InterestRateError::InvalidFrequency
            | InterestRateError::MixedCompounding
            | InterestRateError::InvalidPeriod => Self::InvalidTerms,
            InterestRateError::NonFinite | InterestRateError::InvalidFactor => Self::InvalidValue,
        }
    }
}

#[inline]
pub(crate) fn resolved_fixed_coupon_compounding(
    idx: usize,
    total: usize,
    compounding: Compounding,
) -> Compounding {
    match compounding {
        Compounding::Simple => Compounding::Simple,
        Compounding::Compounded(f) => Compounding::Compounded(f),
        Compounding::Continuous => Compounding::Continuous,
        Compounding::SimpleThenCompounded(f) => {
            if idx == 0 {
                Compounding::Simple
            } else {
                Compounding::Compounded(f)
            }
        }
        Compounding::CompoundedThenSimple(f) => {
            if idx + 1 == total {
                Compounding::Simple
            } else {
                Compounding::Compounded(f)
            }
        }
    }
}

// Leave room for short accrual fractions and compounding frequencies
// before any intermediate rate becomes subnormal.
const TINY_RATE: f64 = f64::MIN_POSITIVE / f64::EPSILON;

#[inline]
pub(crate) fn fixed_cash<T: Real>(
    rate: T,
    tau: f64,
    notional: f64,
    clock: &DayCounter,
    compounding: Compounding,
) -> Result<T, InterestRateError> {
    let cash = if compounding == Compounding::Simple {
        scaled_cash(rate, tau, notional)
    } else {
        discounted_fixed_cash(rate, tau, notional, T::one(), clock, compounding)?
    };
    cash.all_lanes_finite()
        .then_some(cash)
        .ok_or(InterestRateError::NonFinite)
}

fn discounted_fixed_cash<T: Real>(
    rate: T,
    tau: f64,
    notional: f64,
    df: T,
    clock: &DayCounter,
    compounding: Compounding,
) -> Result<T, InterestRateError> {
    let face = Wide::from_f64(notional);
    let simple = |r| T::sum_products(&[(face * tau, [df, r])]);
    if compounding == Compounding::Simple {
        return Ok(simple(rate));
    }
    let quote = InterestRate::try_new(rate, clock.clone(), compounding)?;
    if rate.val().abs() < TINY_RATE {
        // Form cash in annual-rate units before a short accrual can
        // underflow. Equivalent rates preserve the curvature at zero.
        let annual = quote
            .equivalent_rate(Compounding::Simple, T::from_f64(tau))?
            .rate();
        return Ok(simple(annual));
    }
    let (log, periods) = match compounding {
        Compounding::Continuous => (rate * tau, None),
        Compounding::Compounded(freq) => {
            let m = freq.periods_per_year() as f64;
            if tau.mul_add(m, -1.) == 0. {
                return Ok(simple(rate));
            }
            let log_base = if (rate.val() / m) < -0.5 {
                ((rate + m) / m).ln()
            } else {
                (rate / m).ln_1p()
            };
            (log_base * (m * tau), Some(m))
        }
        _ => return Err(InterestRateError::MixedCompounding),
    };
    if log.val().abs() <= 350. && rate.val().abs() <= 1e100 {
        return Ok(T::sum_products(&[(face, [df, log.exp_m1()])]));
    }

    // A unit growth factor or one of its quote derivatives can leave
    // binary64 range while the actual discounted payment remains finite.
    let one = Wide::from_f64(1.);
    let r = Wide::from_f64(rate.val());
    let (z, base, interval) = if let Some(m) = periods {
        (scaled_ln_1p(r / m) * m * tau, one + r / m, 1. / m)
    } else {
        (r * tau, one, 0.)
    };
    let gross = scaled_exp(z);
    // Expand at the live quote through every requested derivative order.
    // For (1+r/m)^(m*tau), c[n+1]/c[n] = (tau-n/m)/((n+1)*(1+r/m)).
    // The continuous limit has interval zero and base one.
    let mut terms = vec![((gross - one) * face, vec![df])];
    let mut coefficient = gross * face;
    let delta = rate - rate.val();
    for n in 0..T::derivative_order() {
        coefficient = coefficient * (tau - n as f64 * interval) / base / (n + 1) as f64;
        let mut factors = vec![delta; n + 2];
        factors[0] = df;
        terms.push((coefficient, factors));
    }
    Ok(T::sum_product_terms(&terms))
}

// Both legs share a face. Keep the annuity and the larger simple
// payment normal until the two quotes have been determined.
// Compounded cash can already be large despite a tiny annuity.
fn fixed_basis<T: Real>(
    active: &[(T, f64, Compounding)],
    notional: f64,
    largest_quote: f64,
) -> (f64, T) {
    let annuity = |face| {
        active.iter().fold(T::zero(), |a, &(df, tau, _)| {
            a + discounted_accrual(df, tau, face)
        })
    };
    let pv = annuity(notional);
    let minimum = if largest_quote > 0. && largest_quote < 1. {
        f64::MIN_POSITIVE / largest_quote
    } else {
        f64::MIN_POSITIVE
    };
    if active.is_empty()
        || pv.val() >= minimum
        || active.iter().any(|&(_, _, c)| c != Compounding::Simple)
    {
        return (notional, pv);
    }
    let unit = active
        .iter()
        .map(|(df, tau, _)| df.val() * tau)
        .sum::<f64>();
    let face = (minimum / unit).min(f64::MAX);
    (face, annuity(face))
}

#[inline]
fn scalar_coupon_jet(rate: f64, tau: f64, compounding: Compounding) -> Option<(f64, f64, f64)> {
    match compounding {
        Compounding::Simple => {
            let g = rate * tau;
            g.is_finite().then_some((g, tau, 0.0))
        }
        Compounding::Continuous => {
            let z = rate * tau;
            let g = z.exp_m1();
            let c = z.exp();
            let d1 = tau * c;
            let d2 = tau * d1;
            (g.is_finite() && d1.is_finite() && d2.is_finite() && c > 0.0).then_some((g, d1, d2))
        }
        Compounding::Compounded(freq) => {
            let m = freq.periods_per_year() as f64;
            let base = if rate / m < -0.5 {
                (rate + m) / m
            } else {
                1. + rate / m
            };
            if !base.is_finite() || base <= 0.0 {
                return None;
            }
            let log_base = if (rate / m) < -0.5 {
                base.ln()
            } else {
                (rate / m).ln_1p()
            };
            let z = (m * tau) * log_base;
            let g = z.exp_m1();
            let c = z.exp();
            let d1 = tau * c / base;
            let d2 = tau * (tau - 1.0 / m) * c / (base * base);
            (g.is_finite() && d1.is_finite() && d2.is_finite() && c > 0.0).then_some((g, d1, d2))
        }
        Compounding::SimpleThenCompounded(_) | Compounding::CompoundedThenSimple(_) => None,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedOisSwap {
    side: SwapType,
    notional: f64,
    fixed_clock: DayCounter,
    fixed_compounding: Compounding,
    fixed: Vec<ql_curves::FixedCouponPeriod>,
    overnight: Vec<OvernightCoupon>,
    daily_spread: bool,
    latest: Date,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedOisValue<T: Real = f64> {
    pub fixed_leg_npv: T,
    pub overnight_leg_npv: T,
    pub npv: T,
    /// Positive (unsigned) discounted accrual amount per unit of fixed rate.
    pub fixed_annuity: T,
    /// Absent when settled or when no admissible fixed quote can reprice the leg.
    pub fair_fixed_rate: Option<T>,
    /// Exact par spread when applied outside the average; daily compounded
    /// spread is nonlinear and does not have a spread-BPS inversion.
    pub fair_external_spread: Option<T>,
}

pub(crate) fn resolve_overnight_leg<E>(
    schedule: &Schedule,
    tenor: Period,
    clock: &DayCounter,
    payment: OisPayment<'_>,
    index: Arc<RateIndex>,
    convention: OvernightConvention,
) -> Result<Vec<OvernightCoupon>, E>
where
    E: From<TimeError> + From<DatedCashflowError> + From<OvernightCouponError>,
{
    let refs = schedule.floating_coupon_reference_periods(tenor, payment.convention)?;
    let mut coupons = Vec::with_capacity(refs.len());
    for (w, reference) in schedule.dates().windows(2).zip(refs) {
        let pay = payment.pay(w[1])?;
        coupons.push(OvernightCoupon::resolve_with_periods(
            index.clone(),
            w[0],
            w[1],
            pay,
            clock.clone(),
            convention,
            Some(reference),
            None,
        )?);
    }
    Ok(coupons)
}

pub(crate) fn latest_ois_date(
    fixed: &[ql_curves::FixedCouponPeriod],
    overnight: &[OvernightCoupon],
) -> Option<Date> {
    fixed
        .iter()
        .map(|p| p.payment_date.max(p.accrual_end))
        .chain(
            overnight
                .iter()
                .map(|c| c.payment_date().max(c.latest_observation_maturity())),
        )
        .max()
}

impl DatedOisSwap {
    pub fn from_schedules(
        fixed: &Schedule,
        overnight: &Schedule,
        terms: DatedOisTerms<'_>,
    ) -> Result<Self, DatedOisError> {
        Self::from_schedules_with_compounding(fixed, overnight, terms, Compounding::Simple)
    }

    pub fn from_schedules_with_compounding(
        fixed: &Schedule,
        overnight: &Schedule,
        terms: DatedOisTerms<'_>,
        fixed_compounding: Compounding,
    ) -> Result<Self, DatedOisError> {
        if !terms.notional.is_finite() || terms.notional <= 0. {
            return Err(DatedOisError::InvalidTerms);
        }
        let _ = InterestRate::try_new(0.0, terms.fixed_clock.clone(), fixed_compounding)
            .map_err(|_| DatedOisError::InvalidTerms)?;
        let fixed_flows =
            terms
                .fixed_payment
                .fixed_accruals(fixed, terms.fixed_tenor, &terms.fixed_clock)?;
        let coupons = resolve_overnight_leg::<DatedOisError>(
            overnight,
            terms.overnight_tenor,
            &terms.overnight_clock,
            terms.overnight_payment,
            terms.index,
            terms.overnight_convention,
        )?;
        let latest = latest_ois_date(&fixed_flows, &coupons).ok_or(DatedOisError::InvalidTerms)?;
        Ok(Self {
            side: terms.side,
            notional: terms.notional,
            fixed_clock: terms.fixed_clock,
            fixed_compounding,
            fixed: fixed_flows,
            overnight: coupons,
            daily_spread: terms.overnight_convention.daily_spread,
            latest,
        })
    }

    pub fn with_fixed_compounding(
        mut self,
        fixed_compounding: Compounding,
    ) -> Result<Self, DatedOisError> {
        let _ = InterestRate::try_new(0.0, self.fixed_clock.clone(), fixed_compounding)
            .map_err(|_| DatedOisError::InvalidTerms)?;
        self.fixed_compounding = fixed_compounding;
        Ok(self)
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn fixed_clock(&self) -> &DayCounter {
        &self.fixed_clock
    }
    pub fn fixed_compounding(&self) -> Compounding {
        self.fixed_compounding
    }
    pub fn fixed_leg(&self) -> &[ql_curves::FixedCouponPeriod] {
        &self.fixed
    }

    /// Undiscounted fixed coupon before the payer/receiver sign. The index
    /// refers to the full schedule, including settled periods, so mixed
    /// compounding keeps its first/last-coupon convention on a residual swap.
    pub fn fixed_coupon_amount<T: Real>(
        &self,
        fixed_periods: Option<&[ql_curves::FixedCouponPeriod]>,
        index: usize,
        fixed_rate: T,
    ) -> Result<T, DatedOisError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let periods = fixed_periods.unwrap_or(&self.fixed);
            let period = periods.get(index).ok_or(DatedOisError::InvalidTerms)?;
            if period.accrual_start >= period.accrual_end
                || period.payment_date <= period.accrual_start
                || !period.fraction.is_finite()
                || period.fraction <= 0.
            {
                return Err(DatedOisError::InvalidTerms);
            }
            let comp =
                resolved_fixed_coupon_compounding(index, periods.len(), self.fixed_compounding);
            let amount = fixed_cash(
                fixed_rate,
                period.fraction,
                self.notional,
                &self.fixed_clock,
                comp,
            )?;
            Ok(amount)
        })
    }

    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }
    pub fn overnight_leg(&self) -> &[OvernightCoupon] {
        &self.overnight
    }

    fn entitled_fixed_coupons<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        discounting: &CashflowDiscount<'_, T, D>,
        dates: OisValuationDates,
    ) -> Result<Vec<(T, f64, Compounding)>, DatedOisError> {
        let total = self.fixed.len();
        let mut active = Vec::with_capacity(total);
        for (idx, p) in self.fixed.iter().enumerate() {
            if !p.fraction.is_finite() || p.fraction < 0.0 {
                return Err(DatedOisError::InvalidTerms);
            }
            if dates.entitled(p.payment_date) {
                let df = discounting.at(p.payment_date)?;
                let comp = resolved_fixed_coupon_compounding(idx, total, self.fixed_compounding);
                active.push((df, p.fraction, comp));
            }
        }
        Ok(active)
    }

    fn fixed_cash_from_entitled<T: Real>(
        &self,
        active: &[(T, f64, Compounding)],
        fixed_rate: T,
        notional: f64,
    ) -> Result<T, DatedOisError> {
        let mut cash = T::zero();
        for &(df, tau, comp) in active {
            cash += discounted_fixed_cash(fixed_rate, tau, notional, df, &self.fixed_clock, comp)?;
        }
        cash.all_lanes_finite()
            .then_some(cash)
            .ok_or(DatedOisError::InvalidValue)
    }

    fn solve_unsigned_fixed_rate<T: Real>(
        &self,
        active: &[(T, f64, Compounding)],
        target_cash: T,
        fixed_annuity: T,
    ) -> Result<Option<T>, DatedOisError> {
        if active.is_empty() {
            return Ok(None);
        }
        if !target_cash.all_lanes_finite() || !fixed_annuity.all_lanes_finite() {
            return Err(DatedOisError::InvalidValue);
        }
        if active.len() == 1 && active[0].2 != Compounding::Simple {
            let (df, tau, comp) = active[0];
            let quote = ql_ad::TapeScope::rollback_on_err(|| {
                let t = T::from_f64(tau);
                // A short accrual can round the annuity to zero while
                // the gain relative to discounted principal is finite.
                let unit = Wide::from_f64(1.) / self.notional;
                let gain = unit * target_cash.val() / df.val();
                if target_cash.val() > 0. && (gain / tau).to_f64().is_infinite() {
                    // In this tail the unit term in 1 + cash / PV(face)
                    // is below rounding, but its log and quote still fit.
                    let log_gain = log_ratio(target_cash, df) - self.notional.ln();
                    InterestRate::try_new(
                        log_gain / tau,
                        self.fixed_clock.clone(),
                        Compounding::Continuous,
                    )?
                    .equivalent_rate(comp, t)
                } else if gain.to_f64() > -0.5 {
                    let simple = if fixed_annuity.val().is_normal() {
                        target_cash / fixed_annuity
                    } else {
                        scaled_mul_ratio(target_cash, T::one(), df, unit / tau)
                    };
                    InterestRate::try_new(simple, self.fixed_clock.clone(), Compounding::Simple)?
                        .equivalent_rate(comp, t)
                } else {
                    let gain = if (df.val() * self.notional).is_normal() {
                        target_cash / (df * self.notional)
                    } else {
                        scaled_mul_ratio(target_cash, T::one(), df, unit)
                    };
                    InterestRate::implied_rate(T::one() + gain, self.fixed_clock.clone(), comp, t)
                }
            });
            return match quote {
                Ok(q) => Ok(Some(q.rate())),
                Err(InterestRateError::InvalidFactor) => Ok(None),
                Err(e) => Err(e.into()),
            };
        }

        if fixed_annuity.val() <= 0. {
            return Ok(None);
        }
        let all_simple = active.iter().all(|&(_, _, c)| c == Compounding::Simple);
        if all_simple {
            let r = target_cash / fixed_annuity;
            return r
                .all_lanes_finite()
                .then_some(Some(r))
                .ok_or(DatedOisError::InvalidValue);
        }
        // A hybrid leg has at most one simple coupon. All other coupons
        // share the same lower bound and approach a loss of unit principal.
        let lower = match self.fixed_compounding {
            Compounding::Continuous => f64::NEG_INFINITY,
            Compounding::Compounded(f)
            | Compounding::SimpleThenCompounded(f)
            | Compounding::CompoundedThenSimple(f) => -(f.periods_per_year() as f64),
            Compounding::Simple => return Err(DatedOisError::InvalidTerms),
        };
        let unit = active.iter().map(|(df, _, _)| df.val()).fold(0., f64::max);
        let norm = Wide::from_f64(1.) / self.notional / unit;
        let infimum = active
            .iter()
            .map(|&(df, tau, comp)| {
                (df.val() / unit)
                    * if comp == Compounding::Simple {
                        lower * tau
                    } else {
                        -1.
                    }
            })
            .sum::<f64>();
        let target = (norm * target_cash.val()).to_f64();
        if !target.is_finite() || target <= infimum {
            return Ok(None);
        }
        let tiny = (target_cash.val() / fixed_annuity.val()).abs() < TINY_RATE;
        // Solve in unit cash. A linearized initial guess can overflow a
        // continuous factor even when the quote is well inside the domain.
        let root = if tiny {
            0.
        } else {
            let solve = solve_monotone_spread_brent(-target, target.signum(), 160, (), |r| {
                let mut value = 0.;
                for &(df, tau, comp) in active {
                    let Some((g, _, _)) = scalar_coupon_jet(r, tau, comp) else {
                        return Ok(None);
                    };
                    value += (df.val() / unit) * g;
                }
                Ok(Some(value - target))
            });
            let Ok(root) = solve else { return Ok(None) };
            root
        };

        let mut value = T::zero();
        let mut slope = T::zero();
        let mut curvature = 0.;
        for &(df, tau, comp) in active {
            let (g, d1, d2) =
                scalar_coupon_jet(root, tau, comp).ok_or(DatedOisError::InvalidValue)?;
            let weight = df / unit;
            value += weight * g;
            slope += weight * d1;
            curvature += weight.val() * d2;
        }
        let scale = slope.val();
        if scale <= 0. || !scale.is_finite() {
            return Err(DatedOisError::InvalidValue);
        }
        let residual = if tiny {
            // Differentiate the equation at zero. The first correction
            // also recovers annual quotes smaller than one unit-cash ULP.
            -target_cash / fixed_annuity.val()
        } else {
            (value - ql_ad::sum_products(&[(norm, [target_cash])])) / scale
        };
        if !residual.all_lanes_finite() || residual.val().abs() > 1e-10 * root.abs().max(1.) {
            return Err(DatedOisError::InvalidValue);
        }
        let lifted = crate::try_lift_cashflow_rate(
            root,
            || residual,
            slope / scale,
            curvature / scale,
            |r| {
                let mut cash = T::zero();
                for &(df, tau, comp) in active {
                    cash += discounted_fixed_cash(r, tau, 1., df / unit, &self.fixed_clock, comp)?;
                }
                Ok((cash - ql_ad::sum_products(&[(norm, [target_cash])])) / scale)
            },
            |_| DatedOisError::InvalidValue,
        )?;
        Ok(Some(lifted))
    }

    /// Fixed coupon rate reproducing the signed `target_fixed_leg_npv` (`fixedLegNPV()` in
    /// QuantLib: negative for a payer of positive fixed cash, positive for a receiver)
    /// under `self.fixed_compounding()`.
    pub fn implied_fixed_rate<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        discount: &D,
        discount_clock: &DayCounter,
        dates: OisValuationDates,
        target_fixed_leg_npv: T,
    ) -> Result<T, DatedOisError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(discount.reference_date(), discount.reference_date())
                || !target_fixed_leg_npv.all_lanes_finite()
            {
                return Err(DatedOisError::InvalidTerms);
            }
            let discounting = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let active = self.entitled_fixed_coupons(&discounting, dates)?;
            if active.is_empty() {
                return Err(DatedOisError::InvalidTerms);
            }
            let (notional, fixed_annuity) = fixed_basis(&active, self.notional, 0.);
            let payer_sign = if self.side == SwapType::Payer {
                -1.0
            } else {
                1.0
            };
            let target_cash = if notional == self.notional {
                target_fixed_leg_npv * payer_sign
            } else {
                T::sum_products(&[(
                    Wide::from_f64(notional) / self.notional * payer_sign,
                    [target_fixed_leg_npv],
                )])
            };
            self.solve_unsigned_fixed_rate(&active, target_cash, fixed_annuity)?
                .ok_or(DatedOisError::InvalidValue)
        })
    }

    /// Value at the NPV date using the settlement date solely for entitlement.
    /// Settled coupons need no historical observations.
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: OisValuationDates,
        fixed_rate: T,
        gearing: T,
        spread: T,
    ) -> Result<DatedOisValue<T>, DatedOisError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(market.as_of, discount.reference_date())
                || ![fixed_rate, gearing, spread]
                    .iter()
                    .all(|v| v.all_lanes_finite())
            {
                return Err(DatedOisError::InvalidTerms);
            }
            let discounting = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let active_fixed = self.entitled_fixed_coupons(&discounting, dates)?;
            let (notional, fixed_annuity) = fixed_basis(
                &active_fixed,
                self.notional,
                fixed_rate.val().abs().max(spread.val().abs()),
            );
            let fixed_cash = self.fixed_cash_from_entitled(&active_fixed, fixed_rate, notional)?;

            let mut floating = T::zero();
            let mut spread_annuity = T::zero();
            let mut floating_without_spread = T::zero();
            for c in self.overnight_leg() {
                if dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
                    let d = discounting.at(c.payment_date())?;
                    let unit = discounted_accrual(d, c.accrual_fraction(), notional);
                    if gearing.val() != 0. || gearing.has_nonzero_derivative_lanes() {
                        // Balance opposite scales before asking for coupon cash.
                        // Restore the entire discount sensitivity at the same face.
                        let face = if (notional > 1.) != (d.val() > 1.) {
                            notional * d.val()
                        } else {
                            notional
                        };
                        let coupon = c.value(market, face, gearing, spread)?;
                        floating += T::sum_products(&[(
                            Wide::from_f64(notional) / face,
                            [coupon.amount, d],
                        )]);
                        if !self.daily_spread {
                            // The fair external spread is independent of the trial spread.
                            floating_without_spread += T::sum_products(&[(
                                Wide::from_f64(c.accrual_fraction()) * notional,
                                [gearing, coupon.effective_index_rate, d],
                            )]);
                        }
                    } else if !self.daily_spread {
                        floating += T::sum_products(&[(
                            Wide::from_f64(notional) * c.accrual_fraction(),
                            [d, spread],
                        )]);
                    }
                    spread_annuity += unit;
                }
            }
            let sign = if self.side == SwapType::Payer {
                1.
            } else {
                -1.
            };
            let fair_fixed_rate =
                self.solve_unsigned_fixed_rate(&active_fixed, floating, fixed_annuity)?;
            let fair_external_spread = (!self.daily_spread && spread_annuity.val() > 0.)
                .then(|| (fixed_cash - floating_without_spread) / spread_annuity);
            let npv = if self.fixed_compounding == Compounding::Simple
                && !self.daily_spread
                && spread_annuity.val().is_normal()
                && (spread.val() != 0. || spread.has_nonzero_derivative_lanes())
            {
                crate::dated_swap_helper::net_coupon_cash(
                    (floating_without_spread, spread, spread_annuity),
                    (T::zero(), fixed_rate, fixed_annuity),
                )
            } else {
                floating - fixed_cash
            } * sign;
            if ![npv, fixed_cash, floating, fixed_annuity, spread_annuity]
                .iter()
                .all(|v| v.all_lanes_finite())
                || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
                || fair_external_spread.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(DatedOisError::InvalidValue);
            }
            let cash = |x: T| {
                if notional == self.notional {
                    x
                } else {
                    T::sum_products(&[(Wide::from_f64(self.notional) / notional, [x])])
                }
            };
            Ok(DatedOisValue {
                fixed_leg_npv: cash(fixed_cash * (-sign)),
                overnight_leg_npv: cash(floating * sign),
                npv: cash(npv),
                fixed_annuity: cash(fixed_annuity),
                fair_fixed_rate,
                fair_external_spread,
            })
        })
    }

    /// Parallel overnight spread that reprices the swap to zero. For spread
    /// compounded into each daily fixing, solve the nonlinear cash equation;
    /// dividing NPV by the spread BPS would give only a local approximation.
    pub fn par_spread<F: YieldTermStructure<f64> + ?Sized, D: YieldTermStructure<f64> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, F>,
        discount: &D,
        clock: &DayCounter,
        dates: OisValuationDates,
        fixed_rate: f64,
        gearing: f64,
    ) -> Result<f64, DatedOisError> {
        self.par_spread_with_risk(market, discount, clock, dates, fixed_rate, gearing)
    }

    /// The spread that reprices entitled cash. External spread is affine;
    /// daily spread uses the joint positive-factor equation and its implicit
    /// sensitivities to fixings, forwarding, discounting and contractual rates.
    pub fn par_spread_with_risk<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &OvernightMarket<'_, F>,
        discount: &D,
        clock: &DayCounter,
        dates: OisValuationDates,
        fixed_rate: T,
        gearing: T,
    ) -> Result<T, DatedOisError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !self.daily_spread {
                return self
                    .price(
                        market,
                        discount,
                        clock,
                        dates,
                        fixed_rate,
                        gearing,
                        T::zero(),
                    )?
                    .fair_external_spread
                    .ok_or(DatedOisError::NoParSpread);
            }
            if !dates.valid(market.as_of, discount.reference_date())
                || !fixed_rate.all_lanes_finite()
                || !gearing.all_lanes_finite()
            {
                return Err(DatedOisError::InvalidTerms);
            }
            let df = CashflowDiscount::new(discount, clock, dates.npv_date)?;
            let active_fixed = self.entitled_fixed_coupons(&df, dates)?;
            // Both legs of this OIS have the same notional; cancel it before
            // asking for a spread, rather than dividing rounded currency annuities.
            let cash = self.fixed_cash_from_entitled(&active_fixed, fixed_rate, 1.)?;
            if gearing.val() == 0. {
                return Err(DatedOisError::NoParSpread);
            }
            let mut periods = Vec::new();
            for c in self
                .overnight
                .iter()
                .filter(|c| dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()))
            {
                periods.push((df.at(c.payment_date())?, c.daily_spread_accrual(market)?));
            }
            let target = if cash.all_lanes_finite() {
                cash / gearing
            } else {
                return Err(DatedOisError::InvalidValue);
            };
            if !target.all_lanes_finite() {
                return Err(DatedOisError::InvalidValue);
            }
            crate::implied_daily_spread(&periods, target)?.ok_or(DatedOisError::NoParSpread)
        })
    }
}

crate::dated_swap_helper::dated_swap_rate_helper!(DatedOisRateHelper, DatedOisSwap, DatedOisError);
