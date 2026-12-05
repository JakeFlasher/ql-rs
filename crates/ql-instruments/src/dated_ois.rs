//! Dated fixed versus overnight-indexed swaps. Rates and spreads are annual decimal rates.

mod build;
pub use build::*;

use crate::{
    OvernightConvention, OvernightCoupon, OvernightCouponError, OvernightMarket, SwapType,
};
use ql_ad::{Real, try_ift_lift_1d};
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError, RateIndex,
    YieldTermStructure,
};
use ql_math::brent_solve;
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

#[inline]
pub(crate) fn fixed_coupon_growth_minus_one<T: Real>(
    rate: T,
    tau: f64,
    clock: &DayCounter,
    compounding: Compounding,
) -> Result<T, InterestRateError> {
    let _ = InterestRate::try_new(rate, clock.clone(), compounding)?;
    let g = match compounding {
        Compounding::Simple => rate * tau,
        Compounding::Continuous => (rate * tau).exp_m1(),
        Compounding::Compounded(freq) => {
            let m = freq.periods_per_year() as f64;
            let log_base = if (rate.val() / m) < -0.5 {
                ((rate + m) / m).ln()
            } else {
                (rate / m).ln_1p()
            };
            (log_base * (m * tau)).exp_m1()
        }
        Compounding::SimpleThenCompounded(_) | Compounding::CompoundedThenSimple(_) => {
            return Err(InterestRateError::MixedCompounding);
        }
    };
    g.all_lanes_finite()
        .then_some(g)
        .ok_or(InterestRateError::NonFinite)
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
            let base = 1.0 + rate / m;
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
    pub fair_fixed_rate: Option<T>,
    /// Exact par spread when applied outside the average; daily compounded
    /// spread is nonlinear and does not have a spread-BPS inversion.
    pub fair_external_spread: Option<T>,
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
        let overnight_periods = overnight.floating_coupon_reference_periods(
            terms.overnight_tenor,
            terms.overnight_payment.convention,
        )?;
        let mut latest = fixed_flows
            .iter()
            .map(|p| p.payment_date)
            .chain(fixed.dates().last().copied())
            .chain(overnight.dates().last().copied())
            .max()
            .ok_or(DatedOisError::InvalidTerms)?;
        let mut coupons = Vec::with_capacity(overnight_periods.len());
        for (w, reference) in overnight.dates().windows(2).zip(overnight_periods) {
            let pay = terms.overnight_payment.pay(w[1])?;
            let c = OvernightCoupon::resolve_with_periods(
                terms.index.clone(),
                w[0],
                w[1],
                pay,
                terms.overnight_clock.clone(),
                terms.overnight_convention,
                Some(reference),
                None,
            )?;
            latest = latest.max(pay).max(c.latest_observation_maturity());
            coupons.push(c);
        }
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

    fn unit_fixed_cash_from_entitled<T: Real>(
        &self,
        active: &[(T, f64, Compounding)],
        fixed_rate: T,
    ) -> Result<T, DatedOisError> {
        if self.fixed_compounding == Compounding::Simple {
            let mut unit_annuity = T::zero();
            for &(df, tau, _) in active {
                unit_annuity += df * tau;
            }
            let cash = fixed_rate * unit_annuity;
            return cash
                .all_lanes_finite()
                .then_some(cash)
                .ok_or(DatedOisError::InvalidValue);
        }
        let mut unit_cash = T::zero();
        for &(df, tau, comp) in active {
            let g = fixed_coupon_growth_minus_one(fixed_rate, tau, &self.fixed_clock, comp)?;
            unit_cash += df * g;
        }
        unit_cash
            .all_lanes_finite()
            .then_some(unit_cash)
            .ok_or(DatedOisError::InvalidValue)
    }

    fn solve_unsigned_fixed_rate<T: Real>(
        &self,
        active: &[(T, f64, Compounding)],
        target_cash: T,
        fixed_annuity: T,
    ) -> Result<Option<T>, DatedOisError> {
        if active.is_empty() || fixed_annuity.val() <= 0.0 {
            return Ok(None);
        }
        if !target_cash.all_lanes_finite() {
            return Err(DatedOisError::InvalidValue);
        }
        let all_simple = active.iter().all(|&(_, _, c)| c == Compounding::Simple);
        if all_simple {
            let r = target_cash / fixed_annuity;
            return r
                .all_lanes_finite()
                .then_some(Some(r))
                .ok_or(DatedOisError::InvalidValue);
        }
        if active.len() == 1 {
            let (df, tau, comp) = active[0];
            let compound = T::one() + target_cash / (df * self.notional);
            if !compound.all_lanes_finite() {
                return Err(DatedOisError::InvalidValue);
            }
            if compound.val() <= 0.0 {
                return Ok(None);
            }
            let r = InterestRate::implied_rate(
                compound,
                self.fixed_clock.clone(),
                comp,
                T::from_f64(tau),
            )?
            .rate();
            return r
                .all_lanes_finite()
                .then_some(Some(r))
                .ok_or(DatedOisError::InvalidValue);
        }

        // Determine the positive-base lower bound of r across all entitled coupons.
        let mut domain_lower = f64::NEG_INFINITY;
        let mut has_simple = false;
        for &(_, _, comp) in active {
            match comp {
                Compounding::Simple => has_simple = true,
                Compounding::Compounded(f) => {
                    domain_lower = domain_lower.max(-(f.periods_per_year() as f64));
                }
                Compounding::Continuous => {}
                Compounding::SimpleThenCompounded(_) | Compounding::CompoundedThenSimple(_) => {
                    return Err(DatedOisError::InvalidTerms);
                }
            }
        }

        let target_0 = target_cash.val();
        let infimum = if domain_lower.is_finite() {
            let mut sum = 0.0;
            for &(df, tau, comp) in active {
                let g_lim = match comp {
                    Compounding::Simple => domain_lower * tau,
                    Compounding::Continuous => (domain_lower * tau).exp_m1(),
                    Compounding::Compounded(f) => {
                        let m = f.periods_per_year() as f64;
                        let b = 1.0 + domain_lower / m;
                        if b <= 0.0 {
                            -1.0
                        } else {
                            b.powf(m * tau) - 1.0
                        }
                    }
                    _ => -1.0,
                };
                sum += self.notional * df.val() * g_lim;
            }
            sum
        } else if !has_simple {
            // All coupons are Continuous: g_k(r) -> -1 as r -> -infinity.
            -active
                .iter()
                .map(|&(df, _, _)| self.notional * df.val())
                .sum::<f64>()
        } else {
            f64::NEG_INFINITY
        };

        if target_0 <= infimum {
            return Ok(None);
        }

        let scalar_eval = |r: f64| -> Option<(f64, f64)> {
            let mut val = 0.0;
            let mut slope = 0.0;
            for &(df, tau, comp) in active {
                let (g, d1, _) = scalar_coupon_jet(r, tau, comp)?;
                let w = self.notional * df.val();
                val += w * g;
                slope += w * d1;
            }
            let diff = val - target_0;
            (diff.is_finite() && slope.is_finite() && slope > 0.0).then_some((diff, slope))
        };

        let r_star = if target_0 == 0.0 {
            0.0
        } else {
            let linear_guess = target_0 / fixed_annuity.val();
            let (mut lo, mut hi) = if target_0 > 0.0 {
                let mut lo = 0.0_f64;
                let mut hi = linear_guess.max(1e-4);
                let mut found = false;
                for _ in 0..1024 {
                    if let Some((f_hi, _)) = scalar_eval(hi) {
                        if f_hi >= 0.0 {
                            found = true;
                            break;
                        }
                        lo = hi;
                        hi *= 2.0;
                    } else {
                        return Ok(None);
                    }
                }
                if !found {
                    return Ok(None);
                }
                (lo, hi)
            } else {
                let mut hi = 0.0_f64;
                let mut lo = if domain_lower.is_finite() {
                    linear_guess.max(0.5 * domain_lower)
                } else {
                    linear_guess.min(-1e-4)
                };
                let mut found = false;
                for _ in 0..1024 {
                    if let Some((f_lo, _)) = scalar_eval(lo) {
                        if f_lo <= 0.0 {
                            found = true;
                            break;
                        }
                        hi = lo;
                        lo = if domain_lower.is_finite() {
                            0.5 * (lo + domain_lower)
                        } else {
                            2.0 * lo
                        };
                    } else if domain_lower.is_finite() {
                        lo = 0.5 * (lo + hi);
                    } else {
                        return Ok(None);
                    }
                }
                if !found {
                    return Ok(None);
                }
                (lo, hi)
            };

            let mut root = brent_solve(
                |r| scalar_eval(r).map_or(f64::NAN, |(f, _)| f),
                lo,
                hi,
                1e-14,
                160,
            )
            .map_err(|_| DatedOisError::InvalidValue)?;

            for _ in 0..6 {
                let Some((f, df)) = scalar_eval(root) else {
                    break;
                };
                if f == 0.0 {
                    break;
                }
                if f < 0.0 {
                    lo = lo.max(root);
                } else {
                    hi = hi.min(root);
                }
                let next = root - f / df;
                if next > lo && next < hi && next != root {
                    root = next;
                } else {
                    break;
                }
            }
            root
        };

        let mut val_t = T::zero();
        let mut d1_t = T::zero();
        let mut d2_0 = 0.0;
        for &(df, tau, comp) in active {
            let (g, d1, d2) =
                scalar_coupon_jet(r_star, tau, comp).ok_or(DatedOisError::InvalidValue)?;
            let scale = df * self.notional;
            val_t += scale * g;
            d1_t += scale * d1;
            d2_0 += scale.val() * d2;
        }
        let slope = d1_t.val().abs();
        let tol = 1e-10 * target_0.abs().max(fixed_annuity.val()).max(1.0);
        if slope == 0.0 || (val_t.val() - target_0).abs() > tol {
            return Err(DatedOisError::InvalidValue);
        }
        let inv = 1.0 / slope;
        let lifted = try_ift_lift_1d(
            r_star,
            |_| (val_t - target_cash) * inv,
            d1_t * inv,
            d2_0 * inv,
        )
        .map_err(|_| DatedOisError::InvalidValue)?;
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
            let mut fixed_annuity = T::zero();
            for &(df, tau, _) in &active {
                fixed_annuity += df * (tau * self.notional);
            }
            let payer_sign = if self.side == SwapType::Payer {
                -1.0
            } else {
                1.0
            };
            let target_cash = target_fixed_leg_npv * payer_sign;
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
            let mut fixed_annuity = T::zero();
            for &(df, tau, _) in &active_fixed {
                fixed_annuity += df * (tau * self.notional);
            }
            let fixed_cash =
                self.unit_fixed_cash_from_entitled(&active_fixed, fixed_rate)? * self.notional;

            let mut floating = T::zero();
            let mut spread_annuity = T::zero();
            let mut floating_without_spread = T::zero();
            for c in self.overnight_leg() {
                if dates.entitled(c.payment_date())
                    && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
                {
                    let d = discounting.at(c.payment_date())?;
                    if gearing.val() != 0. || gearing.has_nonzero_derivative_lanes() {
                        let coupon = c.value(market, self.notional, gearing, spread)?;
                        floating += coupon.amount * d;
                        if !self.daily_spread {
                            // The fair external spread is independent of the trial spread.
                            floating_without_spread += ((gearing * coupon.effective_index_rate)
                                * c.accrual_fraction()
                                * self.notional)
                                * d;
                        }
                    } else {
                        let amount = if self.daily_spread {
                            T::zero()
                        } else {
                            spread * (c.accrual_fraction() * self.notional)
                        };
                        floating += amount * d;
                    }
                    spread_annuity += d * c.accrual_fraction() * self.notional;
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
            let npv = (floating - fixed_cash) * sign;
            if ![npv, fixed_cash, floating, fixed_annuity, spread_annuity]
                .iter()
                .all(|v| v.all_lanes_finite())
                || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
                || fair_external_spread.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(DatedOisError::InvalidValue);
            }
            Ok(DatedOisValue {
                fixed_leg_npv: fixed_cash * (-sign),
                overnight_leg_npv: floating * sign,
                npv,
                fixed_annuity,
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
            let cash = self.unit_fixed_cash_from_entitled(&active_fixed, fixed_rate)?;
            if gearing.val() == 0. {
                return Err(DatedOisError::NoParSpread);
            }
            let mut periods = Vec::new();
            for c in self.overnight.iter().filter(|c| {
                dates.entitled(c.payment_date())
                    && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
            }) {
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
