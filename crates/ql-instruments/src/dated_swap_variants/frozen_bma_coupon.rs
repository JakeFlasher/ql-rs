//! Suspended-reset and ratio-triggered structured BMA / SIFMA municipal coupons
//! (e.g. Fannie Mae Universal Debt Facility `31398ACB6` §8).

use super::DatedSwapVariantError;
use crate::{IndexMarket, SwapValuationDates};
use ql_ad::Real;
use ql_curves::{
    BmaIndex, CashflowDiscount, FixingPolicy, IndexFixings, IndexObservation, RateIndex,
    RateIndexError, YieldTermStructure,
};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, TimeError, Weekday};
use std::sync::Arc;

/// Resolved contractual weekly reset calculation period on a [`DatedFrozenBmaCoupon`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrozenBmaReset {
    /// Start of the weekly reset calculation period (`Thursday` adjusted `Following`, or coupon `start`).
    pub active_start: Date,
    /// End of the weekly reset calculation period (next adjusted `Thursday`, capped at coupon `end`).
    pub active_end: Date,
    /// Calendar-day weight (`active_end - active_start`).
    pub days: i32,
    /// Unfrozen SIFMA determination date (preceding `Wednesday` adjusted `Following`).
    pub raw_fixing_date: Date,
    /// Effective SIFMA determination date after applying the suspension-period freeze.
    pub effective_fixing_date: Date,
    /// True when `active_start >= suspension_start` and the reset locks the last pre-suspension fixing.
    pub is_suspended: bool,
    /// Resolved `BmaIndex` observation for `effective_fixing_date`.
    pub observation: IndexObservation,
}

/// Contractual digital ratio-trigger terms (such as Fannie Mae `31398ACB6` §8).
///
/// Pays `coupon_rate` when `unconditional_trigger_cap.is_some_and(|cap| L <= cap)` or
/// `(L > 0 && average_bma <= max_bma_to_trigger_ratio * L)`, and `fallback_rate` otherwise.
#[derive(Clone, Debug, PartialEq)]
pub struct BmaRatioTriggerTerms {
    pub trigger_index: Arc<RateIndex>,
    pub trigger_fixing_date: Date,
    pub unconditional_trigger_cap: Option<f64>,
    pub max_bma_to_trigger_ratio: f64,
    pub coupon_rate: f64,
    pub fallback_rate: f64,
}

impl BmaRatioTriggerTerms {
    pub fn evaluate_annual_rate(
        &self,
        average_bma: f64,
        trigger_rate: f64,
    ) -> Result<f64, DatedSwapVariantError> {
        if !average_bma.is_finite() || !trigger_rate.is_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        let triggered = if self
            .unconditional_trigger_cap
            .is_some_and(|cap| trigger_rate <= cap)
        {
            true
        } else if trigger_rate > 0.0 {
            average_bma <= self.max_bma_to_trigger_ratio * trigger_rate
        } else {
            return Err(DatedSwapVariantError::InvalidValue);
        };
        Ok(if triggered {
            self.coupon_rate
        } else {
            self.fallback_rate
        })
    }
}

/// Payoff rule on a [`DatedFrozenBmaCoupon`].
#[derive(Clone, Debug, PartialEq)]
pub enum FrozenBmaPayoff {
    /// Linear floating coupon paying `gearing * frozen_average_bma + spread`.
    Linear { gearing: f64, spread: f64 },
    /// Nonlinear digital range coupon conditioned on a reference trigger rate $L$ and the
    /// suspended weekly average BMA rate $B$.
    RatioTriggered(BmaRatioTriggerTerms),
}

/// Discrete state in a payment-measure ($T_{\text{pay}}$-forward) joint scenario law for
/// $(L, B_{\text{unfixed}})$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BmaTriggerJointState {
    pub probability: f64,
    pub trigger_rate: f64,
    pub unfixed_bma_rate: f64,
}

/// Evaluated rate and cash amount of a [`DatedFrozenBmaCoupon`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrozenBmaCouponValue<T: Real = f64> {
    pub average_bma_rate: T,
    pub rate: T,
    pub amount: T,
}

/// Structured weekly BMA / SIFMA coupon with contractual end-of-period reset suspension
/// (`suspension_business_days`) and linear or ratio-triggered digital payoff.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedFrozenBmaCoupon {
    index: BmaIndex,
    start: Date,
    end: Date,
    payment: Date,
    notional: f64,
    coupon_dc: DayCounter,
    reference: (Date, Date),
    accrual: f64,
    total_days: i32,
    suspension_business_days: u32,
    suspension_start: Date,
    last_pre_suspension_fixing: Date,
    resets: Vec<FrozenBmaReset>,
    payoff: FrozenBmaPayoff,
}

impl DatedFrozenBmaCoupon {
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        index: BmaIndex,
        start: Date,
        end: Date,
        payment: Date,
        notional: f64,
        coupon_dc: DayCounter,
        reference: Option<(Date, Date)>,
        suspension_business_days: u32,
        payoff: FrozenBmaPayoff,
    ) -> Result<Self, DatedSwapVariantError> {
        let reference = reference.unwrap_or((start, end));
        if start >= end
            || payment < end
            || reference.0 >= reference.1
            || !notional.is_finite()
            || notional <= 0.0
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let accrual = coupon_dc.year_fraction(start, end, Some(reference.0), Some(reference.1));
        if !accrual.is_finite() || accrual <= 0.0 {
            return Err(DatedSwapVariantError::InvalidTerms);
        }

        match &payoff {
            FrozenBmaPayoff::Linear { gearing, spread } => {
                if !gearing.is_finite() || !spread.is_finite() || *gearing == 0.0 {
                    return Err(DatedSwapVariantError::InvalidTerms);
                }
            }
            FrozenBmaPayoff::RatioTriggered(terms) => {
                if !terms.max_bma_to_trigger_ratio.is_finite()
                    || terms.max_bma_to_trigger_ratio < 0.0
                    || !terms.coupon_rate.is_finite()
                    || !terms.fallback_rate.is_finite()
                    || terms
                        .unconditional_trigger_cap
                        .is_some_and(|c| !c.is_finite())
                {
                    return Err(DatedSwapVariantError::InvalidTerms);
                }
                if !terms
                    .trigger_index
                    .is_valid_fixing_date(terms.trigger_fixing_date)
                {
                    return Err(RateIndexError::InvalidFixingDate(terms.trigger_fixing_date).into());
                }
            }
        }

        let cal = index.fixing_calendar();
        let suspension_start = if suspension_business_days == 0 {
            end
        } else {
            let back = -i32::try_from(suspension_business_days)
                .map_err(|_| DatedSwapVariantError::InvalidTerms)?;
            let cutoff = cal.try_advance(
                end,
                Period::Days(back),
                BusinessDayConvention::Preceding,
                false,
            )?;
            if cutoff <= start {
                return Err(DatedSwapVariantError::InvalidTerms);
            }
            cutoff
        };

        let back_to_thu = match start.weekday() {
            Weekday::Thursday => 0,
            Weekday::Friday => 1,
            Weekday::Saturday => 2,
            Weekday::Sunday => 3,
            Weekday::Monday => 4,
            Weekday::Tuesday => 5,
            Weekday::Wednesday => 6,
        };
        let mut raw_thu = Date::from_days(
            start
                .days()
                .checked_sub(back_to_thu + 7)
                .ok_or(TimeError::OutOfRange)?,
        );

        let mut total_days = 0_i32;
        let mut last_pre_fix: Option<Date> = None;
        let mut resets = Vec::new();

        while raw_thu < end {
            let cur_thu = raw_thu;
            let next_raw_thu =
                Date::from_days(cur_thu.days().checked_add(7).ok_or(TimeError::OutOfRange)?);
            raw_thu = next_raw_thu;

            let r_start = cal.try_adjust(cur_thu, BusinessDayConvention::Following)?;
            if r_start >= end {
                break;
            }
            let r_end = cal.try_adjust(next_raw_thu, BusinessDayConvention::Following)?;
            if r_end <= start {
                continue;
            }
            let active_start = r_start.max(start);
            let active_end = r_end.min(end);
            let span_days = active_end.days() - active_start.days();
            if span_days <= 0 {
                return Err(DatedSwapVariantError::InvalidTerms);
            }

            let raw_wed =
                Date::from_days(cur_thu.days().checked_sub(1).ok_or(TimeError::OutOfRange)?);
            let raw_fix = cal.try_adjust(raw_wed, BusinessDayConvention::Following)?;

            let is_suspended = suspension_business_days > 0 && active_start >= suspension_start;
            if !is_suspended {
                last_pre_fix = Some(raw_fix);
            }
            let effective_fix = if is_suspended {
                last_pre_fix.ok_or(DatedSwapVariantError::InvalidTerms)?
            } else {
                raw_fix
            };
            let observation = index.resolve(effective_fix)?;
            resets.push(FrozenBmaReset {
                active_start,
                active_end,
                days: span_days,
                raw_fixing_date: raw_fix,
                effective_fixing_date: effective_fix,
                is_suspended,
                observation,
            });
            total_days += span_days;
        }

        let expected_days = end.days() - start.days();
        let last_pre_suspension_fixing = last_pre_fix.ok_or(DatedSwapVariantError::InvalidTerms)?;
        if total_days != expected_days || resets.is_empty() {
            return Err(DatedSwapVariantError::InvalidTerms);
        }

        Ok(Self {
            index,
            start,
            end,
            payment,
            notional,
            coupon_dc,
            reference,
            accrual,
            total_days: expected_days,
            suspension_business_days,
            suspension_start,
            last_pre_suspension_fixing,
            resets,
            payoff,
        })
    }

    pub fn index(&self) -> &BmaIndex {
        &self.index
    }
    pub fn accrual_start(&self) -> Date {
        self.start
    }
    pub fn accrual_end(&self) -> Date {
        self.end
    }
    pub fn payment_date(&self) -> Date {
        self.payment
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.accrual
    }
    pub fn suspension_business_days(&self) -> u32 {
        self.suspension_business_days
    }
    pub fn suspension_start(&self) -> Date {
        self.suspension_start
    }
    pub fn last_pre_suspension_fixing_date(&self) -> Date {
        self.last_pre_suspension_fixing
    }
    pub fn resets(&self) -> &[FrozenBmaReset] {
        &self.resets
    }
    pub fn payoff(&self) -> &FrozenBmaPayoff {
        &self.payoff
    }

    /// Suspended day-weighted average BMA rate evaluated from historical fixings and
    /// `bma_market.forward` for any unfixed pre-suspension resets.
    pub fn frozen_average_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        bma_market: &IndexMarket<'_, C>,
    ) -> Result<T, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.index.as_rate_index() != bma_market.history.index() {
                return Err(RateIndexError::WrongHistory.into());
            }
            let mut weighted_sum = T::zero();
            for r in &self.resets {
                let f = self.index.fixing(
                    r.effective_fixing_date,
                    bma_market.as_of,
                    bma_market.policy,
                    bma_market.history,
                    bma_market.forward,
                    bma_market.curve_clock,
                )?;
                weighted_sum += f * (r.days as f64);
            }
            let avg = weighted_sum / (self.total_days as f64);
            avg.all_lanes_finite()
                .then_some(avg)
                .ok_or(DatedSwapVariantError::InvalidValue)
        })
    }

    /// Evaluate realized historical coupon rate and cash amount when all effective fixings
    /// are observed as of `as_of`. Returns [`DatedSwapVariantError::MissingJointLaw`] if a
    /// nonlinear triggered coupon still has unfixed future observations.
    pub fn realized_value(
        &self,
        as_of: Date,
        bma_history: &IndexFixings,
        bma_policy: FixingPolicy,
        trigger_history: Option<(&IndexFixings, FixingPolicy)>,
    ) -> Result<FrozenBmaCouponValue<f64>, DatedSwapVariantError> {
        if self.index.as_rate_index() != bma_history.index() {
            return Err(RateIndexError::WrongHistory.into());
        }
        let mut weighted_sum = 0.0_f64;
        for r in &self.resets {
            let Some(h) = self.index.historical_fixing(
                r.effective_fixing_date,
                as_of,
                bma_policy,
                bma_history,
            )?
            else {
                return match &self.payoff {
                    FrozenBmaPayoff::Linear { .. } => {
                        Err(RateIndexError::MissingFixing(r.effective_fixing_date).into())
                    }
                    FrozenBmaPayoff::RatioTriggered(_) => {
                        Err(DatedSwapVariantError::MissingJointLaw)
                    }
                };
            };
            weighted_sum += h * (r.days as f64);
        }
        let average_bma_rate = weighted_sum / (self.total_days as f64);
        let rate = match &self.payoff {
            FrozenBmaPayoff::Linear { gearing, spread } => gearing * average_bma_rate + spread,
            FrozenBmaPayoff::RatioTriggered(terms) => {
                let (th, tp) = trigger_history.ok_or(DatedSwapVariantError::InvalidTerms)?;
                let Some(l) = terms.trigger_index.historical_fixing(
                    terms.trigger_fixing_date,
                    as_of,
                    tp,
                    th,
                )?
                else {
                    return Err(DatedSwapVariantError::MissingJointLaw);
                };
                terms.evaluate_annual_rate(average_bma_rate, l)?
            }
        };
        let amount = rate * self.accrual * self.notional;
        if !average_bma_rate.is_finite() || !rate.is_finite() || !amount.is_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        Ok(FrozenBmaCouponValue {
            average_bma_rate,
            rate,
            amount,
        })
    }

    /// Evaluate the coupon from marginal index markets.
    ///
    /// - Linear frozen-average coupons project unfixed pre-suspension resets from `bma_market`.
    /// - Nonlinear triggered coupons succeed when all effective observations are historically
    ///   fixed as of `as_of`, and return [`DatedSwapVariantError::MissingJointLaw`] whenever
    ///   future stochastic observations remain (since marginal curves do not determine the
    ///   joint trigger probability).
    pub fn value_from_marginal_markets<
        T: Real,
        FB: YieldTermStructure<T> + ?Sized,
        FT: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        bma_market: &IndexMarket<'_, FB>,
        trigger_market: Option<&IndexMarket<'_, FT>>,
    ) -> Result<FrozenBmaCouponValue<T>, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| match &self.payoff {
            FrozenBmaPayoff::Linear { gearing, spread } => {
                let average_bma_rate = self.frozen_average_rate(bma_market)?;
                let rate = T::from_f64(*gearing).mul_add(average_bma_rate, T::from_f64(*spread));
                let amount = rate * self.accrual * self.notional;
                if !rate.all_lanes_finite() || !amount.all_lanes_finite() {
                    return Err(DatedSwapVariantError::InvalidValue);
                }
                Ok(FrozenBmaCouponValue {
                    average_bma_rate,
                    rate,
                    amount,
                })
            }
            FrozenBmaPayoff::RatioTriggered(terms) => {
                let tm = trigger_market.ok_or(DatedSwapVariantError::InvalidTerms)?;
                if terms.trigger_index.as_ref() != tm.history.index() {
                    return Err(RateIndexError::WrongHistory.into());
                }
                if tm.as_of != bma_market.as_of {
                    return Err(DatedSwapVariantError::InvalidTerms);
                }
                let realized = self.realized_value(
                    bma_market.as_of,
                    bma_market.history,
                    bma_market.policy,
                    Some((tm.history, tm.policy)),
                )?;
                Ok(FrozenBmaCouponValue {
                    average_bma_rate: T::from_f64(realized.average_bma_rate),
                    rate: T::from_f64(realized.rate),
                    amount: T::from_f64(realized.amount),
                })
            }
        })
    }

    /// Expected undiscounted cash amount under an explicit payment-measure ($T_{\text{pay}}$-forward)
    /// joint scenario law `states`, combining any already-observed historical prefix with the
    /// joint scenario law over remaining unfixed observations.
    pub fn expected_value_with_joint_law(
        &self,
        as_of: Date,
        bma_history: &IndexFixings,
        bma_policy: FixingPolicy,
        trigger_history: Option<(&IndexFixings, FixingPolicy)>,
        states: &[BmaTriggerJointState],
    ) -> Result<FrozenBmaCouponValue<f64>, DatedSwapVariantError> {
        if self.index.as_rate_index() != bma_history.index() {
            return Err(RateIndexError::WrongHistory.into());
        }
        if states.is_empty() {
            return Err(DatedSwapVariantError::MissingJointLaw);
        }
        let mut prob_sum = 0.0_f64;
        for s in states {
            if !s.probability.is_finite()
                || s.probability < 0.0
                || !s.trigger_rate.is_finite()
                || !s.unfixed_bma_rate.is_finite()
            {
                return Err(DatedSwapVariantError::InvalidValue);
            }
            prob_sum += s.probability;
        }
        if !prob_sum.is_finite() || (prob_sum - 1.0).abs() > 1e-12 {
            return Err(DatedSwapVariantError::InvalidValue);
        }

        let mut known_weighted = 0.0_f64;
        let mut unfixed_days = 0_i32;
        for r in &self.resets {
            if let Some(h) = self.index.historical_fixing(
                r.effective_fixing_date,
                as_of,
                bma_policy,
                bma_history,
            )? {
                known_weighted += h * (r.days as f64);
            } else {
                unfixed_days += r.days;
            }
        }

        let fixed_trigger = match &self.payoff {
            FrozenBmaPayoff::Linear { .. } => None,
            FrozenBmaPayoff::RatioTriggered(terms) => {
                let (th, tp) = trigger_history.ok_or(DatedSwapVariantError::InvalidTerms)?;
                terms
                    .trigger_index
                    .historical_fixing(terms.trigger_fixing_date, as_of, tp, th)?
            }
        };

        let mut exp_avg = 0.0_f64;
        let mut exp_rate = 0.0_f64;
        for s in states {
            let avg_bma = (known_weighted + (unfixed_days as f64) * s.unfixed_bma_rate)
                / (self.total_days as f64);
            let trig = fixed_trigger.unwrap_or(s.trigger_rate);
            let rate = match &self.payoff {
                FrozenBmaPayoff::Linear { gearing, spread } => gearing * avg_bma + spread,
                FrozenBmaPayoff::RatioTriggered(terms) => {
                    terms.evaluate_annual_rate(avg_bma, trig)?
                }
            };
            exp_avg += s.probability * avg_bma;
            exp_rate += s.probability * rate;
        }
        let amount = exp_rate * self.accrual * self.notional;
        if !exp_avg.is_finite() || !exp_rate.is_finite() || !amount.is_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        Ok(FrozenBmaCouponValue {
            average_bma_rate: exp_avg,
            rate: exp_rate,
            amount,
        })
    }

    /// Present value of [`Self::expected_value_with_joint_law`] discounted on `discount`.
    #[allow(clippy::too_many_arguments)]
    pub fn pv_with_joint_law<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        bma_history: &IndexFixings,
        bma_policy: FixingPolicy,
        trigger_history: Option<(&IndexFixings, FixingPolicy)>,
        states: &[BmaTriggerJointState],
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<T, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(DatedSwapVariantError::InvalidTerms);
            }
            if !dates.entitled(self.payment) {
                return Ok(T::zero());
            }
            let expected = self.expected_value_with_joint_law(
                as_of,
                bma_history,
                bma_policy,
                trigger_history,
                states,
            )?;
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let pv = disc.at(self.payment)? * expected.amount;
            pv.all_lanes_finite()
                .then_some(pv)
                .ok_or(DatedSwapVariantError::InvalidValue)
        })
    }
}
