//! Dated cashflow aggregation and linear/PV-invariant pillar bucketing (`ql/cashflows/timebasket.hpp`).

use crate::{DatedFixedBond, ResolvedCouponLeg, ResolvedFixedRateBond, YieldCashflow};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::{sample_moments::OrderedSum, scaled_math::mul_ratio};
use ql_time::{Date, DayCounter};
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TimeBasketError {
    #[error("time basket redistribution requires at least one pillar date")]
    EmptyPillars,
    #[error("pillar dates must be strictly increasing without duplicates")]
    UnsortedOrDuplicatePillars,
    #[error("cashflow amount, scale factor, or discounted value must be finite")]
    NonFiniteAmount,
    #[error("day counter produced non-finite or non-increasing year fractions")]
    InvalidDayCounter,
}

/// Dated payment entry `(payment_date, amount)` convertible into a [`TimeBasket`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedSwapPayment<T: Real = f64> {
    pub payment_date: Date,
    pub amount: T,
}

impl<T: Real> DatedSwapPayment<T> {
    pub fn new(payment_date: Date, amount: T) -> Self {
        Self {
            payment_date,
            amount,
        }
    }
}

/// Trait implemented by dated swap/bond payment entries `(Date, T)`, [`DatedSwapPayment<T>`],
/// and [`YieldCashflow<T>`].
pub trait SwapPaymentEntry<T: Real> {
    fn date_and_amount(&self) -> (Date, T);
}

impl<T: Real> SwapPaymentEntry<T> for (Date, T) {
    #[inline]
    fn date_and_amount(&self) -> (Date, T) {
        *self
    }
}

impl<T: Real> SwapPaymentEntry<T> for DatedSwapPayment<T> {
    #[inline]
    fn date_and_amount(&self) -> (Date, T) {
        (self.payment_date, self.amount)
    }
}

impl<T: Real> SwapPaymentEntry<T> for YieldCashflow<T> {
    #[inline]
    fn date_and_amount(&self) -> (Date, T) {
        (self.payment_date, self.amount)
    }
}

fn validate_pillars(pillars: &[Date], dc: &DayCounter) -> Result<(), TimeBasketError> {
    let &anchor = pillars.first().ok_or(TimeBasketError::EmptyPillars)?;
    if pillars.windows(2).any(|w| w[1] <= w[0]) {
        return Err(TimeBasketError::UnsortedOrDuplicatePillars);
    }
    let mut previous = dc.year_fraction(anchor, anchor, None, None);
    if !previous.is_finite() {
        return Err(TimeBasketError::InvalidDayCounter);
    }
    for w in pillars.windows(2) {
        let t = dc.year_fraction(anchor, w[1], None, None);
        let seg = dc.year_fraction(w[0], w[1], None, None);
        if !seg.is_finite() || seg <= 0.0 || !t.is_finite() || t <= previous {
            return Err(TimeBasketError::InvalidDayCounter);
        }
        previous = t;
    }
    Ok(())
}

fn discount_at<T: Real, C: YieldTermStructure<T> + ?Sized>(
    curve: &C,
    dc: &DayCounter,
    date: Date,
) -> Result<T, TimeBasketError> {
    let origin = curve.reference_date();
    let t = ql_curves::curve_time(dc, origin, date);
    if date < origin || !t.is_finite() || t < 0.0 {
        return Err(TimeBasketError::InvalidDayCounter);
    }
    let df = curve.discount_factor(t);
    (df.all_lanes_finite() && df.val() > 0.0)
        .then_some(df)
        .ok_or(TimeBasketError::NonFiniteAmount)
}

fn bucket_weight(
    left: Date,
    right: Date,
    date: Date,
    dc: &DayCounter,
) -> Result<f64, TimeBasketError> {
    let span = dc.year_fraction(left, right, None, None);
    let num = dc.year_fraction(left, date, None, None);
    if !span.is_finite()
        || span <= 0.0
        || !num.is_finite()
        || num < 0.0
        || num > span + 1e-15 * span.max(1.0)
    {
        return Err(TimeBasketError::InvalidDayCounter);
    }
    Ok((num / span).clamp(0.0, 1.0))
}

/// Ordered map of dated cashflow amounts supporting algebraic combination, QuantLib linear
/// time-weighted pillar redistribution, and curve-consistent PV-preserving redistribution.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeBasket<T: Real = f64> {
    entries: BTreeMap<Date, T>,
}

impl<T: Real> Default for TimeBasket<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Real> TimeBasket<T> {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    pub fn try_from_entries<I>(iter: I) -> Result<Self, TimeBasketError>
    where
        I: IntoIterator<Item = (Date, T)>,
    {
        TapeScope::rollback_on_err(|| {
            let mut totals: BTreeMap<Date, OrderedSum<T>> = BTreeMap::new();
            for (date, amount) in iter {
                if !amount.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                totals.entry(date).or_default().add(amount);
            }
            let mut entries = BTreeMap::new();
            for (date, sum) in totals {
                let amount = sum.value();
                if !amount.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                entries.insert(date, amount);
            }
            Ok(Self { entries })
        })
    }

    pub fn from_swap_payments<P: SwapPaymentEntry<T>>(
        payments: &[P],
    ) -> Result<Self, TimeBasketError> {
        Self::try_from_entries(payments.iter().map(SwapPaymentEntry::date_and_amount))
    }

    pub fn from_coupon_leg(
        leg: &ResolvedCouponLeg,
        settlement: Option<Date>,
    ) -> Result<Self, TimeBasketError> {
        Self::try_from_entries(leg.entitled_rows(settlement).map(|i| {
            let raw = crate::overnight_coupon::scaled_cash(
                leg.rates_or_spreads[i],
                leg.year_fractions[i],
                leg.notionals[i],
            );
            (leg.payment_dates[i], T::from_f64(raw))
        }))
    }

    pub fn from_fixed_rate_bond(
        reference_date: Date,
        dc: &DayCounter,
        bond: &ResolvedFixedRateBond,
    ) -> Result<Self, TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            if !bond.notional.is_finite() || !bond.coupon_rate.is_finite() {
                return Err(TimeBasketError::NonFiniteAmount);
            }
            let freq = bond.frequency.periods_per_year() as f64;
            if !freq.is_finite() || freq <= 0.0 {
                return Err(TimeBasketError::NonFiniteAmount);
            }
            let coupon = mul_ratio(bond.notional, bond.coupon_rate, freq);
            let n = bond.payment_dates.len();
            let mut basket = Self::new();
            for (i, &pay_date) in bond.payment_dates.iter().enumerate() {
                if pay_date <= reference_date {
                    continue;
                }
                let t = dc.year_fraction(reference_date, pay_date, None, None);
                if !t.is_finite() || t < 0.0 {
                    return Err(TimeBasketError::InvalidDayCounter);
                }
                let cf = if i + 1 == n {
                    coupon + bond.notional
                } else {
                    coupon
                };
                if !cf.is_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                basket.insert_add(pay_date, T::from_f64(cf))?;
            }
            Ok(basket)
        })
    }

    pub fn from_dated_fixed_bond(
        settlement: Date,
        bond: &DatedFixedBond,
    ) -> Result<Self, TimeBasketError> {
        let flows = bond
            .entitled_cashflows(settlement)
            .map_err(|_| TimeBasketError::NonFiniteAmount)?;
        Self::try_from_entries(flows.map(|flow| (flow.payment_date, T::from_f64(flow.amount))))
    }

    /// Add `amount` to the bucket on `date` (inserting a new entry when absent).
    pub fn insert_add(&mut self, date: Date, amount: T) -> Result<(), TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            if !amount.all_lanes_finite() {
                return Err(TimeBasketError::NonFiniteAmount);
            }
            match self.entries.get_mut(&date) {
                Some(existing) => {
                    let sum = *existing + amount;
                    if !sum.all_lanes_finite() {
                        return Err(TimeBasketError::NonFiniteAmount);
                    }
                    *existing = sum;
                }
                None => {
                    self.entries.insert(date, amount);
                }
            }
            Ok(())
        })
    }

    pub fn get(&self, date: Date) -> Option<T> {
        self.entries.get(&date).copied()
    }

    pub fn amount_at(&self, date: Date) -> T {
        self.get(date).unwrap_or_else(T::zero)
    }

    pub fn contains_date(&self, date: Date) -> bool {
        self.entries.contains_key(&date)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Date, &T)> {
        self.entries.iter()
    }

    pub fn entries(&self) -> &BTreeMap<Date, T> {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_amount(&self) -> T {
        let mut total = OrderedSum::default();
        for &cash in self.entries.values() {
            total.add(cash);
        }
        total.value()
    }

    pub fn checked_add(&self, other: &Self) -> Result<Self, TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            let mut out = Self::new();
            for (&d, &v) in &self.entries {
                out.insert_add(d, v)?;
            }
            for (&d, &v) in &other.entries {
                out.insert_add(d, v)?;
            }
            Ok(out)
        })
    }

    pub fn checked_sub(&self, other: &Self) -> Result<Self, TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            let mut out = Self::new();
            for (&d, &v) in &self.entries {
                out.insert_add(d, v)?;
            }
            for (&d, &v) in &other.entries {
                out.insert_add(d, -v)?;
            }
            Ok(out)
        })
    }

    pub fn scale(&self, factor: T) -> Result<Self, TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            if !factor.all_lanes_finite() {
                return Err(TimeBasketError::NonFiniteAmount);
            }
            let mut out = Self::new();
            for (&d, &v) in &self.entries {
                let scaled = v * factor;
                if !scaled.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                out.entries.insert(d, scaled);
            }
            Ok(out)
        })
    }

    /// Discounted present value of all basket entries at `curve.reference_date()`.
    pub fn present_value<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        dc: &DayCounter,
    ) -> Result<T, TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            let mut pv = OrderedSum::default();
            for (&date, &amount) in &self.entries {
                if !amount.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                pv.add(amount * discount_at(curve, dc, date)?);
            }
            let pv = pv.value();
            pv.all_lanes_finite()
                .then_some(pv)
                .ok_or(TimeBasketError::NonFiniteAmount)
        })
    }

    /// Redistribute cashflows onto `pillars` using QuantLib's linear year-fraction weights.
    ///
    /// Preserves total undiscounted cashflow. On additive clocks, the
    /// first moment is also conserved for dates inside the pillar range.
    pub fn redistribute(&self, pillars: &[Date], dc: &DayCounter) -> Result<Self, TimeBasketError> {
        self.redistribute_on(pillars, dc, None::<&dyn YieldTermStructure<T>>)
    }

    /// Redistribute discounted present values onto `pillars` using linear `dc` weights,
    /// then convert each bucket back to its pillar-date forward cash equivalent `pv_k / df(pillar_k)`
    /// so total present value under `curve` is preserved identically.
    pub fn pv_redistribute<C: YieldTermStructure<T> + ?Sized>(
        &self,
        pillars: &[Date],
        curve: &C,
        dc: &DayCounter,
    ) -> Result<Self, TimeBasketError> {
        self.redistribute_on(pillars, dc, Some(curve))
    }

    fn redistribute_on<C: YieldTermStructure<T> + ?Sized>(
        &self,
        pillars: &[Date],
        dc: &DayCounter,
        curve: Option<&C>,
    ) -> Result<Self, TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            validate_pillars(pillars, dc)?;
            let discounts = curve
                .map(|c| {
                    pillars
                        .iter()
                        .map(|&p| discount_at(c, dc, p))
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()?;
            let mut buckets = vec![OrderedSum::default(); pillars.len()];
            for (&date, &amount) in &self.entries {
                let source = curve.map(|c| discount_at(c, dc, date)).transpose()?;
                // Exact pillar dates need no conversion. Keep the usual
                // PV ordering when the intermediate discounted cash fits.
                let mut give = |i: usize, weight: f64| {
                    let cash = match (&discounts, source) {
                        (Some(df), Some(d)) if date != pillars[i] => {
                            if (amount.val() * d.val() * weight).is_normal() {
                                amount * d * weight / df[i]
                            } else if (amount.val() * weight).is_normal() {
                                mul_ratio(amount * weight, d, df[i])
                            } else {
                                mul_ratio(amount, d, df[i]) * weight
                            }
                        }
                        _ => amount * weight,
                    };
                    buckets[i].add(cash);
                };
                match pillars.binary_search(&date) {
                    Ok(i) => give(i, 1.),
                    Err(0) => give(0, 1.),
                    Err(i) if i == pillars.len() => give(i - 1, 1.),
                    Err(i) => {
                        let w = bucket_weight(pillars[i - 1], pillars[i], date, dc)?;
                        give(i - 1, 1. - w);
                        give(i, w);
                    }
                }
            }

            let mut entries = BTreeMap::new();
            for (&date, bucket) in pillars.iter().zip(buckets) {
                let cash = bucket.value();
                if !cash.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                entries.insert(date, cash);
            }
            Ok(Self { entries })
        })
    }
}
