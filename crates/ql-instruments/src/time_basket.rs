//! Dated cashflow aggregation and linear/PV-invariant pillar bucketing (`ql/cashflows/timebasket.hpp`).

use crate::{DatedFixedBond, ResolvedCouponLeg, ResolvedFixedRateBond, YieldCashflow};
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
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

fn validate_pillars_and_times(
    pillars: &[Date],
    dc: &DayCounter,
) -> Result<Vec<f64>, TimeBasketError> {
    if pillars.is_empty() {
        return Err(TimeBasketError::EmptyPillars);
    }
    if pillars.windows(2).any(|w| w[1] <= w[0]) {
        return Err(TimeBasketError::UnsortedOrDuplicatePillars);
    }
    let anchor = pillars[0];
    let mut times = Vec::with_capacity(pillars.len());
    for &p in pillars {
        let t = dc.year_fraction(anchor, p, None, None);
        if !t.is_finite() {
            return Err(TimeBasketError::InvalidDayCounter);
        }
        times.push(t);
    }
    for (idx, w) in pillars.windows(2).enumerate() {
        let seg = dc.year_fraction(w[0], w[1], None, None);
        if !seg.is_finite() || seg <= 0.0 || times[idx + 1] <= times[idx] {
            return Err(TimeBasketError::InvalidDayCounter);
        }
    }
    Ok(times)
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
            let mut basket = Self::new();
            for (date, amount) in iter {
                basket.insert_add(date, amount)?;
            }
            Ok(basket)
        })
    }

    pub fn from_swap_payments<P: SwapPaymentEntry<T>>(
        payments: &[P],
    ) -> Result<Self, TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            let mut basket = Self::new();
            for p in payments {
                let (date, amount) = p.date_and_amount();
                basket.insert_add(date, amount)?;
            }
            Ok(basket)
        })
    }

    pub fn from_coupon_leg(
        leg: &ResolvedCouponLeg,
        settlement: Option<Date>,
    ) -> Result<Self, TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            let mut basket = Self::new();
            for i in leg.entitled_rows(settlement) {
                let raw = leg.notionals[i] * leg.year_fractions[i] * leg.rates_or_spreads[i];
                if !raw.is_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                basket.insert_add(leg.payment_dates[i], T::from_f64(raw))?;
            }
            Ok(basket)
        })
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
            let coupon = bond.notional * bond.coupon_rate / freq;
            let n = bond.payment_dates.len();
            let mut basket = Self::new();
            for (i, &pay_date) in bond.payment_dates.iter().enumerate() {
                if pay_date <= reference_date {
                    continue;
                }
                let t = dc.year_fraction(reference_date, pay_date, None, None);
                if !t.is_finite() || t <= 0.0 {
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
        TapeScope::rollback_on_err(|| {
            let flows = bond
                .entitled_cashflows(settlement)
                .map_err(|_| TimeBasketError::NonFiniteAmount)?;
            let mut basket = Self::new();
            for flow in flows {
                if !flow.amount.is_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                basket.insert_add(flow.payment_date, T::from_f64(flow.amount))?;
            }
            Ok(basket)
        })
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
        self.entries.values().copied().fold(T::zero(), |a, b| a + b)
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
            let ref_date = curve.reference_date();
            let mut pv = T::zero();
            for (&date, &amt) in &self.entries {
                if !amt.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                if date < ref_date {
                    return Err(TimeBasketError::InvalidDayCounter);
                }
                let t = dc.year_fraction(ref_date, date, None, None);
                if !t.is_finite() || t < 0.0 {
                    return Err(TimeBasketError::InvalidDayCounter);
                }
                let df = curve.discount_factor(t);
                if !df.all_lanes_finite() || df.val() <= 0.0 {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                pv += amt * df;
            }
            pv.all_lanes_finite()
                .then_some(pv)
                .ok_or(TimeBasketError::NonFiniteAmount)
        })
    }

    /// Redistribute cashflows onto `pillars` using QuantLib's linear year-fraction weights.
    ///
    /// Preserves total undiscounted cashflow across all dates and preserves the `dc`
    /// time-weighted first moment identically for interior dates `pillars[0] <= d <= pillars[last]`.
    pub fn redistribute(&self, pillars: &[Date], dc: &DayCounter) -> Result<Self, TimeBasketError> {
        TapeScope::rollback_on_err(|| {
            let _ = validate_pillars_and_times(pillars, dc)?;
            let mut buckets = vec![T::zero(); pillars.len()];
            let first = pillars[0];
            let last_idx = pillars.len() - 1;
            let last = pillars[last_idx];

            for (&date, &amt) in &self.entries {
                if !amt.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                if date <= first {
                    buckets[0] += amt;
                } else if date >= last {
                    buckets[last_idx] += amt;
                } else {
                    let i = pillars.partition_point(|&p| p <= date) - 1;
                    if date == pillars[i] {
                        buckets[i] += amt;
                    } else {
                        let w = bucket_weight(pillars[i], pillars[i + 1], date, dc)?;
                        buckets[i] += amt * (1.0 - w);
                        buckets[i + 1] += amt * w;
                    }
                }
            }

            let mut out = BTreeMap::new();
            for (&p, val) in pillars.iter().zip(buckets) {
                if !val.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                out.insert(p, val);
            }
            Ok(Self { entries: out })
        })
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
        TapeScope::rollback_on_err(|| {
            let _ = validate_pillars_and_times(pillars, dc)?;
            let ref_date = curve.reference_date();
            let eval_df = |d: Date| -> Result<T, TimeBasketError> {
                if d < ref_date {
                    return Err(TimeBasketError::InvalidDayCounter);
                }
                let t = dc.year_fraction(ref_date, d, None, None);
                if !t.is_finite() || t < 0.0 {
                    return Err(TimeBasketError::InvalidDayCounter);
                }
                let df = curve.discount_factor(t);
                if !df.all_lanes_finite() || df.val() <= 0.0 {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                Ok(df)
            };

            let mut pillar_dfs = Vec::with_capacity(pillars.len());
            for &p in pillars {
                pillar_dfs.push(eval_df(p)?);
            }

            let mut pv_buckets = vec![T::zero(); pillars.len()];
            let first = pillars[0];
            let last_idx = pillars.len() - 1;
            let last = pillars[last_idx];

            for (&date, &amt) in &self.entries {
                if !amt.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                let pv = amt * eval_df(date)?;
                if !pv.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                if date <= first {
                    pv_buckets[0] += pv;
                } else if date >= last {
                    pv_buckets[last_idx] += pv;
                } else {
                    let i = pillars.partition_point(|&p| p <= date) - 1;
                    if date == pillars[i] {
                        pv_buckets[i] += pv;
                    } else {
                        let w = bucket_weight(pillars[i], pillars[i + 1], date, dc)?;
                        pv_buckets[i] += pv * (1.0 - w);
                        pv_buckets[i + 1] += pv * w;
                    }
                }
            }

            let mut out = BTreeMap::new();
            for ((&p, pv_k), df_k) in pillars.iter().zip(pv_buckets).zip(pillar_dfs) {
                let cash_k = pv_k / df_k;
                if !cash_k.all_lanes_finite() {
                    return Err(TimeBasketError::NonFiniteAmount);
                }
                out.insert(p, cash_k);
            }
            Ok(Self { entries: out })
        })
    }
}
