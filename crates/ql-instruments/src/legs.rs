use ql_ad::{Real, SimdReal};
use ql_curves::YieldTermStructure;
use ql_time::{Date, DayCounter};
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResolvedCouponLeg {
    pub payment_dates: Vec<Date>,
    pub accrual_start_dates: Vec<Date>,
    pub accrual_end_dates: Vec<Date>,
    pub fixing_dates: Vec<Date>,
    pub year_fractions: Vec<f64>,
    pub notionals: Vec<f64>,
    pub rates_or_spreads: Vec<f64>,
    pub gearings: Vec<f64>,
    pub payment_times: Vec<f64>,
    pub accrual_start_times: Vec<f64>,
    pub accrual_end_times: Vec<f64>,
    pub day_counter: Option<DayCounter>,
}

/// Compact fixed-rate SoA view used by high-throughput flat-curve valuation.
/// Coupon amounts are materialized once at resolution, so a scenario only
/// loads contiguous cashflows and payment times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixedRateLeg {
    pub cashflows: Vec<f64>,
    pub payment_times: Vec<f64>,
    pub regular_dt: Option<f64>,
}

impl FixedRateLeg {
    pub fn from_resolved(leg: &ResolvedCouponLeg) -> Self {
        let n = leg
            .notionals
            .len()
            .min(leg.year_fractions.len())
            .min(leg.rates_or_spreads.len())
            .min(leg.payment_times.len());
        let cashflows = leg
            .notionals
            .iter()
            .zip(&leg.year_fractions)
            .zip(&leg.rates_or_spreads)
            .take(n)
            .map(|((n, yf), r)| n * yf * r)
            .collect::<Vec<_>>();
        let payment_times = leg
            .payment_times
            .iter()
            .copied()
            .take(n)
            .collect::<Vec<_>>();
        let regular_dt = if payment_times.len() > 1 {
            let dt = payment_times[1] - payment_times[0];
            (dt > 0.0
                && payment_times
                    .windows(2)
                    .all(|w| (w[1] - w[0] - dt).abs() < 1e-14))
            .then_some(dt)
        } else {
            None
        };
        Self {
            cashflows,
            payment_times,
            regular_dt,
        }
    }

    #[inline(always)]
    pub fn npv_simd_flat(&self, rate: f64) -> f64 {
        use core::simd::Simd;
        use core::simd::prelude::SimdFloat;
        let n = self.cashflows.len().min(self.payment_times.len());
        let neg_rate = Simd::<f64, 8>::splat(-rate);
        let mut total = Simd::<f64, 8>::splat(0.0);
        let mut i = 0;
        while i + 8 <= n {
            let cash = Simd::<f64, 8>::from_slice(&self.cashflows[i..i + 8]);
            let times = Simd::<f64, 8>::from_slice(&self.payment_times[i..i + 8]);
            total += cash * SimdReal::exp(times * neg_rate);
            i += 8;
        }
        let mut out = total.reduce_sum();
        while i < n {
            out += self.cashflows[i] * (-rate * self.payment_times[i]).exp();
            i += 1;
        }
        out
    }

    /// Value independent flat-rate scenarios in eight SIMD lanes.
    pub fn npv_simd_flat_batch(&self, rates: &[f64]) -> Vec<f64> {
        use core::simd::Simd;
        let n = self.cashflows.len().min(self.payment_times.len());
        // The serialized spacing is only a hint. Payment times can be edited
        // independently after resolution.
        let spacing = self.regular_dt.filter(|&dt| {
            n > 1
                && dt.is_finite()
                && dt > 0.
                && self.payment_times[..n]
                    .iter()
                    .enumerate()
                    .all(|(i, &t)| dt.mul_add(i as f64, self.payment_times[0]) == t)
        });
        let mut out = vec![0.0; rates.len()];
        for (batch, chunk) in rates.chunks(8).enumerate() {
            let mut rate_arr = [0.0; 8];
            for (lane, rate) in chunk.iter().enumerate() {
                rate_arr[lane] = *rate;
            }
            let neg_rate = -Simd::<f64, 8>::from_array(rate_arr);
            let mut sum = Simd::<f64, 8>::splat(0.0);
            if let Some(dt) = spacing {
                let mut discount = SimdReal::exp(neg_rate * Simd::splat(self.payment_times[0]));
                let q = SimdReal::exp(neg_rate * Simd::splat(dt));
                for &cash in &self.cashflows[..n] {
                    sum += discount * Simd::splat(cash);
                    discount *= q;
                }
            } else {
                for (&cash, &time) in self.cashflows[..n].iter().zip(&self.payment_times[..n]) {
                    sum += SimdReal::exp(neg_rate * Simd::splat(time)) * Simd::splat(cash);
                }
            }
            let values = sum.to_array();
            let start = batch * 8;
            out[start..start + chunk.len()].copy_from_slice(&values[..chunk.len()]);
        }
        out
    }
}

impl ResolvedCouponLeg {
    pub fn is_empty(&self) -> bool {
        self.payment_dates.is_empty()
    }
    pub fn len(&self) -> usize {
        self.payment_dates.len()
    }
    pub(crate) fn cashflow_len(&self) -> usize {
        self.payment_dates
            .len()
            .min(self.payment_times.len())
            .min(self.notionals.len())
            .min(self.year_fractions.len())
            .min(self.rates_or_spreads.len())
    }
    pub(crate) fn entitled_rows(
        &self,
        settlement: Option<Date>,
    ) -> impl Iterator<Item = usize> + '_ {
        (0..self.cashflow_len())
            .filter(move |&i| settlement.is_none_or(|d| self.payment_dates[i] > d))
    }
    pub fn npv_fixed_leg<T: Real>(&self, discount: &impl YieldTermStructure<T>) -> T {
        self.fixed_pv(discount, Some(discount.reference_date()))
    }
    pub(crate) fn fixed_pv<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        settlement: Option<Date>,
    ) -> T {
        let mut x = T::zero();
        for i in self.entitled_rows(settlement) {
            let t = self.payment_times[i];
            x += T::from_f64(self.notionals[i] * self.year_fractions[i] * self.rates_or_spreads[i])
                * discount.discount_factor(t);
        }
        x
    }
    pub fn npv_floating_leg<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        forward: &impl YieldTermStructure<T>,
    ) -> T {
        self.floating_pv(discount, forward, Some(discount.reference_date()), true)
    }
    pub(crate) fn floating_pv<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        forward: &impl YieldTermStructure<T>,
        settlement: Option<Date>,
        quoted_spreads: bool,
    ) -> T {
        let mut x = T::zero();
        self.projected_coupons(discount, forward, settlement, |scale, rate, spread, df| {
            let quoted = if quoted_spreads { spread } else { 0. };
            x += scale * (rate + quoted) * df;
        });
        x
    }

    pub(crate) fn projected_coupons<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        forward: &impl YieldTermStructure<T>,
        settlement: Option<Date>,
        mut add: impl FnMut(T, T, f64, T),
    ) {
        let mut prev_b: Option<(f64, T)> = None;
        for i in self.entitled_rows(settlement) {
            if self.year_fractions[i].abs() < 1e-16 {
                continue;
            }
            let a = self.accrual_start_times.get(i).copied().unwrap_or(0.0);
            let b = self
                .accrual_end_times
                .get(i)
                .copied()
                .unwrap_or(a + self.year_fractions[i]);
            let df_a = match prev_b {
                Some((prev, df)) if (a - prev).abs() == 0.0 => df,
                _ => forward.discount_factor(a),
            };
            let df_b = forward.discount_factor(b);
            prev_b = Some((b, df_b));
            let f = ql_curves::discount_growth(forward, a, df_a, b, df_b) / self.year_fractions[i];
            add(
                T::from_f64(self.notionals[i] * self.year_fractions[i]),
                f * self.gearings.get(i).copied().unwrap_or(1.0),
                self.rates_or_spreads[i],
                discount.discount_factor(self.payment_times[i]),
            );
        }
    }
    pub fn npv_fixed_leg_simd(&self, discount: &impl YieldTermStructure<f64>) -> f64 {
        use core::simd::Simd;
        use core::simd::prelude::SimdFloat;
        let n = self.cashflow_len();
        let ref_date = discount.reference_date();
        let dates = &self.payment_dates[..n];
        if !dates.windows(2).all(|w| w[0] <= w[1]) {
            return self.fixed_pv(discount, Some(ref_date));
        }
        let mut i = dates.partition_point(|&d| d <= ref_date);
        let mut total = Simd::<f64, 8>::splat(0.0);
        while i + 8 <= n {
            let notionals = Simd::<f64, 8>::from_slice(&self.notionals[i..i + 8]);
            let year_fractions = Simd::<f64, 8>::from_slice(&self.year_fractions[i..i + 8]);
            let rates = Simd::<f64, 8>::from_slice(&self.rates_or_spreads[i..i + 8]);
            let discounts = Simd::<f64, 8>::from_array(std::array::from_fn(|lane| {
                discount.discount_factor(self.payment_times[i + lane])
            }));
            total += notionals * year_fractions * rates * discounts;
            i += 8;
        }
        let mut out = total.reduce_sum();
        while i < n {
            out += self.notionals[i]
                * self.year_fractions[i]
                * self.rates_or_spreads[i]
                * discount.discount_factor(self.payment_times[i]);
            i += 1;
        }
        out
    }

    /// SIMD valuation against a flat continuously compounded discount rate.
    pub fn npv_simd_flat(&self, rate: f64) -> f64 {
        use core::simd::Simd;
        use core::simd::prelude::SimdFloat;
        let mut total = Simd::<f64, 8>::splat(0.0);
        let neg_rate = Simd::<f64, 8>::splat(-rate);
        let mut i = 0;
        let n = self.cashflow_len();
        while i + 8 <= n {
            let notionals = Simd::<f64, 8>::from_slice(&self.notionals[i..i + 8]);
            let year_fractions = Simd::<f64, 8>::from_slice(&self.year_fractions[i..i + 8]);
            let rates = Simd::<f64, 8>::from_slice(&self.rates_or_spreads[i..i + 8]);
            let times = Simd::<f64, 8>::from_slice(&self.payment_times[i..i + 8]);
            let cash = notionals * year_fractions * rates;
            total += cash * SimdReal::exp(times * neg_rate);
            i += 8;
        }
        let mut out = total.reduce_sum();
        while i < n {
            out += self.notionals[i]
                * self.year_fractions[i]
                * self.rates_or_spreads[i]
                * (-rate * self.payment_times[i]).exp();
            i += 1;
        }
        out
    }
    pub fn npv_swap_fast_f64(&self, discount: &impl YieldTermStructure<f64>) -> f64 {
        self.npv_fixed_leg(discount)
    }

    pub fn single(
        payment_date: Date,
        payment_time: f64,
        notional: f64,
        rate: f64,
        year_fraction: f64,
    ) -> Self {
        Self {
            payment_dates: vec![payment_date],
            accrual_start_dates: vec![payment_date],
            accrual_end_dates: vec![payment_date],
            fixing_dates: vec![payment_date],
            year_fractions: vec![year_fraction],
            notionals: vec![notional],
            rates_or_spreads: vec![rate],
            gearings: vec![1.0],
            payment_times: vec![payment_time],
            accrual_start_times: vec![payment_time - year_fraction],
            accrual_end_times: vec![payment_time],
            day_counter: None,
        }
    }
}
pub fn npv_swap_fast_f64(leg: &ResolvedCouponLeg, discount: &impl YieldTermStructure<f64>) -> f64 {
    leg.npv_fixed_leg(discount)
}

pub(crate) mod yield_cashflows;
pub use yield_cashflows::*;
