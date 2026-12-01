//! Core fixed-rate, floating-rate, zero-coupon, step-up, callable, and curve/immunization bond analytics.

use super::brc_log_price_ratio;
use ql_ad::{Dual, Dual2, Real, ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::{brent_solve, newton_solve, norm_cdf};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    ScheduleBuilder,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondRiskProfile {
    pub dirty_price: f64,
    pub modified_duration: f64,
    pub convexity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwoBondImmunizationReport {
    pub weight_bond_1: f64,
    pub weight_bond_2: f64,
    pub notional_units_1: f64,
    pub notional_units_2: f64,
    pub portfolio_modified_duration: f64,
    pub portfolio_convexity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThreeBondImmunizationReport {
    pub weights: [f64; 3],
    pub notional_units: [f64; 3],
    pub portfolio_modified_duration: f64,
    pub portfolio_convexity: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeyRateHedgeInstrumentSpec {
    pub dirty_price: f64,
    pub key_rate_durations: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeyRateHedgeReport {
    pub market_value_weights: Vec<f64>,
    pub bond_units: Vec<f64>,
    pub total_bond_market_value: f64,
    pub cash_overlay: f64,
    pub residual_key_rate_durations: Vec<f64>,
    pub max_abs_krd_residual: f64,
}

/// Solve a square multi-tenor key-rate-duration hedge with a cash overlay.
/// The fixed stack workspace deliberately bounds the supported tenor count so
/// the solver remains allocation-free and deterministic in risk runs.
pub fn solve_key_rate_duration_hedge(
    target_present_value: f64,
    target_key_rate_durations: &[f64],
    instruments: &[KeyRateHedgeInstrumentSpec],
) -> Option<KeyRateHedgeReport> {
    let k = target_key_rate_durations.len();
    if !target_present_value.is_finite()
        || target_present_value <= 0.0
        || !(1..=8).contains(&k)
        || instruments.len() != k
        || target_key_rate_durations
            .iter()
            .any(|value| !value.is_finite())
        || instruments.iter().any(|instrument| {
            !instrument.dirty_price.is_finite()
                || instrument.dirty_price <= 0.0
                || instrument.key_rate_durations.len() != k
                || instrument
                    .key_rate_durations
                    .iter()
                    .any(|value| !value.is_finite())
        })
    {
        return None;
    }
    let mut matrix = [[0.0_f64; 8]; 8];
    let mut rhs = [0.0_f64; 8];
    let mut row = 0;
    while row < k {
        rhs[row] = target_key_rate_durations[row];
        let mut column = 0;
        while column < k {
            matrix[row][column] = instruments[column].key_rate_durations[row];
            column += 1;
        }
        row += 1;
    }
    let mut column = 0;
    while column < k {
        let mut pivot_row = column;
        let mut candidate = column + 1;
        while candidate < k {
            if matrix[candidate][column].abs() > matrix[pivot_row][column].abs() {
                pivot_row = candidate;
            }
            candidate += 1;
        }
        if !matrix[pivot_row][column].is_finite() || matrix[pivot_row][column].abs() <= 1e-12 {
            return None;
        }
        if pivot_row != column {
            matrix.swap(pivot_row, column);
            rhs.swap(pivot_row, column);
        }
        let pivot = matrix[column][column];
        let mut eliminate_row = column + 1;
        while eliminate_row < k {
            let factor = matrix[eliminate_row][column] / pivot;
            if !factor.is_finite() {
                return None;
            }
            matrix[eliminate_row][column] = 0.0;
            let mut eliminate_column = column + 1;
            while eliminate_column < k {
                matrix[eliminate_row][eliminate_column] -=
                    factor * matrix[column][eliminate_column];
                eliminate_column += 1;
            }
            rhs[eliminate_row] -= factor * rhs[column];
            eliminate_row += 1;
        }
        column += 1;
    }
    let mut weights = vec![0.0; k];
    let mut reverse = k;
    while reverse > 0 {
        let index = reverse - 1;
        let mut value = rhs[index];
        let mut next = index + 1;
        while next < k {
            value -= matrix[index][next] * weights[next];
            next += 1;
        }
        let diagonal = matrix[index][index];
        if !diagonal.is_finite() || diagonal.abs() <= 1e-12 {
            return None;
        }
        weights[index] = value / diagonal;
        if !weights[index].is_finite() {
            return None;
        }
        reverse -= 1;
    }
    let bond_units: Vec<f64> = weights
        .iter()
        .zip(instruments.iter())
        .map(|(weight, instrument)| weight * target_present_value / instrument.dirty_price)
        .collect();
    let total_bond_market_value = weights.iter().sum::<f64>() * target_present_value;
    let cash_overlay = target_present_value - total_bond_market_value;
    let residual_key_rate_durations: Vec<f64> = (0..k)
        .map(|index| {
            weights
                .iter()
                .enumerate()
                .map(|(instrument_index, weight)| {
                    weight * instruments[instrument_index].key_rate_durations[index]
                })
                .sum::<f64>()
                - target_key_rate_durations[index]
        })
        .collect();
    let max_abs_krd_residual = residual_key_rate_durations
        .iter()
        .map(|residual| residual.abs())
        .fold(0.0, f64::max);
    if bond_units
        .iter()
        .chain([total_bond_market_value, cash_overlay, max_abs_krd_residual].iter())
        .any(|value| !value.is_finite())
    {
        return None;
    }
    Some(KeyRateHedgeReport {
        market_value_weights: weights,
        bond_units,
        total_bond_market_value,
        cash_overlay,
        residual_key_rate_durations,
        max_abs_krd_residual,
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CashflowMatchingBondSpec {
    pub dirty_price: f64,
    pub period_cashflows: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DedicatedCashflowMatchReport {
    pub bond_units: Vec<f64>,
    pub total_portfolio_cost: f64,
    pub matched_cashflows: Vec<f64>,
    pub max_abs_cashflow_mismatch: f64,
}

/// Solve the exact upper-triangular dedication system by backward
/// substitution.  Bonds are ordered by maturity and may pay coupons before
/// their diagonal maturity cashflow, but never after it.
pub fn solve_dedicated_cashflow_matching(
    liability_cashflows: &[f64],
    bonds: &[CashflowMatchingBondSpec],
) -> Option<DedicatedCashflowMatchReport> {
    let m = liability_cashflows.len();
    if !(1..=16).contains(&m)
        || bonds.len() != m
        || liability_cashflows
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        || liability_cashflows.iter().all(|value| *value <= 0.0)
        || bonds.iter().enumerate().any(|(index, bond)| {
            !bond.dirty_price.is_finite()
                || bond.dirty_price <= 0.0
                || bond.period_cashflows.len() != m
                || bond
                    .period_cashflows
                    .iter()
                    .any(|value| !value.is_finite() || *value < 0.0)
                || bond.period_cashflows[index] <= 1e-12
                || bond.period_cashflows[index + 1..]
                    .iter()
                    .any(|value| value.abs() > 1e-12)
        })
    {
        return None;
    }
    let mut units = vec![0.0; m];
    let mut reverse = m;
    while reverse > 0 {
        let index = reverse - 1;
        let mut residual = liability_cashflows[index];
        let mut later = index + 1;
        while later < m {
            residual -= bonds[later].period_cashflows[index] * units[later];
            later += 1;
        }
        let diagonal = bonds[index].period_cashflows[index];
        let quantity = residual / diagonal;
        if !quantity.is_finite() || quantity < -1e-12 {
            return None;
        }
        units[index] = if quantity < 0.0 { 0.0 } else { quantity };
        reverse -= 1;
    }
    let matched_cashflows: Vec<f64> = (0..m)
        .map(|period| {
            bonds
                .iter()
                .zip(units.iter())
                .map(|(bond, quantity)| bond.period_cashflows[period] * quantity)
                .sum::<f64>()
        })
        .collect();
    let total_portfolio_cost = bonds
        .iter()
        .zip(units.iter())
        .map(|(bond, quantity)| bond.dirty_price * quantity)
        .sum::<f64>();
    let max_abs_cashflow_mismatch = matched_cashflows
        .iter()
        .zip(liability_cashflows.iter())
        .map(|(matched, liability)| (matched - liability).abs())
        .fold(0.0, f64::max);
    if units
        .iter()
        .chain(matched_cashflows.iter())
        .chain([total_portfolio_cost, max_abs_cashflow_mismatch].iter())
        .any(|value| !value.is_finite())
    {
        return None;
    }
    Some(DedicatedCashflowMatchReport {
        bond_units: units,
        total_portfolio_cost,
        matched_cashflows,
        max_abs_cashflow_mismatch,
    })
}

#[inline]
fn determinant_3x3(matrix: [[f64; 3]; 3]) -> f64 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

pub fn solve_two_bond_duration_immunization(
    bond_1: BondRiskProfile,
    bond_2: BondRiskProfile,
    target_pv: f64,
    target_modified_duration: f64,
) -> Option<TwoBondImmunizationReport> {
    let finite_profile = |bond: BondRiskProfile| {
        bond.dirty_price.is_finite()
            && bond.modified_duration.is_finite()
            && bond.convexity.is_finite()
    };
    if !finite_profile(bond_1)
        || !finite_profile(bond_2)
        || !target_pv.is_finite()
        || !target_modified_duration.is_finite()
        || target_pv <= 0.0
        || bond_1.dirty_price <= 0.0
        || bond_2.dirty_price <= 0.0
    {
        return None;
    }
    let duration_difference = bond_1.modified_duration - bond_2.modified_duration;
    if duration_difference.abs() <= 1e-12 {
        return None;
    }
    let weight_bond_1 = (target_modified_duration - bond_2.modified_duration) / duration_difference;
    let weight_bond_2 = 1.0 - weight_bond_1;
    let notional_units_1 = weight_bond_1 * target_pv / bond_1.dirty_price;
    let notional_units_2 = weight_bond_2 * target_pv / bond_2.dirty_price;
    let portfolio_modified_duration =
        weight_bond_1 * bond_1.modified_duration + weight_bond_2 * bond_2.modified_duration;
    let portfolio_convexity = weight_bond_1 * bond_1.convexity + weight_bond_2 * bond_2.convexity;
    let report = TwoBondImmunizationReport {
        weight_bond_1,
        weight_bond_2,
        notional_units_1,
        notional_units_2,
        portfolio_modified_duration,
        portfolio_convexity,
    };
    if [
        report.weight_bond_1,
        report.weight_bond_2,
        report.notional_units_1,
        report.notional_units_2,
        report.portfolio_modified_duration,
        report.portfolio_convexity,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        Some(report)
    } else {
        None
    }
}

pub fn solve_three_bond_duration_convexity_immunization(
    bonds: [BondRiskProfile; 3],
    target_pv: f64,
    target_modified_duration: f64,
    target_convexity: f64,
) -> Option<ThreeBondImmunizationReport> {
    if bonds.iter().any(|bond| {
        !bond.dirty_price.is_finite()
            || !bond.modified_duration.is_finite()
            || !bond.convexity.is_finite()
            || bond.dirty_price <= 0.0
    }) || !target_pv.is_finite()
        || !target_modified_duration.is_finite()
        || !target_convexity.is_finite()
        || target_pv <= 0.0
    {
        return None;
    }
    let matrix = [
        [1.0, 1.0, 1.0],
        [
            bonds[0].modified_duration,
            bonds[1].modified_duration,
            bonds[2].modified_duration,
        ],
        [bonds[0].convexity, bonds[1].convexity, bonds[2].convexity],
    ];
    let determinant = determinant_3x3(matrix);
    if !determinant.is_finite() || determinant.abs() <= 1e-12 {
        return None;
    }
    let rhs = [1.0, target_modified_duration, target_convexity];
    let mut weights = [0.0; 3];
    for column in 0..3 {
        let mut replaced = matrix;
        for row in 0..3 {
            replaced[row][column] = rhs[row];
        }
        weights[column] = determinant_3x3(replaced) / determinant;
    }
    let mut notional_units = [0.0; 3];
    for (index, bond) in bonds.iter().enumerate() {
        notional_units[index] = weights[index] * target_pv / bond.dirty_price;
    }
    let portfolio_modified_duration = weights
        .iter()
        .zip(bonds.iter())
        .map(|(weight, bond)| weight * bond.modified_duration)
        .sum();
    let portfolio_convexity = weights
        .iter()
        .zip(bonds.iter())
        .map(|(weight, bond)| weight * bond.convexity)
        .sum();
    let report = ThreeBondImmunizationReport {
        weights,
        notional_units,
        portfolio_modified_duration,
        portfolio_convexity,
    };
    if report
        .weights
        .iter()
        .chain(report.notional_units.iter())
        .all(|value| value.is_finite())
        && report.portfolio_modified_duration.is_finite()
        && report.portfolio_convexity.is_finite()
    {
        Some(report)
    } else {
        None
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FloatingRateBondSpec {
    pub effective_date: Date,
    pub maturity_date: Date,
    pub gearing: f64,
    pub spread: f64,
    pub cap: Option<f64>,
    pub floor: Option<f64>,
    pub frequency: Frequency,
    pub notional: f64,
    pub calendar: Arc<BitsetCalendar>,
    pub bdc: BusinessDayConvention,
    pub day_counter: DayCounter,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedFloatingRateBond {
    pub settlement_date: Date,
    pub maturity_date: Date,
    pub gearing: f64,
    pub spread: f64,
    pub cap: Option<f64>,
    pub floor: Option<f64>,
    pub frequency: Frequency,
    pub notional: f64,
    pub accrual_start_times: Vec<f64>,
    pub payment_times: Vec<f64>,
    pub year_fractions: Vec<f64>,
    pub accrual_start_dates: Vec<Date>,
    pub accrual_end_dates: Vec<Date>,
    pub payment_dates: Vec<Date>,
    pub day_counter: DayCounter,
}

impl FloatingRateBondSpec {
    pub fn resolve(self, settlement_date: Date) -> ResolvedFloatingRateBond {
        let schedule = ScheduleBuilder::new(
            self.effective_date,
            self.maturity_date,
            Period::from(self.frequency),
            self.calendar,
        )
        .convention(self.bdc)
        .rule(DateGenerationRule::Forward)
        .build();
        let n = schedule.dates.len().saturating_sub(1);
        let mut accrual_start_times = Vec::with_capacity(n);
        let mut payment_times = Vec::with_capacity(n);
        let mut year_fractions = Vec::with_capacity(n);
        let mut accrual_start_dates = Vec::with_capacity(n);
        let mut accrual_end_dates = Vec::with_capacity(n);
        for dates in schedule.dates.windows(2) {
            let (start, end) = (dates[0], dates[1]);
            accrual_start_times.push(self.day_counter.year_fraction(
                settlement_date,
                start,
                None,
                None,
            ));
            payment_times.push(
                self.day_counter
                    .year_fraction(settlement_date, end, None, None),
            );
            year_fractions.push(
                self.day_counter
                    .year_fraction(start, end, Some(start), Some(end)),
            );
            accrual_start_dates.push(start);
            accrual_end_dates.push(end);
        }
        ResolvedFloatingRateBond {
            settlement_date,
            maturity_date: self.maturity_date,
            gearing: self.gearing,
            spread: self.spread,
            cap: self.cap,
            floor: self.floor,
            frequency: self.frequency,
            notional: self.notional,
            accrual_start_times,
            payment_times,
            year_fractions,
            accrual_start_dates,
            payment_dates: accrual_end_dates.clone(),
            accrual_end_dates,
            day_counter: self.day_counter,
        }
    }
}

impl ResolvedFloatingRateBond {
    /// Project a simply compounded coupon. For an already-started period the
    /// remaining forward is used; historical fixings are not inferred.
    pub fn coupon_rate<T: Real>(
        &self,
        forward_curve: &impl YieldTermStructure<T>,
        period_index: usize,
    ) -> T {
        let start = self.accrual_start_times[period_index];
        let end = self.payment_times[period_index];
        let start = if start < 0.0 && end > 0.0 { 0.0 } else { start };
        let forward = (forward_curve.discount_factor(start) / forward_curve.discount_factor(end)
            - T::one())
            / self.year_fractions[period_index];
        let mut rate = forward * self.gearing + T::from_f64(self.spread);
        if let Some(floor) = self.floor {
            rate = rate.max_val(T::from_f64(floor));
        }
        if let Some(cap) = self.cap {
            rate = rate.min_val(T::from_f64(cap));
        }
        rate
    }

    pub fn accrued_interest<T: Real>(
        &self,
        settlement: Date,
        forward_curve: &impl YieldTermStructure<T>,
    ) -> T {
        for (i, (&start, &end)) in self
            .accrual_start_dates
            .iter()
            .zip(&self.accrual_end_dates)
            .enumerate()
        {
            if start <= settlement && settlement < end {
                let accrued_fraction =
                    self.day_counter
                        .year_fraction(start, settlement, Some(start), Some(end));
                return T::from_f64(self.notional)
                    * self.coupon_rate(forward_curve, i)
                    * accrued_fraction;
            }
        }
        T::zero()
    }

    fn cashflow_at<T: Real>(&self, forward_curve: &impl YieldTermStructure<T>, i: usize) -> T {
        let coupon = T::from_f64(self.notional)
            * self.coupon_rate(forward_curve, i)
            * self.year_fractions[i];
        if i + 1 == self.payment_times.len() {
            coupon + T::from_f64(self.notional)
        } else {
            coupon
        }
    }

    pub fn dirty_price_from_curves<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        forward_curve: &impl YieldTermStructure<T>,
        discount_margin: T,
    ) -> T {
        self.payment_times
            .iter()
            .enumerate()
            .filter(|(_, t)| **t > 0.0)
            .fold(T::zero(), |price, (i, &t)| {
                price
                    + self.cashflow_at(forward_curve, i)
                        * discount_curve.discount_factor(t)
                        * (-discount_margin * t).exp()
            })
    }

    pub fn clean_price_from_curves<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        forward_curve: &impl YieldTermStructure<T>,
        discount_margin: T,
    ) -> T {
        self.dirty_price_from_curves(discount_curve, forward_curve, discount_margin)
            - self.accrued_interest(self.settlement_date, forward_curve)
    }

    /// Continuous discount margin on [-5, 5]. Returns NaN if no root is
    /// bracketed or no future cashflows remain. The IFT lift retains both
    /// curve-node and target-price sensitivities without differentiating Brent.
    pub fn discount_margin<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        forward_curve: &impl YieldTermStructure<T>,
        target_dirty_price: T,
    ) -> T {
        let flows = self
            .payment_times
            .iter()
            .enumerate()
            .filter(|(_, t)| **t > 0.0)
            .map(|(i, &t)| {
                (
                    t,
                    self.cashflow_at(forward_curve, i) * discount_curve.discount_factor(t),
                )
            })
            .collect::<Vec<_>>();
        if flows.is_empty() {
            return T::from_f64(f64::NAN);
        }
        let scalar = |dm: f64| {
            flows
                .iter()
                .fold(0.0, |price, (t, pv)| price + pv.val() * (-dm * *t).exp())
                - target_dirty_price.val()
        };
        let Ok(root) = brent_solve(scalar, -5.0, 5.0, 1e-13, 200) else {
            return T::from_f64(f64::NAN);
        };
        let mut fx = T::zero();
        let mut fxx = 0.0;
        for &(t, pv) in &flows {
            let discounted = pv * (-root * t).exp();
            fx -= discounted * t;
            fxx += discounted.val() * t * t;
        }
        ift_lift_1d(
            root,
            |dm: T| {
                flows
                    .iter()
                    .fold(T::zero(), |price, (t, pv)| price + *pv * (-dm * *t).exp())
                    - target_dirty_price
            },
            fx,
            fxx,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BondTaxRegime {
    IndividualOrPublicFund20Pct,
    Qfii10Pct,
    InstitutionalExempt,
    Custom {
        coupon_tax_rate: f64,
        redemption_gain_tax_rate: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondCallPutExercise {
    pub exercise_time: f64,
    pub call_clean_price: Option<f64>,
    pub put_clean_price: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallableBondTreeConfig {
    pub rate_volatility: f64,
    pub steps: usize,
    pub exercises: Vec<BondCallPutExercise>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CallableBondRiskReport {
    pub straight_dirty_price: f64,
    pub option_embedded_dirty_price: f64,
    pub embedded_option_value: f64,
    pub oas: f64,
    pub effective_duration: f64,
    pub effective_convexity: f64,
}

/// Lift a scalar view of a discount curve to the second-order AD type used to
/// obtain the short-rate tree's OAS Jacobian.  External curve sensitivities
/// are supplied by the residual closure passed to `ift_lift_1d`.
struct LiftedDiscountCurve<'a, C, U> {
    curve: &'a C,
    marker: core::marker::PhantomData<U>,
}

impl<'a, C, U> LiftedDiscountCurve<'a, C, U> {
    fn new(curve: &'a C) -> Self {
        Self {
            curve,
            marker: core::marker::PhantomData,
        }
    }
}

impl<C, U> YieldTermStructure<Dual2<1>> for LiftedDiscountCurve<'_, C, U>
where
    C: YieldTermStructure<U>,
    U: Real,
{
    fn reference_date(&self) -> Date {
        self.curve.reference_date()
    }

    fn discount_factor(&self, t: f64) -> Dual2<1> {
        Dual2::from_f64(self.curve.discount_factor(t).val())
    }

    fn zero_rate(&self, t: f64) -> Dual2<1> {
        Dual2::from_f64(self.curve.zero_rate(t).val())
    }

    fn instantaneous_forward(&self, t: f64) -> Dual2<1> {
        Dual2::from_f64(self.curve.instantaneous_forward(t).val())
    }
}

fn accrued_at_time(t: f64, periods: &[(f64, f64, f64)]) -> f64 {
    periods
        .iter()
        .find(|(start, end, _)| t >= *start && t <= *end && *end > *start)
        .map_or(0.0, |(start, end, coupon)| {
            coupon * ((t - *start) / (*end - *start)).clamp(0.0, 1.0)
        })
}

fn price_embedded_bond_tree<T: Real, C: YieldTermStructure<T>>(
    discount_curve: &C,
    oas: T,
    config: &CallableBondTreeConfig,
    payment_times: &[f64],
    cashflows: &[f64],
    accrual_periods: &[(f64, f64, f64)],
) -> T {
    let maturity = payment_times
        .iter()
        .copied()
        .filter(|time| *time > 0.0)
        .fold(0.0, f64::max);
    if maturity <= 0.0 || !maturity.is_finite() {
        return T::zero();
    }
    let steps = config.steps.max(4);
    let dt = maturity / steps as f64;
    let sigma_r = config.rate_volatility.max(0.0);
    let mut state_prices = vec![vec![T::zero(); steps + 1]; steps + 1];
    let mut base_discounts = vec![vec![T::zero(); steps + 1]; steps];
    state_prices[0][0] = T::one();
    for step in 0..steps {
        let t_next = (step + 1) as f64 * dt;
        let df_next = discount_curve.discount_factor(t_next);
        let mut normalizer = T::zero();
        for (j, state_price) in state_prices[step].iter().take(step + 1).enumerate() {
            let x = sigma_r * dt.sqrt() * (2.0 * j as f64 - step as f64);
            normalizer += *state_price * T::from_f64((-x * dt).exp());
        }
        for j in 0..=step {
            let x = sigma_r * dt.sqrt() * (2.0 * j as f64 - step as f64);
            let d0 = df_next / normalizer * T::from_f64((-x * dt).exp());
            base_discounts[step][j] = d0;
            let propagated = T::from_f64(0.5) * state_prices[step][j] * d0;
            state_prices[step + 1][j] += propagated;
            state_prices[step + 1][j + 1] += propagated;
        }
    }

    let mut mapped_cashflows = vec![T::zero(); steps + 1];
    for (payment_time, cashflow) in payment_times.iter().copied().zip(cashflows.iter().copied()) {
        if cashflow == 0.0 || payment_time < 0.0 {
            continue;
        }
        if payment_time == 0.0 {
            mapped_cashflows[0] += T::from_f64(cashflow);
            continue;
        }
        let mapped = ((payment_time / dt).round() as isize).clamp(1, steps as isize) as usize;
        let mapped_time = mapped as f64 * dt;
        let ratio = discount_curve.discount_factor(payment_time)
            / discount_curve.discount_factor(mapped_time);
        let oas_adjustment = (-oas * (payment_time - mapped_time)).exp();
        mapped_cashflows[mapped] += T::from_f64(cashflow) * ratio * oas_adjustment;
    }

    let mut next = vec![mapped_cashflows[steps]; steps + 1];
    let mut current = vec![T::zero(); steps + 1];
    for step in (0..steps).rev() {
        let t = step as f64 * dt;
        for j in 0..=step {
            let d = base_discounts[step][j] * (-oas * dt).exp();
            let mut continuation = d * T::from_f64(0.5) * (next[j] + next[j + 1]);
            for exercise in config.exercises.iter().filter(|exercise| {
                if !exercise.exercise_time.is_finite() {
                    return false;
                }
                let exercise_step = ((exercise.exercise_time / dt).round() as isize)
                    .clamp(0, steps.saturating_sub(1) as isize)
                    as usize;
                exercise_step == step
            }) {
                let accrued = accrued_at_time(t, accrual_periods);
                if let Some(put) = exercise.put_clean_price {
                    continuation = continuation.max_val(T::from_f64(put + accrued));
                }
                if let Some(call) = exercise.call_clean_price {
                    continuation = continuation.min_val(T::from_f64(call + accrued));
                }
            }
            current[j] = continuation + mapped_cashflows[step];
        }
        std::mem::swap(&mut next, &mut current);
    }
    next[0]
}

fn option_adjusted_spread_generic<T, C>(
    discount_curve: &C,
    target_dirty_price: T,
    config: &CallableBondTreeConfig,
    payment_times: &[f64],
    cashflows: &[f64],
    accrual_periods: &[(f64, f64, f64)],
) -> T
where
    T: Real,
    C: YieldTermStructure<T>,
{
    let scalar = |oas: f64| {
        price_embedded_bond_tree(
            discount_curve,
            T::from_f64(oas),
            config,
            payment_times,
            cashflows,
            accrual_periods,
        )
        .val()
            - target_dirty_price.val()
    };
    let Ok(root) = brent_solve(scalar, -5.0, 5.0, 1e-12, 200) else {
        return T::from_f64(f64::NAN);
    };
    let lifted_curve = LiftedDiscountCurve::<C, T>::new(discount_curve);
    let root_ad = Dual2::<1>::variable(root, 0);
    let ad_value = price_embedded_bond_tree(
        &lifted_curve,
        root_ad,
        config,
        payment_times,
        cashflows,
        accrual_periods,
    );
    ift_lift_1d(
        root,
        |oas: T| {
            price_embedded_bond_tree(
                discount_curve,
                oas,
                config,
                payment_times,
                cashflows,
                accrual_periods,
            ) - target_dirty_price
        },
        T::from_f64(ad_value.d1[0]),
        ad_value.d2[0][0],
    )
}

// Cashflow descriptors are prepared once; valuation and bump order remain explicit.
#[allow(clippy::too_many_arguments)]
fn callable_bond_risk(
    discount_curve: &impl YieldTermStructure<f64>,
    target_dirty_price: f64,
    config: &CallableBondTreeConfig,
    rate_bump_bps: f64,
    payment_times: &[f64],
    cashflows: &[f64],
    accrual_periods: &[(f64, f64, f64)],
    straight_dirty_price: f64,
) -> CallableBondRiskReport {
    let option_embedded_dirty_price = price_embedded_bond_tree(
        discount_curve,
        0.0,
        config,
        payment_times,
        cashflows,
        accrual_periods,
    )
    .val();
    let embedded_option_value = straight_dirty_price - option_embedded_dirty_price;
    let oas = option_adjusted_spread_generic(
        discount_curve,
        target_dirty_price,
        config,
        payment_times,
        cashflows,
        accrual_periods,
    )
    .val();
    let delta_r = rate_bump_bps.abs().max(1.0) * 1e-4;
    let v_minus = price_embedded_bond_tree(
        discount_curve,
        oas - delta_r,
        config,
        payment_times,
        cashflows,
        accrual_periods,
    )
    .val();
    let v_plus = price_embedded_bond_tree(
        discount_curve,
        oas + delta_r,
        config,
        payment_times,
        cashflows,
        accrual_periods,
    )
    .val();
    let denominator = target_dirty_price * delta_r;
    let effective_duration = if denominator.abs() > 1e-14 {
        (v_minus - v_plus) / (2.0 * denominator)
    } else {
        0.0
    };
    let effective_convexity = if target_dirty_price.abs() > 1e-14 {
        (v_minus + v_plus - 2.0 * target_dirty_price) / (target_dirty_price * delta_r * delta_r)
    } else {
        0.0
    };
    CallableBondRiskReport {
        straight_dirty_price,
        option_embedded_dirty_price,
        embedded_option_value,
        oas,
        effective_duration,
        effective_convexity,
    }
}

impl BondTaxRegime {
    pub fn tax_rates(self) -> (f64, f64) {
        match self {
            Self::IndividualOrPublicFund20Pct => (0.20, 0.20),
            Self::Qfii10Pct => (0.10, 0.10),
            Self::InstitutionalExempt => (0.0, 0.0),
            Self::Custom {
                coupon_tax_rate,
                redemption_gain_tax_rate,
            } => (
                coupon_tax_rate.clamp(0.0, 1.0),
                redemption_gain_tax_rate.clamp(0.0, 1.0),
            ),
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct FixedRateBondSpec {
    pub effective_date: Date,
    pub maturity_date: Date,
    pub coupon_rate: f64,
    pub frequency: Frequency,
    pub notional: f64,
    pub calendar: Arc<BitsetCalendar>,
    pub bdc: BusinessDayConvention,
    pub day_counter: DayCounter,
}
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedFixedRateBond {
    pub settlement_date: Date,
    pub maturity_date: Date,
    pub coupon_rate: f64,
    pub frequency: Frequency,
    pub notional: f64,
    pub payment_times: Vec<f64>,
    pub payment_dates: Vec<Date>,
    pub accrual_start_dates: Vec<Date>,
    pub accrual_end_dates: Vec<Date>,
    pub day_counter: DayCounter,
}
impl FixedRateBondSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        effective_date: Date,
        maturity_date: Date,
        coupon_rate: f64,
        frequency: Frequency,
        notional: f64,
        calendar: Arc<BitsetCalendar>,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
    ) -> Self {
        Self {
            effective_date,
            maturity_date,
            coupon_rate,
            frequency,
            notional,
            calendar,
            bdc,
            day_counter,
        }
    }
    pub fn resolve(self, reference_date: Date) -> ResolvedFixedRateBond {
        let day_counter = self.day_counter;
        let s = ScheduleBuilder::new(
            self.effective_date,
            self.maturity_date,
            Period::from(self.frequency),
            self.calendar.clone(),
        )
        .convention(self.bdc)
        .rule(DateGenerationRule::Forward)
        .build();
        let n = s.dates.len().saturating_sub(1);
        let mut p = Vec::with_capacity(n);
        let mut a = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        for i in 1..s.dates.len() {
            a.push(s.dates[i - 1]);
            b.push(s.dates[i]);
            p.push(day_counter.year_fraction(reference_date, s.dates[i], None, None));
        }
        ResolvedFixedRateBond {
            settlement_date: reference_date,
            maturity_date: self.maturity_date,
            coupon_rate: self.coupon_rate,
            frequency: self.frequency,
            notional: self.notional,
            payment_times: p,
            payment_dates: b.clone(),
            accrual_start_dates: a,
            accrual_end_dates: b,
            day_counter,
        }
    }
}
impl ResolvedFixedRateBond {
    pub(super) fn freq(&self) -> f64 {
        self.frequency.periods_per_year() as f64
    }
    // Preserve the public full schedule; price only payments after settlement.
    fn entitled_payments(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.payment_times
            .iter()
            .copied()
            .enumerate()
            .filter(|&(i, t)| {
                self.payment_dates
                    .get(i)
                    .map_or(t > 0.0, |&d| d > self.settlement_date)
            })
    }

    fn flows<T: Real>(&self, y: T) -> T {
        let freq = self.freq();
        let base = T::one() + y / freq;
        let c = T::from_f64(self.notional * self.coupon_rate / freq);
        let mut p = T::zero();
        for (i, t) in self.entitled_payments() {
            let cf = if i + 1 == self.payment_times.len() {
                c + T::from_f64(self.notional)
            } else {
                c
            };
            p += cf / base.powf(t * freq);
        }
        p
    }
    pub fn dirty_price<T: Real>(&self, y: T) -> T {
        self.flows(y)
    }
    pub fn accrued_interest(&self, settlement: Date) -> f64 {
        let n = self
            .accrual_start_dates
            .len()
            .min(self.accrual_end_dates.len());
        for i in 0..n {
            if settlement >= self.accrual_start_dates[i] && settlement < self.accrual_end_dates[i] {
                let tau = self.day_counter.year_fraction(
                    self.accrual_start_dates[i],
                    settlement,
                    None,
                    None,
                );
                return self.notional * self.coupon_rate / self.freq() * tau
                    / self.day_counter.year_fraction(
                        self.accrual_start_dates[i],
                        self.accrual_end_dates[i],
                        None,
                        None,
                    );
            }
        }
        0.0
    }
    pub fn clean_price<T: Real>(&self, y: T) -> T {
        self.dirty_price(y) - T::from_f64(self.accrued_interest(self.settlement_date))
    }
    pub fn yield_to_maturity<T: Real>(&self, dirty_price: T) -> T {
        if !self.entitled_payments().any(|(_, t)| t > 0.0) {
            return T::from_f64(f64::NAN);
        }
        let p = dirty_price.val();
        let guess = self.coupon_rate.max(-0.99);
        let root = match newton_solve(
            |y| {
                let yy = Dual::<1>::variable(y, 0);
                let flow = self.flows(yy);
                (flow.val - p, flow.d[0])
            },
            guess,
            1e-13,
            100,
        ) {
            Ok(x) => x,
            Err(_) => {
                let mut x = guess;
                for _ in 0..64 {
                    let yy = Dual::<1>::variable(x, 0);
                    let flow = self.flows(yy);
                    if flow.d[0].abs() < 1e-14 || !flow.d[0].is_finite() {
                        break;
                    }
                    let xn = x - (flow.val - p) / flow.d[0];
                    if !xn.is_finite() || (xn - x).abs() < 1e-13 {
                        break;
                    }
                    x = xn;
                }
                x
            }
        };
        let root_ad = Dual2::<1>::variable(root, 0);
        let root_flow = self.flows(root_ad);
        ift_lift_1d(
            root,
            |x: T| self.flows(x) - dirty_price,
            T::from_f64(root_flow.d1[0]),
            root_flow.d2[0][0],
        )
    }
    pub fn modified_duration(&self, y: f64) -> f64 {
        let x = Dual::<1>::variable(y, 0);
        let p = self.flows(x);
        -p.d[0] / p.val
    }
    pub fn macaulay_duration(&self, y: f64) -> f64 {
        self.modified_duration(y) * (1.0 + y / self.freq())
    }
    pub fn convexity(&self, y: f64) -> f64 {
        let x = Dual2::<1>::variable(y, 0);
        let p = self.flows(x);
        p.d2[0][0] / p.val
    }

    pub fn risk_profile(&self, yield_rate: f64) -> BondRiskProfile {
        BondRiskProfile {
            dirty_price: self.dirty_price(yield_rate),
            modified_duration: self.modified_duration(yield_rate),
            convexity: self.convexity(yield_rate),
        }
    }

    pub(super) fn cashflow_at(&self, i: usize) -> f64 {
        let c = self.notional * self.coupon_rate / self.freq();
        if i + 1 == self.payment_times.len() {
            c + self.notional
        } else {
            c
        }
    }

    pub fn dirty_price_from_curve<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
    ) -> T {
        self.entitled_payments().fold(T::zero(), |acc, (i, t)| {
            acc + T::from_f64(self.cashflow_at(i)) * discount_curve.discount_factor(t)
        })
    }

    fn tree_cashflows(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.payment_times.len()];
        for (index, _) in self.entitled_payments() {
            out[index] = self.cashflow_at(index);
        }
        out
    }

    fn tree_accrual_periods(&self) -> Vec<(f64, f64, f64)> {
        self.accrual_start_dates
            .iter()
            .copied()
            .zip(self.accrual_end_dates.iter().copied())
            .map(|(start, end)| {
                (
                    self.day_counter
                        .year_fraction(self.settlement_date, start, None, None),
                    self.day_counter
                        .year_fraction(self.settlement_date, end, None, None),
                    self.notional * self.coupon_rate / self.freq(),
                )
            })
            .collect()
    }

    pub fn price_with_embedded_options<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        oas: T,
        config: &CallableBondTreeConfig,
    ) -> T {
        let cashflows = self.tree_cashflows();
        let accrual_periods = self.tree_accrual_periods();
        price_embedded_bond_tree(
            discount_curve,
            oas,
            config,
            &self.payment_times,
            &cashflows,
            &accrual_periods,
        )
    }

    pub fn option_adjusted_spread<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        target_dirty_price: T,
        config: &CallableBondTreeConfig,
    ) -> T {
        let cashflows = self.tree_cashflows();
        let accrual_periods = self.tree_accrual_periods();
        option_adjusted_spread_generic(
            discount_curve,
            target_dirty_price,
            config,
            &self.payment_times,
            &cashflows,
            &accrual_periods,
        )
    }

    pub fn evaluate_callable_bond_risk(
        &self,
        discount_curve: &impl YieldTermStructure<f64>,
        target_dirty_price: f64,
        config: &CallableBondTreeConfig,
        rate_bump_bps: f64,
    ) -> CallableBondRiskReport {
        let straight_dirty_price = self.dirty_price_from_curve(discount_curve).val();
        let cashflows = self.tree_cashflows();
        let accrual_periods = self.tree_accrual_periods();
        callable_bond_risk(
            discount_curve,
            target_dirty_price,
            config,
            rate_bump_bps,
            &self.payment_times,
            &cashflows,
            &accrual_periods,
            straight_dirty_price,
        )
    }

    pub fn clean_price_from_curve<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
    ) -> T {
        self.dirty_price_from_curve(discount_curve)
            - T::from_f64(self.accrued_interest(self.settlement_date))
    }

    pub fn dirty_price_with_z_spread<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        z_spread: T,
    ) -> T {
        self.entitled_payments().fold(T::zero(), |acc, (i, t)| {
            acc + T::from_f64(self.cashflow_at(i))
                * discount_curve.discount_factor(t)
                * (-z_spread * t).exp()
        })
    }

    pub fn z_spread<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        target_dirty_price: T,
    ) -> T {
        if !self.entitled_payments().any(|(_, t)| t > 0.) {
            return T::from_f64(f64::NAN);
        }
        let target = target_dirty_price.val();
        let scalar = |z: f64| {
            self.dirty_price_with_z_spread(discount_curve, T::from_f64(z))
                .val()
                - target
        };
        let mut lo = -0.5;
        let mut hi = 0.5;
        for _ in 0..12 {
            if scalar(lo).is_finite() && scalar(hi).is_finite() && scalar(lo) * scalar(hi) <= 0.0 {
                break;
            }
            lo *= 2.0;
            hi *= 2.0;
        }
        let root = brent_solve(scalar, lo, hi, 1e-13, 200).unwrap_or_else(|_| {
            let mut x = 0.0;
            for _ in 0..100 {
                let p = self
                    .dirty_price_with_z_spread(discount_curve, T::from_f64(x))
                    .val();
                let dp = self.entitled_payments().fold(0.0, |acc, (i, t)| {
                    acc - self.cashflow_at(i)
                        * discount_curve.discount_factor(t).val()
                        * t
                        * (-x * t).exp()
                });
                if dp.abs() < 1e-14 {
                    break;
                }
                let xn = x - (p - target) / dp;
                if !xn.is_finite() || (xn - x).abs() < 1e-13 {
                    break;
                }
                x = xn;
            }
            x
        });
        let fx = self.entitled_payments().fold(T::zero(), |acc, (i, t)| {
            acc - T::from_f64(self.cashflow_at(i))
                * discount_curve.discount_factor(t)
                * t
                * (T::from_f64(-root * t)).exp()
        });
        let fxx = self.entitled_payments().fold(0.0, |acc, (i, t)| {
            acc + self.cashflow_at(i)
                * discount_curve.discount_factor(t).val()
                * t
                * t
                * (-root * t).exp()
        });
        ift_lift_1d(
            root,
            |x: T| self.dirty_price_with_z_spread(discount_curve, x) - target_dirty_price,
            fx,
            fxx,
        )
    }

    pub fn post_tax_dirty_price<T: Real>(&self, y: T, tax_regime: BondTaxRegime) -> T {
        let (coupon_tax, redemption_tax) = tax_regime.tax_rates();
        let freq = self.freq();
        let base = T::one() + y / freq;
        let c = self.notional * self.coupon_rate / freq;
        self.entitled_payments().fold(T::zero(), |acc, (i, t)| {
            let coupon = c * (1.0 - coupon_tax);
            let mut cf = coupon;
            if i + 1 == self.payment_times.len() {
                let redemption_gain = 0.0_f64;
                cf += self.notional + redemption_gain * (1.0 - redemption_tax);
            }
            acc + T::from_f64(cf) / base.powf(t * freq)
        })
    }

    pub fn post_tax_yield_to_maturity<T: Real>(
        &self,
        target_dirty_price: T,
        tax_regime: BondTaxRegime,
    ) -> T {
        if !self.entitled_payments().any(|(_, t)| t > 0.0) {
            return T::from_f64(f64::NAN);
        }
        let target = target_dirty_price.val();
        let guess = self.coupon_rate.max(-0.99);
        let root = newton_solve(
            |y| {
                let yy = Dual::<1>::variable(y, 0);
                let p = self.post_tax_dirty_price(yy, tax_regime);
                (p.val - target, p.d[0])
            },
            guess,
            1e-13,
            100,
        )
        .unwrap_or(guess);
        let root_ad = Dual2::<1>::variable(root, 0);
        let root_flow = self.post_tax_dirty_price(root_ad, tax_regime);
        ift_lift_1d(
            root,
            |x: T| self.post_tax_dirty_price(x, tax_regime) - target_dirty_price,
            T::from_f64(root_flow.d1[0]),
            root_flow.d2[0][0],
        )
    }

    pub fn key_rate_durations(
        &self,
        base_yield: f64,
        key_tenors: &[f64],
        _bump_size: f64,
    ) -> Vec<(f64, f64)> {
        if key_tenors.is_empty() {
            return Vec::new();
        }
        let p = self.dirty_price(base_yield).val();
        if !p.is_finite() || p.abs() < 1e-14 {
            return key_tenors.iter().copied().map(|k| (k, 0.0)).collect();
        }
        let freq = self.freq();
        let base = 1.0 + base_yield / freq;
        let mut out = vec![0.0; key_tenors.len()];
        for (i, t) in self.entitled_payments() {
            if t <= 0.0 {
                continue;
            }
            let cf = self.cashflow_at(i);
            let sens = cf * t * base.powf(-t * freq - 1.0) / p;
            let weights = tent_weights(t, key_tenors);
            for (j, w) in weights.into_iter().enumerate() {
                out[j] += sens * w;
            }
        }
        let total = self.modified_duration(base_yield);
        let sum: f64 = out.iter().sum();
        if sum.abs() > 1e-14 {
            let scale = total / sum;
            for x in &mut out {
                *x *= scale;
            }
        }
        key_tenors.iter().copied().zip(out).collect()
    }
}

fn tent_weights(t: f64, key_tenors: &[f64]) -> Vec<f64> {
    let mut w = vec![0.0; key_tenors.len()];
    if key_tenors.len() == 1 {
        w[0] = 1.0;
        return w;
    }
    if t <= key_tenors[0] {
        w[0] = 1.0;
        return w;
    }
    let last = key_tenors.len() - 1;
    if t >= key_tenors[last] {
        w[last] = 1.0;
        return w;
    }
    for i in 0..last {
        let a = key_tenors[i];
        let b = key_tenors[i + 1];
        if t >= a && t <= b {
            let span = (b - a).abs().max(1e-14);
            let right = (t - a) / span;
            w[i] = 1.0 - right;
            w[i + 1] = right;
            break;
        }
    }
    w
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZeroCouponBondSpec {
    pub settlement_date: Date,
    pub maturity_date: Date,
    pub face_value: f64,
    pub day_counter: DayCounter,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedZeroCouponBond {
    pub settlement_date: Date,
    pub maturity_date: Date,
    pub maturity_time: f64,
    pub face_value: f64,
    pub day_counter: DayCounter,
}

impl ZeroCouponBondSpec {
    pub fn resolve(self) -> ResolvedZeroCouponBond {
        ResolvedZeroCouponBond {
            settlement_date: self.settlement_date,
            maturity_date: self.maturity_date,
            maturity_time: self.day_counter.year_fraction(
                self.settlement_date,
                self.maturity_date,
                None,
                None,
            ),
            face_value: self.face_value,
            day_counter: self.day_counter,
        }
    }
}

impl ResolvedZeroCouponBond {
    pub fn dirty_price<T: Real>(&self, y: T) -> T {
        T::from_f64(self.face_value) / (T::one() + y).powf(self.maturity_time)
    }

    pub fn dirty_price_from_curve<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
    ) -> T {
        T::from_f64(self.face_value) * discount_curve.discount_factor(self.maturity_time)
    }

    pub fn yield_to_maturity<T: Real>(&self, dirty_price: T) -> T {
        let t = self.maturity_time.max(1e-14);
        (T::from_f64(self.face_value) / dirty_price).powf(1.0 / t) - T::one()
    }

    pub fn z_spread<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        target_dirty_price: T,
    ) -> T {
        let target = target_dirty_price.val();
        let t = self.maturity_time;
        let scalar = |z: f64| {
            (self.face_value * discount_curve.discount_factor(t).val() * (-z * t).exp()) - target
        };
        let root = brent_solve(scalar, -5.0, 5.0, 1e-13, 200).unwrap_or(0.0);
        let df = self.dirty_price_from_curve(discount_curve);
        let fx = -df * t * (-T::from_f64(root * t)).exp();
        let fxx =
            self.face_value * discount_curve.discount_factor(t).val() * t * t * (-root * t).exp();
        ift_lift_1d(
            root,
            |x: T| {
                self.dirty_price_from_curve(discount_curve) * (-x * t).exp() - target_dirty_price
            },
            fx,
            fxx,
        )
    }

    pub fn modified_duration(&self, y: f64) -> f64 {
        self.maturity_time / (1.0 + y)
    }

    pub fn macaulay_duration(&self, _y: f64) -> f64 {
        self.maturity_time
    }

    pub fn convexity(&self, y: f64) -> f64 {
        self.maturity_time * (self.maturity_time + 1.0) / (1.0 + y).powi(2)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepUpBondSpec {
    pub effective_date: Date,
    pub maturity_date: Date,
    pub coupon_rates: Vec<f64>,
    pub frequency: Frequency,
    pub notional: f64,
    pub maturity_redemption_pct: f64,
    pub final_coupon_included_in_redemption: bool,
    pub calendar: Arc<BitsetCalendar>,
    pub bdc: BusinessDayConvention,
    pub day_counter: DayCounter,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedStepUpBond {
    pub settlement_date: Date,
    pub maturity_date: Date,
    pub coupon_rates: Vec<f64>,
    pub frequency: Frequency,
    pub notional: f64,
    pub maturity_redemption_pct: f64,
    pub final_coupon_included_in_redemption: bool,
    pub payment_times: Vec<f64>,
    pub payment_dates: Vec<Date>,
    pub accrual_start_dates: Vec<Date>,
    pub accrual_end_dates: Vec<Date>,
    pub day_counter: DayCounter,
}

impl StepUpBondSpec {
    pub fn resolve(self, settlement_date: Date) -> ResolvedStepUpBond {
        let s = ScheduleBuilder::new(
            self.effective_date,
            self.maturity_date,
            Period::from(self.frequency),
            self.calendar.clone(),
        )
        .convention(self.bdc)
        .rule(DateGenerationRule::Forward)
        .build();
        let mut payment_times = Vec::new();
        let mut payment_dates = Vec::new();
        let mut accrual_start_dates = Vec::new();
        let mut accrual_end_dates = Vec::new();
        for i in 1..s.dates.len() {
            accrual_start_dates.push(s.dates[i - 1]);
            accrual_end_dates.push(s.dates[i]);
            payment_dates.push(s.dates[i]);
            payment_times.push(self.day_counter.year_fraction(
                settlement_date,
                s.dates[i],
                None,
                None,
            ));
        }
        ResolvedStepUpBond {
            settlement_date,
            maturity_date: self.maturity_date,
            coupon_rates: self.coupon_rates,
            frequency: self.frequency,
            notional: self.notional,
            maturity_redemption_pct: self.maturity_redemption_pct,
            final_coupon_included_in_redemption: self.final_coupon_included_in_redemption,
            payment_times,
            payment_dates,
            accrual_start_dates,
            accrual_end_dates,
            day_counter: self.day_counter,
        }
    }
}

impl ResolvedStepUpBond {
    fn freq(&self) -> f64 {
        self.frequency.periods_per_year() as f64
    }

    fn coupon_rate_at(&self, i: usize) -> f64 {
        self.coupon_rates
            .get(i)
            .copied()
            .or_else(|| self.coupon_rates.last().copied())
            .unwrap_or(0.0)
    }

    fn coupon_at(&self, i: usize) -> f64 {
        self.notional * self.coupon_rate_at(i) / self.freq()
    }

    fn total_maturity(&self) -> f64 {
        let base = self.notional * (self.maturity_redemption_pct / 100.0);
        if self.final_coupon_included_in_redemption {
            base
        } else {
            base + self.coupon_at(self.payment_times.len().saturating_sub(1))
        }
    }

    fn flows<T: Real>(&self, y: T, tax_regime: Option<BondTaxRegime>) -> T {
        let freq = self.freq();
        let base = T::one() + y / freq;
        let (coupon_tax, redemption_tax) = tax_regime.map_or((0.0, 0.0), BondTaxRegime::tax_rates);
        let n = self.payment_times.len();
        let c_last = self.coupon_at(n.saturating_sub(1));
        let total_maturity = self.total_maturity();
        self.payment_times
            .iter()
            .enumerate()
            .fold(T::zero(), |acc, (i, t)| {
                let c = self.coupon_at(i);
                let coupon_net = c * (1.0 - coupon_tax);
                let cf = if i + 1 == n {
                    let gain = (total_maturity - self.notional - c_last).max(0.0);
                    if self.final_coupon_included_in_redemption {
                        total_maturity - c * coupon_tax - gain * redemption_tax
                    } else {
                        coupon_net + self.notional * (self.maturity_redemption_pct / 100.0)
                            - gain * redemption_tax
                    }
                } else {
                    coupon_net
                };
                acc + T::from_f64(cf) / base.powf(*t * freq)
            })
    }

    pub fn accrued_interest(&self, settlement: Date) -> f64 {
        let n = self
            .accrual_start_dates
            .len()
            .min(self.accrual_end_dates.len());
        for i in 0..n {
            if settlement >= self.accrual_start_dates[i] && settlement < self.accrual_end_dates[i] {
                let tau = self.day_counter.year_fraction(
                    self.accrual_start_dates[i],
                    settlement,
                    None,
                    None,
                );
                let full = self.day_counter.year_fraction(
                    self.accrual_start_dates[i],
                    self.accrual_end_dates[i],
                    None,
                    None,
                );
                return self.coupon_at(i) * tau / full.max(1e-14);
            }
        }
        0.0
    }

    pub fn dirty_price<T: Real>(&self, y: T) -> T {
        self.flows(y, None)
    }

    pub fn clean_price<T: Real>(&self, y: T) -> T {
        self.dirty_price(y) - T::from_f64(self.accrued_interest(self.settlement_date))
    }

    pub fn dirty_price_from_curve<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
    ) -> T {
        self.payment_times
            .iter()
            .enumerate()
            .filter(|(_, t)| **t > 0.0)
            .fold(T::zero(), |acc, (i, t)| {
                let cf = if i + 1 == self.payment_times.len() {
                    self.total_maturity()
                } else {
                    self.coupon_at(i)
                };
                acc + T::from_f64(cf) * discount_curve.discount_factor(*t)
            })
    }

    fn tree_cashflows(&self) -> Vec<f64> {
        let n = self.payment_times.len();
        (0..n)
            .map(|index| {
                if index + 1 == n {
                    self.total_maturity()
                } else {
                    self.coupon_at(index)
                }
            })
            .collect()
    }

    fn tree_accrual_periods(&self) -> Vec<(f64, f64, f64)> {
        self.accrual_start_dates
            .iter()
            .copied()
            .zip(self.accrual_end_dates.iter().copied())
            .enumerate()
            .map(|(index, (start, end))| {
                (
                    self.day_counter
                        .year_fraction(self.settlement_date, start, None, None),
                    self.day_counter
                        .year_fraction(self.settlement_date, end, None, None),
                    self.coupon_at(index),
                )
            })
            .collect()
    }

    pub fn price_with_embedded_options<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        oas: T,
        config: &CallableBondTreeConfig,
    ) -> T {
        let cashflows = self.tree_cashflows();
        let accrual_periods = self.tree_accrual_periods();
        price_embedded_bond_tree(
            discount_curve,
            oas,
            config,
            &self.payment_times,
            &cashflows,
            &accrual_periods,
        )
    }

    pub fn option_adjusted_spread<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        target_dirty_price: T,
        config: &CallableBondTreeConfig,
    ) -> T {
        let cashflows = self.tree_cashflows();
        let accrual_periods = self.tree_accrual_periods();
        option_adjusted_spread_generic(
            discount_curve,
            target_dirty_price,
            config,
            &self.payment_times,
            &cashflows,
            &accrual_periods,
        )
    }

    pub fn evaluate_callable_bond_risk(
        &self,
        discount_curve: &impl YieldTermStructure<f64>,
        target_dirty_price: f64,
        config: &CallableBondTreeConfig,
        rate_bump_bps: f64,
    ) -> CallableBondRiskReport {
        let straight_dirty_price = self.dirty_price_from_curve(discount_curve).val();
        let cashflows = self.tree_cashflows();
        let accrual_periods = self.tree_accrual_periods();
        callable_bond_risk(
            discount_curve,
            target_dirty_price,
            config,
            rate_bump_bps,
            &self.payment_times,
            &cashflows,
            &accrual_periods,
            straight_dirty_price,
        )
    }

    pub fn risky_bond_floor<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        credit_spread: T,
        recovery_rate: T,
    ) -> T {
        let mut value = T::zero();
        let mut prev = 0.0;
        let n = self.payment_times.len();
        for i in 0..n {
            let t = self.payment_times[i];
            if t <= 0.0 {
                prev = t;
                continue;
            }
            let cf = if i + 1 == n {
                self.total_maturity()
            } else {
                self.coupon_at(i)
            };
            let survival_i = (-credit_spread * t).exp();
            value += T::from_f64(cf) * discount_curve.discount_factor(t) * survival_i;
            let mid = 0.5 * (prev + t);
            let recovery = T::from_f64(self.notional)
                * recovery_rate
                * discount_curve.discount_factor(mid)
                * ((-credit_spread * prev).exp() - survival_i);
            value += recovery;
            prev = t;
        }
        value
    }

    pub fn z_spread<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        target_dirty_price: T,
    ) -> T {
        let target = target_dirty_price.val();
        let scalar = |z: f64| {
            self.payment_times
                .iter()
                .enumerate()
                .filter(|(_, t)| **t > 0.0)
                .fold(0.0, |acc, (i, t)| {
                    let cf = if i + 1 == self.payment_times.len() {
                        self.total_maturity()
                    } else {
                        self.coupon_at(i)
                    };
                    acc + cf * discount_curve.discount_factor(*t).val() * (-z * *t).exp()
                })
                - target
        };
        let root = brent_solve(scalar, -5.0, 5.0, 1e-13, 200).unwrap_or(0.0);
        let fx = self
            .payment_times
            .iter()
            .enumerate()
            .filter(|(_, t)| **t > 0.0)
            .fold(T::zero(), |acc, (i, t)| {
                let cf = if i + 1 == self.payment_times.len() {
                    self.total_maturity()
                } else {
                    self.coupon_at(i)
                };
                acc - T::from_f64(cf)
                    * discount_curve.discount_factor(*t)
                    * *t
                    * (-T::from_f64(root * *t)).exp()
            });
        let fxx = self
            .payment_times
            .iter()
            .enumerate()
            .filter(|(_, t)| **t > 0.0)
            .fold(0.0, |acc, (i, t)| {
                let cf = if i + 1 == self.payment_times.len() {
                    self.total_maturity()
                } else {
                    self.coupon_at(i)
                };
                acc + cf * discount_curve.discount_factor(*t).val() * *t * *t * (-root * *t).exp()
            });
        ift_lift_1d(
            root,
            |x: T| {
                self.payment_times
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| **t > 0.0)
                    .fold(T::zero(), |acc, (i, t)| {
                        let cf = if i + 1 == self.payment_times.len() {
                            self.total_maturity()
                        } else {
                            self.coupon_at(i)
                        };
                        acc + T::from_f64(cf) * discount_curve.discount_factor(*t) * (-x * *t).exp()
                    })
                    - target_dirty_price
            },
            fx,
            fxx,
        )
    }

    pub fn yield_to_maturity<T: Real>(&self, target_dirty_price: T) -> T {
        let target = target_dirty_price.val();
        let guess = self.coupon_rate_at(0).max(-0.99);
        let root = newton_solve(
            |y| {
                let yy = Dual::<1>::variable(y, 0);
                let p = self.dirty_price(yy);
                (p.val - target, p.d[0])
            },
            guess,
            1e-13,
            100,
        )
        .unwrap_or(guess);
        let root_ad = Dual2::<1>::variable(root, 0);
        let p_ad = self.dirty_price(root_ad);
        ift_lift_1d(
            root,
            |x: T| self.dirty_price(x) - target_dirty_price,
            T::from_f64(p_ad.d1[0]),
            p_ad.d2[0][0],
        )
    }

    pub fn post_tax_dirty_price<T: Real>(&self, y: T, tax_regime: BondTaxRegime) -> T {
        self.flows(y, Some(tax_regime))
    }

    pub fn post_tax_yield_to_maturity<T: Real>(
        &self,
        target_dirty_price: T,
        tax_regime: BondTaxRegime,
    ) -> T {
        let target = target_dirty_price.val();
        let guess = self.coupon_rate_at(0).max(-0.99);
        let root = newton_solve(
            |y| {
                let yy = Dual::<1>::variable(y, 0);
                let p = self.post_tax_dirty_price(yy, tax_regime);
                (p.val - target, p.d[0])
            },
            guess,
            1e-13,
            100,
        )
        .unwrap_or(guess);
        let root_ad = Dual2::<1>::variable(root, 0);
        let p_ad = self.post_tax_dirty_price(root_ad, tax_regime);
        ift_lift_1d(
            root,
            |x: T| self.post_tax_dirty_price(x, tax_regime) - target_dirty_price,
            T::from_f64(p_ad.d1[0]),
            p_ad.d2[0][0],
        )
    }

    pub fn modified_duration(&self, y: f64) -> f64 {
        let p = self.dirty_price(y).val();
        let d = Dual::<1>::variable(y, 0);
        -self.dirty_price(d).d[0] / p
    }

    pub fn macaulay_duration(&self, y: f64) -> f64 {
        self.modified_duration(y) * (1.0 + y / self.freq())
    }

    pub fn convexity(&self, y: f64) -> f64 {
        let p = Dual2::<1>::variable(y, 0);
        let pv = self.dirty_price(p);
        pv.d2[0][0] / pv.val
    }

    pub fn risk_profile(&self, yield_rate: f64) -> BondRiskProfile {
        BondRiskProfile {
            dirty_price: self.dirty_price(yield_rate),
            modified_duration: self.modified_duration(yield_rate),
            convexity: self.convexity(yield_rate),
        }
    }
}

/// Structural and numerical failures for embedded-option bond analytics.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum InstrumentError {
    #[error("invalid instrument input: {0}")]
    InvalidInput(String),
    #[error("invalid instrument parameter: {0}")]
    InvalidParameter(String),
    #[error("invalid embedded-option bond request: {0}")]
    InvalidRequest(String),
    #[error("embedded-option bond valuation failed: {0}")]
    Valuation(String),
    #[error("market dirty price is outside the spread calibration bracket")]
    CalibrationBracket,
}

/// Schedule row for a corporate bond with step-up coupons, sinking-fund principal, and embedded call/put options.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedOptionBondScheduleRow {
    /// Payment time in years (`> 0`, strictly increasing across rows).
    pub time: f64,
    /// Coupon cashflow per 100 initial face paid at `time` (`>= 0`).
    pub coupon_per_100: f64,
    /// Scheduled sinking-fund principal payment per 100 initial face at `time` (`>= 0`).
    pub sinking_principal_per_100: f64,
    /// Optional issuer call price per 100 remaining principal at `time` (`> 0`).
    pub call_price_per_100_remaining: Option<f64>,
    /// Optional holder put price per 100 remaining principal at `time` (`> 0`).
    pub put_price_per_100_remaining: Option<f64>,
}

/// Specification for embedded-option corporate bond OAS and effective risk analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedOptionBondSpec {
    /// Schedule of coupon, sinking-fund principal, call, and put dates.
    pub schedule: Vec<EmbeddedOptionBondScheduleRow>,
    /// Normal short-rate volatility (`>= 0`).
    pub short_rate_volatility: f64,
    /// Parallel curve shift size in basis points for effective risk (`> 0`).
    pub rate_bump_bps: f64,
}

/// Valuation, OAS decomposition, and effective duration/convexity report for an embedded-option corporate bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedOptionBondRiskReport {
    /// Option-free dirty price per 100 initial face at the given OAS.
    pub option_free_dirty_price: f64,
    /// Embedded-option bond dirty price per 100 initial face at the given OAS.
    pub model_dirty_price: f64,
    /// Pure callable bond dirty price (ignoring puts) at the given OAS.
    pub callable_only_dirty_price: f64,
    /// Pure putable bond dirty price (ignoring calls) at the given OAS.
    pub putable_only_dirty_price: f64,
    /// Value of the issuer's embedded call option.
    pub embedded_call_option_value: f64,
    /// Value of the holder's embedded put option.
    pub embedded_put_option_value: f64,
    /// Implied Option-Adjusted Spread (bps) calibrated to `market_dirty_price`.
    pub implied_oas_bps: f64,
    /// Zero-volatility spread (Z-spread, bps) of option-free cashflows.
    pub zero_volatility_spread_bps: f64,
    /// Effective duration.
    pub effective_duration: f64,
    /// Down-rate one-sided duration.
    pub down_rate_duration: f64,
    /// Up-rate one-sided duration.
    pub up_rate_duration: f64,
    /// Effective convexity.
    pub effective_convexity: f64,
}

fn validate_embedded_option_bond_spec(
    spec: &EmbeddedOptionBondSpec,
) -> Result<(), InstrumentError> {
    if spec.schedule.is_empty() {
        return Err(InstrumentError::InvalidRequest(
            "schedule must be non-empty".into(),
        ));
    }
    if !spec.short_rate_volatility.is_finite() || spec.short_rate_volatility < 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "short_rate_volatility must be finite and non-negative".into(),
        ));
    }
    if !spec.rate_bump_bps.is_finite() || spec.rate_bump_bps <= 0.0 || spec.rate_bump_bps > 500.0 {
        return Err(InstrumentError::InvalidRequest(
            "rate_bump_bps must be finite and in (0, 500]".into(),
        ));
    }
    let mut principal_sum = 0.0;
    let mut previous_time = 0.0;
    for row in &spec.schedule {
        if !row.time.is_finite()
            || row.time <= 0.0
            || row.time <= previous_time
            || !row.coupon_per_100.is_finite()
            || row.coupon_per_100 < 0.0
            || !row.sinking_principal_per_100.is_finite()
            || row.sinking_principal_per_100 < 0.0
        {
            return Err(InstrumentError::InvalidRequest(
                "schedule times and cashflows must be finite, positive/ordered, and non-negative"
                    .into(),
            ));
        }
        if let Some(call) = row.call_price_per_100_remaining
            && (!call.is_finite() || call <= 0.0)
        {
            return Err(InstrumentError::InvalidRequest(
                "call prices must be finite and positive".into(),
            ));
        }
        if let Some(put) = row.put_price_per_100_remaining
            && (!put.is_finite() || put <= 0.0)
        {
            return Err(InstrumentError::InvalidRequest(
                "put prices must be finite and positive".into(),
            ));
        }
        if let (Some(call), Some(put)) = (
            row.call_price_per_100_remaining,
            row.put_price_per_100_remaining,
        ) && put > call
        {
            return Err(InstrumentError::InvalidRequest(
                "put price cannot exceed call price on the same date".into(),
            ));
        }
        previous_time = row.time;
        principal_sum += row.sinking_principal_per_100;
    }
    if !principal_sum.is_finite() || (principal_sum - 100.0).abs() > 1e-6 {
        return Err(InstrumentError::InvalidRequest(
            "sinking-fund principal must sum to 100 per initial face".into(),
        ));
    }
    Ok(())
}

fn price_embedded_option_bond_variant(
    curve: &impl YieldTermStructure<f64>,
    spec: &EmbeddedOptionBondSpec,
    spread: f64,
    activate_calls: bool,
    activate_puts: bool,
) -> Result<f64, InstrumentError> {
    const SUBSTEPS_PER_PERIOD: usize = 8;

    if !spread.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "spread must be finite".into(),
        ));
    }
    let n = spec.schedule.len();
    if n == 0 {
        return Err(InstrumentError::InvalidRequest(
            "schedule must be non-empty".into(),
        ));
    }
    let total_steps = n * SUBSTEPS_PER_PERIOD;
    let curve_discount_zero = curve.discount_factor(0.0);
    if !curve_discount_zero.is_finite() || curve_discount_zero <= 0.0 {
        return Err(InstrumentError::Valuation(
            "curve discount factor at zero is invalid".into(),
        ));
    }
    let mut tau = vec![0.0_f64; total_steps + 1];
    for period in 0..n {
        let t_start = if period == 0 {
            0.0
        } else {
            spec.schedule[period - 1].time
        };
        let t_end = spec.schedule[period].time;
        let dt = (t_end - t_start) / SUBSTEPS_PER_PERIOD as f64;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(InstrumentError::Valuation(
                "schedule interval is invalid".into(),
            ));
        }
        for substep in 0..=SUBSTEPS_PER_PERIOD {
            let index = period * SUBSTEPS_PER_PERIOD + substep;
            if period == 0 && substep == 0 {
                tau[index] = 0.0;
            } else if substep > 0 {
                tau[index] = t_start + dt * substep as f64;
            }
        }
    }

    let mut mu = vec![0.0_f64; total_steps];
    let mut q = vec![1.0_f64];
    for m in 0..total_steps {
        let dt = tau[m + 1] - tau[m];
        if !dt.is_finite() || dt <= 0.0 {
            return Err(InstrumentError::Valuation(
                "lattice time step is invalid".into(),
            ));
        }
        let sqrt_dt = dt.sqrt();
        let df_target = curve.discount_factor(tau[m + 1]) / curve_discount_zero;
        if !df_target.is_finite() || df_target <= 0.0 {
            return Err(InstrumentError::Valuation(
                "curve discount factor is invalid".into(),
            ));
        }
        let mut uncalibrated_sum = 0.0_f64;
        for (j, q_j) in q.iter().enumerate().take(m + 1) {
            let offset_j = spec.short_rate_volatility * (2.0 * j as f64 - m as f64) * 0.5 * sqrt_dt;
            let term = *q_j * (-offset_j * dt).exp();
            if !offset_j.is_finite() || !term.is_finite() {
                return Err(InstrumentError::Valuation(
                    "lattice calibration state is non-finite".into(),
                ));
            }
            uncalibrated_sum += term;
        }
        if !uncalibrated_sum.is_finite() || uncalibrated_sum <= 0.0 {
            return Err(InstrumentError::Valuation(
                "lattice calibration sum is invalid".into(),
            ));
        }
        let calibrated_mu = (uncalibrated_sum / df_target).ln() / dt;
        if !calibrated_mu.is_finite() {
            return Err(InstrumentError::Valuation(
                "lattice calibration rate is non-finite".into(),
            ));
        }
        mu[m] = calibrated_mu;
        let mut next_q = vec![0.0_f64; m + 2];
        for (j, q_j) in q.iter().enumerate().take(m + 1) {
            let offset_j = spec.short_rate_volatility * (2.0 * j as f64 - m as f64) * 0.5 * sqrt_dt;
            let df_node = (-(mu[m] + offset_j) * dt).exp();
            if !df_node.is_finite() || df_node <= 0.0 {
                return Err(InstrumentError::Valuation(
                    "lattice node discount is invalid".into(),
                ));
            }
            let discounted_state_price = 0.5 * *q_j * df_node;
            next_q[j] += discounted_state_price;
            next_q[j + 1] += discounted_state_price;
        }
        if next_q
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(InstrumentError::Valuation(
                "lattice state prices are non-finite".into(),
            ));
        }
        q = next_q;
    }

    let mut cumulative_sink = vec![0.0_f64; n + 1];
    for index in 1..=n {
        cumulative_sink[index] =
            cumulative_sink[index - 1] + spec.schedule[index - 1].sinking_principal_per_100;
    }
    let final_row = spec.schedule[n - 1];
    let final_cashflow = final_row.coupon_per_100 + final_row.sinking_principal_per_100;
    if !final_cashflow.is_finite() || final_cashflow < 0.0 {
        return Err(InstrumentError::Valuation(
            "terminal cashflow is invalid".into(),
        ));
    }
    let mut values = vec![final_cashflow; total_steps + 1];
    for m in (0..total_steps).rev() {
        let dt = tau[m + 1] - tau[m];
        let sqrt_dt = dt.sqrt();
        if !sqrt_dt.is_finite() || sqrt_dt <= 0.0 {
            return Err(InstrumentError::Valuation(
                "lattice time step is invalid".into(),
            ));
        }
        let mut current_values = vec![0.0_f64; m + 1];
        for j in 0..=m {
            let offset_j = spec.short_rate_volatility * (2.0 * j as f64 - m as f64) * 0.5 * sqrt_dt;
            let r_node = mu[m] + spread + offset_j;
            let discount_node = (-r_node * dt).exp();
            let continuation = discount_node * 0.5 * (values[j] + values[j + 1]);
            if !offset_j.is_finite()
                || !r_node.is_finite()
                || !discount_node.is_finite()
                || !continuation.is_finite()
            {
                return Err(InstrumentError::Valuation(
                    "lattice short rate discount is non-finite".into(),
                ));
            }
            let mut node_value = continuation;
            if m > 0 && m % SUBSTEPS_PER_PERIOD == 0 {
                let payment_index = m / SUBSTEPS_PER_PERIOD - 1;
                let row = spec.schedule[payment_index];
                let remaining_after = 100.0 - cumulative_sink[payment_index + 1];
                if remaining_after > 1e-9 {
                    if activate_puts && let Some(put) = row.put_price_per_100_remaining {
                        node_value = node_value.max(remaining_after * (put / 100.0));
                    }
                    if activate_calls && let Some(call) = row.call_price_per_100_remaining {
                        node_value = node_value.min(remaining_after * (call / 100.0));
                    }
                }
                node_value += row.coupon_per_100 + row.sinking_principal_per_100;
            }
            current_values[j] = node_value;
            if !node_value.is_finite() {
                return Err(InstrumentError::Valuation(
                    "lattice value is non-finite".into(),
                ));
            }
        }
        values = current_values;
    }
    let price = values[0];
    if !price.is_finite() || price <= 0.0 {
        return Err(InstrumentError::Valuation(
            "lattice price is non-positive or non-finite".into(),
        ));
    }
    Ok(price)
}

fn price_option_free_cashflows(
    curve: &impl YieldTermStructure<f64>,
    spec: &EmbeddedOptionBondSpec,
    spread: f64,
) -> Result<f64, InstrumentError> {
    if !spread.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "spread must be finite".into(),
        ));
    }
    let mut price = 0.0;
    for row in &spec.schedule {
        let curve_discount = curve.discount_factor(row.time);
        let spread_discount = (-spread * row.time).exp();
        if !curve_discount.is_finite() || curve_discount <= 0.0 || !spread_discount.is_finite() {
            return Err(InstrumentError::Valuation(
                "option-free cashflow discount is non-finite".into(),
            ));
        }
        price +=
            (row.coupon_per_100 + row.sinking_principal_per_100) * curve_discount * spread_discount;
    }
    if !price.is_finite() || price <= 0.0 {
        return Err(InstrumentError::Valuation(
            "option-free cashflow price is non-positive or non-finite".into(),
        ));
    }
    Ok(price)
}

fn solve_embedded_option_bond_spread(
    target_price: f64,
    mut price_at: impl FnMut(f64) -> Result<f64, InstrumentError>,
) -> Result<f64, InstrumentError> {
    let mut low = -0.15;
    let mut high = 0.50;
    let low_price = price_at(low)?;
    let high_price = price_at(high)?;
    if !low_price.is_finite() || !high_price.is_finite() {
        return Err(InstrumentError::Valuation(
            "spread bracket valuation is non-finite".into(),
        ));
    }
    let lower_price = low_price.min(high_price);
    let upper_price = low_price.max(high_price);
    if target_price < lower_price || target_price > upper_price {
        return Err(InstrumentError::CalibrationBracket);
    }
    if (target_price - low_price).abs() <= 1e-14 {
        return Ok(low * 10_000.0);
    }
    if (target_price - high_price).abs() <= 1e-14 {
        return Ok(high * 10_000.0);
    }
    let decreasing = low_price >= high_price;
    for _ in 0..64 {
        let mid = 0.5 * (low + high);
        let mid_price = price_at(mid)?;
        if !mid_price.is_finite() {
            return Err(InstrumentError::Valuation(
                "spread bisection valuation is non-finite".into(),
            ));
        }
        if (mid_price - target_price).abs() <= 1e-14 {
            return Ok(mid * 10_000.0);
        }
        if decreasing {
            if mid_price > target_price {
                low = mid;
            } else {
                high = mid;
            }
        } else if mid_price < target_price {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(0.5 * (low + high) * 10_000.0)
}

/// Price a step-up, sinking-fund corporate bond with embedded calls and puts,
/// then report OAS and one-sided/effective rate risk.
pub fn evaluate_embedded_option_bond_oas_and_effective_risk(
    curve: &impl YieldTermStructure<f64>,
    spec: &EmbeddedOptionBondSpec,
    oas_bps: f64,
    market_dirty_price: f64,
) -> Result<EmbeddedOptionBondRiskReport, InstrumentError> {
    validate_embedded_option_bond_spec(spec)?;
    if !oas_bps.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "oas_bps must be finite".into(),
        ));
    }
    if !market_dirty_price.is_finite() || market_dirty_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "market_dirty_price must be finite and positive".into(),
        ));
    }
    let spread = oas_bps * 1e-4;
    let option_free_dirty_price = price_option_free_cashflows(curve, spec, spread)?;
    let model_dirty_price = price_embedded_option_bond_variant(curve, spec, spread, true, true)?;
    let callable_only_dirty_price =
        price_embedded_option_bond_variant(curve, spec, spread, true, false)?;
    let putable_only_dirty_price =
        price_embedded_option_bond_variant(curve, spec, spread, false, true)?;
    let embedded_call_option_value = (option_free_dirty_price - callable_only_dirty_price).max(0.0);
    let embedded_put_option_value = (putable_only_dirty_price - option_free_dirty_price).max(0.0);
    let implied_oas_bps = solve_embedded_option_bond_spread(market_dirty_price, |candidate| {
        price_embedded_option_bond_variant(curve, spec, candidate, true, true)
    })?;
    let zero_volatility_spread_bps =
        solve_embedded_option_bond_spread(market_dirty_price, |candidate| {
            price_option_free_cashflows(curve, spec, candidate)
        })?;
    let rate_bump = spec.rate_bump_bps * 1e-4;
    let price_minus =
        price_embedded_option_bond_variant(curve, spec, spread - rate_bump, true, true)?;
    let price_plus =
        price_embedded_option_bond_variant(curve, spec, spread + rate_bump, true, true)?;
    let effective_duration = (price_minus - price_plus) / (2.0 * model_dirty_price * rate_bump);
    let down_rate_duration = (price_minus - model_dirty_price) / (model_dirty_price * rate_bump);
    let up_rate_duration = (model_dirty_price - price_plus) / (model_dirty_price * rate_bump);
    let effective_convexity = (price_minus + price_plus - 2.0 * model_dirty_price)
        / (model_dirty_price * rate_bump * rate_bump);
    let report = EmbeddedOptionBondRiskReport {
        option_free_dirty_price,
        model_dirty_price,
        callable_only_dirty_price,
        putable_only_dirty_price,
        embedded_call_option_value,
        embedded_put_option_value,
        implied_oas_bps,
        zero_volatility_spread_bps,
        effective_duration,
        down_rate_duration,
        up_rate_duration,
        effective_convexity,
    };
    if [
        report.option_free_dirty_price,
        report.model_dirty_price,
        report.callable_only_dirty_price,
        report.putable_only_dirty_price,
        report.embedded_call_option_value,
        report.embedded_put_option_value,
        report.implied_oas_bps,
        report.zero_volatility_spread_bps,
        report.effective_duration,
        report.down_rate_duration,
        report.up_rate_duration,
        report.effective_convexity,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::Valuation(
            "embedded-option bond report is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LiabilityCashflowNode {
    pub payment_time: f64,
    pub liability_amount: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HedgingBondCashflowNode {
    pub payment_time: f64,
    pub cashflow_amount: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HedgingBondInstrumentSpec {
    pub instrument_id: String,
    pub cashflows: Vec<HedgingBondCashflowNode>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HedgingBondRiskSummary {
    pub instrument_id: String,
    pub dirty_price: f64,
    pub macaulay_duration: f64,
    pub parallel_dv01: f64,
    pub convexity: f64,
    pub key_rate_dv01s: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondImmunizationSpec {
    pub liabilities: Vec<LiabilityCashflowNode>,
    pub key_rate_tenors: Vec<f64>,
    pub hedging_instruments: Vec<HedgingBondInstrumentSpec>,
    pub ridge_regularization: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortfolioImmunizationReport {
    pub liability_pv: f64,
    pub liability_macaulay_duration: f64,
    pub liability_parallel_dv01: f64,
    pub liability_convexity: f64,
    pub liability_key_rate_dv01s: Vec<f64>,
    pub instrument_summaries: Vec<HedgingBondRiskSummary>,
    pub krd_immunized_notionals: Vec<f64>,
    pub immunized_portfolio_pv: f64,
    pub immunized_portfolio_parallel_dv01: f64,
    pub immunized_portfolio_convexity: f64,
    pub redington_convexity_surplus: f64,
    pub is_redington_immunized: bool,
    pub max_key_rate_dv01_residual: f64,
}

fn key_rate_tent_weights(payment_time: f64, tenors: &[f64]) -> Vec<f64> {
    let count = tenors.len();
    let mut weights = vec![0.0; count];
    if count == 1 {
        weights[0] = 1.0;
        return weights;
    }
    if payment_time <= tenors[0] {
        weights[0] = 1.0;
        return weights;
    }
    if payment_time >= tenors[count - 1] {
        weights[count - 1] = 1.0;
        return weights;
    }
    let mut index = 0;
    while index + 1 < count {
        if payment_time <= tenors[index + 1] {
            let alpha = (payment_time - tenors[index]) / (tenors[index + 1] - tenors[index]);
            weights[index] = 1.0 - alpha;
            weights[index + 1] = alpha;
            return weights;
        }
        index += 1;
    }
    weights[count - 1] = 1.0;
    weights
}

fn value_cashflow_stream(
    curve: &impl YieldTermStructure<f64>,
    cashflows: &[(f64, f64)],
    key_rate_tenors: &[f64],
) -> Result<(f64, f64, f64, f64, Vec<f64>), InstrumentError> {
    let mut pv = 0.0;
    let mut first_moment = 0.0;
    let mut second_moment = 0.0;
    let mut key_rate_first_moments = vec![0.0; key_rate_tenors.len()];
    for &(payment_time, amount) in cashflows {
        let discount_factor = curve.discount_factor(payment_time);
        if !discount_factor.is_finite() || discount_factor <= 0.0 {
            return Err(InstrumentError::Valuation(
                "curve discount factor must be finite and positive".into(),
            ));
        }
        let discounted_cashflow = amount * discount_factor;
        let weighted_time = payment_time * amount * discount_factor;
        let weighted_time_squared = payment_time * payment_time * amount * discount_factor;
        pv += discounted_cashflow;
        first_moment += weighted_time;
        second_moment += weighted_time_squared;
        let weights = key_rate_tent_weights(payment_time, key_rate_tenors);
        let mut key = 0;
        while key < key_rate_tenors.len() {
            key_rate_first_moments[key] += weights[key] * payment_time * amount * discount_factor;
            key += 1;
        }
    }
    if !pv.is_finite()
        || pv <= 0.0
        || !first_moment.is_finite()
        || !second_moment.is_finite()
        || key_rate_first_moments
            .iter()
            .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::Valuation(
            "cashflow stream valuation is non-finite".into(),
        ));
    }
    let macaulay_duration = first_moment / pv;
    let parallel_dv01 = 1e-4 * first_moment;
    let convexity = second_moment / pv;
    let key_rate_dv01s = key_rate_first_moments
        .into_iter()
        .map(|moment| 1e-4 * moment)
        .collect::<Vec<_>>();
    if !macaulay_duration.is_finite()
        || !parallel_dv01.is_finite()
        || !convexity.is_finite()
        || key_rate_dv01s.iter().any(|value| !value.is_finite())
    {
        return Err(InstrumentError::Valuation(
            "cashflow stream risk metrics are non-finite".into(),
        ));
    }
    Ok((
        pv,
        macaulay_duration,
        parallel_dv01,
        convexity,
        key_rate_dv01s,
    ))
}

fn solve_square_linear_system(matrix: &[Vec<f64>], rhs: &[f64]) -> Option<Vec<f64>> {
    let dimension = rhs.len();
    if dimension == 0
        || matrix.len() != dimension
        || matrix.iter().any(|row| row.len() != dimension)
    {
        return None;
    }
    let mut augmented = vec![vec![0.0; dimension + 1]; dimension];
    let mut row = 0;
    while row < dimension {
        let mut column = 0;
        while column < dimension {
            augmented[row][column] = matrix[row][column];
            column += 1;
        }
        augmented[row][dimension] = rhs[row];
        row += 1;
    }
    let mut pivot_column = 0;
    while pivot_column < dimension {
        let mut pivot_row = pivot_column;
        let mut candidate_row = pivot_column + 1;
        while candidate_row < dimension {
            if augmented[candidate_row][pivot_column].abs()
                > augmented[pivot_row][pivot_column].abs()
            {
                pivot_row = candidate_row;
            }
            candidate_row += 1;
        }
        let pivot = augmented[pivot_row][pivot_column];
        if !pivot.is_finite() || pivot.abs() <= 1e-14 {
            return None;
        }
        if pivot_row != pivot_column {
            augmented.swap(pivot_row, pivot_column);
        }
        let mut eliminate_row = pivot_column + 1;
        while eliminate_row < dimension {
            let factor =
                augmented[eliminate_row][pivot_column] / augmented[pivot_column][pivot_column];
            if !factor.is_finite() {
                return None;
            }
            augmented[eliminate_row][pivot_column] = 0.0;
            let mut column = pivot_column + 1;
            while column <= dimension {
                augmented[eliminate_row][column] -= factor * augmented[pivot_column][column];
                column += 1;
            }
            eliminate_row += 1;
        }
        pivot_column += 1;
    }
    let mut solution = vec![0.0; dimension];
    let mut reverse = dimension;
    while reverse > 0 {
        let row_index = reverse - 1;
        let mut value = augmented[row_index][dimension];
        let mut column = row_index + 1;
        while column < dimension {
            value -= augmented[row_index][column] * solution[column];
            column += 1;
        }
        let diagonal = augmented[row_index][row_index];
        if !diagonal.is_finite() || diagonal.abs() <= 1e-14 {
            return None;
        }
        solution[row_index] = value / diagonal;
        if !solution[row_index].is_finite() {
            return None;
        }
        reverse -= 1;
    }
    Some(solution)
}

fn solve_regularized_hedge_system(
    design: &[Vec<f64>],
    target: &[f64],
    ridge: f64,
) -> Option<Vec<f64>> {
    let row_count = design.len();
    if row_count == 0 || design.iter().any(|row| row.is_empty()) || target.len() != row_count {
        return None;
    }
    let column_count = design[0].len();
    if design.iter().any(|row| row.len() != column_count) {
        return None;
    }
    let lambda = ridge.max(1e-12);
    if column_count <= row_count {
        let mut normal = vec![vec![0.0; column_count]; column_count];
        let mut normal_rhs = vec![0.0; column_count];
        let mut i = 0;
        while i < column_count {
            normal[i][i] = lambda;
            let mut j = 0;
            while j < column_count {
                let mut value = 0.0;
                let mut row = 0;
                while row < row_count {
                    value += design[row][i] * design[row][j];
                    row += 1;
                }
                normal[i][j] += value;
                j += 1;
            }
            let mut row = 0;
            while row < row_count {
                normal_rhs[i] += design[row][i] * target[row];
                row += 1;
            }
            i += 1;
        }
        solve_square_linear_system(&normal, &normal_rhs)
    } else {
        let mut gram = vec![vec![0.0; row_count]; row_count];
        let mut i = 0;
        while i < row_count {
            gram[i][i] = lambda;
            let mut j = 0;
            while j < row_count {
                let mut value = 0.0;
                let mut column = 0;
                while column < column_count {
                    value += design[i][column] * design[j][column];
                    column += 1;
                }
                gram[i][j] += value;
                j += 1;
            }
            i += 1;
        }
        let dual_solution = solve_square_linear_system(&gram, target)?;
        let mut solution = vec![0.0; column_count];
        let mut column = 0;
        while column < column_count {
            let mut value = 0.0;
            let mut row = 0;
            while row < row_count {
                value += design[row][column] * dual_solution[row];
                row += 1;
            }
            solution[column] = value;
            column += 1;
        }
        Some(solution)
    }
}

/// Match liability present value and tent-function key-rate sensitivities with
/// a regularized deterministic bond hedge, and verify Redington convexity.
pub fn immunize_liability_stream_with_key_rate_and_cashflow_matching(
    curve: &impl YieldTermStructure<f64>,
    spec: &BondImmunizationSpec,
) -> Result<PortfolioImmunizationReport, InstrumentError> {
    if spec.liabilities.is_empty()
        || spec.key_rate_tenors.is_empty()
        || spec.hedging_instruments.is_empty()
    {
        return Err(InstrumentError::InvalidRequest(
            "liabilities, key-rate tenors, and hedging instruments are required".into(),
        ));
    }
    if !spec.ridge_regularization.is_finite()
        || spec.ridge_regularization < 0.0
        || spec.ridge_regularization > 1.0
    {
        return Err(InstrumentError::InvalidRequest(
            "ridge_regularization must be finite and in [0, 1]".into(),
        ));
    }
    for liability in &spec.liabilities {
        if !liability.payment_time.is_finite()
            || liability.payment_time <= 0.0
            || !liability.liability_amount.is_finite()
            || liability.liability_amount <= 0.0
        {
            return Err(InstrumentError::InvalidRequest(
                "liability nodes must be finite and strictly positive".into(),
            ));
        }
    }
    if spec
        .key_rate_tenors
        .iter()
        .any(|tenor| !tenor.is_finite() || *tenor <= 0.0)
        || spec
            .key_rate_tenors
            .windows(2)
            .any(|window| window[0] >= window[1])
    {
        return Err(InstrumentError::InvalidRequest(
            "key-rate tenors must be finite, positive, and strictly increasing".into(),
        ));
    }
    let mut instrument_ids = BTreeSet::new();
    for instrument in &spec.hedging_instruments {
        if instrument.instrument_id.is_empty()
            || !instrument_ids.insert(instrument.instrument_id.clone())
        {
            return Err(InstrumentError::InvalidRequest(
                "hedging instrument identifiers must be non-empty and unique".into(),
            ));
        }
        if instrument.cashflows.is_empty()
            || instrument.cashflows.iter().any(|cashflow| {
                !cashflow.payment_time.is_finite()
                    || cashflow.payment_time <= 0.0
                    || !cashflow.cashflow_amount.is_finite()
                    || cashflow.cashflow_amount <= 0.0
            })
        {
            return Err(InstrumentError::InvalidRequest(
                "hedging cashflows must be non-empty, finite, and positive".into(),
            ));
        }
    }

    let liability_cashflows = spec
        .liabilities
        .iter()
        .map(|node| (node.payment_time, node.liability_amount))
        .collect::<Vec<_>>();
    let (
        liability_pv,
        liability_macaulay_duration,
        liability_parallel_dv01,
        liability_convexity,
        liability_key_rate_dv01s,
    ) = value_cashflow_stream(curve, &liability_cashflows, &spec.key_rate_tenors)?;

    let mut instrument_summaries = Vec::with_capacity(spec.hedging_instruments.len());
    for instrument in &spec.hedging_instruments {
        let cashflows = instrument
            .cashflows
            .iter()
            .map(|cashflow| (cashflow.payment_time, cashflow.cashflow_amount))
            .collect::<Vec<_>>();
        let (dirty_price, macaulay_duration, parallel_dv01, convexity, key_rate_dv01s) =
            value_cashflow_stream(curve, &cashflows, &spec.key_rate_tenors)?;
        instrument_summaries.push(HedgingBondRiskSummary {
            instrument_id: instrument.instrument_id.clone(),
            dirty_price,
            macaulay_duration,
            parallel_dv01,
            convexity,
            key_rate_dv01s,
        });
    }

    let row_count = spec.key_rate_tenors.len() + 1;
    let column_count = instrument_summaries.len();
    let mut target = vec![0.0; row_count];
    target[0] = liability_pv;
    let mut key = 0;
    while key < spec.key_rate_tenors.len() {
        target[key + 1] = liability_key_rate_dv01s[key];
        key += 1;
    }
    let mut design = vec![vec![0.0; column_count]; row_count];
    let mut column = 0;
    while column < column_count {
        design[0][column] = instrument_summaries[column].dirty_price;
        let mut key_index = 0;
        while key_index < spec.key_rate_tenors.len() {
            design[key_index + 1][column] = instrument_summaries[column].key_rate_dv01s[key_index];
            key_index += 1;
        }
        column += 1;
    }
    let notionals = if column_count == row_count && spec.ridge_regularization == 0.0 {
        match solve_square_linear_system(&design, &target) {
            Some(solution) => solution,
            None => solve_regularized_hedge_system(&design, &target, 1e-10).ok_or_else(|| {
                InstrumentError::Valuation("hedging linear system is singular".into())
            })?,
        }
    } else {
        solve_regularized_hedge_system(&design, &target, spec.ridge_regularization).ok_or_else(
            || InstrumentError::Valuation("hedging linear system could not be solved".into()),
        )?
    };
    if notionals.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "hedging notionals are non-finite".into(),
        ));
    }

    let mut immunized_portfolio_pv = 0.0;
    let mut immunized_portfolio_parallel_dv01 = 0.0;
    let mut convexity_numerator = 0.0;
    let mut max_key_rate_dv01_residual: f64 = 0.0;
    let mut key_index = 0;
    while key_index < spec.key_rate_tenors.len() {
        let mut hedged_key_rate_dv01 = 0.0;
        let mut instrument_index = 0;
        while instrument_index < column_count {
            hedged_key_rate_dv01 += notionals[instrument_index]
                * instrument_summaries[instrument_index].key_rate_dv01s[key_index];
            instrument_index += 1;
        }
        max_key_rate_dv01_residual = max_key_rate_dv01_residual
            .max((hedged_key_rate_dv01 - liability_key_rate_dv01s[key_index]).abs());
        key_index += 1;
    }
    let mut instrument_index = 0;
    while instrument_index < column_count {
        let summary = &instrument_summaries[instrument_index];
        immunized_portfolio_pv += notionals[instrument_index] * summary.dirty_price;
        immunized_portfolio_parallel_dv01 += notionals[instrument_index] * summary.parallel_dv01;
        convexity_numerator +=
            notionals[instrument_index] * summary.dirty_price * summary.convexity;
        instrument_index += 1;
    }
    if !immunized_portfolio_pv.is_finite()
        || !immunized_portfolio_parallel_dv01.is_finite()
        || !convexity_numerator.is_finite()
        || !max_key_rate_dv01_residual.is_finite()
        || immunized_portfolio_pv.abs() <= 1e-14
    {
        return Err(InstrumentError::Valuation(
            "immunized portfolio metrics are non-finite or have zero present value".into(),
        ));
    }
    let immunized_portfolio_convexity = convexity_numerator / immunized_portfolio_pv;
    let redington_convexity_surplus = immunized_portfolio_convexity - liability_convexity;
    if !immunized_portfolio_convexity.is_finite() || !redington_convexity_surplus.is_finite() {
        return Err(InstrumentError::Valuation(
            "Redington convexity metrics are non-finite".into(),
        ));
    }
    let is_redington_immunized = (immunized_portfolio_pv - liability_pv).abs()
        <= 1e-4 * liability_pv
        && (immunized_portfolio_parallel_dv01 - liability_parallel_dv01).abs()
            <= 1e-4 * liability_parallel_dv01.max(1e-8)
        && redington_convexity_surplus >= -1e-6;
    Ok(PortfolioImmunizationReport {
        liability_pv,
        liability_macaulay_duration,
        liability_parallel_dv01,
        liability_convexity,
        liability_key_rate_dv01s,
        instrument_summaries,
        krd_immunized_notionals: notionals,
        immunized_portfolio_pv,
        immunized_portfolio_parallel_dv01,
        immunized_portfolio_convexity,
        redington_convexity_surplus,
        is_redington_immunized,
        max_key_rate_dv01_residual,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LmmRebonatoSwaptionSpec {
    pub notional: f64,
    pub swaption_expiry_years: f64,
    pub accrual_period_years: f64,
    pub spot_discount_rate_to_expiry: f64,
    pub strike_swap_rate: f64,
    pub correlation_decay_beta: f64,
    pub forward_rates: Vec<f64>,
    pub forward_rate_volatilities: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LmmRebonatoSwaptionReport {
    pub discount_factor_to_expiry: f64,
    pub swap_annuity_per_unit_notional: f64,
    pub forward_par_swap_rate: f64,
    pub rebonato_effective_swaption_volatility: f64,
    pub payer_swaption_pv: f64,
    pub receiver_swaption_pv: f64,
    pub swaption_put_call_parity_rhs: f64,
    pub swaption_put_call_parity_residual: f64,
}

pub fn evaluate_lmm_rebonato_swaption_volatility_and_pricing(
    spec: &LmmRebonatoSwaptionSpec,
) -> Result<LmmRebonatoSwaptionReport, InstrumentError> {
    let valid = spec.notional.is_finite()
        && spec.notional > 0.0
        && spec.swaption_expiry_years.is_finite()
        && spec.swaption_expiry_years > 0.0
        && spec.swaption_expiry_years <= 20.0
        && spec.accrual_period_years.is_finite()
        && spec.accrual_period_years > 0.0
        && spec.accrual_period_years <= 1.0
        && spec.spot_discount_rate_to_expiry.is_finite()
        && (-0.02..=0.25).contains(&spec.spot_discount_rate_to_expiry)
        && spec.strike_swap_rate.is_finite()
        && spec.strike_swap_rate > 0.0
        && spec.strike_swap_rate <= 0.30
        && spec.correlation_decay_beta.is_finite()
        && (0.0..=5.0).contains(&spec.correlation_decay_beta)
        && !spec.forward_rates.is_empty()
        && spec.forward_rates.len() <= 60
        && spec.forward_rates.len() == spec.forward_rate_volatilities.len()
        && spec
            .forward_rates
            .iter()
            .all(|rate| rate.is_finite() && *rate > 0.0 && *rate <= 0.30)
        && spec
            .forward_rate_volatilities
            .iter()
            .all(|volatility| volatility.is_finite() && *volatility > 0.0 && *volatility <= 2.0);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "LMM Rebonato swaption fields are outside their finite domains".into(),
        ));
    }

    let discount_factor_to_expiry =
        (-spec.spot_discount_rate_to_expiry * spec.swaption_expiry_years).exp();
    let n = spec.forward_rates.len();
    let mut discount_factors = Vec::with_capacity(n);
    let mut df = discount_factor_to_expiry;
    for &f_i in &spec.forward_rates {
        df /= 1.0 + spec.accrual_period_years * f_i;
        discount_factors.push(df);
    }
    let swap_annuity_per_unit_notional: f64 = discount_factors
        .iter()
        .map(|&p_i| spec.accrual_period_years * p_i)
        .sum();
    let weights: Vec<f64> = discount_factors
        .iter()
        .map(|&p_i| (spec.accrual_period_years * p_i) / swap_annuity_per_unit_notional)
        .collect();
    let forward_par_swap_rate: f64 = weights
        .iter()
        .zip(spec.forward_rates.iter())
        .map(|(&w_i, &f_i)| w_i * f_i)
        .sum();
    let mut var_sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            let dt = ((i as f64 - j as f64).abs()) * spec.accrual_period_years;
            let rho_ij = (-spec.correlation_decay_beta * dt).exp();
            var_sum += weights[i]
                * weights[j]
                * spec.forward_rates[i]
                * spec.forward_rates[j]
                * rho_ij
                * spec.forward_rate_volatilities[i]
                * spec.forward_rate_volatilities[j]
                / forward_par_swap_rate.powi(2);
        }
    }
    let rebonato_effective_swaption_volatility = var_sum.max(0.0).sqrt();
    let v = rebonato_effective_swaption_volatility * spec.swaption_expiry_years.sqrt();
    let d1 =
        (brc_log_price_ratio(forward_par_swap_rate, spec.strike_swap_rate) + 0.5 * v.powi(2)) / v;
    let d2 = d1 - v;
    let payer_swaption_pv = spec.notional
        * swap_annuity_per_unit_notional
        * (forward_par_swap_rate * ql_math::norm_cdf(d1)
            - spec.strike_swap_rate * ql_math::norm_cdf(d2))
        .max(0.0);
    let receiver_swaption_pv = spec.notional
        * swap_annuity_per_unit_notional
        * (spec.strike_swap_rate * ql_math::norm_cdf(-d2)
            - forward_par_swap_rate * ql_math::norm_cdf(-d1))
        .max(0.0);
    let swaption_put_call_parity_rhs = spec.notional
        * swap_annuity_per_unit_notional
        * (forward_par_swap_rate - spec.strike_swap_rate);
    let swaption_put_call_parity_residual =
        ((payer_swaption_pv - receiver_swaption_pv) - swaption_put_call_parity_rhs).abs();
    let report = LmmRebonatoSwaptionReport {
        discount_factor_to_expiry,
        swap_annuity_per_unit_notional,
        forward_par_swap_rate,
        rebonato_effective_swaption_volatility,
        payer_swaption_pv,
        receiver_swaption_pv,
        swaption_put_call_parity_rhs,
        swaption_put_call_parity_residual,
    };
    if [
        report.discount_factor_to_expiry,
        report.swap_annuity_per_unit_notional,
        report.forward_par_swap_rate,
        report.rebonato_effective_swaption_volatility,
        report.payer_swaption_pv,
        report.receiver_swaption_pv,
        report.swaption_put_call_parity_rhs,
        report.swaption_put_call_parity_residual,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || [
            report.discount_factor_to_expiry,
            report.swap_annuity_per_unit_notional,
            report.forward_par_swap_rate,
            report.rebonato_effective_swaption_volatility,
        ]
        .iter()
        .any(|value| *value < f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::Valuation(
            "LMM Rebonato swaption result is non-finite or underflowed".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LittermanScheinkmanCurveFactorHedgeSpec {
    pub nelson_siegel_decay_lambda: f64,
    pub key_rate_tenors_years: Vec<f64>,
    pub target_key_rate_dv01s: Vec<f64>,
    pub short_benchmark_tenor_years: f64,
    pub belly_benchmark_tenor_years: f64,
    pub long_benchmark_tenor_years: f64,
    pub scenario_level_shift_bps: f64,
    pub scenario_slope_shift_bps: f64,
    pub scenario_curvature_shift_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LittermanScheinkmanCurveFactorHedgeReport {
    pub target_level_dv01: f64,
    pub target_slope_dv01: f64,
    pub target_curvature_dv01: f64,
    pub short_benchmark_hedge_dv01: f64,
    pub belly_benchmark_hedge_dv01: f64,
    pub long_benchmark_hedge_dv01: f64,
    pub unhedged_scenario_pnl: f64,
    pub factor_hedged_residual_pnl: f64,
}

pub fn evaluate_litterman_scheinkman_three_factor_curve_decomposition_and_hedge(
    spec: &LittermanScheinkmanCurveFactorHedgeSpec,
) -> Result<LittermanScheinkmanCurveFactorHedgeReport, InstrumentError> {
    let finite_scalar_inputs = [
        spec.nelson_siegel_decay_lambda,
        spec.short_benchmark_tenor_years,
        spec.belly_benchmark_tenor_years,
        spec.long_benchmark_tenor_years,
        spec.scenario_level_shift_bps,
        spec.scenario_slope_shift_bps,
        spec.scenario_curvature_shift_bps,
    ];
    if finite_scalar_inputs.iter().any(|value| !value.is_finite())
        || !(0.05..=2.0).contains(&spec.nelson_siegel_decay_lambda)
        || spec.key_rate_tenors_years.is_empty()
        || spec.key_rate_tenors_years.len() > 30
        || spec.key_rate_tenors_years.len() != spec.target_key_rate_dv01s.len()
        || spec
            .key_rate_tenors_years
            .iter()
            .any(|tenor| !tenor.is_finite() || *tenor <= 0.0 || *tenor > 50.0)
        || spec
            .target_key_rate_dv01s
            .iter()
            .any(|dv01| !dv01.is_finite() || dv01.abs() > 1_000_000.0)
        || !(spec.short_benchmark_tenor_years > 0.0
            && spec.short_benchmark_tenor_years < spec.belly_benchmark_tenor_years
            && spec.belly_benchmark_tenor_years < spec.long_benchmark_tenor_years
            && spec.long_benchmark_tenor_years <= 50.0)
        || !(-200.0..=200.0).contains(&spec.scenario_level_shift_bps)
        || !(-200.0..=200.0).contains(&spec.scenario_slope_shift_bps)
        || !(-200.0..=200.0).contains(&spec.scenario_curvature_shift_bps)
    {
        return Err(InstrumentError::InvalidRequest(
            "Litterman--Scheinkman curve-factor hedge inputs are outside the finite domain".into(),
        ));
    }

    let factor_loadings = |tenor: f64| {
        let x = spec.nelson_siegel_decay_lambda * tenor;
        let factor = if x.abs() < 1e-4 {
            1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0
        } else {
            -(-x).exp_m1() / x
        };
        let l1 = 1.0;
        let l2 = factor - 0.5;
        let l3 = factor - (-x).exp();
        (l1, l2, l3)
    };

    let mut target_level_dv01 = 0.0;
    let mut target_slope_dv01 = 0.0;
    let mut target_curvature_dv01 = 0.0;
    for (tenor, dv01) in spec
        .key_rate_tenors_years
        .iter()
        .zip(spec.target_key_rate_dv01s.iter())
    {
        let (l1, l2, l3) = factor_loadings(*tenor);
        target_level_dv01 += dv01 * l1;
        target_slope_dv01 += dv01 * l2;
        target_curvature_dv01 += dv01 * l3;
    }

    let (_, short_slope, short_curvature) = factor_loadings(spec.short_benchmark_tenor_years);
    let (_, belly_slope, belly_curvature) = factor_loadings(spec.belly_benchmark_tenor_years);
    let (_, long_slope, long_curvature) = factor_loadings(spec.long_benchmark_tenor_years);
    let matrix = [
        [1.0, 1.0, 1.0],
        [short_slope, belly_slope, long_slope],
        [short_curvature, belly_curvature, long_curvature],
    ];
    let rhs = [
        -target_level_dv01,
        -target_slope_dv01,
        -target_curvature_dv01,
    ];
    let determinant = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let det = determinant(matrix);
    if !det.is_finite() || det.abs() <= 1e-10 {
        return Err(InstrumentError::Valuation(
            "Litterman--Scheinkman benchmark loading matrix is singular".into(),
        ));
    }

    let mut solved_hedges = [0.0_f64; 3];
    for column in 0..3 {
        let mut replaced = matrix;
        for row in 0..3 {
            replaced[row][column] = rhs[row];
        }
        solved_hedges[column] = determinant(replaced) / det;
    }
    let short_benchmark_hedge_dv01 = solved_hedges[0];
    let belly_benchmark_hedge_dv01 = solved_hedges[1];
    let long_benchmark_hedge_dv01 = solved_hedges[2];
    let unhedged_scenario_pnl = -(target_level_dv01 * spec.scenario_level_shift_bps
        + target_slope_dv01 * spec.scenario_slope_shift_bps
        + target_curvature_dv01 * spec.scenario_curvature_shift_bps);
    let net_level_dv01 = target_level_dv01
        + short_benchmark_hedge_dv01
        + belly_benchmark_hedge_dv01
        + long_benchmark_hedge_dv01;
    let net_slope_dv01 = target_slope_dv01
        + short_benchmark_hedge_dv01 * short_slope
        + belly_benchmark_hedge_dv01 * belly_slope
        + long_benchmark_hedge_dv01 * long_slope;
    let net_curvature_dv01 = target_curvature_dv01
        + short_benchmark_hedge_dv01 * short_curvature
        + belly_benchmark_hedge_dv01 * belly_curvature
        + long_benchmark_hedge_dv01 * long_curvature;
    let factor_hedged_residual_pnl = -(net_level_dv01 * spec.scenario_level_shift_bps
        + net_slope_dv01 * spec.scenario_slope_shift_bps
        + net_curvature_dv01 * spec.scenario_curvature_shift_bps);

    let report = LittermanScheinkmanCurveFactorHedgeReport {
        target_level_dv01,
        target_slope_dv01,
        target_curvature_dv01,
        short_benchmark_hedge_dv01,
        belly_benchmark_hedge_dv01,
        long_benchmark_hedge_dv01,
        unhedged_scenario_pnl,
        factor_hedged_residual_pnl,
    };
    let report_values = [
        report.target_level_dv01,
        report.target_slope_dv01,
        report.target_curvature_dv01,
        report.short_benchmark_hedge_dv01,
        report.belly_benchmark_hedge_dv01,
        report.long_benchmark_hedge_dv01,
        report.unhedged_scenario_pnl,
        report.factor_hedged_residual_pnl,
    ];
    if report_values.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Litterman--Scheinkman curve-factor hedge result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlackKarasinskiLogNormalShortRateSpec {
    pub initial_short_rate: f64,
    pub mean_reversion_speed_kappa: f64,
    pub long_run_log_rate_theta: f64,
    pub log_short_rate_volatility_sigma: f64,
    pub maturity_years: f64,
    pub lattice_steps: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlackKarasinskiLogNormalShortRateReport {
    pub terminal_log_rate_mean: f64,
    pub terminal_log_rate_variance: f64,
    pub terminal_expected_short_rate: f64,
    pub terminal_short_rate_std_dev: f64,
    pub lattice_zcb_price: f64,
    pub lattice_continuously_compounded_yield: f64,
    pub deterministic_mean_rate_zcb_proxy: f64,
}

pub fn evaluate_black_karasinski_lognormal_short_rate_bond(
    spec: &BlackKarasinskiLogNormalShortRateSpec,
) -> Result<BlackKarasinskiLogNormalShortRateReport, InstrumentError> {
    let valid = [
        spec.initial_short_rate,
        spec.mean_reversion_speed_kappa,
        spec.long_run_log_rate_theta,
        spec.log_short_rate_volatility_sigma,
        spec.maturity_years,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.0005..=0.25).contains(&spec.initial_short_rate)
        && (0.02..=5.0).contains(&spec.mean_reversion_speed_kappa)
        && (-8.0..=-1.0).contains(&spec.long_run_log_rate_theta)
        && (0.02..=1.0).contains(&spec.log_short_rate_volatility_sigma)
        && (0.10..=30.0).contains(&spec.maturity_years)
        && (8..=200).contains(&spec.lattice_steps);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Black-Karasinski log-normal short-rate input is invalid".into(),
        ));
    }

    let x0 = spec.initial_short_rate.ln();
    let exp_kt = (-spec.mean_reversion_speed_kappa * spec.maturity_years).exp();
    let terminal_log_rate_mean =
        spec.long_run_log_rate_theta + (x0 - spec.long_run_log_rate_theta) * exp_kt;
    let terminal_log_rate_variance = (spec.log_short_rate_volatility_sigma.powi(2)
        / (2.0 * spec.mean_reversion_speed_kappa))
        * -(-2.0 * spec.mean_reversion_speed_kappa * spec.maturity_years).exp_m1();
    let terminal_expected_short_rate =
        (terminal_log_rate_mean + 0.5 * terminal_log_rate_variance).exp();
    let terminal_short_rate_std_dev = (terminal_expected_short_rate.powi(2)
        * terminal_log_rate_variance.exp_m1())
    .max(0.0)
    .sqrt();

    let n = spec.lattice_steps;
    let dt = spec.maturity_years / (n as f64);
    let dx = spec.log_short_rate_volatility_sigma * dt.sqrt();
    let mut values = vec![1.0_f64; n + 1];
    for step in (0..n).rev() {
        let t = (step as f64) * dt;
        let m_t = spec.long_run_log_rate_theta
            + (x0 - spec.long_run_log_rate_theta) * (-spec.mean_reversion_speed_kappa * t).exp();
        for j in 0..=step {
            let signed_node = (2 * j) as isize - step as isize;
            let x_node = m_t + (signed_node as f64) * 0.5 * dx;
            let r_node = x_node.exp();
            let p_up = (0.5
                * (1.0 - spec.mean_reversion_speed_kappa * (signed_node as f64) * 0.5 * dt))
                .clamp(0.05, 0.95);
            values[j] = (-r_node * dt).exp() * (p_up * values[j + 1] + (1.0 - p_up) * values[j]);
        }
    }
    let lattice_zcb_price = values[0];
    let lattice_continuously_compounded_yield = -lattice_zcb_price.ln() / spec.maturity_years;

    let mut integral_e_r = 0.0;
    for step in 0..n {
        let t_mid = ((step as f64) + 0.5) * dt;
        let mean_mid = spec.long_run_log_rate_theta
            + (x0 - spec.long_run_log_rate_theta)
                * (-spec.mean_reversion_speed_kappa * t_mid).exp();
        let variance_mid = (spec.log_short_rate_volatility_sigma.powi(2)
            / (2.0 * spec.mean_reversion_speed_kappa))
            * -(-2.0 * spec.mean_reversion_speed_kappa * t_mid).exp_m1();
        let expected_rate_mid = (mean_mid + 0.5 * variance_mid).exp();
        integral_e_r += expected_rate_mid * dt;
    }
    let deterministic_mean_rate_zcb_proxy = (-integral_e_r).exp();

    let report = BlackKarasinskiLogNormalShortRateReport {
        terminal_log_rate_mean,
        terminal_log_rate_variance,
        terminal_expected_short_rate,
        terminal_short_rate_std_dev,
        lattice_zcb_price,
        lattice_continuously_compounded_yield,
        deterministic_mean_rate_zcb_proxy,
    };
    let numeric_fields = [
        report.terminal_log_rate_mean,
        report.terminal_log_rate_variance,
        report.terminal_expected_short_rate,
        report.terminal_short_rate_std_dev,
        report.lattice_zcb_price,
        report.lattice_continuously_compounded_yield,
        report.deterministic_mean_rate_zcb_proxy,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.lattice_zcb_price < f64::MIN_POSITIVE
        || report.deterministic_mean_rate_zcb_proxy < f64::MIN_POSITIVE
        || report.terminal_expected_short_rate < f64::MIN_POSITIVE
        || report.terminal_log_rate_variance < f64::MIN_POSITIVE
        || report.terminal_short_rate_std_dev < f64::MIN_POSITIVE
        || report.lattice_continuously_compounded_yield < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Black-Karasinski log-normal short-rate result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HullWhiteOneFactorCurveFitAndOptionSpec {
    pub mean_reversion_speed_a: f64,
    pub short_rate_volatility_sigma: f64,
    pub option_expiry_years: f64,
    pub bond_maturity_years: f64,
    pub market_df_to_option_expiry: f64,
    pub market_df_to_bond_maturity: f64,
    pub market_instantaneous_forward_at_expiry: f64,
    pub market_forward_slope_at_expiry: f64,
    pub strike_bond_price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HullWhiteOneFactorCurveFitAndOptionReport {
    pub calibrated_drift_theta_at_expiry: f64,
    pub affine_b_expiry_to_maturity: f64,
    pub affine_ln_a_expiry_to_maturity: f64,
    pub forward_bond_volatility_sigma_p: f64,
    pub hull_white_zcb_call_price: f64,
    pub hull_white_zcb_put_price: f64,
}

pub fn evaluate_hull_white_one_factor_curve_fit_and_bond_option(
    spec: &HullWhiteOneFactorCurveFitAndOptionSpec,
) -> Result<HullWhiteOneFactorCurveFitAndOptionReport, InstrumentError> {
    let finite_fields = [
        spec.mean_reversion_speed_a,
        spec.short_rate_volatility_sigma,
        spec.option_expiry_years,
        spec.bond_maturity_years,
        spec.market_df_to_option_expiry,
        spec.market_df_to_bond_maturity,
        spec.market_instantaneous_forward_at_expiry,
        spec.market_forward_slope_at_expiry,
        spec.strike_bond_price,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (0.01..=5.0).contains(&spec.mean_reversion_speed_a)
        && (0.001..=0.15).contains(&spec.short_rate_volatility_sigma)
        && (0.05..spec.bond_maturity_years).contains(&spec.option_expiry_years)
        && spec.bond_maturity_years <= 30.0
        && (0.05..=1.0).contains(&spec.market_df_to_bond_maturity)
        && spec.market_df_to_bond_maturity < spec.market_df_to_option_expiry
        && spec.market_df_to_option_expiry <= 1.0
        && (-0.02..=0.25).contains(&spec.market_instantaneous_forward_at_expiry)
        && (-0.10..=0.10).contains(&spec.market_forward_slope_at_expiry)
        && (0.10..=1.05).contains(&spec.strike_bond_price);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Hull-White one-factor curve fit and bond option input is invalid".into(),
        ));
    }

    let a = spec.mean_reversion_speed_a;
    let sigma = spec.short_rate_volatility_sigma;
    let t_o = spec.option_expiry_years;
    let t_b = spec.bond_maturity_years;
    let one_minus_decay = -(-2.0 * a * t_o).exp_m1();
    let calibrated_drift_theta_at_expiry = spec.market_forward_slope_at_expiry
        + a * spec.market_instantaneous_forward_at_expiry
        + (sigma.powi(2) / (2.0 * a)) * one_minus_decay;
    let tau = t_b - t_o;
    let x = a * tau;
    let affine_b_expiry_to_maturity = if x.abs() < 1e-4 {
        tau * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
    } else {
        -(-a * tau).exp_m1() / a
    };
    let affine_ln_a_expiry_to_maturity = brc_log_price_ratio(
        spec.market_df_to_bond_maturity,
        spec.market_df_to_option_expiry,
    ) + affine_b_expiry_to_maturity
        * spec.market_instantaneous_forward_at_expiry
        - (sigma.powi(2) / (4.0 * a)) * one_minus_decay * affine_b_expiry_to_maturity.powi(2);
    let forward_bond_volatility_sigma_p =
        sigma * (one_minus_decay / (2.0 * a)).sqrt() * affine_b_expiry_to_maturity;
    let h = brc_log_price_ratio(
        spec.market_df_to_bond_maturity,
        spec.market_df_to_option_expiry * spec.strike_bond_price,
    ) / forward_bond_volatility_sigma_p
        + 0.5 * forward_bond_volatility_sigma_p;
    let hull_white_zcb_call_price = (spec.market_df_to_bond_maturity * ql_math::norm_cdf(h)
        - spec.strike_bond_price
            * spec.market_df_to_option_expiry
            * ql_math::norm_cdf(h - forward_bond_volatility_sigma_p))
    .max(0.0);
    let hull_white_zcb_put_price = (spec.strike_bond_price
        * spec.market_df_to_option_expiry
        * ql_math::norm_cdf(-h + forward_bond_volatility_sigma_p)
        - spec.market_df_to_bond_maturity * ql_math::norm_cdf(-h))
    .max(0.0);
    let report = HullWhiteOneFactorCurveFitAndOptionReport {
        calibrated_drift_theta_at_expiry,
        affine_b_expiry_to_maturity,
        affine_ln_a_expiry_to_maturity,
        forward_bond_volatility_sigma_p,
        hull_white_zcb_call_price,
        hull_white_zcb_put_price,
    };
    let numeric_fields = [
        report.calibrated_drift_theta_at_expiry,
        report.affine_b_expiry_to_maturity,
        report.affine_ln_a_expiry_to_maturity,
        report.forward_bond_volatility_sigma_p,
        report.hull_white_zcb_call_price,
        report.hull_white_zcb_put_price,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.affine_b_expiry_to_maturity < f64::MIN_POSITIVE
        || report.forward_bond_volatility_sigma_p < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Hull-White one-factor curve fit and bond option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlackBachelierShiftedLognormalCapletSpec {
    pub is_caplet: bool,
    pub forward_rate: f64,
    pub strike_rate: f64,
    pub displacement_shift: f64,
    pub shifted_lognormal_volatility: f64,
    pub option_expiry_years: f64,
    pub accrual_year_fraction: f64,
    pub payment_discount_factor: f64,
    pub notional: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlackBachelierShiftedLognormalCapletReport {
    pub shifted_forward_rate: f64,
    pub shifted_strike_rate: f64,
    pub shifted_black_caplet_price: f64,
    pub hagan_equivalent_normal_volatility: f64,
    pub bachelier_normal_caplet_price: f64,
    pub bachelier_normal_vega_per_bp: f64,
    pub absolute_pricing_bridge_discrepancy: f64,
}

pub fn evaluate_black_bachelier_shifted_lognormal_caplet_equivalence(
    spec: &BlackBachelierShiftedLognormalCapletSpec,
) -> Result<BlackBachelierShiftedLognormalCapletReport, InstrumentError> {
    let finite_fields = [
        spec.forward_rate,
        spec.strike_rate,
        spec.displacement_shift,
        spec.shifted_lognormal_volatility,
        spec.option_expiry_years,
        spec.accrual_year_fraction,
        spec.payment_discount_factor,
        spec.notional,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (-0.03..=0.25).contains(&spec.forward_rate)
        && (-0.03..=0.25).contains(&spec.strike_rate)
        && (0.0..=0.10).contains(&spec.displacement_shift)
        && spec.forward_rate + spec.displacement_shift >= 0.002
        && spec.strike_rate + spec.displacement_shift >= 0.002
        && (0.01..=1.50).contains(&spec.shifted_lognormal_volatility)
        && (0.05..=30.0).contains(&spec.option_expiry_years)
        && (0.05..=2.0).contains(&spec.accrual_year_fraction)
        && (0.05..=1.05).contains(&spec.payment_discount_factor)
        && (1.0..=1_000_000_000.0).contains(&spec.notional);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Black-Bachelier shifted-lognormal caplet input is invalid".into(),
        ));
    }

    let shifted_forward_rate = spec.forward_rate + spec.displacement_shift;
    let shifted_strike_rate = spec.strike_rate + spec.displacement_shift;
    let scale = spec.notional * spec.payment_discount_factor * spec.accrual_year_fraction;
    let vt = spec.shifted_lognormal_volatility * spec.option_expiry_years.sqrt();
    let d1 =
        (brc_log_price_ratio(shifted_forward_rate, shifted_strike_rate) + 0.5 * vt.powi(2)) / vt;
    let d2 = d1 - vt;
    let shifted_black_caplet_price = if spec.is_caplet {
        scale
            * (shifted_forward_rate * ql_math::norm_cdf(d1)
                - shifted_strike_rate * ql_math::norm_cdf(d2))
            .max(0.0)
    } else {
        scale
            * (shifted_strike_rate * ql_math::norm_cdf(-d2)
                - shifted_forward_rate * ql_math::norm_cdf(-d1))
            .max(0.0)
    };
    let f_mid = 0.5 * (shifted_forward_rate + shifted_strike_rate);
    let log_fk = brc_log_price_ratio(shifted_forward_rate, shifted_strike_rate);
    let u =
        (shifted_forward_rate - shifted_strike_rate) / (shifted_forward_rate + shifted_strike_rate);
    let logarithmic_mean = if u.abs() < 1e-4 {
        f_mid / (1.0 + u * u / 3.0 + u.powi(4) / 5.0)
    } else {
        (shifted_forward_rate - shifted_strike_rate) / log_fk
    };
    let moneyness_factor = logarithmic_mean * (1.0 - log_fk.powi(2) / 24.0);
    let time_correction =
        1.0 - (spec.shifted_lognormal_volatility.powi(2) * spec.option_expiry_years) / 24.0;
    let hagan_equivalent_normal_volatility =
        spec.shifted_lognormal_volatility * moneyness_factor * time_correction.max(0.5);
    if !scale.is_finite()
        || scale < f64::MIN_POSITIVE
        || !hagan_equivalent_normal_volatility.is_finite()
        || hagan_equivalent_normal_volatility < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Black-Bachelier caplet scale and normal volatility must be finite and normal-positive"
                .into(),
        ));
    }
    let std_n = hagan_equivalent_normal_volatility * spec.option_expiry_years.sqrt();
    let d_n = (spec.forward_rate - spec.strike_rate) / std_n;
    let pdf_dn = (-0.5 * d_n.powi(2)).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let bachelier_normal_caplet_price = if spec.is_caplet {
        scale * ((spec.forward_rate - spec.strike_rate) * ql_math::norm_cdf(d_n) + std_n * pdf_dn)
    } else {
        scale * ((spec.strike_rate - spec.forward_rate) * ql_math::norm_cdf(-d_n) + std_n * pdf_dn)
    };
    let bachelier_normal_vega_per_bp = 0.0001 * scale * spec.option_expiry_years.sqrt() * pdf_dn;
    let absolute_pricing_bridge_discrepancy =
        (shifted_black_caplet_price - bachelier_normal_caplet_price).abs();
    let report = BlackBachelierShiftedLognormalCapletReport {
        shifted_forward_rate,
        shifted_strike_rate,
        shifted_black_caplet_price,
        hagan_equivalent_normal_volatility,
        bachelier_normal_caplet_price,
        bachelier_normal_vega_per_bp,
        absolute_pricing_bridge_discrepancy,
    };
    let numeric_fields = [
        report.shifted_forward_rate,
        report.shifted_strike_rate,
        report.shifted_black_caplet_price,
        report.hagan_equivalent_normal_volatility,
        report.bachelier_normal_caplet_price,
        report.bachelier_normal_vega_per_bp,
        report.absolute_pricing_bridge_discrepancy,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.shifted_forward_rate < f64::MIN_POSITIVE
        || report.shifted_strike_rate < f64::MIN_POSITIVE
        || report.hagan_equivalent_normal_volatility < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Black-Bachelier shifted-lognormal caplet result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FongVasicekImmunizationBoundSpec {
    pub liability_horizon_years: f64,
    pub flat_continuous_yield: f64,
    pub cash_flow_times_years: [f64; 4],
    pub cash_flow_amounts: [f64; 4],
    pub max_forward_rate_slope_change_per_year: f64,
    pub short_rate_volatility_shift_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FongVasicekImmunizationBoundReport {
    pub portfolio_present_value: f64,
    pub macaulay_duration_years: f64,
    pub duration_mismatch_years: f64,
    pub portfolio_convexity: f64,
    pub fong_vasicek_m_squared_years2: f64,
    pub twist_immunization_lower_bound_return: f64,
    pub volatility_shock_horizon_value_change: f64,
    pub is_classical_redington_immunized: bool,
}

pub fn evaluate_fong_vasicek_m_squared_and_immunization_bound(
    spec: &FongVasicekImmunizationBoundSpec,
) -> Result<FongVasicekImmunizationBoundReport, InstrumentError> {
    let finite_fields = [
        spec.liability_horizon_years,
        spec.flat_continuous_yield,
        spec.max_forward_rate_slope_change_per_year,
        spec.short_rate_volatility_shift_bps,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec
            .cash_flow_times_years
            .iter()
            .all(|value| value.is_finite())
        && spec.cash_flow_amounts.iter().all(|value| value.is_finite())
        && (0.5..=30.0).contains(&spec.liability_horizon_years)
        && (0.0..=0.25).contains(&spec.flat_continuous_yield)
        && spec
            .cash_flow_times_years
            .iter()
            .all(|time| (0.1..=40.0).contains(time))
        && spec
            .cash_flow_times_years
            .windows(2)
            .all(|window| window[1] > window[0])
        && spec
            .cash_flow_amounts
            .iter()
            .all(|cash_flow| (0.0..=10_000.0).contains(cash_flow))
        && spec.cash_flow_amounts.iter().sum::<f64>() > 1.0
        && (0.0..=0.05).contains(&spec.max_forward_rate_slope_change_per_year)
        && (0.0..=200.0).contains(&spec.short_rate_volatility_shift_bps);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Fong-Vasicek immunization bound input is invalid".into(),
        ));
    }

    let y = spec.flat_continuous_yield;
    let pv_0 = spec.cash_flow_amounts[0] * (-y * spec.cash_flow_times_years[0]).exp();
    let pv_1 = spec.cash_flow_amounts[1] * (-y * spec.cash_flow_times_years[1]).exp();
    let pv_2 = spec.cash_flow_amounts[2] * (-y * spec.cash_flow_times_years[2]).exp();
    let pv_3 = spec.cash_flow_amounts[3] * (-y * spec.cash_flow_times_years[3]).exp();
    let portfolio_present_value = pv_0 + pv_1 + pv_2 + pv_3;
    if !portfolio_present_value.is_finite() || portfolio_present_value < f64::MIN_POSITIVE {
        return Err(InstrumentError::Valuation(
            "Fong-Vasicek immunization bound present value is not normal-positive".into(),
        ));
    }
    let pv_values = [pv_0, pv_1, pv_2, pv_3];
    let weights = pv_values.map(|present_value| present_value / portfolio_present_value);
    let mut macaulay_duration_years = 0.0;
    let mut portfolio_convexity = 0.0;
    let mut fong_vasicek_m_squared_years2 = 0.0;
    for (weight, time) in weights.iter().zip(spec.cash_flow_times_years.iter()) {
        macaulay_duration_years += weight * time;
        portfolio_convexity += weight * time * time;
        let time_difference = *time - spec.liability_horizon_years;
        fong_vasicek_m_squared_years2 += weight * time_difference * time_difference;
    }
    let duration_mismatch_years = macaulay_duration_years - spec.liability_horizon_years;
    let twist_immunization_lower_bound_return =
        -0.5 * spec.max_forward_rate_slope_change_per_year * fong_vasicek_m_squared_years2;
    let delta_sigma = spec.short_rate_volatility_shift_bps / 10_000.0;
    let volatility_shock_horizon_value_change =
        -0.5 * portfolio_present_value * delta_sigma * fong_vasicek_m_squared_years2;
    let is_classical_redington_immunized =
        duration_mismatch_years.abs() <= 0.05 && fong_vasicek_m_squared_years2 > 0.0;
    let report = FongVasicekImmunizationBoundReport {
        portfolio_present_value,
        macaulay_duration_years,
        duration_mismatch_years,
        portfolio_convexity,
        fong_vasicek_m_squared_years2,
        twist_immunization_lower_bound_return,
        volatility_shock_horizon_value_change,
        is_classical_redington_immunized,
    };
    let numeric_fields = [
        report.portfolio_present_value,
        report.macaulay_duration_years,
        report.duration_mismatch_years,
        report.portfolio_convexity,
        report.fong_vasicek_m_squared_years2,
        report.twist_immunization_lower_bound_return,
        report.volatility_shock_horizon_value_change,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.portfolio_present_value < f64::MIN_POSITIVE
        || report.macaulay_duration_years < f64::MIN_POSITIVE
        || report.portfolio_convexity < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Fong-Vasicek immunization bound result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct G2PlusPlusTwoFactorGaussianBondOptionSpec {
    pub is_call: bool,
    pub market_flat_forward_rate: f64,
    pub mean_reversion_a: f64,
    pub mean_reversion_b: f64,
    pub volatility_sigma: f64,
    pub volatility_eta: f64,
    pub factor_correlation_rho: f64,
    pub option_expiry_t1: f64,
    pub bond_maturity_t2: f64,
    pub strike_price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct G2PlusPlusTwoFactorGaussianBondOptionReport {
    pub zcb_price_t1: f64,
    pub zcb_price_t2: f64,
    pub factor_1_bond_loading_b_a: f64,
    pub factor_2_bond_loading_b_b: f64,
    pub convexity_drift_variance_v_t1: f64,
    pub forward_bond_total_volatility_sigma_p: f64,
    pub bond_option_price: f64,
    pub opposite_parity_option_price: f64,
}

pub fn evaluate_g2_plus_plus_two_factor_gaussian_bond_and_option(
    spec: &G2PlusPlusTwoFactorGaussianBondOptionSpec,
) -> Result<G2PlusPlusTwoFactorGaussianBondOptionReport, InstrumentError> {
    let finite_fields = [
        spec.market_flat_forward_rate,
        spec.mean_reversion_a,
        spec.mean_reversion_b,
        spec.volatility_sigma,
        spec.volatility_eta,
        spec.factor_correlation_rho,
        spec.option_expiry_t1,
        spec.bond_maturity_t2,
        spec.strike_price,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (-0.02..=0.25).contains(&spec.market_flat_forward_rate)
        && (0.01..=5.0).contains(&spec.mean_reversion_a)
        && (0.01..=5.0).contains(&spec.mean_reversion_b)
        && (0.001..=0.15).contains(&spec.volatility_sigma)
        && (0.001..=0.15).contains(&spec.volatility_eta)
        && (-0.98..=0.98).contains(&spec.factor_correlation_rho)
        && (0.05..=10.0).contains(&spec.option_expiry_t1)
        && (0.10..=30.0).contains(&spec.bond_maturity_t2)
        && spec.bond_maturity_t2 > spec.option_expiry_t1 + 0.05
        && (0.05..=1.05).contains(&spec.strike_price);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "G2++ two-factor Gaussian bond and option input is invalid".into(),
        ));
    }

    let a = spec.mean_reversion_a;
    let b = spec.mean_reversion_b;
    let sigma = spec.volatility_sigma;
    let eta = spec.volatility_eta;
    let rho = spec.factor_correlation_rho;
    let t1 = spec.option_expiry_t1;
    let t2 = spec.bond_maturity_t2;
    let tau = t2 - t1;
    let r = spec.market_flat_forward_rate;
    let zcb_price_t1 = (-r * t1).exp();
    let zcb_price_t2 = (-r * t2).exp();
    let factor_1_bond_loading_b_a = (-(-a * tau).exp_m1()) / a;
    let factor_2_bond_loading_b_b = (-(-b * tau).exp_m1()) / b;

    let exp_a_t1 = (-a * t1).exp();
    let exp_b_t1 = (-b * t1).exp();
    let exp_2a_t1 = (-2.0 * a * t1).exp();
    let exp_2b_t1 = (-2.0 * b * t1).exp();
    let a_t1 = a * t1;
    let b_t1 = b * t1;
    let variance_a = if a_t1 < 1e-2 {
        sigma * sigma * t1.powi(3) * (1.0 / 3.0 - 0.25 * a_t1 + 7.0 / 60.0 * a_t1.powi(2))
    } else {
        sigma * sigma / (a * a) * (t1 + 2.0 / a * exp_a_t1 - 0.5 / a * exp_2a_t1 - 1.5 / a)
    };
    let variance_b = if b_t1 < 1e-2 {
        eta * eta * t1.powi(3) * (1.0 / 3.0 - 0.25 * b_t1 + 7.0 / 60.0 * b_t1.powi(2))
    } else {
        eta * eta / (b * b) * (t1 + 2.0 / b * exp_b_t1 - 0.5 / b * exp_2b_t1 - 1.5 / b)
    };
    let variance_cross = if (a + b) * t1 < 2e-2 {
        2.0 * rho
            * sigma
            * eta
            * t1.powi(3)
            * (1.0 / 3.0 - (a + b) * t1 / 8.0
                + (2.0 * a * a + 3.0 * a * b + 2.0 * b * b) * t1 * t1 / 60.0)
    } else {
        2.0 * rho * sigma * eta / (a * b)
            * (t1 + (-a * t1).exp_m1() / a + (-b * t1).exp_m1() / b
                - (-(a + b) * t1).exp_m1() / (a + b))
    };
    let convexity_drift_variance_v_t1 = (variance_a + variance_b + variance_cross).max(0.0);

    let one_minus_exp_a_tau = -(-a * tau).exp_m1();
    let one_minus_exp_b_tau = -(-b * tau).exp_m1();
    let sigma_p_sq = sigma * sigma / (2.0 * a.powi(3))
        * one_minus_exp_a_tau.powi(2)
        * (-(-2.0 * a * t1).exp_m1())
        + eta * eta / (2.0 * b.powi(3)) * one_minus_exp_b_tau.powi(2) * (-(-2.0 * b * t1).exp_m1())
        + 2.0 * rho * sigma * eta / (a * b * (a + b))
            * one_minus_exp_a_tau
            * one_minus_exp_b_tau
            * (-(-(a + b) * t1).exp_m1());
    let forward_bond_total_volatility_sigma_p = sigma_p_sq.max(1e-16).sqrt();
    let d1 = brc_log_price_ratio(zcb_price_t2, spec.strike_price * zcb_price_t1)
        / forward_bond_total_volatility_sigma_p
        + 0.5 * forward_bond_total_volatility_sigma_p;
    let d2 = d1 - forward_bond_total_volatility_sigma_p;
    let call_price = (zcb_price_t2 * ql_math::norm_cdf(d1)
        - spec.strike_price * zcb_price_t1 * ql_math::norm_cdf(d2))
    .max((zcb_price_t2 - spec.strike_price * zcb_price_t1).max(0.0));
    let put_price = (call_price - zcb_price_t2 + spec.strike_price * zcb_price_t1).max(0.0);
    let (bond_option_price, opposite_parity_option_price) = if spec.is_call {
        (call_price, put_price)
    } else {
        (put_price, call_price)
    };
    let report = G2PlusPlusTwoFactorGaussianBondOptionReport {
        zcb_price_t1,
        zcb_price_t2,
        factor_1_bond_loading_b_a,
        factor_2_bond_loading_b_b,
        convexity_drift_variance_v_t1,
        forward_bond_total_volatility_sigma_p,
        bond_option_price,
        opposite_parity_option_price,
    };
    let numeric_fields = [
        report.zcb_price_t1,
        report.zcb_price_t2,
        report.factor_1_bond_loading_b_a,
        report.factor_2_bond_loading_b_b,
        report.convexity_drift_variance_v_t1,
        report.forward_bond_total_volatility_sigma_p,
        report.bond_option_price,
        report.opposite_parity_option_price,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.zcb_price_t1 < f64::MIN_POSITIVE
        || report.zcb_price_t2 < f64::MIN_POSITIVE
        || report.factor_1_bond_loading_b_a < f64::MIN_POSITIVE
        || report.factor_2_bond_loading_b_b < f64::MIN_POSITIVE
        || report.forward_bond_total_volatility_sigma_p < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "G2++ two-factor Gaussian bond and option result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Four-factor Nelson--Siegel--Svensson (1994) parametric curve inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelsonSiegelSvenssonCurveSpec {
    pub beta0_level: f64,
    pub beta1_slope: f64,
    pub beta2_curvature1: f64,
    pub beta3_curvature2: f64,
    pub tau1_decay_years: f64,
    pub tau2_decay_years: f64,
    pub evaluation_tenor_years: f64,
}

/// Analytical spot, forward, discount, and factor-loading outputs for an NSS
/// curve evaluation tenor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelsonSiegelSvenssonCurveReport {
    pub slope_loading_l1: f64,
    pub curvature1_loading_l2: f64,
    pub curvature2_loading_l3: f64,
    pub zero_coupon_spot_yield: f64,
    pub instantaneous_forward_rate: f64,
    pub discount_factor: f64,
    pub short_rate_limit_r0: f64,
    pub long_rate_asymptote_r_inf: f64,
}

/// Evaluate the Nelson--Siegel--Svensson spot-yield and instantaneous-forward
/// curve with a small-tenor Taylor stabilization.
pub fn evaluate_nelson_siegel_svensson_yield_and_forward(
    spec: &NelsonSiegelSvenssonCurveSpec,
) -> Result<NelsonSiegelSvenssonCurveReport, InstrumentError> {
    let finite_fields = [
        spec.beta0_level,
        spec.beta1_slope,
        spec.beta2_curvature1,
        spec.beta3_curvature2,
        spec.tau1_decay_years,
        spec.tau2_decay_years,
        spec.evaluation_tenor_years,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.beta0_level > -0.05
        && spec.beta0_level <= 0.30
        && (-0.25..=0.25).contains(&spec.beta1_slope)
        && (-0.30..=0.30).contains(&spec.beta2_curvature1)
        && (-0.30..=0.30).contains(&spec.beta3_curvature2)
        && spec.tau1_decay_years > 0.05
        && spec.tau1_decay_years <= 30.0
        && spec.tau2_decay_years > 0.05
        && spec.tau2_decay_years <= 30.0
        && spec.evaluation_tenor_years > 0.0
        && spec.evaluation_tenor_years <= 50.0
        && spec.beta0_level + spec.beta1_slope > -0.05;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid Nelson-Siegel-Svensson curve specification".into(),
        ));
    }

    let stabilized_loadings = |x: f64| {
        if x < 1e-3 {
            let x2 = x * x;
            let x3 = x2 * x;
            let x4 = x2 * x2;
            let s = 1.0 - 0.5 * x + x2 / 6.0 - x3 / 24.0 + x4 / 120.0;
            let c = 0.5 * x - x2 / 3.0 + x3 / 8.0 - x4 / 30.0;
            (s, c)
        } else {
            let exp_neg = (-x).exp();
            let s = -(-x).exp_m1() / x;
            (s, s - exp_neg)
        }
    };
    let x1 = spec.evaluation_tenor_years / spec.tau1_decay_years;
    let x2 = spec.evaluation_tenor_years / spec.tau2_decay_years;
    let (slope_loading_l1, curvature1_loading_l2) = stabilized_loadings(x1);
    let (_, curvature2_loading_l3) = stabilized_loadings(x2);
    let zero_coupon_spot_yield = spec.beta0_level
        + spec.beta1_slope * slope_loading_l1
        + spec.beta2_curvature1 * curvature1_loading_l2
        + spec.beta3_curvature2 * curvature2_loading_l3;
    let instantaneous_forward_rate = spec.beta0_level
        + spec.beta1_slope * (-x1).exp()
        + spec.beta2_curvature1 * x1 * (-x1).exp()
        + spec.beta3_curvature2 * x2 * (-x2).exp();
    let discount_factor = (-zero_coupon_spot_yield * spec.evaluation_tenor_years).exp();
    let short_rate_limit_r0 = spec.beta0_level + spec.beta1_slope;
    let long_rate_asymptote_r_inf = spec.beta0_level;
    let report = NelsonSiegelSvenssonCurveReport {
        slope_loading_l1,
        curvature1_loading_l2,
        curvature2_loading_l3,
        zero_coupon_spot_yield,
        instantaneous_forward_rate,
        discount_factor,
        short_rate_limit_r0,
        long_rate_asymptote_r_inf,
    };
    let outputs = [
        report.slope_loading_l1,
        report.curvature1_loading_l2,
        report.curvature2_loading_l3,
        report.zero_coupon_spot_yield,
        report.instantaneous_forward_rate,
        report.discount_factor,
        report.short_rate_limit_r0,
        report.long_rate_asymptote_r_inf,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Nelson-Siegel-Svensson result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Rolling M-of-N soft-call and notice-period scenario inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LauKwokSoftCallNoticeWindowConvertibleSpec {
    pub par_principal: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub hard_call_protection_years: f64,
    pub clean_call_price: f64,
    pub soft_call_trigger_ratio: f64,
    pub required_days_m: usize,
    pub window_days_n: usize,
    pub trading_days_per_year: usize,
    pub call_notice_period_days: usize,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LauKwokSoftCallNoticeWindowConvertibleReport {
    pub straight_bond_floor: f64,
    pub dirty_call_redemption_amount: f64,
    pub nominal_soft_call_trigger_spot: f64,
    pub effective_window_uplift_trigger_spot: f64,
    pub soft_call_activation_probability: f64,
    pub uncallable_convertible_value: f64,
    pub hard_callable_no_notice_cb_value: f64,
    pub soft_callable_no_notice_cb_value: f64,
    pub notice_period_protective_put_value: f64,
    pub callable_with_notice_period_cb_value: f64,
    pub issuer_net_call_option_value: f64,
    pub effective_equity_delta: f64,
}

/// Evaluate a Lau--Kwok-inspired shifted-barrier M-of-N approximation with a
/// capped notice-period protective put, not an exact rolling path-state solver.
/// Delta is the supplied frozen-activation proxy, not the full derivative of value.
pub fn evaluate_soft_call_window_and_notice_period_convertible(
    spec: &LauKwokSoftCallNoticeWindowConvertibleSpec,
) -> Result<LauKwokSoftCallNoticeWindowConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Lau-Kwok soft-call notice-window convertible specification".to_string(),
        )
    };
    let valid = [
        spec.par_principal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.hard_call_protection_years,
        spec.clean_call_price,
        spec.soft_call_trigger_ratio,
        spec.conversion_ratio,
        spec.spot_price,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.credit_spread,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.par_principal > 0.0
        && (0.0..=1.0).contains(&spec.annual_coupon_rate)
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 100.0
        && spec.hard_call_protection_years >= 0.0
        && spec.hard_call_protection_years < spec.maturity_years
        && spec.clean_call_price > 0.0
        && (1.0..=5.0).contains(&spec.soft_call_trigger_ratio)
        && spec.required_days_m > 0
        && spec.window_days_n >= spec.required_days_m
        && spec.window_days_n <= 252
        && (50..=366).contains(&spec.trading_days_per_year)
        && (1..=180).contains(&spec.call_notice_period_days)
        && spec.conversion_ratio > 0.0
        && spec.spot_price > 0.0
        && spec.risk_free_rate.abs() <= 1.0
        && (0.0..=1.0).contains(&spec.dividend_yield)
        && (0.0..=1.0).contains(&spec.credit_spread)
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0
        && (spec.call_notice_period_days as f64) / (spec.trading_days_per_year as f64)
            < spec.maturity_years - spec.hard_call_protection_years;
    if !valid {
        return Err(invalid());
    }
    let y_risky = spec.risk_free_rate + spec.credit_spread;
    let t = spec.maturity_years;
    let x = y_risky * t;
    let annuity = if x.abs() < 1e-4 {
        t * (1.0 - 0.5 * x + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
    } else {
        (1.0 - (-x).exp()) / y_risky
    };
    let straight_bond_floor =
        spec.par_principal * (-x).exp() + spec.annual_coupon_rate * spec.par_principal * annuity;
    let n_days = spec.trading_days_per_year as f64;
    let tau_notice = (spec.call_notice_period_days as f64) / n_days;
    let dirty_call_redemption_amount =
        spec.clean_call_price + spec.annual_coupon_rate * spec.par_principal * (0.25 + tau_notice);
    let nominal_soft_call_trigger_spot =
        (spec.soft_call_trigger_ratio * spec.clean_call_price) / spec.conversion_ratio;
    let dt_day = 1.0 / n_days;
    let m_f = spec.required_days_m as f64;
    let n_f = spec.window_days_n as f64;
    let tau_eff = (m_f * m_f) / (n_f * n_days);
    let beta_bgk = 0.5825971579390107_f64;
    let uplift_exp = (beta_bgk * spec.equity_volatility * dt_day.sqrt()
        + spec.equity_volatility * (std::f64::consts::PI * 0.125 * tau_eff).sqrt())
    .exp();
    let effective_window_uplift_trigger_spot = nominal_soft_call_trigger_spot * uplift_exp;
    let t_active = t - spec.hard_call_protection_years;
    let sigma_sq = spec.equity_volatility * spec.equity_volatility;
    let mu = spec.risk_free_rate - spec.dividend_yield - 0.5 * sigma_sq;
    let soft_call_activation_probability =
        if spec.spot_price >= effective_window_uplift_trigger_spot {
            1.0
        } else {
            let vol_act = (spec.equity_volatility * t_active.sqrt()).max(1e-12);
            let log_s_over_b =
                brc_log_price_ratio(spec.spot_price, effective_window_uplift_trigger_spot);
            let d_plus = (log_s_over_b + mu * t_active) / vol_act;
            let d_minus = (log_s_over_b - mu * t_active) / vol_act;
            let refl_exp = ((-2.0 * mu * log_s_over_b) / sigma_sq)
                .clamp(-500.0, 500.0)
                .exp();
            (ql_math::norm_cdf(d_plus) + refl_exp * ql_math::norm_cdf(d_minus)).clamp(0.0, 1.0)
        };
    let bs_call_per_share = |strike_spot: f64, horizon: f64| {
        let vol = (spec.equity_volatility * horizon.sqrt()).max(1e-12);
        let d1 = (brc_log_price_ratio(spec.spot_price, strike_spot)
            + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma_sq) * horizon)
            / vol;
        let d2 = d1 - vol;
        let call_val =
            (spec.spot_price * (-spec.dividend_yield * horizon).exp() * ql_math::norm_cdf(d1)
                - strike_spot * (-spec.risk_free_rate * horizon).exp() * ql_math::norm_cdf(d2))
            .max(0.0);
        (call_val, d1)
    };
    let (call_uncall, d1_uncall) =
        bs_call_per_share(straight_bond_floor / spec.conversion_ratio, t);
    let uncallable_warrant = spec.conversion_ratio * call_uncall;
    let uncallable_convertible_value = straight_bond_floor + uncallable_warrant;
    let (call_hard, _) = bs_call_per_share(nominal_soft_call_trigger_spot, t_active);
    let g_hard = (spec.conversion_ratio * call_hard).min(uncallable_warrant);
    let (call_soft, d1_soft) = bs_call_per_share(effective_window_uplift_trigger_spot, t_active);
    let g_soft = (soft_call_activation_probability * spec.conversion_ratio * call_soft).min(g_hard);
    let hard_callable_no_notice_cb_value = uncallable_convertible_value - g_hard;
    let soft_callable_no_notice_cb_value = uncallable_convertible_value - g_soft;
    let p_call = spec.conversion_ratio * spec.spot_price.max(effective_window_uplift_trigger_spot);
    let fwd_p_call = p_call * ((spec.risk_free_rate - spec.dividend_yield) * tau_notice).exp();
    let vol_notice = (spec.equity_volatility * tau_notice.sqrt()).max(1e-12);
    let d1_put = (brc_log_price_ratio(fwd_p_call, dirty_call_redemption_amount)
        + 0.5 * sigma_sq * tau_notice)
        / vol_notice;
    let d2_put = d1_put - vol_notice;
    let put_at_call = ((-spec.risk_free_rate * tau_notice).exp()
        * (dirty_call_redemption_amount * ql_math::norm_cdf(-d2_put)
            - fwd_p_call * ql_math::norm_cdf(-d1_put)))
    .max(0.0);
    let df_prot = (-spec.risk_free_rate * spec.hard_call_protection_years).exp();
    let notice_period_protective_put_value =
        (soft_call_activation_probability * df_prot * put_at_call).min(g_soft);
    let callable_with_notice_period_cb_value =
        soft_callable_no_notice_cb_value + notice_period_protective_put_value;
    let issuer_net_call_option_value =
        uncallable_convertible_value - callable_with_notice_period_cb_value;
    let effective_equity_delta =
        (spec.conversion_ratio * (-spec.dividend_yield * t).exp() * ql_math::norm_cdf(d1_uncall)
            - soft_call_activation_probability
                * spec.conversion_ratio
                * (-spec.dividend_yield * t_active).exp()
                * ql_math::norm_cdf(d1_soft)
                * (1.0 - df_prot * ql_math::norm_cdf(-d1_put)))
        .max(0.0);
    let report = LauKwokSoftCallNoticeWindowConvertibleReport {
        straight_bond_floor,
        dirty_call_redemption_amount,
        nominal_soft_call_trigger_spot,
        effective_window_uplift_trigger_spot,
        soft_call_activation_probability,
        uncallable_convertible_value,
        hard_callable_no_notice_cb_value,
        soft_callable_no_notice_cb_value,
        notice_period_protective_put_value,
        callable_with_notice_period_cb_value,
        issuer_net_call_option_value,
        effective_equity_delta,
    };
    if [
        report.straight_bond_floor,
        report.dirty_call_redemption_amount,
        report.nominal_soft_call_trigger_spot,
        report.effective_window_uplift_trigger_spot,
        report.soft_call_activation_probability,
        report.uncallable_convertible_value,
        report.hard_callable_no_notice_cb_value,
        report.soft_callable_no_notice_cb_value,
        report.notice_period_protective_put_value,
        report.callable_with_notice_period_cb_value,
        report.issuer_net_call_option_value,
        report.effective_equity_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || straight_bond_floor < f64::MIN_POSITIVE
        || uncallable_convertible_value < f64::MIN_POSITIVE
        || hard_callable_no_notice_cb_value < f64::MIN_POSITIVE
        || soft_callable_no_notice_cb_value < f64::MIN_POSITIVE
        || callable_with_notice_period_cb_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Two-date investor put schedule with continuous coupons and a parity-option proxy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelkenMultiDatePutScheduleConvertibleSpec {
    pub par_principal: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub first_put_date_years: f64,
    pub first_put_redemption_price: f64,
    pub second_put_date_years: f64,
    pub second_put_redemption_price: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelkenMultiDatePutScheduleConvertibleReport {
    pub terminal_straight_bond_floor: f64,
    pub first_put_bond_floor_pv: f64,
    pub second_put_bond_floor_pv: f64,
    pub put_protected_straight_bond_floor: f64,
    pub unputtable_convertible_value: f64,
    pub second_put_incremental_option_value: f64,
    pub first_put_incremental_option_value: f64,
    pub multi_date_puttable_convertible_value: f64,
    pub yield_to_first_put_continuous: f64,
    pub first_put_exercise_probability: f64,
    pub second_put_exercise_probability: f64,
    pub effective_equity_delta: f64,
    pub effective_credit_spread_duration: f64,
}

/// Nelken / De Spiegeleer-inspired two-date continuation-floor approximation.
/// Incremental European parity put spreads are not a full optimal-stopping solver;
/// the exercise probabilities, delta and credit duration are supplied proxies.
pub fn evaluate_multi_date_put_schedule_convertible(
    spec: &NelkenMultiDatePutScheduleConvertibleSpec,
) -> Result<NelkenMultiDatePutScheduleConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Nelken multi-date put-schedule convertible specification".to_string(),
        )
    };
    let valid = [
        spec.par_principal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.first_put_date_years,
        spec.first_put_redemption_price,
        spec.second_put_date_years,
        spec.second_put_redemption_price,
        spec.conversion_ratio,
        spec.spot_price,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.credit_spread,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.par_principal > 0.0
        && (0.0..=1.0).contains(&spec.annual_coupon_rate)
        && spec.first_put_date_years > 0.0
        && spec.second_put_date_years > spec.first_put_date_years
        && spec.maturity_years > spec.second_put_date_years
        && spec.maturity_years <= 100.0
        && spec.first_put_redemption_price > 0.0
        && spec.second_put_redemption_price > 0.0
        && spec.conversion_ratio > 0.0
        && spec.spot_price > 0.0
        && spec.risk_free_rate.abs() <= 1.0
        && (0.0..=1.0).contains(&spec.dividend_yield)
        && (0.0..=1.0).contains(&spec.credit_spread)
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0;
    if !valid {
        return Err(invalid());
    }
    let y = spec.risk_free_rate + spec.credit_spread;
    let t = spec.maturity_years;
    let t1 = spec.first_put_date_years;
    let t2 = spec.second_put_date_years;
    let annuity = |tau: f64| {
        let x = y * tau;
        if x.abs() < 1e-4 {
            tau * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
        } else {
            -(-x).exp_m1() / y
        }
    };
    let floor = |redemption: f64, tau: f64| {
        redemption * (-y * tau).exp() + spec.annual_coupon_rate * spec.par_principal * annuity(tau)
    };
    let terminal_straight_bond_floor = floor(spec.par_principal, t);
    let first_put_bond_floor_pv = floor(spec.first_put_redemption_price, t1);
    let second_put_bond_floor_pv = floor(spec.second_put_redemption_price, t2);
    let put_protected_straight_bond_floor = terminal_straight_bond_floor
        .max(first_put_bond_floor_pv)
        .max(second_put_bond_floor_pv);
    let parity = spec.conversion_ratio * spec.spot_price;
    let terminal_strike = terminal_straight_bond_floor * (spec.risk_free_rate * t).exp();
    // Validate log inputs and floors before a max operation can conceal NaN.
    if [
        terminal_straight_bond_floor,
        first_put_bond_floor_pv,
        second_put_bond_floor_pv,
        parity,
        terminal_strike,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || parity <= 0.0
        || terminal_strike <= 0.0
        || terminal_straight_bond_floor < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    let d_values = |strike: f64, tau: f64| -> Result<(f64, f64), InstrumentError> {
        let vol = spec.equity_volatility * tau.sqrt();
        if !strike.is_finite() || strike <= 0.0 || vol <= 0.0 {
            return Err(invalid());
        }
        let d1 = (brc_log_price_ratio(parity, strike)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.equity_volatility * spec.equity_volatility)
                * tau)
            / vol;
        let d2 = d1 - vol;
        if d1.is_nan() || d2.is_nan() {
            return Err(invalid());
        }
        Ok((d1, d2))
    };
    let (d1_terminal, d2_terminal) = d_values(terminal_strike, t)?;
    let raw_warrant = parity * (-spec.dividend_yield * t).exp() * norm_cdf(d1_terminal)
        - terminal_strike * (-spec.risk_free_rate * t).exp() * norm_cdf(d2_terminal);
    if !raw_warrant.is_finite() {
        return Err(invalid());
    }
    let unputtable_convertible_value = terminal_straight_bond_floor + raw_warrant.max(0.0);
    let survival_put = |strike: f64, tau: f64| -> Result<(f64, f64, f64), InstrumentError> {
        let (d1, d2) = d_values(strike, tau)?;
        let raw_put = strike * (-spec.risk_free_rate * tau).exp() * norm_cdf(-d2)
            - parity * (-spec.dividend_yield * tau).exp() * norm_cdf(-d1);
        if !raw_put.is_finite() {
            return Err(invalid());
        }
        Ok(((-spec.credit_spread * tau).exp() * raw_put.max(0.0), d1, d2))
    };
    let remaining_floor2 = floor(spec.par_principal, t - t2);
    let (put2, d1_put2, d2_put2) = survival_put(spec.second_put_redemption_price, t2)?;
    let (continuation2, d1_cont2, d2_cont2) = survival_put(remaining_floor2, t2)?;
    let second_put_incremental_option_value = (put2 - continuation2).max(0.0);
    let remaining_to_second_put = floor(spec.second_put_redemption_price, t2 - t1);
    let remaining_to_maturity = floor(spec.par_principal, t - t1);
    if !remaining_to_second_put.is_finite() || !remaining_to_maturity.is_finite() {
        return Err(invalid());
    }
    let remaining_floor1 = remaining_to_second_put.max(remaining_to_maturity);
    let continuation_strike1 =
        remaining_floor1 + second_put_incremental_option_value * (y * t1).exp();
    let (put1, d1_put1, d2_put1) = survival_put(spec.first_put_redemption_price, t1)?;
    let (continuation1, d1_cont1, d2_cont1) = survival_put(continuation_strike1, t1)?;
    let first_put_incremental_option_value = (put1 - continuation1).max(0.0);
    let multi_date_puttable_convertible_value = (unputtable_convertible_value
        + first_put_incremental_option_value
        + second_put_incremental_option_value)
        .max(put_protected_straight_bond_floor);
    let yield_to_first_put_continuous = brc_log_price_ratio(
        spec.first_put_redemption_price
            + spec.annual_coupon_rate * spec.par_principal * spec.first_put_date_years,
        multi_date_puttable_convertible_value,
    ) / spec.first_put_date_years;
    let first_put_exercise_probability = (norm_cdf(-d2_put1) - norm_cdf(-d2_cont1)).clamp(0.0, 1.0);
    let second_put_exercise_probability = ((1.0 - first_put_exercise_probability)
        * (norm_cdf(-d2_put2) - norm_cdf(-d2_cont2)).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);
    let effective_equity_delta = (spec.conversion_ratio
        * ((-spec.dividend_yield * t).exp() * norm_cdf(d1_terminal)
            - (-(spec.dividend_yield + spec.credit_spread) * t1).exp()
                * (norm_cdf(-d1_put1) - norm_cdf(-d1_cont1)).max(0.0)
            - (-(spec.dividend_yield + spec.credit_spread) * t2).exp()
                * (norm_cdf(-d1_put2) - norm_cdf(-d1_cont2)).max(0.0)))
    .clamp(0.0, spec.conversion_ratio);
    let effective_credit_spread_duration = t1 * first_put_exercise_probability
        + t2 * second_put_exercise_probability
        + t * (1.0 - first_put_exercise_probability - second_put_exercise_probability).max(0.0)
            * (1.0 - norm_cdf(d2_terminal));
    let report = NelkenMultiDatePutScheduleConvertibleReport {
        terminal_straight_bond_floor,
        first_put_bond_floor_pv,
        second_put_bond_floor_pv,
        put_protected_straight_bond_floor,
        unputtable_convertible_value,
        second_put_incremental_option_value,
        first_put_incremental_option_value,
        multi_date_puttable_convertible_value,
        yield_to_first_put_continuous,
        first_put_exercise_probability,
        second_put_exercise_probability,
        effective_equity_delta,
        effective_credit_spread_duration,
    };
    if [
        report.terminal_straight_bond_floor,
        report.first_put_bond_floor_pv,
        report.second_put_bond_floor_pv,
        report.put_protected_straight_bond_floor,
        report.unputtable_convertible_value,
        report.second_put_incremental_option_value,
        report.first_put_incremental_option_value,
        report.multi_date_puttable_convertible_value,
        report.yield_to_first_put_continuous,
        report.first_put_exercise_probability,
        report.second_put_exercise_probability,
        report.effective_equity_delta,
        report.effective_credit_spread_duration,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.terminal_straight_bond_floor < f64::MIN_POSITIVE
        || report.put_protected_straight_bond_floor < f64::MIN_POSITIVE
        || report.unputtable_convertible_value < f64::MIN_POSITIVE
        || report.multi_date_puttable_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied Brennan-Schwartz-inspired sinking-fund convertible proxy with a
/// midpoint amortization basket and an issuer market-purchase delivery option.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzSinkingFundConvertibleSpec {
    pub initial_par_principal: f64,
    pub annual_coupon_rate: f64,
    pub sinking_fund_start_years: f64,
    pub maturity_years: f64,
    pub annual_sinking_amortization_fraction: f64,
    pub conversion_ratio_per_100_par: f64,
    pub spot_price: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub credit_spread_volatility: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzSinkingFundConvertibleReport {
    pub bullet_average_life_years: f64,
    pub sinking_fund_average_life_years: f64,
    pub bullet_straight_bond_floor: f64,
    pub scheduled_amortizing_bond_floor: f64,
    pub duration_shortening_credit_floor_uplift: f64,
    pub issuer_market_purchase_delivery_option_value: f64,
    pub net_sinking_fund_bond_floor: f64,
    pub bullet_embedded_conversion_option_value: f64,
    pub amortizing_embedded_conversion_option_value: f64,
    pub conversion_time_value_erosion_from_amortization: f64,
    pub bullet_convertible_fair_value: f64,
    pub sinking_fund_convertible_fair_value: f64,
    pub sinking_fund_effective_equity_delta: f64,
}

/// Evaluate continuous-coupon floors, the spread-volatility delivery put and
/// weighted European conversion calls. This is the supplied closed-form model,
/// not an optimal call/conversion PDE or a discrete indenture cashflow schedule.
pub fn evaluate_sinking_fund_amortizing_convertible(
    spec: &BrennanSchwartzSinkingFundConvertibleSpec,
) -> Result<BrennanSchwartzSinkingFundConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Brennan-Schwartz sinking-fund convertible specification".to_string(),
        )
    };
    if [
        spec.initial_par_principal,
        spec.annual_coupon_rate,
        spec.sinking_fund_start_years,
        spec.maturity_years,
        spec.annual_sinking_amortization_fraction,
        spec.conversion_ratio_per_100_par,
        spec.spot_price,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.credit_spread,
        spec.credit_spread_volatility,
        spec.equity_volatility,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.initial_par_principal <= 0.0
        || !(0.0..=1.0).contains(&spec.annual_coupon_rate)
        || spec.sinking_fund_start_years <= 0.0
        || spec.maturity_years <= spec.sinking_fund_start_years
        || spec.maturity_years > 100.0
        || spec.annual_sinking_amortization_fraction <= 0.0
        || spec.annual_sinking_amortization_fraction > 0.50
        || spec.annual_sinking_amortization_fraction
            * (spec.maturity_years - spec.sinking_fund_start_years)
            > 0.95
        || spec.conversion_ratio_per_100_par <= 0.0
        || spec.spot_price <= 0.0
        || spec.risk_free_rate.abs() > 1.0
        || !(0.0..=1.0).contains(&spec.dividend_yield)
        || !(0.0..=1.0).contains(&spec.credit_spread)
        || spec.credit_spread_volatility <= 0.0
        || spec.credit_spread_volatility > 2.0
        || spec.equity_volatility <= 0.0
        || spec.equity_volatility > 5.0
    {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let t_start = spec.sinking_fund_start_years;
    let phi_sink = spec.annual_sinking_amortization_fraction * (t - t_start);
    let t_mid = 0.5 * (t_start + t);
    let bullet_average_life_years = t;
    let sinking_fund_average_life_years = phi_sink * t_mid + (1.0 - phi_sink) * t;
    let annuity = |y: f64, tau: f64| {
        let x = y * tau;
        if x.abs() < 1e-4 {
            tau * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
        } else {
            -(-x).exp_m1() / y
        }
    };
    let y = spec.risk_free_rate + spec.credit_spread;
    let c = spec.annual_coupon_rate;
    let bullet_straight_bond_floor =
        spec.initial_par_principal * ((-y * t).exp() + c * annuity(y, t));
    let scheduled_amortizing_bond_floor = spec.initial_par_principal
        * (phi_sink * ((-y * t_mid).exp() + c * annuity(y, t_mid))
            + (1.0 - phi_sink) * ((-y * t).exp() + c * annuity(y, t)));
    let duration_shortening_credit_floor_uplift =
        (scheduled_amortizing_bond_floor - bullet_straight_bond_floor).max(0.0);
    let remaining_years = t - t_mid;
    let b_rem = spec.initial_par_principal
        * phi_sink
        * ((-y * remaining_years).exp() + c * annuity(y, remaining_years));
    let k_sink = spec.initial_par_principal * phi_sink;
    let sigma_bond = spec.credit_spread_volatility * annuity(y, remaining_years) * t_mid.sqrt();
    if [bullet_straight_bond_floor, scheduled_amortizing_bond_floor]
        .iter()
        .any(|value| !value.is_finite() || *value < f64::MIN_POSITIVE)
        || [b_rem, k_sink, sigma_bond]
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(invalid());
    }
    let d1_delivery =
        (brc_log_price_ratio(b_rem, k_sink) + 0.5 * sigma_bond * sigma_bond) / sigma_bond;
    let d2_delivery = d1_delivery - sigma_bond;
    let delivery_put = k_sink * norm_cdf(-d2_delivery) - b_rem * norm_cdf(-d1_delivery);
    if !delivery_put.is_finite() {
        return Err(invalid());
    }
    let issuer_market_purchase_delivery_option_value =
        (-spec.risk_free_rate * t_mid).exp() * delivery_put.max(0.0);
    let net_sinking_fund_bond_floor = (scheduled_amortizing_bond_floor
        - issuer_market_purchase_delivery_option_value)
        .max(0.5 * bullet_straight_bond_floor);
    let n_sh = (spec.initial_par_principal / 100.0) * spec.conversion_ratio_per_100_par;
    if !n_sh.is_finite() || n_sh <= 0.0 {
        return Err(invalid());
    }
    let conversion_call = |floor: f64, tau: f64| -> Result<(f64, f64), InstrumentError> {
        let strike = floor * (spec.risk_free_rate * tau).exp() / n_sh;
        let width = spec.equity_volatility * tau.sqrt();
        if !strike.is_finite() || strike <= 0.0 || !width.is_finite() || width <= 0.0 {
            return Err(invalid());
        }
        let d1 = (brc_log_price_ratio(spec.spot_price, strike)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.equity_volatility * spec.equity_volatility)
                * tau)
            / width;
        let d2 = d1 - width;
        let call = spec.spot_price * (-spec.dividend_yield * tau).exp() * norm_cdf(d1)
            - strike * (-spec.risk_free_rate * tau).exp() * norm_cdf(d2);
        // Check the raw leg so max(0) cannot conceal an invalid intermediate.
        if !call.is_finite() || d1.is_nan() {
            return Err(invalid());
        }
        Ok((call.max(0.0), d1))
    };
    let (bullet_call, _) = conversion_call(bullet_straight_bond_floor, t)?;
    let (mid_call, d1_mid) = conversion_call(net_sinking_fund_bond_floor, t_mid)?;
    let (terminal_call, d1_t) = conversion_call(net_sinking_fund_bond_floor, t)?;
    let bullet_embedded_conversion_option_value = n_sh * bullet_call;
    let amortizing_embedded_conversion_option_value =
        n_sh * (phi_sink * mid_call + (1.0 - phi_sink) * terminal_call);
    let conversion_time_value_erosion_from_amortization = (bullet_embedded_conversion_option_value
        - amortizing_embedded_conversion_option_value)
        .max(0.0);
    let bullet_convertible_fair_value =
        bullet_straight_bond_floor + bullet_embedded_conversion_option_value;
    let sinking_fund_convertible_fair_value =
        net_sinking_fund_bond_floor + amortizing_embedded_conversion_option_value;
    let sinking_fund_effective_equity_delta = n_sh
        * (phi_sink * (-spec.dividend_yield * t_mid).exp() * norm_cdf(d1_mid)
            + (1.0 - phi_sink) * (-spec.dividend_yield * t).exp() * norm_cdf(d1_t));
    let report = BrennanSchwartzSinkingFundConvertibleReport {
        bullet_average_life_years,
        sinking_fund_average_life_years,
        bullet_straight_bond_floor,
        scheduled_amortizing_bond_floor,
        duration_shortening_credit_floor_uplift,
        issuer_market_purchase_delivery_option_value,
        net_sinking_fund_bond_floor,
        bullet_embedded_conversion_option_value,
        amortizing_embedded_conversion_option_value,
        conversion_time_value_erosion_from_amortization,
        bullet_convertible_fair_value,
        sinking_fund_convertible_fair_value,
        sinking_fund_effective_equity_delta,
    };
    if [
        report.bullet_average_life_years,
        report.sinking_fund_average_life_years,
        report.bullet_straight_bond_floor,
        report.scheduled_amortizing_bond_floor,
        report.duration_shortening_credit_floor_uplift,
        report.issuer_market_purchase_delivery_option_value,
        report.net_sinking_fund_bond_floor,
        report.bullet_embedded_conversion_option_value,
        report.amortizing_embedded_conversion_option_value,
        report.conversion_time_value_erosion_from_amortization,
        report.bullet_convertible_fair_value,
        report.sinking_fund_convertible_fair_value,
        report.sinking_fund_effective_equity_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.bullet_straight_bond_floor < f64::MIN_POSITIVE
        || report.scheduled_amortizing_bond_floor < f64::MIN_POSITIVE
        || report.net_sinking_fund_bond_floor < f64::MIN_POSITIVE
        || report.bullet_convertible_fair_value < f64::MIN_POSITIVE
        || report.sinking_fund_convertible_fair_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}
