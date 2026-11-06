use ql_ad::{Dual, Dual2, Real, ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::{brent_solve, newton_solve};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    ScheduleBuilder,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondRiskProfile {
    pub dirty_price: f64,
    pub modified_duration: f64,
    pub convexity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoBondImmunizationReport {
    pub weight_bond_1: f64,
    pub weight_bond_2: f64,
    pub notional_units_1: f64,
    pub notional_units_2: f64,
    pub portfolio_modified_duration: f64,
    pub portfolio_convexity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreeBondImmunizationReport {
    pub weights: [f64; 3],
    pub notional_units: [f64; 3],
    pub portfolio_modified_duration: f64,
    pub portfolio_convexity: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KeyRateHedgeInstrumentSpec {
    pub dirty_price: f64,
    pub key_rate_durations: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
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

#[derive(Clone, Debug, PartialEq)]
pub struct CashflowMatchingBondSpec {
    pub dirty_price: f64,
    pub period_cashflows: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BondTaxRegime {
    IndividualOrPublicFund20Pct,
    Qfii10Pct,
    InstitutionalExempt,
    Custom {
        coupon_tax_rate: f64,
        redemption_gain_tax_rate: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondCallPutExercise {
    pub exercise_time: f64,
    pub call_clean_price: Option<f64>,
    pub put_clean_price: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CallableBondTreeConfig {
    pub rate_volatility: f64,
    pub steps: usize,
    pub exercises: Vec<BondCallPutExercise>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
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
        if payment_time <= 0.0 {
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
    for step in (0..steps).rev() {
        let t = step as f64 * dt;
        let mut current = vec![T::zero(); step + 1];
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
        next = current;
    }
    next[0]
}

fn option_adjusted_spread_generic<T, C, F>(
    discount_curve: &C,
    target_dirty_price: T,
    config: &CallableBondTreeConfig,
    payment_times: &[f64],
    cashflows: &[f64],
    accrual_periods: &[(f64, f64, f64)],
    price_fn: F,
) -> T
where
    T: Real,
    C: YieldTermStructure<T>,
    F: Fn(&C, T, &CallableBondTreeConfig, &[f64], &[f64], &[(f64, f64, f64)]) -> T + Copy,
{
    let scalar = |oas: f64| {
        price_fn(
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
            price_fn(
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
    fn freq(&self) -> f64 {
        self.frequency.periods_per_year() as f64
    }
    fn flows<T: Real>(&self, y: T) -> T {
        let freq = self.freq();
        let base = T::one() + y / freq;
        let c = T::from_f64(self.notional * self.coupon_rate / freq);
        let mut p = T::zero();
        for (i, t) in self.payment_times.iter().enumerate() {
            let cf = if i + 1 == self.payment_times.len() {
                c + T::from_f64(self.notional)
            } else {
                c
            };
            p += cf / base.powf(*t * freq);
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

    fn cashflow_at(&self, i: usize) -> f64 {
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
        self.payment_times
            .iter()
            .enumerate()
            .filter(|(_, t)| **t > 0.0)
            .fold(T::zero(), |acc, (i, t)| {
                acc + T::from_f64(self.cashflow_at(i)) * discount_curve.discount_factor(*t)
            })
    }

    fn tree_cashflows(&self) -> Vec<f64> {
        (0..self.payment_times.len())
            .map(|index| self.cashflow_at(index))
            .collect()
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
            price_embedded_bond_tree::<T, _>,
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
        let option_embedded_dirty_price = self
            .price_with_embedded_options(discount_curve, 0.0, config)
            .val();
        let embedded_option_value = straight_dirty_price - option_embedded_dirty_price;
        let oas = self
            .option_adjusted_spread(discount_curve, target_dirty_price, config)
            .val();
        let delta_r = rate_bump_bps.abs().max(1.0) * 1e-4;
        let v_minus = self
            .price_with_embedded_options(discount_curve, oas - delta_r, config)
            .val();
        let v_plus = self
            .price_with_embedded_options(discount_curve, oas + delta_r, config)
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
        self.payment_times
            .iter()
            .enumerate()
            .filter(|(_, t)| **t > 0.0)
            .fold(T::zero(), |acc, (i, t)| {
                acc + T::from_f64(self.cashflow_at(i))
                    * discount_curve.discount_factor(*t)
                    * (-z_spread * *t).exp()
            })
    }

    pub fn z_spread<T: Real>(
        &self,
        discount_curve: &impl YieldTermStructure<T>,
        target_dirty_price: T,
    ) -> T {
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
                let dp = self
                    .payment_times
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| **t > 0.0)
                    .fold(0.0, |acc, (i, t)| {
                        acc - self.cashflow_at(i)
                            * discount_curve.discount_factor(*t).val()
                            * *t
                            * (-x * *t).exp()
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
        let fx = self
            .payment_times
            .iter()
            .enumerate()
            .filter(|(_, t)| **t > 0.0)
            .fold(T::zero(), |acc, (i, t)| {
                acc - T::from_f64(self.cashflow_at(i))
                    * discount_curve.discount_factor(*t)
                    * *t
                    * (T::from_f64(-root * *t)).exp()
            });
        let fxx = self
            .payment_times
            .iter()
            .enumerate()
            .filter(|(_, t)| **t > 0.0)
            .fold(0.0, |acc, (i, t)| {
                acc + self.cashflow_at(i)
                    * discount_curve.discount_factor(*t).val()
                    * *t
                    * *t
                    * (-root * *t).exp()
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
        self.payment_times
            .iter()
            .enumerate()
            .fold(T::zero(), |acc, (i, t)| {
                let coupon = c * (1.0 - coupon_tax);
                let mut cf = coupon;
                if i + 1 == self.payment_times.len() {
                    let redemption_gain = 0.0_f64;
                    cf += self.notional + redemption_gain * (1.0 - redemption_tax);
                }
                acc + T::from_f64(cf) / base.powf(*t * freq)
            })
    }

    pub fn post_tax_yield_to_maturity<T: Real>(
        &self,
        target_dirty_price: T,
        tax_regime: BondTaxRegime,
    ) -> T {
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
        for (i, t) in self.payment_times.iter().copied().enumerate() {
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

#[derive(Debug, Clone, PartialEq)]
pub struct ZeroCouponBondSpec {
    pub settlement_date: Date,
    pub maturity_date: Date,
    pub face_value: f64,
    pub day_counter: DayCounter,
}

#[derive(Debug, Clone, PartialEq)]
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
            price_embedded_bond_tree::<T, _>,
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
        let option_embedded_dirty_price = self
            .price_with_embedded_options(discount_curve, 0.0, config)
            .val();
        let embedded_option_value = straight_dirty_price - option_embedded_dirty_price;
        let oas = self
            .option_adjusted_spread(discount_curve, target_dirty_price, config)
            .val();
        let delta_r = rate_bump_bps.abs().max(1.0) * 1e-4;
        let v_minus = self
            .price_with_embedded_options(discount_curve, oas - delta_r, config)
            .val();
        let v_plus = self
            .price_with_embedded_options(discount_curve, oas + delta_r, config)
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

/// Horizon assumptions for curve roll-down and parallel/twisted yield shocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondHorizonScenarioSpec {
    pub horizon_years: f64,
    pub reinvestment_rate: f64,
    pub parallel_yield_shift: f64,
    pub short_end_twist_shift: f64,
    pub long_end_twist_shift: f64,
}

/// Decomposition of a bond's horizon total return.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondHorizonReturnBreakdown {
    pub initial_dirty_price: f64,
    pub initial_yield_to_maturity: f64,
    pub initial_modified_duration: f64,
    pub initial_convexity: f64,
    pub coupon_and_reinvestment_return: f64,
    pub pull_to_par_unchanged_yield_return: f64,
    pub curve_rolldown_return: f64,
    pub scenario_shift_return: f64,
    pub total_horizon_return: f64,
}

/// Duration-matched barbell versus bullet comparison and horizon outcomes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondStructureComparisonReport {
    pub short_wing_weight: f64,
    pub long_wing_weight: f64,
    pub bullet_breakdown: BondHorizonReturnBreakdown,
    pub barbell_breakdown: BondHorizonReturnBreakdown,
    pub barbell_convexity_advantage: f64,
    pub bullet_yield_advantage: f64,
    pub breakeven_yield_volatility_annual: f64,
    pub barbell_outperformance_return: f64,
}

fn horizon_dirty_at_yield(bond: &ResolvedFixedRateBond, horizon: f64, yield_rate: f64) -> f64 {
    let base = 1.0 + yield_rate / bond.freq();
    if !base.is_finite() || base <= 0.0 {
        return f64::NAN;
    }
    bond.payment_times
        .iter()
        .enumerate()
        .filter(|(_, time)| **time > horizon)
        .map(|(index, time)| bond.cashflow_at(index) / base.powf((*time - horizon) * bond.freq()))
        .sum()
}

fn bond_horizon_breakdown(
    discount_curve: &impl YieldTermStructure<f64>,
    bond: &ResolvedFixedRateBond,
    short_maturity: f64,
    long_maturity: f64,
    scenario: &BondHorizonScenarioSpec,
) -> Result<BondHorizonReturnBreakdown, String> {
    let horizon = scenario.horizon_years;
    let initial_dirty_price = bond.dirty_price_from_curve(discount_curve);
    let initial_dirty_price = initial_dirty_price.val();
    if !initial_dirty_price.is_finite() || initial_dirty_price <= 0.0 {
        return Err("bond initial dirty price must be finite and positive".into());
    }
    let initial_yield_to_maturity = bond.yield_to_maturity(initial_dirty_price).val();
    let initial_modified_duration = bond.modified_duration(initial_yield_to_maturity);
    let initial_convexity = bond.convexity(initial_yield_to_maturity);
    if !initial_yield_to_maturity.is_finite()
        || !initial_modified_duration.is_finite()
        || !initial_convexity.is_finite()
    {
        return Err("bond curve risk measures are non-finite".into());
    }

    let coupon_amount_at_horizon = bond
        .payment_times
        .iter()
        .filter(|time| **time > 0.0 && **time <= horizon)
        .map(|time| {
            let coupon = bond.notional * bond.coupon_rate / bond.freq();
            coupon * (scenario.reinvestment_rate * (horizon - *time)).exp()
        })
        .sum::<f64>();
    let coupon_and_reinvestment_return = coupon_amount_at_horizon / initial_dirty_price;

    let unchanged_horizon_price = horizon_dirty_at_yield(bond, horizon, initial_yield_to_maturity);
    if !unchanged_horizon_price.is_finite() {
        return Err("unchanged-yield horizon price is non-finite".into());
    }
    let pull_to_par_unchanged_yield_return =
        (unchanged_horizon_price - initial_dirty_price) / initial_dirty_price;

    let rolled_price = bond
        .payment_times
        .iter()
        .enumerate()
        .filter(|(_, time)| **time > horizon)
        .map(|(index, time)| {
            bond.cashflow_at(index) * discount_curve.discount_factor(*time - horizon)
        })
        .sum::<f64>();
    if !rolled_price.is_finite() || rolled_price <= 0.0 {
        return Err("rolled-down price is non-finite or non-positive".into());
    }
    let curve_rolldown_return = (rolled_price - unchanged_horizon_price) / initial_dirty_price;

    let remaining_cashflows = bond
        .payment_times
        .iter()
        .enumerate()
        .filter(|(_, time)| **time > horizon)
        .count();
    if remaining_cashflows == 0 {
        return Err("bond has no cashflows after the horizon".into());
    }
    let frequency = bond.freq();
    let root_function =
        |yield_rate: f64| horizon_dirty_at_yield(bond, horizon, yield_rate) - rolled_price;
    let lower = -frequency + 1e-10;
    let upper = 5.0;
    let rolled_yield = brent_solve(root_function, lower, upper, 1e-13, 200)
        .map_err(|_| "rolled-down yield is not bracketed".to_string())?;
    let maturity = bond.payment_times.last().copied().unwrap_or(0.0);
    let denominator = (long_maturity - short_maturity).max(1e-6);
    let alpha = ((maturity - short_maturity) / denominator).clamp(0.0, 1.0);
    let scenario_yield_shift = scenario.parallel_yield_shift
        + (1.0 - alpha) * scenario.short_end_twist_shift
        + alpha * scenario.long_end_twist_shift;
    let scenario_price = horizon_dirty_at_yield(bond, horizon, rolled_yield + scenario_yield_shift);
    if !scenario_price.is_finite() {
        return Err("scenario horizon price is non-finite".into());
    }
    let scenario_shift_return = (scenario_price - rolled_price) / initial_dirty_price;
    let total_horizon_return = coupon_and_reinvestment_return
        + pull_to_par_unchanged_yield_return
        + curve_rolldown_return
        + scenario_shift_return;
    let direct_return =
        (coupon_amount_at_horizon + scenario_price - initial_dirty_price) / initial_dirty_price;
    if !total_horizon_return.is_finite() || !direct_return.is_finite() {
        return Err("bond horizon return is non-finite".into());
    }
    Ok(BondHorizonReturnBreakdown {
        initial_dirty_price,
        initial_yield_to_maturity,
        initial_modified_duration,
        initial_convexity,
        coupon_and_reinvestment_return,
        pull_to_par_unchanged_yield_return,
        curve_rolldown_return,
        scenario_shift_return,
        total_horizon_return,
    })
}

/// Evaluate horizon total returns and a duration-neutral barbell against a
/// bullet bond on a common initial discount curve.
pub fn evaluate_bond_rolldown_and_barbell_vs_bullet(
    discount_curve: &impl YieldTermStructure<f64>,
    short_wing: &ResolvedFixedRateBond,
    bullet: &ResolvedFixedRateBond,
    long_wing: &ResolvedFixedRateBond,
    scenario: &BondHorizonScenarioSpec,
) -> Result<BondStructureComparisonReport, String> {
    let scenario_values = [
        scenario.horizon_years,
        scenario.reinvestment_rate,
        scenario.parallel_yield_shift,
        scenario.short_end_twist_shift,
        scenario.long_end_twist_shift,
    ];
    if scenario_values.iter().any(|value| !value.is_finite()) || scenario.horizon_years <= 0.0 {
        return Err("horizon scenario fields must be finite and have positive horizon".into());
    }
    let maturity_of =
        |bond: &ResolvedFixedRateBond| bond.payment_times.last().copied().unwrap_or(0.0);
    let short_maturity = maturity_of(short_wing);
    let bullet_maturity = maturity_of(bullet);
    let long_maturity = maturity_of(long_wing);
    if [short_maturity, bullet_maturity, long_maturity]
        .iter()
        .any(|maturity| !maturity.is_finite() || *maturity <= scenario.horizon_years + 1e-6)
    {
        return Err("each bond must have maturity beyond the horizon".into());
    }

    let initial_metrics = |bond: &ResolvedFixedRateBond| -> Result<(f64, f64, f64), String> {
        let price = bond.dirty_price_from_curve(discount_curve).val();
        if !price.is_finite() || price <= 0.0 {
            return Err("bond dirty price must be finite and positive".into());
        }
        let ytm = bond.yield_to_maturity(price).val();
        let duration = bond.modified_duration(ytm);
        if !ytm.is_finite() || !duration.is_finite() {
            return Err("bond yield or duration is non-finite".into());
        }
        Ok((price, ytm, duration))
    };
    let (_, _, short_duration) = initial_metrics(short_wing)?;
    let (_, _, bullet_duration) = initial_metrics(bullet)?;
    let (_, _, long_duration) = initial_metrics(long_wing)?;
    if !(short_duration < bullet_duration && bullet_duration < long_duration) {
        return Err("bond durations must be strictly ordered short < bullet < long".into());
    }
    let denominator = long_duration - short_duration;
    if !denominator.is_finite() || denominator <= 1e-12 {
        return Err("barbell duration denominator is degenerate".into());
    }
    let short_wing_weight = (long_duration - bullet_duration) / denominator;
    let long_wing_weight = 1.0 - short_wing_weight;
    if !short_wing_weight.is_finite()
        || !long_wing_weight.is_finite()
        || short_wing_weight < 0.0
        || long_wing_weight < 0.0
    {
        return Err("barbell weights are invalid".into());
    }

    let bullet_breakdown = bond_horizon_breakdown(
        discount_curve,
        bullet,
        short_maturity,
        long_maturity,
        scenario,
    )?;
    let short_breakdown = bond_horizon_breakdown(
        discount_curve,
        short_wing,
        short_maturity,
        long_maturity,
        scenario,
    )?;
    let long_breakdown = bond_horizon_breakdown(
        discount_curve,
        long_wing,
        short_maturity,
        long_maturity,
        scenario,
    )?;
    let blend = |short_value: f64, long_value: f64| {
        short_wing_weight * short_value + long_wing_weight * long_value
    };
    let barbell_breakdown = BondHorizonReturnBreakdown {
        initial_dirty_price: blend(
            short_breakdown.initial_dirty_price,
            long_breakdown.initial_dirty_price,
        ),
        initial_yield_to_maturity: blend(
            short_breakdown.initial_yield_to_maturity,
            long_breakdown.initial_yield_to_maturity,
        ),
        initial_modified_duration: blend(
            short_breakdown.initial_modified_duration,
            long_breakdown.initial_modified_duration,
        ),
        initial_convexity: blend(
            short_breakdown.initial_convexity,
            long_breakdown.initial_convexity,
        ),
        coupon_and_reinvestment_return: blend(
            short_breakdown.coupon_and_reinvestment_return,
            long_breakdown.coupon_and_reinvestment_return,
        ),
        pull_to_par_unchanged_yield_return: blend(
            short_breakdown.pull_to_par_unchanged_yield_return,
            long_breakdown.pull_to_par_unchanged_yield_return,
        ),
        curve_rolldown_return: blend(
            short_breakdown.curve_rolldown_return,
            long_breakdown.curve_rolldown_return,
        ),
        scenario_shift_return: blend(
            short_breakdown.scenario_shift_return,
            long_breakdown.scenario_shift_return,
        ),
        total_horizon_return: blend(
            short_breakdown.total_horizon_return,
            long_breakdown.total_horizon_return,
        ),
    };
    let barbell_convexity_advantage =
        barbell_breakdown.initial_convexity - bullet_breakdown.initial_convexity;
    let bullet_yield_advantage =
        bullet_breakdown.initial_yield_to_maturity - barbell_breakdown.initial_yield_to_maturity;
    let breakeven_yield_volatility_annual =
        (2.0 * bullet_yield_advantage.max(0.0) / barbell_convexity_advantage.max(1e-12)).sqrt();
    let barbell_outperformance_return =
        barbell_breakdown.total_horizon_return - bullet_breakdown.total_horizon_return;
    let outputs = [
        short_wing_weight,
        long_wing_weight,
        barbell_convexity_advantage,
        bullet_yield_advantage,
        breakeven_yield_volatility_annual,
        barbell_outperformance_return,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err("barbell comparison result is non-finite".into());
    }
    Ok(BondStructureComparisonReport {
        short_wing_weight,
        long_wing_weight,
        bullet_breakdown,
        barbell_breakdown,
        barbell_convexity_advantage,
        bullet_yield_advantage,
        breakeven_yield_volatility_annual,
        barbell_outperformance_return,
    })
}

/// Structural and numerical failures for embedded-option bond analytics.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum InstrumentError {
    #[error("invalid embedded-option bond request: {0}")]
    InvalidRequest(String),
    #[error("embedded-option bond valuation failed: {0}")]
    Valuation(String),
    #[error("market dirty price is outside the spread calibration bracket")]
    CalibrationBracket,
}

/// Schedule row for a corporate bond with step-up coupons, sinking-fund principal, and embedded call/put options.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddedOptionBondSpec {
    /// Schedule of coupon, sinking-fund principal, call, and put dates.
    pub schedule: Vec<EmbeddedOptionBondScheduleRow>,
    /// Normal short-rate volatility (`>= 0`).
    pub short_rate_volatility: f64,
    /// Parallel curve shift size in basis points for effective risk (`> 0`).
    pub rate_bump_bps: f64,
}

/// Valuation, OAS decomposition, and effective duration/convexity report for an embedded-option corporate bond.
#[derive(Debug, Clone, Copy, PartialEq)]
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

#[derive(Debug, Clone, PartialEq)]
pub struct BondAssetSwapSpreadSpec {
    pub clean_market_price_100: f64,
    pub accrued_interest_100: f64,
    pub coupon_payment_times_years: Vec<f64>,
    pub coupon_amounts_per_100: Vec<f64>,
    pub redemption_principal_100: f64,
    pub swap_float_payment_times_years: Vec<f64>,
    pub swap_float_accrual_fractions: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondAssetSwapSpreadReport {
    pub dirty_market_price_100: f64,
    pub risk_free_bond_pv_100: f64,
    pub swap_annuity_pv01_per_100: f64,
    pub par_asset_swap_spread_bps: f64,
    pub market_value_asset_swap_spread_bps: f64,
    pub zero_volatility_z_spread_bps: f64,
    pub z_spread_minus_par_asw_basis_bps: f64,
}

pub fn evaluate_bond_par_and_market_value_asset_swap_spread(
    curve: &impl YieldTermStructure<f64>,
    spec: &BondAssetSwapSpreadSpec,
) -> Result<BondAssetSwapSpreadReport, InstrumentError> {
    if !spec.clean_market_price_100.is_finite()
        || spec.clean_market_price_100 <= 0.0
        || !spec.accrued_interest_100.is_finite()
        || !(0.0..25.0).contains(&spec.accrued_interest_100)
        || spec.coupon_payment_times_years.is_empty()
        || spec.coupon_payment_times_years.len() != spec.coupon_amounts_per_100.len()
        || spec
            .coupon_payment_times_years
            .iter()
            .any(|time| !time.is_finite() || *time <= 0.0 || *time > 50.0)
        || spec
            .coupon_amounts_per_100
            .iter()
            .any(|coupon| !coupon.is_finite() || !(0.0..=25.0).contains(coupon))
        || !spec.redemption_principal_100.is_finite()
        || !(spec.redemption_principal_100 > 0.0 && spec.redemption_principal_100 <= 150.0)
        || spec.swap_float_payment_times_years.is_empty()
        || spec.swap_float_payment_times_years.len() != spec.swap_float_accrual_fractions.len()
        || spec
            .swap_float_payment_times_years
            .iter()
            .any(|time| !time.is_finite() || *time <= 0.0 || *time > 50.0)
        || spec
            .swap_float_accrual_fractions
            .iter()
            .any(|accrual| !accrual.is_finite() || *accrual <= 0.0 || *accrual > 1.5)
    {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap bond inputs are outside their domains".into(),
        ));
    }
    if spec
        .coupon_payment_times_years
        .windows(2)
        .any(|window| window[1] <= window[0])
        || spec
            .swap_float_payment_times_years
            .windows(2)
            .any(|window| window[1] <= window[0])
    {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap payment times must be strictly increasing".into(),
        ));
    }
    let maturity_time = *spec
        .coupon_payment_times_years
        .last()
        .expect("coupon payment times validated non-empty");
    let swap_maturity_time = *spec
        .swap_float_payment_times_years
        .last()
        .expect("swap payment times validated non-empty");
    if (swap_maturity_time - maturity_time).abs() > 1e-12 {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap legs must share a maturity time".into(),
        ));
    }

    let dirty_market_price_100 = spec.clean_market_price_100 + spec.accrued_interest_100;
    let mut risk_free_bond_pv_100 = 0.0;
    for (time, coupon) in spec
        .coupon_payment_times_years
        .iter()
        .zip(spec.coupon_amounts_per_100.iter())
    {
        risk_free_bond_pv_100 += coupon * curve.discount_factor(*time);
    }
    risk_free_bond_pv_100 += spec.redemption_principal_100 * curve.discount_factor(maturity_time);
    let mut swap_annuity_discounted_accrual_sum = 0.0;
    for (time, accrual) in spec
        .swap_float_payment_times_years
        .iter()
        .zip(spec.swap_float_accrual_fractions.iter())
    {
        swap_annuity_discounted_accrual_sum += accrual * curve.discount_factor(*time);
    }
    let swap_annuity_pv01_per_100 = 100.0 * swap_annuity_discounted_accrual_sum;
    if !swap_annuity_pv01_per_100.is_finite() || swap_annuity_pv01_per_100 <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap annuity must be finite and positive".into(),
        ));
    }
    let par_asset_swap_spread_bps =
        10_000.0 * (risk_free_bond_pv_100 - dirty_market_price_100) / swap_annuity_pv01_per_100;
    let df_maturity = curve.discount_factor(maturity_time);
    let market_value_asset_swap_spread_bps = 10_000.0
        * (risk_free_bond_pv_100
            - dirty_market_price_100
            - (spec.redemption_principal_100 - dirty_market_price_100) * df_maturity)
        / ((dirty_market_price_100 / 100.0) * swap_annuity_pv01_per_100);
    let pv_with_z = |z: f64| {
        let mut pv = 0.0;
        for (time, coupon) in spec
            .coupon_payment_times_years
            .iter()
            .zip(spec.coupon_amounts_per_100.iter())
        {
            pv += coupon * curve.discount_factor(*time) * (-z * *time).exp();
        }
        pv + spec.redemption_principal_100
            * curve.discount_factor(maturity_time)
            * (-z * maturity_time).exp()
    };
    let lower_z = -0.15;
    let upper_z = 0.50;
    let lower_pv = pv_with_z(lower_z);
    let upper_pv = pv_with_z(upper_z);
    if !lower_pv.is_finite()
        || !upper_pv.is_finite()
        || dirty_market_price_100 > lower_pv
        || dirty_market_price_100 < upper_pv
    {
        return Err(InstrumentError::CalibrationBracket);
    }
    let pv_at_zero = pv_with_z(0.0);
    let z_spread = if dirty_market_price_100 == pv_at_zero {
        0.0
    } else {
        let mut low = lower_z;
        let mut high = upper_z;
        for _ in 0..80 {
            let mid = 0.5 * (low + high);
            let pv_mid = pv_with_z(mid);
            if !pv_mid.is_finite() {
                return Err(InstrumentError::InvalidRequest(
                    "asset-swap z-spread valuation is non-finite".into(),
                ));
            }
            if pv_mid > dirty_market_price_100 {
                low = mid;
            } else {
                high = mid;
            }
        }
        0.5 * (low + high)
    };
    let zero_volatility_z_spread_bps = 10_000.0 * z_spread;
    let z_spread_minus_par_asw_basis_bps = zero_volatility_z_spread_bps - par_asset_swap_spread_bps;
    let report = BondAssetSwapSpreadReport {
        dirty_market_price_100,
        risk_free_bond_pv_100,
        swap_annuity_pv01_per_100,
        par_asset_swap_spread_bps,
        market_value_asset_swap_spread_bps,
        zero_volatility_z_spread_bps,
        z_spread_minus_par_asw_basis_bps,
    };
    if [
        report.dirty_market_price_100,
        report.risk_free_bond_pv_100,
        report.swap_annuity_pv01_per_100,
        report.par_asset_swap_spread_bps,
        report.market_value_asset_swap_spread_bps,
        report.zero_volatility_z_spread_bps,
        report.z_spread_minus_par_asw_basis_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap spread result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// A par CDS quote used as a pillar in a piecewise-constant hazard curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CdsPillarQuote {
    pub maturity_time: f64,
    pub par_cds_spread_bps: f64,
    pub standard_running_coupon_bps: f64,
}

/// A bootstrapped hazard, survival, and premium/protection valuation node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrappedCdsPillarNode {
    pub maturity_time: f64,
    pub piecewise_hazard_rate: f64,
    pub survival_probability: f64,
    pub risky_pv01: f64,
    pub protection_leg_pv: f64,
    pub upfront_charge_fraction: f64,
}

/// Inputs for CDS survival-curve bootstrapping and CDS-versus-bond basis.
#[derive(Debug, Clone, PartialEq)]
pub struct CdsBondBasisSpec {
    pub recovery_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub pillars: Vec<CdsPillarQuote>,
    pub target_bond_maturity: f64,
    pub bond_z_spread_bps: f64,
    pub repo_financing_spread_bps: f64,
}

/// Bootstrapped CDS nodes and the cash-bond/CDS basis decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct CdsBondBasisReport {
    pub pillars: Vec<BootstrappedCdsPillarNode>,
    pub interpolated_cds_par_spread_bps: f64,
    pub bond_survival_probability: f64,
    pub raw_cds_bond_basis_bps: f64,
    pub funding_adjusted_net_basis_bps: f64,
    pub implied_negative_basis_arbitrage_carry_bps: f64,
}

fn cds_survival_probability(time: f64, pillar_maturities: &[f64], hazard_rates: &[f64]) -> f64 {
    if time <= 0.0 {
        return 1.0;
    }
    if pillar_maturities.is_empty() || hazard_rates.is_empty() {
        return 1.0;
    }
    let mut cumulative_hazard = 0.0;
    let mut interval_start = 0.0;
    let mut index = 0;
    while index < pillar_maturities.len() && index < hazard_rates.len() {
        let interval_end = pillar_maturities[index];
        let upper = time.min(interval_end);
        if upper > interval_start {
            cumulative_hazard += hazard_rates[index] * (upper - interval_start);
        }
        if time <= interval_end {
            break;
        }
        interval_start = interval_end;
        index += 1;
    }
    if time > interval_start && index >= pillar_maturities.len() {
        let last_hazard = *hazard_rates.last().unwrap_or(&0.0);
        cumulative_hazard += last_hazard * (time - interval_start);
    }
    (-cumulative_hazard).exp()
}

fn cds_valuation_on_grid(
    curve: &impl YieldTermStructure<f64>,
    recovery_rate: f64,
    coupon_frequency_per_year: usize,
    maturity: f64,
    pillar_maturities: &[f64],
    hazard_rates: &[f64],
) -> Result<(f64, f64, f64), InstrumentError> {
    let dt_base = 1.0 / coupon_frequency_per_year as f64;
    let n_steps = ((maturity / dt_base).ceil() as usize).max(1);
    let dt = maturity / n_steps as f64;
    let mut risky_pv01 = 0.0;
    let mut protection_leg_pv = 0.0;
    let mut previous_survival = 1.0;
    for step in 1..=n_steps {
        let time = step as f64 * dt;
        let discount = curve.discount_factor(time);
        if !discount.is_finite() || discount <= 0.0 {
            return Err(InstrumentError::Valuation(
                "discount factor must be finite and positive".into(),
            ));
        }
        let survival = cds_survival_probability(time, pillar_maturities, hazard_rates);
        if !survival.is_finite() || !(0.0..=1.0).contains(&survival) {
            return Err(InstrumentError::Valuation(
                "survival probability is non-finite or outside [0, 1]".into(),
            ));
        }
        risky_pv01 += dt * discount * 0.5 * (previous_survival + survival);
        protection_leg_pv += (1.0 - recovery_rate) * discount * (previous_survival - survival);
        previous_survival = survival;
    }
    let terminal_survival = cds_survival_probability(maturity, pillar_maturities, hazard_rates);
    if !risky_pv01.is_finite()
        || !protection_leg_pv.is_finite()
        || !terminal_survival.is_finite()
        || risky_pv01 <= 0.0
    {
        return Err(InstrumentError::Valuation(
            "CDS valuation produced a non-finite result".into(),
        ));
    }
    Ok((risky_pv01, protection_leg_pv, terminal_survival))
}

/// Bootstrap a piecewise-constant CDS hazard curve and evaluate its basis to a
/// risky corporate or convertible bond spread.
pub fn bootstrap_cds_survival_curve_and_evaluate_basis(
    curve: &impl YieldTermStructure<f64>,
    spec: &CdsBondBasisSpec,
) -> Result<CdsBondBasisReport, InstrumentError> {
    if !spec.recovery_rate.is_finite() || spec.recovery_rate < 0.0 || spec.recovery_rate >= 1.0 {
        return Err(InstrumentError::InvalidRequest(
            "recovery_rate must be finite and in [0, 1)".into(),
        ));
    }
    if !matches!(spec.coupon_frequency_per_year, 1 | 2 | 4 | 12) {
        return Err(InstrumentError::InvalidRequest(
            "coupon_frequency_per_year must be one of 1, 2, 4, or 12".into(),
        ));
    }
    if spec.pillars.is_empty() {
        return Err(InstrumentError::InvalidRequest(
            "pillars must be non-empty".into(),
        ));
    }
    let mut previous_maturity = 0.0;
    for pillar in &spec.pillars {
        if !pillar.maturity_time.is_finite()
            || pillar.maturity_time <= 0.0
            || !pillar.par_cds_spread_bps.is_finite()
            || pillar.par_cds_spread_bps <= 0.0
            || pillar.par_cds_spread_bps >= 10_000.0
            || !pillar.standard_running_coupon_bps.is_finite()
            || pillar.standard_running_coupon_bps < 0.0
            || pillar.standard_running_coupon_bps >= 10_000.0
            || pillar.maturity_time <= previous_maturity
        {
            return Err(InstrumentError::InvalidRequest(
                "CDS pillars must be finite, positive, and strictly increasing".into(),
            ));
        }
        previous_maturity = pillar.maturity_time;
    }
    let final_pillar_maturity = spec.pillars.last().unwrap().maturity_time;
    if !spec.target_bond_maturity.is_finite()
        || spec.target_bond_maturity <= 0.0
        || spec.target_bond_maturity > final_pillar_maturity
    {
        return Err(InstrumentError::InvalidRequest(
            "target_bond_maturity must lie within the pillar range".into(),
        ));
    }
    if !spec.bond_z_spread_bps.is_finite() || !spec.repo_financing_spread_bps.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "bond and repo spreads must be finite".into(),
        ));
    }

    let pillar_maturities: Vec<f64> = spec
        .pillars
        .iter()
        .map(|pillar| pillar.maturity_time)
        .collect();
    let mut hazard_rates = vec![0.0; spec.pillars.len()];
    let mut nodes = Vec::with_capacity(spec.pillars.len());

    for (index, pillar) in spec.pillars.iter().enumerate() {
        let par_rate = pillar.par_cds_spread_bps * 1e-4;
        let residual = |candidate: f64, rates: &mut [f64]| {
            rates[index] = candidate;
            cds_valuation_on_grid(
                curve,
                spec.recovery_rate,
                spec.coupon_frequency_per_year,
                pillar.maturity_time,
                &pillar_maturities,
                rates,
            )
            .map(|(risky_pv01, protection_leg_pv, _)| protection_leg_pv - par_rate * risky_pv01)
        };

        let lower = residual(0.0, &mut hazard_rates)?;
        let upper = residual(5.0, &mut hazard_rates)?;
        if !lower.is_finite() || !upper.is_finite() || lower > 0.0 || upper < 0.0 {
            return Err(InstrumentError::Valuation(
                "CDS hazard root is not bracketed on [0, 5]".into(),
            ));
        }
        let mut left = 0.0;
        let mut right = 5.0;
        let mut root = 0.5 * (left + right);
        for _ in 0..80 {
            root = 0.5 * (left + right);
            let value = residual(root, &mut hazard_rates)?;
            if !value.is_finite() {
                return Err(InstrumentError::Valuation(
                    "CDS hazard residual is non-finite".into(),
                ));
            }
            if value.abs() < 1e-13 || (right - left).abs() < 1e-13 {
                break;
            }
            if value > 0.0 {
                right = root;
            } else {
                left = root;
            }
        }
        hazard_rates[index] = root;
        let (risky_pv01, protection_leg_pv, survival_probability) = cds_valuation_on_grid(
            curve,
            spec.recovery_rate,
            spec.coupon_frequency_per_year,
            pillar.maturity_time,
            &pillar_maturities,
            &hazard_rates,
        )?;
        let upfront_charge_fraction =
            protection_leg_pv - pillar.standard_running_coupon_bps * 1e-4 * risky_pv01;
        nodes.push(BootstrappedCdsPillarNode {
            maturity_time: pillar.maturity_time,
            piecewise_hazard_rate: root,
            survival_probability,
            risky_pv01,
            protection_leg_pv,
            upfront_charge_fraction,
        });
    }

    let (target_risky_pv01, target_protection_leg_pv, bond_survival_probability) =
        cds_valuation_on_grid(
            curve,
            spec.recovery_rate,
            spec.coupon_frequency_per_year,
            spec.target_bond_maturity,
            &pillar_maturities,
            &hazard_rates,
        )?;
    let interpolated_cds_par_spread_bps = 1e4 * target_protection_leg_pv / target_risky_pv01;
    let raw_cds_bond_basis_bps = interpolated_cds_par_spread_bps - spec.bond_z_spread_bps;
    let funding_adjusted_net_basis_bps =
        interpolated_cds_par_spread_bps - (spec.bond_z_spread_bps - spec.repo_financing_spread_bps);
    let implied_negative_basis_arbitrage_carry_bps = (-funding_adjusted_net_basis_bps).max(0.0);

    let report = CdsBondBasisReport {
        pillars: nodes,
        interpolated_cds_par_spread_bps,
        bond_survival_probability,
        raw_cds_bond_basis_bps,
        funding_adjusted_net_basis_bps,
        implied_negative_basis_arbitrage_carry_bps,
    };
    if report
        .pillars
        .iter()
        .flat_map(|node| {
            [
                node.maturity_time,
                node.piecewise_hazard_rate,
                node.survival_probability,
                node.risky_pv01,
                node.protection_leg_pv,
                node.upfront_charge_fraction,
            ]
        })
        .chain([
            report.interpolated_cds_par_spread_bps,
            report.bond_survival_probability,
            report.raw_cds_bond_basis_bps,
            report.funding_adjusted_net_basis_bps,
            report.implied_negative_basis_arbitrage_carry_bps,
        ])
        .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::Valuation(
            "CDS basis report is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiabilityCashflowNode {
    pub payment_time: f64,
    pub liability_amount: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HedgingBondCashflowNode {
    pub payment_time: f64,
    pub cashflow_amount: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HedgingBondInstrumentSpec {
    pub instrument_id: String,
    pub cashflows: Vec<HedgingBondCashflowNode>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HedgingBondRiskSummary {
    pub instrument_id: String,
    pub dirty_price: f64,
    pub macaulay_duration: f64,
    pub parallel_dv01: f64,
    pub convexity: f64,
    pub key_rate_dv01s: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BondImmunizationSpec {
    pub liabilities: Vec<LiabilityCashflowNode>,
    pub key_rate_tenors: Vec<f64>,
    pub hedging_instruments: Vec<HedgingBondInstrumentSpec>,
    pub ridge_regularization: f64,
}

#[derive(Debug, Clone, PartialEq)]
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

#[derive(Debug, Clone, PartialEq)]
pub struct HorizonBondCarryRollSpec {
    pub bond_id: String,
    pub maturity_years: f64,
    pub coupon_rate: f64,
    pub payment_frequency_per_year: usize,
    pub expected_yield_change_bps: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HorizonBondReturnBreakdown {
    pub bond_id: String,
    pub initial_dirty_price: f64,
    pub initial_ytm: f64,
    pub modified_duration: f64,
    pub convexity: f64,
    pub coupon_carry_return: f64,
    pub pull_to_par_accretion_return: f64,
    pub rolldown_capital_gain_return: f64,
    pub yield_shift_duration_convexity_return: f64,
    pub total_expected_horizon_return: f64,
    pub breakeven_yield_widening_bps: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ButterflyBarbellerSpec {
    pub horizon_years: f64,
    pub short_wing: HorizonBondCarryRollSpec,
    pub belly_bullet: HorizonBondCarryRollSpec,
    pub long_wing: HorizonBondCarryRollSpec,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ButterflyTradeHorizonReport {
    pub short_wing_report: HorizonBondReturnBreakdown,
    pub belly_bullet_report: HorizonBondReturnBreakdown,
    pub long_wing_report: HorizonBondReturnBreakdown,
    pub short_wing_market_value_weight: f64,
    pub belly_bullet_market_value_weight: f64,
    pub long_wing_market_value_weight: f64,
    pub net_parallel_duration_exposure: f64,
    pub butterfly_net_convexity_advantage: f64,
    pub butterfly_expected_horizon_return: f64,
}

fn validate_horizon_bond_spec(
    bond: &HorizonBondCarryRollSpec,
    horizon_years: f64,
) -> Result<(), InstrumentError> {
    if bond.bond_id.is_empty() {
        return Err(InstrumentError::InvalidRequest(
            "bond_id must be non-empty".into(),
        ));
    }
    if !bond.maturity_years.is_finite() || bond.maturity_years <= horizon_years + 0.1 {
        return Err(InstrumentError::InvalidRequest(
            "maturity must exceed horizon by more than 0.1 years".into(),
        ));
    }
    if !bond.coupon_rate.is_finite() || bond.coupon_rate < 0.0 || bond.coupon_rate >= 0.50 {
        return Err(InstrumentError::InvalidRequest(
            "coupon rate must be finite and in [0, 0.50)".into(),
        ));
    }
    if !matches!(bond.payment_frequency_per_year, 1 | 2 | 4 | 12) {
        return Err(InstrumentError::InvalidRequest(
            "payment frequency must be one of 1, 2, 4, or 12".into(),
        ));
    }
    if !bond.expected_yield_change_bps.is_finite() || bond.expected_yield_change_bps.abs() > 2_000.0
    {
        return Err(InstrumentError::InvalidRequest(
            "expected yield change must be finite and within 2,000 bps".into(),
        ));
    }
    Ok(())
}

fn evaluate_single_horizon_bond(
    curve: &impl YieldTermStructure<f64>,
    horizon_years: f64,
    bond: &HorizonBondCarryRollSpec,
) -> Result<HorizonBondReturnBreakdown, InstrumentError> {
    let frequency = bond.payment_frequency_per_year as f64;
    let dt = 1.0 / frequency;
    let n_float = (bond.maturity_years * frequency).round();
    if !n_float.is_finite() || n_float < 1.0 || n_float > usize::MAX as f64 {
        return Err(InstrumentError::InvalidRequest(
            "coupon schedule has an unsupported number of periods".into(),
        ));
    }
    let n = (n_float as usize).max(1);
    let mut cashflows = Vec::with_capacity(n);
    for j in 1..=n {
        let t = bond.maturity_years - (n - j) as f64 * dt;
        if !t.is_finite() {
            return Err(InstrumentError::Valuation(
                "coupon time is non-finite".into(),
            ));
        }
        if t > 1e-9 {
            let cf = if j < n {
                100.0 * bond.coupon_rate * dt
            } else {
                100.0 * (1.0 + bond.coupon_rate * dt)
            };
            cashflows.push((t, cf));
        }
    }
    if cashflows.is_empty() {
        return Err(InstrumentError::Valuation(
            "coupon schedule contains no positive payment times".into(),
        ));
    }

    let mut initial_dirty_price = 0.0;
    for (time, cashflow) in &cashflows {
        let discount = curve.discount_factor(*time);
        if !discount.is_finite() || discount <= 0.0 {
            return Err(InstrumentError::Valuation(
                "curve discount factor is invalid".into(),
            ));
        }
        initial_dirty_price += *cashflow * discount;
    }
    if !initial_dirty_price.is_finite() || initial_dirty_price <= 0.0 {
        return Err(InstrumentError::Valuation(
            "initial dirty price is non-positive or non-finite".into(),
        ));
    }

    let price_at_yield = |yield_rate: f64| -> f64 {
        cashflows
            .iter()
            .map(|(time, cashflow)| *cashflow * (-yield_rate * *time).exp())
            .sum::<f64>()
    };
    let mut low = -0.10;
    let mut high = 0.80;
    let mut low_error = price_at_yield(low) - initial_dirty_price;
    let high_error = price_at_yield(high) - initial_dirty_price;
    if !low_error.is_finite() || !high_error.is_finite() {
        return Err(InstrumentError::Valuation(
            "yield bracket valuation is non-finite".into(),
        ));
    }
    if low_error * high_error > 0.0 {
        return Err(InstrumentError::Valuation(
            "initial yield is outside the bisection bracket".into(),
        ));
    }
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        let mid_error = price_at_yield(mid) - initial_dirty_price;
        if !mid_error.is_finite() {
            return Err(InstrumentError::Valuation(
                "yield bisection valuation is non-finite".into(),
            ));
        }
        if low_error.signum() == mid_error.signum() {
            low = mid;
            low_error = mid_error;
        } else {
            high = mid;
        }
    }
    let initial_ytm = 0.5 * (low + high);
    if !initial_ytm.is_finite() {
        return Err(InstrumentError::Valuation(
            "initial yield is non-finite".into(),
        ));
    }

    let mut duration_numerator = 0.0;
    let mut convexity_numerator = 0.0;
    for (time, cashflow) in &cashflows {
        let discounted_cashflow = *cashflow * (-initial_ytm * *time).exp();
        duration_numerator += *time * discounted_cashflow;
        convexity_numerator += *time * *time * discounted_cashflow;
    }
    let modified_duration = duration_numerator / initial_dirty_price;
    let convexity = convexity_numerator / initial_dirty_price;
    if !modified_duration.is_finite() || !convexity.is_finite() {
        return Err(InstrumentError::Valuation(
            "duration or convexity is non-finite".into(),
        ));
    }

    let discount_at_horizon = curve.discount_factor(horizon_years);
    if !discount_at_horizon.is_finite() || discount_at_horizon <= 0.0 {
        return Err(InstrumentError::Valuation(
            "horizon discount factor is invalid".into(),
        ));
    }
    let mut realized_cashflows_at_h = 0.0;
    let mut paid_coupon_dt = 0.0;
    let mut price_at_h_constant_ytm = 0.0;
    let mut price_at_h_static_curve = 0.0;
    for (time, cashflow) in &cashflows {
        if *time <= horizon_years + 1e-9 {
            let discount_at_payment = curve.discount_factor(*time);
            if !discount_at_payment.is_finite() || discount_at_payment <= 0.0 {
                return Err(InstrumentError::Valuation(
                    "payment discount factor is invalid".into(),
                ));
            }
            realized_cashflows_at_h += *cashflow * discount_at_payment / discount_at_horizon;
            paid_coupon_dt += dt;
        } else {
            let remaining_time = *time - horizon_years;
            let constant_discount = (-initial_ytm * remaining_time).exp();
            let static_discount = curve.discount_factor(remaining_time);
            if !constant_discount.is_finite()
                || !static_discount.is_finite()
                || static_discount <= 0.0
            {
                return Err(InstrumentError::Valuation(
                    "horizon price discount factor is invalid".into(),
                ));
            }
            price_at_h_constant_ytm += *cashflow * constant_discount;
            price_at_h_static_curve += *cashflow * static_discount;
        }
    }
    let coupon_carry_return = (realized_cashflows_at_h
        + 100.0 * bond.coupon_rate * (horizon_years - paid_coupon_dt).max(0.0))
        / initial_dirty_price;
    let total_constant_ytm_return = (realized_cashflows_at_h + price_at_h_constant_ytm
        - initial_dirty_price)
        / initial_dirty_price;
    let pull_to_par_accretion_return = total_constant_ytm_return - coupon_carry_return;
    let rolldown_capital_gain_return =
        (price_at_h_static_curve - price_at_h_constant_ytm) / initial_dirty_price;
    let dy = bond.expected_yield_change_bps * 1e-4;
    let yield_shift_duration_convexity_return = -modified_duration * dy + 0.5 * convexity * dy * dy;
    let total_expected_horizon_return = coupon_carry_return
        + pull_to_par_accretion_return
        + rolldown_capital_gain_return
        + yield_shift_duration_convexity_return;
    let static_carry_and_roll_return =
        coupon_carry_return + pull_to_par_accretion_return + rolldown_capital_gain_return;
    let breakeven_yield_widening_bps =
        10_000.0 * static_carry_and_roll_return / modified_duration.max(1e-8);
    let values = [
        initial_dirty_price,
        initial_ytm,
        modified_duration,
        convexity,
        coupon_carry_return,
        pull_to_par_accretion_return,
        rolldown_capital_gain_return,
        yield_shift_duration_convexity_return,
        total_expected_horizon_return,
        breakeven_yield_widening_bps,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "horizon return attribution is non-finite".into(),
        ));
    }
    Ok(HorizonBondReturnBreakdown {
        bond_id: bond.bond_id.clone(),
        initial_dirty_price,
        initial_ytm,
        modified_duration,
        convexity,
        coupon_carry_return,
        pull_to_par_accretion_return,
        rolldown_capital_gain_return,
        yield_shift_duration_convexity_return,
        total_expected_horizon_return,
        breakeven_yield_widening_bps,
    })
}

pub fn evaluate_bond_horizon_rolldown_and_butterfly(
    curve: &impl YieldTermStructure<f64>,
    spec: &ButterflyBarbellerSpec,
) -> Result<ButterflyTradeHorizonReport, InstrumentError> {
    if !spec.horizon_years.is_finite() || spec.horizon_years <= 0.0 || spec.horizon_years > 5.0 {
        return Err(InstrumentError::InvalidRequest(
            "horizon must be finite and in (0, 5] years".into(),
        ));
    }
    validate_horizon_bond_spec(&spec.short_wing, spec.horizon_years)?;
    validate_horizon_bond_spec(&spec.belly_bullet, spec.horizon_years)?;
    validate_horizon_bond_spec(&spec.long_wing, spec.horizon_years)?;
    if !(spec.short_wing.maturity_years < spec.belly_bullet.maturity_years
        && spec.belly_bullet.maturity_years < spec.long_wing.maturity_years)
    {
        return Err(InstrumentError::InvalidRequest(
            "bond maturities must be strictly ordered".into(),
        ));
    }

    let short_wing_report =
        evaluate_single_horizon_bond(curve, spec.horizon_years, &spec.short_wing)?;
    let belly_bullet_report =
        evaluate_single_horizon_bond(curve, spec.horizon_years, &spec.belly_bullet)?;
    let long_wing_report =
        evaluate_single_horizon_bond(curve, spec.horizon_years, &spec.long_wing)?;
    if long_wing_report.modified_duration <= short_wing_report.modified_duration + 1e-6 {
        return Err(InstrumentError::InvalidRequest(
            "long-wing duration must exceed short-wing duration".into(),
        ));
    }

    let belly_bullet_market_value_weight = -1.0;
    let long_wing_market_value_weight = (belly_bullet_report.modified_duration
        - short_wing_report.modified_duration)
        / (long_wing_report.modified_duration - short_wing_report.modified_duration);
    let short_wing_market_value_weight = 1.0 - long_wing_market_value_weight;
    let net_parallel_duration_exposure = short_wing_market_value_weight
        * short_wing_report.modified_duration
        + belly_bullet_market_value_weight * belly_bullet_report.modified_duration
        + long_wing_market_value_weight * long_wing_report.modified_duration;
    let butterfly_net_convexity_advantage = short_wing_market_value_weight
        * short_wing_report.convexity
        + belly_bullet_market_value_weight * belly_bullet_report.convexity
        + long_wing_market_value_weight * long_wing_report.convexity;
    let butterfly_expected_horizon_return = short_wing_market_value_weight
        * short_wing_report.total_expected_horizon_return
        + belly_bullet_market_value_weight * belly_bullet_report.total_expected_horizon_return
        + long_wing_market_value_weight * long_wing_report.total_expected_horizon_return;
    let values = [
        short_wing_market_value_weight,
        belly_bullet_market_value_weight,
        long_wing_market_value_weight,
        net_parallel_duration_exposure,
        butterfly_net_convexity_advantage,
        butterfly_expected_horizon_return,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "butterfly report is non-finite".into(),
        ));
    }
    Ok(ButterflyTradeHorizonReport {
        short_wing_report,
        belly_bullet_report,
        long_wing_report,
        short_wing_market_value_weight,
        belly_bullet_market_value_weight,
        long_wing_market_value_weight,
        net_parallel_duration_exposure,
        butterfly_net_convexity_advantage,
        butterfly_expected_horizon_return,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatingRateNotePeriodSpec {
    pub start_time: f64,
    pub end_time: f64,
    pub quoted_margin_bps: f64,
    pub reference_rate_leverage: f64,
    pub fixed_offset_rate: f64,
    pub cap_rate: Option<f64>,
    pub floor_rate: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FloatingRateNoteValuationSpec {
    pub face_value: f64,
    pub periods: Vec<FloatingRateNotePeriodSpec>,
    pub forward_rate_normal_volatility: f64,
    pub market_dirty_price: f64,
    pub rate_bump_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatingRateNoteRiskReport {
    pub naked_frn_dirty_price: f64,
    pub embedded_cap_value: f64,
    pub embedded_floor_value: f64,
    pub capped_floored_frn_dirty_price: f64,
    pub zero_discount_margin_bps: f64,
    pub discount_margin_duration: f64,
    pub effective_rate_duration: f64,
}

fn validate_floating_rate_note_spec(
    spec: &FloatingRateNoteValuationSpec,
) -> Result<(), InstrumentError> {
    if !spec.face_value.is_finite() || spec.face_value <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "face_value must be finite and positive".into(),
        ));
    }
    if spec.periods.is_empty() {
        return Err(InstrumentError::InvalidRequest(
            "periods must be non-empty".into(),
        ));
    }
    if !spec.forward_rate_normal_volatility.is_finite()
        || !(0.0..=0.10).contains(&spec.forward_rate_normal_volatility)
    {
        return Err(InstrumentError::InvalidRequest(
            "forward_rate_normal_volatility must be finite and in [0, 0.10]".into(),
        ));
    }
    if !spec.market_dirty_price.is_finite() || spec.market_dirty_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "market_dirty_price must be finite and positive".into(),
        ));
    }
    if !spec.rate_bump_bps.is_finite() || spec.rate_bump_bps <= 0.0 || spec.rate_bump_bps > 100.0 {
        return Err(InstrumentError::InvalidRequest(
            "rate_bump_bps must be finite and in (0, 100]".into(),
        ));
    }
    let mut previous_end = 0.0;
    for (index, period) in spec.periods.iter().enumerate() {
        if !period.start_time.is_finite()
            || !period.end_time.is_finite()
            || period.start_time < 0.0
            || period.end_time <= period.start_time
        {
            return Err(InstrumentError::InvalidRequest(
                "FRN period times must be finite, non-negative, and increasing".into(),
            ));
        }
        if (index == 0 && period.start_time != 0.0)
            || (index > 0 && (period.start_time - previous_end).abs() >= 1e-12)
        {
            return Err(InstrumentError::InvalidRequest(
                "FRN periods must be contiguous and start at zero".into(),
            ));
        }
        if !period.quoted_margin_bps.is_finite()
            || period.quoted_margin_bps.abs() > 5_000.0
            || !period.reference_rate_leverage.is_finite()
            || !(-5.0..=5.0).contains(&period.reference_rate_leverage)
            || !period.fixed_offset_rate.is_finite()
            || !(-0.20..=0.50).contains(&period.fixed_offset_rate)
        {
            return Err(InstrumentError::InvalidRequest(
                "FRN coupon parameters are outside their domains".into(),
            ));
        }
        if period.cap_rate.is_some_and(|rate| !rate.is_finite())
            || period.floor_rate.is_some_and(|rate| !rate.is_finite())
            || matches!((period.floor_rate, period.cap_rate), (Some(floor), Some(cap)) if floor > cap)
        {
            return Err(InstrumentError::InvalidRequest(
                "FRN cap/floor rates must be finite and ordered".into(),
            ));
        }
        previous_end = period.end_time;
    }
    Ok(())
}

pub fn evaluate_floating_rate_note_discount_margin_and_cap_floor_risk(
    curve: &impl YieldTermStructure<f64>,
    spec: &FloatingRateNoteValuationSpec,
) -> Result<FloatingRateNoteRiskReport, InstrumentError> {
    validate_floating_rate_note_spec(spec)?;

    let price_frn_under_shifts = |curve_rate_shift: f64,
                                  dm_spread: f64|
     -> Result<(f64, f64, f64, f64), InstrumentError> {
        if !curve_rate_shift.is_finite() || !dm_spread.is_finite() {
            return Err(InstrumentError::InvalidRequest(
                "FRN shifts must be finite".into(),
            ));
        }
        let mut naked_coupon_pv = 0.0;
        let mut cap_pv = 0.0;
        let mut floor_pv = 0.0;
        let mut final_risky_discount = None;
        for period in &spec.periods {
            let tau = period.end_time - period.start_time;
            if !tau.is_finite() || tau <= 0.0 {
                return Err(InstrumentError::Valuation(
                    "FRN accrual period is non-finite or non-positive".into(),
                ));
            }
            let shift_start = (-curve_rate_shift * period.start_time).exp();
            let shift_end = (-curve_rate_shift * period.end_time).exp();
            let base_discount_start = curve.discount_factor(period.start_time);
            let base_discount_end = curve.discount_factor(period.end_time);
            if !shift_start.is_finite()
                || !shift_end.is_finite()
                || !base_discount_start.is_finite()
                || !base_discount_end.is_finite()
                || base_discount_start <= 0.0
                || base_discount_end <= 0.0
            {
                return Err(InstrumentError::Valuation(
                    "FRN curve discount is non-finite or non-positive".into(),
                ));
            }
            let shifted_start = base_discount_start * shift_start;
            let shifted_end = base_discount_end * shift_end;
            let dm_discount = (-dm_spread * period.end_time).exp();
            let risky_discount = shifted_end * dm_discount;
            if !shifted_start.is_finite()
                || !shifted_end.is_finite()
                || !dm_discount.is_finite()
                || !risky_discount.is_finite()
                || risky_discount <= 0.0
            {
                return Err(InstrumentError::Valuation(
                    "FRN shifted discount is non-finite or non-positive".into(),
                ));
            }
            let forward_reference_rate = (shifted_start / shifted_end - 1.0) / tau;
            let c_raw = period.fixed_offset_rate
                + period.reference_rate_leverage * forward_reference_rate
                + period.quoted_margin_bps * 1e-4;
            let sigma_c = period.reference_rate_leverage.abs()
                * spec.forward_rate_normal_volatility
                * period.start_time.sqrt();
            if !forward_reference_rate.is_finite() || !c_raw.is_finite() || !sigma_c.is_finite() {
                return Err(InstrumentError::Valuation(
                    "FRN coupon rate is non-finite".into(),
                ));
            }
            let caplet_rate = if let Some(cap_rate) = period.cap_rate {
                if sigma_c <= 1e-12 {
                    (c_raw - cap_rate).max(0.0)
                } else {
                    let d = (c_raw - cap_rate) / sigma_c;
                    (c_raw - cap_rate) * ql_math::norm_cdf(d)
                        + sigma_c * (-(0.5 * d * d)).exp() / (2.0 * std::f64::consts::PI).sqrt()
                }
            } else {
                0.0
            };
            let floorlet_rate = if let Some(floor_rate) = period.floor_rate {
                if sigma_c <= 1e-12 {
                    (floor_rate - c_raw).max(0.0)
                } else {
                    let d = (floor_rate - c_raw) / sigma_c;
                    (floor_rate - c_raw) * ql_math::norm_cdf(d)
                        + sigma_c * (-(0.5 * d * d)).exp() / (2.0 * std::f64::consts::PI).sqrt()
                }
            } else {
                0.0
            };
            if !caplet_rate.is_finite() || !floorlet_rate.is_finite() {
                return Err(InstrumentError::Valuation(
                    "FRN caplet/floorlet value is non-finite".into(),
                ));
            }
            naked_coupon_pv += spec.face_value * tau * c_raw * risky_discount;
            cap_pv += spec.face_value * tau * caplet_rate * risky_discount;
            floor_pv += spec.face_value * tau * floorlet_rate * risky_discount;
            final_risky_discount = Some(risky_discount);
        }
        let final_discount = final_risky_discount.ok_or_else(|| {
            InstrumentError::Valuation("FRN maturity discount is unavailable".into())
        })?;
        let naked_frn_dirty_price = naked_coupon_pv + spec.face_value * final_discount;
        let capped_floored_frn_dirty_price = naked_frn_dirty_price + floor_pv - cap_pv;
        if !naked_frn_dirty_price.is_finite()
            || naked_frn_dirty_price <= 0.0
            || !cap_pv.is_finite()
            || cap_pv < 0.0
            || !floor_pv.is_finite()
            || floor_pv < 0.0
            || !capped_floored_frn_dirty_price.is_finite()
            || capped_floored_frn_dirty_price <= 0.0
        {
            return Err(InstrumentError::Valuation(
                "FRN valuation is non-finite or non-positive".into(),
            ));
        }
        Ok((
            naked_frn_dirty_price,
            cap_pv,
            floor_pv,
            capped_floored_frn_dirty_price,
        ))
    };

    let (naked_frn_dirty_price, embedded_cap_value, embedded_floor_value, base_price) =
        price_frn_under_shifts(0.0, 0.0)?;
    let lower_dm = -0.20;
    let upper_dm = 0.50;
    let lower_price = price_frn_under_shifts(0.0, lower_dm)?.3;
    let upper_price = price_frn_under_shifts(0.0, upper_dm)?.3;
    let lower_bound = lower_price.min(upper_price);
    let upper_bound = lower_price.max(upper_price);
    if spec.market_dirty_price < lower_bound || spec.market_dirty_price > upper_bound {
        return Err(InstrumentError::CalibrationBracket);
    }
    let decreasing = lower_price >= upper_price;
    let mut low = lower_dm;
    let mut high = upper_dm;
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        let mid_price = price_frn_under_shifts(0.0, mid)?.3;
        if decreasing {
            if mid_price > spec.market_dirty_price {
                low = mid;
            } else {
                high = mid;
            }
        } else if mid_price < spec.market_dirty_price {
            low = mid;
        } else {
            high = mid;
        }
    }
    let dm_spread = 0.5 * (low + high);
    let zero_discount_margin_bps = dm_spread * 10_000.0;
    let bump = spec.rate_bump_bps * 1e-4;
    let dm_minus = price_frn_under_shifts(0.0, -bump)?.3;
    let dm_plus = price_frn_under_shifts(0.0, bump)?.3;
    let discount_margin_duration = (dm_minus - dm_plus) / (2.0 * base_price * bump);
    let rate_minus = price_frn_under_shifts(-bump, 0.0)?.3;
    let rate_plus = price_frn_under_shifts(bump, 0.0)?.3;
    let effective_rate_duration = (rate_minus - rate_plus) / (2.0 * base_price * bump);
    let values = [
        naked_frn_dirty_price,
        embedded_cap_value,
        embedded_floor_value,
        base_price,
        zero_discount_margin_bps,
        discount_margin_duration,
        effective_rate_duration,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "FRN risk report is non-finite".into(),
        ));
    }
    Ok(FloatingRateNoteRiskReport {
        naked_frn_dirty_price,
        embedded_cap_value,
        embedded_floor_value,
        capped_floored_frn_dirty_price: base_price,
        zero_discount_margin_bps,
        discount_margin_duration,
        effective_rate_duration,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InflationLinkedBondPeriodSpec {
    pub payment_time: f64,
    pub accrual_fraction: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InflationLinkedBondValuationSpec {
    pub face_value: f64,
    pub real_coupon_rate: f64,
    pub base_cpi_at_issue: f64,
    pub reference_cpi_at_settlement: f64,
    pub accrued_real_interest_unadjusted: f64,
    pub market_real_clean_price: f64,
    pub comparable_nominal_ytm: f64,
    pub cpi_index_volatility: f64,
    pub nominal_discount_rate: f64,
    pub periods: Vec<InflationLinkedBondPeriodSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InflationLinkedBondReport {
    pub index_ratio: f64,
    pub real_dirty_price: f64,
    pub inflation_adjusted_dirty_settlement_proceeds: f64,
    pub real_yield_to_maturity: f64,
    pub real_modified_duration: f64,
    pub linear_breakeven_inflation_rate: f64,
    pub fisher_breakeven_inflation_rate: f64,
    pub forward_maturity_index_ratio: f64,
    pub embedded_deflation_floor_value: f64,
    pub deflation_floor_adjusted_nominal_proceeds: f64,
}

pub fn evaluate_inflation_linked_bond_and_deflation_floor(
    spec: &InflationLinkedBondValuationSpec,
) -> Result<InflationLinkedBondReport, InstrumentError> {
    let scalar_inputs = [
        spec.face_value,
        spec.real_coupon_rate,
        spec.base_cpi_at_issue,
        spec.reference_cpi_at_settlement,
        spec.accrued_real_interest_unadjusted,
        spec.market_real_clean_price,
        spec.comparable_nominal_ytm,
        spec.cpi_index_volatility,
        spec.nominal_discount_rate,
    ];
    if scalar_inputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "inflation-linked bond inputs must be finite".into(),
        ));
    }
    if spec.face_value <= 0.0
        || !(0.0..=0.25).contains(&spec.real_coupon_rate)
        || spec.base_cpi_at_issue <= 0.0
        || spec.reference_cpi_at_settlement <= 0.0
        || spec.accrued_real_interest_unadjusted < 0.0
        || spec.accrued_real_interest_unadjusted >= spec.face_value * 0.25
        || spec.market_real_clean_price <= 0.0
        || !(-0.05..=0.30).contains(&spec.comparable_nominal_ytm)
        || !(0.0..=0.25).contains(&spec.cpi_index_volatility)
        || !(-0.05..=0.30).contains(&spec.nominal_discount_rate)
        || spec.periods.is_empty()
    {
        return Err(InstrumentError::InvalidRequest(
            "inflation-linked bond inputs are outside their domains".into(),
        ));
    }
    let mut previous_payment_time = 0.0;
    for period in &spec.periods {
        if !period.payment_time.is_finite()
            || !period.accrual_fraction.is_finite()
            || period.payment_time <= 0.0
            || period.payment_time <= previous_payment_time
            || !(0.0 < period.accrual_fraction && period.accrual_fraction <= 1.5)
        {
            return Err(InstrumentError::InvalidRequest(
                "inflation-linked bond periods must be finite, positive, and increasing".into(),
            ));
        }
        previous_payment_time = period.payment_time;
    }

    let index_ratio = spec.reference_cpi_at_settlement / spec.base_cpi_at_issue;
    let real_dirty_price = spec.market_real_clean_price + spec.accrued_real_interest_unadjusted;
    let inflation_adjusted_dirty_settlement_proceeds = real_dirty_price * index_ratio;
    let maturity_time = spec
        .periods
        .last()
        .expect("period count validated above")
        .payment_time;
    let real_pv = |yield_rate: f64| {
        spec.periods
            .iter()
            .map(|period| {
                spec.face_value
                    * spec.real_coupon_rate
                    * period.accrual_fraction
                    * (-yield_rate * period.payment_time).exp()
            })
            .sum::<f64>()
            + spec.face_value * (-yield_rate * maturity_time).exp()
    };
    let pv_low = real_pv(-0.15);
    let pv_high = real_pv(0.35);
    if !pv_low.is_finite() || !pv_high.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "inflation-linked bond calibration bracket is non-finite".into(),
        ));
    }
    if real_dirty_price > pv_low || real_dirty_price < pv_high {
        return Err(InstrumentError::CalibrationBracket);
    }
    let mut low = -0.15;
    let mut high = 0.35;
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        let mid_pv = real_pv(mid);
        if !mid_pv.is_finite() {
            return Err(InstrumentError::InvalidRequest(
                "inflation-linked bond calibration produced a non-finite PV".into(),
            ));
        }
        if mid_pv > real_dirty_price {
            low = mid;
        } else {
            high = mid;
        }
    }
    let real_yield_to_maturity = 0.5 * (low + high);
    let real_modified_duration = (1.0 / real_dirty_price)
        * (spec
            .periods
            .iter()
            .map(|period| {
                period.payment_time
                    * spec.face_value
                    * spec.real_coupon_rate
                    * period.accrual_fraction
                    * (-real_yield_to_maturity * period.payment_time).exp()
            })
            .sum::<f64>()
            + maturity_time * spec.face_value * (-real_yield_to_maturity * maturity_time).exp());
    let linear_breakeven_inflation_rate = spec.comparable_nominal_ytm - real_yield_to_maturity;
    let fisher_breakeven_inflation_rate =
        (1.0 + spec.comparable_nominal_ytm) / (1.0 + real_yield_to_maturity) - 1.0;
    let forward_maturity_index_ratio =
        index_ratio * (linear_breakeven_inflation_rate * maturity_time).exp();
    let df_nom = (-spec.nominal_discount_rate * maturity_time).exp();
    let embedded_deflation_floor_value = if spec.cpi_index_volatility <= 1e-12 {
        spec.face_value * df_nom * (1.0 - forward_maturity_index_ratio).max(0.0)
    } else {
        let vol_sqrt_t = spec.cpi_index_volatility * maturity_time.sqrt();
        let d1 = (forward_maturity_index_ratio.ln() + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        spec.face_value
            * df_nom
            * (ql_math::norm_cdf(-d2) - forward_maturity_index_ratio * ql_math::norm_cdf(-d1))
                .max(0.0)
    };
    let deflation_floor_adjusted_nominal_proceeds =
        inflation_adjusted_dirty_settlement_proceeds + embedded_deflation_floor_value;
    let report = InflationLinkedBondReport {
        index_ratio,
        real_dirty_price,
        inflation_adjusted_dirty_settlement_proceeds,
        real_yield_to_maturity,
        real_modified_duration,
        linear_breakeven_inflation_rate,
        fisher_breakeven_inflation_rate,
        forward_maturity_index_ratio,
        embedded_deflation_floor_value,
        deflation_floor_adjusted_nominal_proceeds,
    };
    if [
        report.index_ratio,
        report.real_dirty_price,
        report.inflation_adjusted_dirty_settlement_proceeds,
        report.real_yield_to_maturity,
        report.real_modified_duration,
        report.linear_breakeven_inflation_rate,
        report.fisher_breakeven_inflation_rate,
        report.forward_maturity_index_ratio,
        report.embedded_deflation_floor_value,
        report.deflation_floor_adjusted_nominal_proceeds,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "inflation-linked bond result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondRepoCarrySpec {
    pub face_value: f64,
    pub initial_clean_price: f64,
    pub initial_accrued_interest: f64,
    pub terminal_accrued_interest: f64,
    pub interim_coupon_paid: f64,
    pub repo_term_days: usize,
    pub repo_haircut_fraction: f64,
    pub specific_repo_rate_act360: f64,
    pub general_collateral_repo_rate_act360: f64,
    pub expected_terminal_clean_price: f64,
    pub modified_duration: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondRepoCarryReport {
    pub initial_dirty_price: f64,
    pub repo_loan_principal: f64,
    pub haircut_equity_capital: f64,
    pub repo_interest_cost: f64,
    pub gc_benchmark_interest_cost: f64,
    pub repo_specialness_spread_bps: f64,
    pub specialness_financing_saving: f64,
    pub accrued_and_coupon_income: f64,
    pub net_financing_carry: f64,
    pub breakeven_terminal_clean_price: f64,
    pub breakeven_yield_widening_bps: f64,
    pub expected_leveraged_holding_period_return: f64,
    pub expected_leveraged_annualized_roe: f64,
}

pub fn evaluate_bond_repo_carry_and_specialness(
    spec: &BondRepoCarrySpec,
) -> Result<BondRepoCarryReport, InstrumentError> {
    let numeric_inputs = [
        spec.face_value,
        spec.initial_clean_price,
        spec.initial_accrued_interest,
        spec.terminal_accrued_interest,
        spec.interim_coupon_paid,
        spec.repo_haircut_fraction,
        spec.specific_repo_rate_act360,
        spec.general_collateral_repo_rate_act360,
        spec.expected_terminal_clean_price,
        spec.modified_duration,
    ];
    if numeric_inputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "bond repo carry inputs must be finite".into(),
        ));
    }
    if spec.face_value <= 0.0
        || spec.initial_clean_price <= 0.0
        || spec.expected_terminal_clean_price <= 0.0
        || !(0.0..(spec.face_value * 0.25)).contains(&spec.initial_accrued_interest)
        || !(0.0..(spec.face_value * 0.25)).contains(&spec.terminal_accrued_interest)
        || !(0.0..(spec.face_value * 0.25)).contains(&spec.interim_coupon_paid)
        || !(1..=365).contains(&spec.repo_term_days)
        || !(0.0 < spec.repo_haircut_fraction && spec.repo_haircut_fraction <= 0.50)
        || !(-0.05..=0.25).contains(&spec.specific_repo_rate_act360)
        || !(-0.05..=0.25).contains(&spec.general_collateral_repo_rate_act360)
        || spec.general_collateral_repo_rate_act360 < spec.specific_repo_rate_act360
        || !(0.0 < spec.modified_duration && spec.modified_duration <= 30.0)
    {
        return Err(InstrumentError::InvalidRequest(
            "bond repo carry inputs are outside their domains".into(),
        ));
    }

    let initial_dirty_price = spec.initial_clean_price + spec.initial_accrued_interest;
    let repo_loan_principal = initial_dirty_price * (1.0 - spec.repo_haircut_fraction);
    let haircut_equity_capital = initial_dirty_price * spec.repo_haircut_fraction;
    let repo_year_fraction_act360 = spec.repo_term_days as f64 / 360.0;
    let repo_interest_cost =
        repo_loan_principal * spec.specific_repo_rate_act360 * repo_year_fraction_act360;
    let gc_benchmark_interest_cost =
        repo_loan_principal * spec.general_collateral_repo_rate_act360 * repo_year_fraction_act360;
    let repo_specialness_spread_bps =
        10_000.0 * (spec.general_collateral_repo_rate_act360 - spec.specific_repo_rate_act360);
    let specialness_financing_saving = gc_benchmark_interest_cost - repo_interest_cost;
    let accrued_and_coupon_income =
        spec.terminal_accrued_interest + spec.interim_coupon_paid - spec.initial_accrued_interest;
    let net_financing_carry = accrued_and_coupon_income - repo_interest_cost;
    let breakeven_terminal_clean_price = spec.initial_clean_price - net_financing_carry;
    let breakeven_yield_widening_bps =
        10_000.0 * net_financing_carry / (initial_dirty_price * spec.modified_duration);
    let total_expected_pnl =
        (spec.expected_terminal_clean_price - spec.initial_clean_price) + net_financing_carry;
    let expected_leveraged_holding_period_return = total_expected_pnl / haircut_equity_capital;
    let expected_leveraged_annualized_roe =
        expected_leveraged_holding_period_return * (365.0 / spec.repo_term_days as f64);
    let report = BondRepoCarryReport {
        initial_dirty_price,
        repo_loan_principal,
        haircut_equity_capital,
        repo_interest_cost,
        gc_benchmark_interest_cost,
        repo_specialness_spread_bps,
        specialness_financing_saving,
        accrued_and_coupon_income,
        net_financing_carry,
        breakeven_terminal_clean_price,
        breakeven_yield_widening_bps,
        expected_leveraged_holding_period_return,
        expected_leveraged_annualized_roe,
    };
    if [
        report.initial_dirty_price,
        report.repo_loan_principal,
        report.haircut_equity_capital,
        report.repo_interest_cost,
        report.gc_benchmark_interest_cost,
        report.repo_specialness_spread_bps,
        report.specialness_financing_saving,
        report.accrued_and_coupon_income,
        report.net_financing_carry,
        report.breakeven_terminal_clean_price,
        report.breakeven_yield_widening_bps,
        report.expected_leveraged_holding_period_return,
        report.expected_leveraged_annualized_roe,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "bond repo carry result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeliverableBondBasketCandidateSpec {
    pub bond_id: u32,
    pub clean_spot_price_100: f64,
    pub accrued_interest_spot_100: f64,
    pub accrued_interest_at_delivery_100: f64,
    pub interim_coupon_before_delivery_100: f64,
    pub interim_coupon_time_years: f64,
    pub remaining_maturity_at_delivery_years: f64,
    pub annual_coupon_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub spot_modified_duration: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BondFuturesCtdBasketSpec {
    pub futures_quoted_price_100: f64,
    pub futures_notional_coupon_rate: f64,
    pub delivery_horizon_years: f64,
    pub financing_repo_rate: f64,
    pub candidates: Vec<DeliverableBondBasketCandidateSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeliverableBondCtdDiagnostic {
    pub bond_id: u32,
    pub conversion_factor: f64,
    pub futures_invoice_price_100: f64,
    pub gross_basis_100: f64,
    pub carry_100: f64,
    pub net_basis_100: f64,
    pub implied_repo_rate: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BondFuturesCtdBasketReport {
    pub candidate_diagnostics: Vec<DeliverableBondCtdDiagnostic>,
    pub ctd_bond_id: u32,
    pub ctd_conversion_factor: f64,
    pub ctd_implied_repo_rate: f64,
    pub ctd_net_basis_100: f64,
    pub futures_ctd_implied_modified_duration: f64,
    pub futures_dv01_per_100: f64,
}

pub fn evaluate_bond_futures_ctd_and_basis(
    spec: &BondFuturesCtdBasketSpec,
) -> Result<BondFuturesCtdBasketReport, InstrumentError> {
    let top_level_inputs = [
        spec.futures_quoted_price_100,
        spec.futures_notional_coupon_rate,
        spec.delivery_horizon_years,
        spec.financing_repo_rate,
    ];
    if top_level_inputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "bond futures inputs must be finite".into(),
        ));
    }
    if spec.futures_quoted_price_100 <= 0.0
        || !(0.0 < spec.futures_notional_coupon_rate && spec.futures_notional_coupon_rate <= 0.15)
        || !(0.0 < spec.delivery_horizon_years && spec.delivery_horizon_years <= 1.0)
        || !(-0.05..=0.20).contains(&spec.financing_repo_rate)
        || spec.candidates.is_empty()
    {
        return Err(InstrumentError::InvalidRequest(
            "bond futures inputs are outside their domains".into(),
        ));
    }
    for candidate in &spec.candidates {
        let candidate_inputs = [
            candidate.clean_spot_price_100,
            candidate.accrued_interest_spot_100,
            candidate.accrued_interest_at_delivery_100,
            candidate.interim_coupon_before_delivery_100,
            candidate.interim_coupon_time_years,
            candidate.remaining_maturity_at_delivery_years,
            candidate.annual_coupon_rate,
            candidate.spot_modified_duration,
        ];
        if candidate_inputs.iter().any(|value| !value.is_finite())
            || candidate.clean_spot_price_100 <= 0.0
            || !(0.0..25.0).contains(&candidate.accrued_interest_spot_100)
            || !(0.0..25.0).contains(&candidate.accrued_interest_at_delivery_100)
            || !(0.0..25.0).contains(&candidate.interim_coupon_before_delivery_100)
            || !(0.0..=spec.delivery_horizon_years).contains(&candidate.interim_coupon_time_years)
            || !(0.0 < candidate.remaining_maturity_at_delivery_years
                && candidate.remaining_maturity_at_delivery_years <= 50.0)
            || !(0.0..=0.20).contains(&candidate.annual_coupon_rate)
            || !matches!(candidate.coupon_frequency_per_year, 1 | 2 | 4)
            || !(0.0 < candidate.spot_modified_duration && candidate.spot_modified_duration <= 40.0)
        {
            return Err(InstrumentError::InvalidRequest(
                "bond futures candidate is outside its domain".into(),
            ));
        }
    }

    let mut candidate_diagnostics = Vec::with_capacity(spec.candidates.len());
    for candidate in &spec.candidates {
        let frequency = candidate.coupon_frequency_per_year as f64;
        let n_periods =
            (candidate.remaining_maturity_at_delivery_years * frequency).ceil() as usize;
        if n_periods < 1 {
            return Err(InstrumentError::InvalidRequest(
                "bond futures candidate maturity must contain a coupon period".into(),
            ));
        }
        let discount_base = 1.0 + spec.futures_notional_coupon_rate / frequency;
        let mut dirty_pv_at_delivery_100 = 0.0;
        for k in 1..=n_periods {
            let t_k =
                candidate.remaining_maturity_at_delivery_years - (n_periods - k) as f64 / frequency;
            if t_k > 0.0 {
                dirty_pv_at_delivery_100 += (100.0 * candidate.annual_coupon_rate / frequency)
                    * discount_base.powf(-frequency * t_k);
            }
        }
        dirty_pv_at_delivery_100 +=
            100.0 * discount_base.powf(-frequency * candidate.remaining_maturity_at_delivery_years);
        let conversion_factor =
            (dirty_pv_at_delivery_100 - candidate.accrued_interest_at_delivery_100) / 100.0;
        if !conversion_factor.is_finite() || conversion_factor <= 0.0 {
            return Err(InstrumentError::InvalidRequest(
                "bond futures conversion factor must be finite and positive".into(),
            ));
        }
        let futures_invoice_price_100 = spec.futures_quoted_price_100 * conversion_factor
            + candidate.accrued_interest_at_delivery_100;
        let dirty_spot_price_100 =
            candidate.clean_spot_price_100 + candidate.accrued_interest_spot_100;
        let interim_coupon_fv_100 = candidate.interim_coupon_before_delivery_100
            * (1.0
                + spec.financing_repo_rate
                    * (spec.delivery_horizon_years - candidate.interim_coupon_time_years).max(0.0));
        let gross_basis_100 =
            candidate.clean_spot_price_100 - spec.futures_quoted_price_100 * conversion_factor;
        let coupon_income_100 = candidate.accrued_interest_at_delivery_100 + interim_coupon_fv_100
            - candidate.accrued_interest_spot_100;
        let financing_cost_100 =
            dirty_spot_price_100 * spec.financing_repo_rate * spec.delivery_horizon_years;
        let carry_100 = coupon_income_100 - financing_cost_100;
        let net_basis_100 = gross_basis_100 - carry_100;
        let implied_repo_rate = (futures_invoice_price_100 + interim_coupon_fv_100
            - dirty_spot_price_100)
            / (dirty_spot_price_100 * spec.delivery_horizon_years);
        let diagnostic = DeliverableBondCtdDiagnostic {
            bond_id: candidate.bond_id,
            conversion_factor,
            futures_invoice_price_100,
            gross_basis_100,
            carry_100,
            net_basis_100,
            implied_repo_rate,
        };
        if [
            diagnostic.conversion_factor,
            diagnostic.futures_invoice_price_100,
            diagnostic.gross_basis_100,
            diagnostic.carry_100,
            diagnostic.net_basis_100,
            diagnostic.implied_repo_rate,
        ]
        .iter()
        .any(|value| !value.is_finite())
        {
            return Err(InstrumentError::InvalidRequest(
                "bond futures candidate result is non-finite".into(),
            ));
        }
        candidate_diagnostics.push(diagnostic);
    }

    let mut ctd_index = 0usize;
    for index in 1..candidate_diagnostics.len() {
        let current = candidate_diagnostics[index];
        let best = candidate_diagnostics[ctd_index];
        if current.implied_repo_rate > best.implied_repo_rate
            || (current.implied_repo_rate == best.implied_repo_rate
                && current.net_basis_100 < best.net_basis_100)
        {
            ctd_index = index;
        }
    }
    let ctd_spec = spec.candidates[ctd_index];
    let ctd_diag = candidate_diagnostics[ctd_index];
    let futures_ctd_implied_modified_duration =
        ctd_spec.spot_modified_duration / ctd_diag.conversion_factor;
    let futures_dv01_per_100 =
        spec.futures_quoted_price_100 * 1e-4 * futures_ctd_implied_modified_duration;
    let report = BondFuturesCtdBasketReport {
        candidate_diagnostics,
        ctd_bond_id: ctd_diag.bond_id,
        ctd_conversion_factor: ctd_diag.conversion_factor,
        ctd_implied_repo_rate: ctd_diag.implied_repo_rate,
        ctd_net_basis_100: ctd_diag.net_basis_100,
        futures_ctd_implied_modified_duration,
        futures_dv01_per_100,
    };
    if [
        report.ctd_conversion_factor,
        report.ctd_implied_repo_rate,
        report.ctd_net_basis_100,
        report.futures_ctd_implied_modified_duration,
        report.futures_dv01_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.candidate_diagnostics.iter().any(|diagnostic| {
            [
                diagnostic.conversion_factor,
                diagnostic.futures_invoice_price_100,
                diagnostic.gross_basis_100,
                diagnostic.carry_100,
                diagnostic.net_basis_100,
                diagnostic.implied_repo_rate,
            ]
            .iter()
            .any(|value| !value.is_finite())
        })
    {
        return Err(InstrumentError::InvalidRequest(
            "bond futures result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondRatingStateTransitionRow {
    pub transition_probability: f64,
    pub horizon_credit_spread_bps: f64,
    pub is_fallen_angel_sub_ig: bool,
    pub is_default_state: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BondRatingMigrationHorizonSpec {
    pub current_dirty_price_100: f64,
    pub horizon_years: f64,
    pub annual_coupon_per_100: f64,
    pub horizon_risk_free_clean_benchmark_price_100: f64,
    pub horizon_modified_spread_duration: f64,
    pub horizon_spread_convexity: f64,
    pub current_credit_spread_bps: f64,
    pub fallen_angel_forced_selling_extra_spread_bps: f64,
    pub default_recovery_price_100: f64,
    pub transition_rows: Vec<BondRatingStateTransitionRow>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BondRatingMigrationHorizonReport {
    pub state_horizon_total_values_100: Vec<f64>,
    pub expected_horizon_total_value_100: f64,
    pub expected_horizon_return_ratio: f64,
    pub fallen_angel_downgrade_probability: f64,
    pub default_probability: f64,
    pub fallen_angel_forced_selling_expected_drag_100: f64,
    pub worst_non_default_horizon_value_100: f64,
    pub horizon_credit_var_95_loss_100: f64,
}

pub fn evaluate_bond_rating_migration_and_fallen_angel_horizon_return(
    spec: &BondRatingMigrationHorizonSpec,
) -> Result<BondRatingMigrationHorizonReport, InstrumentError> {
    if !spec.current_dirty_price_100.is_finite()
        || spec.current_dirty_price_100 <= 0.0
        || !spec.horizon_years.is_finite()
        || !(spec.horizon_years > 0.0 && spec.horizon_years <= 10.0)
        || !spec.annual_coupon_per_100.is_finite()
        || !(0.0..=25.0).contains(&spec.annual_coupon_per_100)
        || !spec.horizon_risk_free_clean_benchmark_price_100.is_finite()
        || spec.horizon_risk_free_clean_benchmark_price_100 <= 0.0
        || !spec.horizon_modified_spread_duration.is_finite()
        || !(spec.horizon_modified_spread_duration > 0.0
            && spec.horizon_modified_spread_duration <= 50.0)
        || !spec.horizon_spread_convexity.is_finite()
        || !(0.0..=2500.0).contains(&spec.horizon_spread_convexity)
        || !spec.current_credit_spread_bps.is_finite()
        || !(0.0..=5000.0).contains(&spec.current_credit_spread_bps)
        || !spec
            .fallen_angel_forced_selling_extra_spread_bps
            .is_finite()
        || !(0.0..=2000.0).contains(&spec.fallen_angel_forced_selling_extra_spread_bps)
        || !spec.default_recovery_price_100.is_finite()
        || !(0.0..=100.0).contains(&spec.default_recovery_price_100)
        || spec.transition_rows.is_empty()
        || spec.transition_rows.iter().any(|row| {
            !row.transition_probability.is_finite()
                || !(0.0..=1.0).contains(&row.transition_probability)
                || !row.horizon_credit_spread_bps.is_finite()
                || !(0.0..=10_000.0).contains(&row.horizon_credit_spread_bps)
        })
    {
        return Err(InstrumentError::InvalidRequest(
            "bond rating migration inputs are outside their domains".into(),
        ));
    }
    let probability_sum = spec
        .transition_rows
        .iter()
        .map(|row| row.transition_probability)
        .sum::<f64>();
    if !probability_sum.is_finite() || (probability_sum - 1.0).abs() > 1e-9 {
        return Err(InstrumentError::InvalidRequest(
            "bond rating transition probabilities must sum to one".into(),
        ));
    }

    let coupon_carry_100 = spec.annual_coupon_per_100 * spec.horizon_years;
    let mut state_horizon_total_values_100 = Vec::with_capacity(spec.transition_rows.len());
    let mut state_horizon_total_values_no_cliff_100 =
        Vec::with_capacity(spec.transition_rows.len());
    let mut expected_horizon_total_value_100 = 0.0;
    let mut fallen_angel_downgrade_probability = 0.0;
    let mut default_probability = 0.0;
    let mut worst_non_default_horizon_value_100 = f64::INFINITY;

    for row in &spec.transition_rows {
        let (state_val, state_val_no_cliff) = if row.is_default_state {
            default_probability += row.transition_probability;
            (
                spec.default_recovery_price_100,
                spec.default_recovery_price_100,
            )
        } else {
            if row.is_fallen_angel_sub_ig {
                fallen_angel_downgrade_probability += row.transition_probability;
            }
            let effective_spread_bps = row.horizon_credit_spread_bps
                + if row.is_fallen_angel_sub_ig {
                    spec.fallen_angel_forced_selling_extra_spread_bps
                } else {
                    0.0
                };
            let delta_s = (effective_spread_bps - spec.current_credit_spread_bps) * 1e-4;
            let delta_s_no_cliff =
                (row.horizon_credit_spread_bps - spec.current_credit_spread_bps) * 1e-4;
            let price_with_cliff = (spec.horizon_risk_free_clean_benchmark_price_100
                * (1.0 - spec.horizon_modified_spread_duration * delta_s
                    + 0.5 * spec.horizon_spread_convexity * delta_s * delta_s))
                .max(0.0);
            let price_no_cliff = (spec.horizon_risk_free_clean_benchmark_price_100
                * (1.0 - spec.horizon_modified_spread_duration * delta_s_no_cliff
                    + 0.5 * spec.horizon_spread_convexity * delta_s_no_cliff * delta_s_no_cliff))
                .max(0.0);
            let value_with_cliff = price_with_cliff + coupon_carry_100;
            let value_no_cliff = price_no_cliff + coupon_carry_100;
            worst_non_default_horizon_value_100 =
                worst_non_default_horizon_value_100.min(value_with_cliff);
            (value_with_cliff, value_no_cliff)
        };
        state_horizon_total_values_100.push(state_val);
        state_horizon_total_values_no_cliff_100.push(state_val_no_cliff);
        expected_horizon_total_value_100 += row.transition_probability * state_val;
    }
    if !worst_non_default_horizon_value_100.is_finite() {
        worst_non_default_horizon_value_100 = spec.default_recovery_price_100;
    }
    let expected_horizon_return_ratio =
        expected_horizon_total_value_100 / spec.current_dirty_price_100 - 1.0;
    let fallen_angel_forced_selling_expected_drag_100 = spec
        .transition_rows
        .iter()
        .zip(state_horizon_total_values_no_cliff_100.iter())
        .zip(state_horizon_total_values_100.iter())
        .map(|((row, no_cliff), with_cliff)| row.transition_probability * (no_cliff - with_cliff))
        .sum::<f64>();

    let mut sorted_state_values = spec
        .transition_rows
        .iter()
        .zip(state_horizon_total_values_100.iter())
        .map(|(row, value)| (*value, row.transition_probability))
        .collect::<Vec<_>>();
    sorted_state_values.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut cumulative_probability = 0.0;
    let mut q05_value = sorted_state_values
        .last()
        .map(|(value, _)| *value)
        .unwrap_or(spec.default_recovery_price_100);
    for (value, probability) in &sorted_state_values {
        cumulative_probability += *probability;
        if cumulative_probability >= 0.05 - 1e-12 {
            q05_value = *value;
            break;
        }
    }
    let horizon_credit_var_95_loss_100 = (expected_horizon_total_value_100 - q05_value).max(0.0);
    let report = BondRatingMigrationHorizonReport {
        state_horizon_total_values_100,
        expected_horizon_total_value_100,
        expected_horizon_return_ratio,
        fallen_angel_downgrade_probability,
        default_probability,
        fallen_angel_forced_selling_expected_drag_100,
        worst_non_default_horizon_value_100,
        horizon_credit_var_95_loss_100,
    };
    if report
        .state_horizon_total_values_100
        .iter()
        .chain(
            [
                report.expected_horizon_total_value_100,
                report.expected_horizon_return_ratio,
                report.fallen_angel_downgrade_probability,
                report.default_probability,
                report.fallen_angel_forced_selling_expected_drag_100,
                report.worst_non_default_horizon_value_100,
                report.horizon_credit_var_95_loss_100,
            ]
            .iter(),
        )
        .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "bond rating migration result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondMakeWholeCallScheduleRow {
    pub payment_time_years: f64,
    pub coupon_per_100: f64,
    pub principal_redemption_per_100: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BondMakeWholeCallSpec {
    pub schedule: Vec<BondMakeWholeCallScheduleRow>,
    pub make_whole_spread_over_benchmark_bps: f64,
    pub make_whole_par_floor_clean_price_100: f64,
    pub optional_fixed_call_clean_price_100: Option<f64>,
    pub issuer_current_credit_spread_bps: f64,
    pub refinancing_issuance_fee_per_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondMakeWholeCallReport {
    pub make_whole_discounted_cashflow_pv_100: f64,
    pub make_whole_redemption_clean_price_100: f64,
    pub is_make_whole_par_floor_binding: bool,
    pub issuer_fair_non_callable_clean_price_100: f64,
    pub effective_call_execution_price_100: f64,
    pub make_whole_refinancing_net_present_value_100: f64,
    pub effective_call_refinancing_net_present_value_100: f64,
    pub is_make_whole_economically_in_the_money_for_issuer: bool,
    pub breakeven_issuer_credit_spread_for_make_whole_bps: f64,
}

pub fn evaluate_bond_make_whole_call_and_refinancing_breakeven(
    curve: &impl YieldTermStructure<f64>,
    spec: &BondMakeWholeCallSpec,
) -> Result<BondMakeWholeCallReport, InstrumentError> {
    if spec.schedule.is_empty()
        || spec.schedule.iter().any(|row| {
            !row.payment_time_years.is_finite()
                || row.payment_time_years <= 0.0
                || row.payment_time_years > 50.0
                || !row.coupon_per_100.is_finite()
                || !(0.0..=25.0).contains(&row.coupon_per_100)
                || !row.principal_redemption_per_100.is_finite()
                || !(0.0..=150.0).contains(&row.principal_redemption_per_100)
        })
        || spec
            .schedule
            .windows(2)
            .any(|window| window[1].payment_time_years <= window[0].payment_time_years)
    {
        return Err(InstrumentError::InvalidRequest(
            "make-whole call schedule is invalid".into(),
        ));
    }
    let total_principal_redemption_per_100 = spec
        .schedule
        .iter()
        .map(|row| row.principal_redemption_per_100)
        .sum::<f64>();
    if !total_principal_redemption_per_100.is_finite()
        || total_principal_redemption_per_100 <= 0.0
        || !spec.make_whole_spread_over_benchmark_bps.is_finite()
        || !(0.0..=500.0).contains(&spec.make_whole_spread_over_benchmark_bps)
        || !spec.make_whole_par_floor_clean_price_100.is_finite()
        || !(90.0..=120.0).contains(&spec.make_whole_par_floor_clean_price_100)
        || spec
            .optional_fixed_call_clean_price_100
            .is_some_and(|fixed_call| {
                !fixed_call.is_finite() || !(95.0..=130.0).contains(&fixed_call)
            })
        || !spec.issuer_current_credit_spread_bps.is_finite()
        || !(0.0..=3000.0).contains(&spec.issuer_current_credit_spread_bps)
        || !spec.refinancing_issuance_fee_per_100.is_finite()
        || !(0.0..=10.0).contains(&spec.refinancing_issuance_fee_per_100)
    {
        return Err(InstrumentError::InvalidRequest(
            "make-whole call parameters are outside their domains".into(),
        ));
    }

    let pv_at_spread = |spread_decimal: f64| -> Result<f64, InstrumentError> {
        if !spread_decimal.is_finite() {
            return Err(InstrumentError::InvalidRequest(
                "make-whole spread must be finite".into(),
            ));
        }
        let mut pv = 0.0;
        for row in &spec.schedule {
            let df = curve.discount_factor(row.payment_time_years);
            if !df.is_finite() || df <= 0.0 {
                return Err(InstrumentError::InvalidRequest(
                    "curve discount factor must be finite and positive".into(),
                ));
            }
            pv += (row.coupon_per_100 + row.principal_redemption_per_100)
                * df
                * (-spread_decimal * row.payment_time_years).exp();
        }
        if !pv.is_finite() {
            return Err(InstrumentError::InvalidRequest(
                "make-whole discounted cashflow PV is non-finite".into(),
            ));
        }
        Ok(pv)
    };

    let make_whole_discounted_cashflow_pv_100 =
        pv_at_spread(spec.make_whole_spread_over_benchmark_bps * 1e-4)?;
    let make_whole_redemption_clean_price_100 =
        make_whole_discounted_cashflow_pv_100.max(spec.make_whole_par_floor_clean_price_100);
    let is_make_whole_par_floor_binding =
        make_whole_discounted_cashflow_pv_100 <= spec.make_whole_par_floor_clean_price_100;
    let issuer_fair_non_callable_clean_price_100 =
        pv_at_spread(spec.issuer_current_credit_spread_bps * 1e-4)?;
    let effective_call_execution_price_100 = match spec.optional_fixed_call_clean_price_100 {
        Some(fixed_call) => make_whole_redemption_clean_price_100.min(fixed_call),
        None => make_whole_redemption_clean_price_100,
    };
    let make_whole_refinancing_net_present_value_100 = issuer_fair_non_callable_clean_price_100
        - make_whole_redemption_clean_price_100
        - spec.refinancing_issuance_fee_per_100;
    let effective_call_refinancing_net_present_value_100 = issuer_fair_non_callable_clean_price_100
        - effective_call_execution_price_100
        - spec.refinancing_issuance_fee_per_100;
    let is_make_whole_economically_in_the_money_for_issuer =
        make_whole_refinancing_net_present_value_100 > 0.0;

    let target_pv = make_whole_redemption_clean_price_100 + spec.refinancing_issuance_fee_per_100;
    let mut low = -0.10;
    let mut high = 0.50;
    let pv_low = pv_at_spread(low)?;
    let pv_high = pv_at_spread(high)?;
    if target_pv > pv_low || target_pv < pv_high {
        return Err(InstrumentError::CalibrationBracket);
    }
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        let pv_mid = pv_at_spread(mid)?;
        if pv_mid > target_pv {
            low = mid;
        } else {
            high = mid;
        }
    }
    let breakeven_issuer_credit_spread_for_make_whole_bps = 10_000.0 * 0.5 * (low + high);
    let report = BondMakeWholeCallReport {
        make_whole_discounted_cashflow_pv_100,
        make_whole_redemption_clean_price_100,
        is_make_whole_par_floor_binding,
        issuer_fair_non_callable_clean_price_100,
        effective_call_execution_price_100,
        make_whole_refinancing_net_present_value_100,
        effective_call_refinancing_net_present_value_100,
        is_make_whole_economically_in_the_money_for_issuer,
        breakeven_issuer_credit_spread_for_make_whole_bps,
    };
    if [
        report.make_whole_discounted_cashflow_pv_100,
        report.make_whole_redemption_clean_price_100,
        report.issuer_fair_non_callable_clean_price_100,
        report.effective_call_execution_price_100,
        report.make_whole_refinancing_net_present_value_100,
        report.effective_call_refinancing_net_present_value_100,
        report.breakeven_issuer_credit_spread_for_make_whole_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "make-whole call result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebtTrancheClaimRow {
    pub priority_rank: usize,
    pub principal_claim_million: f64,
    pub accrued_interest_claim_million: f64,
    pub collateral_earmarked_value_million: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CapitalStructureWaterfallSpec {
    pub enterprise_liquidation_value_million: f64,
    pub bankruptcy_administrative_and_legal_cost_ratio: f64,
    pub apr_deviation_equity_carveout_ratio: f64,
    pub tranches: Vec<DebtTrancheClaimRow>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrancheRecoveryDiagnostic {
    pub priority_rank: usize,
    pub total_allowed_claim_million: f64,
    pub secured_collateral_recovery_million: f64,
    pub unsecured_deficiency_claim_million: f64,
    pub unencumbered_waterfall_recovery_million: f64,
    pub total_recovery_million: f64,
    pub recovery_rate_per_100_claim: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CapitalStructureWaterfallReport {
    pub net_distributable_enterprise_value_million: f64,
    pub total_earmarked_collateral_distributed_million: f64,
    pub unencumbered_distributable_pool_million: f64,
    pub tranche_diagnostics: Vec<TrancheRecoveryDiagnostic>,
    pub residual_equity_recovery_million: f64,
    pub aggregate_debt_recovery_rate: f64,
}

pub fn evaluate_capital_structure_priority_recovery_waterfall(
    spec: &CapitalStructureWaterfallSpec,
) -> Result<CapitalStructureWaterfallReport, InstrumentError> {
    if !spec.enterprise_liquidation_value_million.is_finite()
        || spec.enterprise_liquidation_value_million < 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "enterprise liquidation value must be finite and non-negative".into(),
        ));
    }
    if !spec
        .bankruptcy_administrative_and_legal_cost_ratio
        .is_finite()
        || !(0.0..=0.50).contains(&spec.bankruptcy_administrative_and_legal_cost_ratio)
    {
        return Err(InstrumentError::InvalidRequest(
            "bankruptcy cost ratio must be finite and in [0, 0.50]".into(),
        ));
    }
    if !spec.apr_deviation_equity_carveout_ratio.is_finite()
        || !(0.0..=0.20).contains(&spec.apr_deviation_equity_carveout_ratio)
    {
        return Err(InstrumentError::InvalidRequest(
            "APR deviation equity carveout ratio must be finite and in [0, 0.20]".into(),
        ));
    }
    if spec.tranches.is_empty() {
        return Err(InstrumentError::InvalidRequest(
            "capital structure tranches must not be empty".into(),
        ));
    }
    if spec.tranches.iter().any(|tranche| {
        tranche.priority_rank < 1
            || !tranche.principal_claim_million.is_finite()
            || tranche.principal_claim_million <= 0.0
            || !tranche.accrued_interest_claim_million.is_finite()
            || tranche.accrued_interest_claim_million < 0.0
            || !tranche.collateral_earmarked_value_million.is_finite()
            || tranche.collateral_earmarked_value_million < 0.0
    }) {
        return Err(InstrumentError::InvalidRequest(
            "tranche claims and collateral are outside their domains".into(),
        ));
    }
    if !spec
        .tranches
        .windows(2)
        .all(|window| window[1].priority_rank > window[0].priority_rank)
    {
        return Err(InstrumentError::InvalidRequest(
            "tranche priority ranks must be strictly increasing".into(),
        ));
    }

    let net_distributable_enterprise_value_million = spec.enterprise_liquidation_value_million
        * (1.0 - spec.bankruptcy_administrative_and_legal_cost_ratio);
    let raw_collateral_sum = spec
        .tranches
        .iter()
        .map(|tranche| tranche.collateral_earmarked_value_million)
        .sum::<f64>();
    let collateral_scale = if raw_collateral_sum > net_distributable_enterprise_value_million
        && raw_collateral_sum > 0.0
    {
        net_distributable_enterprise_value_million / raw_collateral_sum
    } else {
        1.0
    };

    let mut first_pass = Vec::with_capacity(spec.tranches.len());
    let mut total_earmarked_collateral_distributed_million = 0.0;
    let mut total_allowed_claim_sum = 0.0;
    for tranche in &spec.tranches {
        let total_allowed_claim_million =
            tranche.principal_claim_million + tranche.accrued_interest_claim_million;
        let effective_collateral = tranche.collateral_earmarked_value_million * collateral_scale;
        let secured_collateral_recovery_million =
            total_allowed_claim_million.min(effective_collateral);
        let unsecured_deficiency_claim_million =
            (total_allowed_claim_million - secured_collateral_recovery_million).max(0.0);
        total_earmarked_collateral_distributed_million += secured_collateral_recovery_million;
        total_allowed_claim_sum += total_allowed_claim_million;
        first_pass.push((
            tranche.priority_rank,
            total_allowed_claim_million,
            secured_collateral_recovery_million,
            unsecured_deficiency_claim_million,
        ));
    }

    let raw_unencumbered_pool = (net_distributable_enterprise_value_million
        - total_earmarked_collateral_distributed_million)
        .max(0.0);
    let equity_carveout = raw_unencumbered_pool * spec.apr_deviation_equity_carveout_ratio;
    let unencumbered_distributable_pool_million = raw_unencumbered_pool - equity_carveout;
    let mut remaining_pool = unencumbered_distributable_pool_million;
    let mut tranche_diagnostics = Vec::with_capacity(first_pass.len());
    let mut total_debt_recovery_million = 0.0;
    for (
        priority_rank,
        total_allowed_claim_million,
        secured_collateral_recovery_million,
        unsecured_deficiency_claim_million,
    ) in first_pass
    {
        let unencumbered_waterfall_recovery_million =
            unsecured_deficiency_claim_million.min(remaining_pool);
        remaining_pool = (remaining_pool - unencumbered_waterfall_recovery_million).max(0.0);
        let total_recovery_million =
            secured_collateral_recovery_million + unencumbered_waterfall_recovery_million;
        let recovery_rate_per_100_claim =
            100.0 * total_recovery_million / total_allowed_claim_million;
        total_debt_recovery_million += total_recovery_million;
        tranche_diagnostics.push(TrancheRecoveryDiagnostic {
            priority_rank,
            total_allowed_claim_million,
            secured_collateral_recovery_million,
            unsecured_deficiency_claim_million,
            unencumbered_waterfall_recovery_million,
            total_recovery_million,
            recovery_rate_per_100_claim,
        });
    }
    let residual_equity_recovery_million = equity_carveout + remaining_pool;
    let aggregate_debt_recovery_rate = total_debt_recovery_million / total_allowed_claim_sum;

    let report = CapitalStructureWaterfallReport {
        net_distributable_enterprise_value_million,
        total_earmarked_collateral_distributed_million,
        unencumbered_distributable_pool_million,
        tranche_diagnostics,
        residual_equity_recovery_million,
        aggregate_debt_recovery_rate,
    };
    let diagnostics_finite = report.tranche_diagnostics.iter().all(|diagnostic| {
        [
            diagnostic.total_allowed_claim_million,
            diagnostic.secured_collateral_recovery_million,
            diagnostic.unsecured_deficiency_claim_million,
            diagnostic.unencumbered_waterfall_recovery_million,
            diagnostic.total_recovery_million,
            diagnostic.recovery_rate_per_100_claim,
        ]
        .iter()
        .all(|value| value.is_finite())
    });
    if [
        report.net_distributable_enterprise_value_million,
        report.total_earmarked_collateral_distributed_million,
        report.unencumbered_distributable_pool_million,
        report.residual_equity_recovery_million,
        report.aggregate_debt_recovery_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !diagnostics_finite
    {
        return Err(InstrumentError::InvalidRequest(
            "capital-structure recovery result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButterflyWingBondSpec {
    pub dirty_price_100: f64,
    pub yield_to_maturity: f64,
    pub modified_duration: f64,
    pub convexity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondButterflyTradeSpec {
    pub short_wing: ButterflyWingBondSpec,
    pub belly_bullet: ButterflyWingBondSpec,
    pub long_wing: ButterflyWingBondSpec,
    pub parallel_yield_shift_bps: f64,
    pub slope_steepening_long_minus_short_bps: f64,
    pub curvature_belly_underperformance_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondButterflyTradeReport {
    pub short_wing_market_value_weight: f64,
    pub long_wing_market_value_weight: f64,
    pub short_wing_par_notional_per_100_belly_par: f64,
    pub long_wing_par_notional_per_100_belly_par: f64,
    pub barbell_weighted_yield: f64,
    pub butterfly_yield_giveup_bps: f64,
    pub barbell_weighted_convexity: f64,
    pub butterfly_net_convexity_pickup: f64,
    pub parallel_shift_pnl_per_100_mv: f64,
    pub combined_curve_scenario_pnl_per_100_mv: f64,
    pub parallel_shift_breakeven_volatility_bps: f64,
}

pub fn evaluate_duration_neutral_bond_butterfly_and_curve_scenario(
    spec: &BondButterflyTradeSpec,
) -> Result<BondButterflyTradeReport, InstrumentError> {
    let legs = [spec.short_wing, spec.belly_bullet, spec.long_wing];
    if legs.iter().any(|leg| {
        !leg.dirty_price_100.is_finite()
            || leg.dirty_price_100 <= 0.0
            || !leg.yield_to_maturity.is_finite()
            || !(-0.05..=0.30).contains(&leg.yield_to_maturity)
            || !leg.modified_duration.is_finite()
            || leg.modified_duration <= 0.0
            || leg.modified_duration > 50.0
            || !leg.convexity.is_finite()
            || leg.convexity <= 0.0
            || leg.convexity > 3000.0
    }) {
        return Err(InstrumentError::InvalidRequest(
            "butterfly leg inputs are outside their finite domains".into(),
        ));
    }
    if !(spec.short_wing.modified_duration < spec.belly_bullet.modified_duration
        && spec.belly_bullet.modified_duration < spec.long_wing.modified_duration)
    {
        return Err(InstrumentError::InvalidRequest(
            "butterfly durations must be strictly ordered".into(),
        ));
    }
    if !spec.parallel_yield_shift_bps.is_finite()
        || !(-500.0..=500.0).contains(&spec.parallel_yield_shift_bps)
    {
        return Err(InstrumentError::InvalidRequest(
            "parallel yield shift must be finite and in [-500, 500] bps".into(),
        ));
    }
    if !spec.slope_steepening_long_minus_short_bps.is_finite()
        || !(-500.0..=500.0).contains(&spec.slope_steepening_long_minus_short_bps)
    {
        return Err(InstrumentError::InvalidRequest(
            "slope twist must be finite and in [-500, 500] bps".into(),
        ));
    }
    if !spec.curvature_belly_underperformance_bps.is_finite()
        || !(-500.0..=500.0).contains(&spec.curvature_belly_underperformance_bps)
    {
        return Err(InstrumentError::InvalidRequest(
            "belly curvature shock must be finite and in [-500, 500] bps".into(),
        ));
    }

    let duration_span = spec.long_wing.modified_duration - spec.short_wing.modified_duration;
    let short_wing_market_value_weight =
        (spec.long_wing.modified_duration - spec.belly_bullet.modified_duration) / duration_span;
    let long_wing_market_value_weight =
        (spec.belly_bullet.modified_duration - spec.short_wing.modified_duration) / duration_span;
    let short_wing_par_notional_per_100_belly_par = 100.0
        * short_wing_market_value_weight
        * (spec.belly_bullet.dirty_price_100 / spec.short_wing.dirty_price_100);
    let long_wing_par_notional_per_100_belly_par = 100.0
        * long_wing_market_value_weight
        * (spec.belly_bullet.dirty_price_100 / spec.long_wing.dirty_price_100);
    let barbell_weighted_yield = short_wing_market_value_weight * spec.short_wing.yield_to_maturity
        + long_wing_market_value_weight * spec.long_wing.yield_to_maturity;
    let butterfly_yield_giveup_bps =
        10_000.0 * (barbell_weighted_yield - spec.belly_bullet.yield_to_maturity);
    let barbell_weighted_convexity = short_wing_market_value_weight * spec.short_wing.convexity
        + long_wing_market_value_weight * spec.long_wing.convexity;
    let butterfly_net_convexity_pickup = barbell_weighted_convexity - spec.belly_bullet.convexity;
    let dy_parallel = spec.parallel_yield_shift_bps * 1e-4;
    let parallel_shift_pnl_per_100_mv =
        100.0 * 0.5 * butterfly_net_convexity_pickup * dy_parallel * dy_parallel;
    let dy_s =
        (spec.parallel_yield_shift_bps - 0.5 * spec.slope_steepening_long_minus_short_bps) * 1e-4;
    let dy_b = (spec.parallel_yield_shift_bps + spec.curvature_belly_underperformance_bps) * 1e-4;
    let dy_l =
        (spec.parallel_yield_shift_bps + 0.5 * spec.slope_steepening_long_minus_short_bps) * 1e-4;
    let r_s =
        -spec.short_wing.modified_duration * dy_s + 0.5 * spec.short_wing.convexity * dy_s * dy_s;
    let r_b = -spec.belly_bullet.modified_duration * dy_b
        + 0.5 * spec.belly_bullet.convexity * dy_b * dy_b;
    let r_l =
        -spec.long_wing.modified_duration * dy_l + 0.5 * spec.long_wing.convexity * dy_l * dy_l;
    let combined_curve_scenario_pnl_per_100_mv =
        100.0 * (short_wing_market_value_weight * r_s + long_wing_market_value_weight * r_l - r_b);
    let parallel_shift_breakeven_volatility_bps = if butterfly_net_convexity_pickup > 0.0
        && butterfly_yield_giveup_bps < 0.0
    {
        10_000.0
            * (2.0 * (-butterfly_yield_giveup_bps * 1e-4) / butterfly_net_convexity_pickup).sqrt()
    } else {
        0.0
    };

    let report = BondButterflyTradeReport {
        short_wing_market_value_weight,
        long_wing_market_value_weight,
        short_wing_par_notional_per_100_belly_par,
        long_wing_par_notional_per_100_belly_par,
        barbell_weighted_yield,
        butterfly_yield_giveup_bps,
        barbell_weighted_convexity,
        butterfly_net_convexity_pickup,
        parallel_shift_pnl_per_100_mv,
        combined_curve_scenario_pnl_per_100_mv,
        parallel_shift_breakeven_volatility_bps,
    };
    if [
        report.short_wing_market_value_weight,
        report.long_wing_market_value_weight,
        report.short_wing_par_notional_per_100_belly_par,
        report.long_wing_par_notional_per_100_belly_par,
        report.barbell_weighted_yield,
        report.butterfly_yield_giveup_bps,
        report.barbell_weighted_convexity,
        report.butterfly_net_convexity_pickup,
        report.parallel_shift_pnl_per_100_mv,
        report.combined_curve_scenario_pnl_per_100_mv,
        report.parallel_shift_breakeven_volatility_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "bond butterfly result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleNameCdsStandardValuationSpec {
    pub notional: f64,
    pub tenor_years: f64,
    pub payment_frequency_per_year: usize,
    pub running_standard_coupon_bps: f64,
    pub par_cds_spread_bps: f64,
    pub risk_free_rate: f64,
    pub recovery_rate: f64,
    pub accrued_fraction_of_current_period: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleNameCdsStandardValuationReport {
    pub calibrated_hazard_rate: f64,
    pub credit_triangle_hazard_rate: f64,
    pub survival_probability_to_maturity: f64,
    pub cumulative_default_probability: f64,
    pub risky_pv01_per_unit_notional: f64,
    pub protection_leg_pv_per_unit_notional: f64,
    pub clean_upfront_fraction: f64,
    pub clean_upfront_points_pct: f64,
    pub accrued_coupon_fraction: f64,
    pub dirty_upfront_cash_settlement: f64,
    pub cs01_per_1bp_par_spread_shift: f64,
}

pub fn evaluate_single_name_cds_upfront_rpv01_and_credit_triangle(
    spec: &SingleNameCdsStandardValuationSpec,
) -> Result<SingleNameCdsStandardValuationReport, InstrumentError> {
    if !spec.notional.is_finite()
        || spec.notional <= 0.0
        || !spec.tenor_years.is_finite()
        || !(0.0..=30.0).contains(&spec.tenor_years)
        || spec.tenor_years <= 0.0
        || !matches!(spec.payment_frequency_per_year, 1 | 2 | 4 | 12)
        || !spec.running_standard_coupon_bps.is_finite()
        || !(0.0..=2000.0).contains(&spec.running_standard_coupon_bps)
        || !spec.par_cds_spread_bps.is_finite()
        || !(0.0..=5000.0).contains(&spec.par_cds_spread_bps)
        || spec.par_cds_spread_bps <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !(-0.02..=0.30).contains(&spec.risk_free_rate)
        || !spec.recovery_rate.is_finite()
        || spec.recovery_rate < 0.0
        || spec.recovery_rate >= 0.95
        || !spec.accrued_fraction_of_current_period.is_finite()
        || spec.accrued_fraction_of_current_period < 0.0
        || spec.accrued_fraction_of_current_period >= 1.0
    {
        return Err(InstrumentError::InvalidRequest(
            "single-name CDS inputs violate their domains".into(),
        ));
    }

    let n = ((spec.tenor_years * spec.payment_frequency_per_year as f64).round() as usize).max(1);
    let delta_t = spec.tenor_years / n as f64;
    let protection_leg = |lambda: f64| {
        (1.0 - spec.recovery_rate)
            * (1..=n)
                .map(|k| {
                    let kf = k as f64;
                    let midpoint_discount = (-spec.risk_free_rate * (kf - 0.5) * delta_t).exp();
                    let previous_survival = (-lambda * (kf - 1.0) * delta_t).exp();
                    let current_survival = (-lambda * kf * delta_t).exp();
                    midpoint_discount * (previous_survival - current_survival)
                })
                .sum::<f64>()
    };
    let risky_pv01 = |lambda: f64| {
        (1..=n)
            .map(|k| {
                let kf = k as f64;
                let payment_discount = (-spec.risk_free_rate * kf * delta_t).exp();
                let current_survival = (-lambda * kf * delta_t).exp();
                let previous_survival = (-lambda * (kf - 1.0) * delta_t).exp();
                delta_t
                    * payment_discount
                    * (current_survival + 0.5 * (previous_survival - current_survival))
            })
            .sum::<f64>()
    };
    let implied_par_spread = |lambda: f64| {
        let rpv01 = risky_pv01(lambda);
        let protection = protection_leg(lambda);
        if !rpv01.is_finite() || rpv01 <= 0.0 || !protection.is_finite() {
            f64::NAN
        } else {
            protection / rpv01
        }
    };
    let calibrate_hazard = |target_spread: f64| -> Result<f64, InstrumentError> {
        let mut low = 0.0;
        let mut high = 20.0;
        let high_spread = implied_par_spread(high);
        if !high_spread.is_finite() || high_spread < target_spread {
            return Err(InstrumentError::InvalidRequest(
                "par CDS spread is outside the hazard calibration bracket".into(),
            ));
        }
        for _ in 0..96 {
            let mid = 0.5 * (low + high);
            let mid_spread = implied_par_spread(mid);
            if !mid_spread.is_finite() {
                return Err(InstrumentError::InvalidRequest(
                    "CDS hazard calibration produced a non-finite spread".into(),
                ));
            }
            if mid_spread < target_spread {
                low = mid;
            } else {
                high = mid;
            }
        }
        Ok(0.5 * (low + high))
    };

    let s_par = spec.par_cds_spread_bps * 1e-4;
    let calibrated_hazard_rate = calibrate_hazard(s_par)?;
    let credit_triangle_hazard_rate = s_par / (1.0 - spec.recovery_rate);
    let survival_probability_to_maturity = (-calibrated_hazard_rate * spec.tenor_years).exp();
    let cumulative_default_probability = 1.0 - survival_probability_to_maturity;
    let risky_pv01_per_unit_notional = risky_pv01(calibrated_hazard_rate);
    let protection_leg_pv_per_unit_notional = protection_leg(calibrated_hazard_rate);
    let c_std = spec.running_standard_coupon_bps * 1e-4;
    let clean_upfront_fraction = (s_par - c_std) * risky_pv01_per_unit_notional;
    let clean_upfront_points_pct = 100.0 * clean_upfront_fraction;
    let accrued_coupon_fraction = c_std
        * (1.0 / spec.payment_frequency_per_year as f64)
        * spec.accrued_fraction_of_current_period;
    let dirty_upfront_cash_settlement =
        spec.notional * (clean_upfront_fraction - accrued_coupon_fraction);

    let spread_plus = s_par + 0.5e-4;
    let spread_minus = (s_par - 0.5e-4).max(1e-7);
    let hazard_plus = calibrate_hazard(spread_plus)?;
    let hazard_minus = calibrate_hazard(spread_minus)?;
    let cs01_per_1bp_par_spread_shift = spec.notional
        * ((spread_plus - c_std) * risky_pv01(hazard_plus)
            - (spread_minus - c_std) * risky_pv01(hazard_minus))
        * (1e-4 / (spread_plus - spread_minus));

    let report = SingleNameCdsStandardValuationReport {
        calibrated_hazard_rate,
        credit_triangle_hazard_rate,
        survival_probability_to_maturity,
        cumulative_default_probability,
        risky_pv01_per_unit_notional,
        protection_leg_pv_per_unit_notional,
        clean_upfront_fraction,
        clean_upfront_points_pct,
        accrued_coupon_fraction,
        dirty_upfront_cash_settlement,
        cs01_per_1bp_par_spread_shift,
    };
    if [
        report.calibrated_hazard_rate,
        report.credit_triangle_hazard_rate,
        report.survival_probability_to_maturity,
        report.cumulative_default_probability,
        report.risky_pv01_per_unit_notional,
        report.protection_leg_pv_per_unit_notional,
        report.clean_upfront_fraction,
        report.clean_upfront_points_pct,
        report.accrued_coupon_fraction,
        report.dirty_upfront_cash_settlement,
        report.cs01_per_1bp_par_spread_shift,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "single-name CDS result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JamshidianCouponBondOptionSpec {
    pub current_short_rate: f64,
    pub mean_reversion_speed_kappa: f64,
    pub long_run_mean_rate_theta: f64,
    pub short_rate_volatility_sigma: f64,
    pub option_expiry_years: f64,
    pub option_strike_price_100: f64,
    pub remaining_bond_cashflows_after_expiry_100: Vec<(f64, f64)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JamshidianCouponBondOptionReport {
    pub critical_short_rate_r_star: f64,
    pub critical_short_rate_price_residual_100: f64,
    pub decomposed_zero_bond_strikes: Vec<f64>,
    pub discount_factor_to_option_expiry: f64,
    pub spot_forward_coupon_bond_pv_100: f64,
    pub jamshidian_coupon_bond_call_price_100: f64,
    pub jamshidian_coupon_bond_put_price_100: f64,
    pub coupon_bond_put_call_parity_rhs_100: f64,
    pub coupon_bond_put_call_parity_residual_100: f64,
}

pub fn evaluate_jamshidian_coupon_bond_option_decomposition(
    spec: &JamshidianCouponBondOptionSpec,
) -> Result<JamshidianCouponBondOptionReport, InstrumentError> {
    if !spec.current_short_rate.is_finite()
        || !(-0.03..=0.25).contains(&spec.current_short_rate)
        || !spec.mean_reversion_speed_kappa.is_finite()
        || !(0.001..=5.0).contains(&spec.mean_reversion_speed_kappa)
        || spec.mean_reversion_speed_kappa <= 0.001
        || !spec.long_run_mean_rate_theta.is_finite()
        || !(-0.02..=0.25).contains(&spec.long_run_mean_rate_theta)
        || !spec.short_rate_volatility_sigma.is_finite()
        || !(0.0001..=0.20).contains(&spec.short_rate_volatility_sigma)
        || spec.short_rate_volatility_sigma <= 0.0001
        || !spec.option_expiry_years.is_finite()
        || !(0.0..=20.0).contains(&spec.option_expiry_years)
        || spec.option_expiry_years <= 0.0
        || !spec.option_strike_price_100.is_finite()
        || !(20.0..=200.0).contains(&spec.option_strike_price_100)
        || spec.option_strike_price_100 <= 20.0
        || !(1..=40).contains(&spec.remaining_bond_cashflows_after_expiry_100.len())
    {
        return Err(InstrumentError::InvalidRequest(
            "Jamshidian short-rate option inputs violate their finite domains".into(),
        ));
    }
    let mut previous_time = spec.option_expiry_years;
    let mut undiscounted_cashflows = 0.0;
    for (cashflow_time, cashflow_amount) in &spec.remaining_bond_cashflows_after_expiry_100 {
        if !cashflow_time.is_finite()
            || *cashflow_time <= spec.option_expiry_years
            || *cashflow_time > 50.0
            || *cashflow_time <= previous_time
            || !cashflow_amount.is_finite()
            || *cashflow_amount <= 0.0
        {
            return Err(InstrumentError::InvalidRequest(
                "cashflow times must be increasing after expiry and amounts positive".into(),
            ));
        }
        previous_time = *cashflow_time;
        undiscounted_cashflows += *cashflow_amount;
    }
    if !undiscounted_cashflows.is_finite() || undiscounted_cashflows <= spec.option_strike_price_100
    {
        return Err(InstrumentError::InvalidRequest(
            "undiscounted cashflows must exceed the option strike".into(),
        ));
    }

    let kappa = spec.mean_reversion_speed_kappa;
    let theta = spec.long_run_mean_rate_theta;
    let sigma = spec.short_rate_volatility_sigma;
    let b_vasicek = |tau: f64| (1.0 - (-kappa * tau).exp()) / kappa;
    let a_vasicek = |tau: f64| {
        let b = b_vasicek(tau);
        ((theta - 0.5 * sigma * sigma / (kappa * kappa)) * (b - tau)
            - (sigma * sigma / (4.0 * kappa)) * b * b)
            .exp()
    };
    let zcb_price =
        |tau: f64, short_rate: f64| a_vasicek(tau) * (-b_vasicek(tau) * short_rate).exp();
    let bond_price = |short_rate: f64| {
        spec.remaining_bond_cashflows_after_expiry_100
            .iter()
            .map(|(cashflow_time, cashflow_amount)| {
                *cashflow_amount * zcb_price(*cashflow_time - spec.option_expiry_years, short_rate)
            })
            .sum::<f64>()
    };
    let mut low = -0.50;
    let mut high = 2.00;
    let mut price_low = bond_price(low);
    let mut price_high = bond_price(high);
    let mut bracketed = price_low.is_finite()
        && price_high.is_finite()
        && price_low >= spec.option_strike_price_100
        && spec.option_strike_price_100 >= price_high;
    for _ in 0..16 {
        if bracketed {
            break;
        }
        if !price_low.is_finite() || price_low < spec.option_strike_price_100 {
            low -= 0.50;
            price_low = bond_price(low);
        }
        if !price_high.is_finite() || price_high > spec.option_strike_price_100 {
            high += 1.0;
            price_high = bond_price(high);
        }
        bracketed = price_low.is_finite()
            && price_high.is_finite()
            && price_low >= spec.option_strike_price_100
            && spec.option_strike_price_100 >= price_high;
    }
    if !bracketed {
        return Err(InstrumentError::Valuation(
            "unable to bracket Jamshidian critical short rate".into(),
        ));
    }

    let mut r_star = 0.5 * (low + high);
    for _ in 0..96 {
        let bond_at_r = bond_price(r_star);
        let residual = bond_at_r - spec.option_strike_price_100;
        if !bond_at_r.is_finite() || !residual.is_finite() {
            return Err(InstrumentError::Valuation(
                "Jamshidian critical-rate iteration became non-finite".into(),
            ));
        }
        if residual > 0.0 {
            low = r_star;
        } else if residual < 0.0 {
            high = r_star;
        } else {
            low = r_star;
            high = r_star;
        }
        let derivative = spec
            .remaining_bond_cashflows_after_expiry_100
            .iter()
            .map(|(cashflow_time, cashflow_amount)| {
                let tau = *cashflow_time - spec.option_expiry_years;
                let zcb = zcb_price(tau, r_star);
                -*cashflow_amount * b_vasicek(tau) * zcb
            })
            .sum::<f64>();
        let midpoint = 0.5 * (low + high);
        let newton = if derivative.is_finite() && derivative.abs() > 1e-18 {
            r_star - residual / derivative
        } else {
            midpoint
        };
        r_star = if newton.is_finite() && newton > low && newton < high {
            newton
        } else {
            midpoint
        };
    }
    let critical_price = bond_price(r_star);
    let critical_short_rate_price_residual_100 =
        (critical_price - spec.option_strike_price_100).abs();
    if !r_star.is_finite()
        || !critical_price.is_finite()
        || !critical_short_rate_price_residual_100.is_finite()
        || critical_short_rate_price_residual_100 > 1e-10
    {
        return Err(InstrumentError::Valuation(
            "Jamshidian critical short-rate residual exceeds tolerance".into(),
        ));
    }

    let r0 = spec.current_short_rate;
    let discount_factor_to_option_expiry = zcb_price(spec.option_expiry_years, r0);
    let mut decomposed_zero_bond_strikes =
        Vec::with_capacity(spec.remaining_bond_cashflows_after_expiry_100.len());
    let mut spot_forward_coupon_bond_pv_100 = 0.0;
    let mut jamshidian_coupon_bond_call_price_100 = 0.0;
    let mut jamshidian_coupon_bond_put_price_100 = 0.0;
    let expiry_variance_scale =
        sigma * ((1.0 - (-2.0 * kappa * spec.option_expiry_years).exp()) / (2.0 * kappa)).sqrt();
    for (cashflow_time, cashflow_amount) in &spec.remaining_bond_cashflows_after_expiry_100 {
        let tau = *cashflow_time - spec.option_expiry_years;
        let strike = zcb_price(tau, r_star);
        let spot_cashflow_discount = zcb_price(*cashflow_time, r0);
        let sigma_p = expiry_variance_scale * b_vasicek(tau);
        if !strike.is_finite()
            || !spot_cashflow_discount.is_finite()
            || !sigma_p.is_finite()
            || sigma_p <= 0.0
        {
            return Err(InstrumentError::Valuation(
                "Jamshidian zero-bond decomposition became non-finite".into(),
            ));
        }
        let h1 = (spot_cashflow_discount / (discount_factor_to_option_expiry * strike)).ln()
            / sigma_p
            + 0.5 * sigma_p;
        let h2 = h1 - sigma_p;
        let zbc = spot_cashflow_discount * ql_math::distributions::norm_cdf(h1)
            - discount_factor_to_option_expiry * strike * ql_math::distributions::norm_cdf(h2);
        let zbp = discount_factor_to_option_expiry * strike * ql_math::distributions::norm_cdf(-h2)
            - spot_cashflow_discount * ql_math::distributions::norm_cdf(-h1);
        decomposed_zero_bond_strikes.push(strike);
        spot_forward_coupon_bond_pv_100 += *cashflow_amount * spot_cashflow_discount;
        jamshidian_coupon_bond_call_price_100 += *cashflow_amount * zbc;
        jamshidian_coupon_bond_put_price_100 += *cashflow_amount * zbp;
    }
    let coupon_bond_put_call_parity_rhs_100 = spot_forward_coupon_bond_pv_100
        - spec.option_strike_price_100 * discount_factor_to_option_expiry;
    let coupon_bond_put_call_parity_residual_100 = (jamshidian_coupon_bond_call_price_100
        - jamshidian_coupon_bond_put_price_100
        - coupon_bond_put_call_parity_rhs_100)
        .abs();
    let report = JamshidianCouponBondOptionReport {
        critical_short_rate_r_star: r_star,
        critical_short_rate_price_residual_100,
        decomposed_zero_bond_strikes,
        discount_factor_to_option_expiry,
        spot_forward_coupon_bond_pv_100,
        jamshidian_coupon_bond_call_price_100,
        jamshidian_coupon_bond_put_price_100,
        coupon_bond_put_call_parity_rhs_100,
        coupon_bond_put_call_parity_residual_100,
    };
    if [
        report.discount_factor_to_option_expiry,
        report.spot_forward_coupon_bond_pv_100,
        report.jamshidian_coupon_bond_call_price_100,
        report.jamshidian_coupon_bond_put_price_100,
        report.coupon_bond_put_call_parity_rhs_100,
        report.coupon_bond_put_call_parity_residual_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.coupon_bond_put_call_parity_residual_100 >= 1e-10
    {
        return Err(InstrumentError::Valuation(
            "Jamshidian coupon-bond put-call parity residual exceeds tolerance".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a single-name CDS payer or receiver option with front-end
/// protection, using a deterministic forward-hazard approximation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleNameCdsOptionSpec {
    pub notional: f64,
    pub option_expiry_years: f64,
    pub underlying_cds_maturity_years: f64,
    pub payment_frequency_per_year: usize,
    pub forward_par_cds_spread_bps: f64,
    pub strike_cds_spread_bps: f64,
    pub spread_volatility: f64,
    pub spot_hazard_rate_to_expiry: f64,
    pub risk_free_rate: f64,
    pub recovery_rate: f64,
}

/// CDS option values, front-end protection, and knockout put-call parity
/// diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleNameCdsOptionReport {
    pub survival_probability_to_option_expiry: f64,
    pub forward_implied_hazard_rate: f64,
    pub forward_risky_pv01_per_unit_notional: f64,
    pub knockout_payer_cds_option_pv: f64,
    pub knockout_receiver_cds_option_pv: f64,
    pub front_end_protection_pv: f64,
    pub payer_cds_option_with_fep_pv: f64,
    pub knockout_cds_option_put_call_parity_rhs: f64,
    pub knockout_cds_option_put_call_parity_residual: f64,
}

/// Price a payer/receiver single-name CDS option with front-end protection
/// under a Hull--White/Schonbucher-style forward-spread approximation.
pub fn evaluate_single_name_cds_payer_receiver_option_with_front_end_protection(
    spec: &SingleNameCdsOptionSpec,
) -> Result<SingleNameCdsOptionReport, InstrumentError> {
    let valid = spec.notional.is_finite()
        && spec.notional > 0.0
        && spec.option_expiry_years.is_finite()
        && spec.option_expiry_years > 0.0
        && spec.option_expiry_years <= 10.0
        && spec.underlying_cds_maturity_years.is_finite()
        && spec.underlying_cds_maturity_years > spec.option_expiry_years
        && spec.underlying_cds_maturity_years <= 30.0
        && matches!(spec.payment_frequency_per_year, 1 | 2 | 4 | 12)
        && spec.forward_par_cds_spread_bps.is_finite()
        && spec.forward_par_cds_spread_bps > 0.0
        && spec.forward_par_cds_spread_bps <= 5_000.0
        && spec.strike_cds_spread_bps.is_finite()
        && spec.strike_cds_spread_bps > 0.0
        && spec.strike_cds_spread_bps <= 5_000.0
        && spec.spread_volatility.is_finite()
        && spec.spread_volatility > 0.0
        && spec.spread_volatility <= 3.0
        && spec.spot_hazard_rate_to_expiry.is_finite()
        && spec.spot_hazard_rate_to_expiry > 0.0
        && spec.spot_hazard_rate_to_expiry <= 2.0
        && spec.risk_free_rate.is_finite()
        && (-0.02..=0.30).contains(&spec.risk_free_rate)
        && spec.recovery_rate.is_finite()
        && (0.0..0.95).contains(&spec.recovery_rate);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "single-name CDS option fields are outside their finite domains".into(),
        ));
    }

    let t_e = spec.option_expiry_years;
    let t_m = spec.underlying_cds_maturity_years;
    let tau_cds = t_m - t_e;
    let survival_probability_to_option_expiry = (-spec.spot_hazard_rate_to_expiry * t_e).exp();
    let s_f = spec.forward_par_cds_spread_bps * 1e-4;
    let k_s = spec.strike_cds_spread_bps * 1e-4;
    let forward_implied_hazard_rate = s_f / (1.0 - spec.recovery_rate);
    let number_of_periods =
        ((tau_cds * spec.payment_frequency_per_year as f64).round() as usize).max(1);
    let delta_t = tau_cds / number_of_periods as f64;
    let mut forward_risky_pv01_per_unit_notional = 0.0;
    for j in 1..=number_of_periods {
        let j_as_f64 = j as f64;
        let survival_at_payment = (-forward_implied_hazard_rate * j_as_f64 * delta_t).exp();
        let survival_at_previous_payment =
            (-forward_implied_hazard_rate * (j_as_f64 - 1.0) * delta_t).exp();
        forward_risky_pv01_per_unit_notional += delta_t
            * (-spec.risk_free_rate * (t_e + j_as_f64 * delta_t)).exp()
            * (survival_at_payment + 0.5 * (survival_at_previous_payment - survival_at_payment));
    }
    // Q(0, T_e) is the survival probability to option expiry; the sum uses
    // conditional forward survival over the remaining CDS tenor.
    forward_risky_pv01_per_unit_notional *= survival_probability_to_option_expiry;

    let v = spec.spread_volatility * t_e.sqrt();
    let d1 = ((s_f / k_s).ln() + 0.5 * v.powi(2)) / v;
    let d2 = d1 - v;
    let knockout_payer_cds_option_pv = spec.notional
        * forward_risky_pv01_per_unit_notional
        * (s_f * ql_math::norm_cdf(d1) - k_s * ql_math::norm_cdf(d2)).max(0.0);
    let knockout_receiver_cds_option_pv = spec.notional
        * forward_risky_pv01_per_unit_notional
        * (k_s * ql_math::norm_cdf(-d2) - s_f * ql_math::norm_cdf(-d1)).max(0.0);
    let front_end_protection_pv = spec.notional
        * (1.0 - spec.recovery_rate)
        * (-spec.risk_free_rate * t_e).exp()
        * (1.0 - survival_probability_to_option_expiry);
    let payer_cds_option_with_fep_pv = knockout_payer_cds_option_pv + front_end_protection_pv;
    let knockout_cds_option_put_call_parity_rhs =
        spec.notional * forward_risky_pv01_per_unit_notional * (s_f - k_s);
    let knockout_cds_option_put_call_parity_residual = ((knockout_payer_cds_option_pv
        - knockout_receiver_cds_option_pv)
        - knockout_cds_option_put_call_parity_rhs)
        .abs();
    let report = SingleNameCdsOptionReport {
        survival_probability_to_option_expiry,
        forward_implied_hazard_rate,
        forward_risky_pv01_per_unit_notional,
        knockout_payer_cds_option_pv,
        knockout_receiver_cds_option_pv,
        front_end_protection_pv,
        payer_cds_option_with_fep_pv,
        knockout_cds_option_put_call_parity_rhs,
        knockout_cds_option_put_call_parity_residual,
    };
    if [
        report.survival_probability_to_option_expiry,
        report.forward_implied_hazard_rate,
        report.forward_risky_pv01_per_unit_notional,
        report.knockout_payer_cds_option_pv,
        report.knockout_receiver_cds_option_pv,
        report.front_end_protection_pv,
        report.payer_cds_option_with_fep_pv,
        report.knockout_cds_option_put_call_parity_rhs,
        report.knockout_cds_option_put_call_parity_residual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::Valuation(
            "single-name CDS option result is non-finite".into(),
        ));
    }
    Ok(report)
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    let d1 = ((forward_par_swap_rate / spec.strike_swap_rate).ln() + 0.5 * v.powi(2)) / v;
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
    {
        return Err(InstrumentError::Valuation(
            "LMM Rebonato swaption result is non-finite".into(),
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
        let l1 = 1.0;
        let l2 = ((1.0 - (-x).exp()) / x) - 0.5;
        let l3 = ((1.0 - (-x).exp()) / x) - (-x).exp();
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JarrowLandoTurnbullRatingTransitionSpec {
    pub initial_rating_state_index: usize,
    pub horizon_years: usize,
    pub risk_free_rate: f64,
    pub recovery_rate: f64,
    pub risk_neutral_hazard_multiplier: f64,
    pub one_year_empirical_transition_matrix: [[f64; 4]; 4],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JarrowLandoTurnbullRatingTransitionReport {
    pub horizon_state_distribution: [f64; 4],
    pub cumulative_default_probability: f64,
    pub survival_probability_to_horizon: f64,
    pub cumulative_downgrade_or_default_probability: f64,
    pub risky_zero_coupon_bond_price_per_unit: f64,
    pub jlt_zero_coupon_credit_spread_bps: f64,
}

pub fn evaluate_jarrow_lando_turnbull_markov_credit_spread_term_structure(
    spec: &JarrowLandoTurnbullRatingTransitionSpec,
) -> Result<JarrowLandoTurnbullRatingTransitionReport, InstrumentError> {
    let matrix_entries_valid = spec.one_year_empirical_transition_matrix.iter().all(|row| {
        row.iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
    });
    let matrix_rows_valid = spec
        .one_year_empirical_transition_matrix
        .iter()
        .all(|row| (row.iter().sum::<f64>() - 1.0).abs() <= 1e-6);
    let default_row_absorbing =
        (spec.one_year_empirical_transition_matrix[3][3] - 1.0).abs() <= 1e-9;
    let non_default_hazard_rows_valid = (0..3).all(|row_index| {
        let off_diagonal_sum =
            1.0 - spec.one_year_empirical_transition_matrix[row_index][row_index];
        off_diagonal_sum * spec.risk_neutral_hazard_multiplier < 1.0
    });
    let valid = spec.initial_rating_state_index < 3
        && (1..=30).contains(&spec.horizon_years)
        && spec.risk_free_rate.is_finite()
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && spec.recovery_rate.is_finite()
        && (0.0..0.95).contains(&spec.recovery_rate)
        && spec.risk_neutral_hazard_multiplier.is_finite()
        && (0.5..=5.0).contains(&spec.risk_neutral_hazard_multiplier)
        && matrix_entries_valid
        && matrix_rows_valid
        && default_row_absorbing
        && non_default_hazard_rows_valid;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Jarrow--Lando--Turnbull rating transition input is invalid".into(),
        ));
    }

    let mut q_mat = [[0.0_f64; 4]; 4];
    let mut row = 0;
    while row < 3 {
        let mut off_diagonal_sum = 0.0;
        let mut column = 0;
        while column < 4 {
            if column != row {
                q_mat[row][column] = spec.one_year_empirical_transition_matrix[row][column]
                    * spec.risk_neutral_hazard_multiplier;
                off_diagonal_sum += q_mat[row][column];
            }
            column += 1;
        }
        q_mat[row][row] = 1.0 - off_diagonal_sum;
        row += 1;
    }
    q_mat[3] = [0.0, 0.0, 0.0, 1.0];

    let mut q_t = [[0.0_f64; 4]; 4];
    let mut diagonal = 0;
    while diagonal < 4 {
        q_t[diagonal][diagonal] = 1.0;
        diagonal += 1;
    }
    let mut step = 0;
    while step < spec.horizon_years {
        let mut next = [[0.0_f64; 4]; 4];
        let mut i = 0;
        while i < 4 {
            let mut j = 0;
            while j < 4 {
                let mut k = 0;
                while k < 4 {
                    next[i][j] += q_t[i][k] * q_mat[k][j];
                    k += 1;
                }
                j += 1;
            }
            i += 1;
        }
        q_t = next;
        step += 1;
    }

    let horizon_state_distribution = q_t[spec.initial_rating_state_index];
    let cumulative_default_probability = horizon_state_distribution[3].clamp(0.0, 1.0);
    let survival_probability_to_horizon = (1.0 - cumulative_default_probability).clamp(0.0, 1.0);
    let cumulative_downgrade_or_default_probability = ((spec.initial_rating_state_index + 1)..4)
        .map(|column| horizon_state_distribution[column])
        .sum::<f64>()
        .clamp(0.0, 1.0);
    let t_f64 = spec.horizon_years as f64;
    let expected_payoff_factor = (survival_probability_to_horizon
        + spec.recovery_rate * cumulative_default_probability)
        .max(1e-12);
    let risky_zero_coupon_bond_price_per_unit =
        (-spec.risk_free_rate * t_f64).exp() * expected_payoff_factor;
    let jlt_zero_coupon_credit_spread_bps = (-expected_payoff_factor.ln() / t_f64) * 10_000.0;

    let report = JarrowLandoTurnbullRatingTransitionReport {
        horizon_state_distribution,
        cumulative_default_probability,
        survival_probability_to_horizon,
        cumulative_downgrade_or_default_probability,
        risky_zero_coupon_bond_price_per_unit,
        jlt_zero_coupon_credit_spread_bps,
    };
    let numeric_fields = [
        report.horizon_state_distribution[0],
        report.horizon_state_distribution[1],
        report.horizon_state_distribution[2],
        report.horizon_state_distribution[3],
        report.cumulative_default_probability,
        report.survival_probability_to_horizon,
        report.cumulative_downgrade_or_default_probability,
        report.risky_zero_coupon_bond_price_per_unit,
        report.jlt_zero_coupon_credit_spread_bps,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Jarrow--Lando--Turnbull rating transition result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HjmTwoFactorNoArbitrageDriftSpec {
    pub maturity_tenor_years: f64,
    pub initial_instantaneous_forward_rate: f64,
    pub parallel_factor_volatility_sigma1: f64,
    pub exponential_factor_volatility_sigma2: f64,
    pub mean_reversion_speed_kappa: f64,
    pub factor_correlation_rho: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HjmTwoFactorNoArbitrageDriftReport {
    pub factor1_integrated_bond_volatility: f64,
    pub factor2_integrated_bond_volatility: f64,
    pub instantaneous_zero_coupon_bond_volatility: f64,
    pub hjm_no_arbitrage_forward_rate_drift: f64,
    pub integrated_forward_to_short_rate_convexity_bias: f64,
    pub risk_neutral_expected_future_short_rate: f64,
}

pub fn evaluate_heath_jarrow_morton_two_factor_no_arbitrage_drift_and_bond_volatility(
    spec: &HjmTwoFactorNoArbitrageDriftSpec,
) -> Result<HjmTwoFactorNoArbitrageDriftReport, InstrumentError> {
    let valid = spec.maturity_tenor_years.is_finite()
        && spec.initial_instantaneous_forward_rate.is_finite()
        && spec.parallel_factor_volatility_sigma1.is_finite()
        && spec.exponential_factor_volatility_sigma2.is_finite()
        && spec.mean_reversion_speed_kappa.is_finite()
        && spec.factor_correlation_rho.is_finite()
        && spec.maturity_tenor_years > 0.0
        && spec.maturity_tenor_years <= 50.0
        && (-0.02..=0.25).contains(&spec.initial_instantaneous_forward_rate)
        && spec.parallel_factor_volatility_sigma1 > 0.0
        && spec.parallel_factor_volatility_sigma1 <= 0.10
        && spec.exponential_factor_volatility_sigma2 >= 0.0
        && spec.exponential_factor_volatility_sigma2 <= 0.10
        && spec.mean_reversion_speed_kappa > 0.01
        && spec.mean_reversion_speed_kappa <= 5.0
        && (-0.99..=0.99).contains(&spec.factor_correlation_rho);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Heath--Jarrow--Morton two-factor input is invalid".into(),
        ));
    }

    let tau = spec.maturity_tenor_years;
    let s1 = spec.parallel_factor_volatility_sigma1;
    let s2 = spec.exponential_factor_volatility_sigma2;
    let k = spec.mean_reversion_speed_kappa;
    let rho = spec.factor_correlation_rho;
    let exp_kt = (-k * tau).exp();
    let factor1_integrated_bond_volatility = s1 * tau;
    let factor2_integrated_bond_volatility = s2 * (1.0 - exp_kt) / k;
    let bond_var = factor1_integrated_bond_volatility.powi(2)
        + factor2_integrated_bond_volatility.powi(2)
        + 2.0 * rho * factor1_integrated_bond_volatility * factor2_integrated_bond_volatility;
    let instantaneous_zero_coupon_bond_volatility = bond_var.max(0.0).sqrt();
    let hjm_no_arbitrage_forward_rate_drift = s1 * factor1_integrated_bond_volatility
        + (s2 * exp_kt) * factor2_integrated_bond_volatility
        + rho
            * (s1 * factor2_integrated_bond_volatility
                + (s2 * exp_kt) * factor1_integrated_bond_volatility);

    let quadrature_steps = 64_usize;
    let quadrature_step = tau / quadrature_steps as f64;
    let mut integrated_forward_to_short_rate_convexity_bias = 0.0;
    let mut step = 0;
    while step < quadrature_steps {
        let u = (step as f64 + 0.5) * quadrature_step;
        let exp_ku = (-k * u).exp();
        let factor1_u = s1 * u;
        let factor2_u = s2 * (1.0 - exp_ku) / k;
        let bond_var_u = factor1_u.powi(2) + factor2_u.powi(2) + 2.0 * rho * factor1_u * factor2_u;
        integrated_forward_to_short_rate_convexity_bias += 0.5 * bond_var_u * quadrature_step;
        step += 1;
    }
    let risk_neutral_expected_future_short_rate =
        spec.initial_instantaneous_forward_rate - integrated_forward_to_short_rate_convexity_bias;

    let report = HjmTwoFactorNoArbitrageDriftReport {
        factor1_integrated_bond_volatility,
        factor2_integrated_bond_volatility,
        instantaneous_zero_coupon_bond_volatility,
        hjm_no_arbitrage_forward_rate_drift,
        integrated_forward_to_short_rate_convexity_bias,
        risk_neutral_expected_future_short_rate,
    };
    let numeric_fields = [
        report.factor1_integrated_bond_volatility,
        report.factor2_integrated_bond_volatility,
        report.instantaneous_zero_coupon_bond_volatility,
        report.hjm_no_arbitrage_forward_rate_drift,
        report.integrated_forward_to_short_rate_convexity_bias,
        report.risk_neutral_expected_future_short_rate,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Heath--Jarrow--Morton two-factor result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuffieSingletonRecoveryComparisonSpec {
    pub par_value: f64,
    pub annual_coupon_rate: f64,
    pub payment_frequency_per_year: usize,
    pub maturity_years: f64,
    pub flat_risk_free_rate_cc: f64,
    pub flat_hazard_rate_cc: f64,
    pub recovery_fraction: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuffieSingletonRecoveryComparisonReport {
    pub default_free_treasury_price: f64,
    pub duffie_singleton_rmv_spread_cc: f64,
    pub rmv_bond_price: f64,
    pub rt_bond_price: f64,
    pub rfv_bond_price: f64,
    pub rmv_minus_rfv_price_basis: f64,
    pub rt_minus_rfv_price_basis: f64,
    pub rfv_implied_credit_spread_cc: f64,
    pub cumulative_survival_probability_to_maturity: f64,
}

pub fn evaluate_duffie_singleton_rmv_vs_rt_and_rfv_risky_bond(
    spec: &DuffieSingletonRecoveryComparisonSpec,
) -> Result<DuffieSingletonRecoveryComparisonReport, InstrumentError> {
    let total_periods_f = spec.maturity_years * spec.payment_frequency_per_year as f64;
    let valid = spec.par_value.is_finite()
        && spec.annual_coupon_rate.is_finite()
        && spec.maturity_years.is_finite()
        && spec.flat_risk_free_rate_cc.is_finite()
        && spec.flat_hazard_rate_cc.is_finite()
        && spec.recovery_fraction.is_finite()
        && spec.par_value > 0.0
        && spec.par_value <= 1_000_000.0
        && (0.0..=0.25).contains(&spec.annual_coupon_rate)
        && matches!(spec.payment_frequency_per_year, 1 | 2 | 4)
        && (0.25..=30.0).contains(&spec.maturity_years)
        && (-0.02..=0.20).contains(&spec.flat_risk_free_rate_cc)
        && (0.0005..=0.50).contains(&spec.flat_hazard_rate_cc)
        && (0.0..=0.95).contains(&spec.recovery_fraction)
        && total_periods_f.is_finite()
        && (total_periods_f - total_periods_f.round()).abs() < 1e-9
        && total_periods_f.round() >= 1.0;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Duffie-Singleton recovery comparison input is invalid".into(),
        ));
    }

    let n_periods = total_periods_f.round() as usize;
    let dt = 1.0 / spec.payment_frequency_per_year as f64;
    let coupon_cf = spec.par_value * spec.annual_coupon_rate * dt;
    let lgd = 1.0 - spec.recovery_fraction;
    let duffie_singleton_rmv_spread_cc = spec.flat_hazard_rate_cc * lgd;
    let mut default_free_treasury_price = 0.0;
    let mut rmv_bond_price = 0.0;
    let mut rt_bond_price = 0.0;
    let mut rfv_bond_price = 0.0;
    for k in 1..=n_periods {
        let t_k = k as f64 * dt;
        let t_prev = (k - 1) as f64 * dt;
        let promised_cf = if k == n_periods {
            coupon_cf + spec.par_value
        } else {
            coupon_cf
        };
        let df_rf = (-spec.flat_risk_free_rate_cc * t_k).exp();
        let surv_k = (-spec.flat_hazard_rate_cc * t_k).exp();
        let surv_prev = (-spec.flat_hazard_rate_cc * t_prev).exp();
        let default_prob_k = surv_prev - surv_k;
        default_free_treasury_price += promised_cf * df_rf;
        rmv_bond_price += promised_cf
            * (-(spec.flat_risk_free_rate_cc + duffie_singleton_rmv_spread_cc) * t_k).exp();
        rt_bond_price += promised_cf * df_rf * (surv_k + spec.recovery_fraction * (1.0 - surv_k));
        rfv_bond_price += promised_cf * df_rf * surv_k
            + (spec.recovery_fraction * spec.par_value) * df_rf * default_prob_k;
    }
    let rmv_minus_rfv_price_basis = rmv_bond_price - rfv_bond_price;
    let rt_minus_rfv_price_basis = rt_bond_price - rfv_bond_price;
    let cumulative_survival_probability_to_maturity =
        (-spec.flat_hazard_rate_cc * spec.maturity_years).exp();

    let target_price = rfv_bond_price;
    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        let mut price_mid = 0.0;
        for k in 1..=n_periods {
            let t_k = k as f64 * dt;
            let promised_cf = if k == n_periods {
                coupon_cf + spec.par_value
            } else {
                coupon_cf
            };
            price_mid += promised_cf * (-(spec.flat_risk_free_rate_cc + mid) * t_k).exp();
        }
        if price_mid > target_price {
            low = mid;
        } else {
            high = mid;
        }
    }
    let rfv_implied_credit_spread_cc = 0.5 * (low + high);

    let report = DuffieSingletonRecoveryComparisonReport {
        default_free_treasury_price,
        duffie_singleton_rmv_spread_cc,
        rmv_bond_price,
        rt_bond_price,
        rfv_bond_price,
        rmv_minus_rfv_price_basis,
        rt_minus_rfv_price_basis,
        rfv_implied_credit_spread_cc,
        cumulative_survival_probability_to_maturity,
    };
    let numeric_fields = [
        report.default_free_treasury_price,
        report.duffie_singleton_rmv_spread_cc,
        report.rmv_bond_price,
        report.rt_bond_price,
        report.rfv_bond_price,
        report.rmv_minus_rfv_price_basis,
        report.rt_minus_rfv_price_basis,
        report.rfv_implied_credit_spread_cc,
        report.cumulative_survival_probability_to_maturity,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Duffie-Singleton recovery comparison result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoxIngersollRossBondAndOptionSpec {
    pub initial_short_rate_r0: f64,
    pub mean_reversion_speed_kappa: f64,
    pub long_run_mean_rate_theta: f64,
    pub sqrt_volatility_sigma: f64,
    pub option_expiry_years_t0: f64,
    pub bond_maturity_years_t1: f64,
    pub strike_price_k: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoxIngersollRossBondAndOptionReport {
    pub feller_ratio_2kappa_theta_over_sigma2: f64,
    pub is_feller_strictly_positive_satisfied: bool,
    pub zcb_price_to_option_expiry_p0_t0: f64,
    pub zcb_price_to_bond_maturity_p0_t1: f64,
    pub spot_yield_to_maturity_t1: f64,
    pub forward_bond_price_at_t0: f64,
    pub critical_short_rate_r_star: f64,
    pub cir_zcb_call_price: f64,
    pub cir_zcb_put_price: f64,
}

fn ncx2_sankaran_cdf(x: f64, df: f64, nonc: f64) -> f64 {
    if nonc <= 1000.0 {
        return noncentral_chi_square_cdf(x, df, nonc);
    }
    let k_sum = df + nonc;
    let h = 1.0 - (2.0 / 3.0) * k_sum * (df + 3.0 * nonc) / (df + 2.0 * nonc).powi(2);
    let p = (df + 2.0 * nonc) / k_sum.powi(2);
    let m = (h - 1.0) * (1.0 - 3.0 * h);
    let z = ((x / k_sum).powf(h) - (1.0 + h * p * (h - 1.0 - 0.5 * (2.0 - h) * m * p)))
        / (h * (2.0 * p).sqrt() * (1.0 + 0.5 * m * p));
    ql_math::norm_cdf(z)
}

pub fn evaluate_cox_ingersoll_ross_affine_bond_and_option(
    spec: &CoxIngersollRossBondAndOptionSpec,
) -> Result<CoxIngersollRossBondAndOptionReport, InstrumentError> {
    let valid = spec.initial_short_rate_r0.is_finite()
        && spec.mean_reversion_speed_kappa.is_finite()
        && spec.long_run_mean_rate_theta.is_finite()
        && spec.sqrt_volatility_sigma.is_finite()
        && spec.option_expiry_years_t0.is_finite()
        && spec.bond_maturity_years_t1.is_finite()
        && spec.strike_price_k.is_finite()
        && (0.0005..=0.25).contains(&spec.initial_short_rate_r0)
        && (0.01..=5.0).contains(&spec.mean_reversion_speed_kappa)
        && (0.001..=0.25).contains(&spec.long_run_mean_rate_theta)
        && (0.005..=0.50).contains(&spec.sqrt_volatility_sigma)
        && (0.10..=10.0).contains(&spec.option_expiry_years_t0)
        && spec.bond_maturity_years_t1 > spec.option_expiry_years_t0 + 0.05
        && spec.bond_maturity_years_t1 <= 30.0
        && (0.05..=0.999).contains(&spec.strike_price_k);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Cox-Ingersoll-Ross affine bond and option input is invalid".into(),
        ));
    }

    let kappa = spec.mean_reversion_speed_kappa;
    let theta = spec.long_run_mean_rate_theta;
    let sigma = spec.sqrt_volatility_sigma;
    let sigma2 = sigma * sigma;
    let gamma = (kappa * kappa + 2.0 * sigma2).sqrt();
    let cir_a_and_b = |tau: f64| -> (f64, f64) {
        let exp_g = (gamma * tau).exp();
        let denom = (gamma + kappa) * (exp_g - 1.0) + 2.0 * gamma;
        let b_tau = 2.0 * (exp_g - 1.0) / denom;
        let a_tau = (2.0 * gamma * ((kappa + gamma) * 0.5 * tau).exp() / denom)
            .powf(2.0 * kappa * theta / sigma2);
        (a_tau, b_tau)
    };
    let (a_t0, b_t0) = cir_a_and_b(spec.option_expiry_years_t0);
    let (a_t1, b_t1) = cir_a_and_b(spec.bond_maturity_years_t1);
    let tau_rem = spec.bond_maturity_years_t1 - spec.option_expiry_years_t0;
    let (a_rem, b_rem) = cir_a_and_b(tau_rem);
    if spec.strike_price_k >= a_rem {
        return Err(InstrumentError::InvalidRequest(
            "CIR strike price exceeds maximum attainable bond price A(T1-T0)".into(),
        ));
    }

    let zcb_price_to_option_expiry_p0_t0 = a_t0 * (-b_t0 * spec.initial_short_rate_r0).exp();
    let zcb_price_to_bond_maturity_p0_t1 = a_t1 * (-b_t1 * spec.initial_short_rate_r0).exp();
    let spot_yield_to_maturity_t1 =
        -zcb_price_to_bond_maturity_p0_t1.ln() / spec.bond_maturity_years_t1;
    let forward_bond_price_at_t0 =
        zcb_price_to_bond_maturity_p0_t1 / zcb_price_to_option_expiry_p0_t0;
    let critical_short_rate_r_star = (a_rem / spec.strike_price_k).ln() / b_rem;
    let feller_ratio_2kappa_theta_over_sigma2 = 2.0 * kappa * theta / sigma2;
    let is_feller_strictly_positive_satisfied = feller_ratio_2kappa_theta_over_sigma2 >= 1.0;

    let exp_gt0 = (gamma * spec.option_expiry_years_t0).exp();
    let rho = 2.0 * gamma / (sigma2 * (exp_gt0 - 1.0));
    let psi = (kappa + gamma) / sigma2;
    let df_nu = 4.0 * kappa * theta / sigma2;
    let x1 = 2.0 * critical_short_rate_r_star * (rho + psi + b_rem);
    let nonc1 = 2.0 * rho * rho * spec.initial_short_rate_r0 * exp_gt0 / (rho + psi + b_rem);
    let x2 = 2.0 * critical_short_rate_r_star * (rho + psi);
    let nonc2 = 2.0 * rho * rho * spec.initial_short_rate_r0 * exp_gt0 / (rho + psi);
    let chi1 = ncx2_sankaran_cdf(x1, df_nu, nonc1);
    let chi2 = ncx2_sankaran_cdf(x2, df_nu, nonc2);
    let forward_intrinsic =
        zcb_price_to_bond_maturity_p0_t1 - spec.strike_price_k * zcb_price_to_option_expiry_p0_t0;
    let cir_zcb_call_price = (zcb_price_to_bond_maturity_p0_t1 * chi1
        - spec.strike_price_k * zcb_price_to_option_expiry_p0_t0 * chi2)
        .max(forward_intrinsic.max(0.0));
    let cir_zcb_put_price = (cir_zcb_call_price - forward_intrinsic).max(0.0);
    let report = CoxIngersollRossBondAndOptionReport {
        feller_ratio_2kappa_theta_over_sigma2,
        is_feller_strictly_positive_satisfied,
        zcb_price_to_option_expiry_p0_t0,
        zcb_price_to_bond_maturity_p0_t1,
        spot_yield_to_maturity_t1,
        forward_bond_price_at_t0,
        critical_short_rate_r_star,
        cir_zcb_call_price,
        cir_zcb_put_price,
    };
    let numeric_fields = [
        report.feller_ratio_2kappa_theta_over_sigma2,
        report.zcb_price_to_option_expiry_p0_t0,
        report.zcb_price_to_bond_maturity_p0_t1,
        report.spot_yield_to_maturity_t1,
        report.forward_bond_price_at_t0,
        report.critical_short_rate_r_star,
        report.cir_zcb_call_price,
        report.cir_zcb_put_price,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Cox-Ingersoll-Ross affine bond and option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongstaffSchwartzTwoFactorCurveSpec {
    pub initial_short_rate_r0: f64,
    pub initial_short_rate_variance_v0: f64,
    pub factor1_kappa: f64,
    pub factor1_theta: f64,
    pub factor1_sigma: f64,
    pub factor2_kappa: f64,
    pub factor2_theta: f64,
    pub factor2_sigma: f64,
    pub maturity_years: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongstaffSchwartzTwoFactorCurveReport {
    pub implied_state_x0: f64,
    pub implied_state_y0: f64,
    pub factor1_loading_b1: f64,
    pub factor2_loading_b2: f64,
    pub zero_coupon_bond_price: f64,
    pub continuously_compounded_spot_yield: f64,
    pub instantaneous_bond_return_volatility: f64,
    pub yield_sensitivity_to_short_rate_dr: f64,
    pub yield_sensitivity_to_variance_dv: f64,
}

fn cir_factor_a_b(kappa: f64, theta: f64, sigma2: f64, tau: f64) -> (f64, f64) {
    let gamma = (kappa * kappa + 2.0 * sigma2).sqrt();
    let exp_g = (gamma * tau).exp();
    let denom = (gamma + kappa) * (exp_g - 1.0) + 2.0 * gamma;
    let b_tau = 2.0 * (exp_g - 1.0) / denom;
    let a_tau = (2.0 * gamma * ((kappa + gamma) * 0.5 * tau).exp() / denom)
        .powf(2.0 * kappa * theta / sigma2);
    (a_tau, b_tau)
}

pub fn evaluate_longstaff_schwartz_two_factor_stochastic_vol_yield_curve(
    spec: &LongstaffSchwartzTwoFactorCurveSpec,
) -> Result<LongstaffSchwartzTwoFactorCurveReport, InstrumentError> {
    let valid = spec.initial_short_rate_r0.is_finite()
        && spec.initial_short_rate_variance_v0.is_finite()
        && spec.factor1_kappa.is_finite()
        && spec.factor1_theta.is_finite()
        && spec.factor1_sigma.is_finite()
        && spec.factor2_kappa.is_finite()
        && spec.factor2_theta.is_finite()
        && spec.factor2_sigma.is_finite()
        && spec.maturity_years.is_finite()
        && (0.002..=0.20).contains(&spec.initial_short_rate_r0)
        && spec.initial_short_rate_variance_v0 > 0.0
        && (0.01..=5.0).contains(&spec.factor1_kappa)
        && (0.0005..=0.15).contains(&spec.factor1_theta)
        && (0.01..=0.40).contains(&spec.factor1_sigma)
        && (0.01..=5.0).contains(&spec.factor2_kappa)
        && (0.0005..=0.15).contains(&spec.factor2_theta)
        && (0.01..=0.60).contains(&spec.factor2_sigma)
        && (spec.factor2_sigma - spec.factor1_sigma).abs() >= 0.01
        && (0.25..=30.0).contains(&spec.maturity_years);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Longstaff-Schwartz two-factor curve input is invalid".into(),
        ));
    }

    let s1_sq = spec.factor1_sigma.powi(2);
    let s2_sq = spec.factor2_sigma.powi(2);
    let denominator = s2_sq - s1_sq;
    let implied_state_x0 =
        (s2_sq * spec.initial_short_rate_r0 - spec.initial_short_rate_variance_v0) / denominator;
    let implied_state_y0 =
        (spec.initial_short_rate_variance_v0 - s1_sq * spec.initial_short_rate_r0) / denominator;
    if !(implied_state_x0 > 1e-8 && implied_state_y0 > 1e-8) {
        return Err(InstrumentError::InvalidRequest(
            "Longstaff-Schwartz two-factor curve input is invalid".into(),
        ));
    }

    let (a1, factor1_loading_b1) = cir_factor_a_b(
        spec.factor1_kappa,
        spec.factor1_theta,
        s1_sq,
        spec.maturity_years,
    );
    let (a2, factor2_loading_b2) = cir_factor_a_b(
        spec.factor2_kappa,
        spec.factor2_theta,
        s2_sq,
        spec.maturity_years,
    );
    let zero_coupon_bond_price = a1
        * a2
        * (-factor1_loading_b1 * implied_state_x0 - factor2_loading_b2 * implied_state_y0).exp();
    let continuously_compounded_spot_yield = -zero_coupon_bond_price.ln() / spec.maturity_years;
    let instantaneous_bond_return_volatility =
        (factor1_loading_b1.powi(2) * s1_sq * implied_state_x0
            + factor2_loading_b2.powi(2) * s2_sq * implied_state_y0)
            .sqrt();
    let yield_sensitivity_to_short_rate_dr = (factor1_loading_b1 * s2_sq
        - factor2_loading_b2 * s1_sq)
        / (denominator * spec.maturity_years);
    let yield_sensitivity_to_variance_dv =
        (factor2_loading_b2 - factor1_loading_b1) / (denominator * spec.maturity_years);

    let report = LongstaffSchwartzTwoFactorCurveReport {
        implied_state_x0,
        implied_state_y0,
        factor1_loading_b1,
        factor2_loading_b2,
        zero_coupon_bond_price,
        continuously_compounded_spot_yield,
        instantaneous_bond_return_volatility,
        yield_sensitivity_to_short_rate_dr,
        yield_sensitivity_to_variance_dv,
    };
    let numeric_fields = [
        report.implied_state_x0,
        report.implied_state_y0,
        report.factor1_loading_b1,
        report.factor2_loading_b2,
        report.zero_coupon_bond_price,
        report.continuously_compounded_spot_yield,
        report.instantaneous_bond_return_volatility,
        report.yield_sensitivity_to_short_rate_dr,
        report.yield_sensitivity_to_variance_dv,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Longstaff-Schwartz two-factor curve result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LelandEndogenousCapitalStructureSpec {
    pub unlevered_asset_value_v: f64,
    pub annual_debt_coupon_c: f64,
    pub risk_free_rate_r: f64,
    pub asset_volatility_sigma: f64,
    pub corporate_tax_rate_tau: f64,
    pub bankruptcy_cost_fraction_alpha: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LelandEndogenousCapitalStructureReport {
    pub characteristic_exponent_x: f64,
    pub endogenous_default_boundary_vb: f64,
    pub arrow_debreu_default_claim_pv: f64,
    pub risky_debt_value: f64,
    pub tax_shield_present_value: f64,
    pub bankruptcy_cost_present_value: f64,
    pub total_levered_firm_value: f64,
    pub equity_market_value: f64,
    pub implied_credit_spread_cc: f64,
    pub optimal_firm_value_maximizing_coupon_c_star: f64,
}

pub fn evaluate_leland_endogenous_default_and_optimal_capital_structure(
    spec: &LelandEndogenousCapitalStructureSpec,
) -> Result<LelandEndogenousCapitalStructureReport, InstrumentError> {
    let valid = [
        spec.unlevered_asset_value_v,
        spec.annual_debt_coupon_c,
        spec.risk_free_rate_r,
        spec.asset_volatility_sigma,
        spec.corporate_tax_rate_tau,
        spec.bankruptcy_cost_fraction_alpha,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (10.0..=1_000_000.0).contains(&spec.unlevered_asset_value_v)
        && (0.1..=100_000.0).contains(&spec.annual_debt_coupon_c)
        && (0.005..=0.25).contains(&spec.risk_free_rate_r)
        && (0.05..=1.20).contains(&spec.asset_volatility_sigma)
        && (0.05..=0.60).contains(&spec.corporate_tax_rate_tau)
        && (0.01..=0.95).contains(&spec.bankruptcy_cost_fraction_alpha);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Leland endogenous capital structure input is invalid".into(),
        ));
    }

    let characteristic_exponent_x =
        2.0 * spec.risk_free_rate_r / spec.asset_volatility_sigma.powi(2);
    let endogenous_default_boundary_vb =
        ((1.0 - spec.corporate_tax_rate_tau) * spec.annual_debt_coupon_c / spec.risk_free_rate_r)
            * (characteristic_exponent_x / (characteristic_exponent_x + 1.0));
    if spec.unlevered_asset_value_v <= endogenous_default_boundary_vb * 1.02 {
        return Err(InstrumentError::InvalidRequest(
            "Leland endogenous capital structure input is invalid".into(),
        ));
    }

    let arrow_debreu_default_claim_pv = (spec.unlevered_asset_value_v
        / endogenous_default_boundary_vb)
        .powf(-characteristic_exponent_x);
    let default_free_perpetuity = spec.annual_debt_coupon_c / spec.risk_free_rate_r;
    let risky_debt_value = default_free_perpetuity * (1.0 - arrow_debreu_default_claim_pv)
        + (1.0 - spec.bankruptcy_cost_fraction_alpha)
            * endogenous_default_boundary_vb
            * arrow_debreu_default_claim_pv;
    let tax_shield_present_value = spec.corporate_tax_rate_tau
        * default_free_perpetuity
        * (1.0 - arrow_debreu_default_claim_pv);
    let bankruptcy_cost_present_value = spec.bankruptcy_cost_fraction_alpha
        * endogenous_default_boundary_vb
        * arrow_debreu_default_claim_pv;
    let total_levered_firm_value =
        spec.unlevered_asset_value_v + tax_shield_present_value - bankruptcy_cost_present_value;
    let equity_market_value = total_levered_firm_value - risky_debt_value;
    let implied_debt_yield = spec.annual_debt_coupon_c / risky_debt_value;
    let implied_credit_spread_cc = (implied_debt_yield - spec.risk_free_rate_r).max(0.0);
    let h_factor = 1.0
        + characteristic_exponent_x
        + characteristic_exponent_x
            * (1.0 - spec.corporate_tax_rate_tau
                + spec.bankruptcy_cost_fraction_alpha * spec.corporate_tax_rate_tau)
            / spec.corporate_tax_rate_tau;
    let optimal_firm_value_maximizing_coupon_c_star = spec.unlevered_asset_value_v
        * (spec.risk_free_rate_r / (1.0 - spec.corporate_tax_rate_tau))
        * ((characteristic_exponent_x + 1.0) / characteristic_exponent_x)
        * h_factor.powf(-1.0 / characteristic_exponent_x);
    let report = LelandEndogenousCapitalStructureReport {
        characteristic_exponent_x,
        endogenous_default_boundary_vb,
        arrow_debreu_default_claim_pv,
        risky_debt_value,
        tax_shield_present_value,
        bankruptcy_cost_present_value,
        total_levered_firm_value,
        equity_market_value,
        implied_credit_spread_cc,
        optimal_firm_value_maximizing_coupon_c_star,
    };
    let numeric_fields = [
        report.characteristic_exponent_x,
        report.endogenous_default_boundary_vb,
        report.arrow_debreu_default_claim_pv,
        report.risky_debt_value,
        report.tax_shield_present_value,
        report.bankruptcy_cost_present_value,
        report.total_levered_firm_value,
        report.equity_market_value,
        report.implied_credit_spread_cc,
        report.optimal_firm_value_maximizing_coupon_c_star,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Leland endogenous capital structure result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VasicekGaussianBondAndOptionSpec {
    pub initial_short_rate: f64,
    pub mean_reversion_speed_kappa: f64,
    pub long_run_mean_rate_theta: f64,
    pub short_rate_volatility_sigma: f64,
    pub option_expiry_years: f64,
    pub bond_maturity_years: f64,
    pub strike_bond_price: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VasicekGaussianBondAndOptionReport {
    pub affine_b_bond_maturity: f64,
    pub affine_a_bond_maturity: f64,
    pub zcb_price_to_option_expiry: f64,
    pub zcb_price_to_bond_maturity: f64,
    pub continuously_compounded_spot_yield: f64,
    pub asymptotic_infinite_maturity_yield: f64,
    pub forward_bond_price_volatility_sigma_p: f64,
    pub jamshidian_zcb_call_option_price: f64,
    pub jamshidian_zcb_put_option_price: f64,
}

pub fn evaluate_vasicek_gaussian_affine_bond_and_option(
    spec: &VasicekGaussianBondAndOptionSpec,
) -> Result<VasicekGaussianBondAndOptionReport, InstrumentError> {
    let valid = [
        spec.initial_short_rate,
        spec.mean_reversion_speed_kappa,
        spec.long_run_mean_rate_theta,
        spec.short_rate_volatility_sigma,
        spec.option_expiry_years,
        spec.bond_maturity_years,
        spec.strike_bond_price,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (-0.02..=0.25).contains(&spec.initial_short_rate)
        && (0.02..=5.0).contains(&spec.mean_reversion_speed_kappa)
        && (0.001..=0.25).contains(&spec.long_run_mean_rate_theta)
        && (0.001..=0.15).contains(&spec.short_rate_volatility_sigma)
        && (0.05..spec.bond_maturity_years).contains(&spec.option_expiry_years)
        && spec.bond_maturity_years <= 30.0
        && (0.10..=1.05).contains(&spec.strike_bond_price);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Vasicek Gaussian affine bond and option input is invalid".into(),
        ));
    }

    let b_fn = |tau: f64| {
        (1.0 - (-spec.mean_reversion_speed_kappa * tau).exp()) / spec.mean_reversion_speed_kappa
    };
    let y_inf = spec.long_run_mean_rate_theta
        - spec.short_rate_volatility_sigma.powi(2)
            / (2.0 * spec.mean_reversion_speed_kappa.powi(2));
    let a_fn = |tau: f64| {
        (y_inf * (b_fn(tau) - tau)
            - (spec.short_rate_volatility_sigma.powi(2) / (4.0 * spec.mean_reversion_speed_kappa))
                * b_fn(tau).powi(2))
        .exp()
    };
    let p_fn = |tau: f64| a_fn(tau) * (-b_fn(tau) * spec.initial_short_rate).exp();

    let affine_b_bond_maturity = b_fn(spec.bond_maturity_years);
    let affine_a_bond_maturity = a_fn(spec.bond_maturity_years);
    let zcb_price_to_option_expiry = p_fn(spec.option_expiry_years);
    let zcb_price_to_bond_maturity = p_fn(spec.bond_maturity_years);
    let continuously_compounded_spot_yield =
        -zcb_price_to_bond_maturity.ln() / spec.bond_maturity_years;
    let asymptotic_infinite_maturity_yield = y_inf;
    let forward_bond_price_volatility_sigma_p = spec.short_rate_volatility_sigma
        * ((1.0 - (-2.0 * spec.mean_reversion_speed_kappa * spec.option_expiry_years).exp())
            / (2.0 * spec.mean_reversion_speed_kappa))
            .sqrt()
        * b_fn(spec.bond_maturity_years - spec.option_expiry_years);
    let h = (zcb_price_to_bond_maturity / (zcb_price_to_option_expiry * spec.strike_bond_price))
        .ln()
        / forward_bond_price_volatility_sigma_p
        + 0.5 * forward_bond_price_volatility_sigma_p;
    let jamshidian_zcb_call_option_price = (zcb_price_to_bond_maturity * ql_math::norm_cdf(h)
        - spec.strike_bond_price
            * zcb_price_to_option_expiry
            * ql_math::norm_cdf(h - forward_bond_price_volatility_sigma_p))
    .max(0.0);
    let jamshidian_zcb_put_option_price = (spec.strike_bond_price
        * zcb_price_to_option_expiry
        * ql_math::norm_cdf(-h + forward_bond_price_volatility_sigma_p)
        - zcb_price_to_bond_maturity * ql_math::norm_cdf(-h))
    .max(0.0);
    let report = VasicekGaussianBondAndOptionReport {
        affine_b_bond_maturity,
        affine_a_bond_maturity,
        zcb_price_to_option_expiry,
        zcb_price_to_bond_maturity,
        continuously_compounded_spot_yield,
        asymptotic_infinite_maturity_yield,
        forward_bond_price_volatility_sigma_p,
        jamshidian_zcb_call_option_price,
        jamshidian_zcb_put_option_price,
    };
    let numeric_fields = [
        report.affine_b_bond_maturity,
        report.affine_a_bond_maturity,
        report.zcb_price_to_option_expiry,
        report.zcb_price_to_bond_maturity,
        report.continuously_compounded_spot_yield,
        report.asymptotic_infinite_maturity_yield,
        report.forward_bond_price_volatility_sigma_p,
        report.jamshidian_zcb_call_option_price,
        report.jamshidian_zcb_put_option_price,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Vasicek Gaussian affine bond and option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlackKarasinskiLogNormalShortRateSpec {
    pub initial_short_rate: f64,
    pub mean_reversion_speed_kappa: f64,
    pub long_run_log_rate_theta: f64,
    pub log_short_rate_volatility_sigma: f64,
    pub maturity_years: f64,
    pub lattice_steps: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
        * (1.0 - (-2.0 * spec.mean_reversion_speed_kappa * spec.maturity_years).exp());
    let terminal_expected_short_rate =
        (terminal_log_rate_mean + 0.5 * terminal_log_rate_variance).exp();
    let terminal_short_rate_std_dev = (terminal_expected_short_rate.powi(2)
        * (terminal_log_rate_variance.exp() - 1.0))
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
            * (1.0 - (-2.0 * spec.mean_reversion_speed_kappa * t_mid).exp());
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
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Black-Karasinski log-normal short-rate result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlackCoxFirstPassageStructuralCreditSpec {
    pub firm_asset_value: f64,
    pub debt_face_value_at_maturity: f64,
    pub terminal_covenant_barrier_at_maturity: f64,
    pub barrier_exponential_growth_rate_gamma: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub firm_payout_yield: f64,
    pub asset_volatility: f64,
    pub recovery_fraction_of_barrier: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlackCoxFirstPassageStructuralCreditReport {
    pub initial_covenant_barrier_level: f64,
    pub log_distance_to_initial_barrier: f64,
    pub first_passage_survival_probability: f64,
    pub first_passage_cumulative_default_probability: f64,
    pub merton_terminal_only_default_probability: f64,
    pub early_covenant_default_probability_increment: f64,
    pub risky_zero_coupon_debt_value: f64,
    pub black_cox_credit_spread_bps: f64,
}

pub fn evaluate_black_cox_first_passage_structural_credit(
    spec: &BlackCoxFirstPassageStructuralCreditSpec,
) -> Result<BlackCoxFirstPassageStructuralCreditReport, InstrumentError> {
    let finite_fields = [
        spec.firm_asset_value,
        spec.debt_face_value_at_maturity,
        spec.terminal_covenant_barrier_at_maturity,
        spec.barrier_exponential_growth_rate_gamma,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.firm_payout_yield,
        spec.asset_volatility,
        spec.recovery_fraction_of_barrier,
    ];
    let initial_covenant_barrier_level = spec.terminal_covenant_barrier_at_maturity
        * (-spec.barrier_exponential_growth_rate_gamma * spec.maturity_years).exp();
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (10.0..=100_000.0).contains(&spec.firm_asset_value)
        && (5.0..=80_000.0).contains(&spec.debt_face_value_at_maturity)
        && spec.terminal_covenant_barrier_at_maturity >= 2.0
        && spec.terminal_covenant_barrier_at_maturity <= spec.debt_face_value_at_maturity
        && (0.0..=0.15).contains(&spec.barrier_exponential_growth_rate_gamma)
        && (0.25..=20.0).contains(&spec.maturity_years)
        && (0.001..=0.20).contains(&spec.risk_free_rate)
        && (0.0..=0.15).contains(&spec.firm_payout_yield)
        && (0.05..=0.80).contains(&spec.asset_volatility)
        && (0.10..=0.90).contains(&spec.recovery_fraction_of_barrier)
        && initial_covenant_barrier_level.is_finite()
        && spec.firm_asset_value > 1.05 * initial_covenant_barrier_level;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Black-Cox first-passage structural credit input is invalid".into(),
        ));
    }

    let log_distance_to_initial_barrier =
        (spec.firm_asset_value / initial_covenant_barrier_level).ln();
    let vt = spec.asset_volatility * spec.maturity_years.sqrt();
    let sigma2 = spec.asset_volatility.powi(2);
    let mu_hat = spec.risk_free_rate
        - spec.firm_payout_yield
        - spec.barrier_exponential_growth_rate_gamma
        - 0.5 * sigma2;
    let z1 = (log_distance_to_initial_barrier + mu_hat * spec.maturity_years) / vt;
    let z2 = (-log_distance_to_initial_barrier + mu_hat * spec.maturity_years) / vt;
    let exponent = (-2.0 * mu_hat * log_distance_to_initial_barrier / sigma2).clamp(-50.0, 50.0);
    let first_passage_survival_probability =
        (ql_math::norm_cdf(z1) - exponent.exp() * ql_math::norm_cdf(z2)).clamp(1e-8, 1.0);
    let first_passage_cumulative_default_probability =
        (1.0 - first_passage_survival_probability).clamp(0.0, 1.0);
    let d2_merton = ((spec.firm_asset_value / spec.debt_face_value_at_maturity).ln()
        + (spec.risk_free_rate - spec.firm_payout_yield - 0.5 * sigma2) * spec.maturity_years)
        / vt;
    let merton_terminal_only_default_probability = ql_math::norm_cdf(-d2_merton);
    let early_covenant_default_probability_increment =
        (first_passage_cumulative_default_probability - merton_terminal_only_default_probability)
            .max(0.0);
    let df = (-spec.risk_free_rate * spec.maturity_years).exp();
    let expected_recovery_at_maturity =
        spec.recovery_fraction_of_barrier * spec.terminal_covenant_barrier_at_maturity;
    let risky_zero_coupon_debt_value = df
        * (spec.debt_face_value_at_maturity * first_passage_survival_probability
            + expected_recovery_at_maturity * first_passage_cumulative_default_probability);
    let risky_yield = -(risky_zero_coupon_debt_value / spec.debt_face_value_at_maturity).ln()
        / spec.maturity_years;
    let black_cox_credit_spread_bps = 10_000.0 * (risky_yield - spec.risk_free_rate).max(0.0);
    let report = BlackCoxFirstPassageStructuralCreditReport {
        initial_covenant_barrier_level,
        log_distance_to_initial_barrier,
        first_passage_survival_probability,
        first_passage_cumulative_default_probability,
        merton_terminal_only_default_probability,
        early_covenant_default_probability_increment,
        risky_zero_coupon_debt_value,
        black_cox_credit_spread_bps,
    };
    let numeric_fields = [
        report.initial_covenant_barrier_level,
        report.log_distance_to_initial_barrier,
        report.first_passage_survival_probability,
        report.first_passage_cumulative_default_probability,
        report.merton_terminal_only_default_probability,
        report.early_covenant_default_probability_increment,
        report.risky_zero_coupon_debt_value,
        report.black_cox_credit_spread_bps,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Black-Cox first-passage structural credit result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    let decay = (-2.0 * a * t_o).exp();
    let calibrated_drift_theta_at_expiry = spec.market_forward_slope_at_expiry
        + a * spec.market_instantaneous_forward_at_expiry
        + (sigma.powi(2) / (2.0 * a)) * (1.0 - decay);
    let affine_b_expiry_to_maturity = (1.0 - (-a * (t_b - t_o)).exp()) / a;
    let affine_ln_a_expiry_to_maturity =
        (spec.market_df_to_bond_maturity / spec.market_df_to_option_expiry).ln()
            + affine_b_expiry_to_maturity * spec.market_instantaneous_forward_at_expiry
            - (sigma.powi(2) / (4.0 * a)) * (1.0 - decay) * affine_b_expiry_to_maturity.powi(2);
    let forward_bond_volatility_sigma_p =
        sigma * ((1.0 - decay) / (2.0 * a)).sqrt() * affine_b_expiry_to_maturity;
    let h = (spec.market_df_to_bond_maturity
        / (spec.market_df_to_option_expiry * spec.strike_bond_price))
        .ln()
        / forward_bond_volatility_sigma_p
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
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Hull-White one-factor curve fit and bond option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    let d1 = ((shifted_forward_rate / shifted_strike_rate).ln() + 0.5 * vt.powi(2)) / vt;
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
    let log_fk = (shifted_forward_rate / shifted_strike_rate).ln();
    let moneyness_factor = if log_fk.abs() < 1e-6 {
        f_mid
    } else {
        (shifted_forward_rate - shifted_strike_rate) / log_fk * (1.0 - log_fk.powi(2) / 24.0)
    };
    let time_correction =
        1.0 - (spec.shifted_lognormal_volatility.powi(2) * spec.option_expiry_years) / 24.0;
    let hagan_equivalent_normal_volatility =
        spec.shifted_lognormal_volatility * moneyness_factor * time_correction.max(0.5);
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
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Black-Bachelier shifted-lognormal caplet result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CirSquareRootBondAndOptionSpec {
    pub is_call: bool,
    pub mean_reversion_speed_kappa: f64,
    pub long_run_mean_theta: f64,
    pub short_rate_volatility_sigma: f64,
    pub initial_short_rate_r0: f64,
    pub option_expiry_t1: f64,
    pub bond_maturity_t2: f64,
    pub strike_price: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CirSquareRootBondAndOptionReport {
    pub zcb_price_t1: f64,
    pub zcb_price_t2: f64,
    pub forward_bond_price: f64,
    pub feller_ratio: f64,
    pub is_feller_condition_satisfied: bool,
    pub critical_short_rate_r_star: f64,
    pub bond_option_price: f64,
    pub opposite_parity_option_price: f64,
}

fn cir_affine_coefficients(kappa: f64, theta: f64, sigma: f64, gamma: f64, t: f64) -> (f64, f64) {
    let exp_gamma_t = (gamma * t).exp();
    let denominator = (gamma + kappa) * (exp_gamma_t - 1.0) + 2.0 * gamma;
    let b = 2.0 * (exp_gamma_t - 1.0) / denominator;
    let a_base = 2.0 * gamma * (((kappa + gamma) * t / 2.0).exp()) / denominator;
    let a = a_base.powf(2.0 * kappa * theta / (sigma * sigma));
    (a, b)
}

fn lanczos_ln_gamma(value: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if value < 0.5 {
        std::f64::consts::PI.ln()
            - (std::f64::consts::PI * value).sin().ln()
            - lanczos_ln_gamma(1.0 - value)
    } else {
        let shifted = value - 1.0;
        let mut series = COEFFICIENTS[0];
        for (index, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
            series += coefficient / (shifted + index as f64);
        }
        let g = 7.0;
        let t = shifted + g + 0.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (shifted + 0.5) * t.ln() - t + series.ln()
    }
}

fn regularized_lower_gamma_p(a: f64, z: f64) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    if !a.is_finite() || a <= 0.0 || !z.is_finite() {
        return f64::NAN;
    }
    let log_prefactor = -z + a * z.ln() - lanczos_ln_gamma(a);
    let result = if z < a + 1.0 {
        let mut series = 1.0 / a;
        let mut term = series;
        for index in 1..=512 {
            term *= z / (a + index as f64);
            series += term;
            if term.abs() <= series.abs() * 1e-15 {
                break;
            }
        }
        (log_prefactor + series.ln()).exp()
    } else {
        const FPMIN: f64 = 1e-300;
        let mut b = z + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for index in 1..=512 {
            let index_f64 = index as f64;
            let an = -index_f64 * (index_f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 3.0e-14 {
                break;
            }
        }
        1.0 - (log_prefactor + h.max(1e-300).ln()).exp()
    };
    if result.is_finite() {
        result.clamp(0.0, 1.0)
    } else {
        result
    }
}

fn noncentral_chi_square_cdf(x: f64, degrees_of_freedom: f64, noncentrality_lambda: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let half_lambda = 0.5 * noncentrality_lambda;
    let half_x = 0.5 * x;
    let mode_j = half_lambda.floor() as usize;
    let mode_weight = if mode_j == 0 {
        (-half_lambda).exp()
    } else {
        (-half_lambda + (mode_j as f64) * half_lambda.ln() - lanczos_ln_gamma(mode_j as f64 + 1.0))
            .exp()
    };
    let mut cdf =
        mode_weight * regularized_lower_gamma_p(0.5 * degrees_of_freedom + mode_j as f64, half_x);
    if half_lambda > 0.0 {
        let mut poisson_weight = mode_weight;
        for j in (mode_j + 1)..=(mode_j + 512) {
            poisson_weight *= half_lambda / (j as f64);
            let contribution = poisson_weight
                * regularized_lower_gamma_p(0.5 * degrees_of_freedom + j as f64, half_x);
            cdf += contribution;
            if contribution.abs() < 1e-15 {
                break;
            }
        }
        poisson_weight = mode_weight;
        for j in (0..mode_j).rev() {
            poisson_weight *= ((j + 1) as f64) / half_lambda;
            let contribution = poisson_weight
                * regularized_lower_gamma_p(0.5 * degrees_of_freedom + j as f64, half_x);
            cdf += contribution;
            if poisson_weight < 1e-15 {
                break;
            }
        }
    }
    if cdf.is_finite() {
        cdf.clamp(0.0, 1.0)
    } else {
        cdf
    }
}

pub fn evaluate_cir_square_root_affine_bond_and_option(
    spec: &CirSquareRootBondAndOptionSpec,
) -> Result<CirSquareRootBondAndOptionReport, InstrumentError> {
    let finite_fields = [
        spec.mean_reversion_speed_kappa,
        spec.long_run_mean_theta,
        spec.short_rate_volatility_sigma,
        spec.initial_short_rate_r0,
        spec.option_expiry_t1,
        spec.bond_maturity_t2,
        spec.strike_price,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (0.02..=5.0).contains(&spec.mean_reversion_speed_kappa)
        && (0.002..=0.20).contains(&spec.long_run_mean_theta)
        && (0.005..=0.30).contains(&spec.short_rate_volatility_sigma)
        && (0.001..=0.25).contains(&spec.initial_short_rate_r0)
        && (0.05..=10.0).contains(&spec.option_expiry_t1)
        && (0.10..=30.0).contains(&spec.bond_maturity_t2)
        && spec.bond_maturity_t2 > spec.option_expiry_t1 + 0.05
        && (0.05..=0.999).contains(&spec.strike_price);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "CIR square-root bond and option input is invalid".into(),
        ));
    }

    let kappa = spec.mean_reversion_speed_kappa;
    let theta = spec.long_run_mean_theta;
    let sigma = spec.short_rate_volatility_sigma;
    let r0 = spec.initial_short_rate_r0;
    let t1 = spec.option_expiry_t1;
    let t2 = spec.bond_maturity_t2;
    let tau = t2 - t1;
    let gamma = (kappa * kappa + 2.0 * sigma * sigma).sqrt();
    let (a_t1, b_t1) = cir_affine_coefficients(kappa, theta, sigma, gamma, t1);
    let zcb_price_t1 = a_t1 * (-b_t1 * r0).exp();
    let (a_t2, b_t2) = cir_affine_coefficients(kappa, theta, sigma, gamma, t2);
    let zcb_price_t2 = a_t2 * (-b_t2 * r0).exp();
    let (a_tau, b_tau) = cir_affine_coefficients(kappa, theta, sigma, gamma, tau);
    let forward_bond_price = zcb_price_t2 / zcb_price_t1;
    let feller_ratio = (2.0 * kappa * theta) / (sigma * sigma);
    let is_feller_condition_satisfied = feller_ratio >= 1.0;
    let critical_short_rate_r_star = (a_tau / spec.strike_price).ln() / b_tau;

    let call_price = if critical_short_rate_r_star <= 0.0 {
        0.0
    } else {
        let degrees_of_freedom = (4.0 * kappa * theta) / (sigma * sigma);
        let phi = 2.0 * gamma / (sigma * sigma * ((gamma * t1).exp() - 1.0));
        let psi = (kappa + gamma) / (sigma * sigma);
        let x1 = 2.0 * critical_short_rate_r_star * (phi + psi + b_tau);
        let lambda1 = 2.0 * phi * phi * r0 * (gamma * t1).exp() / (phi + psi + b_tau);
        let x2 = 2.0 * critical_short_rate_r_star * (phi + psi);
        let lambda2 = 2.0 * phi * phi * r0 * (gamma * t1).exp() / (phi + psi);
        (zcb_price_t2 * noncentral_chi_square_cdf(x1, degrees_of_freedom, lambda1)
            - spec.strike_price
                * zcb_price_t1
                * noncentral_chi_square_cdf(x2, degrees_of_freedom, lambda2))
        .max(0.0)
    }
    .max((zcb_price_t2 - spec.strike_price * zcb_price_t1).max(0.0));
    let put_price = (call_price - zcb_price_t2 + spec.strike_price * zcb_price_t1).max(0.0);
    let (bond_option_price, opposite_parity_option_price) = if spec.is_call {
        (call_price, put_price)
    } else {
        (put_price, call_price)
    };
    let report = CirSquareRootBondAndOptionReport {
        zcb_price_t1,
        zcb_price_t2,
        forward_bond_price,
        feller_ratio,
        is_feller_condition_satisfied,
        critical_short_rate_r_star,
        bond_option_price,
        opposite_parity_option_price,
    };
    let numeric_fields = [
        report.zcb_price_t1,
        report.zcb_price_t2,
        report.forward_bond_price,
        report.feller_ratio,
        report.critical_short_rate_r_star,
        report.bond_option_price,
        report.opposite_parity_option_price,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "CIR square-root bond and option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FongVasicekImmunizationBoundSpec {
    pub liability_horizon_years: f64,
    pub flat_continuous_yield: f64,
    pub cash_flow_times_years: [f64; 4],
    pub cash_flow_amounts: [f64; 4],
    pub max_forward_rate_slope_change_per_year: f64,
    pub short_rate_volatility_shift_bps: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Fong-Vasicek immunization bound result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    let factor_1_bond_loading_b_a = (1.0 - (-a * tau).exp()) / a;
    let factor_2_bond_loading_b_b = (1.0 - (-b * tau).exp()) / b;

    let exp_a_t1 = (-a * t1).exp();
    let exp_b_t1 = (-b * t1).exp();
    let exp_2a_t1 = (-2.0 * a * t1).exp();
    let exp_2b_t1 = (-2.0 * b * t1).exp();
    let exp_ab_t1 = (-(a + b) * t1).exp();
    let variance_a =
        sigma * sigma / (a * a) * (t1 + 2.0 / a * exp_a_t1 - 0.5 / a * exp_2a_t1 - 1.5 / a);
    let variance_b =
        eta * eta / (b * b) * (t1 + 2.0 / b * exp_b_t1 - 0.5 / b * exp_2b_t1 - 1.5 / b);
    let variance_cross = 2.0 * rho * sigma * eta / (a * b)
        * (t1 + (exp_a_t1 - 1.0) / a + (exp_b_t1 - 1.0) / b - (exp_ab_t1 - 1.0) / (a + b));
    let convexity_drift_variance_v_t1 = (variance_a + variance_b + variance_cross).max(0.0);

    let one_minus_exp_a_tau = 1.0 - (-a * tau).exp();
    let one_minus_exp_b_tau = 1.0 - (-b * tau).exp();
    let sigma_p_sq =
        sigma * sigma / (2.0 * a.powi(3)) * one_minus_exp_a_tau.powi(2) * (1.0 - exp_2a_t1)
            + eta * eta / (2.0 * b.powi(3)) * one_minus_exp_b_tau.powi(2) * (1.0 - exp_2b_t1)
            + 2.0 * rho * sigma * eta / (a * b * (a + b))
                * one_minus_exp_a_tau
                * one_minus_exp_b_tau
                * (1.0 - exp_ab_t1);
    let forward_bond_total_volatility_sigma_p = sigma_p_sq.max(1e-16).sqrt();
    let d1 = (zcb_price_t2 / (spec.strike_price * zcb_price_t1)).ln()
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
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "G2++ two-factor Gaussian bond and option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AndersenSideniusBasuTrancheLossSpec {
    pub obligor_default_probabilities: [f64; 5],
    pub uniform_loss_given_default: f64,
    pub pairwise_asset_correlation_rho: f64,
    pub tranche_attachment_point: f64,
    pub tranche_detachment_point: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AndersenSideniusBasuTrancheLossReport {
    pub expected_portfolio_loss_fraction: f64,
    pub zero_loss_probability: f64,
    pub full_default_probability: f64,
    pub expected_tranche_loss_fraction: f64,
    pub equity_tranche_expected_loss_fraction: f64,
    pub senior_tranche_expected_loss_fraction: f64,
}

/// Evaluate recursive conditional-default loss distributions and tranche losses
/// under a one-factor Gaussian copula with midpoint quadrature integration.
pub fn evaluate_andersen_sidenius_basu_recursive_tranche_loss(
    spec: &AndersenSideniusBasuTrancheLossSpec,
) -> Result<AndersenSideniusBasuTrancheLossReport, InstrumentError> {
    let finite_and_in_range = spec
        .obligor_default_probabilities
        .iter()
        .all(|p| p.is_finite() && (0.001..=0.50).contains(p));
    let scalar_valid = spec.uniform_loss_given_default.is_finite()
        && (0.10..=1.0).contains(&spec.uniform_loss_given_default)
        && spec.pairwise_asset_correlation_rho.is_finite()
        && (0.0..=0.90).contains(&spec.pairwise_asset_correlation_rho)
        && spec.tranche_attachment_point.is_finite()
        && (0.0..=0.80).contains(&spec.tranche_attachment_point)
        && spec.tranche_detachment_point.is_finite()
        && (0.05..=1.0).contains(&spec.tranche_detachment_point)
        && spec.tranche_detachment_point > spec.tranche_attachment_point + 0.01;
    if !finite_and_in_range || !scalar_valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid Andersen-Sidenius-Basu tranche loss specification".into(),
        ));
    }

    let rho = spec.pairwise_asset_correlation_rho;
    let sqrt_rho = rho.sqrt();
    let sqrt_one_minus_rho = (1.0 - rho).max(1e-8).sqrt();
    let mut thresholds = [0.0_f64; 5];
    for (index, probability) in spec.obligor_default_probabilities.iter().enumerate() {
        thresholds[index] = ql_math::inv_norm_cdf(*probability);
    }

    let quadrature_nodes = 64_usize;
    let delta_m = 12.0 / quadrature_nodes as f64;
    let mut node_weights = [0.0_f64; 64];
    let mut weight_sum = 0.0_f64;
    for (q, weight) in node_weights.iter_mut().enumerate() {
        let m = -6.0 + (q as f64 + 0.5) * delta_m;
        *weight = (-0.5 * m * m).exp();
        weight_sum += *weight;
    }
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return Err(InstrumentError::Valuation(
            "Andersen-Sidenius-Basu quadrature weights are non-finite".into(),
        ));
    }
    for weight in &mut node_weights {
        *weight /= weight_sum;
    }

    let mut unconditional_dist = [0.0_f64; 6];
    for (q, weight) in node_weights.iter().enumerate() {
        let m = -6.0 + (q as f64 + 0.5) * delta_m;
        let mut dist = [0.0_f64; 6];
        dist[0] = 1.0;
        for (index, threshold) in thresholds.iter().enumerate() {
            let conditional_default_probability =
                ql_math::norm_cdf((*threshold - sqrt_rho * m) / sqrt_one_minus_rho);
            for k in (1..=index + 1).rev() {
                dist[k] = dist[k] * (1.0 - conditional_default_probability)
                    + dist[k - 1] * conditional_default_probability;
            }
            dist[0] *= 1.0 - conditional_default_probability;
        }
        for (k, value) in dist.iter().enumerate() {
            unconditional_dist[k] += *weight * *value;
        }
    }

    let tranche_frac = |loss: f64, attachment: f64, detachment: f64| {
        (loss - attachment).max(0.0).min(detachment - attachment) / (detachment - attachment)
    };
    let mut expected_portfolio_loss_fraction = 0.0;
    let mut expected_tranche_loss_fraction = 0.0;
    let mut equity_tranche_expected_loss_fraction = 0.0;
    let mut senior_tranche_expected_loss_fraction = 0.0;
    let equity_detachment = spec.tranche_detachment_point.min(0.20).max(0.05);
    let senior_attachment = spec.tranche_attachment_point.max(0.20).min(0.80);
    for (k, probability) in unconditional_dist.iter().enumerate() {
        let loss = k as f64 / 5.0 * spec.uniform_loss_given_default;
        expected_portfolio_loss_fraction += *probability * loss;
        expected_tranche_loss_fraction += *probability
            * tranche_frac(
                loss,
                spec.tranche_attachment_point,
                spec.tranche_detachment_point,
            );
        equity_tranche_expected_loss_fraction +=
            *probability * tranche_frac(loss, 0.0, equity_detachment);
        senior_tranche_expected_loss_fraction +=
            *probability * tranche_frac(loss, senior_attachment, 1.0);
    }

    let report = AndersenSideniusBasuTrancheLossReport {
        expected_portfolio_loss_fraction,
        zero_loss_probability: unconditional_dist[0],
        full_default_probability: unconditional_dist[5],
        expected_tranche_loss_fraction,
        equity_tranche_expected_loss_fraction,
        senior_tranche_expected_loss_fraction,
    };
    let numeric_fields = [
        report.expected_portfolio_loss_fraction,
        report.zero_loss_probability,
        report.full_default_probability,
        report.expected_tranche_loss_fraction,
        report.equity_tranche_expected_loss_fraction,
        report.senior_tranche_expected_loss_fraction,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Andersen-Sidenius-Basu tranche loss result is non-finite".into(),
        ));
    }
    Ok(report)
}
