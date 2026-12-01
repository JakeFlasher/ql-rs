use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, TapeScope, TapeVar};
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
use ql_time::Date;
use thiserror::Error;

pub mod bespoke_copula;
pub mod cdo;
pub mod cds_option;
pub use bespoke_copula::*;
pub use cdo::*;
pub use cds_option::*;

pub mod ifrs9_ecl;
pub use ifrs9_ecl::*;

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct JarrowLandoTurnbullRatingMigrationSpec<T: Real = f64> {
    pub initial_rating_index: usize,
    pub physical_generator_4x4: [[T; 4]; 4],
    pub risk_premium_multipliers: [T; 3],
    pub recovery_rate: T,
    pub risk_free_rate: T,
    pub maturity: T,
    pub base_coupon_rate: T,
    pub hy_downgrade_stepup_spread: T,
    pub counterparty_epe_notional: T,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct JarrowLandoTurnbullRatingMigrationReport<T: Real = f64> {
    pub transition_matrix_at_maturity: [[T; 4]; 4],
    pub max_row_sum_stochastic_error: T,
    pub cumulative_default_probabilities_by_rating: [T; 3],
    pub credit_spreads_bps_by_rating: [T; 3],
    pub downgrade_probability_at_maturity: T,
    pub vanilla_risky_bond_price: T,
    pub stepup_rating_sensitive_bond_price: T,
    pub stepup_clause_option_value: T,
    pub default_only_cva: T,
    pub rating_migration_adjusted_crcva: T,
}
fn mm4<T: Real>(a: &[[T; 4]; 4], b: &[[T; 4]; 4]) -> [[T; 4]; 4] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..4).fold(T::zero(), |sum, k| sum + a[i][k] * b[k][j]))
    })
}
fn solve4m<T: Real>(mut a: [[T; 4]; 4], mut b: [[T; 4]; 4]) -> [[T; 4]; 4] {
    for i in 0..4 {
        let mut p = i;
        for r in i + 1..4 {
            if a[r][i].abs().val() > a[p][i].abs().val() {
                p = r;
            }
        }
        a.swap(i, p);
        b.swap(i, p);
        let d = a[i][i];
        assert!(
            d.val().is_finite() && d.val() != 0.0,
            "singular Padé denominator"
        );
        for value in a[i][i..].iter_mut() {
            *value /= d;
        }
        for value in b[i].iter_mut() {
            *value /= d;
        }
        let pivot_a = a[i];
        let pivot_b = b[i];
        for (r, (a_row, b_row)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
            if r != i {
                let f = a_row[i];
                for (a_value, pivot_value) in a_row[i..].iter_mut().zip(pivot_a[i..].iter()) {
                    *a_value -= f * *pivot_value;
                }
                for (b_value, pivot_value) in b_row.iter_mut().zip(pivot_b.iter()) {
                    *b_value -= f * *pivot_value;
                }
            }
        }
    }
    b
}
/// Validate a finite conservative physical generator before valuation.
pub fn try_evaluate_jlt_rating_migration_and_crcva<T: Real>(
    s: &JarrowLandoTurnbullRatingMigrationSpec<T>,
) -> Result<JarrowLandoTurnbullRatingMigrationReport<T>, &'static str> {
    if s.initial_rating_index >= 3
        || s.maturity.val() < 0.0
        || !s.maturity.all_lanes_finite()
        || !s.risk_free_rate.all_lanes_finite()
        || !s.recovery_rate.all_lanes_finite()
        || !(0.0..=1.0).contains(&s.recovery_rate.val())
        || !s.base_coupon_rate.all_lanes_finite()
        || !s.hy_downgrade_stepup_spread.all_lanes_finite()
        || !s.counterparty_epe_notional.all_lanes_finite()
        || s.risk_premium_multipliers
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
    {
        return Err("invalid migration inputs");
    }
    for (i, row) in s.physical_generator_4x4.iter().enumerate() {
        if row.iter().any(|x| !x.all_lanes_finite())
            || row.iter().enumerate().any(|(j, x)| i != j && x.val() < 0.0)
        {
            return Err("invalid migration generator");
        }
        let scale = row.iter().map(|x| x.val().abs()).fold(1.0, f64::max);
        if row.iter().map(|x| x.val() / scale).sum::<f64>().abs() > 64.0 * f64::EPSILON
            || (i == 3 && row.iter().any(|x| x.val() != 0.0))
        {
            return Err("migration generator must be conservative with absorbing default");
        }
        if i < 3
            && (row
                .iter()
                .any(|x| !(x.val() * s.risk_premium_multipliers[i].val()).is_finite())
                || !row
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, x)| x.val() * s.risk_premium_multipliers[i].val())
                    .sum::<f64>()
                    .is_finite())
        {
            return Err("unrepresentable risk-neutral generator");
        }
    }
    let out = evaluate_jlt_rating_migration_and_crcva(s);
    if out
        .transition_matrix_at_maturity
        .iter()
        .flatten()
        .chain(&out.cumulative_default_probabilities_by_rating)
        .chain(&out.credit_spreads_bps_by_rating)
        .chain(&[
            out.max_row_sum_stochastic_error,
            out.downgrade_probability_at_maturity,
            out.vanilla_risky_bond_price,
            out.stepup_rating_sensitive_bond_price,
            out.stepup_clause_option_value,
            out.default_only_cva,
            out.rating_migration_adjusted_crcva,
        ])
        .any(|x| !x.all_lanes_finite())
    {
        Err("non-finite migration valuation")
    } else {
        Ok(out)
    }
}

pub fn evaluate_jlt_rating_migration_and_crcva<T: Real>(
    s: &JarrowLandoTurnbullRatingMigrationSpec<T>,
) -> JarrowLandoTurnbullRatingMigrationReport<T> {
    let mut q = [[T::zero(); 4]; 4];
    for i in 0..3 {
        let mut sm = T::zero();
        for j in 0..4 {
            if j != i {
                q[i][j] = s.physical_generator_4x4[i][j] * s.risk_premium_multipliers[i.min(2)];
                sm += q[i][j];
            }
        }
        q[i][i] = -sm;
    }
    let max_q = q
        .iter()
        .flatten()
        .map(|x| x.val().abs())
        .fold(0.0, f64::max);
    let norm_scaled = if max_q == 0.0 {
        0.0
    } else {
        q.iter()
            .map(|row| row.iter().map(|x| x.val().abs() / max_q).sum::<f64>())
            .fold(0.0, f64::max)
    };
    // Keep the established four squarings in the ordinary domain; the [6/6]
    // Padé approximation is used only within ||A||_infinity <= 1/2.
    let squarings = if max_q == 0.0 || s.maturity.val() == 0.0 {
        4
    } else {
        (max_q.log2() + norm_scaled.log2() + s.maturity.val().abs().log2() + 1.0)
            .ceil()
            .max(4.0) as i32
    };
    let a: [[T; 4]; 4] = if squarings <= 1022
        && s.maturity.val().abs() / 2.0_f64.powi(squarings) >= f64::MIN_POSITIVE
    {
        let scale = s.maturity / T::from_f64(2.0_f64.powi(squarings));
        std::array::from_fn(|i| std::array::from_fn(|j| q[i][j] * scale))
    } else {
        let q_shift = squarings.min(max_q.log2().max(0.0) as i32);
        let down = |mut x: T, mut shift: i32| {
            while shift > 0 {
                let part = shift.min(1022);
                x = x / 2.0_f64.powi(part);
                shift -= part;
            }
            x
        };
        let time = down(s.maturity, squarings - q_shift);
        std::array::from_fn(|i| std::array::from_fn(|j| down(q[i][j], q_shift) * time))
    };
    let id: [[T; 4]; 4] =
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { T::one() } else { T::zero() }));
    let a2 = mm4(&a, &a);
    let a4 = mm4(&a2, &a2);
    let a6 = mm4(&a4, &a2);
    let c0 = T::one();
    let c1 = T::from_f64(0.5);
    let c2 = T::from_f64(5.0 / 44.0);
    let c3 = T::from_f64(1.0 / 66.0);
    let c4 = T::from_f64(1.0 / 792.0);
    let c5 = T::from_f64(1.0 / 15840.0);
    let c6 = T::from_f64(1.0 / 665280.0);
    let poly: [[T; 4]; 4] = std::array::from_fn(|i| {
        std::array::from_fn(|j| c1 * id[i][j] + c3 * a2[i][j] + c5 * a4[i][j])
    });
    let v: [[T; 4]; 4] = std::array::from_fn(|i| {
        std::array::from_fn(|j| c0 * id[i][j] + c2 * a2[i][j] + c4 * a4[i][j] + c6 * a6[i][j])
    });
    let u = mm4(&a, &poly);
    let vm: [[T; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| v[i][j] - u[i][j]));
    let vp: [[T; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| v[i][j] + u[i][j]));
    let mut p = solve4m(vm, vp);
    for _ in 0..squarings {
        p = mm4(&p, &p);
    }
    let mut err = T::zero();
    for row in &p {
        let rs = row
            .iter()
            .copied()
            .fold(T::zero(), |sum, value| sum + value);
        err = err.max_val((rs - T::one()).abs());
    }
    let mut def = [T::zero(); 3];
    let mut spr = [T::zero(); 3];
    let lgd = T::one() - s.recovery_rate;
    for i in 0..3 {
        def[i] = p[i][3].max_val(T::zero());
        spr[i] = -T::from_f64(1e4) / s.maturity.max_val(T::from_f64(1e-12))
            * (T::one() - lgd * def[i]).max_val(T::from_f64(1e-12)).ln();
    }
    let i0 = s.initial_rating_index.min(2);
    let mut down = T::zero();
    for value in p[i0].iter().take(3).skip(i0 + 1) {
        down += *value;
    }
    let disc = (-s.risk_free_rate * s.maturity).exp();
    let van = disc
        * ((T::one() - def[i0]) * (T::one() + s.base_coupon_rate * s.maturity)
            + s.recovery_rate * def[i0]);
    let step = van + disc * p[i0][2] * s.hy_downgrade_stepup_spread * s.maturity;
    let epe_lgd = s.counterparty_epe_notional * lgd;
    let cva = epe_lgd * def[i0] * disc;
    let mig = cva + epe_lgd * down * disc;
    JarrowLandoTurnbullRatingMigrationReport {
        transition_matrix_at_maturity: p,
        max_row_sum_stochastic_error: err,
        cumulative_default_probabilities_by_rating: def,
        credit_spreads_bps_by_rating: spr,
        downgrade_probability_at_maturity: down,
        vanilla_risky_bond_price: van,
        stepup_rating_sensitive_bond_price: step,
        stepup_clause_option_value: (step - van).max_val(T::zero()),
        default_only_cva: cva,
        rating_migration_adjusted_crcva: mig,
    }
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum CreditError {
    #[error("invalid credit curve input")]
    InvalidInput,
    #[error("credit bootstrap solver failed: {0}")]
    Solver(String),
    #[error("CDS risky annuity is zero")]
    ZeroRiskyAnnuity,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SurvivalProbabilityCurve<T: Real = f64> {
    pub reference_date: Date,
    pub pillar_times: Vec<f64>,
    pub hazard_rates: Vec<T>,
}
impl<T: Real> SurvivalProbabilityCurve<T> {
    pub fn new(reference_date: Date, pillar_times: Vec<f64>, hazard_rates: Vec<T>) -> Self {
        Self::try_new(reference_date, pillar_times, hazard_rates)
            .expect("valid survival probability curve nodes")
    }
    pub fn try_new(
        reference_date: Date,
        pillar_times: Vec<f64>,
        hazard_rates: Vec<T>,
    ) -> Result<Self, CreditError> {
        let c = Self {
            reference_date,
            pillar_times,
            hazard_rates,
        };
        c.validate_nodes()?;
        Ok(c)
    }
    pub(crate) fn validate_nodes(&self) -> Result<(), CreditError> {
        if self.pillar_times.is_empty()
            || self.pillar_times.len() != self.hazard_rates.len()
            || !self.pillar_times.iter().all(|t| t.is_finite() && *t > 0.0)
            || !self.pillar_times.windows(2).all(|w| w[1] > w[0])
            || self
                .hazard_rates
                .iter()
                .any(|h| !h.all_lanes_finite() || h.val() < 0.0)
        {
            return Err(CreditError::InvalidInput);
        }
        Ok(())
    }
    pub fn hazard_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n_pillars = self.pillar_times.len().min(self.hazard_rates.len());
        let Some(last) = n_pillars.checked_sub(1) else {
            return T::zero();
        };
        let i = self.pillar_times[..n_pillars]
            .partition_point(|x| *x < t)
            .min(last);
        self.hazard_rates[i]
    }
    pub fn survival_probability(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= 0.0 {
            return T::one();
        }
        let n_pillars = self.pillar_times.len().min(self.hazard_rates.len());
        if n_pillars == 0 {
            return T::one();
        }
        let mut acc = T::zero();
        let mut left = 0.0;
        for (i, &right) in self.pillar_times[..n_pillars].iter().enumerate() {
            if t <= right {
                acc += self.hazard_rates[i] * (t - left);
                return (-acc).exp();
            }
            acc += self.hazard_rates[i] * (right - left);
            left = right;
        }
        if let Some(&tail_rate) = self.hazard_rates.get(n_pillars - 1) {
            acc += tail_rate * (t - left);
        }
        (-acc).exp()
    }
    pub fn default_probability(&self, t1: f64, t2: f64) -> T {
        if t1.is_nan() || t2.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let lo = t1.min(t2).max(0.0);
        let hi = t1.max(t2).max(0.0);
        if lo == hi {
            return T::zero();
        }
        let p = self.survival_probability(lo) * self.conditional_default_probability(lo, hi);
        if t1 > t2 { -p } else { p }
    }

    /// Conditional probability of default in (from,to], given survival at from
    /// on this curve's clock. Integrates only the incremental hazard, including
    /// when survival to the earlier date underflows.
    pub fn conditional_default_probability(&self, lo: f64, hi: f64) -> T {
        if lo < 0. || hi < lo || lo.is_nan() || hi.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if hi == lo {
            return T::zero();
        }
        let n = self.pillar_times.len().min(self.hazard_rates.len());
        let mut increment = T::zero();
        let mut left = lo;
        for (i, &right) in self.pillar_times[..n].iter().enumerate() {
            if right > left {
                let end = right.min(hi);
                increment += self.hazard_rates[i] * (end - left);
                left = end;
                if left == hi {
                    break;
                }
            }
        }
        if left < hi && n > 0 {
            increment += self.hazard_rates[n - 1] * (hi - left);
        }
        -(-increment).exp_m1()
    }
    pub fn to_ad<S: Real>(&self, nodes: &[S]) -> SurvivalProbabilityCurve<S> {
        SurvivalProbabilityCurve::new(
            self.reference_date,
            self.pillar_times.clone(),
            nodes.to_vec(),
        )
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProtectionSide {
    Buyer,
    Seller,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CreditDefaultSwap {
    pub side: ProtectionSide,
    pub notional: f64,
    pub running_spread: f64,
    pub recovery_rate: f64,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct CdsValuation<T: Real> {
    pub protection_leg_npv: T,
    pub premium_leg_npv: T,
    pub accrual_on_default_npv: T,
    pub risky_annuity: T,
    pub npv: T,
    pub fair_spread: T,
}

/// Merge adjacent integration nodes that are indistinguishable at their local
/// ULP scale.  Exact-bit deduplication leaves tiny cancellation intervals when
/// two independently built curves carry mathematically identical knots.
fn merge_knots(knots: &mut Vec<f64>) {
    if knots.len() < 2 {
        return;
    }
    let mut write = 1usize;
    for read in 1..knots.len() {
        let prev = knots[write - 1];
        let cur = knots[read];
        let tol = 8.0 * f64::EPSILON * prev.abs().max(cur.abs()).max(1.0);
        if cur - prev > tol {
            knots[write] = cur;
            write += 1;
        }
    }
    knots.truncate(write);
}

fn interval_terms_from_values<T: Real>(
    values: [T; 5],
    a: f64,
    b: f64,
    coupon_start: f64,
) -> (T, T) {
    let [p0, p1, q0, q1, hh] = values;
    // A finite subnormal discount need not have a representable reciprocal.
    let fh = if (p0.val() - p1.val()).abs() <= 0.5 * p1.val() {
        ((p0 - p1) / p1).ln_1p()
    } else {
        p0.ln() - p1.ln()
    };
    let x = fh + hh;
    let du = b - a;
    let tau0 = a - coupon_start;
    if x.val().abs() < 1e-4 {
        let hh_p0_q0 = hh * p0 * q0;
        let x2 = x * x;
        let x3 = x2 * x;
        let poly3 = T::one() - x * 0.5 + x2 / 6.0 - x3 / 24.0;
        let h = hh_p0_q0 * (poly3 + x.powf(4.0) / 120.0);
        let aod = hh_p0_q0
            * (T::from_f64(tau0) * poly3
                + T::from_f64(du) * (T::from_f64(0.5) - x / 3.0 + x2 / 8.0 - x3 / 30.0));
        (h, aod)
    } else {
        let hh_over_x = hh / x;
        let p1_q1 = p1 * q1;
        let dpq = p0 * q0 - p1_q1;
        let h = hh_over_x * dpq;
        let aod = hh_over_x * (T::from_f64(du) * (dpq / x - p1_q1) + T::from_f64(tau0) * dpq);
        (h, aod)
    }
}

pub struct IsdaCdsEngine;
impl IsdaCdsEngine {
    /// Checked CDS valuation.  The legacy [`price`](Self::price) adapter below
    /// retains its infallible DTO API, while callers that need to distinguish a
    /// zero-annuity contract can use this typed entry point.
    pub fn try_price<T: Real>(
        cds: &CreditDefaultSwap,
        discount: &impl YieldTermStructure<T>,
        credit: &SurvivalProbabilityCurve<T>,
    ) -> Result<CdsValuation<T>, CreditError> {
        if !cds.notional.is_finite()
            || cds.notional <= 0.0
            || !cds.running_spread.is_finite()
            || !cds.recovery_rate.is_finite()
            || !(0.0..1.0).contains(&cds.recovery_rate)
            || cds
                .payment_times
                .iter()
                .any(|t| !t.is_finite() || *t <= 0.0)
            || cds.payment_times.windows(2).any(|w| w[1] <= w[0])
            || cds.accrual_fractions.len() > cds.payment_times.len()
            || cds
                .accrual_fractions
                .iter()
                .any(|a| !a.is_finite() || *a < 0.0)
        {
            return Err(CreditError::InvalidInput);
        }
        // Build one deterministic mesh per coupon.  The discount curve may
        // have interior slope knots that are not credit pillars; omitting them
        // integrates the wrong forward rate.  Coupon endpoints remain the
        // contractual payment dates and are not manufactured by this union.
        let mut integration_knots = discount
            .integration_knots()
            .iter()
            .copied()
            .filter(|x| x.is_finite() && *x > 0.0)
            .collect::<Vec<_>>();
        integration_knots.extend(
            credit
                .pillar_times
                .iter()
                .copied()
                .filter(|x| x.is_finite() && *x > 0.0),
        );
        integration_knots.sort_by(f64::total_cmp);
        merge_knots(&mut integration_knots);

        let mut unit_protection = T::zero();
        let mut unit_aod = T::zero();
        let mut unit_premium = T::zero();
        let mut prev = 0.0;
        let one_minus_rec = T::from_f64(1.0 - cds.recovery_rate);
        for (j, &end) in cds.payment_times.iter().enumerate() {
            let alpha = cds.accrual_fractions.get(j).copied().unwrap_or(end - prev);
            let period_len = (end - prev).max(1e-12);
            let accrual_scale = alpha / period_len;
            let mut mesh = integration_knots
                .iter()
                .copied()
                .filter(|x| *x > prev && *x < end)
                .collect::<Vec<_>>();
            mesh.push(end);
            mesh.sort_by(f64::total_cmp);
            merge_knots(&mut mesh);
            let mut left = prev;
            for right in mesh {
                if right <= left {
                    continue;
                }
                let q0 = credit.survival_probability(left);
                let q1 = credit.survival_probability(right);
                let p0 = discount.discount_factor(left);
                let p1 = discount.discount_factor(right);
                let mid = left + 0.5 * (right - left);
                let hazard = credit.hazard_rate(mid);
                if !q0.all_lanes_finite()
                    || !q1.all_lanes_finite()
                    || !p0.all_lanes_finite()
                    || !p1.all_lanes_finite()
                    || !hazard.all_lanes_finite()
                {
                    return Err(CreditError::InvalidInput);
                }
                let hh = hazard * T::from_f64(right - left);
                let (pr, ao) = interval_terms_from_values([p0, p1, q0, q1, hh], left, right, prev);
                unit_protection += one_minus_rec * pr;
                unit_aod += T::from_f64(accrual_scale) * ao;
                left = right;
            }
            let payment = discount.discount_factor(end) * credit.survival_probability(end);
            unit_premium += T::from_f64(alpha) * payment;
            prev = end;
        }
        let unit_risky_annuity = unit_premium + unit_aod;
        if !unit_risky_annuity.val().is_finite() || unit_risky_annuity.val() == 0.0 {
            return Err(CreditError::ZeroRiskyAnnuity);
        }
        let notional = T::from_f64(cds.notional);
        let spread = T::from_f64(cds.running_spread);
        let protection = notional * unit_protection;
        let premium = notional * spread * unit_premium;
        let aod = notional * spread * unit_aod;
        let fair_spread = unit_protection / unit_risky_annuity;
        let net = protection - premium - aod;
        let npv = if cds.side == ProtectionSide::Buyer {
            net
        } else {
            -net
        };
        Ok(CdsValuation {
            protection_leg_npv: protection,
            premium_leg_npv: premium,
            accrual_on_default_npv: aod,
            risky_annuity: unit_risky_annuity,
            npv,
            fair_spread,
        })
    }

    pub fn price<T: Real>(
        cds: &CreditDefaultSwap,
        discount: &impl YieldTermStructure<T>,
        credit: &SurvivalProbabilityCurve<T>,
    ) -> CdsValuation<T> {
        match Self::try_price(cds, discount, credit) {
            Ok(value) => value,
            Err(CreditError::ZeroRiskyAnnuity) => CdsValuation {
                protection_leg_npv: T::zero(),
                premium_leg_npv: T::zero(),
                accrual_on_default_npv: T::zero(),
                risky_annuity: T::zero(),
                npv: T::zero(),
                fair_spread: T::from_f64(f64::NAN),
            },
            Err(_) => CdsValuation {
                protection_leg_npv: T::from_f64(f64::NAN),
                premium_leg_npv: T::from_f64(f64::NAN),
                accrual_on_default_npv: T::from_f64(f64::NAN),
                risky_annuity: T::from_f64(f64::NAN),
                npv: T::from_f64(f64::NAN),
                fair_spread: T::from_f64(f64::NAN),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdsQuote {
    pub maturity_years: f64,
    pub par_spread: f64,
}

fn benchmark_cds(quote: CdsQuote, recovery_rate: f64) -> CreditDefaultSwap {
    let n = (quote.maturity_years * 4.0).round() as usize;
    CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        running_spread: quote.par_spread,
        recovery_rate,
        payment_times: (1..=n).map(|i| i as f64 / 4.0).collect(),
        accrual_fractions: vec![0.25; n],
    }
}

impl SurvivalProbabilityCurve<f64> {
    /// Sequentially bootstrap piecewise-constant hazard rates from par CDS
    /// quotes.  This deliberately only performs the one-dimensional solves;
    /// the calibrated wrapper below adds the cached IFT Jacobian.
    pub fn bootstrap_quotes(
        reference_date: Date,
        discount: ql_curves::DiscountCurve<f64>,
        recovery_rate: f64,
        quotes: &[CdsQuote],
    ) -> Result<Self, CreditError> {
        if !recovery_rate.is_finite()
            || !(0.0..1.0).contains(&recovery_rate)
            || quotes.is_empty()
            || quotes.iter().any(|q| {
                !q.maturity_years.is_finite()
                    || !q.par_spread.is_finite()
                    || q.maturity_years <= 0.0
                    || q.par_spread <= 0.0
            })
            || quotes
                .windows(2)
                .any(|w| w[1].maturity_years <= w[0].maturity_years)
        {
            return Err(CreditError::InvalidInput);
        }
        let times: Vec<f64> = quotes.iter().map(|q| q.maturity_years).collect();
        let mut trial_curve = SurvivalProbabilityCurve::try_new(
            reference_date,
            times.clone(),
            vec![0.01; times.len()],
        )?;
        let mut hazards = vec![0.01; times.len()];
        for k in 0..times.len() {
            let quote = quotes[k];
            let cds = benchmark_cds(quote, recovery_rate);
            let mut f = |lambda: f64| {
                trial_curve.hazard_rates[k] = lambda.max(1e-12);
                IsdaCdsEngine::price(&cds, &discount, &trial_curve).npv
            };
            let root = brent_solve(&mut f, 1e-10, 5.0, 1e-15, 300)
                .map_err(|e| CreditError::Solver(e.to_string()))?;
            let mut best = root;
            let mut best_abs = f(root).abs();
            for bits in [root.to_bits().saturating_sub(1), root.to_bits() + 1] {
                let candidate = f64::from_bits(bits);
                if candidate > 1e-10 && candidate < 5.0 {
                    let abs = f(candidate).abs();
                    if abs < best_abs {
                        best = candidate;
                        best_abs = abs;
                    }
                }
            }
            hazards[k] = best;
            drop(f);
            trial_curve.hazard_rates[k] = best;
        }
        Self::try_new(reference_date, times, hazards)
    }
}

#[derive(Clone, Debug)]
pub struct CalibratedCreditCurve {
    pub curve: SurvivalProbabilityCurve<f64>,
    pub quotes: Vec<CdsQuote>,
    pub sensitivity: DMatrix<f64>,
    pub discount: ql_curves::DiscountCurve<f64>,
    pub recovery_rate: f64,
}
impl CalibratedCreditCurve {
    pub fn bootstrap(
        reference_date: Date,
        discount: ql_curves::DiscountCurve<f64>,
        recovery_rate: f64,
        quotes: &[CdsQuote],
    ) -> Result<Self, CreditError> {
        let curve = SurvivalProbabilityCurve::bootstrap_quotes(
            reference_date,
            discount.clone(),
            recovery_rate,
            quotes,
        )?;
        let times = &curve.pillar_times;
        let hazards = &curve.hazard_rates;
        let m = quotes.len();
        let cds_quotes: Vec<_> = quotes
            .iter()
            .copied()
            .map(|quote| benchmark_cds(quote, recovery_rate))
            .collect();
        let dcurve = discount.to_ad_curve(
            &discount
                .discounts
                .iter()
                .map(|&x| ql_ad::Dual::<1>::from_value(x))
                .collect::<Vec<_>>(),
        );
        let mut jl = DMatrix::zeros(m, m);
        let mut js = DMatrix::zeros(m, m);
        let ad_hazards = hazards
            .iter()
            .copied()
            .map(ql_ad::Dual::<1>::from_value)
            .collect();
        let mut hcurve = SurvivalProbabilityCurve::new(reference_date, times.clone(), ad_hazards);
        for j in 0..m {
            hcurve.hazard_rates[j].d[0] = 1.0;
            for i in j..m {
                let v = IsdaCdsEngine::price(&cds_quotes[i], &dcurve, &hcurve);
                jl[(i, j)] = v.npv.d[0];
                if i == j {
                    js[(i, i)] = -v.risky_annuity.val();
                }
            }
            hcurve.hazard_rates[j].d[0] = 0.0;
        }
        let sens = jl
            .lu()
            .solve(&(-js))
            .ok_or_else(|| CreditError::Solver("singular credit IFT Jacobian".into()))?;
        Ok(Self {
            curve,
            quotes: quotes.to_vec(),
            sensitivity: sens,
            discount,
            recovery_rate,
        })
    }
    pub fn value_and_par_cs01<F>(&self, f: F) -> (f64, Vec<f64>)
    where
        F: FnOnce(&SurvivalProbabilityCurve<TapeVar<f64>>) -> TapeVar<f64>,
    {
        let guard = TapeScope::guard_with_capacity(16_384);
        let vars: Vec<_> = self
            .curve
            .hazard_rates
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let c = self.curve.to_ad(&vars);
        let out = f(&c);
        let adj = TapeScope::gradient_from(out);
        let g: Vec<f64> = vars.iter().map(|v| adj.gradient(*v)).collect();
        let _ = guard.stop();
        let q = self.sensitivity.transpose() * DVector::from_vec(g);
        (out.val, q.iter().copied().collect())
    }

    /// Price a portfolio of CDSs and map its hazard-rate adjoint to par
    /// quote CS01s.  Unlike the fully generic closure API above, this path
    /// shares every survival-curve node across the portfolio.  It is still a
    /// single reverse tape pass, but avoids rebuilding the same piecewise
    /// hazard integration once for every trade.
    pub fn value_and_par_cs01_portfolio<D>(
        &self,
        portfolio: &[CreditDefaultSwap],
        discount: &D,
    ) -> (f64, Vec<f64>)
    where
        D: YieldTermStructure<f64>,
    {
        let mut times = vec![0.0];
        for cds in portfolio {
            let mut prev = 0.0;
            for &end in &cds.payment_times {
                times.push(end);
                times.extend(
                    self.curve
                        .pillar_times
                        .iter()
                        .copied()
                        .filter(|&x| x > prev && x < end),
                );
                prev = end;
            }
        }
        times.sort_by(f64::total_cmp);
        times.dedup_by(|a, b| (*a - *b).abs() < 1e-14);

        let guard = TapeScope::guard_with_capacity(16_384);
        let n_pillars = self
            .curve
            .pillar_times
            .len()
            .min(self.curve.hazard_rates.len());
        let vars: Vec<_> = self
            .curve
            .hazard_rates
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let mut q_cache = Vec::with_capacity(times.len());
        let mut pillar_idx = 0usize;
        let mut left = 0.0;
        let mut acc_pillars = TapeVar::from_f64(0.0);
        for &t in &times {
            if n_pillars == 0 {
                q_cache.push(TapeVar::from_f64(1.0));
                continue;
            }
            let mut advanced = false;
            while pillar_idx < n_pillars && self.curve.pillar_times[pillar_idx] <= t {
                let right = self.curve.pillar_times[pillar_idx];
                acc_pillars += vars[pillar_idx] * (right - left);
                left = right;
                pillar_idx += 1;
                advanced = true;
            }
            let mut acc = acc_pillars;
            if pillar_idx < n_pillars && (t > left || !advanced) {
                acc += vars[pillar_idx] * (t - left);
            } else if t > left {
                acc += vars[n_pillars - 1] * (t - left);
            }
            q_cache.push((-acc).exp());
        }
        let lookup = |t: f64| -> TapeVar<f64> {
            times
                .binary_search_by(|x| x.total_cmp(&t))
                .ok()
                .and_then(|i| q_cache.get(i).copied())
                .unwrap_or_else(TapeVar::zero)
        };

        // The common institutional CDS strip is a regular schedule starting
        // at time zero.  Build cumulative unit protection, accrual-on-default
        // and premium sums once for that grid; every trade then becomes a
        // handful of scalar tape operations instead of replaying all coupon
        // intervals.  Irregular schedules use the general path below.
        let regular_dt = portfolio.first().and_then(|cds| {
            let dt = cds.payment_times.first().copied()?;
            let regular = portfolio.iter().all(|trade| {
                trade.payment_times.iter().enumerate().all(|(i, &t)| {
                    (t - (i as f64 + 1.0) * dt).abs() < 1e-12
                        && (trade.accrual_fractions.get(i).copied().unwrap_or(dt) - dt).abs()
                            < 1e-12
                })
            });
            regular.then_some(dt)
        });
        if let Some(dt) = regular_dt {
            let max_n = portfolio
                .iter()
                .map(|trade| trade.payment_times.len())
                .max()
                .unwrap_or(0);
            let mut prot = vec![TapeVar::from_f64(0.0); max_n + 1];
            let mut aod = vec![TapeVar::from_f64(0.0); max_n + 1];
            let mut prem = vec![TapeVar::from_f64(0.0); max_n + 1];
            let mut q0 = lookup(0.0);
            let mut p0 = discount.discount_factor(0.0);
            let mut pillar_idx = 0usize;
            for n in 0..max_n {
                let prev = n as f64 * dt;
                let end = (n as f64 + 1.0) * dt;
                while pillar_idx < n_pillars && self.curve.pillar_times[pillar_idx] <= prev {
                    pillar_idx += 1;
                }
                let mut a = prev;
                let mut protection = TapeVar::from_f64(0.0);
                let mut accrual = TapeVar::from_f64(0.0);
                while a < end {
                    let segment = pillar_idx.min(n_pillars.saturating_sub(1));
                    let next = self
                        .curve
                        .pillar_times
                        .get(pillar_idx)
                        .copied()
                        .filter(|_| n_pillars > 0);
                    let b = next.filter(|&x| x < end).unwrap_or(end);
                    let q1 = lookup(b);
                    let p1 = discount.discount_factor(b);
                    let hh = vars.get(segment).copied().unwrap_or_else(TapeVar::zero) * (b - a);
                    let (pr, ao) = interval_terms_from_values(
                        [TapeVar::from_f64(p0), TapeVar::from_f64(p1), q0, q1, hh],
                        a,
                        b,
                        prev,
                    );
                    protection += pr;
                    accrual += ao;
                    p0 = p1;
                    q0 = q1;
                    a = b;
                    if next == Some(b) {
                        pillar_idx += 1;
                    }
                }
                let p_end = TapeVar::from_f64(p0);
                prem[n + 1] = prem[n] + dt * p_end * q0;
                prot[n + 1] = prot[n] + protection;
                aod[n + 1] = aod[n] + accrual;
            }
            let mut total = TapeVar::from_f64(0.0);
            for cds in portfolio {
                let n = cds.payment_times.len();
                let net = TapeVar::from_f64(cds.notional)
                    * (TapeVar::from_f64(1.0 - cds.recovery_rate) * prot[n]
                        - TapeVar::from_f64(cds.running_spread) * (prem[n] + aod[n]));
                total += if cds.side == ProtectionSide::Buyer {
                    net
                } else {
                    -net
                };
            }
            let adj = TapeScope::gradient_from(total);
            let gradient: Vec<f64> = vars.iter().map(|v| adj.gradient(*v)).collect();
            let _ = guard.stop();
            let q = self.sensitivity.transpose() * DVector::from_vec(gradient);
            return (total.val, q.iter().copied().collect());
        }

        let q0_init = lookup(0.0);
        let p0_init = discount.discount_factor(0.0);
        let mut total = TapeVar::from_f64(0.0);
        for cds in portfolio {
            let mut protection_unit = TapeVar::from_f64(0.0);
            let mut aod_unit = TapeVar::from_f64(0.0);
            let mut premium_unit = TapeVar::from_f64(0.0);
            let mut prev = 0.0;
            let mut q0 = q0_init;
            let mut p0 = p0_init;
            let one_minus_rec = TapeVar::from_f64(1.0 - cds.recovery_rate);
            let mut pillar_idx = 0usize;
            for (j, &end) in cds.payment_times.iter().enumerate() {
                let alpha = cds.accrual_fractions.get(j).copied().unwrap_or(end - prev);
                let scale = alpha / (end - prev).max(1e-12);
                let spread_scale = TapeVar::from_f64(cds.running_spread * scale);
                while pillar_idx < n_pillars && self.curve.pillar_times[pillar_idx] <= prev {
                    pillar_idx += 1;
                }
                let mut a = prev;
                while a < end {
                    let segment = pillar_idx.min(n_pillars.saturating_sub(1));
                    let next = self
                        .curve
                        .pillar_times
                        .get(pillar_idx)
                        .copied()
                        .filter(|_| n_pillars > 0);
                    let b = next.filter(|&x| x < end).unwrap_or(end);
                    let q1 = lookup(b);
                    let p1 = discount.discount_factor(b);
                    let hh = vars.get(segment).copied().unwrap_or_else(TapeVar::zero) * (b - a);
                    let (pr, ao) = interval_terms_from_values(
                        [TapeVar::from_f64(p0), TapeVar::from_f64(p1), q0, q1, hh],
                        a,
                        b,
                        prev,
                    );
                    protection_unit += one_minus_rec * pr;
                    aod_unit += spread_scale * ao;
                    p0 = p1;
                    q0 = q1;
                    a = b;
                    if next == Some(b) {
                        pillar_idx += 1;
                    }
                }
                premium_unit += cds.running_spread * alpha * p0 * q0;
                prev = end;
            }
            let net = TapeVar::from_f64(cds.notional) * (protection_unit - premium_unit - aod_unit);
            total += if cds.side == ProtectionSide::Buyer {
                net
            } else {
                -net
            };
        }
        let adj = TapeScope::gradient_from(total);
        let gradient: Vec<f64> = vars.iter().map(|v| adj.gradient(*v)).collect();
        let _ = guard.stop();
        let q = self.sensitivity.transpose() * DVector::from_vec(gradient);
        (total.val, q.iter().copied().collect())
    }
    pub fn jump_to_default(cds: &CreditDefaultSwap, current_npv: f64) -> f64 {
        let sign = if cds.side == ProtectionSide::Buyer {
            1.
        } else {
            -1.
        };
        sign * cds.notional * (1. - cds.recovery_rate) - current_npv
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BlackCoxStructuralSpec<T: Real = f64> {
    pub asset_value: T,
    pub debt_face_value: T,
    pub default_barrier: T,
    pub barrier_growth_rate: T,
    pub asset_vol: T,
    pub risk_free_rate: T,
    pub asset_payout_rate: T,
    pub maturity: T,
    pub recovery_rate: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StructuralCreditReport<T: Real> {
    pub equity_value: T,
    pub equity_vol: T,
    pub merton_distance_to_default: T,
    pub merton_survival_prob: T,
    pub merton_credit_spread: T,
    pub black_cox_survival_prob: T,
    pub black_cox_cds_spread: T,
}

pub fn analyze_structural_credit_black_cox<T: Real>(
    spec: &BlackCoxStructuralSpec<T>,
) -> StructuralCreditReport<T> {
    let v0 = spec.asset_value.max_val(T::from_f64(1e-8));
    let d_face = spec.debt_face_value.max_val(T::from_f64(1e-8));
    let t = spec.maturity.max_val(T::from_f64(1e-6));
    let sig = spec.asset_vol.max_val(T::from_f64(1e-6));
    let st = sig * t.sqrt();
    let r = spec.risk_free_rate;
    let q = spec.asset_payout_rate;

    let d1 = ((v0 / d_face).ln() + (r - q + sig * sig * 0.5) * t) / st;
    let d2 = d1 - st;
    let v_disc = v0 * (-q * t).exp();
    let d_disc = d_face * (-r * t).exp();
    let v_disc_nd1 = v_disc * d1.norm_cdf();
    let eq_val = (v_disc_nd1 - d_disc * d2.norm_cdf()).max_val(T::from_f64(1e-8));
    let eq_vol = sig * v_disc_nd1 / eq_val;
    let debt_val = (v_disc - eq_val).max_val(T::from_f64(1e-8));
    let merton_surv = d2.norm_cdf();
    let merton_spread = -(debt_val / d_disc).min_val(T::one()).ln() / t;

    let b0 = spec.default_barrier.max_val(T::from_f64(1e-8));
    let bc_surv = if b0.val() >= v0.val() {
        T::from_f64(1e-8)
    } else {
        let log_b = (b0 / v0).ln();
        let mu_tilde = r - q - spec.barrier_growth_rate - sig * sig * 0.5;
        let k_t = (d_face / (b0 * (spec.barrier_growth_rate * t).exp()))
            .ln()
            .max_val(T::zero());
        let z1 = (-log_b - k_t + mu_tilde * t) / st;
        let z2 = (log_b - k_t + mu_tilde * t) / st;
        let exp_arg = (mu_tilde * log_b * 2.0 / (sig * sig)).min_val(T::from_f64(50.0));
        (z1.norm_cdf() - exp_arg.exp() * z2.norm_cdf())
            .max_val(T::from_f64(1e-8))
            .min_val(T::one())
    };
    let lgd = (T::one() - spec.recovery_rate).max_val(T::zero());
    let bc_spread = -lgd * bc_surv.ln() / t;

    StructuralCreditReport {
        equity_value: eq_val,
        equity_vol: eq_vol,
        merton_distance_to_default: d2,
        merton_survival_prob: merton_surv,
        merton_credit_spread: merton_spread,
        black_cox_survival_prob: bc_surv,
        black_cox_cds_spread: bc_spread,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct JltRatingMigrationSpec<T: Real = f64> {
    pub generator_matrix: Vec<Vec<T>>,
    pub risk_premium_multipliers: Vec<T>,
    pub initial_rating_index: usize,
    pub horizon_years: f64,
    pub payment_times: Vec<f64>,
    pub base_coupon_rate: T,
    pub downgrade_step_up_spreads: Vec<T>,
    pub recovery_rate: T,
    pub risk_free_rate: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct JltMigrationValuation<T: Real> {
    pub transition_probabilities: Vec<T>,
    pub survival_probability: T,
    pub default_probability: T,
    pub downgrade_probability: T,
    pub step_up_bond_price: T,
    pub step_up_coupon_pv_uplift: T,
    pub implied_credit_spread: T,
}

fn mat_mul_flat<T: Real>(a: &[T], b: &[T], out: &mut [T], m: usize) {
    out.fill(T::zero());
    for i in 0..m {
        for k in 0..m {
            let aik = a[i * m + k];
            for j in 0..m {
                out[i * m + j] += aik * b[k * m + j];
            }
        }
    }
}

fn jlt_matrix_exp_into<T: Real>(
    q_tilde: &[Vec<T>],
    t: f64,
    out: &mut [T],
    a: &mut [T],
    term: &mut [T],
    mul: &mut [T],
) {
    let m = q_tilde.len();
    let scale = 16.0_f64;
    let dt = t.max(0.0) / scale;
    for i in 0..m {
        for j in 0..m {
            a[i * m + j] = q_tilde[i][j] * dt;
            out[i * m + j] = if i == j { T::one() } else { T::zero() };
        }
    }
    term.copy_from_slice(out);
    for deg in 1..=8 {
        mat_mul_flat(term, a, mul, m);
        term.copy_from_slice(mul);
        let inv_k = 1.0 / deg as f64;
        for i in 0..m {
            for j in 0..m {
                let idx = i * m + j;
                term[idx] *= T::from_f64(inv_k);
                out[idx] += term[idx];
            }
        }
    }
    for _ in 0..4 {
        mat_mul_flat(out, out, mul, m);
        out.copy_from_slice(mul);
    }
}

pub fn evaluate_jlt_rating_migration_credit<T: Real>(
    spec: &JltRatingMigrationSpec<T>,
) -> JltMigrationValuation<T> {
    let m = spec.generator_matrix.len();
    if m < 2
        || spec.generator_matrix.iter().any(|r| r.len() != m)
        || spec.risk_premium_multipliers.len() < m
        || spec.downgrade_step_up_spreads.len() < m
        || spec.initial_rating_index >= m - 1
    {
        return JltMigrationValuation {
            transition_probabilities: Vec::new(),
            survival_probability: T::one(),
            default_probability: T::zero(),
            downgrade_probability: T::zero(),
            step_up_bond_price: T::one(),
            step_up_coupon_pv_uplift: T::zero(),
            implied_credit_spread: T::zero(),
        };
    }
    let mut q_tilde = vec![vec![T::zero(); m]; m];
    for i in 0..(m - 1) {
        let pi_i = spec.risk_premium_multipliers[i].max_val(T::zero());
        let mut row_sum = T::zero();
        for j in 0..m {
            if i != j {
                let q_ij = spec.generator_matrix[i][j].max_val(T::zero()) * pi_i;
                q_tilde[i][j] = q_ij;
                row_sum += q_ij;
            }
        }
        q_tilde[i][i] = -row_sum;
    }

    let i0 = spec.initial_rating_index;
    let matrix_len = m * m;
    let mut matrix_a = vec![T::zero(); matrix_len];
    let mut matrix_term = vec![T::zero(); matrix_len];
    let mut matrix_mul = vec![T::zero(); matrix_len];
    let mut matrix_out = vec![T::zero(); matrix_len];
    jlt_matrix_exp_into(
        &q_tilde,
        spec.horizon_years.max(1e-6),
        &mut matrix_out,
        &mut matrix_a,
        &mut matrix_term,
        &mut matrix_mul,
    );
    let row_h: Vec<T> = matrix_out[i0 * m..(i0 + 1) * m].to_vec();
    let p_def_h = row_h[m - 1]
        .max_val(T::zero())
        .min_val(T::from_f64(0.999999));
    let p_surv_h = (T::one() - p_def_h).max_val(T::from_f64(1e-8));
    let mut p_down = T::zero();
    for p in row_h.iter().take(m - 1).skip(i0 + 1) {
        p_down += *p;
    }

    let mut base_pv = T::zero();
    let mut step_uplift = T::zero();
    let mut prev_t = 0.0;
    let mut prev_def = T::zero();
    for (idx, &t) in spec.payment_times.iter().enumerate() {
        let dt = (t - prev_t).max(1e-6);
        jlt_matrix_exp_into(
            &q_tilde,
            t,
            &mut matrix_out,
            &mut matrix_a,
            &mut matrix_term,
            &mut matrix_mul,
        );
        let row_start = i0 * m;
        let def_t = matrix_out[row_start + m - 1];
        let surv_t = T::one() - def_t;
        let df = (-spec.risk_free_rate * t).exp();
        base_pv += spec.base_coupon_rate * dt * surv_t * df;
        for j in 0..(m - 1) {
            step_uplift += matrix_out[row_start + j] * spec.downgrade_step_up_spreads[j] * dt * df;
        }
        base_pv += spec.recovery_rate * (def_t - prev_def).max_val(T::zero()) * df;
        if idx + 1 == spec.payment_times.len() {
            base_pv += surv_t * df;
        }
        prev_t = t;
        prev_def = def_t;
    }
    let imp_spread =
        -p_surv_h.ln() / spec.horizon_years.max(1e-6) * (T::one() - spec.recovery_rate);

    JltMigrationValuation {
        transition_probabilities: row_h,
        survival_probability: p_surv_h,
        default_probability: p_def_h,
        downgrade_probability: p_down,
        step_up_bond_price: base_pv + step_uplift,
        step_up_coupon_pv_uplift: step_uplift,
        implied_credit_spread: imp_spread,
    }
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct DuffieSingletonRecoveryAndCdsBasisSpec<T: Real = f64> {
    pub face_value: T,
    pub coupon_rate_annual: T,
    pub payment_freq_per_year: usize,
    pub maturity_years: T,
    pub risk_free_rate: T,
    pub hazard_rate: T,
    pub recovery_rate: T,
    pub market_bond_price: T,
    pub repo_funding_spread: T,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct DuffieSingletonRecoveryAndCdsBasisReport<T: Real = f64> {
    pub rmv_bond_price: T,
    pub rfv_bond_price: T,
    pub rt_bond_price: T,
    pub risk_free_bond_price: T,
    pub duffie_singleton_spread: T,
    pub par_cds_spread: T,
    pub bond_z_spread: T,
    pub raw_cds_bond_basis: T,
    pub funding_adjusted_net_basis: T,
    pub rmv_minus_rfv_premium_bias: T,
}
pub type DuffieSingletonLarixRecoveryAndBasisSpec<T = f64> =
    DuffieSingletonRecoveryAndCdsBasisSpec<T>;
pub type DuffieSingletonLarixRecoveryAndBasisReport<T = f64> =
    DuffieSingletonRecoveryAndCdsBasisReport<T>;
pub fn analyze_duffie_singleton_rmv_rfv_and_cds_basis<T: Real>(
    s: &DuffieSingletonRecoveryAndCdsBasisSpec<T>,
) -> DuffieSingletonRecoveryAndCdsBasisReport<T> {
    let f = s.payment_freq_per_year.max(1);
    let m = (s.maturity_years.val() * f as f64).round().max(1.0) as usize;
    let dt = s.maturity_years / T::from_f64(m as f64);
    let c = s.face_value * s.coupon_rate_annual * dt;
    let l = T::one() - s.recovery_rate;
    let ds = s.hazard_rate * l;
    let half_dt = dt / T::from_f64(2.0);
    let r_plus_ds = s.risk_free_rate + ds;
    let r_plus_h = s.risk_free_rate + s.hazard_rate;
    let rec_face = s.recovery_rate * s.face_value;
    let mut rmv = T::zero();
    let mut rfv = T::zero();
    let mut rt = T::zero();
    let mut ust = T::zero();
    let mut rec = T::zero();
    let mut ann = T::zero();
    let mut final_rmv_df = T::zero();
    let mut final_rfv_df = T::zero();
    let mut final_discount = T::zero();
    let mut final_surv = T::one();
    let mut surv0 = T::one();
    for j in 1..=m {
        let t = dt * T::from_f64(j as f64);
        let d = (-s.risk_free_rate * t).exp();
        let surv = (-s.hazard_rate * t).exp();
        let cdf = surv0 - surv;
        let rmv_df = (-r_plus_ds * t).exp();
        let rfv_df = (-r_plus_h * t).exp();
        rmv += c * rmv_df;
        rfv += c * rfv_df;
        let df_mid_cdf = (-s.risk_free_rate * (t - half_dt)).exp() * cdf;
        rfv += rec_face * df_mid_cdf;
        let q = surv + s.recovery_rate * (T::one() - surv);
        rt += c * d * q;
        ust += c * d;
        rec += df_mid_cdf;
        ann += dt * d * (surv + T::from_f64(0.5) * cdf);
        if j == m {
            final_rmv_df = rmv_df;
            final_rfv_df = rfv_df;
            final_discount = d;
            final_surv = surv;
        }
        surv0 = surv;
    }
    rmv += s.face_value * final_rmv_df;
    rfv += s.face_value * final_rfv_df;
    rt += s.face_value * final_discount * (final_surv + s.recovery_rate * (T::one() - final_surv));
    ust += s.face_value * final_discount;
    let mut z = ds;
    let final_cf = c + s.face_value;
    for _ in 0..12 {
        let mut pv = T::zero();
        let mut dp = T::zero();
        let r_plus_z = s.risk_free_rate + z;
        for j in 1..=m {
            let tt = dt * T::from_f64(j as f64);
            let cf = if j == m { final_cf } else { c };
            let e = (-r_plus_z * tt).exp();
            pv += cf * e;
            dp += -tt * cf * e;
        }
        let den = if dp.val().abs() < 1e-12 {
            T::from_f64(-1e-12)
        } else {
            dp
        };
        z -= (pv - s.market_bond_price) / den;
    }
    let cds = l * rec / ann.max_val(T::from_f64(1e-12));
    let basis = cds - z;
    DuffieSingletonRecoveryAndCdsBasisReport {
        rmv_bond_price: rmv,
        rfv_bond_price: rfv,
        rt_bond_price: rt,
        risk_free_bond_price: ust,
        duffie_singleton_spread: ds,
        par_cds_spread: cds,
        bond_z_spread: z,
        raw_cds_bond_basis: basis,
        funding_adjusted_net_basis: basis - s.repo_funding_spread,
        rmv_minus_rfv_premium_bias: rmv - rfv,
    }
}
/// Compatibility entry point for Duffie-Singleton RMV/RFV recovery and CDS-bond basis analysis.
pub fn evaluate_duffie_singleton_larix_recovery_and_basis<T: Real>(
    s: &DuffieSingletonRecoveryAndCdsBasisSpec<T>,
) -> DuffieSingletonRecoveryAndCdsBasisReport<T> {
    analyze_duffie_singleton_rmv_rfv_and_cds_basis(s)
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct Ifrs9CeclMultiStageEclSpec<T: Real = f64> {
    pub annual_ttc_pds: [T; 3],
    pub annual_eads: [T; 3],
    pub base_lgd: T,
    pub lgd_macro_sensitivity: T,
    pub vasicek_asset_correlation: T,
    pub effective_interest_rate: T,
    pub scenario_weights: [T; 3],
    pub scenario_macro_shocks_z: [T; 3],
    pub origination_lifetime_pd: T,
    pub sicr_pd_multiplier_threshold: T,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct Ifrs9CeclMultiStageEclReport<T: Real = f64> {
    pub stage1_12m_ecl: T,
    pub stage2_lifetime_ecl: T,
    pub stage3_credit_impaired_ecl: T,
    pub current_weighted_lifetime_pd: T,
    pub sicr_stage2_allocation_weight: T,
    pub blended_ifrs9_ecl_provision: T,
    pub stage1_gross_interest_income: T,
    pub stage3_net_eir_interest_income: T,
}
fn norm_inv<T: Real>(p: T) -> T {
    // Acklam's rational approximation followed by Newton refinement in T.
    let pp = p
        .max_val(T::from_f64(1e-15))
        .min_val(T::one() - T::from_f64(1e-15));
    let a = [
        -39.6968302866538,
        220.946098424521,
        -275.928510446969,
        138.357751867269,
        -30.6647980661472,
        2.50662827745924,
    ];
    let b = [
        -54.4760987982241,
        161.585836858041,
        -155.698979859887,
        66.8013118877197,
        -13.2806815528857,
    ];
    let c = [
        -0.00778489400243029,
        -0.322396458041136,
        -2.40075827716184,
        -2.54973253934373,
        4.37466414146497,
        2.93816398269878,
    ];
    let d = [
        0.00778469570904146,
        0.32246712907004,
        2.445134137143,
        3.75440866190742,
    ];
    let mut x;
    if pp.val() < 0.02425 {
        let q = (-T::from_f64(2.0) * pp.ln()).sqrt();
        x = (((((T::from_f64(c[0]) * q + T::from_f64(c[1])) * q + T::from_f64(c[2])) * q
            + T::from_f64(c[3]))
            * q
            + T::from_f64(c[4]))
            * q
            + T::from_f64(c[5]))
            / ((((T::from_f64(d[0]) * q + T::from_f64(d[1])) * q + T::from_f64(d[2])) * q
                + T::from_f64(d[3]))
                * q
                + T::one());
    } else if pp.val() > 0.97575 {
        let q = (-T::from_f64(2.0) * (T::one() - pp).ln()).sqrt();
        x = -(((((T::from_f64(c[0]) * q + T::from_f64(c[1])) * q + T::from_f64(c[2])) * q
            + T::from_f64(c[3]))
            * q
            + T::from_f64(c[4]))
            * q
            + T::from_f64(c[5]))
            / ((((T::from_f64(d[0]) * q + T::from_f64(d[1])) * q + T::from_f64(d[2])) * q
                + T::from_f64(d[3]))
                * q
                + T::one());
    } else {
        let q = pp - T::from_f64(0.5);
        let r = q * q;
        x = (((((T::from_f64(a[0]) * r + T::from_f64(a[1])) * r + T::from_f64(a[2])) * r
            + T::from_f64(a[3]))
            * r
            + T::from_f64(a[4]))
            * r
            + T::from_f64(a[5]))
            * q
            / (((((T::from_f64(b[0]) * r + T::from_f64(b[1])) * r + T::from_f64(b[2])) * r
                + T::from_f64(b[3]))
                * r
                + T::from_f64(b[4]))
                * r
                + T::one());
    }
    for _ in 0..2 {
        x -= (x.norm_cdf() - pp) / x.norm_pdf().max_val(T::from_f64(1e-15));
    }
    x
}
pub fn compute_ifrs9_cecl_multistage_expected_credit_loss<T: Real>(
    s: &Ifrs9CeclMultiStageEclSpec<T>,
) -> Ifrs9CeclMultiStageEclReport<T> {
    let rho = s
        .vasicek_asset_correlation
        .max_val(T::from_f64(1e-8))
        .min_val(T::from_f64(0.999999));
    let sr = rho.sqrt();
    let id = (T::one() - rho).sqrt();
    let wsum = (s.scenario_weights[0] + s.scenario_weights[1] + s.scenario_weights[2])
        .max_val(T::from_f64(1e-14));
    let mut twelve_month_ecl = T::zero();
    let mut lifetime_ecl = T::zero();
    let mut credit_impaired_ecl = T::zero();
    let mut life_pd = T::zero();
    let mut pttc_arr = [T::zero(); 3];
    let mut inv_pttc = [T::zero(); 3];
    let mut disc_arr = [T::zero(); 3];
    for h in 0..3 {
        let pttc = s.annual_ttc_pds[h]
            .max_val(T::from_f64(1e-12))
            .min_val(T::one() - T::from_f64(1e-12));
        pttc_arr[h] = pttc;
        inv_pttc[h] = norm_inv(pttc);
        disc_arr[h] = (T::one() + s.effective_interest_rate).powf(-(h as f64 + 1.0));
    }
    let rho_sqrt = sr;
    let one_minus_rho_sqrt = id;
    for k in 0..3 {
        let w = s.scenario_weights[k] / wsum;
        let z = s.scenario_macro_shocks_z[k];
        let mut surv = T::one();
        let mut s1k = T::zero();
        let mut s2k = T::zero();
        let mut lgd_h0 = T::zero();
        for h in 0..3 {
            let pttc = pttc_arr[h];
            let pit = ((inv_pttc[h] - rho_sqrt * z) / one_minus_rho_sqrt).norm_cdf();
            let d = surv * pit;
            surv *= T::one() - pit;
            life_pd += w * d;
            let lgd = (s.base_lgd + s.lgd_macro_sensitivity * (pit - pttc).max_val(T::zero()))
                .max_val(T::from_f64(0.01))
                .min_val(T::from_f64(0.99));
            let disc = disc_arr[h];
            let loss = s.annual_eads[h] * lgd * d * disc;
            s2k += loss;
            if h == 0 {
                s1k = loss;
                lgd_h0 = lgd;
            }
        }
        twelve_month_ecl += w * s1k;
        lifetime_ecl += w * s2k;
        credit_impaired_ecl += w * lgd_h0 * s.annual_eads[0];
    }
    let mult = life_pd / (s.origination_lifetime_pd + T::from_f64(1e-14));
    let omega = T::one()
        / (T::one() + (-(mult - s.sicr_pd_multiplier_threshold) * T::from_f64(20.0)).exp());
    let blend = (T::one() - omega) * twelve_month_ecl + omega * lifetime_ecl;
    Ifrs9CeclMultiStageEclReport {
        stage1_12m_ecl: twelve_month_ecl,
        stage2_lifetime_ecl: lifetime_ecl,
        stage3_credit_impaired_ecl: credit_impaired_ecl,
        current_weighted_lifetime_pd: life_pd,
        sicr_stage2_allocation_weight: omega,
        blended_ifrs9_ecl_provision: blend,
        stage1_gross_interest_income: s.annual_eads[0] * s.effective_interest_rate,
        stage3_net_eir_interest_income: (s.annual_eads[0] - credit_impaired_ecl).max_val(T::zero())
            * s.effective_interest_rate,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandoCoxAffineDefaultSpec<T: Real = f64> {
    pub risk_free_rate: T,
    pub base_default_hazard: T,
    pub initial_credit_intensity_y0: T,
    pub credit_kappa: T,
    pub credit_theta: T,
    pub credit_sigma: T,
    pub initial_liquidity_intensity_z0: T,
    pub liquidity_kappa: T,
    pub liquidity_theta: T,
    pub liquidity_sigma: T,
    pub recovery_rate: T,
    pub maturity: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandoCoxAffineDefaultReport<T: Real = f64> {
    pub survival_probability: T,
    pub liquidity_discount_factor: T,
    pub defaultable_zero_coupon_price: T,
    pub recovery_leg_pv: T,
    pub risky_corporate_bond_price: T,
    pub total_yield_spread_bps: T,
    pub pure_credit_spread_bps: T,
    pub pure_liquidity_spread_bps: T,
    pub credit_spread_fraction: T,
}
fn cir_surv_with_g_precomputed<T: Real>(
    k: T,
    th: T,
    sig: T,
    y: T,
    t: T,
    g: T,
    exp_power: T,
) -> (T, T, T) {
    if k.val().abs() + th.val().abs() + sig.val().abs() + y.val().abs() < 1e-14 {
        return (T::one(), T::zero(), T::one());
    }
    let e = (-k * t).exp();
    let e_minus_one = e - T::one();
    let den = (k + g) * e_minus_one + T::from_f64(2.0) * g;
    let b = T::from_f64(2.0) * e_minus_one / den;
    let a = ((T::from_f64(2.0) * g * ((k + g) * t / T::from_f64(2.0)).exp()) / den).pow(exp_power);
    (a * (-b * y).exp(), b, den)
}
pub fn evaluate_lando_cox_affine_default_and_liquidity_decomposition<T: Real>(
    s: &LandoCoxAffineDefaultSpec<T>,
) -> LandoCoxAffineDefaultReport<T> {
    let t = s.maturity;
    let eps = T::from_f64(1e-14);
    let g = (s.credit_kappa * s.credit_kappa + T::from_f64(2.0) * s.credit_sigma * s.credit_sigma)
        .sqrt();
    let g_liq = (s.liquidity_kappa * s.liquidity_kappa
        + T::from_f64(2.0) * s.liquidity_sigma * s.liquidity_sigma)
        .sqrt();
    let credit_exp_power = T::from_f64(2.0) * s.credit_kappa * s.credit_theta
        / (s.credit_sigma * s.credit_sigma + eps);
    let liquidity_exp_power = T::from_f64(2.0) * s.liquidity_kappa * s.liquidity_theta
        / (s.liquidity_sigma * s.liquidity_sigma + eps);
    let (credit_surv, _, _) = cir_surv_with_g_precomputed(
        s.credit_kappa,
        s.credit_theta,
        s.credit_sigma,
        s.initial_credit_intensity_y0,
        t,
        g,
        credit_exp_power,
    );
    let (liq, _, _) = cir_surv_with_g_precomputed(
        s.liquidity_kappa,
        s.liquidity_theta,
        s.liquidity_sigma,
        s.initial_liquidity_intensity_z0,
        t,
        g_liq,
        liquidity_exp_power,
    );
    let surv = (-s.base_default_hazard * t).exp() * credit_surv;
    let df = (-s.risk_free_rate * t).exp();
    let defp = df * surv;
    const X: [f64; 16] = [
        -0.98940093499165,
        -0.944575023073233,
        -0.865631202387832,
        -0.755404408355003,
        -0.617876244402644,
        -0.458016777657227,
        -0.281603550779259,
        -0.095012509837637,
        0.095012509837637,
        0.281603550779259,
        0.458016777657227,
        0.617876244402644,
        0.755404408355003,
        0.865631202387832,
        0.944575023073233,
        0.98940093499165,
    ];
    const W: [f64; 16] = [
        0.027152459411754,
        0.062253523938648,
        0.095158511682493,
        0.124628971255534,
        0.149595988816577,
        0.169156519395003,
        0.182603415044924,
        0.189450610455069,
        0.189450610455069,
        0.182603415044924,
        0.169156519395003,
        0.149595988816577,
        0.124628971255534,
        0.095158511682493,
        0.062253523938648,
        0.027152459411754,
    ];
    let mut rec = T::zero();
    for i in 0..16 {
        let u = t * (T::from_f64(X[i]) + T::one()) / T::from_f64(2.0);
        let (credit_surv_u, b, den) = cir_surv_with_g_precomputed(
            s.credit_kappa,
            s.credit_theta,
            s.credit_sigma,
            s.initial_credit_intensity_y0,
            u,
            g,
            credit_exp_power,
        );
        let e = (g * u).exp();
        let bp = T::from_f64(4.0) * g * g * e / (den * den).max_val(eps);
        let sd = (-s.base_default_hazard * u).exp() * credit_surv_u;
        let (sl, _, _) = cir_surv_with_g_precomputed(
            s.liquidity_kappa,
            s.liquidity_theta,
            s.liquidity_sigma,
            s.initial_liquidity_intensity_z0,
            u,
            g_liq,
            liquidity_exp_power,
        );
        let hz = s.base_default_hazard - s.credit_kappa * s.credit_theta * b
            + bp * s.initial_credit_intensity_y0;
        let q = s.recovery_rate * (-s.risk_free_rate * u).exp() * sd * sl * hz;
        rec += q * t * T::from_f64(0.5 * W[i]);
    }
    let credit = -(surv.max_val(eps)).ln() / t.max_val(eps);
    let lspread = -(liq.max_val(eps)).ln() / t.max_val(eps);
    let total = credit + lspread;
    let risky = df * (-total * t).exp() + rec;
    let frac = if total.val().abs() <= 1e-14 {
        T::one()
    } else {
        credit / total
    };
    LandoCoxAffineDefaultReport {
        survival_probability: surv,
        liquidity_discount_factor: liq,
        defaultable_zero_coupon_price: defp,
        recovery_leg_pv: rec,
        risky_corporate_bond_price: risky,
        total_yield_spread_bps: total * T::from_f64(1e4),
        pure_credit_spread_bps: credit * T::from_f64(1e4),
        pure_liquidity_spread_bps: lspread * T::from_f64(1e4),
        credit_spread_fraction: frac,
    }
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct FedsDeSpiegeleerAt1CocoDualTriggerSpec<T: Real = f64> {
    pub notional: T,
    pub coupon_rate: T,
    pub maturity: T,
    pub risk_free_rate: T,
    pub initial_cet1_ratio: T,
    pub mechanical_cet1_trigger: T,
    pub ponv_cet1_trigger: T,
    pub supervisory_ponv_hazard_lambda: T,
    pub asset_volatility: T,
    pub cet1_asset_elasticity: T,
    pub initial_stock_price: T,
    pub conversion_price: T,
    pub floor_stock_price: T,
    pub existing_common_shares: T,
    pub write_down_fraction: T,
    pub is_equity_conversion: bool,
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct FedsDeSpiegeleerAt1CocoDualTriggerReport<T: Real = f64> {
    pub mechanical_cet1_trigger_prob: T,
    pub total_dual_trigger_prob: T,
    pub trigger_implied_stock_price: T,
    pub conversion_share_count: T,
    pub equity_dilution_fraction: T,
    pub effective_trigger_recovery_rate: T,
    pub coupon_leg_pv: T,
    pub principal_survival_pv: T,
    pub trigger_recovery_pv: T,
    pub at1_coco_fair_value: T,
    pub at1_coco_credit_spread_bps: T,
    pub write_down_vs_conversion_pv_wedge: T,
}

pub fn evaluate_feds_despiegeleer_at1_coco_dual_trigger<T: Real>(
    s: &FedsDeSpiegeleerAt1CocoDualTriggerSpec<T>,
) -> FedsDeSpiegeleerAt1CocoDualTriggerReport<T> {
    let t = s.maturity.max_val(T::from_f64(1e-8));
    let sigma_a = s.asset_volatility.abs().max_val(T::from_f64(1e-8));
    let b_mech = (s.initial_cet1_ratio - s.mechanical_cet1_trigger).max_val(T::from_f64(1e-6))
        / s.cet1_asset_elasticity.abs().max_val(T::from_f64(1e-6));
    let mu_a = s.risk_free_rate - T::from_f64(0.5) * sigma_a * sigma_a;
    let st = sigma_a * t.sqrt();
    let mech = ((-b_mech - mu_a * t) / st).norm_cdf()
        + (-T::from_f64(2.0) * mu_a * b_mech / (sigma_a * sigma_a)).exp()
            * ((-b_mech + mu_a * t) / st).norm_cdf();
    let ponv_gap = (s.mechanical_cet1_trigger - s.ponv_cet1_trigger).abs();
    let sup_hazard = s.supervisory_ponv_hazard_lambda.max_val(T::zero()) * (T::one() + ponv_gap);
    let sup = T::one() - (-sup_hazard * t).exp();
    let total = (mech + (T::one() - mech) * sup).min_val(T::one());
    let trigger_stock = s.initial_stock_price * (-b_mech).exp();
    let eff_conv_price = trigger_stock
        .max_val(s.floor_stock_price)
        .min_val(s.conversion_price.max_val(s.floor_stock_price));
    let shares = s.notional / eff_conv_price.max_val(T::from_f64(1e-8));
    let dilution = shares / (s.existing_common_shares + shares).max_val(T::from_f64(1e-12));
    let diluted_stock = (s.existing_common_shares * trigger_stock + s.notional)
        / (s.existing_common_shares + shares).max_val(T::from_f64(1e-12));
    let recovery_conv = (shares * diluted_stock / s.notional.max_val(T::from_f64(1e-12)))
        .min_val(T::one() - T::from_f64(1e-10));
    let recovery_wd = (T::one() - s.write_down_fraction).max_val(T::zero());
    let recovery = if s.is_equity_conversion {
        recovery_conv
    } else {
        recovery_wd
    };
    let df = (-s.risk_free_rate * t).exp();
    let h_trig = -(T::one() - total).max_val(T::from_f64(1e-8)).ln() / t;
    let rt = s.risk_free_rate + h_trig;
    let ann_surv = (T::one() - (-rt * t).exp()) / rt.max_val(T::from_f64(1e-10));
    let coupon = s.notional * s.coupon_rate * ann_surv;
    let principal = s.notional * (T::one() - total) * df;
    let recpv = s.notional * total * recovery * df;
    let fair = coupon + principal + recpv;
    let spread = h_trig * (T::one() - recovery) * T::from_f64(1e4);
    let wedge = s.notional * total * df * (recovery_conv - recovery_wd);
    FedsDeSpiegeleerAt1CocoDualTriggerReport {
        mechanical_cet1_trigger_prob: mech,
        total_dual_trigger_prob: total,
        trigger_implied_stock_price: trigger_stock,
        conversion_share_count: shares,
        equity_dilution_fraction: dilution,
        effective_trigger_recovery_rate: recovery,
        coupon_leg_pv: coupon,
        principal_survival_pv: principal,
        trigger_recovery_pv: recpv,
        at1_coco_fair_value: fair,
        at1_coco_credit_spread_bps: spread,
        write_down_vs_conversion_pv_wedge: wedge,
    }
}

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct LandoIsraelGeneratorLogarithmSpec<T: Real = f64> {
    pub transition_matrix_3x3: [[T; 3]; 3],
    pub series_order_k: usize,
    pub fractional_horizon_years: T,
    pub recovery_rate: T,
    pub risk_free_rate: T,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct LandoIsraelGeneratorLogarithmReport<T: Real = f64> {
    pub raw_generator_matrix: [[T; 3]; 3],
    pub regularized_generator_matrix: [[T; 3]; 3],
    pub generator_row_sum_max_error: T,
    pub off_diagonal_negativity_repaired: T,
    pub fractional_transition_matrix: [[T; 3]; 3],
    pub ig_to_default_fractional_pd: T,
    pub hy_to_default_fractional_pd: T,
    pub migration_adjusted_ig_spread_bps: T,
}
fn lando_mm3<T: Real>(a: &[[T; 3]; 3], b: &[[T; 3]; 3]) -> [[T; 3]; 3] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).fold(T::zero(), |sum, k| sum + a[i][k] * b[k][j]))
    })
}
fn lando_exp3<T: Real>(a: &[[T; 3]; 3], tau: T) -> [[T; 3]; 3] {
    let mut out =
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { T::one() } else { T::zero() }));
    let mut term = out;
    let at = std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] * tau));
    let mut fact = 1.0;
    for n in 1..=12 {
        term = lando_mm3(&term, &at);
        fact *= n as f64;
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] += term[i][j] / fact;
            }
        }
    }
    out
}
pub fn compute_lando_israel_generator_logarithm_and_migration<T: Real>(
    s: &LandoIsraelGeneratorLogarithmSpec<T>,
) -> LandoIsraelGeneratorLogarithmReport<T> {
    let x = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            s.transition_matrix_3x3[i][j] - if i == j { T::one() } else { T::zero() }
        })
    });
    let mut raw = [[T::zero(); 3]; 3];
    let mut power = x;
    let order = s.series_order_k.max(1);
    for k in 1..=order {
        let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
        for i in 0..3 {
            for j in 0..3 {
                raw[i][j] += power[i][j] * (sign / k as f64);
            }
        }
        if k < order {
            power = lando_mm3(&power, &x);
        }
    }
    let mut reg = [[T::zero(); 3]; 3];
    let mut repaired = T::zero();
    let smooth_max = |a: T, b: T, eps: f64| {
        (a + b + ((a - b) * (a - b) + T::from_f64(eps * eps)).sqrt()) / T::from_f64(2.0)
    };
    for i in 0..3 {
        let mut row = T::zero();
        for j in 0..3 {
            if i != j {
                let v = smooth_max(raw[i][j], T::zero(), 1e-6);
                repaired += smooth_max(T::zero() - raw[i][j], T::zero(), 1e-6);
                reg[i][j] = v;
                row += v;
            }
        }
        reg[i][i] = -row;
    }
    let mut err = T::zero();
    for row in &reg {
        let sum = row
            .iter()
            .copied()
            .fold(T::zero(), |acc, value| acc + value);
        err = err.max_val(sum.abs());
    }
    let frac = lando_exp3(&reg, s.fractional_horizon_years);
    let igpd = frac[0][2].max_val(T::zero());
    let hypd = frac[1][2].max_val(T::zero());
    let tau = s.fractional_horizon_years.max_val(T::from_f64(1e-6));
    let cum_pd = frac[0][2]
        .min_val(T::from_f64(0.999999))
        .max_val(T::from_f64(1e-12));
    let lgd = T::one() - s.recovery_rate;
    let risky_annuity_adj = T::one() + s.risk_free_rate * tau * T::from_f64(0.5);
    let spread = -(T::one() - lgd * cum_pd).ln() / tau * risky_annuity_adj * T::from_f64(10000.0);
    LandoIsraelGeneratorLogarithmReport {
        raw_generator_matrix: raw,
        regularized_generator_matrix: reg,
        generator_row_sum_max_error: err,
        off_diagonal_negativity_repaired: repaired,
        fractional_transition_matrix: frac,
        ig_to_default_fractional_pd: igpd,
        hy_to_default_fractional_pd: hypd,
        migration_adjusted_ig_spread_bps: spread,
    }
}

pub mod structural_and_migration;
pub use structural_and_migration::*;

pub mod dated_isda;
pub use dated_isda::*;
pub mod dated_risky_bond;
pub use dated_risky_bond::*;
pub mod dated_cds_option;
pub use dated_cds_option::*;

pub mod dated_nth_default;
pub use dated_nth_default::*;

pub mod credit_curves;
pub use credit_curves::*;
pub mod credit_risk_plus;
pub use credit_risk_plus::*;
pub mod dated_risky_asw;
pub use dated_risky_asw::*;
pub mod saddlepoint_loss;
pub use saddlepoint_loss::*;
