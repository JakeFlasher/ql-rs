use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, TapeGuard, TapeScope, TapeVar};
use ql_curves::YieldTermStructure;
use ql_math::{ou_moments::decay_ratio, try_brent_solve};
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

/// Continuous unit annuity for a signed discount rate, including any hazard.
fn discounted_annuity<T: Real>(rate: T, term: T) -> T {
    term * decay_ratio(rate * term)
}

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

// A constant zero leaves ratings disconnected even when the other input
// is active. Two active zeros can still carry a mixed derivative.
fn migration_intensity<T: Real>(rate: T, premium: T) -> T {
    if rate.same_value_and_risk(&T::zero()) || premium.same_value_and_risk(&T::zero()) {
        T::zero()
    } else {
        rate * premium
    }
}

// Premium multipliers scale each row's off-diagonal intensities. Rebuild
// the diagonal from those quotes, with default in the last state.
fn migration_generator<T: Real>(
    rows: &[impl AsRef<[T]>],
    premia: &[T],
    out: &mut [T],
) -> Result<(), &'static str> {
    let n = rows.len() - 1;
    for (i, (row, dst)) in rows.iter().zip(out.chunks_exact_mut(n + 1)).enumerate() {
        let row = row.as_ref();
        if row.iter().any(|x| !x.all_lanes_finite())
            || row[i].val() > 0.
            || row.iter().enumerate().any(|(j, x)| i != j && x.val() < 0.)
        {
            return Err("invalid migration generator");
        }
        let scale = row.iter().map(|x| x.val().abs()).fold(0., f64::max);
        if (i == n && (scale > 0. || row.iter().any(Real::has_nonzero_derivative_lanes)))
            || (scale > 0.
                && row.iter().map(|x| x.val() / scale).sum::<f64>().abs() > 64. * f64::EPSILON)
        {
            return Err("migration generator must be conservative with absorbing default");
        }
        if i < n {
            let pi = premia[i];
            if !pi.all_lanes_finite() || pi.val() < 0. {
                return Err("invalid migration risk premium");
            }
            let mut total = T::zero();
            for j in 0..=n {
                if i != j {
                    dst[j] = migration_intensity(row[j], pi);
                    total += dst[j];
                }
            }
            if !total.all_lanes_finite() {
                return Err("unrepresentable risk-neutral generator");
            }
            dst[i] = -total;
        }
    }
    Ok(())
}

/// One coupon at maturity. The step-up pays in live rating 2. Default CVA
/// uses terminal EPE. The separate migration stress also charges terminal
/// live downgrades the full LGD, assuming an equal loss on a downgrade.
pub fn try_evaluate_jlt_rating_migration_and_crcva<T: Real>(
    s: &JarrowLandoTurnbullRatingMigrationSpec<T>,
) -> Result<JarrowLandoTurnbullRatingMigrationReport<T>, &'static str> {
    TapeScope::rollback_on_err(|| {
        if s.initial_rating_index >= 3
            || s.maturity.val() < 0.
            || !(0.0..=1.0).contains(&s.recovery_rate.val())
            || s.hy_downgrade_stepup_spread.val() < 0.
            || s.counterparty_epe_notional.val() < 0.
            || [
                s.maturity,
                s.risk_free_rate,
                s.recovery_rate,
                s.base_coupon_rate,
                s.hy_downgrade_stepup_spread,
                s.counterparty_epe_notional,
            ]
            .iter()
            .any(|x| !x.all_lanes_finite())
        {
            return Err("invalid migration inputs");
        }
        let mut q = [[T::zero(); 4]; 4];
        migration_generator(
            &s.physical_generator_4x4,
            &s.risk_premium_multipliers,
            q.as_flattened_mut(),
        )?;
        let law = structural_and_migration::Migration::new(q.as_flattened(), 4, s.maturity)?;
        let p = law.matrix::<4>();
        let err = structural_and_migration::row_sum_error(&p);
        let def = std::array::from_fn(|i| p[i][3]);
        let spr = std::array::from_fn(|i| law.spread(i, s.recovery_rate) * 1e4);
        let i = s.initial_rating_index;
        let ratings = law.live_row(i);
        let downgrades = ratings[i + 1..]
            .iter()
            .copied()
            .fold(T::zero(), |sum, x| sum + x);
        let down = law.log_scale[i].exp() * downgrades;
        let discount = -s.risk_free_rate * s.maturity;
        let live = discount + law.log_scale[i];
        use structural_and_migration::discounted_fraction;
        let van = discounted_fraction(
            live,
            T::one() + s.base_coupon_rate * s.maturity,
            law.live_mass(ratings),
        ) + discounted_fraction(discount, s.recovery_rate, def[i]);
        let option =
            discounted_fraction(live, ratings[2], s.hy_downgrade_stepup_spread * s.maturity);
        let step = van + option;
        let epe_lgd = s.counterparty_epe_notional * (T::one() - s.recovery_rate);
        let cva = discounted_fraction(discount, epe_lgd, def[i]);
        let mig = cva + discounted_fraction(live, epe_lgd, downgrades);
        if p.iter()
            .flatten()
            .chain(&spr)
            .chain(&[err, down, van, step, option, cva, mig])
            .any(|x| !x.all_lanes_finite())
        {
            return Err("non-finite migration valuation");
        }
        Ok(JarrowLandoTurnbullRatingMigrationReport {
            transition_matrix_at_maturity: p,
            max_row_sum_stochastic_error: err,
            cumulative_default_probabilities_by_rating: def,
            credit_spreads_bps_by_rating: spr,
            downgrade_probability_at_maturity: down,
            vanilla_risky_bond_price: van,
            stepup_rating_sensitive_bond_price: step,
            stepup_clause_option_value: option,
            default_only_cva: cva,
            rating_migration_adjusted_crcva: mig,
        })
    })
}

/// Compatibility wrapper. Invalid inputs return a non-finite report.
pub fn evaluate_jlt_rating_migration_and_crcva<T: Real>(
    s: &JarrowLandoTurnbullRatingMigrationSpec<T>,
) -> JarrowLandoTurnbullRatingMigrationReport<T> {
    try_evaluate_jlt_rating_migration_and_crcva(s).unwrap_or_else(|_| {
        let nan = T::from_f64(f64::NAN);
        JarrowLandoTurnbullRatingMigrationReport {
            transition_matrix_at_maturity: [[nan; 4]; 4],
            max_row_sum_stochastic_error: nan,
            cumulative_default_probabilities_by_rating: [nan; 3],
            credit_spreads_bps_by_rating: [nan; 3],
            downgrade_probability_at_maturity: nan,
            vanilla_risky_bond_price: nan,
            stepup_rating_sensitive_bond_price: nan,
            stepup_clause_option_value: nan,
            default_only_cva: nan,
            rating_migration_adjusted_crcva: nan,
        }
    })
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
        credit_curves::validate_piecewise_pillars(&self.pillar_times, &self.hazard_rates, true)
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
        if t <= 0.0 || self.pillar_times.is_empty() || self.hazard_rates.is_empty() {
            return T::one();
        }
        (-self.integrated_hazard(0.0, t)).exp()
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
        -(-self.integrated_hazard(lo, hi)).exp_m1()
    }

    /// Increment in cumulative hazard on this curve's clock. Integrates
    /// directly over (lo, hi], including interior hazard-rate changes.
    pub fn integrated_hazard(&self, lo: f64, hi: f64) -> T {
        if lo < 0. || hi < lo || lo.is_nan() || hi.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if hi == lo {
            return T::zero();
        }
        let mut increment = T::zero();
        self.visit_hazard_increments(lo, hi, |x| increment += x);
        increment
    }

    fn visit_hazard_increments(&self, lo: f64, hi: f64, mut visit: impl FnMut(T)) {
        let n = self.pillar_times.len().min(self.hazard_rates.len());
        let mut left = lo;
        for (i, &right) in self.pillar_times[..n].iter().enumerate() {
            if right > left {
                let end = right.min(hi);
                visit(self.hazard_rates[i] * (end - left));
                left = end;
                if left == hi {
                    break;
                }
            }
        }
        if left < hi && n > 0 {
            visit(self.hazard_rates[n - 1] * (hi - left));
        }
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
impl CreditDefaultSwap {
    fn validate(&self) -> Result<(), CreditError> {
        if !self.notional.is_finite()
            || self.notional <= 0.0
            || !self.running_spread.is_finite()
            || !self.recovery_rate.is_finite()
            || !(0.0..1.0).contains(&self.recovery_rate)
            || self
                .payment_times
                .iter()
                .any(|t| !t.is_finite() || *t <= 0.0)
            || self.payment_times.windows(2).any(|w| w[1] <= w[0])
            || self.accrual_fractions.len() > self.payment_times.len()
            || self
                .accrual_fractions
                .iter()
                .any(|a| !a.is_finite() || *a < 0.0)
        {
            return Err(CreditError::InvalidInput);
        }
        Ok(())
    }

    fn coupons(&self, periods: Option<&[(f64, f64)]>) -> impl Iterator<Item = (f64, f64, f64)> {
        self.payment_times
            .iter()
            .enumerate()
            .scan(0.0, move |previous, (i, &payment)| {
                let (start, end) = periods.map_or((*previous, payment), |p| p[i]);
                *previous = end;
                let alpha = self
                    .accrual_fractions
                    .get(i)
                    .copied()
                    .unwrap_or(end - start);
                Some((start, end, alpha))
            })
    }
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

fn sort_knots(knots: &mut Vec<f64>) {
    knots.sort_by(f64::total_cmp);
    // Every distinct hazard interval can carry default mass.
    knots.dedup();
}

fn exact_curve_knots(first: &[f64], second: &[f64]) -> Vec<f64> {
    let mut knots: Vec<_> = first
        .iter()
        .chain(second)
        .copied()
        .filter(|t| t.is_finite() && *t > 0.0)
        .collect();
    sort_knots(&mut knots);
    knots
}

fn interval_terms_from_values<T: Real>(
    values: [T; 5],
    a: f64,
    b: f64,
    coupon_start: f64,
) -> (T, T) {
    let [mass, _, accrual, _] = default_interval(values, (a, b, coupon_start), None);
    (mass, accrual)
}

// Discounted default mass and accrued time, each followed by its optional
// derivative with respect to the common index hazard multiplier.
fn default_interval<T: Real>(
    levels: [T; 5],
    times: (f64, f64, f64),
    slopes: Option<[T; 3]>,
) -> [T; 4] {
    default_interval_cash(levels, times, levels[4], slopes)
}

// Scale the exposure separately from the integrated hazard in exp(−hΔ).
// The index multiplier derivative uses the original, unscaled exposure.
fn default_interval_cash<T: Real>(
    [p0, p1, q0, q1, hh]: [T; 5],
    (a, b, coupon_start): (f64, f64, f64),
    exposure: T,
    slopes: Option<[T; 3]>,
) -> [T; 4] {
    use ql_math::ou_moments::{DECAY_RATIO_COEFFS, decay_moment2, lift_maclaurin};
    let fh = ql_math::scaled_math::log_ratio(p0, p1);
    let x = fh + hh;
    let (tau, dt) = (a - coupon_start, b - a);
    let (mass, first, dm, df) = if x.val().abs() <= 0.5 {
        // M_n = integral_0^1 u^n exp(-x u) du. The endpoint formula below
        // loses curvature as the discount and hazard rates offset.
        let m0 = decay_ratio(x);
        let m1 = m0 - decay_moment2(x);
        let base = exposure * (p0 * q0);
        let (dm, df) = slopes.map_or((T::zero(), T::zero()), |[dq0, _, dh]| {
            const M2: [f64; 25] = {
                let mut c = DECAY_RATIO_COEFFS;
                let mut i = 0;
                while i < c.len() {
                    c[i] *= (i + 1) as f64 / (i + 3) as f64;
                    i += 1;
                }
                c
            };
            let db = p0 * (dh * q0 + hh * dq0);
            let m2 = lift_maclaurin(x, &M2);
            (db * m0 - base * m1 * dh, db * m1 - base * m2 * dh)
        });
        (base * m0, base * m1, dm, df)
    } else {
        let q = p1 * q1;
        let delta = p0 * q0 - q;
        let r = exposure / x;
        let m = delta / x;
        let (dm, df) = slopes.map_or((T::zero(), T::zero()), |[dq0, dq1, dh]| {
            let dr = (dh / x) * (fh / x);
            let dq = p1 * dq1;
            let dd = p0 * dq0 - dq;
            let d_first = (dd - m * dh) / x - dq;
            (dr * delta + r * dd, dr * (m - q) + r * d_first)
        });
        (r * delta, r * (m - q), dm, df)
    };
    [mass, dm, mass * tau + first * dt, dm * tau + df * dt]
}

/// Cumulative CDS legs before applying notional, recovery and running spread.
#[derive(Clone, Copy)]
struct CdsUnits<T> {
    protection: T,
    premium: T,
    accrual: T,
}

impl<T: Real> CdsUnits<T> {
    fn zero() -> Self {
        Self {
            protection: T::zero(),
            premium: T::zero(),
            accrual: T::zero(),
        }
    }

    fn add_coupon(
        &mut self,
        (start, end, alpha): (f64, f64, f64),
        step_in: f64,
        payment: f64,
        knots: &[f64],
        credit: &SurvivalProbabilityCurve<T>,
        point: impl Fn(f64) -> (T, T),
    ) -> Result<(), CreditError> {
        let mut left = start.max(step_in);
        if left >= end {
            return Ok(());
        }
        let scale = T::from_f64(alpha / (end - start));
        if !scale.all_lanes_finite() {
            return Err(CreditError::InvalidInput);
        }
        let (mut p0, mut q0) = point(left);
        // Clip the default interval without resetting the coupon's accrual origin.
        let first = knots.partition_point(|&t| t <= left);
        let interior = knots[first..].iter().copied().take_while(|&t| t < end);
        for right in interior.chain(std::iter::once(end)) {
            let (p1, q1) = point(right);
            // Backward-flat hazards apply on (left, right], even at adjacent floats.
            let hh = credit.hazard_rate(right) * T::from_f64(right - left);
            if p0.val() <= 0.0
                || p1.val() <= 0.0
                || ![p0, p1, q0, q1, hh].iter().all(|v| v.all_lanes_finite())
            {
                return Err(CreditError::InvalidInput);
            }
            let (pr, ao) = interval_terms_from_values([p0, p1, q0, q1, hh], left, right, start);
            self.protection += pr;
            self.accrual += scale * ao;
            (left, p0, q0) = (right, p1, q1);
        }
        let df = if payment == end { p0 } else { point(payment).0 };
        if !df.all_lanes_finite() || df.val() <= 0.0 {
            return Err(CreditError::InvalidInput);
        }
        self.premium += T::from_f64(alpha) * (df * q0);
        Ok(())
    }

    fn valuation(self, cds: &CreditDefaultSwap) -> Result<CdsValuation<T>, CreditError> {
        let unit_protection = T::from_f64(1.0 - cds.recovery_rate) * self.protection;
        let unit_risky_annuity = self.premium + self.accrual;
        if !unit_risky_annuity.val().is_finite() {
            return Err(CreditError::InvalidInput);
        }
        // A nonfinite tangent on a finite annuity has the same legacy error
        // as a zero denominator. A nonfinite cash amount must never be skipped.
        if unit_risky_annuity.val() == 0.0 || !unit_risky_annuity.all_lanes_finite() {
            return Err(CreditError::ZeroRiskyAnnuity);
        }
        let coupon = T::from_f64(cds.notional * cds.running_spread);
        if !coupon.all_lanes_finite() {
            return Err(CreditError::InvalidInput);
        }
        let protection = T::from_f64(cds.notional) * unit_protection;
        let premium = coupon * self.premium;
        let aod = coupon * self.accrual;
        let fair_spread = unit_protection / unit_risky_annuity;
        let net = protection - premium - aod;
        if ![protection, premium, aod, fair_spread, net]
            .iter()
            .all(|v| v.all_lanes_finite())
        {
            return Err(CreditError::InvalidInput);
        }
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
        Self::price_periods(cds, discount, credit, 0.0, None)
    }

    /// Prices a CDS with explicit protection start and accrual dates.
    ///
    /// Times are year fractions from the curves' common reference date.
    /// Supply one contiguous `(start, end)` period per payment, with payment
    /// on or after the accrual end. Protection starts at `step_in`. Coupons
    /// ending by that time are excluded. Accrual on default runs linearly
    /// from the contractual start, including any pre-step-in accrual.
    /// Survival is measured at accrual end and discounting at payment.
    /// Any upfront cash or accrued rebate is valued separately.
    pub fn try_price_with_accruals<T: Real>(
        cds: &CreditDefaultSwap,
        discount: &impl YieldTermStructure<T>,
        credit: &SurvivalProbabilityCurve<T>,
        step_in: f64,
        periods: &[(f64, f64)],
    ) -> Result<CdsValuation<T>, CreditError> {
        if discount.reference_date() != credit.reference_date
            || !step_in.is_finite()
            || step_in < 0.0
            || periods.len() != cds.payment_times.len()
            || periods.last().is_none_or(|&(_, end)| step_in >= end)
            || periods.windows(2).any(|w| w[0].1 != w[1].0)
        {
            return Err(CreditError::InvalidInput);
        }
        Self::price_periods(cds, discount, credit, step_in, Some(periods))
    }

    fn price_periods<T: Real>(
        cds: &CreditDefaultSwap,
        discount: &impl YieldTermStructure<T>,
        credit: &SurvivalProbabilityCurve<T>,
        step_in: f64,
        periods: Option<&[(f64, f64)]>,
    ) -> Result<CdsValuation<T>, CreditError> {
        TapeScope::rollback_on_err(|| {
            cds.validate()?;
            credit.validate_nodes()?;
            let knots = exact_curve_knots(discount.integration_knots(), &credit.pillar_times);
            let mut units = CdsUnits::zero();
            let point = |t| (discount.discount_factor(t), credit.survival_probability(t));
            for (i, coupon @ (start, end, _)) in cds.coupons(periods).enumerate() {
                let payment = cds.payment_times[i];
                if !start.is_finite()
                    || !end.is_finite()
                    || start < 0.0
                    || start >= end
                    || end > payment
                {
                    return Err(CreditError::InvalidInput);
                }
                if i == 0 && step_in < start {
                    units.add_coupon(
                        (step_in, start, 0.0),
                        step_in,
                        start,
                        &knots,
                        credit,
                        point,
                    )?;
                }
                units.add_coupon(coupon, step_in, payment, &knots, credit, point)?;
            }
            units.valuation(cds)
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
    /// Quarterly payments with a final short period at the quoted maturity.
    pub maturity_years: f64,
    pub par_spread: f64,
}

/// Quarterly CDS payment times in years, including a final short period at
/// the exact maturity. Generated schedules use [ql_time::MAX_SCHEDULE_PERIODS].
pub fn quarterly_cds_payment_times(maturity_years: f64) -> Result<Vec<f64>, CreditError> {
    let n = (maturity_years * 4.0).ceil() as usize;
    if !(1..=ql_time::MAX_SCHEDULE_PERIODS).contains(&n) {
        return Err(CreditError::InvalidInput);
    }
    let mut payment_times = Vec::new();
    payment_times
        .try_reserve_exact(n)
        .map_err(|_| CreditError::InvalidInput)?;
    payment_times.extend((1..n).map(|i| i as f64 * 0.25));
    payment_times.push(maturity_years);
    Ok(payment_times)
}

fn benchmark_cds(quote: CdsQuote, recovery_rate: f64) -> Result<CreditDefaultSwap, CreditError> {
    Ok(CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        running_spread: quote.par_spread,
        recovery_rate,
        payment_times: quarterly_cds_payment_times(quote.maturity_years)?,
        accrual_fractions: Vec::new(),
    })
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
        if discount.reference_date != reference_date
            || !recovery_rate.is_finite()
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
        let discount =
            ql_curves::DiscountCurve::try_new(reference_date, discount.times, discount.discounts)
                .map_err(|_| CreditError::InvalidInput)?;
        let times = quotes.iter().map(|q| q.maturity_years).collect();
        let mut curve = Self::try_new(reference_date, times, vec![0.; quotes.len()])?;
        for (k, &quote) in quotes.iter().enumerate() {
            let cds = benchmark_cds(quote, recovery_rate)?;
            let mut f = |lambda: f64| {
                curve.hazard_rates[k] = lambda;
                IsdaCdsEngine::try_price(&cds, &discount, &curve).map(|v| v.npv)
            };
            let mut hi = 5.0;
            while f(hi)? < 0. {
                hi *= 2.;
                if !hi.is_finite() {
                    return Err(CreditError::Solver("CDS hazard not bracketed".into()));
                }
            }
            let root = try_brent_solve(&mut f, 0., hi, 0., 300, |e| {
                CreditError::Solver(e.to_string())
            })?;
            let mut best = root;
            let mut best_abs = f(root)?.abs();
            for candidate in [root.next_down(), root.next_up()] {
                if candidate >= 0. && candidate <= hi {
                    let abs = f(candidate)?.abs();
                    if abs < best_abs {
                        best = candidate;
                        best_abs = abs;
                    }
                }
            }
            curve.hazard_rates[k] = best;
        }
        Ok(curve)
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
            .collect::<Result<_, _>>()?;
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
                let v = IsdaCdsEngine::try_price(&cds_quotes[i], &dcurve, &hcurve)?;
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
            .filter(|s| s.iter().all(|v| v.is_finite()))
            .ok_or_else(|| CreditError::Solver("singular credit IFT Jacobian".into()))?;
        Ok(Self {
            curve,
            quotes: quotes.to_vec(),
            sensitivity: sens,
            discount,
            recovery_rate,
        })
    }
    fn project_hazard_adjoint(
        &self,
        total: TapeVar<f64>,
        vars: &[TapeVar<f64>],
        guard: TapeGuard,
    ) -> (f64, Vec<f64>) {
        let adj = TapeScope::gradient_from(total);
        let gradient: Vec<f64> = vars.iter().map(|v| adj.gradient(*v)).collect();
        let _ = guard.stop();
        let q = self.sensitivity.transpose() * DVector::from_vec(gradient);
        (total.val, q.iter().copied().collect())
    }
    pub fn value_and_par_cs01<F>(&self, f: F) -> (f64, Vec<f64>)
    where
        F: FnOnce(&SurvivalProbabilityCurve<TapeVar<f64>>) -> TapeVar<f64>,
    {
        if self.curve.validate_nodes().is_err()
            || self.sensitivity.nrows() != self.curve.hazard_rates.len()
            || self.sensitivity.iter().any(|v| !v.is_finite())
        {
            return (f64::NAN, vec![f64::NAN; self.sensitivity.ncols()]);
        }
        let guard = TapeScope::guard_with_capacity(16_384);
        let vars: Vec<_> = self
            .curve
            .hazard_rates
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let c = self.curve.to_ad(&vars);
        let out = f(&c);
        self.project_hazard_adjoint(out, &vars, guard)
    }

    /// Price a CDS portfolio and project its hazard adjoint to par quote CS01s.
    /// Shares curve values and coupon prefixes across trades in input order.
    /// Invalid schedules or malformed calibration data give NaN values.
    pub fn value_and_par_cs01_portfolio<D>(
        &self,
        portfolio: &[CreditDefaultSwap],
        discount: &D,
    ) -> (f64, Vec<f64>)
    where
        D: YieldTermStructure<f64>,
    {
        let invalid = || (f64::NAN, vec![f64::NAN; self.sensitivity.ncols()]);
        if self.curve.validate_nodes().is_err()
            || self.sensitivity.nrows() != self.curve.hazard_rates.len()
            || portfolio.iter().any(|cds| cds.validate().is_err())
        {
            return invalid();
        }
        let knots = exact_curve_knots(discount.integration_knots(), &self.curve.pillar_times);
        let mut times = vec![0.0];
        for cds in portfolio {
            times.extend_from_slice(&cds.payment_times);
        }
        let horizon = times.iter().copied().fold(0.0, f64::max);
        times.extend(knots.iter().copied().take_while(|&t| t < horizon));
        sort_knots(&mut times);

        let (pv, risk) = self.value_and_par_cs01(|curve| {
            // Integrate hazard once in time order; cache both factors at exact
            // contractual endpoints, including those a single ULP apart.
            let mut cache = Vec::with_capacity(times.len());
            let mut pillar = 0;
            let mut left = 0.0;
            let mut cumulative = TapeVar::zero();
            for &t in &times {
                while pillar < curve.pillar_times.len() && curve.pillar_times[pillar] <= t {
                    let right = curve.pillar_times[pillar];
                    cumulative += curve.hazard_rates[pillar] * (right - left);
                    left = right;
                    pillar += 1;
                }
                let mut integral = cumulative;
                if t > left {
                    let index = pillar.min(curve.hazard_rates.len() - 1);
                    integral += curve.hazard_rates[index] * (t - left);
                }
                cache.push((
                    TapeVar::from_f64(discount.discount_factor(t)),
                    (-integral).exp(),
                ));
            }
            let point = |t: f64| {
                let index = times
                    .binary_search_by(|x| x.total_cmp(&t))
                    .expect("all CDS integration and payment times are cached");
                cache[index]
            };

            // A strip shares cumulative legs up to the first different
            // payment or accrual. Shorter trades can reuse a longer strip.
            let mut prefix = Vec::new();
            let mut total = TapeVar::zero();
            for cds in portfolio {
                let mut units = CdsUnits::zero();
                for (i, coupon @ (_, end, alpha)) in cds.coupons(None).enumerate() {
                    if let Some(&(t, a, cached)) = prefix.get(i)
                        && (t, a) == (end, alpha)
                    {
                        units = cached;
                    } else {
                        prefix.truncate(i);
                        if units
                            .add_coupon(coupon, 0.0, end, &knots, curve, point)
                            .is_err()
                        {
                            return TapeVar::from_f64(f64::NAN);
                        }
                        prefix.push((end, alpha, units));
                    }
                }
                match units.valuation(cds) {
                    Ok(value) => total += value.npv,
                    Err(CreditError::ZeroRiskyAnnuity) => continue,
                    Err(_) => return TapeVar::from_f64(f64::NAN),
                }
            }
            total
        });
        if pv.is_finite() && risk.iter().all(|v| v.is_finite()) {
            (pv, risk)
        } else {
            invalid()
        }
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

impl<T: Real> JltRatingMigrationSpec<T> {
    fn valid_shape(&self) -> bool {
        let m = self.generator_matrix.len();
        m >= 2
            && self.generator_matrix.iter().all(|r| r.len() == m)
            && self.risk_premium_multipliers.len() >= m
            && self.downgrade_step_up_spreads.len() >= m
            && self.initial_rating_index < m - 1
    }
}

/// JLT zero spread in decimal units at the specified horizon. Under
/// fractional recovery of Treasury the zero pays R on default at maturity.
///
/// The separate unit-face bond pays annual rates over actual year fractions,
/// with recovery at the first scheduled date following default. The last
/// date redeems principal and may differ from the probability horizon.
/// A zero-coupon bond without dates redeems at that horizon.
pub fn try_evaluate_jlt_rating_migration_credit<T: Real>(
    spec: &JltRatingMigrationSpec<T>,
) -> Result<JltMigrationValuation<T>, CreditError> {
    let m = spec.generator_matrix.len();
    let t = spec.horizon_years;
    if !spec.valid_shape()
        || !t.is_finite()
        || t < 0.
        || !spec.base_coupon_rate.all_lanes_finite()
        || !spec.risk_free_rate.all_lanes_finite()
        || !spec.recovery_rate.all_lanes_finite()
        || !(0.0..=1.0).contains(&spec.recovery_rate.val())
        || spec
            .risk_premium_multipliers
            .iter()
            .chain(&spec.downgrade_step_up_spreads)
            .any(|x| !x.all_lanes_finite() || x.val() < 0.)
        || spec.payment_times.iter().any(|x| !x.is_finite() || *x < 0.)
        || spec.payment_times.windows(2).any(|x| x[1] <= x[0])
        || (spec.payment_times.is_empty()
            && t > 0.
            && (spec.base_coupon_rate.val() != 0.
                || spec.downgrade_step_up_spreads[..m - 1]
                    .iter()
                    .any(|x| x.val() != 0.)))
    {
        return Err(CreditError::InvalidInput);
    }
    TapeScope::rollback_on_err(|| {
        use structural_and_migration::{Migration, discounted_fraction};
        let mut q = vec![T::zero(); m * m];
        migration_generator(
            &spec.generator_matrix,
            &spec.risk_premium_multipliers,
            &mut q,
        )
        .map_err(|_| CreditError::InvalidInput)?;
        let law =
            |dt| Migration::new(&q, m, T::from_f64(dt)).map_err(|e| CreditError::Solver(e.into()));
        let mut period = law(t)?;
        let i = spec.initial_rating_index;
        let n = m - 1;
        let row: Vec<_> = period.row(i).collect();
        let survival = period.log_scale[i].exp() * period.live_mass(period.live_row(i));
        let default = row[n];
        let down = row[i + 1..n]
            .iter()
            .copied()
            .fold(T::zero(), |sum, x| sum + x);
        let spread = period.spread(i, spec.recovery_rate);

        // Propagate from the previous payment. This keeps incremental
        // recovery after cumulative default has rounded to one.
        let dates = if spec.payment_times.is_empty() {
            std::slice::from_ref(&t)
        } else {
            &spec.payment_times[..]
        };
        let mut live = vec![T::zero(); n];
        let mut next = live.clone();
        let mut weights = live.clone();
        let mut log_scale = T::zero();
        let mut base = T::zero();
        let mut uplift = T::zero();
        let mut previous = 0.;
        for (k, &date) in dates.iter().enumerate() {
            let dt = date - previous;
            if period.time.val() != dt {
                period = law(dt)?;
            }
            let (increment, delta) = if k == 0 {
                live.copy_from_slice(period.live_row(i));
                (period.default_probability(i), period.log_scale[i])
            } else {
                let (d, delta) = period.advance(i, &live, &mut next, &mut weights);
                std::mem::swap(&mut live, &mut next);
                (period.default_mass(d, delta), delta)
            };
            let discount = -spec.risk_free_rate * date;
            base += discounted_fraction(log_scale + discount, spec.recovery_rate, increment);
            log_scale += delta;
            let rate = live
                .iter()
                .zip(&spec.downgrade_step_up_spreads)
                .fold(T::zero(), |sum, (&p, &x)| sum + p * x);
            let principal = if k + 1 == dates.len() {
                T::one()
            } else {
                T::zero()
            };
            base += discounted_fraction(
                log_scale + discount,
                principal + spec.base_coupon_rate * dt,
                period.live_mass(&live),
            );
            uplift += discounted_fraction(log_scale + discount, rate, T::from_f64(dt));
            previous = date;
        }
        let price = base + uplift;
        if row
            .iter()
            .chain(&[survival, down, spread, price, uplift])
            .any(|x| !x.all_lanes_finite())
        {
            return Err(CreditError::Solver("non-finite migration valuation".into()));
        }
        Ok(JltMigrationValuation {
            transition_probabilities: row,
            survival_probability: survival,
            default_probability: default,
            downgrade_probability: down,
            step_up_bond_price: price,
            step_up_coupon_pv_uplift: uplift,
            implied_credit_spread: spread,
        })
    })
}

/// Compatibility wrapper. Bad dimensions retain the empty-row unit sentinel.
/// Other failures return a non-finite report.
pub fn evaluate_jlt_rating_migration_credit<T: Real>(
    spec: &JltRatingMigrationSpec<T>,
) -> JltMigrationValuation<T> {
    try_evaluate_jlt_rating_migration_credit(spec).unwrap_or_else(|_| {
        let (row, zero, one) = if spec.valid_shape() {
            let nan = T::from_f64(f64::NAN);
            (vec![nan; spec.generator_matrix.len()], nan, nan)
        } else {
            (Vec::new(), T::zero(), T::one())
        };
        JltMigrationValuation {
            transition_probabilities: row,
            survival_probability: one,
            default_probability: zero,
            downgrade_probability: zero,
            step_up_bond_price: one,
            step_up_coupon_pv_uplift: zero,
            implied_credit_spread: zero,
        }
    })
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
        inv_pttc[h] = ql_math::inv_norm_cdf(
            pttc.max_val(T::from_f64(1e-15))
                .min_val(T::one() - T::from_f64(1e-15)),
        );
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

pub mod lando;
pub use lando::*;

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
    let ann_surv = discounted_annuity(rt, t);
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
/// Annual IG/HY/default transitions, truncated matrix logarithm and
/// Israel–Rosenthal–Wei diagonal adjustment. The third state is absorbing.
/// A zero order retains the legacy first-order convention.
/// Panics on invalid transition data or an unrepresentable result.
pub fn compute_lando_israel_generator_logarithm_and_migration<T: Real>(
    s: &LandoIsraelGeneratorLogarithmSpec<T>,
) -> LandoIsraelGeneratorLogarithmReport<T> {
    try_compute_lando_israel_generator_logarithm_and_migration(s)
        .expect("valid credit migration inputs")
}

/// Checked migration with fractional recovery of Treasury. The equivalent
/// maturity cash is one on survival and R on default, so the common risk-free
/// discount cancels from the zero-coupon spread, including its short-time limit.
pub fn try_compute_lando_israel_generator_logarithm_and_migration<T: Real>(
    s: &LandoIsraelGeneratorLogarithmSpec<T>,
) -> Result<LandoIsraelGeneratorLogarithmReport<T>, CreditError> {
    TapeScope::rollback_on_err(|| {
        if !s.fractional_horizon_years.all_lanes_finite()
            || s.fractional_horizon_years.val() < 0.0
            || !s.recovery_rate.all_lanes_finite()
            || !(0.0..=1.0).contains(&s.recovery_rate.val())
            || !s.risk_free_rate.all_lanes_finite()
            || s.transition_matrix_3x3.iter().any(|row| {
                row.iter()
                    .any(|x| !x.all_lanes_finite() || !(0.0..=1.0).contains(&x.val()))
                    || (row.iter().map(|x| x.val()).sum::<f64>() - 1.0).abs() > 64.0 * f64::EPSILON
            })
            || s.transition_matrix_3x3[2].map(|x| x.val()) != [0.0, 0.0, 1.0]
            || s.transition_matrix_3x3[2]
                .iter()
                .any(Real::has_nonzero_derivative_lanes)
        {
            return Err(CreditError::InvalidInput);
        }
        let x: [[T; 3]; 3] = std::array::from_fn(|i| {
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
            if power.iter().flatten().any(|x| !x.all_lanes_finite()) {
                return Err(CreditError::Solver("nonfinite migration logarithm".into()));
            }
            if k < order {
                if power
                    .iter()
                    .flatten()
                    .all(|x| x.val() == 0.0 && !x.has_nonzero_derivative_lanes())
                {
                    break;
                }
                let mut next = [[T::zero(); 3]; 3];
                mat_mul_flat(
                    power.as_flattened(),
                    x.as_flattened(),
                    next.as_flattened_mut(),
                    3,
                );
                power = next;
            }
        }
        let mut reg = [[T::zero(); 3]; 3];
        let mut repaired = T::zero();
        for i in 0..2 {
            let mut row = T::zero();
            for j in 0..3 {
                if i != j {
                    if raw[i][j].val() < 0.0 {
                        repaired -= raw[i][j];
                    } else {
                        reg[i][j] = raw[i][j];
                        row += raw[i][j];
                    }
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
        let tau = s.fractional_horizon_years;
        let law = structural_and_migration::Migration::new(reg.as_flattened(), 3, tau)
            .map_err(|e| CreditError::Solver(e.into()))?;
        let frac = law.matrix::<3>();
        let spread = law.spread(0, s.recovery_rate) * 1e4;
        if raw
            .iter()
            .flatten()
            .chain(reg.iter().flatten())
            .chain(frac.iter().flatten())
            .chain([&err, &repaired, &spread])
            .any(|x| !x.all_lanes_finite())
        {
            return Err(CreditError::Solver("nonfinite migration result".into()));
        }
        Ok(LandoIsraelGeneratorLogarithmReport {
            raw_generator_matrix: raw,
            regularized_generator_matrix: reg,
            generator_row_sum_max_error: err,
            off_diagonal_negativity_repaired: repaired,
            fractional_transition_matrix: frac,
            ig_to_default_fractional_pd: frac[0][2],
            hy_to_default_fractional_pd: frac[1][2],
            migration_adjusted_ig_spread_bps: spread,
        })
    })
}

pub mod structural_and_migration;
pub use structural_and_migration::*;

pub mod dated_isda;
pub use dated_isda::*;
pub mod dated_risky_bond;
pub use dated_risky_bond::*;
mod affine_default_cash;
pub mod conditional_affine_bond;
pub use conditional_affine_bond::*;
pub mod dated_cds_option;
pub use dated_cds_option::*;
pub mod dated_affine_cds_option;
pub use dated_affine_cds_option::*;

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

pub mod dated_tranche;
pub use dated_tranche::*;

pub mod spot_recovery;
pub use spot_recovery::*;

pub mod lhp_risk;
pub use lhp_risk::*;

pub mod lhp_layer;
pub use lhp_layer::*;

pub mod dated_affine_survival;
pub use dated_affine_survival::*;

pub mod dated_cds_engines;
pub use dated_cds_engines::*;

pub mod rpa_and_cls;
pub use rpa_and_cls::*;

pub mod index_cds_and_decomposition;
pub use index_cds_and_decomposition::*;

pub mod hawkes_dynamic_contagion;
pub use hawkes_dynamic_contagion::*;

pub mod markov_loss_smile;
pub use markov_loss_smile::*;

#[doc(hidden)]
pub mod __internal_test_hooks {
    use ql_ad::Real;

    pub fn ln_norm_cdf<T: Real>(z: T) -> T {
        crate::rpa_and_cls::ln_norm_cdf(z)
    }

    pub fn cum_h_to_normal_quantile<T: Real>(h: T) -> T {
        crate::rpa_and_cls::cum_h_to_normal_quantile(h)
    }

    pub fn ln_phi_interval<T: Real>(z_lo: T, z_hi: T) -> T {
        crate::rpa_and_cls::ln_phi_interval(z_lo, z_hi)
    }
}
