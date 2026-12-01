//! Parametric `BetaCatRisk` catastrophe process (`QuantLib::BetaRisk` in
//! `ql/experimental/catbonds/catrisk.cpp`), deterministic Monte Carlo scenario-book
//! generation, analytical single-event/window loss checks, and par fair-spread solving.

use super::{
    BaseCoupon, CatAsOf, CatCouponVesting, CatEntitlement, CatEvent, CatLossRule, CatMeasure,
    CatScenarioBook, DatedCatBond, DatedCatError as E, WeightedCatPath, finite,
};
use ql_ad::{Dual2, Real, try_ift_lift_1d};
use ql_curves::{
    CashflowDiscount, Compounding, InterestRate, SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{DatedFixedBond, DatedFixedCoupon, OvernightMarket};
use ql_math::brent_solve;
use ql_mc::PhiloxRng;
use ql_time::{Date, DayCounter};

/// Theoretical compound-Poisson count and aggregate-severity moments over a date window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BetaCatWindowMoments {
    pub year_fraction: f64,
    pub expected_event_count: f64,
    pub variance_event_count: f64,
    pub expected_aggregate_loss: f64,
    pub variance_aggregate_loss: f64,
}

/// Parametric catastrophe peril matching `QuantLib::BetaRisk(maxLoss, years, mean, stdDev)`.
///
/// Events arrive as a homogeneous Poisson process with annual rate $\lambda = 1 / \text{years}$,
/// and independent severities follow $M \cdot \text{Beta}(\alpha, \beta)$ on $(0, M)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BetaCatRisk {
    max_loss: f64,
    years: f64,
    lambda: f64,
    mean: f64,
    std_dev: f64,
    alpha: f64,
    beta: f64,
}

impl BetaCatRisk {
    pub fn try_new(max_loss: f64, years: f64, mean: f64, std_dev: f64) -> Result<Self, E> {
        if ![max_loss, years, mean, std_dev]
            .iter()
            .all(|x| x.is_finite())
            || max_loss <= 0.0
            || years <= 0.0
            || mean <= 0.0
            || mean >= max_loss
            || std_dev <= 0.0
        {
            return Err(E::Terms(
                "BetaCatRisk requires finite max_loss > mean > 0, years > 0, and std_dev > 0",
            ));
        }
        let variance = std_dev * std_dev;
        let max_variance = mean * (max_loss - mean);
        if !variance.is_finite() || !max_variance.is_finite() || variance >= max_variance {
            return Err(E::Terms(
                "BetaCatRisk requires std_dev^2 < mean * (max_loss - mean)",
            ));
        }
        let normalized_mean = mean / max_loss;
        let normalized_var = variance / (max_loss * max_loss);
        let nu = normalized_mean * (1.0 - normalized_mean) / normalized_var - 1.0;
        let alpha = normalized_mean * nu;
        let beta = (1.0 - normalized_mean) * nu;
        if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
            return Err(E::Terms(
                "BetaCatRisk shape parameters alpha, beta must be positive",
            ));
        }
        Ok(Self {
            max_loss,
            years,
            lambda: 1.0 / years,
            mean,
            std_dev,
            alpha,
            beta,
        })
    }

    pub fn new(max_loss: f64, years: f64, mean: f64, std_dev: f64) -> Result<Self, E> {
        Self::try_new(max_loss, years, mean, std_dev)
    }

    pub fn max_loss(&self) -> f64 {
        self.max_loss
    }

    pub fn years(&self) -> f64 {
        self.years
    }

    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    pub fn mean(&self) -> f64 {
        self.mean
    }

    pub fn std_dev(&self) -> f64 {
        self.std_dev
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Analytical density $f_X(x)$ of a single catastrophe severity $X \in (0, \text{max\_loss})$.
    pub fn single_event_pdf(&self, loss: f64) -> f64 {
        if !loss.is_finite() || loss <= 0.0 || loss >= self.max_loss {
            return 0.0;
        }
        let u = loss / self.max_loss;
        let log_pdf = (self.alpha - 1.0) * u.ln() + (self.beta - 1.0) * (-u).ln_1p()
            - ln_beta(self.alpha, self.beta)
            - self.max_loss.ln();
        log_pdf.exp()
    }

    /// Analytical CDF $\mathbb{P}(X \le x) = I_{x / M}(\alpha, \beta)$ of a single catastrophe event.
    pub fn single_event_cdf(&self, loss: f64) -> f64 {
        if loss.is_nan() {
            return f64::NAN;
        }
        if loss <= 0.0 {
            return 0.0;
        }
        if loss >= self.max_loss {
            return 1.0;
        }
        regularized_incomplete_beta(loss / self.max_loss, self.alpha, self.beta)
    }

    /// Analytical exceedance probability $\mathbb{P}(X > x) = I_{1 - x / M}(\beta, \alpha)$.
    pub fn single_event_survival(&self, loss: f64) -> f64 {
        if loss.is_nan() {
            return f64::NAN;
        }
        if loss <= 0.0 {
            return 1.0;
        }
        if loss >= self.max_loss {
            return 0.0;
        }
        regularized_incomplete_beta(1.0 - loss / self.max_loss, self.beta, self.alpha)
    }

    /// Exact analytical expected fractional principal loss $\mathbb{E}[L(X)]$ given a single event.
    pub fn single_event_expected_loss(&self, rule: CatLossRule) -> Result<f64, E> {
        match rule {
            CatLossRule::OccurrenceDigital { threshold }
            | CatLossRule::AggregateDigital { threshold } => {
                if !threshold.is_finite() || threshold <= 0.0 {
                    return Err(E::Terms("digital threshold must be positive"));
                }
                Ok(self.single_event_survival(threshold))
            }
            CatLossRule::OccurrenceLayer {
                attachment,
                exhaustion,
            }
            | CatLossRule::AggregateLayer {
                attachment,
                exhaustion,
            } => {
                if !attachment.is_finite()
                    || !exhaustion.is_finite()
                    || attachment < 0.0
                    || exhaustion <= attachment
                {
                    return Err(E::Terms("invalid layer attachment/exhaustion"));
                }
                if attachment >= self.max_loss {
                    return Ok(0.0);
                }
                let a = (attachment / self.max_loss).clamp(0.0, 1.0);
                let b = (exhaustion / self.max_loss).clamp(0.0, 1.0);
                // E[X * 1_{a < U <= b}] = mean * (I_b(alpha + 1, beta) - I_a(alpha + 1, beta)).
                let trunc_first_moment = self.mean
                    * (regularized_incomplete_beta(b, self.alpha + 1.0, self.beta)
                        - regularized_incomplete_beta(a, self.alpha + 1.0, self.beta));
                let prob_in_band = regularized_incomplete_beta(b, self.alpha, self.beta)
                    - regularized_incomplete_beta(a, self.alpha, self.beta);
                let prob_exhaust = regularized_incomplete_beta(1.0 - b, self.beta, self.alpha);
                let expected = ((trunc_first_moment - attachment * prob_in_band)
                    / (exhaustion - attachment)
                    + prob_exhaust)
                    .clamp(0.0, 1.0);
                Ok(expected)
            }
        }
    }

    /// Exact occurrence-digital loss probability $1 - \exp(-\lambda T \, \mathbb{P}(X \ge K))$ over `[start, end]`.
    pub fn digital_loss_probability(
        &self,
        start: Date,
        end: Date,
        threshold: f64,
    ) -> Result<f64, E> {
        if start > end || !threshold.is_finite() || threshold <= 0.0 {
            return Err(E::Terms("invalid digital window or threshold"));
        }
        let yf = DayCounter::ActActIsda.year_fraction(start, end, None, None);
        let exceed = self.single_event_survival(threshold);
        Ok(-(-self.lambda * yf * exceed).exp_m1())
    }

    /// Exact compound-Poisson count and aggregate-severity moments on `[start, end]` under `ActActIsda`.
    pub fn window_aggregate_moments(
        &self,
        start: Date,
        end: Date,
    ) -> Result<BetaCatWindowMoments, E> {
        if start > end {
            return Err(E::Terms("window start cannot follow end"));
        }
        let yf = DayCounter::ActActIsda.year_fraction(start, end, None, None);
        let mean_n = self.lambda * yf;
        Ok(BetaCatWindowMoments {
            year_fraction: yf,
            expected_event_count: mean_n,
            variance_event_count: mean_n,
            expected_aggregate_loss: mean_n * self.mean,
            variance_aggregate_loss: mean_n * (self.std_dev * self.std_dev + self.mean * self.mean),
        })
    }

    /// Deterministically simulate `n_paths` equal-weight future paths over `(as_of, end]`
    /// and package them into a [`CatScenarioBook`] (`CatAsOf::ThroughToday`).
    pub fn simulate_scenario_book(
        &self,
        as_of: Date,
        end: Date,
        measure: CatMeasure,
        recognition_lag_days: u32,
        n_paths: usize,
        seed: u64,
    ) -> Result<CatScenarioBook, E> {
        self.simulate_conditional_scenario_book(
            as_of,
            CatAsOf::ThroughToday,
            measure,
            Vec::new(),
            end,
            recognition_lag_days,
            n_paths,
            seed,
        )
    }

    /// Conditional version of [`Self::simulate_scenario_book`] supporting pre-existing `known` events
    /// and explicit [`CatAsOf`] information cutoff.
    #[allow(clippy::too_many_arguments)]
    pub fn simulate_conditional_scenario_book(
        &self,
        as_of: Date,
        cutoff: CatAsOf,
        measure: CatMeasure,
        known: Vec<CatEvent>,
        end: Date,
        recognition_lag_days: u32,
        n_paths: usize,
        seed: u64,
    ) -> Result<CatScenarioBook, E> {
        if n_paths == 0 {
            return Err(E::Terms("n_paths must be strictly positive"));
        }
        if end < as_of {
            return Err(E::Terms("simulation end precedes as_of"));
        }
        let lag = i32::try_from(recognition_lag_days)
            .map_err(|_| E::Terms("recognition lag outside date range"))?;

        if end == as_of {
            let paths = vec![WeightedCatPath {
                weight: 1.0,
                events: Vec::new(),
            }];
            return CatScenarioBook::new(as_of, cutoff, measure, known, paths);
        }

        let day_count = end.days() - as_of.days();
        let yf = DayCounter::ActActIsda.year_fraction(as_of, end, None, None);
        if !yf.is_finite() || yf <= 0.0 || day_count <= 0 {
            return Err(E::Terms("invalid simulation horizon"));
        }

        let rng = PhiloxRng::new(seed);
        let mut future = Vec::with_capacity(n_paths);

        for path_idx in 0..n_paths {
            let mut stream = RngStream::new(rng, path_idx as u64);
            let mut events = Vec::new();
            let mut tau = stream.next_exponential(self.lambda);
            while tau <= yf {
                let frac = (tau / yf).clamp(0.0, 1.0);
                let day_offset = match cutoff {
                    // Strictly after `as_of`: partition (0, yf] across calendar days `as_of + 1 ..= end`.
                    CatAsOf::ThroughToday => {
                        ((frac * day_count as f64).floor() as i32 + 1).clamp(1, day_count)
                    }
                    CatAsOf::BeforeToday => (frac * day_count as f64).round() as i32,
                }
                .clamp(0, day_count);

                let occurred = Date::from_days(
                    as_of
                        .days()
                        .checked_add(day_offset)
                        .ok_or(E::Terms("event date overflow"))?,
                );
                let recognized = Date::from_days(
                    occurred
                        .days()
                        .checked_add(lag)
                        .ok_or(E::Terms("recognition date overflow"))?,
                );
                let severity = self.sample_beta_loss(&mut stream);
                events.push(CatEvent {
                    occurred,
                    recognized,
                    severity,
                });
                tau += stream.next_exponential(self.lambda);
            }
            future.push(WeightedCatPath {
                weight: 1.0,
                events,
            });
        }

        CatScenarioBook::new(as_of, cutoff, measure, known, future)
    }

    fn sample_beta_loss(&self, stream: &mut RngStream) -> f64 {
        let ln_x = stream.next_log_gamma(self.alpha);
        let ln_y = stream.next_log_gamma(self.beta);
        let diff = ln_y - ln_x;
        if diff > 709.0 {
            0.0
        } else if diff < -709.0 {
            self.max_loss
        } else {
            self.max_loss / (1.0 + diff.exp())
        }
    }
}

struct RngStream {
    rng: PhiloxRng,
    path: u64,
    step: u32,
    uniform_buf: [f64; 4],
    uniform_idx: usize,
    normal_buf: [f64; 4],
    normal_idx: usize,
}

impl RngStream {
    fn new(rng: PhiloxRng, path: u64) -> Self {
        Self {
            rng,
            path,
            step: 0,
            uniform_buf: [0.0; 4],
            uniform_idx: 4,
            normal_buf: [0.0; 4],
            normal_idx: 4,
        }
    }

    fn next_uniform(&mut self) -> f64 {
        if self.uniform_idx >= 4 {
            self.uniform_buf = self.rng.uniform4(self.path, self.step);
            self.step = self.step.wrapping_add(1);
            self.uniform_idx = 0;
        }
        let u = self.uniform_buf[self.uniform_idx];
        self.uniform_idx += 1;
        u
    }

    fn next_normal(&mut self) -> f64 {
        if self.normal_idx >= 4 {
            self.normal_buf = self.rng.normal4(self.path, self.step);
            self.step = self.step.wrapping_add(1);
            self.normal_idx = 0;
        }
        let z = self.normal_buf[self.normal_idx];
        self.normal_idx += 1;
        z
    }

    fn next_exponential(&mut self, lambda: f64) -> f64 {
        -self.next_uniform().ln() / lambda
    }

    // Exact log-Gamma(shape, 1) draw using Marsaglia–Tsang for shape >= 1
    // and the exact log(Gamma(shape + 1)) + ln(U) / shape identity for 0 < shape < 1.
    fn next_log_gamma(&mut self, shape: f64) -> f64 {
        let (a, boost) = if shape < 1.0 {
            (shape + 1.0, self.next_uniform().ln() / shape)
        } else {
            (shape, 0.0)
        };
        let d = a - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.next_normal();
            let v_root = 1.0 + c * z;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_uniform();
            let z2 = z * z;
            if u < 1.0 - 0.0331 * z2 * z2 || u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
                return (d * v).ln() + boost;
            }
        }
    }
}

// ============================================================================
// Special functions: Lanczos ln_gamma and Lentz incomplete beta I_x(a, b)
// ============================================================================

fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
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
    if z < 0.5 {
        let sin_pi = (std::f64::consts::PI * z).sin();
        return std::f64::consts::PI.ln() - sin_pi.ln() - ln_gamma(1.0 - z);
    }
    let z_m1 = z - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z_m1 + i as f64);
    }
    let t = z_m1 + 7.5;
    0.5 * std::f64::consts::TAU.ln() + (z_m1 + 0.5) * t.ln() - t + sum.ln()
}

fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let sym_threshold = (a + 1.0) / (a + b + 2.0);
    if x > sym_threshold {
        return 1.0 - regularized_incomplete_beta(1.0 - x, b, a);
    }
    let log_front = a * x.ln() + b * (-x).ln_1p() - ln_beta(a, b);
    let front = log_front.exp() / a;
    (front * betacf(a, b, x)).clamp(0.0, 1.0)
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const TINY: f64 = 1e-30;
    const EPS: f64 = 3e-15;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

// ============================================================================
// Par Fair-Spread Solver & Coupon-Spread Rebuilder on `DatedCatBond`
// ============================================================================

impl DatedCatBond {
    /// Return a copy of this [`DatedCatBond`] with all coupon spreads (for IBOR cat bonds)
    /// or fixed coupon rates (for fixed-coupon cat bonds) set to `spread`.
    pub fn with_coupon_spread(&self, spread: f64) -> Result<Self, E> {
        if !spread.is_finite() {
            return Err(E::Terms("coupon spread must be finite"));
        }
        if self.coupons.is_empty() {
            return Err(E::Terms(
                "cannot set coupon spread on a zero-coupon cat bond",
            ));
        }
        let is_ibor = matches!(self.coupons[0].base, BaseCoupon::Ibor(_));
        if is_ibor {
            let mut coupons = self.coupons.clone();
            for c in &mut coupons {
                if let BaseCoupon::Ibor(leg) = &mut c.base {
                    leg.spread = spread;
                }
            }
            Ok(Self {
                bond: self.bond.clone(),
                coupons,
                cover: self.cover,
                vesting: self.vesting,
            })
        } else {
            let fixed_coupons: Vec<DatedFixedCoupon> = self
                .bond
                .fixed_coupons()
                .iter()
                .map(|c| {
                    let rate = InterestRate::try_new(
                        spread,
                        c.rate.day_counter().clone(),
                        c.rate.compounding(),
                    )
                    .map_err(ql_instruments::DatedFixedBondError::from)?;
                    Ok(DatedFixedCoupon { rate, ..c.clone() })
                })
                .collect::<Result<_, E>>()?;
            let rebuilt = DatedFixedBond::try_new(
                self.issue_date(),
                fixed_coupons,
                self.bond.principal_payments().to_vec(),
            )?;
            Self::from_fixed(&rebuilt, self.cover, self.vesting)
        }
    }

    fn issue_date(&self) -> Date {
        let hi = self
            .bond
            .principal_payments()
            .first()
            .map_or(0, |p| p.payment_date.days() - 1);
        let mut lo = -1_000_000_i32;
        let mut right = hi;
        while lo < right {
            let mid = lo + (right - lo) / 2;
            if self.bond.outstanding_face(Date::from_days(mid)).is_ok() {
                right = mid;
            } else {
                lo = mid + 1;
            }
        }
        Date::from_days(lo)
    }
}

/// Solve for the uniform coupon spread (or fixed coupon rate) that prices `bond` to par
/// (`dirty_per_100 == 100.0`, `settlement_value == gross_remaining_face`) on `dates.settlement`.
pub fn solve_dated_cat_fair_spread<T: Real, D: YieldTermStructure<T> + ?Sized>(
    bond: &DatedCatBond,
    book: &CatScenarioBook,
    dates: SwapValuationDates,
    owner: CatEntitlement,
    discount: &D,
    clock: &DayCounter,
    ibor: Option<&OvernightMarket<'_, dyn YieldTermStructure<T> + '_>>,
) -> Result<T, E> {
    if bond.coupons.is_empty() {
        return Err(E::Terms("par fair spread requires at least one coupon"));
    }

    let gross_face: f64 = bond
        .bond
        .principal_payments()
        .iter()
        .filter(|p| dates.entitled(p.payment_date))
        .map(|p| p.face_repaid)
        .sum();
    if !gross_face.is_finite() || gross_face <= 0.0 {
        return Err(E::Terms("no entitled principal remaining at settlement"));
    }

    let settle_df = CashflowDiscount::new(discount, clock, dates.npv_date)?.at(dates.settlement)?;
    let target_npv = finite(settle_df * gross_face)?;

    if matches!(bond.coupons[0].base, BaseCoupon::Ibor(_)) {
        let zero_bond = bond.with_coupon_spread(0.0)?;
        let val0 = zero_bond.value(book, dates, owner, discount, clock, ibor)?;
        if !val0.ibor_spread_annuity.all_lanes_finite() || val0.ibor_spread_annuity.val() <= 0.0 {
            return Err(E::Terms(
                "entitled risky coupon annuity is zero; par spread is undefined",
            ));
        }
        return finite((target_npv - val0.discounted_expectation) / val0.ibor_spread_annuity);
    }

    // Fixed-coupon cat bond: exact closed-form when all coupons use Simple compounding;
    // Brent + analytical IFT for periodic/continuous coupon compounding.
    let all_simple = bond
        .bond
        .fixed_coupons()
        .iter()
        .all(|c| c.rate.compounding() == Compounding::Simple);
    if all_simple {
        let val0 = bond
            .with_coupon_spread(0.0)?
            .value(book, dates, owner, discount, clock, None)?;
        let val1 = bond
            .with_coupon_spread(1.0)?
            .value(book, dates, owner, discount, clock, None)?;
        let annuity = val1.discounted_expectation - val0.discounted_expectation;
        if !annuity.all_lanes_finite() || annuity.val() <= 0.0 {
            return Err(E::Terms(
                "entitled risky coupon annuity is zero; par spread is undefined",
            ));
        }
        return finite((target_npv - val0.discounted_expectation) / annuity);
    }

    let val0 = bond
        .with_coupon_spread(0.0)?
        .value(book, dates, owner, discount, clock, None)?;
    let disc = CashflowDiscount::new(discount, clock, dates.npv_date)?;
    let paths = book.paths(bond.cover);

    struct EntitledFixedLeg<T: Real> {
        tau: f64,
        risky_notional: f64,
        df: T,
        compounding: Compounding,
        day_counter: DayCounter,
    }
    let mut legs = Vec::with_capacity(bond.coupons.len());
    let mut domain_floor = f64::NEG_INFINITY;
    for (c, fc) in bond.coupons.iter().zip(bond.bond.fixed_coupons()) {
        if !dates.entitled(c.pay)
            || c.ex.is_some_and(|d| {
                d <= dates.settlement && !matches!(owner, CatEntitlement::HeldSince(h) if h < d)
            })
        {
            continue;
        }
        let tau = fc.rate.day_counter().year_fraction(
            fc.accrual_start,
            fc.accrual_end,
            Some(fc.reference_start),
            Some(fc.reference_end),
        );
        if !tau.is_finite() || tau <= 0.0 {
            continue;
        }
        let p = paths
            .iter()
            .map(|(w, lp)| {
                w * match bond.vesting {
                    CatCouponVesting::AtPayment => lp.fraction(c.pay),
                    CatCouponVesting::AtExOrPayment => lp.fraction(c.ex.unwrap_or(c.pay)),
                    CatCouponVesting::CalendarDayAccrual => lp.accrual(c.start, c.end),
                }
            })
            .sum::<f64>()
            .clamp(0.0, 1.0);
        let risky_notional = fc.notional * p;
        if risky_notional <= 0.0 {
            continue;
        }
        match fc.rate.compounding() {
            Compounding::Compounded(f)
            | Compounding::SimpleThenCompounded(f)
            | Compounding::CompoundedThenSimple(f) => {
                domain_floor = domain_floor.max(-(f.periods_per_year() as f64));
            }
            Compounding::Simple => {
                domain_floor = domain_floor.max(-1.0 / tau);
            }
            Compounding::Continuous => {}
        }
        legs.push(EntitledFixedLeg {
            tau,
            risky_notional,
            df: disc.at(c.pay)?,
            compounding: fc.rate.compounding(),
            day_counter: fc.rate.day_counter().clone(),
        });
    }
    if legs.is_empty() {
        return Err(E::Terms(
            "entitled risky coupon annuity is zero; par spread is undefined",
        ));
    }

    let coupon_cash_scalar = |leg: &EntitledFixedLeg<T>, s: f64| -> Option<f64> {
        let ir = InterestRate::try_new(s, leg.day_counter.clone(), leg.compounding).ok()?;
        let simple = ir
            .equivalent_rate(Compounding::Simple, leg.tau)
            .ok()?
            .rate();
        let cash = leg.risky_notional * (simple * leg.tau);
        cash.is_finite().then_some(cash)
    };
    let primal_target = (target_npv - val0.principal_pv).val();
    let primal_res = |s: f64| -> Option<f64> {
        let mut pv = 0.0;
        for leg in &legs {
            pv += coupon_cash_scalar(leg, s)? * leg.df.val();
        }
        let r = pv - primal_target;
        r.is_finite().then_some(r)
    };

    let r0 = primal_res(0.0).ok_or(E::Value)?;
    let root = if r0 == 0.0 {
        0.0
    } else if r0 > 0.0 {
        let mut hi = 0.0_f64;
        let mut lo = if domain_floor.is_finite() {
            0.5 * domain_floor
        } else {
            -0.5
        };
        let mut bracketed = false;
        for _ in 0..64 {
            if let Some(rl) = primal_res(lo) {
                if rl <= 0.0 {
                    bracketed = true;
                    break;
                }
                hi = lo;
                lo = if domain_floor.is_finite() {
                    0.5 * (lo + domain_floor)
                } else {
                    2.0 * lo
                };
            } else {
                lo = 0.5 * (hi + lo);
            }
        }
        if !bracketed {
            return Err(E::Terms("failed to bracket negative fixed cat par spread"));
        }
        brent_solve(|s| primal_res(s).unwrap_or(f64::NAN), lo, hi, 1e-14, 128)
            .map_err(|_| E::Terms("failed to solve fixed cat par spread"))?
    } else {
        let mut lo = 0.0_f64;
        let mut hi = 0.25_f64;
        let mut bracketed = false;
        for _ in 0..64 {
            if let Some(rh) = primal_res(hi)
                && rh >= 0.0
            {
                bracketed = true;
                break;
            }
            lo = hi;
            hi *= 2.0;
        }
        if !bracketed {
            return Err(E::Terms("failed to bracket positive fixed cat par spread"));
        }
        brent_solve(|s| primal_res(s).unwrap_or(f64::NAN), lo, hi, 1e-14, 128)
            .map_err(|_| E::Terms("failed to solve fixed cat par spread"))?
    };

    let mut f_x = T::zero();
    let mut f_xx = 0.0_f64;
    let s_d2 = Dual2::<1>::variable(root, 0);
    for leg in &legs {
        let ir = InterestRate::try_new(s_d2, leg.day_counter.clone(), leg.compounding)
            .map_err(ql_instruments::DatedFixedBondError::from)?;
        let simple = ir
            .equivalent_rate(Compounding::Simple, Dual2::from_value(leg.tau))
            .map_err(ql_instruments::DatedFixedBondError::from)?
            .rate();
        let cash_d2 = simple * (leg.risky_notional * leg.tau);
        f_x += leg.df * cash_d2.d1[0];
        f_xx += leg.df.val() * cash_d2.d2[0][0];
    }

    try_ift_lift_1d(
        root,
        |s_cand: T| {
            let mut pv = val0.principal_pv;
            for leg in &legs {
                let Ok(ir) =
                    InterestRate::try_new(s_cand, leg.day_counter.clone(), leg.compounding)
                else {
                    return T::from_f64(f64::NAN);
                };
                let Ok(eq) = ir.equivalent_rate(Compounding::Simple, T::from_f64(leg.tau)) else {
                    return T::from_f64(f64::NAN);
                };
                pv += leg.df * (eq.rate() * (leg.risky_notional * leg.tau));
            }
            pv - target_npv
        },
        f_x,
        f_xx,
    )
    .map_err(|_| E::Value)
}
