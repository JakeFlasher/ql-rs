//! Parametric `BetaCatRisk` catastrophe process (`QuantLib::BetaRisk` in
//! `ql/experimental/catbonds/catrisk.cpp`), deterministic Monte Carlo scenario-book
//! generation, analytical single-event/window loss checks, and par fair-spread solving.

use super::{
    BaseCoupon, CatAsOf, CatEntitlement, CatEvent, CatLossRule, CatMeasure, CatScenarioBook,
    DatedCatBond, DatedCatError as E, WeightedCatPath, finite,
};
use crate::cococat::PhiloxStream;
use ql_ad::{Dual2, Real, ScaledJetCoeff as Wide};
use ql_curves::{
    CashflowDiscount, Compounding, InterestRate, SwapValuationDates, YieldTermStructure,
    curve_time, discount_growth,
};
use ql_instruments::{DatedFixedBond, DatedFixedCoupon, OvernightMarket};
use ql_math::solve_monotone_spread_with_bracket;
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
        let lambda = years.recip();
        if !lambda.is_finite() {
            return Err(E::Terms("BetaCatRisk requires a finite arrival intensity"));
        }
        let m = mean / max_loss;
        let v = std_dev * std_dev / (max_loss * max_loss);
        let nu = m * (1. - m) / v - 1.;
        // Preserve the usual QuantLib shape calculation and seeded draws.
        // Near the variance boundary and at extreme cash scales, form the
        // difference in the original loss units before normalization.
        let (alpha, beta) = if nu.is_normal()
            && nu > f64::EPSILON.sqrt()
            && v.is_normal()
            && (max_loss * max_loss).is_normal()
            && (std_dev * std_dev).is_normal()
            && m < 1. - f64::EPSILON.sqrt()
        {
            (m * nu, (1. - m) * nu)
        } else {
            let w = Wide::from_f64;
            let rem = w(max_loss) - w(mean);
            let var = w(std_dev) * std_dev;
            let k = (rem * mean - var) / var / max_loss;
            ((k * mean).to_f64(), (k * rem).to_f64())
        };
        if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
            return Err(E::Terms(
                "BetaCatRisk shape parameters alpha, beta must be positive",
            ));
        }
        Ok(Self {
            max_loss,
            years,
            lambda,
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
        self.edge(loss).map_or(f64::NAN, |log_edge| {
            (log_edge + self.max_loss.ln() - loss.ln() - (self.max_loss - loss).ln()).exp()
        })
    }

    // Orient the argument toward the nearer endpoint, retaining the actual
    // distance to exhaustion when loss/M would round to one.
    fn oriented(&self, loss: f64) -> (f64, f64, f64, bool) {
        if loss <= self.max_loss / 2. {
            (self.alpha, self.beta, loss / self.max_loss, false)
        } else {
            (
                self.beta,
                self.alpha,
                (self.max_loss - loss) / self.max_loss,
                true,
            )
        }
    }

    // Below the smallest positive coordinate the leading power x^α
    // controls both the beta edge and the lower tail. The next relative
    // correction is at most β times the smallest subnormal.
    fn lower_shift(&self, loss: f64) -> f64 {
        let ratio = (Wide::from_f64(loss) / self.max_loss).scale_exp2(1074);
        self.alpha * ql_math::scaled_math::scaled_ln(ratio).to_f64()
    }

    fn edge(&self, loss: f64) -> Result<f64, E> {
        let (a, b, x, _) = self.oriented(loss);
        let edge =
            ql_math::try_log_beta_edge_f64(a, b, x.max(f64::from_bits(1))).map_err(|_| E::Value)?;
        Ok(if x == 0. {
            edge + self.lower_shift(loss)
        } else {
            edge
        })
    }

    fn tails(&self, loss: f64) -> Result<(f64, f64), E> {
        if loss <= 0. {
            return Ok((0., 1.));
        }
        if loss >= self.max_loss {
            return Ok((1., 0.));
        }
        let (a, b, x, flip) = self.oriented(loss);
        if x == 0. {
            let (p, q) = ql_math::try_incomplete_beta_tails_f64(a, b, f64::from_bits(1))
                .map_err(|_| E::Value)?;
            let shift = self.lower_shift(loss);
            return Ok((p * shift.exp(), q - p * shift.exp_m1()));
        }
        let (p, q) = ql_math::try_incomplete_beta_tails_f64(a, b, x).map_err(|_| E::Value)?;
        Ok(if flip { (q, p) } else { (p, q) })
    }

    /// Analytical CDF $P(X \leq x)$ of a single catastrophe event.
    pub fn single_event_cdf(&self, loss: f64) -> f64 {
        self.tails(loss).map_or(f64::NAN, |t| t.0)
    }

    /// Analytical exceedance probability $P(X > x)$.
    pub fn single_event_survival(&self, loss: f64) -> f64 {
        self.tails(loss).map_or(f64::NAN, |t| t.1)
    }

    // Integration by parts gives E[(X−k)+] = (mean−k) S(k) +
    // M x^α (1−x)^β / ((α+β) B(α,β)), x=k/M. This retains the
    // centered moment even for concentrated shapes with α+1 == α.
    fn stop_loss(&self, k: f64) -> Result<Wide, E> {
        if k <= 0. {
            return Ok(Wide::from_f64(self.mean));
        }
        if k >= self.max_loss {
            return Ok(Wide::ZERO);
        }
        let w = Wide::from_f64;
        let survival = self.tails(k)?.1;
        if k - self.mean >= self.max_loss - k {
            // At the upper edge use the truncated first moment of M−X,
            // so that both terms scale with the distance to the edge.
            let y = (self.max_loss - k) / self.max_loss;
            let q = ql_math::try_incomplete_beta_f64(self.beta + 1., self.alpha, y)
                .map_err(|_| E::Value)?;
            return Ok(w(self.max_loss - k) * survival - (w(self.max_loss) - w(self.mean)) * q);
        }
        let excess = (w(self.mean) - w(k)) * survival;
        let edge = Wide::from_log_product(self.max_loss, self.edge(k)?);
        Ok(excess + edge / (w(self.alpha) + w(self.beta)))
    }

    /// Exact analytical expected fractional principal loss $\mathbb{E}[L(X)]$ given a single event.
    pub fn single_event_expected_loss(&self, rule: CatLossRule) -> Result<f64, E> {
        match rule {
            CatLossRule::OccurrenceDigital { threshold }
            | CatLossRule::AggregateDigital { threshold } => {
                if !threshold.is_finite() || threshold <= 0.0 {
                    return Err(E::Terms("digital threshold must be positive"));
                }
                Ok(self.tails(threshold)?.1)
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
                let a = attachment;
                let b = exhaustion.min(self.max_loss);
                let width = exhaustion - a;
                // The exact band loss is the average survival across the layer.
                // Integrate in layer coordinates only when differencing nearly
                // equal stop losses is ill-conditioned.
                let loss = if width < 0.01 * a.min(self.max_loss - a).min(self.std_dev) {
                    let rule = ql_math::quadrature::gauss_legendre(8);
                    let mut sum = 0.;
                    for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                        sum += w * self.tails((0.5 * (1. + x)).mul_add(width, a))?.1;
                    }
                    0.5 * sum
                } else if b <= 0.5 * self.mean {
                    // In the lower tail subtract truncated first moments, not
                    // two stop losses both close to the unconditional mean.
                    let cap = |k| -> Result<Wide, E> {
                        if k > 0. && k / self.max_loss == 0. {
                            let (p, q) = self.tails(k)?;
                            return Ok(
                                Wide::from_f64(k) * (q + p * (self.alpha / (self.alpha + 1.)))
                            );
                        }
                        let p = ql_math::try_incomplete_beta_f64(
                            self.alpha + 1.,
                            self.beta,
                            k / self.max_loss,
                        )
                        .map_err(|_| E::Value)?;
                        Ok(Wide::from_f64(self.mean) * p + Wide::from_f64(k) * self.tails(k)?.1)
                    };
                    ((cap(b)? - cap(a)?) / width).to_f64()
                } else {
                    ((self.stop_loss(a)? - self.stop_loss(b)?) / width).to_f64()
                };
                Ok(finite(loss)?.clamp(0., 1.))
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
        let exceed = self.tails(threshold)?.1;
        let triggers = (Wide::from_f64(self.lambda) * yf * exceed).to_f64();
        finite(-(-triggers).exp_m1())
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
        let mean_n = finite(self.lambda * yf)?;
        let w = Wide::from_f64;
        let moment2 = w(self.std_dev) * self.std_dev + w(self.mean) * self.mean;
        Ok(BetaCatWindowMoments {
            year_fraction: yf,
            expected_event_count: mean_n,
            variance_event_count: mean_n,
            expected_aggregate_loss: finite(mean_n * self.mean)?,
            variance_aggregate_loss: finite((moment2 * mean_n).to_f64())?,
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

        let day_count = end
            .days()
            .checked_sub(as_of.days())
            .ok_or(E::Terms("simulation horizon outside date range"))?;
        let yf = DayCounter::ActActIsda.year_fraction(as_of, end, None, None);
        if !yf.is_finite() || yf <= 0.0 || day_count <= 0 {
            return Err(E::Terms("invalid simulation horizon"));
        }

        if self.lambda * yf > (isize::MAX as usize / size_of::<CatEvent>()) as f64 {
            return Err(E::Terms("expected events exceed path capacity"));
        }
        let rng = PhiloxRng::new(seed);
        let mut future = Vec::new();
        future
            .try_reserve_exact(n_paths)
            .map_err(|_| E::Terms("path count exceeds capacity"))?;

        for path_idx in 0..n_paths {
            let mut stream = PhiloxStream::from_rng(rng, path_idx as u64, false);
            let mut events = Vec::new();
            let mut tau = 0.;
            loop {
                let next = tau + stream.next_exponential(self.lambda);
                if next <= tau {
                    return Err(E::Terms("arrival clock cannot advance"));
                }
                if next > yf {
                    break;
                }
                tau = next;
                let frac = (tau / yf).clamp(0.0, 1.0);
                let day_offset = match cutoff {
                    // Strictly after `as_of`: partition (0, yf] across calendar days `as_of + 1 ..= end`.
                    CatAsOf::ThroughToday => ((frac * day_count as f64).floor() as i32)
                        .saturating_add(1)
                        .clamp(1, day_count),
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
            }
            future.push(WeightedCatPath {
                weight: 1.0,
                events,
            });
        }

        CatScenarioBook::new(as_of, cutoff, measure, known, future)
    }

    fn sample_beta_loss(&self, stream: &mut PhiloxStream) -> f64 {
        let ln_x = stream.next_log_gamma(self.alpha);
        let ln_y = stream.next_log_gamma(self.beta);
        let diff = ln_y - ln_x;
        if diff > 709.0 {
            Wide::from_log_product(self.max_loss, -diff).to_f64()
        } else if diff < -709.0 {
            self.max_loss
        } else {
            self.max_loss / (1.0 + diff.exp())
        }
    }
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
                self.bond.issue_date(),
                fixed_coupons,
                self.bond.principal_payments().to_vec(),
            )?;
            Self::from_fixed(&rebuilt, self.cover, self.vesting)
        }
    }
}

// Effective simple quote, using exactly the fixed bond's conversion.
struct FixedLeg<'a, T: Real> {
    coupon: &'a DatedFixedCoupon,
    tau: f64,
    annuity: T,
}
impl<T: Real> FixedLeg<'_, T> {
    fn rate<R: Real>(&self, s: R) -> Result<R, E> {
        let c = &self.coupon.rate;
        let rate = InterestRate::try_new(s, c.day_counter().clone(), c.compounding())
            .and_then(|r| r.equivalent_rate(Compounding::Simple, R::from_f64(self.tau)))
            .map_err(ql_instruments::DatedFixedBondError::from)?;
        Ok(rate.rate())
    }
}

fn fixed_root<T: Real>(legs: &[FixedLeg<'_, T>], target: T) -> Result<T, E> {
    let residual = |s: f64| -> Result<f64, E> {
        let mut pv = 0.;
        for leg in legs {
            pv += leg.annuity.val() * leg.rate(s)?;
        }
        finite(pv - target.val())
    };
    let (root, _) = solve_monotone_spread_with_bracket(
        -target.val(),
        target.val().signum() * 0.25,
        128,
        E::Terms("failed to solve fixed cat par spread"),
        |s| Ok(residual(s).ok()),
    )?;
    let s = Dual2::<1>::variable(root, 0);
    let mut pv = T::zero();
    let mut slope = T::zero();
    let mut curvature = 0.;
    for leg in legs {
        let rate = leg.rate(s)?;
        pv += leg.annuity * rate.val;
        slope += leg.annuity * rate.d1[0];
        curvature += leg.annuity.val() * rate.d2[0][0];
    }
    ql_instruments::try_lift_cashflow_rate(
        root,
        || pv - target,
        slope,
        curvature,
        |s| {
            let mut price = T::zero();
            for leg in legs {
                price += leg.annuity * leg.rate(s)?;
            }
            Ok(price - target)
        },
        |_| E::Value,
    )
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
    ql_ad::TapeScope::rollback_on_err(|| {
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

        let disc = CashflowDiscount::new(discount, clock, dates.npv_date)?;
        let settle_df = disc.at(dates.settlement)?;
        let paths = bond.checked_paths(book, dates, owner, discount.reference_date())?;
        let w = Wide::from_f64;
        let mut target_terms = Vec::new();
        let mut annuity = T::zero();
        let mut fixed = Vec::new();
        // Work per unit of gross entitled face. Separate the payment lag
        // from the haircut and any contractual premium on redemption.
        for pr in bond
            .bond
            .principal_payments()
            .iter()
            .filter(|p| dates.entitled(p.payment_date))
        {
            let df = disc.at(pr.payment_date)?;
            let lag = if (settle_df.val() - df.val()).abs() <= f64::EPSILON.sqrt() * df.val() {
                let t = |d| curve_time(clock, discount.reference_date(), d);
                let (s, p) = (t(dates.settlement), t(pr.payment_date));
                if s == p {
                    T::zero()
                } else {
                    df * discount_growth(
                        discount,
                        s,
                        discount.discount_factor(s),
                        p,
                        discount.discount_factor(p),
                    )
                }
            } else {
                settle_df - df
            };
            let loss = paths.average(|p| p.loss(pr.payment_date));
            let haircut = if loss <= 0.5 {
                w(pr.face_repaid) - w(pr.amount) + w(pr.amount) * loss
            } else {
                w(pr.face_repaid) - w(pr.amount) * paths.average(|p| p.fraction(pr.payment_date))
            };
            target_terms.push((w(pr.face_repaid) / gross_face, [lag, T::one()]));
            target_terms.push((haircut / gross_face, [df, T::one()]));
        }
        for (i, c) in bond.coupons.iter().enumerate() {
            let Some(p) = c.factor(&paths, dates, owner, bond.vesting) else {
                continue;
            };
            if p == 0. {
                continue;
            }
            let df = disc.at(c.pay)?;
            let weight = w(p) / gross_face;
            match &c.base {
                BaseCoupon::Ibor(x) => {
                    let (amount, accrual) = x.project(book.as_of(), ibor, 0.)?;
                    target_terms.push((-weight, [df, amount]));
                    annuity += T::sum_products(&[(weight, [df, accrual])]);
                }
                BaseCoupon::Fixed(_) => {
                    let fc = &bond.bond.fixed_coupons()[i];
                    let tau = fc.rate.day_counter().year_fraction(
                        fc.accrual_start,
                        fc.accrual_end,
                        Some(fc.reference_start),
                        Some(fc.reference_end),
                    );
                    let pv01 = T::sum_products(&[(weight * fc.notional * tau, [df])]);
                    annuity += pv01;
                    fixed.push(FixedLeg {
                        coupon: fc,
                        tau,
                        annuity: pv01,
                    });
                }
            }
        }
        let target = finite(T::sum_products(&target_terms))?;
        if !annuity.all_lanes_finite() || annuity.val() <= 0. {
            return Err(E::Terms(
                "entitled risky coupon annuity is zero; par spread is undefined",
            ));
        }
        // A coupon accruing for exactly one compounding period also pays
        // linear interest, independent of the quote frequency.
        if fixed.iter().all(|l| match l.coupon.rate.compounding() {
            Compounding::Simple => true,
            Compounding::Compounded(f) => l.tau == 1. / f.periods_per_year() as f64,
            _ => false,
        }) {
            let root = finite(target / annuity)?;
            for leg in fixed {
                leg.rate(root.val())?;
            }
            Ok(root)
        } else {
            fixed_root(&fixed, target)
        }
    })
}
