//! Discounted default cash on a smooth interval, conditional on the original as-of information.
use crate::{
    AffineCondition, AffineDefaultInterval, AffineSurvivalError, DatedAffineSurvival, IsdaDiscount,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, sum_products};
use ql_math::scaled_math::log_ratio;
#[derive(Debug)]
pub(crate) enum CashError {
    Input,
    Integration,
    Numerical,
    Survival(AffineSurvivalError),
}
impl From<AffineSurvivalError> for CashError {
    fn from(e: AffineSurvivalError) -> Self {
        Self::Survival(e)
    }
}
type Result<T> = std::result::Result<T, CashError>;
pub(crate) fn finite<T: Real>(x: T) -> Result<T> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(CashError::Numerical)
}
pub(crate) fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0. && !x.has_nonzero_derivative_lanes()
}
/// Log discount at t and its local slope on the segment immediately after t.
/// Times are relative to the discount curve's own origin; no tiny DF division.
pub(crate) fn affine_discount_segment<T: Real>(d: &IsdaDiscount<T>, t: f64) -> Result<(T, T)> {
    if t < 0. || !t.is_finite() {
        return Err(CashError::Input);
    }
    let (v, r) = match d {
        IsdaDiscount::Flat(c) => (-c.rate * t, -c.rate),
        IsdaDiscount::LogLinear(c) => {
            let n = c.times.len();
            if n == 0 {
                return Err(CashError::Input);
            }
            let next = c.times.partition_point(|&v| v <= t);
            if next == 0 || n == 1 {
                let r = c.discounts[0].ln() / c.times[0];
                (r * t, r)
            } else {
                let j = next.min(n - 1);
                let i = j - 1;
                let r = log_ratio(c.discounts[j], c.discounts[i]) / (c.times[j] - c.times[i]);
                let base = if next == n { j } else { i };
                (
                    r.mul_add(T::from_f64(t - c.times[base]), c.discounts[base].ln()),
                    r,
                )
            }
        }
    };
    Ok((finite(v)?, finite(r)?))
}

// A calendar knot has an exact integer-day displacement. Other knots retain
// their supplied year fractions.
fn calendar_day(t: f64) -> Option<f64> {
    let day = (365. * t).round();
    (day.abs() <= u32::MAX as f64 && day / 365. == t).then_some(day)
}

fn rebase(t: f64, offset: f64) -> f64 {
    match calendar_day(t) {
        Some(day) => (day + offset) / 365.,
        None => t + offset / 365.,
    }
}

fn elapsed(a: f64, b: f64) -> f64 {
    match (calendar_day(a), calendar_day(b)) {
        (Some(lo), Some(hi)) => (hi - lo) / 365.,
        _ => b - a,
    }
}

/// Map the discount clock to the original credit clock, preserving the
/// local ACT/365F duration separately from both absolute endpoint times.
pub(crate) struct AffineCashClock {
    offset: f64,
    knots: Vec<(f64, f64)>,
}

impl AffineCashClock {
    pub(crate) fn new<T: Real>(discount: &IsdaDiscount<T>, law: &DatedAffineSurvival<T>) -> Self {
        let offset = (i64::from(discount.reference_date().days())
            - i64::from(law.reference_date().days())) as f64;
        let mut knots: Vec<_> = law
            .knot_times()
            .iter()
            .map(|&k| (rebase(k, -offset), k))
            .chain(discount.knots().iter().map(|&k| (k, rebase(k, offset))))
            .filter(|p| p.0 > 0.)
            .collect();
        knots.sort_by(|a, b| a.0.total_cmp(&b.0));
        knots.dedup_by(|a, b| a.0 == b.0);
        Self { offset, knots }
    }

    pub(crate) fn anchor(&self) -> f64 {
        self.offset / 365.
    }

    pub(crate) fn model_time(&self, t: f64) -> f64 {
        if let Ok(i) = self.knots.binary_search_by(|p| p.0.total_cmp(&t)) {
            self.knots[i].1
        } else {
            rebase(t, self.offset)
        }
    }

    pub(crate) fn between(&self, lo: f64, hi: f64) -> impl Iterator<Item = f64> + '_ {
        let first = self.knots.partition_point(|p| p.0 <= lo);
        let last = self.knots.partition_point(|p| p.0 < hi);
        self.knots[first..last].iter().map(|p| p.0)
    }

    pub(crate) fn window(&self, a: f64, b: f64) -> [f64; 5] {
        [
            self.anchor(),
            self.model_time(a),
            self.model_time(b),
            a,
            elapsed(a, b),
        ]
    }
}

/// Inputs on a single smooth interval; payout is linear in elapsed time and
/// discount is log-linear. An exogenous scale need not fit a binary64 cash row.
#[derive(Clone, Copy)]
pub(crate) struct AffineDefaultCash<T> {
    pub log_discount_start: T,
    pub log_discount_increment: T,
    pub payout_start: T,
    pub payout_end: T,
    pub scale: Wide,
}
#[derive(Clone, Copy)]
struct Sample<T> {
    cash: T,
    shape: f64,
    relaxation: f64,
}
fn combination<T: Real, const N: usize>(samples: [(f64, T); N]) -> T {
    sum_products(&samples.map(|(w, x)| (Wide::from_f64(w), [x])))
}

fn integrate<T: Real>(
    f: &mut impl FnMut(f64) -> Result<Sample<T>>,
    a: f64,
    b: f64,
    samples: [Sample<T>; 3],
    floors: (f64, f64, f64, bool),
    depth: u32,
    budget: &mut usize,
) -> Result<T> {
    if *budget < 2 || depth > 1080 {
        return Err(CashError::Integration);
    }
    *budget -= 2;
    let m = a + (b - a) * 0.5;
    let u = a + (m - a) * 0.5;
    let v = m + (b - m) * 0.5;
    if !(a < u && u < m && m < v && v < b) {
        return Err(CashError::Integration);
    }
    let [l, c, r] = samples;
    let x = f(u)?;
    let y = f(v)?;
    let agrees = |l: f64, x: f64, c: f64, y: f64, r: f64, floor: f64| {
        let old = l / 12. + c / 3. + r / 12.;
        let new = l / 24. + x / 6. + c / 12. + y / 6. + r / 24.;
        (new - old).abs()
            <= (2e-9
                * l.abs()
                    .max(x.abs())
                    .max(c.abs())
                    .max(y.abs())
                    .max(r.abs())
                    .max(floor))
            .max(8. * f64::from_bits(1))
    };
    // The undiscounted clock monitor is monotone and |Δlog D|≤4. Drop only
    // its refinement demand below a roundoff-sized bound on its whole area.
    let width = b - a;
    let relaxation_roundoff = floors.3
        && width * l.relaxation.max(r.relaxation) * (4. * width).exp() <= f64::EPSILON * floors.2;
    if agrees(l.shape, x.shape, c.shape, y.shape, r.shape, floors.0)
        && (relaxation_roundoff
            || agrees(
                l.relaxation,
                x.relaxation,
                c.relaxation,
                y.relaxation,
                r.relaxation,
                floors.2,
            ))
        && agrees(
            l.cash.val(),
            x.cash.val(),
            c.cash.val(),
            y.cash.val(),
            r.cash.val(),
            floors.1,
        )
    {
        // Richardson-corrected Simpson (Boole), including both endpoints.
        let w = (b - a) / 90.;
        return finite(combination([
            (7. * w, l.cash),
            (32. * w, x.cash),
            (12. * w, c.cash),
            (32. * w, y.cash),
            (7. * w, r.cash),
        ]));
    }
    let left = integrate(f, a, m, [l, x, c], floors, depth + 1, budget)?;
    let right = integrate(f, m, b, [c, y, r], floors, depth + 1, budget)?;
    finite(left + right)
}

/// Discounted mass for a linear default payment, retaining the state observed
/// at anchor. The caller splits credit and funding knots; times are absolute
/// model years. Integrate the *remaining mass*, not a potentially unresolved
/// sharp density. The exact whole mass is used even if all reported spot DFs
/// or survivals underflow.
pub(crate) fn affine_default_cash_segment<T: Real>(
    law: &DatedAffineSurvival<T>,
    condition: AffineCondition<T>,
    window: [f64; 5],
    cash: AffineDefaultCash<T>,
) -> Result<T> {
    let [anchor, left, right, age, duration] = window;
    let AffineDefaultCash {
        log_discount_start: l,
        log_discount_increment: v,
        payout_start: p,
        payout_end: q,
        scale,
    } = cash;
    if ![l, v, p, q].iter().all(Real::all_lanes_finite) || !scale.hi.is_finite() {
        return Err(CashError::Input);
    }
    let full = law.interval(window, condition)?;
    if duration == 0. || scale.is_zero() {
        return Ok(T::zero());
    }
    // Q(u) ≤ Q(left) and D is log-linear. If even the scale-separated
    // exponential is zero, every local cash jet has zero coefficients; this
    // is not a cutoff on a small binary64 probability or face amount.
    let upper = Wide::from_f64(full.log_survival_to_left.val())
        + Wide::from_f64(l.val())
        + Wide::from_f64(v.val().max(0.));
    if ql_math::scaled_math::scaled_exp(upper).is_zero() {
        return Ok(T::zero());
    }
    let dp = if p.shares_recorded_node(&q) {
        T::zero()
    } else {
        q - p
    };
    if passive_zero(v) && passive_zero(dp) {
        return Ok(full.discounted_mass(l, p, scale)?);
    }
    if v.val().abs() > 4. {
        // A huge discount change could otherwise conceal an interior maximum.
        let n = (v.val().abs() / 4.).ceil() as usize;
        if n > 4096 {
            return Err(CashError::Integration);
        }
        let mut terms = Vec::with_capacity(n);
        for j in 0..n {
            let z = j as f64 / n as f64;
            let w = (j + 1) as f64 / n as f64;
            let a = (right - left).mul_add(z, left);
            let b = if j + 1 == n {
                right
            } else {
                (right - left).mul_add(w, left)
            };
            if b <= a {
                return Err(CashError::Integration);
            }
            let sub = AffineDefaultCash {
                log_discount_start: v.mul_add(T::from_f64(z), l),
                log_discount_increment: v * (w - z),
                payout_start: dp.mul_add(T::from_f64(z), p),
                payout_end: dp.mul_add(T::from_f64(w), p),
                scale,
            };
            terms.push((
                Wide::from_f64(1.),
                [affine_default_cash_segment(
                    law,
                    condition,
                    [anchor, a, b, duration.mul_add(z, age), duration * (w - z)],
                    sub,
                )?],
            ));
        }
        return finite(sum_products(&terms));
    }
    // ∫ w dF = w(a)·M(a,b) + ∫ w′(z) M(u,b) dz. Use the equivalent
    // right-end form for decreasing payouts, avoiding a large subtraction.
    // When the payout starts at zero (accrued premium), a very fast default
    // must not be reconstructed by subtracting two almost complete coupons.
    let from_left = if p.val() == 0. && q.val() == 0. {
        v.val() >= 0.
    } else {
        p.val().abs() <= q.val().abs() * v.val().exp()
    };
    let price = |left| integrate_mass(law, condition, window, full, cash, dp, left);
    // When credit decays first, keep the short duration of a constant
    // recovery. Two full-period funding slopes would almost cancel. Fall
    // back to the discounted endpoint if the left reference overflows.
    if !from_left
        && passive_zero(dp)
        && full.log_survival_over_interval.val() < v.val().min(-1.)
        && let Ok(x) = ql_ad::TapeScope::rollback_on_err(|| price(true))
    {
        return Ok(x);
    }
    price(from_left)
}

fn integrate_mass<T: Real>(
    law: &DatedAffineSurvival<T>,
    condition: AffineCondition<T>,
    window: [f64; 5],
    full: AffineDefaultInterval<T>,
    cash: AffineDefaultCash<T>,
    dp: T,
    from_left: bool,
) -> Result<T> {
    let [anchor, left, right, age, duration] = window;
    let AffineDefaultCash {
        log_discount_start: l,
        log_discount_increment: v,
        payout_start: p,
        payout_end: q,
        scale,
    } = cash;
    let main = if from_left {
        full.discounted_mass(l, p, scale)?
    } else {
        full.discounted_mass(l + v, q, scale)?
    };
    let unit = -full.log_survival_over_interval.val().exp_m1();
    // A zero printed loss can still have a live initial-state/parameter
    // sensitivity on the Riccati relaxation time scale. Monitor that profile
    // independently so a smooth (or identically zero) primal cannot hide it.
    let (op_span, phase, changed_clock) = law.relaxation_geometry(left, right, duration)?;
    if !phase.is_finite() {
        return Err(CashError::Integration);
    }
    let fast = -(-phase).exp_m1();
    let median = if phase > 0. {
        -(-0.5 * fast).ln_1p() / phase
    } else {
        0.5
    };
    let mut sample = |z: f64| -> Result<Sample<T>> {
        let zero_mass = from_left && z == 1. || !from_left && z == 0.;
        if zero_mass {
            return Ok(Sample {
                cash: T::zero(),
                shape: 0.,
                relaxation: 0.,
            });
        }
        let (sub, rel) = if from_left && z == 0. || !from_left && z == 1. {
            (full, T::zero())
        } else {
            let u = (right - left).mul_add(z, left);
            // Just after an old origin, u can round back to the left knot.
            // A positive local span still lies in its right-hand bucket.
            let step = z * duration;
            if step <= 0. || step >= duration || u >= right {
                return Err(CashError::Integration);
            }
            let first = law.interval([anchor, left, u, age, step], condition)?;
            if from_left {
                let last = law.interval(
                    [
                        anchor,
                        u,
                        right,
                        duration.mul_add(z, age),
                        (1. - z) * duration,
                    ],
                    condition,
                )?;
                (
                    AffineDefaultInterval {
                        log_survival_to_left: full.log_survival_to_left,
                        log_survival_over_interval: last.log_survival_over_interval,
                    },
                    first.log_survival_over_interval,
                )
            } else {
                (first, T::zero())
            }
        };
        let f = if unit > 0. {
            (-sub.log_survival_over_interval.val().exp_m1() / unit) * rel.val().exp()
        } else if from_left {
            1. - z
        } else {
            z
        };
        let payout = dp.mul_add(T::from_f64(z), p);
        let dw = v.mul_add(payout, dp);
        let discount = (l + rel) + v * z;
        let (elapsed, remaining) = law.relaxation_position(left, right, duration, z, op_span)?;
        Ok(Sample {
            cash: sub.discounted_mass(discount, if from_left { dw } else { -dw }, scale)?,
            shape: f * (v.val() * z).exp(),
            relaxation: (v.val() * z).exp()
                * if phase < 1. {
                    if from_left { remaining } else { elapsed }
                } else if from_left {
                    (-phase * elapsed).exp() * -(-phase * remaining).exp_m1() / fast
                } else {
                    -(-phase * elapsed).exp_m1() / fast
                },
        })
    };
    let samples = [sample(0.)?, sample(0.5)?, sample(1.)?];
    let mut budget = 65_536;
    // Bound a representative integration scale from *inside* the half-mass
    // region. A single full-interval endpoint estimate would vastly overstate
    // the area of a narrow front; purely relative refinement of its negligible
    // exponential tail would waste the entire work budget.
    let mut width = 0.5;
    let mut interior = samples[1];
    let mut at = 0.5;
    while interior.shape < 0.5 * (v.val() * at).exp() {
        width *= 0.5;
        at = if from_left { width } else { 1. - width };
        if at <= 0. || at >= 1. || budget == 0 {
            return Err(CashError::Integration);
        }
        budget -= 1;
        interior = sample(at)?;
    }
    let endpoint = if from_left { samples[0] } else { samples[2] };
    let floors = (
        width * interior.shape,
        width * interior.cash.val().abs().max(endpoint.cash.val().abs()),
        (if from_left { median } else { 1. - median }) * v.val().min(0.).exp() * 0.5,
        changed_clock,
    );
    let correction = integrate(&mut sample, 0., 1., samples, floors, 0, &mut budget)?;
    finite(main + correction)
}
