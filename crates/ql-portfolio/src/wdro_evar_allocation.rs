//! Weighted loss EVaR with a type-infinity Wasserstein ball on asset returns.
use ql_ad::Real;
use std::fmt;
#[derive(Clone, Debug, PartialEq)]
pub enum WdroEvarError {
    InvalidInput(&'static str),
    SolverFailed,
}
impl fmt::Display for WdroEvarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for WdroEvarError {}
#[derive(Clone, Debug, PartialEq)]
pub struct WdroEvarSpec<T: Real = f64> {
    pub scenarios: Vec<Vec<T>>,
    /// Nonnegative scenario masses summing to one. Zero-mass rows are ignored.
    pub probabilities: Vec<T>,
    /// Confidence in (0,1). The tail probability is 1 - alpha.
    pub alpha: T,
    /// Maximum Euclidean displacement of each scenario.
    pub radius: T,
    pub risk_aversion: T,
    pub budget: T,
    /// Empty lower and upper vectors default to -1 and +1 respectively.
    pub lower_bounds: Vec<T>,
    pub upper_bounds: Vec<T>,
    pub max_iterations: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct WdroEvarReport<T: Real = f64> {
    pub weights: Vec<T>,
    /// Worst-case EVaR of losses (negative portfolio returns).
    pub evar: T,
    pub robust_mean: T,
    /// Variance under the common adverse shift attaining both robust mean and
    /// EVaR. This equals nominal variance, not a separate variance supremum.
    pub robust_variance: T,
    /// Best feasible objective minus a dual lower bound, including at the cap.
    pub duality_gap: T,
    pub iterations: usize,
    /// Selected subgradient of risk_aversion * evar - robust_mean at weights.
    pub gradient: Vec<T>,
}
use WdroEvarError::{InvalidInput, SolverFailed};

pub(crate) fn sum<T: Real>(v: &[T]) -> T {
    v.iter().copied().fold(T::zero(), |a, b| a + b)
}

pub(crate) fn dot<T: Real>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |s, (&x, &y)| s + x * y)
}

pub(crate) fn weighted_scenarios<'a, T: Real>(
    rows: &'a [Vec<T>],
    probabilities: &[T],
    n: usize,
) -> Result<(Vec<&'a [T]>, Vec<T>), WdroEvarError> {
    if n == 0
        || rows
            .iter()
            .any(|r| r.len() != n || r.iter().any(|x| !x.all_lanes_finite()))
        || probabilities.len() != rows.len()
        || probabilities
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.)
    {
        return Err(InvalidInput("invalid scenarios or probabilities"));
    }
    let total = probabilities
        .iter()
        .filter(|x| x.val() > 0.)
        .fold(T::zero(), |a, &p| a + p);
    if (total.val() - 1.).abs() > 1e-10 {
        return Err(InvalidInput("probabilities must sum to one"));
    }
    Ok(rows
        .iter()
        .zip(probabilities)
        .filter(|(_, p)| p.val() > 0.)
        .map(|(r, &p)| (r.as_slice(), p / total))
        .unzip())
}

// q log(q/p) - q + p, expanded in y = log(q/p) when q is close to p.
// Summing nonnegative terms retains tiny KL budgets on rare-event grids.
fn entropy_term<T: Real>(p: T, q: T, y: T) -> T {
    if y.val().abs() < 0.01 {
        let series = (2..=8)
            .rev()
            .fold(T::zero(), |s, k| (T::one() - y * s) / k as f64);
        q * y * y * series
    } else {
        q * (y - T::one()) + p
    }
}

// KL(q || p) = theta * E_q[x] - log Z, with x scaled into [-1,0].
// Solve using primals only. Lift the root once for all probability and loss jets.
pub(crate) fn empirical_tilt<T: Real>(
    loss: &[T],
    p: &[T],
    log_tail: T,
) -> Result<(T, Vec<T>), WdroEvarError> {
    if loss.iter().any(|x| !x.all_lanes_finite()) {
        return Err(SolverFailed);
    }
    let high = loss
        .iter()
        .map(|x| x.val())
        .fold(f64::NEG_INFINITY, f64::max);
    let mass = loss
        .iter()
        .zip(p)
        .filter(|(l, _)| l.val() == high)
        .fold(T::zero(), |s, (_, &p)| s + p);
    let range = high - loss.iter().map(|x| x.val()).fold(f64::INFINITY, f64::min);
    if !range.is_finite() {
        return Err(SolverFailed);
    }
    let log_mass = if mass.val() > 0.5 {
        let other: f64 = loss
            .iter()
            .zip(p)
            .filter(|(l, _)| l.val() < high)
            .map(|(_, p)| p.val())
            .sum();
        (-other).ln_1p()
    } else {
        mass.val().ln()
    };
    if range == 0. || log_mass >= log_tail.val() {
        return Ok((
            T::zero(),
            loss.iter()
                .zip(p)
                .map(|(l, &p)| if l.val() == high { p / mass } else { T::zero() })
                .collect(),
        ));
    }
    let x: Vec<_> = loss
        .iter()
        .map(|&l| (l - T::from_f64(high)) / range)
        .collect();
    let target = -log_tail;
    // Tiny budgets need an accurate log ratio for the dominant atom.
    // Center at that atom while the positive exponential remains bounded.
    let mode = p
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.val().total_cmp(&b.val()))
        .unwrap()
        .0;
    let center = x[mode].val();
    let near_mean = |t: f64| target.val() < 1e-8 && -t * center < 700.;
    let mut masses = vec![0.; x.len()];
    let mut residual = |t: f64| {
        let mut total = 0.;
        let shifted = near_mean(t);
        let reference = if shifted { center } else { 0. };
        for ((a, &v), &p) in masses.iter_mut().zip(&x).zip(p) {
            let y = t * (v.val() - reference);
            if shifted {
                let d = y.exp_m1();
                total += p.val() * d;
                *a = p.val() * (1. + d);
            } else {
                *a = p.val() * y.exp();
                total += *a;
            }
        }
        let (z, log_z) = if shifted {
            (1. + total, total.ln_1p())
        } else {
            (total, total.ln())
        };
        masses
            .iter()
            .zip(&x)
            .zip(p)
            .map(|((&a, &v), &p)| entropy_term(p.val(), a / z, t * (v.val() - reference) - log_z))
            .sum::<f64>()
            - target.val()
    };
    let (mut lo, mut hi) = (0., 1.);
    while residual(hi) < 0. {
        lo = hi;
        hi *= 2.;
        if !hi.is_finite() {
            return Err(SolverFailed);
        }
    }
    while hi > f64::MIN_POSITIVE && lo == 0. && residual(0.5 * hi) > 0. {
        hi *= 0.5;
    }
    for _ in 0..64 {
        let mid = lo + (hi - lo) * 0.5;
        if mid == lo || mid == hi {
            break;
        }
        if residual(mid) > 0. {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let residual_at_root = residual(hi);
    if !residual_at_root.is_finite() || residual_at_root.abs() > 1e-10 * target.val().min(1.) {
        return Err(SolverFailed);
    }
    let factors = |theta: T| {
        x.iter()
            .zip(p)
            .map(|(&v, &p)| p * (theta * v).exp())
            .collect::<Vec<_>>()
    };
    let a = factors(T::from_f64(hi));
    let z = sum(&a);
    let mean = dot(&a, &x) / z;
    let (mut variance, mut third) = (T::zero(), 0.);
    for (&v, &a) in x.iter().zip(&a) {
        let d = v - mean;
        let term = a / z * d * d;
        variance += term;
        third += term.val() * d.val();
    }
    let theta = ql_ad::try_ift_lift_1d(
        hi,
        |t| {
            let reference = T::from_f64(if near_mean(hi) { center } else { 0. });
            let log_z = if near_mean(hi) {
                x.iter()
                    .zip(p)
                    .fold(T::zero(), |s, (&v, &p)| {
                        s + p * (t * (v - reference)).exp_m1()
                    })
                    .ln_1p()
            } else {
                z.ln()
            };
            let r = a.iter().zip(&x).zip(p).fold(-target, |s, ((&a, &v), &p)| {
                s + entropy_term(p, a / z, t * (v - reference) - log_z)
            });
            r - T::from_f64(r.val())
        },
        variance * hi,
        variance.val() + hi * third,
    )
    .map_err(|_| SolverFailed)?;
    if theta.val() <= 0. {
        return Err(SolverFailed);
    }
    let q = factors(theta);
    let z = sum(&q);
    Ok((
        T::from_f64(range) / theta,
        q.into_iter().map(|a| a / z).collect(),
    ))
}

fn evaluate<T: Real>(
    s: &WdroEvarSpec<T>,
    rows: &[&[T]],
    p: &[T],
    w: Vec<T>,
) -> Result<WdroEvarReport<T>, WdroEvarError> {
    let loss: Vec<_> = rows.iter().map(|r| -dot(r, &w)).collect();
    let (_, q) = empirical_tilt(&loss, p, (-s.alpha).ln_1p())?;
    let mean = dot(p, &loss);
    let variance = loss
        .iter()
        .zip(p)
        .fold(T::zero(), |a, (&l, &p)| a + p * (l - mean) * (l - mean));
    // The shift -radius * w / ||w|| simultaneously maximizes every loss.
    let norm2 = dot(&w, &w);
    let norm = if norm2.val() > 0. {
        norm2.sqrt()
    } else {
        T::zero()
    };
    let shift = s.radius * norm;
    let factor = if norm.val() > 0. {
        (T::one() + s.risk_aversion) * s.radius / norm
    } else {
        T::zero()
    };
    let mut gradient: Vec<_> = w.iter().map(|&x| factor * x).collect();
    for ((r, &p), &q) in rows.iter().zip(p).zip(&q) {
        let m = p + s.risk_aversion * q;
        for (g, &x) in gradient.iter_mut().zip(*r) {
            *g -= m * x;
        }
    }
    let evar = dot(&q, &loss) + shift;
    let robust_mean = -mean - shift;
    if [evar, robust_mean, variance]
        .iter()
        .chain(&gradient)
        .any(|x| !x.all_lanes_finite())
    {
        return Err(SolverFailed);
    }
    Ok(WdroEvarReport {
        weights: w,
        evar,
        robust_mean,
        robust_variance: variance,
        duality_gap: T::zero(),
        iterations: 0,
        gradient,
    })
}

struct Bounds<T> {
    lo: Vec<T>,
    hi: Vec<T>,
    budget: T,
}

impl<T: Real> Bounds<T> {
    // The linear minimizer fills assets in order of increasing marginal cost.
    fn vertex(&self, cost: &[T]) -> Vec<T> {
        let mut order: Vec<_> = (0..cost.len()).collect();
        order.sort_by(|&i, &j| cost[i].val().total_cmp(&cost[j].val()));
        let mut w = self.lo.clone();
        let mut left = self.budget - sum(&w);
        for i in order {
            let take = left.min_val(self.hi[i] - self.lo[i]);
            w[i] += take;
            left -= take;
            if left.val() <= 0. {
                break;
            }
        }
        w
    }

    // Project -gradient onto feasible directions. The budget multiplier
    // lies between the cheapest receiver and the most expensive donor.
    // Clip outward-only coordinates before projection so an extreme cost
    // on a blocked asset cannot degrade the precision of the free step.
    fn descent(&self, w: &[T], g: &[T]) -> Vec<T> {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for (i, &x) in w.iter().enumerate() {
            if x.val() < self.hi[i].val() {
                min = min.min(g[i].val());
            }
            if x.val() > self.lo[i].val() {
                max = max.max(g[i].val());
            }
        }
        let span = T::from_f64((max - min).max(0.));
        let mut cone = Self {
            lo: vec![T::zero(); w.len()],
            hi: vec![T::zero(); w.len()],
            budget: T::zero(),
        };
        let mut d = vec![T::zero(); w.len()];
        for (i, &x) in w.iter().enumerate() {
            if g[i].val() < min || g[i].val() > max {
                continue;
            }
            if x.val() > self.lo[i].val() {
                cone.lo[i] = -span;
            }
            if x.val() < self.hi[i].val() {
                cone.hi[i] = span;
            }
            d[i] = T::from_f64(min) - g[i];
        }
        cone.project(&mut d);
        d
    }

    // Euclidean projection onto the intersection with the budget hyperplane.
    // Once the free set is known, recompute its common shift in T.
    fn project(&self, w: &mut [T]) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (i, x) in w.iter().enumerate() {
            lo = lo.min(x.val() - self.hi[i].val());
            hi = hi.max(x.val() - self.lo[i].val());
        }
        for _ in 0..64 {
            let t = 0.5 * lo + 0.5 * hi;
            if t == lo || t == hi {
                break;
            }
            let total = w
                .iter()
                .enumerate()
                .map(|(i, x)| (x.val() - t).clamp(self.lo[i].val(), self.hi[i].val()))
                .sum::<f64>();
            if total > self.budget.val() {
                lo = t
            } else {
                hi = t
            }
        }
        let mut free = 0;
        let mut excess = -self.budget;
        for (i, &x) in w.iter().enumerate() {
            excess += if x.val() - hi <= self.lo[i].val() {
                self.lo[i]
            } else if x.val() - hi >= self.hi[i].val() {
                self.hi[i]
            } else {
                free += 1;
                x
            };
        }
        let t = if free == 0 {
            T::from_f64(hi)
        } else {
            excess / free as f64
        };
        for (i, x) in w.iter_mut().enumerate() {
            *x = (*x - t).max_val(self.lo[i]).min_val(self.hi[i]);
        }
    }
}

// Positive homogeneity makes each subgradient a global linear lower bound.
// Mix consecutive supporting planes where their two minimizing vertices
// have equal cost. Re-minimize over the full box to certify the bound.
fn dual_bound<T: Real>(b: &Bounds<T>, old: &[T], g: &[T]) -> T {
    let v = b.vertex(g);
    let bound = dot(g, &v);
    if old.is_empty() {
        return bound;
    }
    let old_cost = dot(old, &v);
    if old_cost.val() <= bound.val() {
        return bound;
    }
    let u = b.vertex(old);
    let a = old_cost - dot(old, &u);
    let c = dot(g, &u) - bound;
    if a.val() <= 0. || c.val() <= 0. {
        return bound;
    }
    let t = a / (a + c);
    let mix: Vec<_> = old.iter().zip(g).map(|(&o, &g)| o + (g - o) * t).collect();
    dot(&mix, &b.vertex(&mix)).max_val(bound)
}

/// Minimize risk_aversion * worst-case EVaR - worst-case mean using projected
/// subgradient steps. At the cap a positive gap bounds the possible remaining
/// improvement. Success alone does not imply convergence.
/// AD follows the selected finite iteration path, including box and tail branches.
pub fn solve_wdro_evar<T: Real>(s: &WdroEvarSpec<T>) -> Result<WdroEvarReport<T>, WdroEvarError> {
    ql_ad::TapeScope::rollback_on_err(|| solve(s))
}

fn solve<T: Real>(s: &WdroEvarSpec<T>) -> Result<WdroEvarReport<T>, WdroEvarError> {
    let n = s.scenarios.first().map_or(0, Vec::len);
    let (rows, p) = weighted_scenarios(&s.scenarios, &s.probabilities, n)?;
    if [s.alpha, s.radius, s.risk_aversion, s.budget]
        .iter()
        .any(|x| !x.all_lanes_finite())
        || s.alpha.val() <= 0.
        || s.alpha.val() >= 1.
        || s.radius.val() < 0.
        || s.risk_aversion.val() < 0.
        || s.max_iterations == 0
    {
        return Err(InvalidInput(
            "invalid confidence, radius, risk aversion, budget or iteration cap",
        ));
    }
    let bounds = |v: &[T], default: f64| {
        if v.is_empty() {
            Ok(vec![T::from_f64(default); n])
        } else if v.len() != n || v.iter().any(|x| !x.all_lanes_finite()) {
            Err(InvalidInput("invalid bounds"))
        } else {
            Ok(v.to_vec())
        }
    };
    let b = Bounds {
        lo: bounds(&s.lower_bounds, -1.)?,
        hi: bounds(&s.upper_bounds, 1.)?,
        budget: s.budget,
    };
    let (low, high) = (sum(&b.lo).val(), sum(&b.hi).val());
    let tol = 1e-13 * (1. + s.budget.val().abs());
    if !low.is_finite()
        || !high.is_finite()
        || b.lo.iter().zip(&b.hi).any(|(l, h)| l.val() > h.val())
        || low > s.budget.val() + tol
        || high < s.budget.val() - tol
    {
        return Err(InvalidInput("infeasible bounds or budget"));
    }
    let mut w = vec![s.budget / n as f64; n];
    b.project(&mut w);
    let mut best = None;
    let mut previous: Vec<T> = Vec::new();
    let mut averaged = vec![T::zero(); n];
    let width =
        b.hi.iter()
            .zip(&b.lo)
            .fold(T::zero(), |a, (&h, &l)| a + (h - l) * (h - l));
    let mut lower = T::zero();
    let mut upper = T::zero();
    for k in 1..=s.max_iterations {
        if w.iter().any(|x| !x.all_lanes_finite()) || (sum(&w) - s.budget).val().abs() > tol * 100.
        {
            return Err(SolverFailed);
        }
        let report = evaluate(s, &rows, &p, w.clone())?;
        let value = s.risk_aversion * report.evar - report.robust_mean;
        let g = &report.gradient;
        let mut bound = dual_bound(&b, &previous, g);
        // More than two active loss planes can meet at an optimum.
        for (x, &y) in averaged.iter_mut().zip(g) {
            *x += (y - *x) * (2. / (k as f64 + 1.));
        }
        if k > 2 {
            bound = bound.max_val(dot(&averaged, &b.vertex(&averaged)));
        }
        lower = if k == 1 { bound } else { lower.max_val(bound) };
        previous.clone_from(g);
        if best.is_none() || value.val() < upper.val() {
            upper = value;
            best = Some(report);
        }
        let gap = upper - lower;
        let tolerance = 1e-11 * (1. + upper.val().abs());
        if !gap.all_lanes_finite() || !value.all_lanes_finite() || gap.val() < -tolerance {
            return Err(SolverFailed);
        }
        if gap.val() <= tolerance || k == s.max_iterations {
            let mut r = best.ok_or(SolverFailed)?;
            r.iterations = k;
            r.duality_gap = gap.max_val(T::zero());
            return Ok(r);
        }
        // A single linear minimization solves the risk-neutral or
        // deterministic problem exactly when the ambiguity radius is zero.
        if s.radius.val() == 0. && (rows.len() == 1 || s.risk_aversion.val() == 0.) {
            w = b.vertex(&previous);
            continue;
        }
        let direction = b.descent(&w, &previous);
        let norm2 = dot(&direction, &direction);
        if norm2.val() <= 0. {
            return Err(SolverFailed);
        }
        let step = ((value - lower) / norm2).min_val((width / norm2 / (k as f64).powi(2)).sqrt());
        for (x, d) in w.iter_mut().zip(direction) {
            *x += step * d;
        }
        b.project(&mut w);
    }
    Err(SolverFailed)
}

pub fn solve_evar_allocation<T: Real>(
    s: &WdroEvarSpec<T>,
) -> Result<WdroEvarReport<T>, WdroEvarError> {
    solve_wdro_evar(s)
}
