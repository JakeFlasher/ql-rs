//! Weighted loss EVaR with a type-infinity Wasserstein ball on asset returns.
use crate::allocation::column_norm;
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::sample_moments::{OrderedRiskSum, OrderedSum};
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
    let mut total = OrderedRiskSum::default();
    for &x in v {
        total.add(x);
    }
    total.value()
}

pub(crate) fn dot<T: Real>(a: &[T], b: &[T]) -> T {
    let (mut total, mut gross) = (0., 0.);
    for (&x, &y) in a.iter().zip(b) {
        if x.has_nonzero_derivative_lanes() || y.has_nonzero_derivative_lanes() {
            return crate::risk_measures::dot(a, b);
        }
        let p = x.val() * y.val();
        total += p;
        gross += p.abs();
    }
    if total.is_normal() && total.abs() >= gross * (a.len() as f64 * f64::EPSILON / 2e-13) {
        T::from_f64(total)
    } else {
        crate::risk_measures::dot(a, b)
    }
}

// Absolute radius times the length of the signed holdings. Compute
// directions in the same units to avoid overflowing the raw square or
// dividing a tiny radius by a huge notional before applying the weights.
fn shift_and_gradient<T: Real>(w: &[T], radius: T, gamma: T) -> (T, Vec<T>) {
    let unit = w.iter().map(|x| x.val().abs()).fold(0., f64::max);
    if unit == 0. {
        return (T::zero(), vec![T::zero(); w.len()]);
    }
    let mut direction: Vec<_> = w.iter().map(|&x| x / unit).collect();
    let length = dot(&direction, &direction).sqrt();
    for x in &mut direction {
        *x = (*x / length) * radius * (T::one() + gamma);
    }
    (radius * unit * length, direction)
}

pub(crate) fn weighted_returns<T: Real>(rows: &[&[T]], p: &[T]) -> Vec<T> {
    let mut column = Vec::with_capacity(rows.len());
    (0..rows[0].len())
        .map(|i| {
            column.clear();
            column.extend(rows.iter().map(|r| r[i]));
            dot(p, &column)
        })
        .collect()
}

// Accumulate the nominal and tilted returns separately. Adding γq to
// each p first can discard the entire risk contribution in a hedged book.
fn objective_gradient<T: Real>(
    s: &WdroEvarSpec<T>,
    rows: &[&[T]],
    p: &[T],
    w: &[T],
    q: Option<&[T]>,
) -> (T, Vec<T>) {
    let (shift, mut g) = shift_and_gradient(w, s.radius, s.risk_aversion);
    for (v, mean) in g.iter_mut().zip(weighted_returns(rows, p)) {
        *v -= mean;
    }
    if let Some(q) = q {
        for (v, tilted) in g.iter_mut().zip(weighted_returns(rows, q)) {
            *v -= s.risk_aversion * tilted;
        }
    }
    (shift, g)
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
    if y.val().abs() < 0.125 {
        // Leave at least twelve terms after differentiating the series.
        let series = (2..=12 + T::derivative_order().max(2))
            .rev()
            .fold(T::zero(), |s, k| (T::one() - y * s) / k as f64);
        q * y * y * series
    } else {
        q * (y - T::one()) + p
    }
}

// KL(q || p) = theta * E_q[x] - log Z, centered at the maximum loss.
// Solve for the primal first, then lift the root for all probability and loss jets.
pub(crate) fn empirical_tilt<T: Real>(
    loss: &[T],
    p: &[T],
    log_tail: T,
) -> Result<(T, Vec<T>), WdroEvarError> {
    if loss.iter().any(|x| !x.all_lanes_finite()) {
        return Err(SolverFailed);
    }
    // Keep the centering loss active so a common shift cancels before tilting.
    let &maximum = loss
        .iter()
        .max_by(|a, b| a.val().total_cmp(&b.val()))
        .ok_or(SolverFailed)?;
    let high = maximum.val();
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
    let target = -log_tail;
    // Tiny budgets need an accurate log ratio for the dominant atom.
    // Center at that atom while the positive exponential remains bounded.
    let mode = p
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.val().total_cmp(&b.val()))
        .unwrap()
        .0;
    let near_mean = |x: &[T], t: f64| target.val() < 1e-8 && -t * x[mode].val() < 700.;
    let mut masses = vec![0.; loss.len()];
    let mut residual = |x: &[T], t: f64| {
        let mut total = 0.;
        let shifted = near_mean(x, t);
        let reference = if shifted { x[mode].val() } else { 0. };
        for ((a, &v), &p) in masses.iter_mut().zip(x).zip(p) {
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
            .zip(x)
            .zip(p)
            .map(|((&a, &v), &p)| entropy_term(p.val(), a / z, t * (v.val() - reference) - log_z))
            .sum::<f64>()
            - target.val()
    };
    let (x, unit, mut lo, mut hi) =
        crate::risk_measures::bracket_tilt(loss, maximum, range, &mut residual)
            .ok_or(SolverFailed)?;
    let mut residual = |t| residual(&x, t);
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
    let kl_residual = |t: T, a: &[T], z: T| {
        let reference = T::from_f64(if near_mean(&x, hi) { x[mode].val() } else { 0. });
        let log_z = if near_mean(&x, hi) {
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
    };
    let theta = if T::derivative_order() > 2 {
        // The entire tilted distribution changes as the trial temperature moves.
        ql_ad::try_ift_lift_1d_iterated(hi, variance.val() * hi, |t| {
            let a = factors(t);
            kl_residual(t, &a, sum(&a))
        })
    } else {
        ql_ad::try_ift_lift_1d(
            hi,
            |t| kl_residual(t, &a, z),
            variance * hi,
            variance.val() + hi * third,
        )
    }
    .map_err(|_| SolverFailed)?;
    if theta.val() <= 0. {
        return Err(SolverFailed);
    }
    let q = factors(theta);
    let z = sum(&q);
    Ok((
        T::from_f64(unit) / theta,
        q.into_iter().map(|a| a / z).collect(),
    ))
}

fn loss_moments<T: Real>(loss: &[T], p: &[T]) -> (T, T) {
    let mean = dot(p, loss);
    let variance = loss
        .iter()
        .zip(p)
        .fold(T::zero(), |a, (&l, &p)| a + p * (l - mean) * (l - mean));
    (mean, variance)
}

fn evaluate<T: Real>(
    s: &WdroEvarSpec<T>,
    rows: &[&[T]],
    p: &[T],
    w: Vec<T>,
) -> Result<WdroEvarReport<T>, WdroEvarError> {
    let loss: Vec<_> = rows.iter().map(|r| -dot(r, &w)).collect();
    let (_, q) = empirical_tilt(&loss, p, (-s.alpha).ln_1p())?;
    let (mean, variance) = loss_moments(&loss, p);
    // The shift -radius * w / ||w|| simultaneously maximizes every loss.
    let (shift, gradient) = objective_gradient(s, rows, p, &w, Some(&q));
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

fn budget_residual<T: Real>(w: &[T], budget: f64) -> f64 {
    let mut total = OrderedSum::default();
    for x in w {
        total.add(x.val());
    }
    total.add(-budget);
    total.value()
}

impl<T: Real> Bounds<T> {
    fn fixed(&self, i: usize) -> bool {
        self.lo[i].val() == self.hi[i].val()
    }

    // Opposite fixed legs can dwarf the budget left for live holdings.
    fn remaining_budget(&self) -> T {
        let mut cash = OrderedRiskSum::default();
        cash.add(self.budget);
        for (i, &x) in self.lo.iter().enumerate() {
            if self.fixed(i) {
                cash.add(-x);
            }
        }
        cash.value()
    }

    // The full objective is homogeneous. On the slice where some
    // positions are fixed, its supporting planes have an intercept.
    // Infer it at the current book before rounding g_i times a large leg.
    fn support_intercept(&self, g: &mut [T], w: &[T], value: T) -> T {
        let mut fixed = false;
        for (i, v) in g.iter_mut().enumerate() {
            if self.fixed(i) && self.lo[i].val() != 0. {
                *v = T::zero();
                fixed = true;
            }
        }
        if fixed { value - dot(g, w) } else { T::zero() }
    }

    // The linear minimizer fills assets in order of increasing marginal cost.
    fn vertex(&self, cost: &[T]) -> Vec<T> {
        let mut order: Vec<_> = (0..cost.len()).filter(|&i| !self.fixed(i)).collect();
        order.sort_by(|&i, &j| cost[i].val().total_cmp(&cost[j].val()));
        // Locate the marginal asset without adding its lower bound back to
        // the budget. A loose short limit can erase the entire residual.
        let mut suffix = vec![0.; order.len() + 1];
        for j in (1..order.len()).rev() {
            suffix[j] = self.lo[order[j]].val() + suffix[j + 1];
        }
        let mut w = self.lo.clone();
        let mut left = self.remaining_budget().val();
        for (j, i) in order.into_iter().enumerate() {
            if left - suffix[j + 1] <= self.hi[i].val() {
                w[i] = T::zero();
                w[i] = (self.budget - sum(&w))
                    .max_val(self.lo[i])
                    .min_val(self.hi[i]);
                break;
            }
            w[i] = self.hi[i];
            left -= w[i].val();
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
        let budget = self.remaining_budget();
        for (i, x) in w.iter().enumerate() {
            if self.fixed(i) {
                continue;
            }
            lo = lo.min(x.val() - self.hi[i].val());
            hi = hi.max(x.val() - self.lo[i].val());
        }
        if lo > hi {
            w.copy_from_slice(&self.lo);
            return;
        }
        // A loose limit can be hundreds of binary exponents away from the
        // projected point. Stop at a feasible sum or adjacent floats.
        while lo < hi {
            let t = lo.midpoint(hi);
            if t == lo || t == hi {
                break;
            }
            let total = w
                .iter()
                .enumerate()
                .filter(|(i, _)| !self.fixed(*i))
                .map(|(i, x)| (x.val() - t).clamp(self.lo[i].val(), self.hi[i].val()))
                .sum::<f64>();
            if total > budget.val() {
                lo = t
            } else {
                hi = t;
                if total == budget.val() {
                    break;
                }
            }
        }
        let mut free = 0;
        let mut excess = OrderedRiskSum::default();
        excess.add(-budget);
        for (i, &x) in w.iter().enumerate() {
            if self.fixed(i) {
                continue;
            }
            excess.add(if x.val() - hi <= self.lo[i].val() {
                self.lo[i]
            } else if x.val() - hi >= self.hi[i].val() {
                self.hi[i]
            } else {
                free += 1;
                x
            });
        }
        let t = if free == 0 {
            T::from_f64(hi)
        } else {
            excess.value() / free as f64
        };
        for (i, x) in w.iter_mut().enumerate() {
            *x = if self.fixed(i) {
                self.lo[i]
            } else {
                (*x - t).max_val(self.lo[i]).min_val(self.hi[i])
            };
        }
    }
}

// Mix consecutive supporting planes where their two minimizing vertices
// have equal cost. Re-minimize over the full box to certify the bound.
fn dual_bound<T: Real>(b: &Bounds<T>, old: &[T], old_offset: T, g: &[T], offset: T) -> T {
    let v = b.vertex(g);
    let bound = offset + dot(g, &v);
    if old.is_empty() {
        return bound;
    }
    let old_cost = old_offset + dot(old, &v);
    if old_cost.val() <= bound.val() {
        return bound;
    }
    let u = b.vertex(old);
    let a = old_cost - (old_offset + dot(old, &u));
    let c = offset + dot(g, &u) - bound;
    if a.val() <= 0. || c.val() <= 0. {
        return bound;
    }
    let t = a / (a + c);
    let mix: Vec<_> = old.iter().zip(g).map(|(&o, &g)| o + (g - o) * t).collect();
    let offset = old_offset + (offset - old_offset) * t;
    (offset + dot(&mix, &b.vertex(&mix))).max_val(bound)
}

/// Minimize risk_aversion * worst-case EVaR - worst-case mean using projected
/// subgradient steps. At the cap a positive gap bounds the possible remaining
/// improvement. Success alone does not imply convergence.
/// When converged in a smooth or strictly active tied-loss regime, AD sensitivities
/// are lifted via implicit KKT Newton steps on the active face.
pub fn solve_wdro_evar<T: Real>(s: &WdroEvarSpec<T>) -> Result<WdroEvarReport<T>, WdroEvarError> {
    ql_ad::TapeScope::rollback_on_err(|| solve(s))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoxState {
    Lower,
    Upper,
    Free,
}

struct LuFactor {
    lu: Vec<Vec<f64>>,
    perm: Vec<usize>,
}

impl LuFactor {
    fn factor(mat: &[Vec<f64>]) -> Option<Self> {
        let n = mat.len();
        if n == 0 || mat.iter().any(|r| r.len() != n) {
            return None;
        }
        let mut max_entry = 0.0_f64;
        for row in mat {
            for &v in row {
                if !v.is_finite() {
                    return None;
                }
                max_entry = max_entry.max(v.abs());
            }
        }
        let pivot_tol = 1e-12 * max_entry.max(1e-30);
        let mut lu = mat.to_vec();
        let mut perm: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let mut best_row = col;
            let mut best_abs = lu[col][col].abs();
            for (r, row) in lu.iter().enumerate().skip(col + 1) {
                let v = row[col].abs();
                if v > best_abs {
                    best_abs = v;
                    best_row = r;
                }
            }
            if !best_abs.is_finite() || best_abs <= pivot_tol {
                return None;
            }
            if best_row != col {
                lu.swap(col, best_row);
                perm.swap(col, best_row);
            }
            let piv = lu[col][col];
            for r in (col + 1)..n {
                let factor = lu[r][col] / piv;
                lu[r][col] = factor;
                for c in (col + 1)..n {
                    lu[r][c] -= factor * lu[col][c];
                }
            }
        }
        Some(Self { lu, perm })
    }

    fn solve<T: Real>(&self, rhs: &[T]) -> Option<Vec<T>> {
        let n = self.lu.len();
        if rhs.len() != n {
            return None;
        }
        let mut y = vec![T::zero(); n];
        for i in 0..n {
            let mut acc = rhs[self.perm[i]];
            for j in 0..i {
                acc -= y[j] * self.lu[i][j];
            }
            y[i] = acc;
        }
        let mut x = vec![T::zero(); n];
        for i in (0..n).rev() {
            let mut acc = y[i];
            for j in (i + 1)..n {
                acc -= x[j] * self.lu[i][j];
            }
            let xi = acc / self.lu[i][i];
            if !xi.all_lanes_finite() {
                return None;
            }
            x[i] = xi;
        }
        Some(x)
    }
}

fn has_active_derivatives<T: Real>(s: &WdroEvarSpec<T>) -> bool {
    s.alpha.has_nonzero_derivative_lanes()
        || s.radius.has_nonzero_derivative_lanes()
        || s.risk_aversion.has_nonzero_derivative_lanes()
        || s.budget.has_nonzero_derivative_lanes()
        || s.scenarios
            .iter()
            .flatten()
            .any(|x| x.has_nonzero_derivative_lanes())
        || s.probabilities
            .iter()
            .any(|x| x.has_nonzero_derivative_lanes())
        || s.lower_bounds
            .iter()
            .any(|x| x.has_nonzero_derivative_lanes())
        || s.upper_bounds
            .iter()
            .any(|x| x.has_nonzero_derivative_lanes())
}

fn to_f64_spec<T: Real>(s: &WdroEvarSpec<T>) -> WdroEvarSpec<f64> {
    WdroEvarSpec {
        scenarios: s
            .scenarios
            .iter()
            .map(|row| row.iter().map(|x| x.val()).collect())
            .collect(),
        probabilities: s.probabilities.iter().map(|x| x.val()).collect(),
        alpha: s.alpha.val(),
        radius: s.radius.val(),
        risk_aversion: s.risk_aversion.val(),
        budget: s.budget.val(),
        lower_bounds: s.lower_bounds.iter().map(|x| x.val()).collect(),
        upper_bounds: s.upper_bounds.iter().map(|x| x.val()).collect(),
        max_iterations: s.max_iterations,
    }
}

fn lift_const_report<T: Real>(r: WdroEvarReport<f64>) -> WdroEvarReport<T> {
    WdroEvarReport {
        weights: r.weights.into_iter().map(T::from_f64).collect(),
        evar: T::from_f64(r.evar),
        robust_mean: T::from_f64(r.robust_mean),
        robust_variance: T::from_f64(r.robust_variance),
        duality_gap: T::from_f64(r.duality_gap),
        iterations: r.iterations,
        gradient: r.gradient.into_iter().map(T::from_f64).collect(),
    }
}

fn assemble_weights<T: Real>(
    state: &[BoxState],
    free: &[usize],
    w_f: &[T],
    b: &Bounds<T>,
) -> Vec<T> {
    let mut w = vec![T::zero(); state.len()];
    for (i, &st) in state.iter().enumerate() {
        match st {
            BoxState::Lower => w[i] = b.lo[i],
            BoxState::Upper => w[i] = b.hi[i],
            BoxState::Free => {}
        }
    }
    for (&fi, &wf) in free.iter().zip(w_f) {
        w[fi] = wf;
    }
    w
}

fn smooth_hessian_f64(
    rows: &[&[f64]],
    w: &[f64],
    state: &[BoxState],
    radius: f64,
    risk_aversion: f64,
    beta: f64,
    q: &[f64],
) -> Vec<Vec<f64>> {
    let n = w.len();
    let mut h = vec![vec![0.0; n]; n];
    let norm = column_norm(w);
    if radius > 0. && norm > 0. {
        let coeff = (1.0 + risk_aversion) * radius / norm;
        for i in 0..n {
            h[i][i] += coeff;
            for j in 0..n {
                h[i][j] -= coeff * (w[i] / norm) * (w[j] / norm);
            }
        }
    }
    if risk_aversion > 0.0 && beta > 0.0 {
        let mut r_bar = vec![0.0; n];
        for (r, &qs) in rows.iter().zip(q) {
            for (m, &x) in r_bar.iter_mut().zip(*r) {
                *m += qs * x;
            }
        }
        // Zero positions outside the free face enter neither Σw nor its
        // free Hessian block. Squaring a disabled return can overflow.
        let included: Vec<_> = (0..n)
            .filter(|&i| w[i] != 0. || state[i] == BoxState::Free)
            .collect();
        let mut sigma = vec![vec![0.0; n]; n];
        for (r, &qs) in rows.iter().zip(q) {
            if qs == 0.0 {
                continue;
            }
            for (a, &i) in included.iter().enumerate() {
                let di = r[i] - r_bar[i];
                for &j in &included[a..] {
                    let dj = r[j] - r_bar[j];
                    let v = qs * di * dj;
                    sigma[i][j] += v;
                    if i != j {
                        sigma[j][i] += v;
                    }
                }
            }
        }
        let mut sw = vec![0.0; n];
        for i in 0..n {
            sw[i] = dot(&sigma[i], w);
        }
        let w_sw = dot(w, &sw);
        let inv_beta = risk_aversion / beta;
        for i in 0..n {
            for j in 0..n {
                let proj = if w_sw > 0.0 {
                    (sw[i] * sw[j]) / w_sw
                } else {
                    0.0
                };
                h[i][j] += inv_beta * (sigma[i][j] - proj);
            }
        }
    }
    h
}

fn eval_smooth_grad<T: Real>(
    s: &WdroEvarSpec<T>,
    rows: &[&[T]],
    p: &[T],
    w: &[T],
    is_smooth_tilt: bool,
    unique_s0: usize,
) -> Result<Vec<T>, WdroEvarError> {
    let q = if is_smooth_tilt {
        let loss: Vec<T> = rows.iter().map(|r| -dot(r, w)).collect();
        let (beta, q) = empirical_tilt(&loss, p, (-s.alpha).ln_1p())?;
        if beta.val() <= 0.0 {
            return Err(SolverFailed);
        }
        q
    } else {
        let mut q = vec![T::zero(); rows.len()];
        q[unique_s0] = T::one();
        q
    };
    Ok(objective_gradient(s, rows, p, w, Some(&q)).1)
}

fn classify_active_box(w: &[f64], b: &Bounds<f64>, g: &[f64]) -> (Vec<BoxState>, Vec<usize>) {
    // A projected step can land one rounding error inside a strict bound.
    // Infer it only from an outward gradient gap to the free face.
    let tol = |x: f64| 4. * f64::EPSILON * x.abs().max(b.budget.abs());
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut count = 0;
    for (i, &x) in w.iter().enumerate() {
        if x - b.lo[i] > tol(x) && b.hi[i] - x > tol(x) {
            count += 1;
            min = min.min(g[i]);
            max = max.max(g[i]);
        }
    }
    let strict = |x: f64, y: f64| count >= 2 && x - y > 64. * f64::EPSILON * x.abs().max(y.abs());
    let mut free = Vec::new();
    let state = w
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if x <= b.lo[i] {
                BoxState::Lower
            } else if x >= b.hi[i] {
                BoxState::Upper
            } else if x - b.lo[i] <= tol(x) && strict(g[i], max) {
                BoxState::Lower
            } else if b.hi[i] - x <= tol(x) && strict(min, g[i]) {
                BoxState::Upper
            } else {
                free.push(i);
                BoxState::Free
            }
        })
        .collect();
    (state, free)
}

struct LiftContext<'a, T: Real> {
    s: &'a WdroEvarSpec<T>,
    rows: &'a [&'a [T]],
    p: &'a [T],
    b: &'a Bounds<T>,
    s_f64: &'a WdroEvarSpec<f64>,
    rows_f64: &'a [&'a [f64]],
    p_f64: &'a [f64],
    b_f64: &'a Bounds<f64>,
    active_derivs: bool,
    state: &'a [BoxState],
    free: &'a [usize],
}

impl<T: Real> LiftContext<'_, T> {
    fn free_peak(&self, g: &[f64]) -> f64 {
        self.free.iter().map(|&i| g[i].abs()).fold(0., f64::max)
    }

    fn start(&self, w: &[f64]) -> Vec<f64> {
        self.state
            .iter()
            .enumerate()
            .map(|(i, st)| match st {
                BoxState::Lower => self.b_f64.lo[i],
                BoxState::Upper => self.b_f64.hi[i],
                BoxState::Free => w[i],
            })
            .collect()
    }

    fn verify_box_kkt(&self, w: &[f64], grad: &[f64], nu: f64, unit: f64) -> bool {
        let scale_w = 1. + self.s_f64.budget.abs();
        let tolerance = 1e-9 * unit + 1e-9 * self.free_peak(grad);
        self.state.iter().enumerate().all(|(i, st)| {
            let lo = self.b_f64.lo[i];
            let hi = self.b_f64.hi[i];
            let fixed = hi - lo <= 1e-13 * (scale_w + lo.abs() + hi.abs());
            match st {
                BoxState::Free => w[i] >= lo - 1e-10 * scale_w && w[i] <= hi + 1e-10 * scale_w,
                BoxState::Lower => fixed || grad[i] + nu >= -tolerance,
                BoxState::Upper => fixed || grad[i] + nu <= tolerance,
            }
        })
    }
}

fn try_polish_and_lift_smooth<T: Real>(
    ctx: &LiftContext<'_, T>,
    w_init: &[f64],
    obj_init: f64,
    is_smooth_tilt: bool,
    unique_s0: usize,
) -> Option<WdroEvarReport<T>> {
    let (s, rows, p, b) = (ctx.s, ctx.rows, ctx.p, ctx.b);
    let (s_f64, rows_f64, p_f64, b_f64) = (ctx.s_f64, ctx.rows_f64, ctx.p_f64, ctx.b_f64);
    let (state, free) = (ctx.state, ctx.free);
    let k = free.len();
    if k < 2 {
        return None;
    }
    let scale_w = 1.0 + s_f64.budget.abs();
    let mut w = ctx.start(w_init);
    struct SmoothEval {
        beta: f64,
        q: Vec<f64>,
        grad: Vec<f64>,
        obj: f64,
    }
    let eval_state = |w_cur: &[f64]| -> Option<SmoothEval> {
        if s_f64.radius > 0.0 && dot(w_cur, w_cur) <= 1e-24 {
            return None;
        }
        let loss: Vec<f64> = rows_f64.iter().map(|r| -dot(r, w_cur)).collect();
        let (beta, q) =
            if s_f64.risk_aversion == 0. && !s.risk_aversion.has_nonzero_derivative_lanes() {
                // Expected return is smooth even where the worst loss is tied.
                (0., vec![0.; rows_f64.len()])
            } else if is_smooth_tilt {
                let (b_val, q_val) = empirical_tilt(&loss, p_f64, (-s_f64.alpha).ln_1p()).ok()?;
                if b_val <= 0.0 {
                    return None;
                }
                (b_val, q_val)
            } else {
                let high = loss.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let loss_scale = 1.0 + loss.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                if loss[unique_s0] < high - 1e-12 * loss_scale {
                    return None;
                }
                if rows_f64.len() > 1
                    && loss
                        .iter()
                        .enumerate()
                        .any(|(idx, &l)| idx != unique_s0 && high - l <= 1e-10 * loss_scale)
                {
                    return None;
                }
                let mut q_val = vec![0.0; rows_f64.len()];
                q_val[unique_s0] = 1.0;
                (0.0, q_val)
            };
        let (shift, grad) = objective_gradient(s_f64, rows_f64, p_f64, w_cur, Some(&q));
        let obj = s_f64.risk_aversion * dot(&q, &loss)
            + dot(p_f64, &loss)
            + (1.0 + s_f64.risk_aversion) * shift;
        Some(SmoothEval { beta, q, grad, obj })
    };

    let SmoothEval {
        mut beta,
        mut q,
        mut grad,
        mut obj,
    } = eval_state(&w)?;
    // Bound assets may dominate the original objective scale. Match the
    // free stationarity equations to the budget row before factorization.
    let unit = unit_for(
        ctx.free_peak(&grad)
            .max((1. + s_f64.risk_aversion) * s_f64.radius),
    );
    let mut nu = -free.iter().map(|&i| grad[i]).sum::<f64>() / k as f64;
    let residual_inf = |w_cur: &[f64], g_cur: &[f64], nu_cur: f64| -> f64 {
        let mut r = (sum(w_cur) - s_f64.budget).abs();
        for &fi in free {
            r = r.max((g_cur[fi] + nu_cur).abs() / unit);
        }
        r
    };

    let factor_kkt = |w: &[f64], beta: f64, q: &[f64]| {
        let h_full = smooth_hessian_f64(
            rows_f64,
            w,
            state,
            s_f64.radius,
            s_f64.risk_aversion,
            beta,
            q,
        );
        let mut k_mat = vec![vec![0.0; k + 1]; k + 1];
        for a in 0..k {
            for c in 0..k {
                k_mat[a][c] = h_full[free[a]][free[c]] / unit;
            }
            k_mat[a][k] = 1.0;
            k_mat[k][a] = 1.0;
        }
        LuFactor::factor(&k_mat)
    };
    let mut cur_res = residual_inf(&w, &grad, nu);
    for _ in 0..24 {
        let g_scale = 1. + ctx.free_peak(&grad) / unit;
        if cur_res <= 1e-13 * g_scale {
            break;
        }
        let lu = factor_kkt(&w, beta, &q)?;
        let mut rhs = vec![0.0; k + 1];
        for a in 0..k {
            rhs[a] = -(grad[free[a]] + nu) / unit;
        }
        rhs[k] = -(sum(&w) - s_f64.budget);
        let delta = lu.solve(&rhs)?;

        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..16 {
            let mut w_try = w.clone();
            let mut in_box = true;
            for a in 0..k {
                let fi = free[a];
                let val = w[fi] + step * delta[a];
                if val < b_f64.lo[fi] - 1e-11 * scale_w || val > b_f64.hi[fi] + 1e-11 * scale_w {
                    in_box = false;
                    break;
                }
                w_try[fi] = val;
            }
            let nu_try = nu + step * delta[k] * unit;
            if in_box && let Some(ev_try) = eval_state(&w_try) {
                let r_try = residual_inf(&w_try, &ev_try.grad, nu_try);
                if r_try < cur_res || (r_try <= 1e-13 * g_scale && ev_try.obj <= obj + 1e-12) {
                    w = w_try;
                    nu = nu_try;
                    beta = ev_try.beta;
                    q = ev_try.q;
                    grad = ev_try.grad;
                    obj = ev_try.obj;
                    cur_res = r_try;
                    accepted = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let g_scale = 1. + ctx.free_peak(&grad) / unit;
    if cur_res > 1e-10 * g_scale || obj > obj_init + 1e-11 * (1.0 + obj_init.abs()) {
        return None;
    }
    if !ctx.verify_box_kkt(&w, &grad, nu, unit) {
        return None;
    }
    let k0_lu = factor_kkt(&w, beta, &q)?;

    if !ctx.active_derivs {
        let w_t: Vec<T> = w.into_iter().map(T::from_f64).collect();
        return evaluate(s, rows, p, w_t).ok();
    }

    let mut w_f: Vec<T> = free.iter().map(|&i| T::from_f64(w[i])).collect();
    let mut nu_t = T::from_f64(nu);
    for _ in 0..T::derivative_order() {
        let w_cur = assemble_weights(state, free, &w_f, b);
        let g_cur = eval_smooth_grad(s, rows, p, &w_cur, is_smooth_tilt, unique_s0).ok()?;
        let mut rhs = Vec::with_capacity(k + 1);
        for &fi in free {
            let r_i = g_cur[fi] + nu_t;
            rhs.push(-(r_i - T::from_f64(r_i.val())) / unit);
        }
        let r_b = sum(&w_cur) - s.budget;
        rhs.push(-(r_b - T::from_f64(r_b.val())));
        let delta = k0_lu.solve(&rhs)?;
        for a in 0..k {
            w_f[a] += delta[a];
        }
        nu_t += delta[k] * unit;
    }
    let w_lifted = assemble_weights(state, free, &w_f, b);
    if w_lifted.iter().any(|x| !x.all_lanes_finite()) {
        return None;
    }
    evaluate(s, rows, p, w_lifted).ok()
}

fn try_polish_and_lift_epigraph<T: Real>(
    ctx: &LiftContext<'_, T>,
    w_init: &[f64],
    obj_init: f64,
    active_scen_init: &[usize],
) -> Option<WdroEvarReport<T>> {
    let (s, rows, p, b) = (ctx.s, ctx.rows, ctx.p, ctx.b);
    let (s_f64, rows_f64, p_f64, b_f64) = (ctx.s_f64, ctx.rows_f64, ctx.p_f64, ctx.b_f64);
    let gamma = s_f64.risk_aversion;
    if gamma <= 0.0 {
        return None;
    }
    let (state, free) = (ctx.state, ctx.free);
    let k = free.len();
    if k < 2 {
        return None;
    }
    let scale_w = 1.0 + s_f64.budget.abs();
    let mut active_scen = active_scen_init.to_vec();
    let target_kl = -(-s_f64.alpha).ln_1p();

    loop {
        let m_a = active_scen.len();
        if m_a == 1 {
            return try_polish_and_lift_smooth(ctx, w_init, obj_init, false, active_scen[0]);
        }
        if m_a == 0 || m_a > k {
            return None;
        }
        let mut w = ctx.start(w_init);
        let mut t = active_scen
            .iter()
            .map(|&idx| -dot(rows_f64[idx], &w))
            .sum::<f64>()
            / m_a as f64;
        let p_sum: f64 = active_scen.iter().map(|&idx| p_f64[idx]).sum();
        let mut lam: Vec<f64> = active_scen
            .iter()
            .map(|&idx| gamma * p_f64[idx] / p_sum)
            .collect();
        let g_base0 = objective_gradient(s_f64, rows_f64, p_f64, &w, None).1;
        let mut nu = -free
            .iter()
            .map(|&fi| {
                let mut v = g_base0[fi];
                for (b_i, &sc) in active_scen.iter().enumerate() {
                    v -= lam[b_i] * rows_f64[sc][fi];
                }
                v
            })
            .sum::<f64>()
            / k as f64;

        let dim = k + 2 + m_a;
        let eval_epi_res = |w_cur: &[f64], t_cur: f64, nu_cur: f64, lam_cur: &[f64]| -> Vec<f64> {
            let g_b = objective_gradient(s_f64, rows_f64, p_f64, w_cur, None).1;
            let mut r = vec![0.0; dim];
            for (a, &fi) in free.iter().enumerate() {
                let mut v = g_b[fi] + nu_cur;
                for (b_i, &sc) in active_scen.iter().enumerate() {
                    v -= lam_cur[b_i] * rows_f64[sc][fi];
                }
                r[a] = v;
            }
            r[k] = gamma - lam_cur.iter().sum::<f64>();
            r[k + 1] = sum(w_cur) - s_f64.budget;
            for (b_i, &sc) in active_scen.iter().enumerate() {
                r[k + 2 + b_i] = -dot(rows_f64[sc], w_cur) - t_cur;
            }
            r
        };
        let build_epi_mat = |w_cur: &[f64]| -> Vec<Vec<f64>> {
            let h_rad = smooth_hessian_f64(rows_f64, w_cur, state, s_f64.radius, gamma, 0.0, &[]);
            let mut mat = vec![vec![0.0; dim]; dim];
            for a in 0..k {
                for c in 0..k {
                    mat[a][c] = h_rad[free[a]][free[c]];
                }
                mat[a][k + 1] = 1.0;
                mat[k + 1][a] = 1.0;
                for (b_i, &sc) in active_scen.iter().enumerate() {
                    let v = -rows_f64[sc][free[a]];
                    mat[a][k + 2 + b_i] = v;
                    mat[k + 2 + b_i][a] = v;
                }
            }
            for b_i in 0..m_a {
                mat[k][k + 2 + b_i] = -1.0;
                mat[k + 2 + b_i][k] = -1.0;
            }
            mat
        };

        let mut r_cur = eval_epi_res(&w, t, nu, &lam);
        let mut max_r = r_cur.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let mut converged_epi = false;
        for _ in 0..24 {
            if max_r <= 1e-13 * (1.0 + gamma) {
                converged_epi = true;
                break;
            }
            if s_f64.radius > 0.0 && dot(&w, &w) <= 1e-24 {
                return None;
            }
            let k_mat = build_epi_mat(&w);
            let lu = LuFactor::factor(&k_mat)?;
            let rhs: Vec<f64> = r_cur.iter().map(|&v| -v).collect();
            let delta = lu.solve(&rhs)?;

            let mut step = 1.0_f64;
            let mut accepted = false;
            for _ in 0..16 {
                let mut w_try = w.clone();
                let mut in_box = true;
                for a in 0..k {
                    let fi = free[a];
                    let val = w[fi] + step * delta[a];
                    if val < b_f64.lo[fi] - 1e-10 * scale_w || val > b_f64.hi[fi] + 1e-10 * scale_w
                    {
                        in_box = false;
                        break;
                    }
                    w_try[fi] = val;
                }
                if in_box && !(s_f64.radius > 0.0 && dot(&w_try, &w_try) <= 1e-24) {
                    let t_try = t + step * delta[k];
                    let nu_try = nu + step * delta[k + 1];
                    let lam_try: Vec<f64> = (0..m_a)
                        .map(|b_i| lam[b_i] + step * delta[k + 2 + b_i])
                        .collect();
                    let r_try = eval_epi_res(&w_try, t_try, nu_try, &lam_try);
                    let max_try = r_try.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                    if max_try < max_r || max_try <= 1e-13 * (1.0 + gamma) {
                        w = w_try;
                        t = t_try;
                        nu = nu_try;
                        lam = lam_try;
                        r_cur = r_try;
                        max_r = max_try;
                        accepted = true;
                        break;
                    }
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        if !converged_epi && max_r > 1e-10 * (1.0 + gamma) {
            return None;
        }
        if let Some((min_pos, &min_lam)) = lam.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1))
            && min_lam <= 1e-9 * gamma
        {
            active_scen.remove(min_pos);
            continue;
        }

        // Verify strict KL interiority of optimal q* = lam / gamma, inactive scenario gap,
        // box feasibility, and primal optimality.
        let mut kl = 0.0_f64;
        for (b_i, &sc) in active_scen.iter().enumerate() {
            let qs = lam[b_i] / gamma;
            kl += qs * (qs / p_f64[sc]).ln();
        }
        if !kl.is_finite() || kl >= target_kl - 1e-9 {
            return None;
        }
        let losses_pol: Vec<f64> = rows_f64.iter().map(|r| -dot(r, &w)).collect();
        let loss_scale = 1.0 + losses_pol.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        for (idx, &ls) in losses_pol.iter().enumerate() {
            if !active_scen.contains(&idx) && ls >= t - 1e-8 * loss_scale {
                return None;
            }
        }
        let norm_pol = column_norm(&w);
        let obj_pol = gamma * t + dot(p_f64, &losses_pol) + (1.0 + gamma) * s_f64.radius * norm_pol;
        if obj_pol > obj_init + 1e-11 * (1.0 + obj_init.abs()) {
            return None;
        }
        let mut grad_pol = objective_gradient(s_f64, rows_f64, p_f64, &w, None).1;
        for (b_i, &sc) in active_scen.iter().enumerate() {
            let l_b = lam[b_i];
            for (g, &x) in grad_pol.iter_mut().zip(rows_f64[sc]) {
                *g -= l_b * x;
            }
        }
        if !ctx.verify_box_kkt(&w, &grad_pol, nu, 1.) {
            return None;
        }
        let k0_mat = build_epi_mat(&w);
        let k0_lu = LuFactor::factor(&k0_mat)?;

        let mut w_f: Vec<T> = free.iter().map(|&i| T::from_f64(w[i])).collect();
        let mut t_t = T::from_f64(t);
        let mut nu_t = T::from_f64(nu);
        let mut lam_t: Vec<T> = lam.iter().copied().map(T::from_f64).collect();

        if ctx.active_derivs {
            for _ in 0..T::derivative_order() {
                let w_cur = assemble_weights(state, free, &w_f, b);
                let g_b = objective_gradient(s, rows, p, &w_cur, None).1;
                let mut rhs = Vec::with_capacity(dim);
                for &fi in free {
                    let mut v = g_b[fi] + nu_t;
                    for (b_i, &sc) in active_scen.iter().enumerate() {
                        v -= lam_t[b_i] * rows[sc][fi];
                    }
                    rhs.push(-(v - T::from_f64(v.val())));
                }
                let r_lam = s.risk_aversion - sum(&lam_t);
                rhs.push(-(r_lam - T::from_f64(r_lam.val())));
                let r_bud = sum(&w_cur) - s.budget;
                rhs.push(-(r_bud - T::from_f64(r_bud.val())));
                for &sc in &active_scen {
                    let r_sc = -dot(rows[sc], &w_cur) - t_t;
                    rhs.push(-(r_sc - T::from_f64(r_sc.val())));
                }
                let delta = k0_lu.solve(&rhs)?;
                for a in 0..k {
                    w_f[a] += delta[a];
                }
                t_t += delta[k];
                nu_t += delta[k + 1];
                for b_i in 0..m_a {
                    lam_t[b_i] += delta[k + 2 + b_i];
                }
            }
        }

        let w_lifted = assemble_weights(state, free, &w_f, b);
        let (mean, variance) = if active_scen.len() == rows.len() {
            // The epigraph equations set every loss to the same value.
            // Squaring roundoff in recomputed marks can create spurious risk.
            (t_t, T::zero())
        } else {
            let loss: Vec<T> = rows.iter().map(|r| -dot(r, &w_lifted)).collect();
            loss_moments(&loss, p)
        };
        let (shift, mut gradient) = objective_gradient(s, rows, p, &w_lifted, None);
        for (b_i, &sc) in active_scen.iter().enumerate() {
            let l_b = lam_t[b_i];
            for (g, &x) in gradient.iter_mut().zip(rows[sc]) {
                *g -= l_b * x;
            }
        }
        let evar = t_t + shift;
        let robust_mean = -mean - shift;
        if [evar, robust_mean, variance]
            .iter()
            .chain(&w_lifted)
            .chain(&gradient)
            .any(|x| !x.all_lanes_finite())
        {
            return None;
        }
        return Some(WdroEvarReport {
            weights: w_lifted,
            evar,
            robust_mean,
            robust_variance: variance,
            duality_gap: T::zero(),
            iterations: 0,
            gradient,
        });
    }
}

fn solve_polyak<T: Real>(
    s: &WdroEvarSpec<T>,
    rows: &[&[T]],
    p: &[T],
    b: &Bounds<T>,
) -> Result<(WdroEvarReport<T>, bool), WdroEvarError> {
    let n = b.lo.len();
    let tol = 1e-13 * (1. + s.budget.val().abs());
    let mut w = vec![s.budget / n as f64; n];
    b.project(&mut w);
    let mut best = None;
    let mut previous: Vec<T> = Vec::new();
    let (mut previous_offset, mut average_offset) = (T::zero(), T::zero());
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
        let report = evaluate(s, rows, p, w.clone())?;
        let value = s.risk_aversion * report.evar - report.robust_mean;
        let mut g = report.gradient.clone();
        let offset = b.support_intercept(&mut g, &report.weights, value);
        let mut bound = dual_bound(b, &previous, previous_offset, &g, offset);
        // More than two active loss planes can meet at an optimum.
        average_offset += (offset - average_offset) * (2. / (k as f64 + 1.));
        for (x, &y) in averaged.iter_mut().zip(&g) {
            *x += (y - *x) * (2. / (k as f64 + 1.));
        }
        if k > 2 {
            bound = bound.max_val(average_offset + dot(&averaged, &b.vertex(&averaged)));
        }
        lower = if k == 1 { bound } else { lower.max_val(bound) };
        previous = g;
        previous_offset = offset;
        if best.is_none() || value.val() < upper.val() {
            upper = value;
            best = Some(report);
        }
        let gap = upper - lower;
        let tolerance = 1e-11 * (1. + upper.val().abs());
        if !gap.all_lanes_finite() || !value.all_lanes_finite() || gap.val() < -tolerance {
            return Err(SolverFailed);
        }
        let converged = gap.val() <= tolerance;
        if converged || k == s.max_iterations {
            let mut r = best.ok_or(SolverFailed)?;
            r.iterations = k;
            r.duality_gap = gap.max_val(T::zero());
            return Ok((r, converged));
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

fn unit_for(peak: f64) -> f64 {
    if peak == 0. || (1e-3..=1e3).contains(&peak) {
        1.
    } else {
        f64::from_bits((peak.to_bits() >> 52).max(1) << 52)
    }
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
    let mut b = Bounds {
        lo: bounds(&s.lower_bounds, -1.)?,
        hi: bounds(&s.upper_bounds, 1.)?,
        budget: s.budget,
    };
    let (low, high) = (
        budget_residual(&b.lo, s.budget.val()),
        budget_residual(&b.hi, s.budget.val()),
    );
    let budget_unit = unit_for(s.budget.val().abs());
    let tol = 1e-13 * budget_unit + 1e-13 * s.budget.val().abs();
    if !low.is_finite()
        || !high.is_finite()
        || b.lo.iter().zip(&b.hi).any(|(l, h)| l.val() > h.val())
        || low > tol
        || high < -tol
    {
        return Err(InvalidInput("infeasible bounds or budget"));
    }

    // A disabled asset can have an arbitrarily large reported marginal
    // cost. Its return cannot affect the feasible objective or KKT units.
    let live: Vec<_> = (0..n)
        .filter(|&i| {
            b.lo[i].val() != 0.
                || b.hi[i].val() != 0.
                || b.lo[i].has_nonzero_derivative_lanes()
                || b.hi[i].has_nonzero_derivative_lanes()
        })
        .collect();
    let mut quotes = rows.iter().flat_map(|r| live.iter().map(|&i| r[i]));
    let Some(mut low) = quotes.next() else {
        return solve_in_units(s, rows, p, b);
    };
    let mut high = low;
    for x in quotes {
        low = low.min_val(x);
        high = high.max_val(x);
    }
    // Remove a common cash return when it dominates the feasible spread.
    let spread = high.val() - low.val();
    let cash = if low.val() > spread {
        low
    } else if high.val() < -spread {
        high
    } else {
        T::zero()
    };
    let gross = (high.val() - cash.val())
        .abs()
        .max((low.val() - cash.val()).abs());
    // The projected objective can be orders of magnitude smaller than
    // individual scenarios when the nominal returns offset and γ is small.
    // Keep room for the unweighted squared losses in the variance report.
    let mut peak = gross.max(s.radius.val());
    if s.risk_aversion.val() < 1. && rows.len() > 1 {
        let masses: Vec<_> = p.iter().map(|x| x.val()).collect();
        let mut column = Vec::with_capacity(rows.len());
        peak = s
            .radius
            .val()
            .max(gross * s.risk_aversion.val().max(f64::MIN_POSITIVE.sqrt()));
        for &i in &live {
            column.clear();
            column.extend(rows.iter().map(|r| r[i].val() - cash.val()));
            peak = peak.max(dot(&masses, &column).abs());
        }
    }
    let unit = unit_for(peak);
    if cash.val() == 0. && unit == 1. && budget_unit == 1. {
        return solve_in_units(s, rows, p, b);
    }
    // A zero cash return may still carry an active common shift. Remove
    // those lanes too before dividing by a very small return unit.
    let cash = if cash.val() == 0. {
        low - low.val()
    } else {
        cash
    };
    let mut scaled = s.clone();
    scaled.radius = s.radius / unit;
    // The objective is homogeneous in positions. Work in budget units
    // to keep a large or tiny notional out of the constrained Hessian.
    if budget_unit != 1. {
        scaled.budget = s.budget / budget_unit;
        b.budget = scaled.budget;
        let same_sign = b.lo.iter().all(|x| x.val() >= 0.) || b.hi.iter().all(|x| x.val() <= 0.);
        for x in b.lo.iter_mut().chain(&mut b.hi) {
            // In a one-sided book every holding is bounded by the budget.
            // A limit beyond scaled binary64 range is necessarily inactive.
            *x = if same_sign && budget_unit < 1. && x.val().abs() > f64::MAX * budget_unit {
                T::from_f64(f64::MAX.copysign(x.val()))
            } else {
                *x / budget_unit
            };
            if !x.all_lanes_finite() {
                return Err(SolverFailed);
            }
        }
    }
    for (row, prob) in scaled.scenarios.iter_mut().zip(&s.probabilities) {
        if prob.val() > 0. {
            // Keep disabled marginal costs in their own units throughout.
            for &i in &live {
                row[i] = (row[i] - cash) / unit;
            }
        }
    }
    let scaled_rows = scaled
        .scenarios
        .iter()
        .zip(&s.probabilities)
        .filter_map(|(r, p)| (p.val() > 0.).then_some(r.as_slice()))
        .collect();
    let mut r = solve_in_units(&scaled, scaled_rows, p, b)?;
    if budget_unit != 1. {
        for x in &mut r.weights {
            *x = *x * budget_unit;
        }
    }
    let money = Wide::from_f64(unit) * budget_unit;
    // Net a common return before applying large cash multipliers.
    // For smaller multipliers, scaling first avoids an overflowing offset.
    let offsets = |scale: Wide, amount: T| {
        if scale.exp2 > 1 {
            (
                T::sum_products(&[(Wide::from_f64(1.) / scale, [cash, amount])]),
                T::zero(),
            )
        } else {
            (T::zero(), cash * amount)
        }
    };
    let (before, after) = offsets(money, s.budget);
    r.evar = T::sum_products(&[(money, [r.evar - before])]) - after;
    r.robust_mean = T::sum_products(&[(money, [r.robust_mean + before])]) + after;
    r.robust_variance = T::sum_products(&[(money * money, [r.robust_variance])]);
    r.duality_gap = T::sum_products(&[(money, [r.duality_gap])]);
    let (before, after) = offsets(Wide::from_f64(unit), T::one() + s.risk_aversion);
    for i in live {
        r.gradient[i] = (r.gradient[i] - before) * unit - after;
    }
    if [r.evar, r.robust_mean, r.robust_variance, r.duality_gap]
        .iter()
        .chain(&r.gradient)
        .chain(&r.weights)
        .any(|x| !x.all_lanes_finite())
    {
        return Err(SolverFailed);
    }
    Ok(r)
}

fn solve_in_units<T: Real>(
    s: &WdroEvarSpec<T>,
    rows: Vec<&[T]>,
    p: Vec<T>,
    b: Bounds<T>,
) -> Result<WdroEvarReport<T>, WdroEvarError> {
    let n = b.lo.len();
    // A forced endpoint is the only feasible book. Its primal and
    // dual objectives coincide without constructing a projected step.
    for endpoint in [&b.lo, &b.hi] {
        if budget_residual(endpoint, s.budget.val()) == 0. {
            let mut r = evaluate(s, &rows, &p, endpoint.clone())?;
            r.iterations = 1;
            return Ok(r);
        }
    }
    let active_derivs = has_active_derivatives(s);
    let s_f64 = to_f64_spec(s);
    let (rows_f64, p_f64) = weighted_scenarios(&s_f64.scenarios, &s_f64.probabilities, n)?;
    let b_f64 = Bounds {
        lo: b.lo.iter().map(|x| x.val()).collect(),
        hi: b.hi.iter().map(|x| x.val()).collect(),
        budget: s_f64.budget,
    };
    let (report_f64, converged) = solve_polyak(&s_f64, &rows_f64, &p_f64, &b_f64)?;
    if !converged && s.max_iterations < 32 {
        return if active_derivs {
            solve_polyak(s, &rows, &p, &b).map(|(r, _)| r)
        } else {
            Ok(lift_const_report(report_f64))
        };
    }

    let iters = report_f64.iterations;
    let gap_f64 = report_f64.duality_gap;
    let obj_init = s_f64.risk_aversion * report_f64.evar - report_f64.robust_mean;
    let (state, free) = classify_active_box(&report_f64.weights, &b_f64, &report_f64.gradient);

    if converged && free.len() <= 1 {
        let mut w_lifted: Vec<T> = state
            .iter()
            .enumerate()
            .map(|(i, st)| match st {
                BoxState::Lower => b.lo[i],
                BoxState::Upper => b.hi[i],
                BoxState::Free => T::zero(),
            })
            .collect();
        if let Some(&f) = free.first() {
            let residual = s.budget - sum(&w_lifted);
            w_lifted[f] = residual + (report_f64.weights[f] - residual.val());
        }
        let mut r = evaluate(s, &rows, &p, w_lifted)?;
        r.iterations = iters;
        r.duality_gap = T::from_f64(gap_f64);
        return Ok(r);
    }

    let loss_f64: Vec<f64> = rows_f64
        .iter()
        .map(|r| -dot(r, &report_f64.weights))
        .collect();
    let (beta_f64, _) = empirical_tilt(&loss_f64, &p_f64, (-s_f64.alpha).ln_1p())?;

    let ctx = LiftContext {
        s,
        rows: &rows,
        p: &p,
        b: &b,
        s_f64: &s_f64,
        rows_f64: &rows_f64,
        p_f64: &p_f64,
        b_f64: &b_f64,
        active_derivs,
        free: &free,
        state: &state,
    };

    let try_nonsmooth = || {
        if free.len() < 2 {
            return None;
        }
        let high_loss = loss_f64.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let loss_scale = 1.0 + loss_f64.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let scen_tol = (1e-4 * loss_scale).max(16.0 * gap_f64);
        let mut active_pairs: Vec<(usize, f64)> = loss_f64
            .iter()
            .enumerate()
            .filter_map(|(idx, &l)| (high_loss - l <= scen_tol).then_some((idx, l)))
            .collect();
        active_pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        active_pairs.truncate(free.len());
        let active_scen: Vec<usize> = active_pairs.into_iter().map(|(idx, _)| idx).collect();
        if active_scen.len() == 1
            || (s_f64.risk_aversion == 0. && !s.risk_aversion.has_nonzero_derivative_lanes())
        {
            try_polish_and_lift_smooth(&ctx, &report_f64.weights, obj_init, false, active_scen[0])
        } else {
            try_polish_and_lift_epigraph(&ctx, &report_f64.weights, obj_init, &active_scen)
        }
    };

    let certify = |candidate: Option<WdroEvarReport<T>>| {
        let mut r = candidate.ok_or(())?;
        if r.weights
            .iter()
            .enumerate()
            .any(|(i, w)| w.val() < b_f64.lo[i] || w.val() > b_f64.hi[i])
            || budget_residual(&r.weights, b_f64.budget).abs() > 1e-11 * (1. + b_f64.budget.abs())
        {
            return Err(());
        }
        let mut g_pol: Vec<f64> = r.gradient.iter().map(|x| x.val()).collect();
        let obj_pol = s_f64.risk_aversion * r.evar.val() - r.robust_mean.val();
        let w: Vec<_> = r.weights.iter().map(|x| x.val()).collect();
        let intercept = b_f64.support_intercept(&mut g_pol, &w, obj_pol);
        let bound_pol = (intercept + dot(&g_pol, &b_f64.vertex(&g_pol))).max(obj_init - gap_f64);
        let gap = obj_pol - bound_pol;
        if !gap.is_finite() || gap.abs() > 1e-11 * (1. + obj_pol.abs()) {
            return Err(());
        }
        r.iterations = iters;
        r.duality_gap = T::from_f64(gap.max(0.));
        Ok(r)
    };
    if beta_f64 > 0.0
        && let Ok(r) = ql_ad::TapeScope::rollback_on_err(|| {
            certify(try_polish_and_lift_smooth(
                &ctx,
                &report_f64.weights,
                obj_init,
                true,
                0,
            ))
        })
    {
        return Ok(r);
    }
    if let Ok(r) = ql_ad::TapeScope::rollback_on_err(|| certify(try_nonsmooth())) {
        return Ok(r);
    }

    if !converged {
        return if active_derivs {
            solve_polyak(s, &rows, &p, &b).map(|(r, _)| r)
        } else {
            Ok(lift_const_report(report_f64))
        };
    }

    if !active_derivs {
        return Ok(lift_const_report(report_f64));
    }
    let w_const: Vec<T> = report_f64.weights.into_iter().map(T::from_f64).collect();
    let mut r = evaluate(s, &rows, &p, w_const)?;
    r.iterations = iters;
    r.duality_gap = T::from_f64(gap_f64);
    Ok(r)
}

pub fn solve_evar_allocation<T: Real>(
    s: &WdroEvarSpec<T>,
) -> Result<WdroEvarReport<T>, WdroEvarError> {
    solve_wdro_evar(s)
}
