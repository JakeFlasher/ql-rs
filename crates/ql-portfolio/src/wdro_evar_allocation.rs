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

    fn solve_f64(&self, rhs: &[f64]) -> Option<Vec<f64>> {
        let n = self.lu.len();
        if rhs.len() != n {
            return None;
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut acc = rhs[self.perm[i]];
            for j in 0..i {
                acc -= self.lu[i][j] * y[j];
            }
            y[i] = acc;
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut acc = y[i];
            for j in (i + 1)..n {
                acc -= self.lu[i][j] * x[j];
            }
            let xi = acc / self.lu[i][i];
            if !xi.is_finite() {
                return None;
            }
            x[i] = xi;
        }
        Some(x)
    }

    fn solve_real<T: Real>(&self, rhs: &[T]) -> Option<Vec<T>> {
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
    radius: f64,
    risk_aversion: f64,
    beta: f64,
    q: &[f64],
) -> Vec<Vec<f64>> {
    let n = w.len();
    let mut h = vec![vec![0.0; n]; n];
    let norm2 = dot(w, w);
    if radius > 0.0 && norm2 > 0.0 {
        let norm = norm2.sqrt();
        let coeff = (1.0 + risk_aversion) * radius / norm;
        for i in 0..n {
            h[i][i] += coeff;
            for j in 0..n {
                h[i][j] -= coeff * (w[i] * w[j]) / norm2;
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
        let mut sigma = vec![vec![0.0; n]; n];
        for (r, &qs) in rows.iter().zip(q) {
            if qs == 0.0 {
                continue;
            }
            for i in 0..n {
                let di = r[i] - r_bar[i];
                for j in i..n {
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
    let norm2 = dot(w, w);
    let factor = if s.radius.val() > 0.0 && norm2.val() > 0.0 {
        (T::one() + s.risk_aversion) * s.radius / norm2.sqrt()
    } else {
        T::zero()
    };
    let mut grad: Vec<T> = w.iter().map(|&x| factor * x).collect();
    if is_smooth_tilt {
        let loss: Vec<T> = rows.iter().map(|r| -dot(r, w)).collect();
        let (beta, q) = empirical_tilt(&loss, p, (-s.alpha).ln_1p())?;
        if beta.val() <= 0.0 {
            return Err(SolverFailed);
        }
        for ((r, &ps), &qs) in rows.iter().zip(p).zip(&q) {
            let m = ps + s.risk_aversion * qs;
            for (g, &x) in grad.iter_mut().zip(*r) {
                *g -= m * x;
            }
        }
    } else {
        for (idx, (r, &ps)) in rows.iter().zip(p).enumerate() {
            let m = if idx == unique_s0 {
                ps + s.risk_aversion
            } else {
                ps
            };
            for (g, &x) in grad.iter_mut().zip(*r) {
                *g -= m * x;
            }
        }
    }
    Ok(grad)
}

fn eval_base_grad<T: Real>(s: &WdroEvarSpec<T>, rows: &[&[T]], p: &[T], w: &[T]) -> Vec<T> {
    let norm2 = dot(w, w);
    let factor = if s.radius.val() > 0.0 && norm2.val() > 0.0 {
        (T::one() + s.risk_aversion) * s.radius / norm2.sqrt()
    } else {
        T::zero()
    };
    let mut grad: Vec<T> = w.iter().map(|&x| factor * x).collect();
    for (r, &ps) in rows.iter().zip(p) {
        for (g, &x) in grad.iter_mut().zip(*r) {
            *g -= ps * x;
        }
    }
    grad
}

fn classify_active_box(w: &[f64], g: &[f64], b: &Bounds<f64>) -> (Vec<BoxState>, Vec<usize>) {
    let n = w.len();
    let scale_w = 1.0
        + b.budget.abs()
        + b.lo
            .iter()
            .zip(&b.hi)
            .map(|(l, h)| l.abs() + h.abs())
            .sum::<f64>()
            / n as f64;
    let fixed_tol = 1e-13 * scale_w;
    let bound_tol = 1e-7 * scale_w;
    let mut state = vec![BoxState::Free; n];
    for i in 0..n {
        if b.hi[i] - b.lo[i] <= fixed_tol || w[i] <= b.lo[i] + bound_tol {
            state[i] = BoxState::Lower;
        } else if w[i] >= b.hi[i] - bound_tol {
            state[i] = BoxState::Upper;
        }
    }
    let free_indices = |st: &[BoxState]| -> Vec<usize> {
        st.iter()
            .enumerate()
            .filter_map(|(i, &s)| (s == BoxState::Free).then_some(i))
            .collect()
    };
    let mut free = free_indices(&state);
    if free.is_empty() {
        let mut lo_g = f64::INFINITY;
        let mut hi_g = f64::NEG_INFINITY;
        for i in 0..n {
            if b.hi[i] - b.lo[i] <= fixed_tol {
                continue;
            }
            match state[i] {
                BoxState::Lower => lo_g = lo_g.min(g[i]),
                BoxState::Upper => hi_g = hi_g.max(g[i]),
                BoxState::Free => {}
            }
        }
        let nu_est = if lo_g.is_finite() && hi_g.is_finite() {
            -0.5 * (lo_g + hi_g)
        } else if lo_g.is_finite() {
            -lo_g
        } else if hi_g.is_finite() {
            -hi_g
        } else {
            0.0
        };
        if let Some((best_i, _)) = (0..n)
            .filter(|&i| b.hi[i] - b.lo[i] > fixed_tol)
            .map(|i| (i, (g[i] + nu_est).abs()))
            .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        {
            state[best_i] = BoxState::Free;
            free = free_indices(&state);
        }
    }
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
}

fn verify_box_kkt(
    state: &[BoxState],
    w: &[f64],
    grad: &[f64],
    nu: f64,
    g_scale: f64,
    scale_w: f64,
    b_f64: &Bounds<f64>,
) -> bool {
    for (i, &st) in state.iter().enumerate() {
        let fixed =
            b_f64.hi[i] - b_f64.lo[i] <= 1e-13 * (scale_w + b_f64.lo[i].abs() + b_f64.hi[i].abs());
        match st {
            BoxState::Free => {
                if w[i] < b_f64.lo[i] - 1e-10 * scale_w || w[i] > b_f64.hi[i] + 1e-10 * scale_w {
                    return false;
                }
            }
            BoxState::Lower if !fixed => {
                if grad[i] + nu < -1e-9 * g_scale {
                    return false;
                }
            }
            BoxState::Upper if !fixed => {
                if grad[i] + nu > 1e-9 * g_scale {
                    return false;
                }
            }
            BoxState::Lower | BoxState::Upper => {}
        }
    }
    true
}

fn try_polish_and_lift_smooth<T: Real>(
    ctx: &LiftContext<'_, T>,
    state_init: &[BoxState],
    w_init: &[f64],
    obj_init: f64,
    is_smooth_tilt: bool,
    unique_s0: usize,
) -> Option<WdroEvarReport<T>> {
    let (s, rows, p, b) = (ctx.s, ctx.rows, ctx.p, ctx.b);
    let (s_f64, rows_f64, p_f64, b_f64) = (ctx.s_f64, ctx.rows_f64, ctx.p_f64, ctx.b_f64);
    let active_derivs = ctx.active_derivs;
    let state = state_init.to_vec();
    let free: Vec<usize> = state
        .iter()
        .enumerate()
        .filter_map(|(i, &st)| (st == BoxState::Free).then_some(i))
        .collect();
    let k = free.len();
    if k < 2 {
        return None;
    }
    let scale_w = 1.0 + s_f64.budget.abs();
    let mut w = w_init.to_vec();
    for (i, &st) in state.iter().enumerate() {
        match st {
            BoxState::Lower => w[i] = b_f64.lo[i],
            BoxState::Upper => w[i] = b_f64.hi[i],
            BoxState::Free => {}
        }
    }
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
        let (beta, q) = if is_smooth_tilt {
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
        let norm2 = dot(w_cur, w_cur);
        let norm = if norm2 > 0.0 { norm2.sqrt() } else { 0.0 };
        let factor = if s_f64.radius > 0.0 && norm > 0.0 {
            (1.0 + s_f64.risk_aversion) * s_f64.radius / norm
        } else {
            0.0
        };
        let mut grad: Vec<f64> = w_cur.iter().map(|&x| factor * x).collect();
        for ((r, &ps), &qs) in rows_f64.iter().zip(p_f64).zip(&q) {
            let m = ps + s_f64.risk_aversion * qs;
            for (gi, &x) in grad.iter_mut().zip(*r) {
                *gi -= m * x;
            }
        }
        let obj = s_f64.risk_aversion * dot(&q, &loss)
            + dot(p_f64, &loss)
            + (1.0 + s_f64.risk_aversion) * s_f64.radius * norm;
        Some(SmoothEval { beta, q, grad, obj })
    };

    let SmoothEval {
        mut beta,
        mut q,
        mut grad,
        mut obj,
    } = eval_state(&w)?;
    let mut nu = -free.iter().map(|&i| grad[i]).sum::<f64>() / k as f64;
    let residual_inf = |w_cur: &[f64], g_cur: &[f64], nu_cur: f64| -> f64 {
        let mut r = (sum(w_cur) - s_f64.budget).abs();
        for &fi in &free {
            r = r.max((g_cur[fi] + nu_cur).abs());
        }
        r
    };

    let mut cur_res = residual_inf(&w, &grad, nu);
    for _ in 0..24 {
        let g_scale = 1.0 + grad.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if cur_res <= 1e-13 * g_scale {
            break;
        }
        let h_full = smooth_hessian_f64(rows_f64, &w, s_f64.radius, s_f64.risk_aversion, beta, &q);
        let mut k_mat = vec![vec![0.0; k + 1]; k + 1];
        for a in 0..k {
            for c in 0..k {
                k_mat[a][c] = h_full[free[a]][free[c]];
            }
            k_mat[a][k] = 1.0;
            k_mat[k][a] = 1.0;
        }
        let lu = LuFactor::factor(&k_mat)?;
        let mut rhs = vec![0.0; k + 1];
        for a in 0..k {
            rhs[a] = -(grad[free[a]] + nu);
        }
        rhs[k] = -(sum(&w) - s_f64.budget);
        let delta = lu.solve_f64(&rhs)?;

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
            let nu_try = nu + step * delta[k];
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

    let g_scale = 1.0 + grad.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if cur_res > 1e-10 * g_scale || obj > obj_init + 1e-11 * (1.0 + obj_init.abs()) {
        return None;
    }
    if !verify_box_kkt(&state, &w, &grad, nu, g_scale, scale_w, b_f64) {
        return None;
    }
    let h_pol = smooth_hessian_f64(rows_f64, &w, s_f64.radius, s_f64.risk_aversion, beta, &q);
    let mut k0_mat = vec![vec![0.0; k + 1]; k + 1];
    for a in 0..k {
        for c in 0..k {
            k0_mat[a][c] = h_pol[free[a]][free[c]];
        }
        k0_mat[a][k] = 1.0;
        k0_mat[k][a] = 1.0;
    }
    let k0_lu = LuFactor::factor(&k0_mat)?;

    if !active_derivs {
        let w_t: Vec<T> = w.into_iter().map(T::from_f64).collect();
        return evaluate(s, rows, p, w_t).ok();
    }

    let n_lift = if T::needs_second_order() { 2 } else { 1 };
    let mut w_f: Vec<T> = free.iter().map(|&i| T::from_f64(w[i])).collect();
    let mut nu_t = T::from_f64(nu);
    for _ in 0..n_lift {
        let w_cur = assemble_weights(&state, &free, &w_f, b);
        let g_cur = eval_smooth_grad(s, rows, p, &w_cur, is_smooth_tilt, unique_s0).ok()?;
        let mut rhs = Vec::with_capacity(k + 1);
        for &fi in &free {
            let r_i = g_cur[fi] + nu_t;
            rhs.push(-(r_i - T::from_f64(r_i.val())));
        }
        let r_b = sum(&w_cur) - s.budget;
        rhs.push(-(r_b - T::from_f64(r_b.val())));
        let delta = k0_lu.solve_real(&rhs)?;
        for a in 0..k {
            w_f[a] += delta[a];
        }
        nu_t += delta[k];
    }
    let w_lifted = assemble_weights(&state, &free, &w_f, b);
    if w_lifted.iter().any(|x| !x.all_lanes_finite()) {
        return None;
    }
    evaluate(s, rows, p, w_lifted).ok()
}

fn try_polish_and_lift_epigraph<T: Real>(
    ctx: &LiftContext<'_, T>,
    state_init: &[BoxState],
    w_init: &[f64],
    obj_init: f64,
    active_scen_init: &[usize],
) -> Option<WdroEvarReport<T>> {
    let (s, rows, p, b) = (ctx.s, ctx.rows, ctx.p, ctx.b);
    let (s_f64, rows_f64, p_f64, b_f64) = (ctx.s_f64, ctx.rows_f64, ctx.p_f64, ctx.b_f64);
    let active_derivs = ctx.active_derivs;
    let gamma = s_f64.risk_aversion;
    if gamma <= 0.0 {
        return None;
    }
    let state = state_init.to_vec();
    let free: Vec<usize> = state
        .iter()
        .enumerate()
        .filter_map(|(i, &st)| (st == BoxState::Free).then_some(i))
        .collect();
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
            return try_polish_and_lift_smooth(
                ctx,
                state_init,
                w_init,
                obj_init,
                false,
                active_scen[0],
            );
        }
        if m_a == 0 || m_a > k {
            return None;
        }
        let mut w = w_init.to_vec();
        for (i, &st) in state.iter().enumerate() {
            match st {
                BoxState::Lower => w[i] = b_f64.lo[i],
                BoxState::Upper => w[i] = b_f64.hi[i],
                BoxState::Free => {}
            }
        }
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
        let g_base0 = eval_base_grad(s_f64, rows_f64, p_f64, &w);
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
            let g_b = eval_base_grad(s_f64, rows_f64, p_f64, w_cur);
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
            let h_rad = smooth_hessian_f64(rows_f64, w_cur, s_f64.radius, gamma, 0.0, &[]);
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
            let delta = lu.solve_f64(&rhs)?;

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
        let norm_pol = dot(&w, &w).sqrt();
        let obj_pol = gamma * t + dot(p_f64, &losses_pol) + (1.0 + gamma) * s_f64.radius * norm_pol;
        if obj_pol > obj_init + 1e-11 * (1.0 + obj_init.abs()) {
            return None;
        }
        let mut grad_pol = eval_base_grad(s_f64, rows_f64, p_f64, &w);
        for (b_i, &sc) in active_scen.iter().enumerate() {
            let l_b = lam[b_i];
            for (g, &x) in grad_pol.iter_mut().zip(rows_f64[sc]) {
                *g -= l_b * x;
            }
        }
        let g_scale = 1.0 + grad_pol.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if !verify_box_kkt(&state, &w, &grad_pol, nu, g_scale, scale_w, b_f64) {
            return None;
        }
        let k0_mat = build_epi_mat(&w);
        let k0_lu = LuFactor::factor(&k0_mat)?;

        let mut w_f: Vec<T> = free.iter().map(|&i| T::from_f64(w[i])).collect();
        let mut t_t = T::from_f64(t);
        let mut nu_t = T::from_f64(nu);
        let mut lam_t: Vec<T> = lam.iter().copied().map(T::from_f64).collect();

        if active_derivs {
            let n_lift = if T::needs_second_order() { 2 } else { 1 };
            for _ in 0..n_lift {
                let w_cur = assemble_weights(&state, &free, &w_f, b);
                let g_b = eval_base_grad(s, rows, p, &w_cur);
                let mut rhs = Vec::with_capacity(dim);
                for &fi in &free {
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
                let delta = k0_lu.solve_real(&rhs)?;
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

        let w_lifted = assemble_weights(&state, &free, &w_f, b);
        let loss: Vec<T> = rows.iter().map(|r| -dot(r, &w_lifted)).collect();
        let mean = dot(p, &loss);
        let variance = loss
            .iter()
            .zip(p)
            .fold(T::zero(), |a, (&l, &ps)| a + ps * (l - mean) * (l - mean));
        let norm2 = dot(&w_lifted, &w_lifted);
        let norm = if norm2.val() > 0.0 {
            norm2.sqrt()
        } else {
            T::zero()
        };
        let shift = s.radius * norm;
        let factor = if norm.val() > 0.0 {
            (T::one() + s.risk_aversion) * s.radius / norm
        } else {
            T::zero()
        };
        let mut gradient: Vec<T> = w_lifted.iter().map(|&x| factor * x).collect();
        for (r, &ps) in rows.iter().zip(p) {
            for (g, &x) in gradient.iter_mut().zip(*r) {
                *g -= ps * x;
            }
        }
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
        let g = &report.gradient;
        let mut bound = dual_bound(b, &previous, g);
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
    let (state, free) = classify_active_box(&report_f64.weights, &report_f64.gradient, &b_f64);

    if converged && free.is_empty() {
        let w_lifted: Vec<T> = (0..n)
            .map(|i| match state[i] {
                BoxState::Lower => b.lo[i],
                BoxState::Upper => b.hi[i],
                BoxState::Free => T::from_f64(report_f64.weights[i]),
            })
            .collect();
        let mut r = evaluate(s, &rows, &p, w_lifted)?;
        r.iterations = iters;
        r.duality_gap = T::from_f64(gap_f64);
        return Ok(r);
    }

    if converged && free.len() == 1 {
        let f = free[0];
        let mut w_lifted = vec![T::zero(); n];
        let mut fixed_sum = T::zero();
        for (i, &st) in state.iter().enumerate() {
            if i != f {
                let wi = match st {
                    BoxState::Lower => b.lo[i],
                    BoxState::Upper => b.hi[i],
                    BoxState::Free => T::from_f64(report_f64.weights[i]),
                };
                w_lifted[i] = wi;
                fixed_sum += wi;
            }
        }
        w_lifted[f] = s.budget - fixed_sum;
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
    };

    let try_nonsmooth = || {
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
        if active_scen.len() == 1 {
            try_polish_and_lift_smooth(
                &ctx,
                &state,
                &report_f64.weights,
                obj_init,
                false,
                active_scen[0],
            )
        } else {
            try_polish_and_lift_epigraph(&ctx, &state, &report_f64.weights, obj_init, &active_scen)
        }
    };

    let lifted_opt = if beta_f64 > 0.0 {
        try_polish_and_lift_smooth(&ctx, &state, &report_f64.weights, obj_init, true, 0)
            .or_else(try_nonsmooth)
    } else {
        try_nonsmooth()
    };

    if let Some(mut r) = lifted_opt {
        let g_pol: Vec<f64> = r.gradient.iter().map(|x| x.val()).collect();
        let obj_pol = s_f64.risk_aversion * r.evar.val() - r.robust_mean.val();
        let bound_pol = dot(&g_pol, &b_f64.vertex(&g_pol)).max(obj_init - gap_f64);
        let gap_pol = (obj_pol - bound_pol).max(0.0);
        if converged || gap_pol <= 1e-11 * (1.0 + obj_pol.abs()) {
            r.iterations = iters;
            r.duality_gap = T::from_f64(gap_pol.min(gap_f64));
            return Ok(r);
        }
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
