//! Maximum entropy on the feasible face of a finite martingale transport polytope.
use super::{
    Gap, Grid,
    TransportError::{self, *},
    check_masses, grid_scale,
};
use crate::{Real, TapeScope};
use nalgebra::{DMatrix, DVector};

#[derive(Debug, Clone, PartialEq)]
pub struct EntropyMartingale<T = f64> {
    /// Directly normalized probabilities. On nearly coincident supports,
    /// recombining the rounded log potentials can lose precision.
    pub coupling: Vec<Vec<T>>,
    /// On admissible cells `log(pi) = a[i] + b[j] + h[i] (y[j]-x[i])`.
    /// Unused potentials for zero masses are set to zero.
    pub log_source: Vec<T>,
    pub log_target: Vec<T>,
    pub slope: Vec<T>,
    pub marginal_error: f64,
    pub martingale_error: f64,
}

struct Face {
    rows: Vec<Vec<usize>>,
    // A row tilt and a log weight per column. Fix the two affine
    // degrees of freedom in each interval at its contact endpoints.
    free: Vec<bool>,
    scale: f64,
    gaps: Vec<Gap>,
    targets: Vec<f64>,
}

impl Face {
    fn new(g: &Grid<f64>) -> Result<Self, TransportError> {
        let Grid { p, q, x, y } = *g;
        check_masses(p)?;
        check_masses(q)?;
        let scale = grid_scale(p, q, x, y)?;
        let mut free = vec![false; x.len() + y.len()];
        let mut cuts = Vec::new();
        let mut gaps = Vec::new();
        let mut targets = q.to_vec();
        // Equality of call prices forces zero mass across this strike
        // by conditional Jensen. The two call curves are linear between knots.
        for (j, &k) in y.iter().enumerate() {
            if q[j] == 0. {
                continue;
            }
            if let Some((gap, amount)) = g.contact(j, scale, 1e-4, 0.)? {
                if amount == 0. {
                    cuts.push(k);
                    continue;
                }
                // Keep the smaller indicators at repeated strikes so their
                // masses never have to be recovered by subtraction.
                if amount < 1e-4 * q[j]
                    && !(0..y.len()).any(|l| y[l] == k && q[l] > q[j])
                    && !gaps.iter().any(|a: &Gap| y[a.j] == k)
                {
                    targets[j] = amount;
                    gaps.push(gap);
                }
            }
            free[x.len() + j] = true;
        }
        let mut rows = Vec::with_capacity(x.len());
        for (i, &s) in x.iter().enumerate() {
            let mut row = vec![];
            if p[i] > 0. {
                let left = cuts
                    .iter()
                    .copied()
                    .filter(|&k| k <= s)
                    .fold(f64::NEG_INFINITY, f64::max);
                let right = cuts
                    .iter()
                    .copied()
                    .filter(|&k| k >= s)
                    .fold(f64::INFINITY, f64::min);
                if !left.is_finite() || !right.is_finite() {
                    return Err(Infeasible);
                }
                row.extend((0..y.len()).filter(|&j| q[j] > 0. && y[j] >= left && y[j] <= right));
                free[i] = left < right;
            }
            rows.push(row);
        }
        for gap in &mut gaps {
            for (i, row) in rows.iter().enumerate() {
                for &j in row {
                    let v = gap.payoff(g, i, j, scale);
                    if v > 0. {
                        gap.unit = gap.unit.min(v);
                    }
                }
            }
            if !gap.unit.is_finite() {
                return Err(Numerical);
            }
        }
        Ok(Self {
            rows,
            free,
            scale,
            gaps,
            targets,
        })
    }

    fn evaluate<T: Real>(
        &self,
        g: &Grid<T>,
        params: &[T],
        targets: &[T],
    ) -> (EntropyMartingale<T>, Vec<T>) {
        let Grid { p, q, x, y } = *g;
        let n = x.len();
        let mut a = vec![T::zero(); n];
        let mut b: Vec<_> = q
            .iter()
            .enumerate()
            .map(|(j, &mass)| {
                if mass.val() > 0. {
                    mass.ln() + params[n + j]
                } else {
                    T::zero()
                }
            })
            .collect();
        for gap in &self.gaps {
            b[gap.j] = q[gap.j].ln();
        }
        let slope: Vec<_> = params[..n].iter().map(|&h| h / self.scale).collect();
        let mut grad = vec![T::zero(); n];
        grad.extend(q.iter().map(|&v| -v));
        let mut pi = vec![vec![T::zero(); y.len()]; n];
        let mut martingale_error = 0_f64;
        for (i, row) in self.rows.iter().enumerate() {
            if row.is_empty() {
                continue;
            }
            // Shift the derivatives too. A dominant atom may have a large
            // log derivative even though its probability barely changes.
            let mut pivot = row[0];
            for &j in row {
                pi[i][j] = b[j] + slope[i] * (y[j] - x[i]);
                for gap in &self.gaps {
                    pi[i][j] += gap.payoff(g, i, j, self.scale) * params[n + gap.j].val();
                }
                if pi[i][j].val() > pi[i][pivot].val() {
                    pivot = j;
                }
            }
            let shift = pi[i][pivot];
            let mut sum = T::zero();
            for &j in row {
                let mut v = (pi[i][j] - shift).exp();
                for gap in &self.gaps {
                    let theta = params[n + gap.j];
                    if theta.has_nonzero_derivative_lanes() {
                        // Local multiplier (1 + u*t)^(z/u) through order two.
                        // At the smallest positive payoff z=u it is linear,
                        // avoiding cancellation between two large curvatures.
                        let t = theta - theta.val();
                        let z = gap.payoff(g, i, j, self.scale);
                        v *= T::one() + (z * t) * (T::one() + (z - gap.unit) * t * 0.5);
                    }
                }
                sum += v;
                pi[i][j] = v;
            }
            a[i] = p[i].ln() - sum.ln() - shift;
            for &j in row {
                let w = p[i] * (pi[i][j] / sum);
                pi[i][j] = w;
                grad[i] += w * ((y[j] - x[i]) / self.scale);
                grad[n + j] += w;
            }
            martingale_error = martingale_error.max(grad[i].val().abs() * self.scale);
        }
        let marginal_error = grad[n..].iter().map(|v| v.val().abs()).fold(0., f64::max);
        for gap in &self.gaps {
            let mut r = -targets[gap.j];
            for (i, row) in self.rows.iter().enumerate() {
                for &j in row {
                    r += pi[i][j] * gap.payoff(g, i, j, self.scale);
                }
            }
            grad[n + gap.j] = r;
        }
        for (d, &free) in grad.iter_mut().zip(&self.free) {
            if !free {
                *d = T::zero();
            }
        }
        (
            EntropyMartingale {
                coupling: pi,
                log_source: a,
                log_target: b,
                slope,
                marginal_error,
                martingale_error,
            },
            grad,
        )
    }

    // Convert the crossing positions to static calls and row tilts.
    // Subtract each call's chord so the target potentials at the two
    // contact strikes retain their original normalization.
    fn restore_potentials<T: Real>(
        &self,
        g: &Grid<T>,
        params: &[T],
        law: &mut EntropyMartingale<T>,
    ) -> Result<(), TransportError> {
        let n = g.x.len();
        for gap in &self.gaps {
            let k = g.y[gap.j];
            let theta = params[n + gap.j];
            let t = theta - theta.val();
            let beta = (theta - t * (t * gap.unit) * 0.5) / self.scale;
            let contacts =
                g.y.iter()
                    .enumerate()
                    .filter_map(|(j, &s)| (g.q[j].val() > 0. && !self.free[n + j]).then_some(s));
            let left = contacts
                .clone()
                .filter(|s| s.val() < k.val())
                .max_by(|a, b| a.val().total_cmp(&b.val()))
                .ok_or(Numerical)?;
            let right = contacts
                .filter(|s| s.val() > k.val())
                .min_by(|a, b| a.val().total_cmp(&b.val()))
                .ok_or(Numerical)?;
            let slope = (right - k) / (right - left);
            let inside = |s: T| left.val() < s.val() && s.val() < right.val();
            let value = |s: T| beta * ((s - k) * gap.delta(s, k) - (s - left) * slope);
            for (i, &x) in g.x.iter().enumerate() {
                if g.p[i].val() > 0. && inside(x) {
                    law.log_source[i] -= value(x);
                    law.slope[i] += beta * (slope - gap.delta(x, k));
                }
            }
            for (j, &y) in g.y.iter().enumerate() {
                if g.q[j].val() > 0. && inside(y) {
                    law.log_target[j] += value(y);
                }
            }
        }
        Ok(())
    }

    // Covariance of the tilt, target indicators and hedged calls in each row.
    fn hessian(&self, g: &Grid<f64>, pi: &[Vec<f64>]) -> DMatrix<f64> {
        let n = g.x.len();
        let mut indicator = self.free[n..].to_vec();
        for gap in &self.gaps {
            indicator[gap.j] = false;
        }
        let mut h = DMatrix::zeros(self.free.len(), self.free.len());
        for (i, row) in self.rows.iter().enumerate() {
            if !self.free[i] {
                continue;
            }
            let d = |j: usize| (g.y[j] - g.x[i]) / self.scale;
            let mean = row.iter().map(|&j| pi[i][j] * d(j)).sum::<f64>() / g.p[i];
            for &j in row {
                let w = pi[i][j];
                h[(i, i)] += w * (d(j) - mean).powi(2);
                if !indicator[j] {
                    continue;
                }
                h[(i, n + j)] = w * (d(j) - mean);
                h[(n + j, i)] = h[(i, n + j)];
                // Sum cross products instead of subtracting nearly equal
                // terms in w * (1 - w / p) near a deterministic row.
                for &k in row {
                    if j == k {
                        continue;
                    }
                    let cross = w * (pi[i][k] / g.p[i]);
                    h[(n + j, n + j)] += cross;
                    if indicator[k] {
                        h[(n + j, n + k)] -= cross;
                    }
                }
            }
            let mut centered = Vec::new();
            for gap in &self.gaps {
                let mut z: Vec<_> = row
                    .iter()
                    .map(|&j| gap.payoff(g, i, j, self.scale))
                    .collect();
                let avg = row.iter().zip(&z).map(|(&j, v)| pi[i][j] * v).sum::<f64>() / g.p[i];
                for v in &mut z {
                    *v -= avg;
                }
                centered.push((n + gap.j, z));
            }
            for (k, z) in &centered {
                for (idx, &j) in row.iter().enumerate() {
                    let c = pi[i][j] * z[idx];
                    h[(*k, i)] += c * (d(j) - mean);
                    h[(i, *k)] = h[(*k, i)];
                    if indicator[j] {
                        h[(*k, n + j)] += c;
                        h[(n + j, *k)] = h[(*k, n + j)];
                    }
                    for (l, other) in &centered {
                        h[(*k, *l)] += c * other[idx];
                    }
                }
            }
        }
        for (i, &free) in self.free.iter().enumerate() {
            if !free {
                h[(i, i)] = 1.;
            }
        }
        h
    }
}

/// Maximum-entropy martingale law on two finite supports. Normalize both
/// under the same numeraire. AD perturbations must preserve unit mass, equal
/// means, zero cells and the active convex-order contacts. For small grids,
/// damped Newton solves the row-normalized log dual with a dense Hessian.
pub fn try_entropy_martingale<T: Real>(
    source: &[T],
    target: &[T],
    x: &[T],
    y: &[T],
    iterations: usize,
) -> Result<EntropyMartingale<T>, TransportError> {
    let inputs = || source.iter().chain(target).chain(x).chain(y);
    if iterations == 0 || !inputs().all(|v| v.all_lanes_finite()) {
        return Err(InvalidInput(
            "expected finite inputs and positive iteration limit",
        ));
    }
    let values = |a: &[T]| a.iter().map(|v| v.val()).collect::<Vec<_>>();
    let g = Grid {
        p: &values(source),
        q: &values(target),
        x: &values(x),
        y: &values(y),
    };
    let face = Face::new(&g)?;
    let mut params = DVector::zeros(face.free.len());
    // Downweight large crossings before forming the first Hessian.
    // At adjacent contacts those moves can make the columns nearly identical.
    for gap in &face.gaps {
        params[x.len() + gap.j] = face.targets[gap.j].ln();
    }
    let (mut law, mut grad) = face.evaluate(&g, params.as_slice(), &face.targets);
    let norm = |r: &[f64], law: &EntropyMartingale| {
        r.iter()
            .zip(g.p.iter().chain(&face.targets))
            .enumerate()
            .filter(|(i, _)| face.free[*i])
            .map(|(i, (d, &mass))| {
                // Near an endpoint a tiny move can account for the entire
                // variance. Test mean balance relative to distance travelled.
                let scale = if i < g.x.len() {
                    face.rows[i]
                        .iter()
                        .map(|&j| law.coupling[i][j] * ((g.y[j] - g.x[i]) / face.scale).abs())
                        .sum::<f64>()
                } else {
                    mass
                };
                d.abs() / scale.max(f64::MIN_POSITIVE)
            })
            .fold(0., f64::max)
    };
    'newton: for _ in 0..iterations {
        let r = DVector::from_column_slice(&grad);
        let err = norm(&grad, &law);
        if err <= 5e-14 {
            break;
        }
        let dir = face
            .hessian(&g, &law.coupling)
            .lu()
            .solve(&r)
            .ok_or(Numerical)?;
        // A rare row can carry the only residual. Squaring its mass
        // would make even a large conditional-mean error look like zero.
        let merit = |r: &[f64]| r.iter().fold(0_f64, |norm, &v| norm.hypot(v));
        let current = merit(&grad);
        let mut step = 1.;
        loop {
            let trial = &params - step * &dir;
            let (new_law, next) = face.evaluate(&g, trial.as_slice(), &face.targets);
            if next.iter().all(|v| v.is_finite())
                && (merit(&next) < current
                    || (!face.gaps.is_empty() && norm(&next, &new_law) < err))
            {
                params = trial;
                law = new_law;
                grad = next;
                break;
            }
            step *= 0.5;
            if step < 1e-14 {
                break 'newton;
            }
        }
    }
    if norm(&grad, &law) > 2e-12
        || law.marginal_error > 2e-12
        || law.martingale_error / face.scale > 2e-12
    {
        return Err(NotConverged);
    }
    // At contact strikes the dual gauge suppresses a gradient equation.
    // An absolute tolerance alone can hide a missing endpoint atom.
    for (j, &q) in g.q.iter().enumerate() {
        let actual = law.coupling.iter().map(|row| row[j]).sum::<f64>();
        if (actual - q).abs() > 1e-8 * q {
            return Err(Numerical);
        }
    }
    TapeScope::rollback_on_err(|| {
        let active = Grid {
            p: source,
            q: target,
            x,
            y,
        };
        let mut theta: Vec<_> = params.iter().map(|&v| T::from_f64(v)).collect();
        let mut targets = target.to_vec();
        for gap in &face.gaps {
            targets[gap.j] = gap.price(&active, face.scale);
        }
        if inputs().any(|v| v.has_nonzero_derivative_lanes()) {
            // At a root, a correction with the fixed inverse Jacobian
            // recovers one further derivative order per pass.
            let inv = face
                .hessian(&g, &law.coupling)
                .try_inverse()
                .ok_or(Numerical)?;
            for _ in 0..T::derivative_order() {
                let (_, r) = face.evaluate(&active, &theta, &targets);
                for (i, z) in theta.iter_mut().enumerate() {
                    for (j, &v) in r.iter().enumerate() {
                        if inv[(i, j)] != 0. {
                            *z -= (v - v.val()) * inv[(i, j)];
                        }
                    }
                }
            }
        }
        let (mut out, _) = face.evaluate(&active, &theta, &targets);
        face.restore_potentials(&active, &theta, &mut out)?;
        if !out
            .coupling
            .iter()
            .flatten()
            .chain(&out.log_source)
            .chain(&out.log_target)
            .chain(&out.slope)
            .all(|v| v.all_lanes_finite())
        {
            return Err(Numerical);
        }
        Ok(out)
    })
}
