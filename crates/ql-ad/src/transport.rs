//! Finite transport with prescribed probability masses and optional martingale constraints.
use crate::{Real, ScaledJetCoeff, sum_products};
use microlp::{ComparisonOp::Eq, OptimizationDirection, Problem, SolutionStatus, SolveOptions};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportError {
    InvalidInput(&'static str),
    Infeasible,
    Numerical,
    NotConverged,
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidInput(message) => message,
            Self::Infeasible => "no feasible transport with these marginals",
            Self::Numerical => "transport solution failed numerical checks",
            Self::NotConverged => "transport iteration did not converge",
        })
    }
}
impl std::error::Error for TransportError {}
use TransportError::*;

mod entropy;
pub use entropy::*;

/// Extremal joint law and a dual hedge in the original payoff units.
/// The lower (upper) hedge `u[i] + v[j] + delta[i] (y[j] - x[i])` lies
/// below (above) the payoff at each grid point, to solver tolerance.
#[derive(Debug, Clone, PartialEq)]
pub struct TransportOptimum {
    pub value: f64,
    pub coupling: Vec<Vec<f64>>,
    pub source_potentials: Vec<f64>,
    pub target_potentials: Vec<f64>,
    /// Zero for ordinary transport.
    pub delta: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TransportBounds {
    pub lower: TransportOptimum,
    pub upper: TransportOptimum,
}

fn check_masses(p: &[f64]) -> Result<(), TransportError> {
    let total = p.chunks(64).map(|c| c.iter().sum::<f64>()).sum::<f64>();
    if p.iter().any(|&a| !a.is_finite() || a < 0.) || (total - 1.).abs() > 1e-12 {
        return Err(InvalidInput(
            "expected nonnegative probability masses summing to one",
        ));
    }
    Ok(())
}

fn grid_scale(p: &[f64], q: &[f64], x: &[f64], y: &[f64]) -> Result<f64, TransportError> {
    if x.len() != p.len() || y.len() != q.len() || !x.iter().chain(y).all(|a| a.is_finite()) {
        return Err(InvalidInput(
            "expected finite support points for each marginal",
        ));
    }
    let active = x
        .iter()
        .zip(p)
        .chain(y.iter().zip(q))
        .filter_map(|(&s, &a)| (a > 0.).then_some(s));
    let lo = active.clone().fold(f64::INFINITY, f64::min);
    let hi = active.fold(f64::NEG_INFINITY, f64::max);
    let scale = if lo == hi { 1. } else { hi - lo };
    if !scale.is_finite() {
        return Err(Numerical);
    }
    let mean = |z: &[f64], w: &[f64]| {
        z.iter()
            .zip(w)
            .filter(|(_, a)| **a > 0.)
            .map(|(&s, &a)| (s - lo) / scale * a)
            .sum::<f64>()
    };
    if (mean(x, p) - mean(y, q)).abs() > 1e-12 {
        return Err(Infeasible);
    }
    Ok(scale)
}

fn term(mass: f64, payoff: f64) -> (ScaledJetCoeff, [f64; 1]) {
    (ScaledJetCoeff::from_f64(mass), [payoff])
}

struct Grid<'a, T> {
    p: &'a [T],
    q: &'a [T],
    x: &'a [T],
    y: &'a [T],
}

// Near a convex-order contact the difference of two call prices can be
// far smaller than either marginal error. The nonnegative payoff of a
// delta-hedged call measures that difference without cancellation.
struct Gap {
    j: usize,
    put: bool,
    at_strike: f64,
    unit: f64,
}

impl Gap {
    fn new(g: &Grid<f64>, j: usize, put: bool) -> Self {
        let mut left = f64::INFINITY;
        let mut right = f64::INFINITY;
        for (&y, &w) in g.y.iter().zip(g.q) {
            if w > 0. && y < g.y[j] {
                left = left.min(g.y[j] - y);
            } else if w > 0. && y > g.y[j] {
                right = right.min(y - g.y[j]);
            }
        }
        // Equalize the two adjacent payoffs when X is at the strike.
        // This keeps the tilt from cancelling a large call position.
        let at_strike = if left.is_finite() && right.is_finite() {
            right / (left + right)
        } else {
            0.5
        };
        Self {
            j,
            put,
            at_strike,
            unit: f64::INFINITY,
        }
    }

    fn delta<T: Real>(&self, s: T, k: T) -> f64 {
        if s.val() == k.val() {
            self.at_strike
        } else {
            f64::from(s.val() > k.val())
        }
    }

    fn payoff<T: Real>(&self, g: &Grid<T>, i: usize, j: usize, scale: f64) -> T {
        let k = g.y[self.j];
        (g.y[j] - k) / scale * (self.delta(g.y[j], k) - self.delta(g.x[i], k))
    }

    fn price<T: Real>(&self, g: &Grid<T>, scale: f64) -> T {
        let k = g.y[self.j];
        let mut terms = Vec::new();
        for (z, w, sign) in [(g.y, g.q, 1.), (g.x, g.p, -1.)] {
            for (&s, &p) in z.iter().zip(w) {
                let d = self.delta(s, k) - f64::from(self.put);
                if d != 0. && p.val() > 0. {
                    // Expand even the distance so translations of the grid
                    // cannot round away a small probability difference.
                    let c = ScaledJetCoeff::from_f64(sign * d) / scale;
                    terms.extend([(c, [p, s]), (-c, [p, k])]);
                }
            }
        }
        sum_products(&terms)
    }
}

impl Grid<'_, f64> {
    // Estimate both wings cheaply, then resolve the smaller one with
    // expanded products before deciding the sign of a near-zero gap.
    fn contact(
        &self,
        j: usize,
        scale: f64,
        threshold: f64,
        floor: f64,
    ) -> Result<Option<(Gap, f64)>, TransportError> {
        let k = self.y[j];
        let price = |z: &[f64], w: &[f64], sign: f64| {
            z.iter()
                .zip(w)
                .filter(|(_, a)| **a > 0.)
                .map(|(&s, &a)| (sign * (s - k)).max(0.) / scale * a)
                .sum::<f64>()
        };
        let call = price(self.y, self.q, 1.);
        let put = price(self.y, self.q, -1.);
        let outer = call.min(put);
        let inner = price(self.x, self.p, if call < put { 1. } else { -1. });
        if outer - inner > (threshold * outer).max(floor) {
            return Ok(None);
        }
        let gap = Gap::new(self, j, put <= call);
        let amount = gap.price(self, scale);
        // A very distant atom can underflow the scaled gap to zero.
        if amount == 0. && scale > 1. {
            let raw = gap.price(self, 1.);
            if raw != 0. {
                return Err(if raw < 0. { Infeasible } else { Numerical });
            }
        }
        if !amount.is_finite() {
            return Err(Numerical);
        }
        if amount < 0. {
            return Err(Infeasible);
        }
        Ok(Some((gap, amount)))
    }
}

/// Tight undiscounted bounds for a finite payoff table, to LP tolerance.
/// With `Some((x,y))`, both supports must use the same martingale units.
/// Without it, every dependence structure with these marginals is admissible.
/// The full table and the extremal joint masses are stored in memory.
pub fn try_transport_bounds(
    source: &[f64],
    target: &[f64],
    payoff: &[Vec<f64>],
    martingale: Option<(&[f64], &[f64])>,
) -> Result<TransportBounds, TransportError> {
    check_masses(source)?;
    check_masses(target)?;
    if payoff.len() != source.len()
        || payoff
            .iter()
            .any(|r| r.len() != target.len() || !r.iter().all(|v| v.is_finite()))
    {
        return Err(InvalidInput(
            "expected one finite payoff per pair of states",
        ));
    }
    let range = match martingale {
        Some((x, y)) => grid_scale(source, target, x, y)?,
        None => 1.,
    };
    // A null row or column must not set the scale for any active constraint.
    let active = |i: usize, j: usize| source[i] > 0. && target[j] > 0.;
    let cost = |i: usize, j: usize| if active(i, j) { payoff[i][j] } else { 0. };
    let magnitudes = (0..source.len())
        .flat_map(|i| (0..target.len()).map(move |j| cost(i, j).abs()))
        .filter(|&v| v > 0.);
    let high = magnitudes.clone().fold(0., f64::max);
    let low = magnitudes.fold(f64::INFINITY, f64::min);
    let scale = if high == 0. {
        1.
    } else {
        high.sqrt() * low.max(high * 1e-12).sqrt()
    };

    // microlp uses absolute feasibility tolerances. Resolve small tail
    // probabilities without magnifying ordinary-grid summation error.
    const FEASIBILITY: f64 = 1e-10;
    let units = if source.iter().chain(target).any(|&p| p > 0. && p < 1e-7) {
        65536.
    } else {
        1.
    };
    let deterministic = source
        .iter()
        .position(|&p| p == 1.)
        .filter(|&k| source.iter().enumerate().all(|(i, &p)| i == k || p == 0.));
    let diagonal = martingale
        .filter(|&(x, y)| source == target && x == y && x.windows(2).all(|w| w[0] < w[1]));
    let terminal: Vec<_> = (0..target.len()).filter(|&j| target[j] > 0.).collect();
    let binary =
        martingale.filter(|&(_, y)| terminal.len() == 2 && y[terminal[0]] != y[terminal[1]]);
    let unique = deterministic.is_some() || diagonal.is_some() || binary.is_some();
    // A power-of-two divisor preserves binary moment coefficients.
    let width = range.log2().ceil().exp2().min(f64::MAX);
    let grid = martingale.map(|(x, y)| Grid {
        p: source,
        q: target,
        x,
        y,
    });
    let mut gaps: Vec<(Gap, f64)> = Vec::new();
    if let Some(g) = &grid
        && !unique
    {
        for &j in &terminal {
            if let Some((gap, amount)) = g.contact(j, width, 1e-8, FEASIBILITY / units)?
                && amount > 0.
                && !gaps.iter().any(|(a, _)| g.y[a.j] == g.y[j])
            {
                gaps.push((gap, amount));
            }
        }
    }
    // Keep the smallest crossing above the LP feasibility tolerance.
    // Excessive rescaling can lose precision on claims with a cash leg.
    let fine_units = gaps
        .iter()
        .map(|(_, amount)| (2. * FEASIBILITY / amount).log2().ceil().exp2())
        .fold(67_108_864., f64::max);
    let solve = |sign: f64,
                 units: f64,
                 range: f64,
                 extra: &[(Gap, f64)]|
     -> Result<_, TransportError> {
        let diff = |i: usize, j: usize| {
            if active(i, j) {
                martingale.map_or(0., |(x, y)| (y[j] - x[i]) / range)
            } else {
                0.
            }
        };
        let mut mass_error = 0_f64;
        let mut mass_ok = |a: f64, b: f64| {
            let error = (a - b).abs();
            if b > 0. {
                mass_error = mass_error.max(error / b);
            }
            error <= 2. * FEASIBILITY / units && error <= 1e-8 * b
        };
        let (mut u, mut v, mut h, mut coupling) = (
            vec![0.; source.len()],
            vec![0.; target.len()],
            vec![0.; source.len()],
            vec![vec![0.; target.len()]; source.len()],
        );
        if let Some(k) = deterministic {
            coupling[k].copy_from_slice(target);
            v.copy_from_slice(&payoff[k]);
        } else if let Some((x, _)) = diagonal {
            // E[(Y-X)²] = E[Y²]-E[X²] = 0. For the signed lower
            // hedge make sign*v concave. Each downward slope jump
            // closes the gap between the row's left and right secants.
            let mut slope = 0_f64;
            for (k, &i) in terminal.iter().enumerate() {
                coupling[i][i] = source[i];
                let d = payoff[i][i];
                u[i] = d - v[i];
                if terminal.len() == 1 {
                    continue;
                }
                let secant = |&j: &usize| {
                    let dx = x[j] - x[i];
                    // Leave room for rounding on off-diagonal moves
                    // where large hedge legs can cancel to zero.
                    let pad = 8. * f64::EPSILON * v[i].abs().max(d.abs()).max((slope * dx).abs());
                    (sign * (payoff[i][j] - d) - pad) / dx
                };
                let left = terminal[..k]
                    .iter()
                    .map(secant)
                    .fold(f64::NEG_INFINITY, f64::max);
                let right = terminal[k + 1..]
                    .iter()
                    .map(secant)
                    .fold(f64::INFINITY, f64::min);
                h[i] = sign * ((if k == 0 { right } else { left }) - slope);
                if let Some(&j) = terminal.get(k + 1) {
                    slope += (right - left).min(0.);
                    v[j] = (sign * slope).mul_add(x[j] - x[i], v[i]);
                }
            }
        } else if let Some((x, y)) = binary {
            // Each row is determined by its barycentre. The line
            // through the two terminal payoffs replicates it exactly.
            let (a, b) = (terminal[0], terminal[1]);
            let width = y[b] - y[a];
            for (i, &p) in source.iter().enumerate().filter(|(_, p)| **p > 0.) {
                let l = (y[b] - x[i]) / width;
                let r = (x[i] - y[a]) / width;
                if x[i] < y[a].min(y[b]) || x[i] > y[a].max(y[b]) {
                    return Err(Infeasible);
                }
                coupling[i][a] = p * l;
                coupling[i][b] = p * r;
                if (coupling[i][a] == 0. && x[i] != y[b]) || (coupling[i][b] == 0. && x[i] != y[a])
                {
                    return Err(Numerical);
                }
                h[i] = (payoff[i][b] - payoff[i][a]) / width;
                // Anchor at the smaller payoff, so a zero leg cancels exactly.
                let j = if payoff[i][a].abs() < payoff[i][b].abs() {
                    a
                } else {
                    b
                };
                u[i] = payoff[i][j] - h[i] * (y[j] - x[i]);
            }
        } else {
            let mut lp = Problem::new(OptimizationDirection::Minimize);
            let vars: Vec<Vec<_>> = payoff
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    row.iter()
                        .enumerate()
                        .map(|(j, _)| lp.add_var(sign * cost(i, j) / scale, (0., f64::INFINITY)))
                        .collect()
                })
                .collect();
            let rows: Vec<_> = vars
                .iter()
                .zip(source)
                .map(|(row, &p)| lp.add_constraint(row.iter().map(|&v| (v, 1.)), Eq, p * units))
                .collect();
            let cols: Vec<_> = target
                .iter()
                .enumerate()
                .map(|(j, &q)| {
                    lp.add_constraint(vars.iter().map(|row| (row[j], 1.)), Eq, q * units)
                })
                .collect();
            let moments: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    martingale.map(|_| {
                        lp.add_constraint(
                            row.iter().enumerate().map(|(j, &v)| (v, diff(i, j))),
                            Eq,
                            0.,
                        )
                    })
                })
                .collect();
            // On retry, make the cost of crossing a near contact an explicit
            // constraint. The marginal equations can miss it by one ulp.
            let mut crosses = Vec::new();
            if let Some(g) = &grid {
                for (gap, amount) in extra {
                    let mut coeff = Vec::new();
                    for (i, row) in vars.iter().enumerate() {
                        for (j, &var) in row.iter().enumerate() {
                            if active(i, j) {
                                let z = gap.payoff(g, i, j, range);
                                if z > 0. {
                                    coeff.push((var, z));
                                }
                            }
                        }
                    }
                    crosses.push((gap, lp.add_constraint(coeff, Eq, amount * units)));
                }
            }
            let mut options = SolveOptions::default();
            options.tolerances.feasibility = FEASIBILITY;
            options.tolerances.prune_epsilon = 1e-12;
            let sol = lp
                .solve_with(options)
                .map_err(|e| match e {
                    microlp::Error::Infeasible => Infeasible,
                    _ => Numerical,
                })?
                .into_solution()
                .map_err(|_| NotConverged)?;
            if sol.status() != SolutionStatus::Optimal {
                return Err(NotConverged);
            }
            let dual = |r| sol.dual(r).filter(|v| v.is_finite()).ok_or(Numerical);
            for (j, col) in cols.into_iter().enumerate() {
                v[j] = dual(col)?;
            }
            for i in 0..source.len() {
                u[i] = dual(rows[i])?;
                h[i] = moments[i].map_or(Ok(0.), dual)?;
            }
            // Rewrite each crossing hedge as two calls and a forward
            // before checking and returning the ordinary dual potentials.
            if let Some(g) = &grid {
                for (gap, c) in crosses {
                    let a = dual(c)?;
                    let k = g.y[gap.j];
                    for &j in &terminal {
                        v[j] += a * ((g.y[j] - k).max(0.) / range);
                    }
                    for (i, &s) in g.x.iter().enumerate() {
                        if source[i] > 0. {
                            u[i] -= a * ((s - k).max(0.) / range);
                            h[i] -= a * gap.delta(s, k);
                        }
                    }
                }
            }
            for (i, row) in vars.iter().enumerate() {
                for (j, &var) in row.iter().enumerate() {
                    if !sol[var].is_finite() {
                        return Err(Numerical);
                    }
                    if active(i, j) {
                        coupling[i][j] = sol[var].max(0.) / units;
                        // Remove rounding violations of the pointwise inequality.
                        u[i] = u[i].min(sign * cost(i, j) / scale - v[j] - h[i] * diff(i, j));
                    }
                }
            }
            for a in u.iter_mut().chain(&mut v) {
                *a *= sign * scale;
            }
            for a in &mut h {
                *a = *a * sign * scale / range;
            }
        }
        // Extend the pointwise hedge to zero-mass states at no cost.
        for (i, &p) in source.iter().enumerate() {
            if p == 0. {
                h[i] = 0.;
                u[i] = sign
                    * payoff[i]
                        .iter()
                        .zip(&v)
                        .map(|(c, b)| sign * (c - b))
                        .fold(f64::INFINITY, f64::min);
            }
        }
        for (j, &q) in target.iter().enumerate() {
            if q == 0. && deterministic.is_none() {
                v[j] = sign
                    * (0..source.len())
                        .map(|i| {
                            let d = martingale.map_or(0., |(x, y)| y[j] - x[i]);
                            let m = h[i] * d;
                            sign * (payoff[i][j] - m - u[i])
                                - 4. * f64::EPSILON * m.abs().max(u[i].abs())
                        })
                        .fold(f64::INFINITY, f64::min);
            }
        }
        if !u.iter().chain(&v).chain(&h).all(|a| a.is_finite()) {
            return Err(Numerical);
        }
        let mut mass = vec![0.; target.len()];
        let mut terms = Vec::new();
        let mut absolute = 0.;
        let mut drift = 0_f64;
        let mut crossings = vec![0.; gaps.len()];
        for (i, row) in coupling.iter().enumerate() {
            let (mut moment, mut travel, mut nearest) = (0., 0., 1_f64);
            for (j, &w) in row.iter().enumerate() {
                let d = diff(i, j);
                mass[j] += w;
                moment += w * d;
                travel += w * d.abs();
                if d != 0. {
                    nearest = nearest.min(d.abs());
                }
                let c = payoff[i][j];
                if w > 0. {
                    terms.push(term(w, c));
                    absolute += w * c.abs();
                    // A rounded marginal sum can hide a missing crossing.
                    if let Some(g) = &grid {
                        for (price, (gap, _)) in crossings.iter_mut().zip(&gaps) {
                            *price += w * gap.payoff(g, i, j, width);
                        }
                    }
                }
                let move_value = martingale.map_or(0., |(x, y)| h[i] * (y[j] - x[i]));
                let hedge = u[i] + v[j] + move_value;
                let tol = 1e-9 * c.abs() + 1e-13 * low.min(scale);
                if !hedge.is_finite() || sign * (hedge - c) > tol {
                    return Err(Numerical);
                }
            }
            let lp_error = if unique {
                0.
            } else {
                1e-13 * nearest * source[i]
            };
            if !mass_ok(row.iter().sum(), source[i]) || moment.abs() > 2e-10 * travel + lp_error {
                return Err(Numerical);
            }
            if travel > 0. {
                drift = drift.max(moment.abs() / travel);
            }
        }
        let value = sum_products(&terms);
        terms.clear();
        terms.extend(
            source
                .iter()
                .zip(&u)
                .chain(target.iter().zip(&v))
                .map(|(&w, &c)| term(w, c)),
        );
        let dual_value = sum_products(&terms);
        if mass.iter().zip(target).any(|(a, b)| !mass_ok(*a, *b))
            || !value.is_finite()
            || !absolute.is_finite()
            || !dual_value.is_finite()
            || (dual_value - value).abs() > 1e-9 * absolute + 1e-13 * low.min(scale)
        {
            return Err(Numerical);
        }
        let optimum = TransportOptimum {
            value,
            coupling,
            source_potentials: u,
            target_potentials: v,
            delta: h,
        };
        let mut error = drift.max(mass_error);
        for (price, (_, amount)) in crossings.into_iter().zip(&gaps) {
            error = error.max((price / amount - 1.).abs());
        }
        Ok((optimum, error))
    };
    // At a near contact, a small drift or marginal error can absorb the
    // entire crossing payoff. Finer units also amplify summation noise,
    // so keep the checked solution with the smaller relative residual.
    let bound = |sign| {
        let base = solve(sign, units, range, &[]);
        let residual = match &base {
            Ok((_, d)) => *d,
            Err(Numerical) => f64::INFINITY,
            Err(_) => 0.,
        };
        if !gaps.is_empty()
            && fine_units.is_finite()
            && residual > 0.
            && let Ok((opt, d)) = solve(sign, fine_units, width, &gaps)
            && d < residual
        {
            return Ok(opt);
        }
        if !unique
            && martingale.is_some()
            && residual > 4. * f64::EPSILON
            && let Ok((opt, d)) = solve(sign, 1_048_576., range, &[])
            && d < residual
        {
            return Ok(opt);
        }
        base.map(|(opt, _)| opt)
    };
    let lower = bound(1.)?;
    let upper = bound(-1.)?;
    if lower.value - upper.value > scale * 1e-9 {
        return Err(Numerical);
    }
    Ok(TransportBounds { lower, upper })
}
