//! Finite transport with prescribed probability masses and optional martingale constraints.
use crate::{Real, ScaledJetCoeff, scalar::WideVal, sum_products};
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

fn add_mass(total: &mut (f64, f64), w: f64) {
    let (a, b) = crate::scalar::two_sum(total.0, w);
    total.0 = a;
    total.1 += b;
}

fn check_masses(p: &[f64]) -> Result<(), TransportError> {
    let mut sum = (0., 0.);
    for &w in p {
        add_mass(&mut sum, w);
    }
    let total = sum.0 + sum.1;
    if !total.is_finite() || (total - 1.).abs() > 1e-12 || p.iter().any(|&a| a < 0.) {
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

// Treat the smaller active support as columns. Expose both the flow and
// the hedge in the caller's original order. Signed costs are minimized.
struct OrdinaryTransport<'a> {
    rows: &'a [usize],
    cols: &'a [usize],
    p: &'a [f64],
    q: &'a [f64],
    payoff: &'a [Vec<f64>],
    transposed: bool,
    sign: f64,
}

impl OrdinaryTransport<'_> {
    fn at(&self, i: usize, j: usize) -> (usize, usize) {
        if self.transposed { (j, i) } else { (i, j) }
    }

    fn price(&self, i: usize, j: usize) -> f64 {
        let (i, j) = self.at(i, j);
        self.sign * self.payoff[i][j]
    }

    // Fill in ascending order of mass so rounding of the total cannot
    // erase a tail. Return whether the simplex could select another optimum.
    fn fill(&self, w: &mut [Vec<f64>]) -> bool {
        let mut columns = self.cols.to_vec();
        columns.sort_by(|&a, &b| self.q[a].total_cmp(&self.q[b]));
        let (a, b) = (columns[0], columns[1]);
        let mut order = self.rows.to_vec();
        let difference = |&i: &usize, &j: &usize| {
            let (x, y) = (self.price(i, a), self.price(i, b));
            let (z, t) = (self.price(j, a), self.price(j, b));
            if x - y != z - t {
                return (x - y).total_cmp(&(z - t));
            }
            // Rounded differences can conceal a profitable exchange.
            sum_products(&[term(1., x), term(-1., y), term(-1., z), term(1., t)]).total_cmp(&0.)
        };
        // With two buckets, allocating w_i to the first leaves p_i - w_i
        // for the second. Ordering by incremental cost is already optimal
        // (Herdegen and Munari, eq. 2.1).
        if columns.len() == 2 {
            order.sort_by(difference);
        }
        let mut k = 0;
        let mut left = WideVal::from_f64(self.q[a]);
        for &i in &order {
            let mut mass = WideVal::from_f64(self.p[i]);
            loop {
                let (r, s) = self.at(i, columns[k]);
                left.add_assign(&mass.mul_f64(-1.));
                if left.to_f64() >= 0. || k + 1 == columns.len() {
                    w[r][s] = mass.to_f64();
                    break;
                }
                mass.add_assign(&left);
                w[r][s] = mass.to_f64();
                mass = left.mul_f64(-1.);
                k += 1;
                left = WideVal::from_f64(self.q[columns[k]]);
            }
        }
        let occupies = |i, j| {
            let (r, s) = self.at(i, j);
            w[r][s] > 0.
        };
        columns.len() > 2
            || order
                .windows(2)
                .any(|x| occupies(x[0], a) && occupies(x[1], b) && difference(&x[0], &x[1]).is_eq())
    }

    // Transferring row i from k to j (only possible when w_ik > 0) costs
    // c_ij - c_ik. Optimality is equivalent to no negative cycle in this
    // residual graph. Keep Bellman–Ford labels in payoff units even when
    // the LP cannot resolve the smaller costs (Király and Kovács §2.2).
    fn optimize(
        &self,
        w: &mut [Vec<f64>],
        u: &mut [f64],
        v: &mut [f64],
    ) -> Result<(), TransportError> {
        fn higher(x: &WideVal, y: &WideVal) -> bool {
            let mut delta = y.mul_f64(-1.);
            delta.add_assign(x);
            delta.to_f64() > 0.
        }
        let (u, v) = if self.transposed { (v, u) } else { (u, v) };
        let mut level = vec![WideVal::default(); v.len()];
        let mut prev = vec![None; v.len()];
        let mut cycle = Vec::new();
        // Limit refinement to one exchange per active cell in total.
        for _ in 0..=self.rows.len().saturating_mul(self.cols.len()) {
            let mut changed = None;
            for _ in self.cols {
                changed = None;
                for &i in self.rows {
                    let mut peak = None;
                    for &j in self.cols {
                        let (r, s) = self.at(i, j);
                        if w[r][s] == 0. {
                            continue;
                        }
                        let mut z = level[j].clone();
                        z.add_f64(self.price(i, j));
                        if peak.as_ref().is_none_or(|(_, b)| higher(&z, b)) {
                            peak = Some((j, z));
                        }
                    }
                    let (k, price) = peak.ok_or(Numerical)?;
                    for &j in self.cols {
                        if k == j {
                            continue;
                        }
                        let mut z = price.clone();
                        z.add_f64(-self.price(i, j));
                        if higher(&z, &level[j]) {
                            level[j] = z;
                            prev[j] = Some((i, k));
                            changed = Some(j);
                        }
                    }
                }
                if changed.is_none() {
                    return self.hedge(w, u, v, &level, &prev);
                }
            }
            // Following the predecessor chain for a full pass reaches
            // the cycle. Move the largest feasible mass around it.
            let mut j = changed.ok_or(Numerical)?;
            for _ in self.cols {
                j = prev[j].ok_or(Numerical)?.1;
            }
            let first = j;
            cycle.clear();
            let mut amount = f64::INFINITY;
            let mut cost = WideVal::default();
            loop {
                let (i, k) = prev[j].ok_or(Numerical)?;
                let (r, s) = self.at(i, k);
                amount = amount.min(w[r][s]);
                cost.add_f64(self.price(i, j));
                cost.add_f64(-self.price(i, k));
                cycle.push(((r, s), self.at(i, j)));
                j = k;
                if j == first {
                    break;
                }
            }
            if amount <= 0. || cost.to_f64() >= 0. {
                return Err(Numerical);
            }
            for &((i, j), (r, s)) in &cycle {
                w[i][j] -= amount;
                w[r][s] += amount;
            }
            prev.fill(None);
            level.fill(WideVal::default());
        }
        Err(NotConverged)
    }

    // Shifting a cash amount between row and column prices leaves the
    // hedge unchanged. Anchor first at the largest bucket, then at tight
    // edges if rounding spoils replication on the occupied cells.
    fn hedge(
        &self,
        w: &[Vec<f64>],
        u: &mut [f64],
        v: &mut [f64],
        level: &[WideVal],
        prev: &[Option<(usize, usize)>],
    ) -> Result<(), TransportError> {
        let &first = self
            .cols
            .iter()
            .max_by(|&&i, &&j| self.q[i].total_cmp(&self.q[j]))
            .ok_or(Numerical)?;
        let anchors = self.cols.iter().flat_map(|&j| {
            let from = prev[j].map(|(i, _)| {
                let mut a = level[j].clone();
                a.add_f64(self.price(i, j));
                a
            });
            [Some(level[j].clone()), from].into_iter().flatten()
        });
        let mut best = f64::INFINITY;
        let mut col = vec![0.; v.len()];
        let mut row = vec![0.; u.len()];
        for shift in std::iter::once(level[first].clone()).chain(anchors) {
            for &j in self.cols {
                let mut b = level[j].mul_f64(-1.);
                b.add_assign(&shift);
                col[j] = b.to_f64();
            }
            if col.iter().any(|a| !a.is_finite()) {
                continue;
            }
            let mut gap = WideVal::default();
            for &i in self.rows {
                row[i] = self
                    .cols
                    .iter()
                    .map(|&j| {
                        let c = self.price(i, j);
                        let a = c - col[j];
                        if a + col[j] > c { a.next_down() } else { a }
                    })
                    .fold(f64::INFINITY, f64::min);
                for &j in self.cols {
                    let (r, s) = self.at(i, j);
                    if w[r][s] > 0. {
                        let z = ScaledJetCoeff::from_f64(w[r][s]);
                        gap.add_coeff_mul_f64(z, self.price(i, j));
                        gap.add_coeff_mul_f64(z, -row[i]);
                        gap.add_coeff_mul_f64(z, -col[j]);
                    }
                }
            }
            let defect = gap.to_f64().abs();
            if defect < best {
                best = defect;
                for &i in self.rows {
                    u[i] = self.sign * row[i];
                }
                for &j in self.cols {
                    v[j] = self.sign * col[j];
                }
            }
            if defect == 0. {
                break;
            }
        }
        best.is_finite().then_some(()).ok_or(Numerical)
    }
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
#[derive(Debug, Clone, Copy, PartialEq)]
struct Gap {
    j: usize,
    put: bool,
    at_strike: f64,
    complement: f64,
    unit: f64,
}

impl Gap {
    fn new(g: &Grid<f64>, j: usize, put: bool) -> Self {
        let mut left = f64::NEG_INFINITY;
        let mut right = f64::INFINITY;
        for (&y, &w) in g.y.iter().zip(g.q) {
            if w > 0. && y < g.y[j] {
                left = left.max(y);
            } else if w > 0. && y > g.y[j] {
                right = right.min(y);
            }
        }
        // Equalize the two adjacent payoffs when X is at the strike.
        // This keeps the tilt from cancelling a large call position.
        let (at_strike, complement) = if left.is_finite() && right.is_finite() {
            // Both the total width and either move can overflow in price
            // units. Form the two weights independently at asymmetric knots.
            let h = if (right - left).is_finite() { 1. } else { 0.5 };
            let width = h * right - h * left;
            (
                (h * right - h * g.y[j]) / width,
                (h * g.y[j] - h * left) / width,
            )
        } else {
            (0.5, 0.5)
        };
        Self {
            j,
            put,
            at_strike,
            complement,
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
        self.crossing(g.x[i], g.y[j], g.y[self.j], scale)
    }

    fn crossing<T: Real>(&self, x: T, y: T, k: T, scale: f64) -> T {
        let d = if x.val() == k.val() && y.val() > k.val() {
            self.complement
        } else {
            self.delta(y, k) - self.delta(x, k)
        };
        if d == 0. {
            return T::zero();
        }
        if !((y.val() - k.val()) / scale).is_finite() {
            let c = ScaledJetCoeff::from_f64(d) / scale;
            return sum_products(&[(c, [y]), (-c, [k])]);
        }
        (y - k) / scale * d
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

/// A delta-hedged call at an active target strike. Its nonnegative payoff
/// has mean equal to the difference of the two call prices, in units of
/// the supplied support scale. Zero price rules out crossing the strike.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MartingaleContact {
    gap: Gap,
    strike: f64,
    scale: f64,
    price: f64,
}

impl MartingaleContact {
    /// Both measures are (support points, nonnegative weights). Supply the
    /// same mass, forward and numeraire after any carry adjustment. The
    /// caller checks those conditions and convex order at its own tolerance.
    /// `j` indexes the target points and `scale` is a positive price unit.
    pub fn at_strike(
        (x, p): (&[f64], &[f64]),
        (y, q): (&[f64], &[f64]),
        j: usize,
        scale: f64,
    ) -> Result<Self, TransportError> {
        if !scale.is_finite()
            || scale <= 0.
            || j >= q.len()
            || q[j] <= 0.
            || [(x, p), (y, q)].into_iter().any(|(s, w)| {
                s.len() != w.len()
                    || !s.iter().all(|z| z.is_finite())
                    || !w.iter().all(|v| v.is_finite() && *v >= 0.)
                    || !w.iter().any(|v| *v > 0.)
            })
        {
            return Err(InvalidInput(
                "expected finite measures, an active target strike and a positive scale",
            ));
        }
        let grid = Grid { x, p, y, q };
        let (put, _) = grid.smaller_wing(j, scale);
        let (gap, price) = grid.signed_gap(j, scale, put)?;
        Ok(Self {
            gap,
            strike: y[j],
            scale,
            price,
        })
    }

    /// Call slope before division by the support scale. At the strike
    /// it balances the two nearest positive-mass target moves.
    pub fn delta(&self, s: f64) -> f64 {
        self.gap.delta(s, self.strike)
    }

    /// Realized hedged payoff from source point `x` to target point `y`.
    pub fn payoff(&self, x: f64, y: f64) -> f64 {
        self.gap.crossing(x, y, self.strike, self.scale)
    }

    /// Signed target minus source value, using the smaller call or put
    /// wing. A negative value indicates a violation of convex order.
    pub fn price(&self) -> f64 {
        self.price
    }
}

fn wing(z: &[f64], w: &[f64], k: f64, scale: f64, put: bool) -> f64 {
    z.iter()
        .zip(w)
        .filter(|(_, a)| **a > 0.)
        .map(|(&s, &a)| (if put { k - s } else { s - k }).max(0.) / scale * a)
        .sum()
}

impl Grid<'_, f64> {
    fn smaller_wing(&self, j: usize, scale: f64) -> (bool, f64) {
        let call = wing(self.y, self.q, self.y[j], scale, false);
        let put = wing(self.y, self.q, self.y[j], scale, true);
        (put <= call, call.min(put))
    }

    fn signed_gap(&self, j: usize, scale: f64, put: bool) -> Result<(Gap, f64), TransportError> {
        let gap = Gap::new(self, j, put);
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
        Ok((gap, amount))
    }

    // Estimate both wings cheaply, then resolve the smaller one with
    // expanded products before deciding the sign of a near-zero gap.
    fn contact(
        &self,
        j: usize,
        scale: f64,
        threshold: f64,
        floor: f64,
    ) -> Result<Option<(Gap, f64)>, TransportError> {
        let (put, outer) = self.smaller_wing(j, scale);
        let inner = wing(self.x, self.p, self.y[j], scale, put);
        if outer - inner > (threshold * outer).max(floor) {
            return Ok(None);
        }
        let (gap, amount) = self.signed_gap(j, scale, put)?;
        if amount < 0. {
            return Err(Infeasible);
        }
        Ok(Some((gap, amount)))
    }

    // Drop LP noise on impossible cells before checking masses, drift
    // and dual cost. A positive crossing at a zero-price contact is
    // impossible. A nonstationary row must have moves in both directions.
    fn restrict_row(&self, i: usize, row: &mut [f64], gaps: &[(Gap, f64)], width: f64) {
        let x = self.x[i];
        let (mut left, mut right) = (false, false);
        for (j, w) in row.iter_mut().enumerate().filter(|(_, w)| **w > 0.) {
            if gaps
                .iter()
                .any(|(gap, amount)| *amount == 0. && gap.payoff(self, i, j, width) > 0.)
            {
                *w = 0.;
            } else {
                left |= self.y[j] < x;
                right |= self.y[j] > x;
            }
        }
        if left != right {
            for (w, &y) in row.iter_mut().zip(self.y) {
                if y != x {
                    *w = 0.;
                }
            }
        }
    }
}

/// Tight undiscounted bounds for a finite payoff table, to LP tolerance.
/// With `Some((x,y))`, both supports must use the same martingale units.
/// Without it, every dependence structure with these marginals is admissible.
/// Ordinary transport uses sorted payoff differences for two active buckets
/// and checks for improving transfers when costs can cancel or span scales.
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
    let states: Vec<_> = (0..source.len()).filter(|&i| source[i] > 0.).collect();
    let deterministic = states
        .first()
        .copied()
        .filter(|&i| states.len() == 1 && source[i] == 1.);
    let diagonal = martingale
        .filter(|&(x, y)| source == target && x == y && x.windows(2).all(|w| w[0] < w[1]));
    let terminal: Vec<_> = (0..target.len()).filter(|&j| target[j] > 0.).collect();
    let binary =
        martingale.filter(|&(_, y)| terminal.len() == 2 && y[terminal[0]] != y[terminal[1]]);
    let unique = deterministic.is_some()
        || diagonal.is_some()
        || binary.is_some()
        || (martingale.is_none() && terminal.len() == 1);

    // A null row or column must not set the scale for any active constraint.
    let active = |i: usize, j: usize| source[i] > 0. && target[j] > 0.;
    let cells = states
        .iter()
        .flat_map(|&i| terminal.iter().map(move |&j| (i, j)));
    // Subtract a fixed payment only when the subtraction is exact (Sterbenz).
    let (lo, hi) = cells
        .clone()
        .map(|(i, j)| payoff[i][j])
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), c| {
            (lo.min(c), hi.max(c))
        });
    let cash = 0_f64.clamp(lo, hi);
    let cash = if !unique && hi - lo <= cash.abs() {
        cash
    } else {
        0.
    };
    let cost = |i: usize, j: usize| {
        if active(i, j) {
            payoff[i][j] - cash
        } else {
            0.
        }
    };
    let magnitudes = cells.map(|(i, j)| cost(i, j).abs()).filter(|&v| v > 0.);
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
    const RELATIVE_TOL: f64 = 1e-8;
    let units = if source.iter().chain(target).any(|&p| p > 0. && p < 1e-7) {
        65536.
    } else {
        1.
    };
    // Even after rescaling, absolute simplex tolerances can admit a
    // missing atom. Start those laws from an explicit feasible plan.
    let buckets = states.len().min(terminal.len());
    let direct = martingale.is_none()
        && buckets >= 2
        && (buckets == 2
            || source
                .iter()
                .chain(target)
                .any(|&p| p > 0. && p * units <= FEASIBILITY));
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
            if let Some((gap, amount)) = g.contact(j, width, RELATIVE_TOL, FEASIBILITY / units)?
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
        .filter(|(_, price)| *price > 0.)
        .map(|(_, amount)| (2. * FEASIBILITY / amount).log2().ceil().exp2())
        .fold(67_108_864., f64::max);
    let solve = |sign: f64,
                 units: f64,
                 range: f64,
                 extra: &[(Gap, f64)],
                 fill: bool|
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
            error <= 2. * FEASIBILITY / units && error <= RELATIVE_TOL * b
        };
        let (mut u, mut v, mut h, mut coupling) = (
            vec![0.; source.len()],
            vec![0.; target.len()],
            vec![0.; source.len()],
            vec![vec![0.; target.len()]; source.len()],
        );
        let transposed = states.len() < terminal.len();
        let (rows, cols, p, q) = if transposed {
            (&terminal, &states, target, source)
        } else {
            (&states, &terminal, source, target)
        };
        let ordinary = OrdinaryTransport {
            rows,
            cols,
            p,
            q,
            payoff,
            sign,
            transposed,
        };
        let mut compare_lp = false;
        if let Some(k) = deterministic {
            coupling[k].copy_from_slice(target);
            v.copy_from_slice(&payoff[k]);
        } else if let [j] = terminal.as_slice()
            && martingale.is_none()
        {
            for &i in &states {
                coupling[i][*j] = source[i];
                u[i] = payoff[i][*j];
            }
        } else if fill {
            compare_lp = ordinary.fill(&mut coupling);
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
                if let Some(g) = &grid {
                    g.restrict_row(i, &mut coupling[i], &gaps, width);
                }
            }
            for a in u.iter_mut().chain(&mut v) {
                *a *= sign * scale;
            }
            for a in &mut h {
                *a = *a * sign * scale / range;
            }
            for a in &mut u {
                *a += cash;
            }
        }
        // Relative error in the gross objective can hide an entire small
        // bucket or a residual after cancellation between signed payments.
        if !unique
            && martingale.is_none()
            && (direct || lo < 0. && hi > 0. || low < RELATIVE_TOL * high)
        {
            ordinary.optimize(&mut coupling, &mut u, &mut v)?;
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
        let mut mass = vec![(0., 0.); target.len()];
        let mut terms = Vec::new();
        let mut absolute = 0.;
        let mut drift = 0_f64;
        let mut crossings = vec![0.; gaps.len()];
        for (i, row) in coupling.iter().enumerate() {
            let mut row_sum = (0., 0.);
            let (mut moment, mut travel, mut nearest) = (0., 0., 1_f64);
            for (j, &w) in row.iter().enumerate() {
                let d = diff(i, j);
                moment += w * d;
                travel += w * d.abs();
                if d != 0. {
                    nearest = nearest.min(d.abs());
                }
                let c = payoff[i][j];
                if w > 0. {
                    add_mass(&mut row_sum, w);
                    add_mass(&mut mass[j], w);
                    terms.push(term(w, c - cash));
                    absolute += w * (c - cash).abs();
                    // A rounded marginal sum can hide a missing crossing.
                    if let Some(g) = &grid {
                        for (price, (gap, _)) in crossings.iter_mut().zip(&gaps) {
                            *price += w * gap.payoff(g, i, j, width);
                        }
                    }
                }
                let move_value = martingale.map_or(0., |(x, y)| h[i] * (y[j] - x[i]));
                let hedge = u[i] + v[j] + move_value;
                let part = if active(i, j) { c - cash } else { c };
                let tol =
                    1e-9 * part.abs() + 1e-13 * low.min(scale) + 4. * f64::EPSILON * cash.abs();
                if !hedge.is_finite() || sign * (hedge - c) > tol {
                    return Err(Numerical);
                }
            }
            let lp_error = if unique {
                0.
            } else {
                1e-13 * nearest * source[i]
            };
            if !mass_ok(row_sum.0 + row_sum.1, source[i])
                || moment.abs() > 2e-10 * travel + lp_error
            {
                return Err(Numerical);
            }
            if travel > 0. {
                drift = drift.max(moment.abs() / travel);
            }
        }
        terms.push(term(1., cash));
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
        if mass
            .iter()
            .zip(target)
            .any(|(a, b)| !mass_ok(a.0 + a.1, *b))
            || !value.is_finite()
            || !absolute.is_finite()
            || !dual_value.is_finite()
            || (dual_value - value).abs()
                > 1e-9 * absolute + 1e-13 * low.min(scale) + 4. * f64::EPSILON * cash.abs()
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
            if *amount > 0. {
                error = error.max((price / amount - 1.).abs());
            }
        }
        Ok((optimum, error, compare_lp))
    };
    let bound = |sign| {
        let base = solve(sign, units, range, &[], direct);
        // On a nonunique face preserve the simplex's choice if it
        // attains the independently computed extremum.
        if let Ok((plan, _, true)) = &base
            && let Ok((opt, d, _)) = solve(sign, units, range, &[], false)
            && d <= RELATIVE_TOL
            && opt.value == plan.value
        {
            return Ok(opt);
        }
        // Near a contact a small drift can absorb the crossing payoff.
        // Keep the solution with the smaller relative residual.
        let residual = match &base {
            Ok((_, d, _)) => *d,
            Err(Numerical) => f64::INFINITY,
            Err(_) => 0.,
        };
        let retry = residual > 4. * f64::EPSILON;
        if !gaps.is_empty()
            && fine_units.is_finite()
            && residual > 0.
            && (retry || gaps.iter().any(|(_, amount)| *amount > 0.))
            && let Ok((opt, d, _)) = solve(sign, fine_units, width, &gaps, false)
            && d < residual
            && d <= RELATIVE_TOL
        {
            return Ok(opt);
        }
        if !unique
            && martingale.is_some()
            && retry
            && let Ok((opt, d, _)) = solve(sign, 1_048_576., range, &[], false)
            && d < residual
            && d <= RELATIVE_TOL
        {
            return Ok(opt);
        }
        let (opt, error, _) = base?;
        (error <= RELATIVE_TOL).then_some(opt).ok_or(Numerical)
    };
    let lower = bound(1.)?;
    let upper = bound(-1.)?;
    if lower.value - upper.value > scale * 1e-9 {
        return Err(Numerical);
    }
    Ok(TransportBounds { lower, upper })
}
