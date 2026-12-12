//! Unilateral credit losses with default decisions adapted to a scenario tree.
use super::{
    CvaLossGrid, DynamicCreditXvaCalculator, DynamicCreditXvaInput, E, Res, req_inp, req_num,
};
use microlp::{ComparisonOp::Eq, OptimizationDirection, Problem, SolutionStatus, SolveOptions};
use std::collections::BTreeMap;

/// Extremal unilateral CVAs and attainable joint laws on the supplied information sets.
#[derive(Clone, Debug, PartialEq)]
pub struct CausalCvaBounds {
    pub lower: f64,
    pub upper: f64,
    pub independent_cva: f64,
    /// Unconditional probabilities by default interval, followed by survival.
    pub default_time_mass: Vec<f64>,
    /// Joint probabilities by path and bucket at the minimum.
    pub lower_coupling: Vec<Vec<f64>>,
    /// Joint probabilities by path and bucket at the maximum.
    pub upper_coupling: Vec<Vec<f64>>,
}

impl DynamicCreditXvaCalculator<f64> {
    /// As in [Self::unilateral_cva_bounds], with default decisions restricted
    /// to the information available at each interval's right endpoint.
    /// `nodes[date][path]` labels histories, with one row per exposure date.
    /// Labels are local to a date. Histories can split but cannot merge.
    ///
    /// Paths at a node share a conditional probability of default in that
    /// bucket. Survival takes the residual. Only the unconditional default
    /// law is fitted, so the supplied pathwise CVA can lie outside this range.
    pub fn causal_unilateral_cva_bounds(
        &self,
        inp: &DynamicCreditXvaInput<'_>,
        nodes: &[Vec<usize>],
    ) -> Res<CausalCvaBounds> {
        let grid = self.cva_loss_grid(inp)?;
        let n = grid.loss.len();
        req_inp(
            nodes.len() + 1 == grid.default_time_mass.len()
                && nodes.iter().all(|row| row.len() == n),
            "expected one node label per exposure date and path",
        )?;
        let mut tree = Vec::new();
        let mut parent = vec![0; n];
        let mut spread = 0_f64;
        let mut weight = 0_f64;
        for (t, labels) in nodes.iter().chain(nodes.last()).enumerate() {
            let mut ids = BTreeMap::new();
            let mut level: Vec<Node> = Vec::new();
            for (i, &id) in labels.iter().enumerate() {
                let j = *ids.entry(id).or_insert_with(|| {
                    level.push(Node {
                        paths: Vec::new(),
                        parent: parent[i],
                        cost: 0.,
                    });
                    level.len() - 1
                });
                let node = &mut level[j];
                req_inp(node.parent == parent[i], "merging scenario histories")?;
                node.paths.push(i);
                parent[i] = node.paths[0];
            }
            // Only conditional means matter. A common cost at a date is
            // already fixed by its marginal, even if the exposure is huge.
            let mut base = f64::INFINITY;
            for node in &mut level {
                let anchor = node
                    .paths
                    .iter()
                    .map(|&i| grid.loss[i][t])
                    .fold(f64::INFINITY, f64::min);
                node.cost = anchor
                    + CvaLossGrid::sum(
                        node.paths
                            .iter()
                            .map(|&i| (grid.loss[i][t] - anchor) / node.paths.len() as f64),
                    );
                req_num(node.cost.is_finite(), "non-finite conditional credit loss")?;
                base = base.min(node.cost);
            }
            for node in &mut level {
                node.cost -= base;
                if node.cost > 0. {
                    let mass = grid.default_time_mass[t];
                    weight = weight.max(mass);
                    spread = spread.max(node.cost * mass);
                }
            }
            tree.push(level);
        }
        // Normalize by attainable contributions. A rare but expensive
        // bucket must not hide the rest of the objective from the solver.
        let scale = if spread > 0. { spread / weight } else { 1. };
        let (lower, lower_coupling) = grid.causal_optimum(&tree, scale, 1.)?;
        let (upper, upper_coupling) = grid.causal_optimum(&tree, scale, -1.)?;
        let tol = 1e-9 * grid.independent_cva.max(upper);
        req_num(
            lower - grid.independent_cva <= tol && grid.independent_cva - upper <= tol,
            "independence outside causal CVA bounds",
        )?;
        Ok(CausalCvaBounds {
            lower,
            upper,
            independent_cva: grid.independent_cva,
            default_time_mass: grid.default_time_mass,
            lower_coupling,
            upper_coupling,
        })
    }
}

struct Node {
    paths: Vec<usize>,
    parent: usize,
    cost: f64,
}

impl CvaLossGrid {
    fn causal_optimum(
        &self,
        tree: &[Vec<Node>],
        scale: f64,
        sign: f64,
    ) -> Res<(f64, Vec<Vec<f64>>)> {
        let q = &self.default_time_mass;
        let n = self.loss.len();
        let p = 1. / n as f64;
        let smallest = q.iter().copied().filter(|&m| m > 0.).fold(p, f64::min);
        let units = (1e-8 / smallest).max(1.).log2().ceil().exp2();
        req_num(
            units.is_finite(),
            "unrepresentable causal CVA probability scale",
        )?;
        let mut lp = Problem::new(OptimizationDirection::Minimize);
        let mut rows = vec![Vec::new(); n];
        let mut columns = Vec::new();
        for (t, groups) in tree.iter().enumerate() {
            if q[t] == 0. {
                continue;
            }
            // One variable is the joint mass per path in this node. Equal
            // path weights make this equivalent to a common default rule.
            let mut col = Vec::new();
            let mut states = Vec::new();
            for node in groups {
                let count = node.paths.len() as f64;
                let cost = sign * (node.cost / scale);
                req_num(
                    (count * cost).is_finite(),
                    "unrepresentable causal CVA cost",
                )?;
                let z = lp.add_var(count * cost, (0., f64::INFINITY));
                for &i in &node.paths {
                    rows[i].push(z);
                }
                col.push((z, count));
                states.push((&node.paths, z, cost));
            }
            let c = lp.add_constraint(col, Eq, q[t] * units);
            columns.push((t, states, c));
        }

        // Bucket totals fix total mass. Equal row sums therefore suffice.
        // Match siblings after their common prefix so that near-certain
        // earlier default cannot swallow the survival mass at a split.
        for node in tree.iter().flatten() {
            let (i, j) = (node.paths[0], node.parent);
            if i != j {
                let terms = rows[i]
                    .iter()
                    .zip(&rows[j])
                    .filter(|(a, b)| a != b)
                    .flat_map(|(&a, &b)| [(a, 1.), (b, -1.)]);
                lp.add_constraint(terms, Eq, 0.);
            }
        }
        let mut options = SolveOptions::default();
        options.tolerances.feasibility = 1e-10;
        let sol = lp
            .solve_with(options)
            .map_err(|e| E::NumericalFailure(e.to_string()))?
            .into_solution()
            .map_err(|_| E::NumericalFailure("causal CVA solve stopped".into()))?;
        req_num(
            sol.status() == SolutionStatus::Optimal,
            "causal CVA solve not optimal",
        )?;

        // Reprice the bucket shadow prices by backward optimal stopping.
        // At each node choose between default now and expected continuation.
        let mut next = vec![0.; n];
        let mut remaining = vec![0_f64; n];
        let mut tail = 0_f64;
        let mut gap = 0_f64;
        let mut budget = 0_f64;
        let mut plan = vec![vec![0.; q.len()]; n];
        for (step, (t, states, c)) in columns.into_iter().rev().enumerate() {
            let price = sol
                .dual(c)
                .ok_or_else(|| E::NumericalFailure("missing CVA dual".into()))?;
            req_num(price.is_finite(), "non-finite CVA dual")?;
            for (paths, z, cost) in states {
                let count = paths.len() as f64;
                budget = budget.max(q[t] * cost.abs());
                let stop = cost - price;
                let continuation = if step == 0 {
                    stop
                } else {
                    Self::sum(paths.iter().map(|&i| next[i])) / count
                };
                let best = stop.min(continuation);
                let mass = sol[z] / units;
                req_num(
                    mass.is_finite() && mass >= -1e-10 * p,
                    "invalid causal CVA mass",
                )?;
                // Sum local stopping and continuation regrets. This is the
                // primal-dual gap without subtracting nearly equal totals.
                let mass = mass.max(0.);
                gap += count * mass * (stop - best);
                // Remaining mass before the next decision is already
                // known here, even when it is tiny relative to earlier defaults.
                let first = remaining[paths[0]];
                for &i in paths {
                    req_num(
                        (remaining[i] - first).abs() <= 1e-9 * tail,
                        "causal CVA continuation mismatch",
                    )?;
                    gap += remaining[i] * (continuation - best);
                    remaining[i] += mass;
                    next[i] = best;
                    plan[i][t] = mass;
                }
            }
            tail += q[t];
            let actual = Self::sum(plan.iter().map(|row| row[t]));
            req_num(
                (actual - q[t]).abs() <= 1e-8 * q[t],
                "causal CVA bucket mismatch",
            )?;
        }
        req_num(
            remaining.into_iter().all(|w| (w - p).abs() <= 1e-9 * p),
            "causal CVA path mismatch",
        )?;
        let value = Self::sum(
            plan.iter()
                .flatten()
                .zip(self.loss.iter().flatten())
                .map(|(w, c)| w * c),
        );
        req_num(
            value.is_finite() && gap <= 1e-9 * budget + 16. * f64::EPSILON,
            "causal CVA dual mismatch",
        )?;
        Ok((value, plan))
    }
}
