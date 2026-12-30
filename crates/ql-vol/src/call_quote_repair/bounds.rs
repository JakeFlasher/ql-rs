use super::{CallQuote, CallQuoteRepairError, CallQuoteSlice, normalized_quotes, payoff_table};
use crate::bass_lv_and_multiperiod_mot::transport_grid::PayoffRange;
use microlp::{
    ComparisonOp, LinearExpr, OptimizationDirection, Problem, SolutionStatus, SolveOptions,
};
use ql_ad::{
    ScaledJetCoeff as Coeff,
    TransportError::{self, *},
    sum_products,
};

mod exact;

/// Extremal undiscounted price, joint law and semi-static hedge on a supplied grid.
/// At normalized levels x and y the hedge pays
/// `cash + initial_delta * (x - 1) + delta[i] * (y - x)`
/// plus the two call portfolios. Call quantities are in
/// original contract units, in quote order. At the upper bound long positions
/// cost the ask and shorts receive the bid. The lower bound reverses these sides.
#[derive(Clone, Debug, PartialEq)]
pub struct CallBandOptimum {
    pub value: f64,
    /// Joint probabilities indexed by earlier and later grid indices.
    pub coupling: Vec<Vec<f64>>,
    pub cash: f64,
    pub initial_delta: f64,
    pub delta: Vec<f64>,
    pub earlier_calls: Vec<f64>,
    pub later_calls: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CallBandBounds {
    pub lower: CallBandOptimum,
    pub upper: CallBandOptimum,
}

impl CallQuoteSlice {
    /// Sharp two-expiry bounds to LP tolerance across all martingale laws on
    /// the specified finite grid satisfying both sets of undiscounted call bands.
    /// No quote repair or widening is performed. Under deterministic carry the
    /// same increasing nonnegative grid represents S/F at both dates. Changing
    /// the grid can alter the bounds or feasibility. The payoff receives the two
    /// spot levels in original units and returns an undiscounted amount.
    /// Complete exact strips permit direct pricing for identical laws, a
    /// deterministic first level or a terminal law on the two grid endpoints.
    /// For general bands, differences below LP tolerance may be unresolved.
    pub fn payoff_bounds(
        &self,
        later: &Self,
        normalized_grid: &[f64],
        payoff: impl Fn(f64, f64) -> f64,
    ) -> Result<CallBandBounds, TransportError> {
        let grid = normalized_grid;
        if self.expiry >= later.expiry
            || grid.is_empty()
            || grid.iter().any(|&x| !x.is_finite() || x < 0.)
            || grid.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(InvalidInput(
                "expected increasing expiries and nonnegative increasing grid",
            ));
        }
        let normalize = |s: &Self| {
            normalized_quotes(s, f64::INFINITY).map_err(|e| match e {
                CallQuoteRepairError::InvalidInput(m) => InvalidInput(m),
                CallQuoteRepairError::Numerical(_) => Numerical,
            })
        };
        let quotes = [normalize(self)?, normalize(later)?];
        if grid[0] > 1. || grid[grid.len() - 1] < 1. {
            return Err(Infeasible);
        }
        let slices = [self, later];
        let spots = |s: &Self| {
            grid.iter()
                .map(|&x| {
                    let spot = s.forward * x;
                    if spot.is_finite() && (spot > 0. || x == 0.) {
                        Ok(spot)
                    } else {
                        Err(Numerical)
                    }
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let levels = [spots(self)?, spots(later)?];
        let mut table = payoff_table(&levels[0], &levels[1], payoff);
        let mut range = PayoffRange::new();
        for &c in table.iter().flatten() {
            if !c.is_finite() {
                return Err(InvalidInput("non-finite payoff on grid"));
            }
            range.add(c);
        }
        // Keep the simplex and hedge checks in the units of the variable
        // claim. Subtract the cash leg only when the difference is exact.
        let cash = range.cash();
        let cash = if range.spread() <= cash.abs() {
            cash
        } else {
            0.
        };
        if cash != 0. {
            for c in table.iter_mut().flatten() {
                *c -= cash;
            }
        }
        let finish = |mut bounds: CallBandBounds| {
            for opt in [&mut bounds.lower, &mut bounds.upper] {
                opt.cash += cash;
                opt.value += cash;
                if !opt.cash.is_finite() || !opt.value.is_finite() {
                    return Err(Numerical);
                }
            }
            Ok(bounds)
        };
        if let Some(bounds) = exact::bounds(grid, slices, &levels, &table)? {
            return finish(bounds);
        }
        let scale = table.iter().flatten().map(|v| v.abs()).fold(0., f64::max);
        let scale = if scale == 0. { 1. } else { scale };

        // Superhedge each sign of the claim. Constraint shadow prices give
        // the extremal law. Scale the objective to resolve small tail masses.
        let solve_once = |sign: f64, retry: bool| -> Result<CallBandOptimum, TransportError> {
            let units = if retry {
                2_f64.powi(32)
            } else {
                2_f64.powi(16)
            };
            if quotes
                .iter()
                .flatten()
                .any(|q| !(q.ask * units).is_finite())
            {
                return Err(Numerical);
            }
            let free = (f64::NEG_INFINITY, f64::INFINITY);
            let mut lp = Problem::new(OptimizationDirection::Minimize);
            let cash = lp.add_var(units, free);
            let initial = lp.add_var(0., free);
            let mut calls = |row: &[CallQuote]| {
                row.iter()
                    .map(|q| {
                        let buy = lp.add_var(q.ask * units, (0., f64::INFINITY));
                        let sell = lp.add_var(-q.bid * units, (0., f64::INFINITY));
                        (buy, sell)
                    })
                    .collect::<Vec<_>>()
            };
            let positions = [calls(&quotes[0]), calls(&quotes[1])];
            let mut deltas = Vec::new();
            let mut constraints = Vec::new();
            let mut columns: Vec<_> = (0..grid.len()).collect();
            if retry {
                columns.reverse();
            }
            for (i, &x) in grid.iter().enumerate() {
                let delta = lp.add_var(0., free);
                deltas.push(delta);
                for &j in &columns {
                    let y = grid[j];
                    let mut lhs = LinearExpr::from([(cash, 1.), (initial, x - 1.), (delta, y - x)]);
                    for (t, z) in [x, y].into_iter().enumerate() {
                        for (q, &(buy, sell)) in quotes[t].iter().zip(&positions[t]) {
                            if z > q.strike {
                                lhs.add(buy, z - q.strike);
                                lhs.add(sell, q.strike - z);
                            }
                        }
                    }
                    constraints.push(lp.add_constraint(
                        lhs,
                        ComparisonOp::Ge,
                        sign * table[i][j] / scale,
                    ));
                }
            }
            let mut opts = SolveOptions::default();
            opts.tolerances.feasibility = 1e-10;
            let sol = lp
                .solve_with(opts)
                .map_err(|e| match e {
                    microlp::Error::Unbounded => Infeasible,
                    _ => Numerical,
                })?
                .into_solution()
                .map_err(|_| NotConverged)?;
            if sol.status() != SolutionStatus::Optimal {
                return Err(NotConverged);
            }
            let amount = |v| sign * scale * sol[v];
            let holdings = |t: usize| {
                positions[t]
                    .iter()
                    .map(|&(buy, sell)| (amount(buy) - amount(sell)) / slices[t].forward)
                    .collect()
            };
            let mut opt = CallBandOptimum {
                value: 0.,
                coupling: vec![vec![0.; grid.len()]; grid.len()],
                cash: amount(cash),
                initial_delta: amount(initial),
                delta: deltas.into_iter().map(amount).collect(),
                earlier_calls: holdings(0),
                later_calls: holdings(1),
            };
            for (row, cells) in opt
                .coupling
                .iter_mut()
                .zip(constraints.chunks_exact(grid.len()))
            {
                for (&j, &c) in columns.iter().zip(cells) {
                    let weight = sol.dual(c).ok_or(Numerical)? / units;
                    if !weight.is_finite() || weight < -1e-12 {
                        return Err(Numerical);
                    }
                    row[j] = weight.max(0.);
                }
            }
            opt.check(grid, slices, &levels, &table, sign)?;
            Ok(opt)
        };
        // On a degenerate face, try a different pivot order and finer objective
        // scale. A failed retry cannot certify infeasibility.
        let solve = |sign| match solve_once(sign, false) {
            Err(Numerical) => solve_once(sign, true).map_err(|_| Numerical),
            other => other,
        };
        let lower = solve(-1.)?;
        let upper = solve(1.)?;
        if lower.value - upper.value > 1e-9 * lower.value.abs().max(upper.value.abs()) {
            return Err(Numerical);
        }
        finish(CallBandBounds { lower, upper })
    }
}

impl CallBandOptimum {
    fn check(
        &mut self,
        grid: &[f64],
        slices: [&CallQuoteSlice; 2],
        levels: &[Vec<f64>; 2],
        table: &[Vec<f64>],
        sign: f64,
    ) -> Result<(), TransportError> {
        // A zero ask rules out all mass strictly above its strike.
        let caps = slices.map(|s| {
            s.quotes
                .iter()
                .find(|q| q.ask == 0.)
                .map_or(f64::INFINITY, |q| q.strike)
        });
        let mut marginals = [vec![0.; grid.len()], vec![0.; grid.len()]];
        let mut terms = Vec::new();
        let mut abs_payoff = 0.;
        for (i, row) in self.coupling.iter_mut().enumerate() {
            for (j, w) in row.iter_mut().enumerate() {
                if *w <= 16. * f64::EPSILON && (levels[0][i] > caps[0] || levels[1][j] > caps[1]) {
                    *w = 0.;
                }
            }
            let mass = row.iter().sum::<f64>();
            let moment = row
                .iter()
                .zip(grid)
                .map(|(w, y)| w * (y - grid[i]))
                .sum::<f64>();
            if moment.abs() > 1e-9 * mass * grid[i].max(1.) {
                // Degenerate LP faces can leave a few ulps on an empty row.
                // Remove only an unbalanced row, then recheck prices and laws.
                if mass > 16. * f64::EPSILON {
                    return Err(Numerical);
                }
                row.fill(0.);
                continue;
            }
            marginals[0][i] = mass;
            for (j, &w) in row.iter().enumerate() {
                marginals[1][j] += w;
                if w != 0. && table[i][j] != 0. {
                    terms.push((Coeff::from_f64(w), [table[i][j]]));
                }
                abs_payoff += w * table[i][j].abs();
            }
        }
        let expected = sum_products(&terms);
        // A law attaining zero for a nonpositive signed claim certifies the
        // exact zero hedge even when the simplex basis leaves noisy holdings.
        if expected == 0. && table.iter().flatten().all(|&v| sign * v <= 0.) {
            self.cash = 0.;
            self.initial_delta = 0.;
            self.delta.fill(0.);
            self.earlier_calls.fill(0.);
            self.later_calls.fill(0.);
        }
        let mut static_pay = [vec![0.; grid.len()], vec![0.; grid.len()]];
        let mut gross_pay = static_pay.clone();
        terms.clear();
        terms.push((Coeff::from_f64(self.cash), [1.]));
        let mut gross = self.cash.abs();
        for (t, holdings) in [&self.earlier_calls, &self.later_calls]
            .into_iter()
            .enumerate()
        {
            let mass = &marginals[t];
            let mean = mass.iter().zip(grid).map(|(p, x)| p * x).sum::<f64>();
            if (mass.iter().sum::<f64>() - 1.).abs() > 1e-10 || (mean - 1.).abs() > 1e-10 {
                return Err(Numerical);
            }
            for (q, &h) in slices[t].quotes.iter().zip(holdings) {
                let premium = if sign * h > 0. { q.ask } else { q.bid };
                terms.push((Coeff::from_f64(h), [premium]));
                gross += (h * premium).abs();
                let mut price = 0.;
                for (i, &spot) in levels[t].iter().enumerate() {
                    let intrinsic = (spot - q.strike).max(0.);
                    static_pay[t][i] += h * intrinsic;
                    gross_pay[t][i] += (h * intrinsic).abs();
                    price += mass[i] * intrinsic;
                }
                if !price.is_finite()
                    || q.bid - price > 1e-9 * q.bid
                    || price - q.ask > 1e-9 * price
                {
                    return Err(Numerical);
                }
            }
        }
        // Check the executable hedge pathwise, including zero-probability cells.
        // A uniform cash correction could swamp the cost of a rare event.
        for (i, &x) in grid.iter().enumerate() {
            for (j, &y) in grid.iter().enumerate() {
                let terms = [
                    self.cash,
                    self.initial_delta * (x - 1.),
                    self.delta[i] * (y - x),
                    static_pay[0][i],
                    static_pay[1][j],
                ];
                let hedge = terms.iter().sum::<f64>();
                let roundoff = terms
                    .iter()
                    .map(|x| x.abs())
                    .fold(gross.max(gross_pay[0][i]).max(gross_pay[1][j]), f64::max)
                    * (64. * f64::EPSILON * grid.len() as f64);
                let tolerance = 1e-10 * table[i][j].abs() + roundoff;
                if !hedge.is_finite()
                    || !roundoff.is_finite()
                    || sign * (table[i][j] - hedge) > tolerance
                {
                    return Err(Numerical);
                }
            }
        }
        self.value = sum_products(&terms);
        if !self.cash.is_finite()
            || !self.value.is_finite()
            || !abs_payoff.is_finite()
            || !gross.is_finite()
            || (self.value - expected).abs() > 1e-8 * abs_payoff
        {
            return Err(Numerical);
        }
        Ok(())
    }
}
