use self::{MotSuperReplicationIftReport as Report, MotSuperReplicationIftSpec as Spec};
use crate::{
    Real, TapeScope, TransportError, TransportOptimum, try_entropy_martingale, try_transport_bounds,
};
use TransportError::*;
use nalgebra::DMatrix;

#[derive(Clone, Debug, PartialEq)]
pub struct MotSuperReplicationIftSpec<T: Real = f64> {
    pub support_grid: Vec<T>,
    pub marginal_t1_probs: Vec<T>,
    pub marginal_t2_probs: Vec<T>,
    pub forward_start_strike: T,
    pub entropic_regularization_eps: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MotSuperReplicationIftReport<T: Real = f64> {
    pub super_replication_upper_bound: T,
    pub sub_replication_lower_bound: T,
    pub entropic_mot_price: T,
    pub dual_static_potentials_u: Vec<T>,
    pub dual_static_potentials_v: Vec<T>,
    pub martingale_delta_hedge_h: Vec<T>,
    pub martingale_constraint_max_error: T,
    pub model_free_bound_width: T,
}

/// Signed forward-start gap `end/start − strike` for a positive start.
/// Form the displacement before division near the strike or when the
/// ratio alone overflows. The net gap can still be representable.
#[inline]
pub fn forward_start_gap<T: Real>(start: T, end: T, strike: T) -> T {
    let ratio = end.val() / start.val();
    if ratio.is_infinite() || (ratio - strike.val()).abs() < 0.5 * ratio.abs() {
        if end.val().abs() < f64::MIN_POSITIVE / f64::EPSILON {
            // The displacement itself can be subnormal in these units.
            let unit = 2_f64.powi(512);
            let start = start * unit;
            return (-strike).mul_add(start, end * unit) / start;
        }
        (-strike).mul_add(start, end) / start
    } else {
        end / start - strike
    }
}

// The positive cells of an optimal plan are hedge equalities. On a
// fixed optimal face, differentiating these equalities recovers the
// value jet from the dual cost. Keep the primal solver's choice of gauge.
fn lift_hedge<T: Real>(
    opt: &TransportOptimum,
    grid: &[T],
    payoff: &[Vec<T>],
) -> Result<Vec<T>, TransportError> {
    let n = grid.len();
    let mut hedge: Vec<T> = opt
        .source_potentials
        .iter()
        .chain(&opt.target_potentials)
        .chain(&opt.delta)
        .map(|&v| T::from_f64(v))
        .collect();
    if !grid
        .iter()
        .chain(payoff.iter().flatten())
        .any(|x| x.has_nonzero_derivative_lanes())
    {
        return Ok(hedge);
    }
    let edges: Vec<_> = opt
        .coupling
        .iter()
        .enumerate()
        .flat_map(|(i, row)| {
            row.iter()
                .enumerate()
                .filter(|(_, w)| **w > 0.)
                .map(move |(j, _)| (i, j))
        })
        .collect();
    // Scale each delta column in units of its largest active move.
    // Changing the spot denomination must not change the numerical rank.
    let mut units = vec![0_f64; n];
    for &(i, j) in &edges {
        units[i] = units[i].max((grid[j].val() - grid[i].val()).abs());
    }
    let mut a = DMatrix::zeros(edges.len(), 3 * n);
    for (r, &(i, j)) in edges.iter().enumerate() {
        a[(r, i)] = 1.;
        a[(r, n + j)] = 1.;
        if units[i] > 0. {
            a[(r, 2 * n + i)] = (grid[j].val() - grid[i].val()) / units[i];
        }
    }
    let mut pinv = a
        .svd(true, true)
        .pseudo_inverse(1e-12)
        .map_err(|_| Numerical)?;
    for (i, &unit) in units.iter().enumerate() {
        if unit > 0. {
            pinv.row_mut(2 * n + i).unscale_mut(unit);
        }
    }
    for _ in 0..T::derivative_order() {
        let residual: Vec<_> = edges
            .iter()
            .map(|&(i, j)| {
                let r =
                    payoff[i][j] - hedge[i] - hedge[n + j] - hedge[2 * n + i] * (grid[j] - grid[i]);
                r - r.val()
            })
            .collect();
        for (k, v) in hedge.iter_mut().enumerate() {
            for (r, &delta) in residual.iter().enumerate() {
                *v += delta * pinv[(k, r)];
            }
        }
    }
    if hedge.iter().any(|v| !v.all_lanes_finite()) {
        return Err(Numerical);
    }
    Ok(hedge)
}

/// Sharp discrete bounds and the maximum-entropy reference price for the
/// undiscounted payoff (Y/X − strike)⁺ on one positive support grid.
/// Marginals must be probability laws in convex order. The positive entropy
/// weight rescales a pure entropy objective and cannot affect the bounds.
/// AD is local to unchanged positive cells of each optimal plan, unchanged
/// payoff branches and perturbations preserving martingale feasibility.
pub fn try_solve_mot_super_replication_bounds_and_ift<T: Real>(
    s: &Spec<T>,
) -> Result<Report<T>, TransportError> {
    TapeScope::rollback_on_err(|| {
        let (x, p, q) = (&s.support_grid, &s.marginal_t1_probs, &s.marginal_t2_probs);
        let n = x.len();
        if x.iter().any(|v| v.val() <= 0.)
            || !s.forward_start_strike.all_lanes_finite()
            || s.forward_start_strike.val() < 0.
            || !s.entropic_regularization_eps.all_lanes_finite()
            || s.entropic_regularization_eps.val() <= 0.
        {
            return Err(InvalidInput(
                "expected positive support and epsilon and nonnegative strike",
            ));
        }
        let reference = try_entropy_martingale(p, q, x, x, 100)?;
        let costs: Vec<Vec<_>> = x
            .iter()
            .map(|&a| {
                x.iter()
                    .map(|&b| forward_start_gap(a, b, s.forward_start_strike).max_val(T::zero()))
                    .collect()
            })
            .collect();
        let values = |v: &[T]| v.iter().map(|a| a.val()).collect::<Vec<_>>();
        let grid = values(x);
        let table: Vec<_> = costs.iter().map(|row| values(row)).collect();
        let b = try_transport_bounds(&values(p), &values(q), &table, Some((&grid, &grid)))?;
        let mut price = T::zero();
        for (c, w) in costs
            .iter()
            .flatten()
            .zip(reference.coupling.iter().flatten())
        {
            price += *c * *w;
        }
        let bound = |opt: &TransportOptimum| {
            let hedge = lift_hedge(opt, x, &costs)?;
            let value = p
                .iter()
                .chain(q)
                .zip(&hedge)
                .fold(T::zero(), |a, (&w, &h)| a + w * h);
            Ok::<_, TransportError>((T::from_f64(opt.value) + (value - value.val()), hedge))
        };
        let (upper, hedge) = bound(&b.upper)?;
        let (lower, _) = bound(&b.lower)?;
        let tol = 1e-12 + 1e-9 * price.val().abs();
        if ![upper, price, lower].iter().all(|v| v.all_lanes_finite())
            || price.val() < lower.val() - tol
            || price.val() > upper.val() + tol
        {
            return Err(Numerical);
        }
        let err = b
            .lower
            .coupling
            .iter()
            .chain(&b.upper.coupling)
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .zip(&grid)
                    .map(|(w, y)| w * (y - grid[i % n]))
                    .sum::<f64>()
                    .abs()
            })
            .fold(reference.martingale_error, f64::max);
        Ok(Report {
            super_replication_upper_bound: upper,
            sub_replication_lower_bound: lower,
            entropic_mot_price: price,
            dual_static_potentials_u: hedge[..n].to_vec(),
            dual_static_potentials_v: hedge[n..2 * n].to_vec(),
            martingale_delta_hedge_h: hedge[2 * n..].to_vec(),
            martingale_constraint_max_error: T::from_f64(err),
            model_free_bound_width: (upper - lower).max_val(T::zero()),
        })
    })
}

/// Compatibility wrapper. Use the checked entry point to distinguish invalid
/// marginals or solver failure from a zero payoff.
pub fn solve_mot_super_replication_bounds_and_ift<T: Real>(s: &Spec<T>) -> Report<T> {
    try_solve_mot_super_replication_bounds_and_ift(s).unwrap_or_else(|_| {
        let n = s
            .support_grid
            .len()
            .min(s.marginal_t1_probs.len())
            .min(s.marginal_t2_probs.len());
        Report {
            super_replication_upper_bound: T::zero(),
            sub_replication_lower_bound: T::zero(),
            entropic_mot_price: T::zero(),
            dual_static_potentials_u: vec![T::zero(); n],
            dual_static_potentials_v: vec![T::zero(); n],
            martingale_delta_hedge_h: vec![T::zero(); n],
            martingale_constraint_max_error: T::zero(),
            model_free_bound_width: T::zero(),
        }
    })
}
