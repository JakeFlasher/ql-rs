//! Exponentials whose shifted sparsity pattern is nilpotent.

use nalgebra::DMatrix;
use ql_ad::{Real, ScaledJetCoeff as Coeff, frexp_bits};

fn path_depth<T: Real>(a: &DMatrix<T>) -> Option<usize> {
    let n = a.nrows();
    let edge = |i: usize, j: usize| i != j && a[(i, j)].val() != 0.;
    let mut incoming: Vec<_> = (0..n)
        .map(|j| (0..n).filter(|&i| edge(i, j)).count())
        .collect();
    let mut queue: Vec<_> = (0..n).filter(|&j| incoming[j] == 0).collect();
    let (mut start, mut depth) = (0, 0);
    while start < queue.len() {
        let end = queue.len();
        for pos in start..end {
            for (j, degree) in incoming.iter_mut().enumerate() {
                if edge(queue[pos], j) {
                    *degree -= 1;
                    if *degree == 0 {
                        queue.push(j);
                    }
                }
            }
        }
        depth += 1;
        start = end;
    }
    (queue.len() == n && depth > 1).then_some(depth)
}

// Carry one binary exponent per partial path. A later edge may restore
// a product outside the normal range. Return the final step in its own units.
fn dot<T: Real>(terms: &mut [(Coeff, [T; 2])], last: bool) -> (T, i64) {
    if terms.is_empty() {
        return (T::zero(), 0);
    }
    let mut total = Coeff::ZERO;
    let mut peak = None;
    let mut exact = T::derivative_order() > 0;
    for &(weight, [u, v]) in terms.iter() {
        let x = weight * u.val() * v.val();
        if x.is_zero() {
            continue;
        }
        peak = Some(peak.unwrap_or(x.exp2).max(x.exp2));
        if !exact {
            exact = !total.is_zero() && x.hi.is_sign_negative() != total.hi.is_sign_negative();
            total = total + x;
        }
    }
    // Reserve the full product contraction for cancellation and live jets.
    if !exact {
        let shift = if last { 0 } else { total.exp2 };
        return (T::from_f64(total.scale_exp2(-shift).to_f64()), shift);
    }
    let peak = peak.unwrap_or_default();
    let shift = if last {
        0
    } else {
        peak - peak.clamp(-960, 960)
    };
    if shift != 0 {
        for (w, _) in terms.iter_mut() {
            *w = w.scale_exp2(-shift);
        }
    }
    (T::sum_products(terms), shift)
}

// A = zI + N with acyclic N has a finite exponential series. An order-r
// term inserts at most r directions and visits at most r+1 segments of
// length < depth. With no new edges only diagonal insertions can extend it.
// Rubensson, arXiv:2306.15814, Thm. 2.1. Store only the first block row,
// indexed by the subset of directions in each block.
pub(super) fn series<T: Real + 'static>(
    a: &DMatrix<T>,
    powers: &[i32],
    directions: &[&DMatrix<T>],
) -> Option<DMatrix<(T, i64)>> {
    let n = a.nrows();
    let scalar = a[(0, 0)].val();
    if n < 2
        || (1..n).any(|i| a[(i, i)].val() != scalar)
        || !a
            .iter()
            .any(|x| x.val() != 0. && frexp_bits(x.val()).1.abs() > 128)
    {
        return None;
    }
    // Stay on the common Padé path when balancing keeps products
    // and decay within half the normal exponent range.
    let bound = (480. - scalar.abs() * std::f64::consts::LOG2_E).max(0.) as usize / n;
    let safe = |m: &DMatrix<T>| {
        m.column_iter().enumerate().all(|(j, col)| {
            col.iter().enumerate().all(|(i, x)| {
                x.val() == 0.
                    || ((frexp_bits(x.val()).1 + powers[j] - powers[i]).unsigned_abs() as usize)
                        < bound
            })
        })
    };
    if safe(a) && directions.iter().all(|d| safe(d)) {
        return None;
    }
    let depth = path_depth(a)?;
    let active = |v: T| v.val() != 0. || v.has_nonzero_derivative_lanes();
    let mut bridges = false;
    let rows: Vec<_> = (0..n)
        .map(|i| {
            let mut row = Vec::new();
            for (r, m) in std::iter::once(a)
                .chain(directions.iter().copied())
                .enumerate()
            {
                let bit = if r == 0 { 0 } else { 1 << (r - 1) };
                for j in 0..n {
                    let v = if i == j && bit == 0 {
                        m[(i, j)] - scalar
                    } else {
                        m[(i, j)]
                    };
                    if active(v) {
                        bridges |= i != j && a[(i, j)].val() == 0.;
                        row.push((bit, j, v));
                    }
                }
            }
            row
        })
        .collect();
    let order = T::derivative_order() + directions.len();
    let end = if bridges {
        (order + 1) * depth
    } else {
        depth + order
    };
    let cols = n << directions.len();
    let exp = crate::scaled_math::scaled_exp(Coeff::from_f64(scalar));
    let unit = Coeff::from_f64(1.);
    let mut terms = Vec::with_capacity(n + 1);
    let mut y = DMatrix::from_fn(n, cols, |i, j| (T::from_f64(f64::from(i == j)), 0i64));
    let mut x = y.clone();
    for k in (1..end).rev() {
        // Horner recurrence I + NY/k, including the scalar exponential
        // in the last contraction before rounding.
        let one = if k == 1 { exp } else { unit };
        let weight = one / (k as f64);
        for col in 0..cols {
            let mask = col / n;
            for (i, row) in rows.iter().enumerate() {
                terms.clear();
                if i == col {
                    terms.push((one, [T::one(), T::one()]));
                }
                for &(bit, p, v) in row {
                    if bit & mask != bit {
                        continue;
                    }
                    let (u, e) = y[(p, col - bit * n)];
                    if active(u) {
                        terms.push((weight.scale_exp2(e), [v, u]));
                    }
                }
                x[(i, col)] = dot(&mut terms, k == 1);
            }
        }
        std::mem::swap(&mut y, &mut x);
    }
    Some(y)
}
