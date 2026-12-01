use super::{ChoiConfig, ChoiError, MAX_CHOI_DIM};
use nalgebra::{DMatrix, DVector, SVD, SymmetricEigen};
use std::collections::BTreeMap;

pub(super) struct Factors {
    pub(super) first: Vec<f64>,
    /// All residual columns, including axes with order one (for the log drift).
    pub(super) residual: Vec<Vec<f64>>,
    pub(super) rules: Vec<Vec<(f64, f64)>>,
}

const MAX_ORDER: usize = 256;

fn unit(mut v: DVector<f64>) -> Result<DVector<f64>, ChoiError> {
    let scale = v.amax();
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(ChoiError::Factorization);
    }
    v /= scale;
    Ok(&v / v.norm())
}

// Golub-Welsch nodes for the standard normal measure. The Christoffel
// weights avoid losing small tail components of normalized eigenvectors.
fn normal_rule(n: usize) -> Result<Vec<(f64, f64)>, ChoiError> {
    if n == 1 {
        return Ok(vec![(0.0, 1.0)]);
    }
    if n > MAX_ORDER {
        return Err(ChoiError::WorkLimit);
    }
    let mut jacobi = DMatrix::zeros(n, n);
    for k in 1..n {
        jacobi[(k, k - 1)] = (k as f64).sqrt();
        jacobi[(k - 1, k)] = jacobi[(k, k - 1)];
    }
    let mut xs = SymmetricEigen::try_new(jacobi, f64::EPSILON, 100 * n)
        .ok_or(ChoiError::NumericalFailure)?
        .eigenvalues;
    xs.as_mut_slice().sort_by(f64::total_cmp);
    let mut rule = vec![(0.0, 0.0); n];
    for i in 0..n.div_ceil(2) {
        let j = n - 1 - i;
        let x = (xs[j] - xs[i]) * 0.5;
        let (mut prev, mut curr, mut sum) = (0.0, 1.0, 1.0);
        for k in 1..n {
            let next = (x * curr - ((k - 1) as f64).sqrt() * prev) / (k as f64).sqrt();
            prev = curr;
            curr = next;
            sum += curr * curr;
        }
        if !sum.is_finite() {
            return Err(ChoiError::NumericalFailure);
        }
        rule[i] = (-x, sum.recip());
        rule[j] = (x, sum.recip());
    }
    let mass: f64 = rule.iter().map(|&(_, w)| w).sum();
    for (_, w) in &mut rule {
        *w /= mass;
    }
    Ok(rule)
}

// Choi's singular-value order allocation with the same geometric lambda
// reduction as QuantLib. Compare before integer conversion or multiplication.
fn orders(s: &[f64], gain: f64, cfg: ChoiConfig) -> Result<Vec<usize>, ChoiError> {
    let mut lambda = cfg.lambda;
    let mut result = vec![1; s.len()];
    while lambda / cfg.lambda > 1e-10 {
        let mut count = 1usize;
        let mut fits = true;
        for (&sv, order) in s.iter().zip(&mut result) {
            let m = (1.0 + lambda * (sv / gain)).round();
            let budget = cfg.max_nodes / count;
            if !m.is_finite() || m > budget as f64 || m as usize > budget {
                fits = false;
                break;
            }
            *order = m as usize;
            count *= *order;
        }
        if fits {
            return Ok(result);
        }
        let next = 0.9 * lambda;
        if next == lambda {
            break;
        }
        lambda = next;
    }
    Err(ChoiError::WorkLimit)
}

pub(super) fn factors(
    exposures: &[f64],
    covariance: &[Vec<f64>],
    cfg: ChoiConfig,
) -> Result<Factors, ChoiError> {
    let n = exposures.len();
    if n < 2 || covariance.len() != n || covariance.iter().any(|r| r.len() != n) {
        return Err(ChoiError::InvalidInput("covariance dimensions"));
    }
    if n > MAX_CHOI_DIM {
        return Err(ChoiError::WorkLimit);
    }
    if exposures.iter().any(|x| !x.is_finite() || *x == 0.0) {
        return Err(ChoiError::InvalidInput("nonzero active exposures required"));
    }
    let sd = DVector::from_iterator(n, (0..n).map(|i| covariance[i][i].sqrt()));
    if sd.iter().any(|&x| !x.is_finite() || x <= 0.0) {
        return Err(ChoiError::InvalidInput("positive active variance required"));
    }
    // Power-of-two congruence scales preserve the exact covariance entries;
    // dividing by rounded standard deviations can collapse a one-ulp increment.
    let row_scale = sd.map(|x| f64::from_bits(x.to_bits() & 0x7ff0_0000_0000_0000));
    let mut lower = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let a = covariance[i][j];
            if a != covariance[j][i] || !a.is_finite() {
                return Err(ChoiError::InvalidInput(
                    "nonfinite or asymmetric covariance",
                ));
            }
            lower[(i, j)] = a / (row_scale[i] * row_scale[j]);
        }
    }
    // Square-root-free Schur updates preserve near-zero pivots in either
    // asset order. Compute each 2x2 determinant using a compensated product.
    for k in 0..n {
        let p = lower[(k, k)];
        if !(p.is_finite() && p > 0.0) {
            return Err(ChoiError::Factorization);
        }
        let pp = f64::from_bits(p.to_bits() & 0x7ff0_0000_0000_0000).max(f64::MIN_POSITIVE);
        let pn = p / pp;
        for j in k + 1..n {
            let y = lower[(j, k)] / pp;
            for i in j..n {
                let x = lower[(i, k)];
                let xy = x * y;
                lower[(i, j)] = (lower[(i, j)].mul_add(pn, -xy) + (-x).mul_add(y, xy)) / pn;
            }
        }
        lower[(k, k)] = p.sqrt();
        for i in k + 1..n {
            lower[(i, k)] /= lower[(k, k)];
        }
    }
    let scale = row_scale.amax();
    let vol = sd / scale;
    let row_scale = row_scale / scale;
    let c = DMatrix::from_fn(n, n, |i, j| row_scale[i] * lower[(i, j)]);
    let g = unit(DVector::from_column_slice(exposures))?;
    let mut q = unit(c.tr_mul(&g))?;
    let mut v1 = &c * &q;
    let mut changed = false;
    let eps = 100.0 * f64::EPSILON.sqrt();
    for i in 0..n {
        if exposures[i].signum() * v1[i] < eps * vol[i] {
            v1[i] = exposures[i].signum() * eps * vol[i];
            changed = true;
        }
    }
    if changed {
        // Normalize the repaired column in the covariance metric.
        let direction = lower
            .solve_lower_triangular(&v1.component_div(&row_scale))
            .ok_or(ChoiError::Factorization)?;
        let norm = direction.iter().fold(0.0f64, |a, b| a.hypot(*b));
        if !norm.is_finite() || norm <= 0.0 {
            return Err(ChoiError::Factorization);
        }
        q = direction / norm;
        v1 /= norm;
    }
    let gain = v1.dot(&g).abs();
    if !(gain.is_finite() && gain > 0.0) {
        return Err(ChoiError::Factorization);
    }

    // Only columns 1..N of the Householder matrix are needed. Adding
    // sign(q[0])*e0 is stable even when q is nearly parallel to e0.
    q[0] += 1.0_f64.copysign(q[0]);
    let h = unit(q)?;
    let ch = &c * &h;
    let remainder = DMatrix::from_fn(n, n - 1, |i, j| c[(i, j + 1)] - 2.0 * ch[i] * h[j + 1]);
    let svd = SVD::try_new(remainder, true, false, f64::EPSILON, 100 * n)
        .ok_or(ChoiError::Factorization)?;
    let s = svd.singular_values;
    let u = svd.u.ok_or(ChoiError::Factorization)?;
    let ord = orders(s.as_slice(), gain, cfg)?;
    let mut cache = BTreeMap::new();
    let mut rules = Vec::with_capacity(n - 1);
    for order in ord {
        if let std::collections::btree_map::Entry::Vacant(entry) = cache.entry(order) {
            entry.insert(normal_rule(order)?);
        }
        rules.push(cache[&order].clone());
    }
    let residual = (0..n)
        .map(|i| (0..n - 1).map(|j| (u[(i, j)] * s[j]) * scale).collect())
        .collect();
    Ok(Factors {
        first: v1.iter().map(|v| v * scale).collect(),
        residual,
        rules,
    })
}
