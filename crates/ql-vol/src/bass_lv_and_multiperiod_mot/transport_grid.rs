//! Consecutive discrete martingale marginals shared by both transport solvers.

use ql_ad::{MartingaleContact, ScaledJetCoeff, sum_products};

pub(crate) const MAX_PATHS: usize = 200_000;

pub(crate) enum GridError {
    TooLarge,
    Mean,
    Order,
    Numerical,
}

pub(crate) struct MartingaleStep {
    pub edges: Vec<Vec<usize>>,
    pub endpoints: Vec<bool>,
    pub min_gap: f64,
    pub scale: f64,
    pub mean_error: f64,
}

/// Both laws have validated, ordered supports. Zero-weight knots must have
/// no effect on the unit of account, contacts or possible transitions.
pub(crate) fn martingale_step(
    (x, p): (&[f64], &[f64]),
    (y, q): (&[f64], &[f64]),
    mass_error: f64,
    mean_tol: f64,
) -> Result<MartingaleStep, GridError> {
    let active = |w: &[f64]| (0..w.len()).filter(|&i| w[i] > 0.).collect::<Vec<_>>();
    let a = active(p);
    let b = active(q);
    let first = b[0];
    let last = b[b.len() - 1];
    let x_min = x[a[0]];
    let x_max = x[a[a.len() - 1]];
    let lo = x_min.min(y[first]);
    let hi = x_max.max(y[last]);
    let scale = if lo == hi { 1. } else { hi - lo };
    if !scale.is_finite() {
        return Err(GridError::Numerical);
    }
    if a.len().max(b.len()) > MAX_PATHS {
        return Err(GridError::TooLarge);
    }
    let mut edges = vec![vec![]; x.len()];
    let mut endpoints = vec![false; y.len()];
    if a.len() == b.len()
        && a.iter()
            .zip(&b)
            .all(|(&i, &j)| x[i] == y[j] && p[i] == q[j])
    {
        for (&i, &j) in a.iter().zip(&b) {
            edges[i].push(j);
            endpoints[j] = true;
        }
        return Ok(MartingaleStep {
            edges,
            endpoints,
            min_gap: 0.,
            scale,
            mean_error: 0.,
        });
    }
    let c = ScaledJetCoeff::from_f64(1.) / scale;
    let mut terms = Vec::with_capacity(2 * (a.len() + b.len()));
    for (z, w, act, sign) in [(x, p, &a, c), (y, q, &b, -c)] {
        for &i in act {
            terms.extend([(sign, [w[i], z[i]]), (-sign, [w[i], lo])]);
        }
    }
    let drift = sum_products(&terms);
    if drift.abs() > mean_tol {
        return Err(GridError::Mean);
    }
    if x_min < y[first] - 1e-11 * scale || x_max > y[last] + 1e-11 * scale {
        return Err(GridError::Order);
    }
    // C_y - C_x is concave between target knots. Scan its slope from
    // right to left, resolving possible contacts with expanded products.
    let neg_tol = (1e-10_f64).max(2. * (drift.max(0.) + mass_error));
    let mut cuts = Vec::new();
    let mut source = a.iter().rev().copied().peekable();
    let mut previous = hi;
    let (mut px, mut qy, mut gap, mut min_gap) = (0., 0., 0., 0.0_f64);
    for &j in b.iter().rev() {
        let k = y[j];
        while let Some(&i) = source.peek().filter(|&&i| x[i] > k) {
            gap += (qy - px) * ((previous - x[i]) / scale);
            previous = x[i];
            px += p[i];
            source.next();
        }
        gap += (qy - px) * ((previous - k) / scale);
        previous = k;
        let at = source.peek().filter(|&&i| x[i] == k).map_or(0., |&i| p[i]);
        let endpoint = j == first || j == last;
        if !endpoint && gap <= 1e-12 {
            gap = MartingaleContact::at_strike((x, p), (y, q), j, scale)
                .map_err(|_| GridError::Numerical)?
                .price();
        }
        if gap < -neg_tol {
            return Err(GridError::Order);
        }
        min_gap = min_gap.min(gap);
        // A genuine contact is a minimum on both sides. A mass deficit
        // at the strike forces outward moves even for a very small gap.
        let tol = |v: f64| 1e-14 * v.min(1. - v).max(0.);
        if endpoint
            || (gap <= 1e-14
                && q[j] >= at
                && qy <= px + tol(px)
                && qy + q[j] >= px + at - tol(px + at))
        {
            cuts.push(j);
        }
        qy += q[j];
    }
    cuts.reverse();
    let mut reached = vec![false; y.len()];
    let mut remaining = MAX_PATHS;
    for &i in &a {
        let xi = x[i].clamp(y[first], y[last]);
        let left = cuts[cuts.partition_point(|&j| y[j] <= xi) - 1];
        let right = cuts[cuts.partition_point(|&j| y[j] < xi)];
        if left == right && q[left] + 1e-9 < p[i] {
            return Err(GridError::Order);
        }
        let start = b.partition_point(|&j| j < left);
        let end = b.partition_point(|&j| j <= right);
        remaining = remaining
            .checked_sub(end - start)
            .ok_or(GridError::TooLarge)?;
        edges[i].extend_from_slice(&b[start..end]);
        for &j in &edges[i] {
            reached[j] = true;
        }
        endpoints[left] = true;
        endpoints[right] = true;
    }
    if b.iter().any(|&j| !reached[j]) {
        return Err(GridError::Order);
    }
    Ok(MartingaleStep {
        edges,
        endpoints,
        min_gap: min_gap * scale,
        scale,
        mean_error: drift.abs(),
    })
}

/// Budget for each dense f64 matrix used by the gauge or Newton solve.
pub(crate) fn dense_matrix_fits(n: usize) -> bool {
    n.checked_mul(n)
        .is_some_and(|len| len <= (256 << 20) / size_of::<f64>())
}

/// A common cash leg does not change any optimizing probability. Keep
/// it out of the LP cost and entropy tilt, and restore it in the hedge.
pub(crate) struct PayoffRange {
    lo: f64,
    hi: f64,
}

impl PayoffRange {
    pub fn new() -> Self {
        Self {
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
        }
    }
    pub fn add(&mut self, value: f64) {
        self.lo = self.lo.min(value);
        self.hi = self.hi.max(value);
    }
    pub fn cash(&self) -> f64 {
        0_f64.clamp(self.lo, self.hi)
    }
    pub fn spread(&self) -> f64 {
        (self.hi - self.cash()).max(self.cash() - self.lo)
    }
    pub fn lp_scale(&self) -> f64 {
        let spread = self.spread();
        if spread == 0. { 1. } else { spread }
    }
    pub fn tolerance(&self, relative: f64) -> f64 {
        relative * self.lp_scale() + (16. * f64::EPSILON) * self.cash().abs()
    }
}
