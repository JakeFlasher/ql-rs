use crate::{
    ScaledJetCoeff as Wide,
    dual::{frexp_bits, lane_in_division_box},
    scalar::{WideVal, two_prod, two_sum},
};
use nalgebra::{DMatrix, DVector, LU};

type FullLu = nalgebra::FullPivLU<f64, nalgebra::Dyn, nalgebra::Dyn>;

/// The Jacobian of an implicit system and its cached direct factorizations.
/// Treat `j_theta` and both factors as one snapshot. Rebuild it with
/// [`Self::new`] after changing the equations. A residual check can detect
/// inconsistent factors, but cannot certify rank after an arbitrary edit.
/// Singular equations use the minimum-norm solution in the original
/// residual units. A non-finite equation or seed yields NaN sensitivities.
#[derive(Debug, Clone)]
pub struct IftSystemSensitivity {
    pub j_theta: DMatrix<f64>,
    pub j_q: DMatrix<f64>,
    pub lu: LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
    pub lu_t: LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
}

impl PartialEq for IftSystemSensitivity {
    fn eq(&self, other: &Self) -> bool {
        // LU factors are deterministic caches derived from these Jacobians;
        // compare the source matrices rather than exposing nalgebra's
        // factorization internals to value equality.
        self.j_theta == other.j_theta && self.j_q == other.j_q
    }
}

// LAPACK's componentwise backward error, with a compensated residual.
// Accumulate the low parts of both the multiply and the add. Otherwise
// cancellation can make the residual vanish before the correction solve.
fn backward_error(
    a: &DMatrix<f64>,
    transpose: bool,
    x: &[f64],
    b: &[f64],
    mut save: impl FnMut(usize, f64),
) -> Option<f64> {
    let mut worst = 0.0_f64;
    for (i, &bi) in b.iter().enumerate() {
        let (mut sum, mut extra) = (bi, 0.0);
        let mut scale = bi.abs();
        for (j, &xj) in x.iter().enumerate() {
            let aij = if transpose { a[(j, i)] } else { a[(i, j)] };
            let (p, pe) = two_prod(-aij, xj);
            let (s, se) = two_sum(sum, p);
            sum = s;
            extra += pe + se;
            scale += p.abs();
        }
        let r = sum + extra;
        if !r.is_finite() || !scale.is_finite() {
            return None;
        }
        save(i, r);
        if scale > 0.0 {
            worst = worst.max(r.abs() / scale);
        }
    }
    Some(worst)
}

// A reciprocal pivot can overflow, or turn a dependent row into a
// last-bit pivot. Apply the same screen after equilibrating the system.
fn reliable_pivots(a: &DMatrix<f64>) -> bool {
    let (mut low, mut high) = (f64::MAX, 0_f64);
    for i in 0..a.nrows() {
        let d = a[(i, i)].abs();
        if !d.is_finite() {
            return false;
        }
        low = low.min(d);
        high = high.max(d);
    }
    low > (8. * f64::EPSILON * a.nrows() as f64) * high
        && low >= f64::MIN_POSITIVE.sqrt()
        && high <= f64::MAX.sqrt()
}

// Switch arithmetic after losing about a quarter of the significand.
const CANCELLATION_RATIO: f64 = 1. / 8192.;

enum SystemProduct<'a> {
    Matrix,
    Tangent(&'a [f64]),
    Adjoint(&'a [f64]),
}

// Match each pillar to a distinct equation. The Hungarian dual for the
// binary exponents gives r[i]+c[j] >= exponent(A[i,j]), with equality on
// every matched edge. This keeps those entries of H in [1/2,1) by
// magnitude, even if several equations have the same largest pillar.
// See Schenk, Bollhöfer & Römer §6.1 and SPRAL's unsymmetric scaling.
fn matching_powers(a: &DMatrix<f64>) -> Option<(Vec<i64>, Vec<i64>)> {
    let n = a.nrows();
    let mut rows: Vec<_> = a
        .row_iter()
        .map(|row| i64::from(frexp_bits(row.amax()).1))
        .collect();
    let mut cols = vec![0_i64; n];
    // The extra column starts each alternating path at the new row.
    let mut matched = vec![n; n + 1];
    let mut pred = vec![n; n];
    let mut slack = vec![i64::MAX; n];
    let mut used = vec![false; n + 1];
    for start in 0..n {
        slack.fill(i64::MAX);
        used.fill(false);
        matched[n] = start;
        let mut j = n;
        while matched[j] != n {
            used[j] = true;
            let i = matched[j];
            let mut next = None;
            let mut delta = i64::MAX;
            for k in 0..n {
                if used[k] {
                    continue;
                }
                let x = a[(i, k)];
                if x != 0. {
                    let cost = rows[i] + cols[k] - i64::from(frexp_bits(x).1);
                    if cost < slack[k] {
                        slack[k] = cost;
                        pred[k] = j;
                    }
                }
                if slack[k] != i64::MAX
                    && (slack[k] < delta || (slack[k] == delta && matched[k] == n))
                {
                    delta = slack[k];
                    next = Some(k);
                }
            }
            j = next?;
            rows[start] -= delta;
            for k in 0..n {
                if used[k] {
                    rows[matched[k]] -= delta;
                    cols[k] += delta;
                } else if slack[k] != i64::MAX {
                    slack[k] -= delta;
                }
            }
        }
        while j != n {
            matched[j] = matched[pred[j]];
            j = pred[j];
        }
    }
    Some((rows, cols))
}

fn equilibrate(a: &mut DMatrix<f64>) -> (Vec<Wide>, Vec<Wide>, bool) {
    let n = a.nrows();
    let Some((rows, cols)) = matching_powers(a) else {
        // Structural rank loss. The caller solves in the original metric.
        a.fill(0.);
        return (vec![Wide::ZERO; n], vec![Wide::ZERO; n], false);
    };
    let mut wide = false;
    for (mut column, &c) in a.column_iter_mut().zip(&cols) {
        for (x, &r) in column.iter_mut().zip(&rows) {
            if *x != 0. {
                *x = Wide::from_f64(*x).scale_exp2(-r - c).to_f64();
                wide |= x.abs() < f64::MIN_POSITIVE.sqrt();
            }
        }
    }
    let scales = |powers: Vec<i64>| {
        powers
            .into_iter()
            .map(|n| Wide::from_f64(1.).scale_exp2(n))
            .collect()
    };
    (scales(rows), scales(cols), wide)
}

// When each direction fits in a single exponent range, use the dense
// solver. A compensated correction also retains the low part for later
// contraction with quote derivatives.
fn solve_shifted(
    h: &DMatrix<f64>,
    lu: &FullLu,
    transpose: bool,
    rhs: &DMatrix<Wide>,
) -> Option<DMatrix<Wide>> {
    let n = rhs.nrows();
    let mut b = DMatrix::zeros(n, rhs.ncols());
    let mut shift = Vec::with_capacity(rhs.ncols());
    for (column, mut y) in rhs.column_iter().zip(b.column_iter_mut()) {
        let power = column
            .iter()
            .filter(|x| !x.is_zero())
            .map(|x| x.exp2)
            .max()
            .unwrap_or(0);
        shift.push(power);
        for (&x, t) in column.iter().zip(y.iter_mut()) {
            *t = x.scale_exp2(-power).to_f64();
            if x.lo != 0. || !x.is_zero() && t.abs() < f64::MIN_POSITIVE.sqrt() {
                return None;
            }
        }
    }
    let solve = |v: &mut DMatrix<f64>| {
        if transpose {
            lu.q().permute_rows(v);
            if !lu.lu_internal().tr_solve_upper_triangular_mut(v)
                || !lu.l().tr_solve_lower_triangular_mut(v)
            {
                return None;
            }
            lu.p().inv_permute_rows(v);
        } else if !lu.solve_mut(v) {
            return None;
        }
        Some(())
    };
    let mut x = b.clone();
    solve(&mut x)?;
    let mut r = DMatrix::zeros(n, b.ncols());
    for (j, (v, w)) in x.column_iter().zip(b.column_iter()).enumerate() {
        let residual = backward_error(h, transpose, v.as_slice(), w.as_slice(), |i, y| {
            r[(i, j)] = y
        })?;
        if residual > 8. * n as f64 * f64::EPSILON {
            return None;
        }
    }
    solve(&mut r)?;
    if x.iter().zip(r.iter()).any(|(&y, &z)| {
        !z.is_finite()
            || z.abs() > f64::EPSILON.sqrt() * y.abs()
            || y.abs() < f64::MIN_POSITIVE.sqrt()
    }) {
        return None;
    }
    Some(DMatrix::from_fn(n, b.ncols(), |i, j| {
        Wide::from_dd_exp2(x[(i, j)], r[(i, j)], shift[j])
    }))
}

// A very small coupling may vanish in H or in a product during
// elimination. Replay the pivot order with independent exponents.
fn wide_factors(a: &DMatrix<f64>, rows: &[Wide], cols: &[Wide], lu: &FullLu) -> DMatrix<Wide> {
    let n = a.nrows();
    let mut h = DMatrix::from_fn(n, n, |i, j| Wide::from_f64(a[(i, j)]) / rows[i] / cols[j]);
    lu.p().permute_rows(&mut h);
    lu.q().permute_columns(&mut h);
    for k in 0..n {
        for i in k + 1..n {
            let m = h[(i, k)] / h[(k, k)];
            h[(i, k)] = m;
            if !m.is_zero() {
                for j in k + 1..n {
                    h[(i, j)] = h[(i, j)] - m * h[(k, j)];
                }
            }
        }
    }
    h
}

fn wide_dot(terms: impl Iterator<Item = (Wide, f64)>) -> WideVal {
    let mut sum = WideVal::default();
    for (coefficient, x) in terms {
        sum.add_coeff_mul_f64(coefficient, x);
    }
    sum
}

// Reduce before taking the leading two limbs. Products which nearly
// cancel can reveal a smaller contribution many binades away.
fn scaled_dot(terms: impl Iterator<Item = (Wide, f64)>) -> Wide {
    let sum = wide_dot(terms);
    let (limbs, special) = sum.raw_parts();
    limbs
        .iter()
        .take(2)
        .fold(Wide::from_f64(special), |y, &(v, e)| {
            y + Wide::from_f64(v).scale_exp2(e)
        })
}

impl IftSystemSensitivity {
    pub fn new(j_theta: DMatrix<f64>, j_q: DMatrix<f64>) -> Self {
        assert_eq!(j_theta.nrows(), j_theta.ncols(), "J_theta must be square");
        assert_eq!(j_theta.nrows(), j_q.nrows(), "IFT Jacobian row mismatch");
        let lu = j_theta.clone().lu();
        let lu_t = j_theta.transpose().lu();
        Self {
            j_theta,
            j_q,
            lu,
            lu_t,
        }
    }

    pub fn from_matrices(
        j_theta: &[f64],
        rows: usize,
        cols: usize,
        j_q: &[f64],
        q_cols: usize,
    ) -> Self {
        Self::new(
            DMatrix::from_row_slice(rows, cols, j_theta),
            DMatrix::from_row_slice(rows, q_cols, j_q),
        )
    }

    /// True when both cached LU factorizations pass the direct-solve
    /// pivot screen. This gives no bound on the solution error.
    #[doc(hidden)]
    pub fn has_reliable_pivots(&self) -> bool {
        self.j_theta.shape() == self.lu.lu_internal().shape()
            && self.j_theta.shape() == self.lu_t.lu_internal().shape()
            && reliable_pivots(self.lu.lu_internal())
            && reliable_pivots(self.lu_t.lu_internal())
    }

    fn solve_lu<C: nalgebra::Dim>(
        &self,
        transpose: bool,
        rhs: &nalgebra::OMatrix<f64, nalgebra::Dyn, C>,
    ) -> Option<nalgebra::OMatrix<f64, nalgebra::Dyn, C>>
    where
        nalgebra::DefaultAllocator: nalgebra::allocator::Allocator<nalgebra::Dyn, C>,
    {
        if rhs.is_empty() {
            return Some(rhs.clone());
        }
        // Route both products through the same recovery.
        if !self.has_reliable_pivots() {
            return None;
        }
        let lu = if transpose { &self.lu_t } else { &self.lu };
        let mut solution = lu.solve(rhs)?;
        // Check the public equations even if a caller has changed a
        // coefficient since factorization. Batch all right-hand sides.
        let predicted = if transpose {
            self.j_theta.tr_mul(&solution)
        } else {
            &self.j_theta * &solution
        };
        self.refine(
            transpose,
            lu,
            solution.as_mut_slice(),
            rhs.as_slice(),
            predicted.as_slice(),
        )?;
        Some(solution)
    }

    // If a quote column has an exactly representable solution, form that
    // column before contracting a nearly cancelling direction. A nonzero
    // defect, including one lost by ordinary rounding, rejects this route.
    #[cold]
    fn exact_column(&self, j: usize) -> Option<DVector<f64>> {
        if !self.has_reliable_pivots() {
            return None;
        }
        let q = self.j_q.column(j);
        let mut x = self.lu.solve(&-q)?;
        let mut correction = DVector::zeros(x.len());
        // Near a sparse exact solution, elimination noise can survive
        // ordinary refinement in a zero coordinate. Try the zero, but
        // accept a candidate only after checking every original equation.
        for pass in 0..=2 {
            let mut exact = true;
            for (i, row) in self.j_theta.row_iter().enumerate() {
                let mut defect = WideVal::from_f64(q[i]);
                for (&a, &b) in row.iter().zip(x.iter()) {
                    if a != 0. && b != 0. {
                        defect.add_coeff_mul_f64(Wide::from_f64(a), b);
                    }
                }
                exact &= defect.is_zero();
                correction[i] = -defect.to_f64();
            }
            if exact {
                return Some(x);
            }
            if pass == 2 || !self.lu.solve_mut(&mut correction) {
                break;
            }
            let noise = 8. * f64::EPSILON * x.len() as f64 * correction.amax();
            for (v, &update) in x.iter_mut().zip(correction.iter()) {
                let next = *v + update;
                *v = if update != 0. && next.abs() < noise {
                    0.
                } else {
                    next
                };
            }
        }
        None
    }

    // A single quote direction is a scaled Jacobian column. Only replace
    // a small component if the entire column solves the equations exactly.
    fn refine_column(&self, j: usize, seed: f64, col: &mut [f64]) {
        let peak = col.iter().map(|x| x.abs()).fold(0., f64::max);
        let threshold = 8. * f64::EPSILON * col.len() as f64 * peak;
        if col.iter().any(|&v| v != 0. && v.abs() < threshold)
            && let Some(exact) = self.exact_column(j)
        {
            for (dst, &x) in col.iter_mut().zip(exact.iter()) {
                *dst = x * seed;
            }
        }
    }

    // Combining directions before a coupled solve can erase a small
    // coordinate, even when the quote columns have disjoint support.
    fn mixed_tangent(&self, v: &[f64], x: &[f64]) -> bool {
        let threshold = CANCELLATION_RATIO * x.iter().map(|y| y.abs()).fold(0., f64::max);
        x.iter().any(|y| y.abs() < threshold)
            && v.iter().filter(|&&a| a != 0.).nth(1).is_some()
            && self
                .j_theta
                .row_iter()
                .any(|row| row.iter().filter(|&&a| a != 0.).nth(1).is_some())
    }

    #[cold]
    fn exact_tangent(&self, v: &[f64]) -> Option<DMatrix<f64>> {
        let mut sums = vec![WideVal::default(); self.j_theta.nrows()];
        for (j, &seed) in v.iter().enumerate().filter(|&(_, v)| *v != 0.) {
            let col = self.exact_column(j)?;
            for (dst, &x) in sums.iter_mut().zip(col.iter()) {
                dst.add_coeff_mul_f64(Wide::from_f64(seed), x);
            }
        }
        Some(DMatrix::from_fn(sums.len(), 1, |i, _| sums[i].to_f64()))
    }

    #[cold]
    fn exact_adjoint(&self, j: usize, seed: &[f64]) -> Option<f64> {
        let col = self.exact_column(j)?;
        Some(wide_dot(col.iter().zip(seed).map(|(&x, &v)| (Wide::from_f64(x), v))).to_f64())
    }

    #[cold]
    fn recovered(&self, product: SystemProduct<'_>) -> DMatrix<f64> {
        let n = self.j_theta.nrows();
        let m = self.j_q.ncols();
        let (size, width, seed) = match &product {
            SystemProduct::Matrix => (n, m, &[][..]),
            SystemProduct::Tangent(v) => (n, 1, *v),
            SystemProduct::Adjoint(v) => (m, 1, *v),
        };
        if !self
            .j_theta
            .iter()
            .chain(self.j_q.iter())
            .chain(seed)
            .all(|x| x.is_finite())
        {
            return DMatrix::repeat(size, width, f64::NAN);
        }
        if n == 0 || m == 0 {
            return DMatrix::zeros(size, width);
        }
        // A = D_r H D_c. Apply H⁻¹ (or H⁻ᵀ) to the requested direction
        // before restoring units. Individual columns of −A⁻¹Jq can overflow
        // even when a tangent or an adjoint is representable.
        let mut a = self.j_theta.clone();
        let (mut rows, mut cols, wide) = equilibrate(&mut a);
        let transpose = matches!(product, SystemProduct::Adjoint(_));
        let lu = a.clone().full_piv_lu();
        let full = reliable_pivots(lu.lu_internal());
        let scale = self.j_theta.amax();
        if !full {
            // Preserve the original least-squares metric for rank loss.
            rows.fill(Wide::from_f64(if scale == 0. { 1. } else { scale }));
            cols.fill(Wide::from_f64(1.));
        }
        let scaled = Wide::from_f64;
        let mut rhs = match product {
            SystemProduct::Matrix => DMatrix::from_fn(rows.len(), self.j_q.ncols(), |i, j| {
                scaled(-self.j_q[(i, j)]) / rows[i]
            }),
            SystemProduct::Tangent(v) => DMatrix::from_fn(rows.len(), 1, |i, _| {
                let row = self.j_q.row(i);
                scaled_dot(row.iter().zip(v).map(|(&b, &x)| (scaled(-b), x))) / rows[i]
            }),
            SystemProduct::Adjoint(v) => {
                DMatrix::from_fn(cols.len(), 1, |i, _| scaled(v[i]) / cols[i])
            }
        };
        if full
            && !wide
            && let Some(solved) = solve_shifted(&a, &lu, transpose, &rhs)
        {
            rhs = solved;
        } else if full {
            // P H Q = L U. Retain the exponent of each coordinate through
            // both triangular solves. One global shift loses mixed seeds.
            let (left, right) = if transpose {
                (lu.q(), lu.p())
            } else {
                (lu.p(), lu.q())
            };
            left.permute_rows(&mut rhs);
            let h = wide_factors(&self.j_theta, &rows, &cols, &lu);
            let at = |i, j| h[if transpose { (j, i) } else { (i, j) }];
            for mut x in rhs.column_iter_mut() {
                let n = x.len();
                let mut substitute = |i: usize, known: std::ops::Range<usize>, divide| {
                    let terms =
                        std::iter::once((x[i], 1.)).chain(known.map(|j| (x[j] * at(i, j), -1.)));
                    let sum = scaled_dot(terms);
                    x[i] = if divide { sum / at(i, i) } else { sum };
                };
                for i in 0..n {
                    substitute(i, 0..i, transpose);
                }
                for i in (0..n).rev() {
                    substitute(i, i + 1..n, !transpose);
                }
            }
            right.inv_permute_rows(&mut rhs);
        } else if scale > 0. {
            let pinv = self.minimum_norm_inverse(scale);
            rhs = DMatrix::from_fn(rhs.nrows(), rhs.ncols(), |i, j| {
                scaled_dot((0..rows.len()).map(|k| {
                    let x = pinv[if transpose { (k, i) } else { (i, k) }];
                    (rhs[(k, j)], x)
                }))
            });
        } else {
            rhs.fill(Wide::ZERO);
        }
        if transpose {
            DMatrix::from_fn(self.j_q.ncols(), 1, |j, _| {
                let mut max = i64::MIN;
                let value = wide_dot(rows.iter().enumerate().map(|(i, &r)| {
                    let a = -rhs[i] / r;
                    let b = self.j_q[(i, j)];
                    if !a.is_zero() && b != 0. {
                        max = max.max(a.exp2 + i64::from(frexp_bits(b).1));
                    }
                    (a, b)
                }));
                // More than one limb has cancelled from the two-limb solve.
                if full
                    && max > i64::MIN
                    && value
                        .raw_parts()
                        .0
                        .first()
                        .is_none_or(|&(_, e)| e + 53 < max)
                    && let Some(exact) = self.exact_adjoint(j, seed)
                {
                    return exact;
                }
                value.to_f64()
            })
        } else {
            let x = DMatrix::from_fn(rhs.nrows(), rhs.ncols(), |i, j| {
                (rhs[(i, j)] / cols[i]).to_f64()
            });
            if full
                && matches!(product, SystemProduct::Tangent(_))
                && self.mixed_tangent(seed, x.as_slice())
                && let Some(exact) = self.exact_tangent(seed)
            {
                return exact;
            }
            x
        }
    }

    fn minimum_norm_inverse(&self, scale: f64) -> DMatrix<f64> {
        // Complete orthogonal decomposition A P = Q R, Rᵀ = Z T
        // on the independent rows of R. X = P Z T⁻ᵀ Qᵀ B has minimum
        // norm, even when the columns of B are inconsistent.
        let qr = self.j_theta.unscale(scale).col_piv_qr();
        let r = qr.r();
        // Keep the 1e-12 rank tolerance relative to the largest element
        // of R, so that a common change of residual units leaves it intact.
        let cutoff = 1e-12 * r.amax();
        let rank = (0..r.nrows())
            .take_while(|&i| r[(i, i)].abs() > cutoff)
            .count();
        let rhs = qr.q().transpose();
        let (z, t) = r.rows(0, rank).transpose().qr().unpack();
        let mut result = z * t
            .tr_solve_upper_triangular(&rhs.rows(0, rank))
            .expect("independent IFT rows");
        qr.p().inv_permute_rows(&mut result);
        result
    }

    fn refine(
        &self,
        transpose: bool,
        lu: &LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
        solution: &mut [f64],
        rhs: &[f64],
        predicted: &[f64],
    ) -> Option<()> {
        let n = self.j_theta.nrows();
        if n == 0 {
            return Some(());
        }
        let tolerance = 8. * n as f64 * f64::EPSILON;
        let norm2 = |v: &[f64]| nalgebra::DVectorView::from_slice(v, n).norm_squared();
        let a2 = self.j_theta.norm_squared() / n as f64;
        let mut work = None;
        for ((x, b), ax) in solution
            .chunks_exact_mut(n)
            .zip(rhs.chunks_exact(n))
            .zip(predicted.chunks_exact(n))
        {
            // Reserve compensated residuals for weak directions, small
            // solution components, or an unexplained pricing mismatch.
            let x2 = norm2(x);
            let b2 = norm2(b);
            if b2.is_normal()
                && a2 * x2 <= 64. * b2
                && x.iter().all(|v| v * v > f64::EPSILON * x2)
                && ax
                    .iter()
                    .zip(b)
                    .all(|(&y, &z)| (y - z).abs() <= tolerance * b2.sqrt())
            {
                continue;
            }
            let trial = work.get_or_insert_with(|| DVector::<f64>::zeros(n));
            let before = backward_error(&self.j_theta, transpose, x, b, |i, r| trial[i] = r)?;
            if before == 0. {
                continue;
            }
            if before > tolerance || !lu.solve_mut(trial) {
                return None;
            }
            // A large relative update is unreliable on nearly singular systems.
            if trial.amax() > 0.5 * x.iter().map(|v| v.abs()).fold(0.0, f64::max) {
                continue;
            }
            for (v, &old) in trial.iter_mut().zip(x.iter()) {
                *v += old;
            }
            if backward_error(&self.j_theta, transpose, trial.as_slice(), b, |_, _| {})
                .is_some_and(|after| after < before)
            {
                x.copy_from_slice(trial.as_slice());
            }
        }
        Some(())
    }

    fn quote_product(&self, x: &DVector<f64>, adjoints: Option<&[f64]>) -> Option<DVector<f64>> {
        let q = &self.j_q;
        let transpose = adjoints.is_some();
        if q.is_empty() {
            return Some(DVector::zeros(if transpose {
                q.ncols()
            } else {
                q.nrows()
            }));
        }
        let mut out = if transpose { -q.tr_mul(x) } else { -(q * x) };
        let threshold = CANCELLATION_RATIO * x.amax() * q.amax();
        let mut correction = None;
        for (i, y) in out.iter_mut().enumerate() {
            let coeff = |j| q[if transpose { (j, i) } else { (i, j) }];
            if !(y.abs() < threshold
                && x.iter()
                    .enumerate()
                    .any(|(j, &v)| CANCELLATION_RATIO * (coeff(j) * v).abs() > y.abs()))
            {
                continue;
            }
            let dot = |v: &DVector<f64>| {
                wide_dot(v.iter().enumerate().filter_map(|(j, &b)| {
                    let a = coeff(j);
                    (a != 0. && b != 0.).then(|| (Wide::from_f64(-a), b))
                }))
            };
            let mut high = dot(x);
            let Some(seed) = adjoints else {
                *y = high.to_f64();
                continue;
            };
            // Reuse a single low part of the adjoint solution for every
            // quote at risk. Only extreme cancellation calls for a column.
            if correction.is_none() {
                let mut r = DVector::zeros(x.len());
                let e = backward_error(&self.j_theta, true, x.as_slice(), seed, |i, v| r[i] = v)?;
                if e > 8. * f64::EPSILON * x.len() as f64
                    || !self.lu_t.solve_mut(&mut r)
                    || !r.iter().all(|v| v.is_finite())
                {
                    return None;
                }
                correction = Some(r);
            }
            let low = dot(correction.as_ref()?);
            high.add_assign(&low);
            *y = high.to_f64();
            if (low.to_f64().abs() > f64::EPSILON.sqrt() * y.abs()
                || *y != 0.
                    && x.iter()
                        .enumerate()
                        .any(|(j, &v)| f64::EPSILON * (coeff(j) * v).abs() > y.abs()))
                && let Some(exact) = self.exact_adjoint(i, seed)
            {
                *y = exact;
            }
        }
        Some(out)
    }

    /// Map pillar adjoints to quote adjoints via the transposed system.
    pub fn vjp(&self, pillar_adjoints: &[f64]) -> Vec<f64> {
        assert_eq!(pillar_adjoints.len(), self.j_theta.nrows());
        if pillar_adjoints
            .iter()
            .chain(self.j_q.iter())
            .copied()
            .all(lane_in_division_box)
            && let Some(w) = self.solve_lu(true, &DVector::from_column_slice(pillar_adjoints))
            && let Some(value) = self.quote_product(&w, Some(pillar_adjoints))
            && value.iter().all(|v| v.is_finite())
        {
            return value.as_slice().to_vec();
        }
        self.recovered(SystemProduct::Adjoint(pillar_adjoints))
            .as_slice()
            .to_vec()
    }

    /// Map a quote direction to the corresponding pillar move.
    pub fn jvp(&self, quote_tangents: &[f64]) -> Vec<f64> {
        assert_eq!(quote_tangents.len(), self.j_q.ncols());
        let mut result = if quote_tangents
            .iter()
            .chain(self.j_q.iter())
            .copied()
            .all(lane_in_division_box)
            && let Some(rhs) = self.quote_product(&DVector::from_column_slice(quote_tangents), None)
            && let Some(value) = self.solve_lu(false, &rhs)
            && !self.mixed_tangent(quote_tangents, value.as_slice())
        {
            value.as_slice().to_vec()
        } else {
            self.recovered(SystemProduct::Tangent(quote_tangents))
                .as_slice()
                .to_vec()
        };
        let mut active = quote_tangents.iter().enumerate().filter(|&(_, &v)| v != 0.);
        if let Some((j, &seed)) = active.next()
            && active.next().is_none()
        {
            self.refine_column(j, seed, &mut result);
        }
        result
    }

    /// Full solution of `J_theta X = -J_q`, one column per quote.
    pub fn jacobian_dtheta_dq(&self) -> DMatrix<f64> {
        let rhs = -self.j_q.clone();
        let mut matrix = self
            .solve_lu(false, &rhs)
            .unwrap_or_else(|| self.recovered(SystemProduct::Matrix));
        if self.has_reliable_pivots() {
            for (j, mut col) in matrix.column_iter_mut().enumerate() {
                self.refine_column(j, 1., col.as_mut_slice());
            }
        }
        matrix
    }
}
