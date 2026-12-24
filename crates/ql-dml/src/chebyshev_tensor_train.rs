//! Multi-rank Chebyshev-Lobatto Tensor-Train Cross Approximation (TT-Cross / Maxvol / DMRG-Cross)
//! with mode-2 DCT-I spectral cores, fast generic `<T: Real>` TT contractions, and exact
//! analytical first and second derivatives (gradient, diagonal Gamma, and off-diagonal cross-Gammas).
//!
//! Each core `cores[k]` represents a 3D Chebyshev coefficient tensor
//! $\hat{G}_k \in \mathbb{R}^{r_k \times n_k \times r_{k+1}}$ flattened in `(alpha, beta, j)` order
//! at index `(alpha * ranks[k + 1] + beta) * n + j`, where `n = degree + 1`, `ranks[0] = 1`, and
//! `ranks[d] = 1`.

use nalgebra::DMatrix;
use ql_ad::{Real, TapeScope};
use std::collections::HashMap;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum ChebyshevTtError {
    InvalidDomain,
    DimensionMismatch,
    RankDeficient,
}

impl fmt::Display for ChebyshevTtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ChebyshevTtError {}

#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevTtConfig {
    pub degree: usize,
    pub max_rank: usize,
    pub tolerance: f64,
}

impl Default for ChebyshevTtConfig {
    fn default() -> Self {
        Self {
            degree: 8,
            max_rank: 8,
            tolerance: 1e-10,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevTensorTrain<T = f64> {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub degree: usize,
    pub ranks: Vec<usize>,
    pub cores: Vec<Vec<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TtGreekReport<T = f64> {
    pub value: T,
    pub delta: Vec<T>,
    pub cross_gamma: Vec<Vec<T>>,
}

/// Precomputed $n \times n$ DCT-I matrix mapping nodal values on Chebyshev-Lobatto points
/// $z_j = \cos(\pi j / (n - 1))$ ($j = 0, \dots, n-1$) to Chebyshev polynomial coefficients
/// $c_0, \dots, c_{n-1}$ satisfying $\sum_{k=0}^{n-1} c_k T_k(z_j) = y_j$.
fn dct_type1_matrix(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let d = n - 1;
    let df = d as f64;
    let pi = std::f64::consts::PI;
    let mut mat = vec![0.0_f64; n * n];
    for k in 0..n {
        let gamma_k = if k == 0 || k == d { 2.0 } else { 1.0 };
        let scale = 2.0 / (df * gamma_k);
        let row = k * n;
        for j in 0..n {
            let wj = if j == 0 || j == d { 0.5 } else { 1.0 };
            mat[row + j] = scale * wj * (pi * (k * j) as f64 / df).cos();
        }
    }
    mat
}

fn chebyshev_lobatto_axis_nodes(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![0.5 * a + 0.5 * b];
    }
    let d = n - 1;
    let mid = 0.5 * a + 0.5 * b;
    let half = 0.5 * b - 0.5 * a;
    let pi = std::f64::consts::PI;
    let mut nodes = Vec::with_capacity(n);
    for j in 0..n {
        let x = if j == 0 {
            b
        } else if j == d {
            a
        } else {
            let z = (pi * j as f64 / d as f64).cos();
            (mid + half * z).clamp(a, b)
        };
        nodes.push(x);
    }
    nodes
}

/// Evaluates Chebyshev polynomials $T_0(u), \dots, T_{n-1}(u)$.
fn eval_chebyshev_basis<T: Real>(u: T, n: usize) -> Vec<T> {
    let mut t = vec![T::zero(); n];
    if n == 0 {
        return t;
    }
    t[0] = T::from_f64(1.0);
    if n == 1 {
        return t;
    }
    t[1] = u;
    let two_u = u * 2.0;
    for j in 2..n {
        t[j] = two_u * t[j - 1] - t[j - 2];
    }
    t
}

/// Evaluates Chebyshev polynomials $T_j(u)$, first derivatives $T'_j(u)$, and second
/// derivatives $T''_j(u)$ for $j = 0, \dots, n - 1$ via exact three-term recurrences.
fn eval_chebyshev_basis_with_derivs<T: Real>(u: T, n: usize) -> (Vec<T>, Vec<T>, Vec<T>) {
    let mut t = vec![T::zero(); n];
    let mut dt = vec![T::zero(); n];
    let mut d2t = vec![T::zero(); n];
    if n == 0 {
        return (t, dt, d2t);
    }
    t[0] = T::from_f64(1.0);
    if n == 1 {
        return (t, dt, d2t);
    }
    t[1] = u;
    dt[1] = T::from_f64(1.0);
    let two_u = u * 2.0;
    for j in 2..n {
        t[j] = two_u * t[j - 1] - t[j - 2];
        dt[j] = t[j - 1] * 2.0 + two_u * dt[j - 1] - dt[j - 2];
        d2t[j] = dt[j - 1] * 4.0 + two_u * d2t[j - 1] - d2t[j - 2];
    }
    (t, dt, d2t)
}

fn col_tail_norm_sq(a: &DMatrix<f64>, row_start: usize, col: usize) -> f64 {
    let mut norm_sq = 0.0_f64;
    for i in row_start..a.nrows() {
        let x = a[(i, col)];
        norm_sq += x * x;
    }
    norm_sq
}

fn apply_householder_left(
    mat: &mut DMatrix<f64>,
    row_start: usize,
    col_range: std::ops::Range<usize>,
    v: &[f64],
    beta: f64,
) {
    let len = v.len();
    for j in col_range {
        let mut dot = 0.0_f64;
        for i in 0..len {
            dot += v[i] * mat[(row_start + i, j)];
        }
        let scale = beta * dot;
        for i in 0..len {
            mat[(row_start + i, j)] -= scale * v[i];
        }
    }
}

/// Computes the Householder reflector for column `k` below row `k` (given its Euclidean
/// norm `norm`) and applies it in-place to `a[k.., k..]`, returning `(v, beta)`.
fn householder_eliminate_column(a: &mut DMatrix<f64>, k: usize, norm: f64) -> (Vec<f64>, f64) {
    let m = a.nrows();
    let n = a.ncols();
    let len = m - k;
    let x0 = a[(k, k)];
    let alpha = if x0 >= 0.0 { -norm } else { norm };
    let mut v = vec![0.0_f64; len];
    v[0] = x0 - alpha;
    let mut v_norm_sq = v[0] * v[0];
    for i in 1..len {
        let xi = a[(k + i, k)];
        v[i] = xi;
        v_norm_sq += xi * xi;
    }
    let beta = if v_norm_sq > 0.0 {
        2.0 / v_norm_sq
    } else {
        0.0
    };

    a[(k, k)] = alpha;
    for i in (k + 1)..m {
        a[(i, k)] = 0.0;
    }
    apply_householder_left(a, k, (k + 1)..n, &v, beta);
    (v, beta)
}

fn extract_upper_triangular(a: &DMatrix<f64>, rows: usize) -> DMatrix<f64> {
    let n = a.ncols();
    let mut r_mat = DMatrix::<f64>::zeros(rows, n);
    for i in 0..rows {
        for j in i..n {
            r_mat[(i, j)] = a[(i, j)];
        }
    }
    r_mat
}

fn accumulate_thin_q(m: usize, q_cols: usize, vs: &[Vec<f64>], betas: &[f64]) -> DMatrix<f64> {
    let mut q_mat = DMatrix::<f64>::zeros(m, q_cols);
    for i in 0..q_cols {
        q_mat[(i, i)] = 1.0;
    }
    for k in (0..q_cols).rev() {
        let beta = betas[k];
        if beta == 0.0 {
            continue;
        }
        apply_householder_left(&mut q_mat, k, k..q_cols, &vs[k], beta);
    }
    q_mat
}

/// Thin Householder QR decomposition of an $m \times n$ matrix `mat` ($m \ge n \ge 1$)
/// returning `(Q, R)` where $Q \in \mathbb{R}^{m \times n}$ has orthonormal columns,
/// $R \in \mathbb{R}^{n \times n}$ is upper triangular, and $Q R = \text{mat}$.
fn thin_householder_qr(mat: &DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>) {
    let m = mat.nrows();
    let q_cols = m.min(mat.ncols());
    let mut a = mat.clone();
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(q_cols);
    let mut betas: Vec<f64> = Vec::with_capacity(q_cols);

    for k in 0..q_cols {
        let norm = col_tail_norm_sq(&a, k, k).sqrt();
        if norm == 0.0 || !norm.is_finite() {
            vs.push(vec![0.0; m - k]);
            betas.push(0.0);
            continue;
        }
        let (v, beta) = householder_eliminate_column(&mut a, k, norm);
        vs.push(v);
        betas.push(beta);
    }

    let r_mat = extract_upper_triangular(&a, q_cols);
    let q_mat = accumulate_thin_q(m, q_cols, &vs, &betas);
    (q_mat, r_mat)
}

/// Column-pivoted Householder QR decomposition of `mat` ($m \times n$, $m \ge n$):
/// computes $M \Pi = Q R$ stopping early at numerical rank $q \le n$ when remaining
/// column norms fall below `1e-15 * col_norm_0`.
fn pivoted_householder_qr(mat: &DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>, Vec<usize>, usize) {
    let m = mat.nrows();
    let n = mat.ncols();
    let p_max = m.min(n);
    let mut a = mat.clone();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut col_norms_sq: Vec<f64> = (0..n).map(|j| col_tail_norm_sq(&a, 0, j)).collect();

    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(p_max);
    let mut betas: Vec<f64> = Vec::with_capacity(p_max);
    let mut first_norm_sq = 0.0_f64;
    let mut q_rank = 0_usize;

    for k in 0..p_max {
        // Select column with largest remaining norm.
        let mut best_j = k;
        let mut best_nsq = col_norms_sq[k];
        for (j, &nsq) in col_norms_sq.iter().enumerate().skip(k + 1) {
            if nsq > best_nsq {
                best_nsq = nsq;
                best_j = j;
            }
        }
        if k == 0 {
            first_norm_sq = best_nsq;
        }
        if best_nsq <= 0.0 || !best_nsq.is_finite() || best_nsq <= 1e-30 * first_norm_sq {
            break;
        }
        if best_j != k {
            a.swap_columns(k, best_j);
            perm.swap(k, best_j);
            col_norms_sq.swap(k, best_j);
        }

        // Recompute exact column norm to eliminate downdate cancellation.
        let norm_sq = col_tail_norm_sq(&a, k, k);
        if norm_sq <= 1e-30 * first_norm_sq {
            break;
        }
        let (v, beta) = householder_eliminate_column(&mut a, k, norm_sq.sqrt());
        // Refresh remaining norm squared directly.
        for (j, slot) in col_norms_sq.iter_mut().enumerate().skip(k + 1) {
            *slot = col_tail_norm_sq(&a, k + 1, j);
        }
        vs.push(v);
        betas.push(beta);
        q_rank += 1;
    }

    let r_mat = extract_upper_triangular(&a, q_rank);
    let q_mat = accumulate_thin_q(m, q_rank, &vs, &betas);
    (q_mat, r_mat, perm, q_rank)
}

/// One-sided Hestenes-Jacobi SVD for a small square matrix $C \in \mathbb{R}^{q \times q}$.
/// Returns `(U, sigma, V)` with orthonormal columns of `U` and `V`, `sigma` sorted descending,
/// and $C = U \operatorname{diag}(\sigma) V^T$ to full floating-point precision.
fn jacobi_svd_square(c_mat: &DMatrix<f64>) -> (DMatrix<f64>, Vec<f64>, DMatrix<f64>) {
    let q = c_mat.nrows();
    debug_assert_eq!(q, c_mat.ncols());
    if q == 0 {
        return (DMatrix::zeros(0, 0), Vec::new(), DMatrix::zeros(0, 0));
    }
    if q == 1 {
        let val = c_mat[(0, 0)];
        let sig = val.abs();
        let sign = if val < 0.0 { -1.0 } else { 1.0 };
        return (
            DMatrix::from_element(1, 1, sign),
            vec![sig],
            DMatrix::from_element(1, 1, 1.0),
        );
    }

    let mut w = c_mat.clone();
    let mut v = DMatrix::<f64>::identity(q, q);
    const MAX_SWEEPS: usize = 80;
    const ORTH_TOL: f64 = 1e-15;

    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..(q - 1) {
            for t in (p + 1)..q {
                let mut a = 0.0_f64;
                let mut b = 0.0_f64;
                let mut c = 0.0_f64;
                for i in 0..q {
                    let wp = w[(i, p)];
                    let wt = w[(i, t)];
                    a += wp * wp;
                    b += wt * wt;
                    c += wp * wt;
                }
                let denom = (a * b).sqrt();
                if denom == 0.0 || c.abs() <= ORTH_TOL * denom {
                    continue;
                }
                rotated = true;
                let tau = (b - a) / (2.0 * c);
                let t_rot = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let cs = 1.0 / (1.0 + t_rot * t_rot).sqrt();
                let sn = t_rot * cs;

                for i in 0..q {
                    let wp = w[(i, p)];
                    let wt = w[(i, t)];
                    w[(i, p)] = cs * wp - sn * wt;
                    w[(i, t)] = sn * wp + cs * wt;
                }
                for i in 0..q {
                    let vp = v[(i, p)];
                    let vt = v[(i, t)];
                    v[(i, p)] = cs * vp - sn * vt;
                    v[(i, t)] = sn * vp + cs * vt;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let mut norms = Vec::with_capacity(q);
    for j in 0..q {
        let nrm = (0..q).map(|i| w[(i, j)] * w[(i, j)]).sum::<f64>().sqrt();
        norms.push(nrm);
    }
    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&a, &b| norms[b].total_cmp(&norms[a]));

    let mut u_out = DMatrix::<f64>::zeros(q, q);
    let mut v_out = DMatrix::<f64>::zeros(q, q);
    let mut sigma_out = Vec::with_capacity(q);
    for (new_j, &old_j) in order.iter().enumerate() {
        let sig = norms[old_j];
        sigma_out.push(sig);
        if sig > 0.0 {
            let inv = 1.0 / sig;
            for i in 0..q {
                u_out[(i, new_j)] = w[(i, old_j)] * inv;
            }
        }
        for i in 0..q {
            v_out[(i, new_j)] = v[(i, old_j)];
        }
    }

    (u_out, sigma_out, v_out)
}

/// Exact thin SVD via two-stage rank-revealing Householder QR + One-Sided Jacobi SVD.
/// Avoids upstream bidiagonal deflation defects on exact rank-1/perfect-square matrices.
fn exact_thin_svd(mat: &DMatrix<f64>) -> (DMatrix<f64>, Vec<f64>, DMatrix<f64>) {
    let m = mat.nrows();
    let n = mat.ncols();
    if m == 0 || n == 0 {
        return (DMatrix::zeros(m, 0), Vec::new(), DMatrix::zeros(n, 0));
    }
    if m < n {
        let (u_t, sig, v_t) = exact_thin_svd(&mat.transpose());
        return (v_t, sig, u_t);
    }

    // Stage 1: M * Pi = Q1 * R1 (Q1: m x q, R1: q x n).
    let (q1, r1, perm, q) = pivoted_householder_qr(mat);
    if q == 0 {
        return (DMatrix::zeros(m, 0), Vec::new(), DMatrix::zeros(n, 0));
    }

    // Stage 2: R1^T = Q2 * R2 (Q2: n x q, R2: q x q), so M * Pi = Q1 * R2^T * Q2^T.
    let (q2, r2) = thin_householder_qr(&r1.transpose());
    let (u_c, sigma, v_c) = jacobi_svd_square(&r2.transpose());

    // Lift back: U = Q1 * U_c (m x q), V = Pi * Q2 * V_c (n x q).
    let u = q1 * u_c;
    let v_perm = q2 * v_c;
    let mut v = DMatrix::<f64>::zeros(n, q);
    for (row_perm, &orig_row) in perm.iter().enumerate() {
        for j in 0..q {
            v[(orig_row, j)] = v_perm[(row_perm, j)];
        }
    }

    (u, sigma, v)
}

/// Truncated thin SVD of `mat` returning `(U_r, sigma_r, V_r, r)` where:
/// - `U_r` has shape `nrows x r` with orthonormal columns,
/// - `sigma_r` has length `r` (sorted descending),
/// - `V_r` has shape `ncols x r` with orthonormal columns,
/// - `mat ≈ U_r * diag(sigma_r) * V_r^T`.
///
/// If `mat` is identically zero, returns `rank = 0` with empty factors so the caller
/// can handle the zero-slice case without division by zero.
type TruncatedSvdResult = (DMatrix<f64>, Vec<f64>, DMatrix<f64>, usize);

fn truncated_svd(
    mat: &DMatrix<f64>,
    max_rank: usize,
    rel_tol: f64,
) -> Result<TruncatedSvdResult, ChebyshevTtError> {
    let nrows = mat.nrows();
    let ncols = mat.ncols();
    let p = nrows.min(ncols);
    if p == 0 || max_rank == 0 {
        return Err(ChebyshevTtError::RankDeficient);
    }
    let frob_sq: f64 = mat.iter().map(|&v| v * v).sum();
    if !frob_sq.is_finite() {
        return Err(ChebyshevTtError::InvalidDomain);
    }
    if frob_sq == 0.0 {
        return Ok((
            DMatrix::zeros(nrows, 0),
            Vec::new(),
            DMatrix::zeros(ncols, 0),
            0,
        ));
    }

    let (u_full, svals, v_full) = exact_thin_svd(mat);
    let q = svals.len();
    if q == 0 {
        return Ok((
            DMatrix::zeros(nrows, 0),
            Vec::new(),
            DMatrix::zeros(ncols, 0),
            0,
        ));
    }

    let sigma0 = svals[0];
    if !sigma0.is_finite() || sigma0 <= 0.0 {
        return Ok((
            DMatrix::zeros(nrows, 0),
            Vec::new(),
            DMatrix::zeros(ncols, 0),
            0,
        ));
    }

    let total_sq: f64 = svals.iter().map(|&s| s * s).sum();
    let thresh_sq = (rel_tol * rel_tol) * total_sq;
    let sigma_floor = 1e-14 * sigma0;

    let mut r = q.min(max_rank);
    let mut tail_sq: f64 = svals[r..q].iter().map(|&s| s * s).sum();
    while r > 1 {
        let s_next = svals[r - 1];
        if s_next <= sigma_floor || tail_sq + s_next * s_next <= thresh_sq {
            tail_sq += s_next * s_next;
            r -= 1;
        } else {
            break;
        }
    }

    let u_r = u_full.columns(0, r).into_owned();
    let v_r = v_full.columns(0, r).into_owned();
    let sigma_r = svals[0..r].to_vec();

    Ok((u_r, sigma_r, v_r, r))
}

/// Solves `A * X = B` using `exact_thin_svd` pseudo-inverse fallback with tolerance `tol`.
fn svd_least_squares_solve(
    a: &DMatrix<f64>,
    rhs: &DMatrix<f64>,
    rel_tol: f64,
) -> Result<DMatrix<f64>, ChebyshevTtError> {
    let (u, sigma, v) = exact_thin_svd(a);
    let q = sigma.len();
    if q == 0 || sigma[0] <= 0.0 {
        return Err(ChebyshevTtError::RankDeficient);
    }
    let cutoff = rel_tol * sigma[0];
    let mut ut_b = u.transpose() * rhs;
    for i in 0..q {
        let inv = if sigma[i] > cutoff {
            1.0 / sigma[i]
        } else {
            0.0
        };
        for j in 0..ut_b.ncols() {
            ut_b[(i, j)] *= inv;
        }
    }
    let sol = v * ut_b;
    if sol.iter().any(|x| !x.is_finite()) {
        return Err(ChebyshevTtError::RankDeficient);
    }
    Ok(sol)
}

/// Solves `C^T * B^T = A^T` for `B = A * C^{-1}` where `C = A[pivots, :]` is `r x r`.
fn solve_maxvol_coeff(
    a: &DMatrix<f64>,
    pivots: &[usize],
) -> Result<DMatrix<f64>, ChebyshevTtError> {
    let m = a.nrows();
    let r = a.ncols();
    let mut c_t = DMatrix::<f64>::zeros(r, r);
    for (row_idx, &p) in pivots.iter().enumerate() {
        for col_idx in 0..r {
            c_t[(col_idx, row_idx)] = a[(p, col_idx)];
        }
    }
    let a_t = a.transpose();
    let b_t = match c_t.clone().lu().solve(&a_t) {
        Some(sol) if sol.iter().all(|v| v.is_finite()) => sol,
        _ => svd_least_squares_solve(&c_t, &a_t, 1e-14)?,
    };
    let mut b = b_t.transpose();
    debug_assert_eq!(b.nrows(), m);
    debug_assert_eq!(b.ncols(), r);
    // Enforce exact interpolation identity on pivot rows.
    for (slot, &p) in pivots.iter().enumerate() {
        for col in 0..r {
            b[(p, col)] = if col == slot { 1.0 } else { 0.0 };
        }
    }
    Ok(b)
}

/// Maxvol algorithm (Goreinov et al., 2010): given a tall matrix $A \in \mathbb{R}^{m \times r}$
/// ($m \ge r \ge 1$) with orthonormal columns ($A^T A = I_r$), finds $r$ distinct pivot rows
/// $P = [p_0, \dots, p_{r-1}]$ with locally maximal $|\det(A[P, :])|$ and returns
/// `(P, B)` where $B = A (A[P, :])^{-1} \in \mathbb{R}^{m \times r}$, $B[P, :] = I_r$, and
/// $\max_{i,j} |B_{i,j}| \le 1 + \delta$.
fn maxvol(a: &DMatrix<f64>) -> Result<(Vec<usize>, DMatrix<f64>), ChebyshevTtError> {
    let m = a.nrows();
    let r = a.ncols();
    if r == 0 || m < r {
        return Err(ChebyshevTtError::RankDeficient);
    }
    if m == r {
        let pivots: Vec<usize> = (0..r).collect();
        return Ok((pivots, DMatrix::<f64>::identity(r, r)));
    }
    if r == 1 {
        let mut best_i = 0_usize;
        let mut best_abs = -1.0_f64;
        for i in 0..m {
            let v = a[(i, 0)].abs();
            if v > best_abs {
                best_abs = v;
                best_i = i;
            }
        }
        if best_abs <= 0.0 || !best_abs.is_finite() {
            return Err(ChebyshevTtError::RankDeficient);
        }
        let piv_val = a[(best_i, 0)];
        let mut b = DMatrix::<f64>::zeros(m, 1);
        for i in 0..m {
            b[(i, 0)] = if i == best_i {
                1.0
            } else {
                a[(i, 0)] / piv_val
            };
        }
        return Ok((vec![best_i], b));
    }

    // Step 1: Pivoted modified Gram-Schmidt on rows of A to select a guaranteed well-conditioned
    // initial pivot set (since A^T A = I_r, the residual norm squared sums to r - s >= 1).
    let mut residual = a.clone();
    let mut row_norms_sq: Vec<f64> = (0..m)
        .map(|i| (0..r).map(|j| residual[(i, j)] * residual[(i, j)]).sum())
        .collect();
    let mut chosen = vec![false; m];
    let mut pivots = Vec::with_capacity(r);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(r);

    for _ in 0..r {
        let mut best_i = 0_usize;
        let mut best_n = -1.0_f64;
        for i in 0..m {
            if !chosen[i] && row_norms_sq[i] > best_n {
                best_n = row_norms_sq[i];
                best_i = i;
            }
        }
        if best_n <= 1e-30 || !best_n.is_finite() {
            return Err(ChebyshevTtError::RankDeficient);
        }
        chosen[best_i] = true;
        pivots.push(best_i);

        // Extract and re-orthogonalize pivot row against existing basis vectors.
        let mut q: Vec<f64> = (0..r).map(|j| residual[(best_i, j)]).collect();
        for prev in &basis {
            let dot: f64 = q.iter().zip(prev).map(|(x, y)| x * y).sum();
            for (qi, &pi) in q.iter_mut().zip(prev) {
                *qi -= dot * pi;
            }
        }
        let q_norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        if q_norm <= 1e-15 || !q_norm.is_finite() {
            return Err(ChebyshevTtError::RankDeficient);
        }
        for qi in &mut q {
            *qi /= q_norm;
        }
        // Deflate all unchosen rows.
        for i in 0..m {
            if chosen[i] {
                row_norms_sq[i] = 0.0;
                continue;
            }
            let mut dot = 0.0_f64;
            for j in 0..r {
                dot += residual[(i, j)] * q[j];
            }
            let mut nsq = 0.0_f64;
            for j in 0..r {
                let updated = residual[(i, j)] - dot * q[j];
                residual[(i, j)] = updated;
                nsq += updated * updated;
            }
            row_norms_sq[i] = nsq;
        }
        basis.push(q);
    }

    // Step 2: Initial B = A * A[pivots, :]^{-1}.
    let mut b = solve_maxvol_coeff(a, &pivots)?;

    // Step 3: Maxvol rank-1 swap iterations (Sherman-Morrison updates).
    const DELTA: f64 = 1e-2;
    const MAX_ITERS: usize = 100;
    let mut col_u = vec![0.0_f64; m];
    let mut row_v = vec![0.0_f64; r];
    let mut swapped = false;

    for _ in 0..MAX_ITERS {
        let mut best_i = 0_usize;
        let mut best_j = 0_usize;
        let mut best_abs = 0.0_f64;
        for j in 0..r {
            for i in 0..m {
                let abs_v = b[(i, j)].abs();
                if abs_v > best_abs {
                    best_abs = abs_v;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        if best_abs <= 1.0 + DELTA {
            break;
        }
        let alpha = b[(best_i, best_j)];
        if !alpha.is_finite() || alpha.abs() <= 1.0 {
            break;
        }
        for i in 0..m {
            col_u[i] = b[(i, best_j)];
        }
        for j in 0..r {
            row_v[j] = b[(best_i, j)] - if j == best_j { 1.0 } else { 0.0 };
        }
        let inv_alpha = 1.0 / alpha;
        for j in 0..r {
            let scale = row_v[j] * inv_alpha;
            if scale != 0.0 {
                for i in 0..m {
                    b[(i, j)] -= col_u[i] * scale;
                }
            }
        }
        pivots[best_j] = best_i;
        swapped = true;
    }

    // Step 4: Fresh solve eliminates any accumulated Sherman-Morrison roundoff.
    if swapped {
        b = solve_maxvol_coeff(a, &pivots)?;
    }
    Ok((pivots, b))
}

/// Evaluates a nodal TT tensor (stored in `(alpha, beta, j)` layout) at a grid multi-index.
fn eval_nodal_tt(cores: &[Vec<f64>], ranks: &[usize], dims: &[usize], idx: &[usize]) -> f64 {
    let d = dims.len();
    let mut v = vec![1.0_f64];
    for k in 0..d {
        let r_left = ranks[k];
        let r_right = ranks[k + 1];
        let nk = dims[k];
        let jk = idx[k];
        let core = &cores[k];
        let mut v_next = vec![0.0_f64; r_right];
        for (alpha, &va) in v.iter().enumerate().take(r_left) {
            let base = alpha * r_right;
            for (beta, out) in v_next.iter_mut().enumerate().take(r_right) {
                *out += va * core[(base + beta) * nk + jk];
            }
        }
        v = v_next;
    }
    v[0]
}

/// Converts a core matrix indexed as `(alpha * nk + j, beta)` (left unfolding, `(r_left*nk) x r_right`)
/// into our `(alpha, beta, j)` flat core storage.
fn pack_core_from_left_unfolding(
    mat: &DMatrix<f64>,
    r_left: usize,
    nk: usize,
    r_right: usize,
) -> Vec<f64> {
    let mut core = vec![0.0_f64; r_left * r_right * nk];
    for alpha in 0..r_left {
        for beta in 0..r_right {
            let dst = (alpha * r_right + beta) * nk;
            for j in 0..nk {
                core[dst + j] = mat[(alpha * nk + j, beta)];
            }
        }
    }
    core
}

/// Converts a core matrix indexed as `(alpha, j * r_right + beta)` (right unfolding, `r_left x (nk*r_right)`)
/// into our `(alpha, beta, j)` flat core storage.
fn pack_core_from_right_unfolding(
    mat: &DMatrix<f64>,
    r_left: usize,
    nk: usize,
    r_right: usize,
) -> Vec<f64> {
    let mut core = vec![0.0_f64; r_left * r_right * nk];
    for alpha in 0..r_left {
        for beta in 0..r_right {
            let dst = (alpha * r_right + beta) * nk;
            for j in 0..nk {
                core[dst + j] = mat[(alpha, j * r_right + beta)];
            }
        }
    }
    core
}

/// Unpacks our `(alpha, beta, j)` flat core into left unfolding `(r_left * nk) x r_right`.
fn unpack_core_to_left_unfolding(
    core: &[f64],
    r_left: usize,
    nk: usize,
    r_right: usize,
) -> DMatrix<f64> {
    let mut mat = DMatrix::<f64>::zeros(r_left * nk, r_right);
    for alpha in 0..r_left {
        for beta in 0..r_right {
            let src = (alpha * r_right + beta) * nk;
            for j in 0..nk {
                mat[(alpha * nk + j, beta)] = core[src + j];
            }
        }
    }
    mat
}

/// Unpacks our `(alpha, beta, j)` flat core into right unfolding `r_left x (nk * r_right)`.
fn unpack_core_to_right_unfolding(
    core: &[f64],
    r_left: usize,
    nk: usize,
    r_right: usize,
) -> DMatrix<f64> {
    let mut mat = DMatrix::<f64>::zeros(r_left, nk * r_right);
    for alpha in 0..r_left {
        for beta in 0..r_right {
            let src = (alpha * r_right + beta) * nk;
            for j in 0..nk {
                mat[(alpha, j * r_right + beta)] = core[src + j];
            }
        }
    }
    mat
}

/// TT-rounding (Oseledets 2011, Algorithm 2): right-to-left QR orthogonalization followed by
/// left-to-right truncated SVD compression on nodal TT cores.
fn tt_round(
    mut cores: Vec<Vec<f64>>,
    mut ranks: Vec<usize>,
    dims: &[usize],
    max_rank: usize,
    rel_tol: f64,
) -> Result<(Vec<Vec<f64>>, Vec<usize>), ChebyshevTtError> {
    let d = dims.len();
    if d <= 1 {
        return Ok((cores, ranks));
    }

    // Pass 1: Right-to-left QR orthogonalization.
    for k in (1..d).rev() {
        let a_right = unpack_core_to_right_unfolding(&cores[k], ranks[k], dims[k], ranks[k + 1]);
        let a_t = a_right.transpose(); // (nk * r_next) x r_k
        let (q, r_mat) = thin_householder_qr(&a_t);
        let q_rank = q.ncols();
        if q_rank == 0 {
            return Err(ChebyshevTtError::RankDeficient);
        }
        // Core k becomes Q^T (right-orthogonal: G_k * G_k^T = I).
        let q_t = q.transpose();
        cores[k] = pack_core_from_right_unfolding(&q_t, q_rank, dims[k], ranks[k + 1]);

        // Absorb R^T into core k - 1 on the right.
        let prev_left =
            unpack_core_to_left_unfolding(&cores[k - 1], ranks[k - 1], dims[k - 1], ranks[k]);
        let absorbed = prev_left * r_mat.transpose();
        ranks[k] = q_rank;
        cores[k - 1] =
            pack_core_from_left_unfolding(&absorbed, ranks[k - 1], dims[k - 1], ranks[k]);
    }

    // Pass 2: Left-to-right truncated SVD.
    let step_tol = (rel_tol / ((d - 1) as f64).sqrt()).clamp(1e-15, 0.5);
    for k in 0..(d - 1) {
        let b_left = unpack_core_to_left_unfolding(&cores[k], ranks[k], dims[k], ranks[k + 1]);
        let (u_r, sigma_r, v_r, new_r) = truncated_svd(&b_left, max_rank, step_tol)?;
        if new_r == 0 {
            // Entire tensor is identically zero.
            let zero_ranks = vec![1; d + 1];
            let zero_cores = dims.iter().map(|&nk| vec![0.0_f64; nk]).collect();
            return Ok((zero_cores, zero_ranks));
        }
        cores[k] = pack_core_from_left_unfolding(&u_r, ranks[k], dims[k], new_r);

        // Form S = diag(sigma_r) * V_r^T (shape new_r x ranks[k + 1]) and absorb into core k + 1.
        let mut s_mat = DMatrix::<f64>::zeros(new_r, ranks[k + 1]);
        for i in 0..new_r {
            let si = sigma_r[i];
            for j in 0..ranks[k + 1] {
                s_mat[(i, j)] = si * v_r[(j, i)];
            }
        }
        let next_right =
            unpack_core_to_right_unfolding(&cores[k + 1], ranks[k + 1], dims[k + 1], ranks[k + 2]);
        let absorbed = s_mat * next_right;
        ranks[k + 1] = new_r;
        cores[k + 1] =
            pack_core_from_right_unfolding(&absorbed, ranks[k + 1], dims[k + 1], ranks[k + 2]);
    }

    Ok((cores, ranks))
}

/// Deterministic Halton radical-inverse helper for well-spread initial pivots and validation sets.
fn radical_inverse(mut n: usize, base: usize) -> f64 {
    let inv_base = 1.0 / base as f64;
    let mut out = 0.0_f64;
    let mut factor = inv_base;
    while n > 0 {
        let digit = n % base;
        out += digit as f64 * factor;
        n /= base;
        factor *= inv_base;
    }
    out
}

fn nth_prime(idx: usize) -> usize {
    const PRIMES: [usize; 32] = [
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
        97, 101, 103, 107, 109, 113, 127, 131,
    ];
    if idx < PRIMES.len() {
        return PRIMES[idx];
    }
    let mut count = PRIMES.len();
    let mut cand = PRIMES[PRIMES.len() - 1] + 2;
    loop {
        let mut is_p = true;
        let mut d = 3;
        while d * d <= cand {
            if cand.is_multiple_of(d) {
                is_p = false;
                break;
            }
            d += 2;
        }
        if is_p {
            if count == idx {
                return cand;
            }
            count += 1;
        }
        cand += 2;
    }
}

/// Generates up to `target` distinct deterministic multi-indices in $\prod_m \{0, \dots, dims[m]-1\}$
/// covering corners, interior, and Halton quasi-random points.
fn generate_diverse_multi_indices(
    dims: &[usize],
    target: usize,
    seed_offset: usize,
) -> Vec<Vec<usize>> {
    let total_cap = dims
        .iter()
        .copied()
        .fold(1_usize, |acc, n| acc.saturating_mul(n));
    let count = target.min(total_cap);
    if count == 0 {
        return Vec::new();
    }
    let len = dims.len();
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(count);

    let try_push = |cand: Vec<usize>, out: &mut Vec<Vec<usize>>| {
        if out.len() < count && !out.contains(&cand) {
            out.push(cand);
        }
    };

    // Include boundary corners and interior points first so neither zero-center nor corner-only
    // functions can hide from initial pivots.
    if seed_offset == 0 {
        try_push(vec![0; len], &mut out);
        try_push(dims.iter().map(|&n| n - 1).collect(), &mut out);
        try_push(dims.iter().map(|&n| n / 3).collect(), &mut out);
        try_push(dims.iter().map(|&n| (2 * n) / 3).collect(), &mut out);
        try_push(dims.iter().map(|&n| n / 2).collect(), &mut out);
    }

    // Fill with deterministic Halton points.
    let max_tries = count.saturating_mul(16).max(64);
    for t in 1..=max_tries {
        if out.len() >= count {
            break;
        }
        let mut cand = Vec::with_capacity(len);
        for (m, &nm) in dims.iter().enumerate() {
            let base = nth_prime(m + seed_offset);
            let u = radical_inverse(t + seed_offset * 7, base);
            let idx = ((u * nm as f64).floor() as usize).min(nm - 1);
            cand.push(idx);
        }
        try_push(cand, &mut out);
    }

    // Deterministic lexicographic fallback if Halton collided on very tiny grids.
    if out.len() < count {
        let mut cur = vec![0_usize; len];
        loop {
            try_push(cur.clone(), &mut out);
            if out.len() >= count {
                break;
            }
            let mut pos = len;
            while pos > 0 {
                pos -= 1;
                cur[pos] += 1;
                if cur[pos] < dims[pos] {
                    break;
                }
                cur[pos] = 0;
            }
            if pos == 0 && cur[0] == 0 {
                break;
            }
        }
    }

    out
}

/// Cached grid evaluator for black-box function `f` on Chebyshev-Lobatto axis nodes.
struct GridEvaluator<'a, F> {
    axis_nodes: &'a [Vec<f64>],
    f: &'a F,
    point_buf: Vec<f64>,
    cache: HashMap<Vec<usize>, f64>,
}

impl<'a, F: Fn(&[f64]) -> f64> GridEvaluator<'a, F> {
    fn new(axis_nodes: &'a [Vec<f64>], f: &'a F) -> Self {
        Self {
            axis_nodes,
            f,
            point_buf: vec![0.0_f64; axis_nodes.len()],
            cache: HashMap::new(),
        }
    }

    fn eval_idx(&mut self, idx: &[usize]) -> Result<f64, ChebyshevTtError> {
        if let Some(&val) = self.cache.get(idx) {
            return Ok(val);
        }
        for (k, &jk) in idx.iter().enumerate() {
            self.point_buf[k] = self.axis_nodes[k][jk];
        }
        let val = (self.f)(&self.point_buf);
        if !val.is_finite() {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        self.cache.insert(idx.to_vec(), val);
        Ok(val)
    }
}

/// Exact 2D SVD construction for small/medium grids ($n_0 n_1 \le 4096$).
fn build_2d_exact_svd<F: Fn(&[f64]) -> f64>(
    axis_nodes: &[Vec<f64>],
    max_rank: usize,
    tol: f64,
    f: &F,
) -> Result<(Vec<Vec<f64>>, Vec<usize>), ChebyshevTtError> {
    let n0 = axis_nodes[0].len();
    let n1 = axis_nodes[1].len();
    let mut mat = DMatrix::<f64>::zeros(n0, n1);
    let mut pt = [0.0_f64; 2];
    for i0 in 0..n0 {
        pt[0] = axis_nodes[0][i0];
        for i1 in 0..n1 {
            pt[1] = axis_nodes[1][i1];
            let v = f(&pt);
            if !v.is_finite() {
                return Err(ChebyshevTtError::InvalidDomain);
            }
            mat[(i0, i1)] = v;
        }
    }

    let (u_r, sigma_r, v_r, r) = truncated_svd(&mat, max_rank, tol.clamp(1e-15, 0.5))?;
    if r == 0 {
        return Ok((vec![vec![0.0; n0], vec![0.0; n1]], vec![1, 1, 1]));
    }

    // Core 0: U_r (1 x n0 x r).
    let core0 = pack_core_from_left_unfolding(&u_r, 1, n0, r);
    // Core 1: diag(sigma_r) * V_r^T (r x n1 x 1).
    let mut g1_mat = DMatrix::<f64>::zeros(r, n1);
    for alpha in 0..r {
        let sa = sigma_r[alpha];
        for i1 in 0..n1 {
            g1_mat[(alpha, i1)] = sa * v_r[(i1, alpha)];
        }
    }
    let core1 = pack_core_from_right_unfolding(&g1_mat, r, n1, 1);
    Ok((vec![core0, core1], vec![1, r, 1]))
}

/// Alternating 2D Maxvol cross approximation for very large 2D grids ($n_0 n_1 > 4096$).
fn build_2d_cross<F: Fn(&[f64]) -> f64>(
    axis_nodes: &[Vec<f64>],
    max_rank: usize,
    tol: f64,
    f: &F,
) -> Result<(Vec<Vec<f64>>, Vec<usize>), ChebyshevTtError> {
    let dims = [axis_nodes[0].len(), axis_nodes[1].len()];
    let n0 = dims[0];
    let n1 = dims[1];
    let mut eval = GridEvaluator::new(axis_nodes, f);
    let r_init = max_rank.min(n1).clamp(1, 8);
    let mut col_pivots: Vec<usize> = generate_diverse_multi_indices(&[n1], r_init, 0)
        .into_iter()
        .map(|v| v[0])
        .collect();
    let mut row_pivots: Vec<usize>;

    let val_pts = generate_diverse_multi_indices(&dims, 48, 3);
    let mut val_exact = Vec::with_capacity(val_pts.len());
    let mut val_scale = 1.0_f64;
    for p in &val_pts {
        let v = eval.eval_idx(p)?;
        val_scale = val_scale.max(v.abs());
        val_exact.push(v);
    }

    let step_tol = tol.clamp(1e-15, 0.5);
    let mut best_cores = vec![vec![0.0; n0], vec![0.0; n1]];
    let mut best_ranks = vec![1, 1, 1];
    let mut best_err = f64::INFINITY;
    let mut prev_vals = vec![0.0_f64; val_pts.len()];

    for sweep in 0..10 {
        // Column fiber matrix C = A[:, col_pivots] (n0 x r_c).
        let rc = col_pivots.len();
        let mut c_mat = DMatrix::<f64>::zeros(n0, rc);
        for i0 in 0..n0 {
            for (c_idx, &j1) in col_pivots.iter().enumerate() {
                c_mat[(i0, c_idx)] = eval.eval_idx(&[i0, j1])?;
            }
        }
        let (u_c, _, _, r_row) = truncated_svd(&c_mat, max_rank, step_tol)?;
        if r_row == 0 {
            row_pivots = vec![0];
        } else {
            let (new_rows, _) = maxvol(&u_c)?;
            row_pivots = new_rows;
        }

        // Row fiber matrix R = A[row_pivots, :] (r_r x n1).
        let rr = row_pivots.len();
        let mut r_mat = DMatrix::<f64>::zeros(rr, n1);
        for (r_idx, &i0) in row_pivots.iter().enumerate() {
            for i1 in 0..n1 {
                r_mat[(r_idx, i1)] = eval.eval_idx(&[i0, i1])?;
            }
        }
        let (_, _, v_r, r_col) = truncated_svd(&r_mat, max_rank, step_tol)?;
        if r_col == 0 {
            col_pivots = vec![0];
        } else {
            let (new_cols, _) = maxvol(&v_r)?;
            col_pivots = new_cols;
        }

        // Form current skeleton: C_cur * U_inv * R_cur using freshly selected row_pivots & col_pivots.
        let (cores, ranks, zero_approx) = if r_row == 0 || r_col == 0 {
            (vec![vec![0.0; n0], vec![0.0; n1]], vec![1, 1, 1], true)
        } else {
            let r_cur = row_pivots.len().min(col_pivots.len());
            row_pivots.truncate(r_cur);
            col_pivots.truncate(r_cur);
            let mut c_cur = DMatrix::<f64>::zeros(n0, r_cur);
            for i0 in 0..n0 {
                for (c_idx, &j1) in col_pivots.iter().enumerate() {
                    c_cur[(i0, c_idx)] = eval.eval_idx(&[i0, j1])?;
                }
            }
            let mut r_cur_mat = DMatrix::<f64>::zeros(r_cur, n1);
            for (r_idx, &i0) in row_pivots.iter().enumerate() {
                for i1 in 0..n1 {
                    r_cur_mat[(r_idx, i1)] = eval.eval_idx(&[i0, i1])?;
                }
            }
            let mut u_sub = DMatrix::<f64>::zeros(r_cur, r_cur);
            for (ri, &i0) in row_pivots.iter().enumerate() {
                for ci in 0..r_cur {
                    u_sub[(ri, ci)] = c_cur[(i0, ci)];
                }
            }
            let left_factor = match u_sub.clone().transpose().lu().solve(&c_cur.transpose()) {
                Some(sol) if sol.iter().all(|v| v.is_finite()) => sol.transpose(),
                _ => match svd_least_squares_solve(&u_sub.transpose(), &c_cur.transpose(), 1e-14) {
                    Ok(sol) => sol.transpose(),
                    Err(ChebyshevTtError::RankDeficient) => DMatrix::<f64>::zeros(n0, r_cur),
                    Err(err) => return Err(err),
                },
            };
            (
                vec![
                    pack_core_from_left_unfolding(&left_factor, 1, n0, r_cur),
                    pack_core_from_right_unfolding(&r_cur_mat, r_cur, n1, 1),
                ],
                vec![1, r_cur, 1],
                false,
            )
        };

        let mut max_err = 0.0_f64;
        let mut max_change = 0.0_f64;
        let mut worst_idx = 0_usize;
        for (vi, p) in val_pts.iter().enumerate() {
            let approx = eval_nodal_tt(&cores, &ranks, &dims, p);
            let err = (approx - val_exact[vi]).abs();
            if err > max_err {
                max_err = err;
                worst_idx = vi;
            }
            max_change = max_change.max((approx - prev_vals[vi]).abs());
            prev_vals[vi] = approx;
        }
        if max_err < best_err {
            best_err = max_err;
            best_cores = cores;
            best_ranks = ranks;
        }
        if max_err <= tol * val_scale {
            break;
        }
        let mut injected = false;
        if max_err > 10.0 * tol * val_scale {
            let wp = &val_pts[worst_idx];
            if !col_pivots.contains(&wp[1]) {
                if col_pivots.len() < max_rank {
                    col_pivots.push(wp[1]);
                    injected = true;
                } else if zero_approx && !col_pivots.is_empty() {
                    col_pivots[0] = wp[1];
                    injected = true;
                }
            }
        }
        if sweep >= 1 && !injected && max_change <= tol.max(1e-13) * val_scale {
            break;
        }
    }

    tt_round(best_cores, best_ranks, &dims, max_rank, 0.5 * tol)
}

/// Assembles the two-site DMRG supercore matrix `(r_k * n_k) x (n_{k+1} * r_{k+2})`
/// by evaluating `eval` across all combinations of `left_tuples`, modes `(k, k + 1)`, and `right_tuples`.
fn assemble_two_site_supercore<F: Fn(&[f64]) -> f64>(
    eval: &mut GridEvaluator<'_, F>,
    k: usize,
    dims: &[usize],
    left_tuples: &[Vec<usize>],
    right_tuples: &[Vec<usize>],
    idx_buf: &mut [usize],
) -> Result<DMatrix<f64>, ChebyshevTtError> {
    let d = dims.len();
    let rk = left_tuples.len();
    let rk2 = right_tuples.len();
    let nk = dims[k];
    let nk1 = dims[k + 1];
    let mut supercore = DMatrix::<f64>::zeros(rk * nk, nk1 * rk2);

    for (alpha, l_tup) in left_tuples.iter().enumerate() {
        idx_buf[0..k].copy_from_slice(l_tup);
        for ik in 0..nk {
            idx_buf[k] = ik;
            let row = alpha * nk + ik;
            for ik1 in 0..nk1 {
                idx_buf[k + 1] = ik1;
                for (beta, r_tup) in right_tuples.iter().enumerate() {
                    idx_buf[(k + 2)..d].copy_from_slice(r_tup);
                    supercore[(row, ik1 * rk2 + beta)] = eval.eval_idx(idx_buf)?;
                }
            }
        }
    }
    Ok(supercore)
}

/// Multi-dimensional ($d \ge 3$) Two-Site DMRG-Cross with Maxvol pivot selection,
/// greedy residual pivot injection, and final TT-SVD rounding.
fn build_dmrg_tt_cross<F: Fn(&[f64]) -> f64>(
    axis_nodes: &[Vec<f64>],
    max_rank: usize,
    tol: f64,
    f: &F,
) -> Result<(Vec<Vec<f64>>, Vec<usize>), ChebyshevTtError> {
    let d = axis_nodes.len();
    let dims: Vec<usize> = axis_nodes.iter().map(|v| v.len()).collect();
    let mut eval = GridEvaluator::new(axis_nodes, f);

    // Nested multi-index sets:
    // left_idx[k] has r_k multi-indices of length k (modes 0..k).
    // right_idx[k] has r_k multi-indices of length d - k (modes k..d).
    let mut left_idx: Vec<Vec<Vec<usize>>> = vec![Vec::new(); d];
    let mut right_idx: Vec<Vec<Vec<usize>>> = vec![Vec::new(); d + 1];
    left_idx[0] = vec![Vec::new()];
    right_idx[d] = vec![Vec::new()];

    let target_init = max_rank.clamp(1, 6);
    for k in 1..d {
        right_idx[k] = generate_diverse_multi_indices(&dims[k..d], target_init, k);
        if right_idx[k].is_empty() {
            right_idx[k] = vec![vec![0; d - k]];
        }
    }
    for k in 1..d {
        left_idx[k] = generate_diverse_multi_indices(&dims[0..k], target_init, k + d);
        if left_idx[k].is_empty() {
            left_idx[k] = vec![vec![0; k]];
        }
    }

    // Deterministic validation grid points for convergence checking & greedy pivot enrichment.
    let val_pts = generate_diverse_multi_indices(&dims, 48, 2 * d + 1);
    let mut val_exact = Vec::with_capacity(val_pts.len());
    let mut val_scale = 1.0_f64;
    for p in &val_pts {
        let v = eval.eval_idx(p)?;
        val_scale = val_scale.max(v.abs());
        val_exact.push(v);
    }

    let step_tol = (tol / ((d - 1) as f64).sqrt()).clamp(1e-15, 0.5);
    let mut cores: Vec<Vec<f64>> = dims.iter().map(|&nk| vec![0.0_f64; nk]).collect();
    let mut ranks: Vec<usize> = vec![1; d + 1];

    let mut best_cores = cores.clone();
    let mut best_ranks = ranks.clone();
    let mut best_err = f64::INFINITY;
    let mut prev_val_approx = vec![0.0_f64; val_pts.len()];
    let mut prev_ranks: Vec<usize> = Vec::new();
    let mut idx_buf = vec![0_usize; d];

    const MAX_SWEEPS: usize = 8;
    let mut half_sweep = 0_usize;

    for _sweep in 0..MAX_SWEEPS {
        // ---- Left-to-Right half-sweep (k = 0 .. d - 2) ----
        let mut sweep_ranks = vec![1_usize; d + 1];
        for k in 0..(d - 1) {
            let rk = left_idx[k].len();
            let nk = dims[k];
            let nk1 = dims[k + 1];
            let supercore = assemble_two_site_supercore(
                &mut eval,
                k,
                &dims,
                &left_idx[k],
                &right_idx[k + 2],
                &mut idx_buf,
            )?;

            let (u_r, sigma_r, v_r, r_new) = truncated_svd(&supercore, max_rank, step_tol)?;
            if r_new == 0 {
                let new_r = 1_usize;
                sweep_ranks[k] = rk;
                sweep_ranks[k + 1] = new_r;
                let mut new_l = Vec::with_capacity(k + 1);
                new_l.extend_from_slice(&left_idx[k][0]);
                new_l.push(0);
                left_idx[k + 1] = vec![new_l];
                cores[k] = vec![0.0_f64; rk * new_r * nk];
                if k == d - 2 {
                    sweep_ranks[d] = 1;
                    cores[d - 1] = vec![0.0_f64; new_r * nk1];
                }
            } else {
                let (pivots, b_left) = maxvol(&u_r)?;
                sweep_ranks[k] = rk;
                sweep_ranks[k + 1] = r_new;

                let mut next_left = Vec::with_capacity(r_new);
                for &row in &pivots {
                    let alpha = row / nk;
                    let ik = row % nk;
                    let mut tup = Vec::with_capacity(k + 1);
                    tup.extend_from_slice(&left_idx[k][alpha]);
                    tup.push(ik);
                    next_left.push(tup);
                }
                left_idx[k + 1] = next_left;
                cores[k] = pack_core_from_left_unfolding(&b_left, rk, nk, r_new);

                if k == d - 2 {
                    // C_right = U_r[pivots, :] * diag(sigma_r) * V_r^T (r_new x n_{d-1}).
                    let mut u_piv_sig = DMatrix::<f64>::zeros(r_new, r_new);
                    for (s, &row) in pivots.iter().enumerate() {
                        for t in 0..r_new {
                            u_piv_sig[(s, t)] = u_r[(row, t)] * sigma_r[t];
                        }
                    }
                    let c_right = u_piv_sig * v_r.transpose();
                    sweep_ranks[d] = 1;
                    cores[d - 1] = pack_core_from_right_unfolding(&c_right, r_new, nk1, 1);
                }
            }
        }
        ranks = sweep_ranks;
        half_sweep += 1;

        let (converged, injected) = evaluate_and_maybe_enrich(
            &cores,
            &ranks,
            &dims,
            &val_pts,
            &val_exact,
            val_scale,
            tol,
            max_rank,
            half_sweep,
            &mut prev_val_approx,
            &mut prev_ranks,
            &mut best_cores,
            &mut best_ranks,
            &mut best_err,
            Some(&mut left_idx),
            None,
        );
        if converged {
            break;
        }
        let _ = injected;

        // ---- Right-to-Left half-sweep (k = d - 2 down to 0) ----
        let mut sweep_ranks_rl = vec![1_usize; d + 1];
        for k in (0..(d - 1)).rev() {
            let rk2 = right_idx[k + 2].len();
            let nk = dims[k];
            let nk1 = dims[k + 1];
            let supercore = assemble_two_site_supercore(
                &mut eval,
                k,
                &dims,
                &left_idx[k],
                &right_idx[k + 2],
                &mut idx_buf,
            )?;

            let (u_r, sigma_r, v_r, r_new) = truncated_svd(&supercore, max_rank, step_tol)?;
            if r_new == 0 {
                let new_r = 1_usize;
                sweep_ranks_rl[k + 1] = new_r;
                sweep_ranks_rl[k + 2] = rk2;
                let mut new_r_tup = Vec::with_capacity(d - (k + 1));
                new_r_tup.push(0);
                new_r_tup.extend_from_slice(&right_idx[k + 2][0]);
                right_idx[k + 1] = vec![new_r_tup];
                cores[k + 1] = vec![0.0_f64; new_r * rk2 * nk1];
                if k == 0 {
                    sweep_ranks_rl[0] = 1;
                    cores[0] = vec![0.0_f64; nk * new_r];
                }
            } else {
                let (pivots, b_right) = maxvol(&v_r)?;
                sweep_ranks_rl[k + 1] = r_new;
                sweep_ranks_rl[k + 2] = rk2;

                let mut next_right = Vec::with_capacity(r_new);
                for &col in &pivots {
                    let ik1 = col / rk2;
                    let beta = col % rk2;
                    let mut tup = Vec::with_capacity(d - (k + 1));
                    tup.push(ik1);
                    tup.extend_from_slice(&right_idx[k + 2][beta]);
                    next_right.push(tup);
                }
                right_idx[k + 1] = next_right;
                let b_right_t = b_right.transpose();
                cores[k + 1] = pack_core_from_right_unfolding(&b_right_t, r_new, nk1, rk2);

                if k == 0 {
                    // C_left = U_r * diag(sigma_r) * (V_r[pivots, :])^T (n_0 x r_new).
                    let nrows = supercore.nrows();
                    let mut u_sig = DMatrix::<f64>::zeros(nrows, r_new);
                    for i in 0..nrows {
                        for t in 0..r_new {
                            u_sig[(i, t)] = u_r[(i, t)] * sigma_r[t];
                        }
                    }
                    let mut v_piv_t = DMatrix::<f64>::zeros(r_new, r_new);
                    for (s, &col) in pivots.iter().enumerate() {
                        for t in 0..r_new {
                            v_piv_t[(t, s)] = v_r[(col, t)];
                        }
                    }
                    let c_left = u_sig * v_piv_t;
                    sweep_ranks_rl[0] = 1;
                    cores[0] = pack_core_from_left_unfolding(&c_left, 1, nk, r_new);
                }
            }
        }
        ranks = sweep_ranks_rl;
        half_sweep += 1;

        let (converged, _injected) = evaluate_and_maybe_enrich(
            &cores,
            &ranks,
            &dims,
            &val_pts,
            &val_exact,
            val_scale,
            tol,
            max_rank,
            half_sweep,
            &mut prev_val_approx,
            &mut prev_ranks,
            &mut best_cores,
            &mut best_ranks,
            &mut best_err,
            None,
            Some(&mut right_idx),
        );
        if converged {
            break;
        }
    }

    // Final TT-SVD rounding trims redundant ranks and leaves cores optimally conditioned.
    tt_round(best_cores, best_ranks, &dims, max_rank, 0.5 * tol)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_and_maybe_enrich(
    cores: &[Vec<f64>],
    ranks: &[usize],
    dims: &[usize],
    val_pts: &[Vec<usize>],
    val_exact: &[f64],
    val_scale: f64,
    tol: f64,
    max_rank: usize,
    half_sweep: usize,
    prev_val_approx: &mut [f64],
    prev_ranks: &mut Vec<usize>,
    best_cores: &mut Vec<Vec<f64>>,
    best_ranks: &mut Vec<usize>,
    best_err: &mut f64,
    left_idx_to_enrich: Option<&mut Vec<Vec<Vec<usize>>>>,
    right_idx_to_enrich: Option<&mut Vec<Vec<Vec<usize>>>>,
) -> (bool, bool) {
    let d = dims.len();
    let mut max_err = 0.0_f64;
    let mut max_change = 0.0_f64;
    let mut worst_vi = 0_usize;
    let mut all_approx_zero = true;

    for (vi, p) in val_pts.iter().enumerate() {
        let approx = eval_nodal_tt(cores, ranks, dims, p);
        if !approx.is_finite() {
            return (false, false);
        }
        if approx != 0.0 {
            all_approx_zero = false;
        }
        let err = (approx - val_exact[vi]).abs();
        if err > max_err {
            max_err = err;
            worst_vi = vi;
        }
        max_change = max_change.max((approx - prev_val_approx[vi]).abs());
        prev_val_approx[vi] = approx;
    }

    if max_err < *best_err {
        *best_err = max_err;
        *best_cores = cores.to_vec();
        *best_ranks = ranks.to_vec();
    }

    if half_sweep >= 2 && max_err <= tol * val_scale {
        return (true, false);
    }

    // Greedy residual pivot injection if error is still significantly above tolerance.
    let mut injected = false;
    if max_err > 10.0 * tol * val_scale && !val_pts.is_empty() {
        let wp = &val_pts[worst_vi];
        if let Some(left_idx) = left_idx_to_enrich {
            for k in 1..(d - 1) {
                let prefix = wp[0..k].to_vec();
                if all_approx_zero && max_rank == 1 {
                    if left_idx[k].is_empty() {
                        left_idx[k].push(prefix);
                    } else {
                        left_idx[k][0] = prefix;
                    }
                    injected = true;
                } else if left_idx[k].len() < max_rank && !left_idx[k].contains(&prefix) {
                    left_idx[k].push(prefix);
                    injected = true;
                }
            }
        }
        if let Some(right_idx) = right_idx_to_enrich {
            for k in 2..d {
                let suffix = wp[k..d].to_vec();
                if all_approx_zero && max_rank == 1 {
                    if right_idx[k].is_empty() {
                        right_idx[k].push(suffix);
                    } else {
                        right_idx[k][0] = suffix;
                    }
                    injected = true;
                } else if right_idx[k].len() < max_rank && !right_idx[k].contains(&suffix) {
                    right_idx[k].push(suffix);
                    injected = true;
                }
            }
        }
    }

    let ranks_stable = *prev_ranks == ranks;
    *prev_ranks = ranks.to_vec();

    if half_sweep >= 2 && !injected && ranks_stable && max_change <= tol.max(1e-13) * val_scale {
        return (true, false);
    }

    (false, injected)
}

/// Transforms nodal Chebyshev-Lobatto TT cores into Chebyshev polynomial coefficient cores
/// via mode-2 DCT-I, zero-padding mode-2 up to `target_n = max_degree + 1` when non-uniform
/// per-axis degrees are used.
fn transform_cores_nodal_to_chebyshev<T: Real>(
    nodal_cores: &[Vec<f64>],
    ranks: &[usize],
    dims: &[usize],
    target_n: usize,
) -> Result<Vec<Vec<T>>, ChebyshevTtError> {
    let d = dims.len();
    let mut dct_cache: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut cheb_cores = Vec::with_capacity(d);

    for k in 0..d {
        let r_left = ranks[k];
        let r_right = ranks[k + 1];
        let nk = dims[k];
        let dct = dct_cache.entry(nk).or_insert_with(|| dct_type1_matrix(nk));
        let nodal = &nodal_cores[k];
        let blocks = r_left
            .checked_mul(r_right)
            .ok_or(ChebyshevTtError::DimensionMismatch)?;
        let len = blocks
            .checked_mul(target_n)
            .ok_or(ChebyshevTtError::DimensionMismatch)?;
        std::alloc::Layout::array::<T>(len).map_err(|_| ChebyshevTtError::DimensionMismatch)?;
        let mut coeffs = vec![T::zero(); len];

        for ab in 0..blocks {
            let src_off = ab * nk;
            let dst_off = ab * target_n;
            for c_idx in 0..nk {
                let row = c_idx * nk;
                let mut sum = 0.0_f64;
                for j in 0..nk {
                    sum += dct[row + j] * nodal[src_off + j];
                }
                if !sum.is_finite() {
                    return Err(ChebyshevTtError::InvalidDomain);
                }
                coeffs[dst_off + c_idx] = T::from_f64(sum);
            }
        }
        cheb_cores.push(coeffs);
    }

    Ok(cheb_cores)
}

fn validate_domain_bounds(lower: &[f64], upper: &[f64]) -> Result<(), ChebyshevTtError> {
    if lower.len() != upper.len() {
        return Err(ChebyshevTtError::DimensionMismatch);
    }
    if lower.is_empty() {
        return Err(ChebyshevTtError::InvalidDomain);
    }
    for (&a, &b) in lower.iter().zip(upper) {
        if !a.is_finite() || !b.is_finite() || a >= b {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        let mid = 0.5 * a + 0.5 * b;
        let half = 0.5 * b - 0.5 * a;
        if !mid.is_finite() || !half.is_finite() || half <= 0.0 || !(1.0 / half).is_finite() {
            return Err(ChebyshevTtError::InvalidDomain);
        }
    }
    Ok(())
}

fn tt_contract_left<T: Real>(vec: &[T], mat: &[T], rl: usize, rr: usize) -> Vec<T> {
    let mut out = vec![T::zero(); rr];
    for (alpha, &va) in vec.iter().enumerate().take(rl) {
        let base = alpha * rr;
        for (beta, dst) in out.iter_mut().enumerate().take(rr) {
            *dst += va * mat[base + beta];
        }
    }
    out
}

fn tt_contract_right<T: Real>(mat: &[T], vec: &[T], rl: usize, rr: usize) -> Vec<T> {
    let mut out = vec![T::zero(); rl];
    for (alpha, dst) in out.iter_mut().enumerate().take(rl) {
        let base = alpha * rr;
        let mut acc = T::zero();
        for (beta, &vb) in vec.iter().enumerate().take(rr) {
            acc += mat[base + beta] * vb;
        }
        *dst = acc;
    }
    out
}

fn tt_dot<T: Real>(a: &[T], b: &[T]) -> T {
    let mut acc = T::zero();
    for (&x, &y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

impl<T: Real> ChebyshevTensorTrain<T> {
    /// Constructs a multi-rank Chebyshev-Lobatto TT-Cross approximation on a uniform grid
    /// of `cfg.degree.max(1) + 1` Chebyshev-Lobatto points per axis.
    pub fn from_function<F>(
        lower: &[f64],
        upper: &[f64],
        cfg: &ChebyshevTtConfig,
        f: F,
    ) -> Result<Self, ChebyshevTtError>
    where
        F: Fn(&[f64]) -> f64,
    {
        let deg = cfg.degree.max(1);
        let degrees = vec![deg; lower.len()];
        Self::from_function_with_degrees(lower, upper, &degrees, cfg.max_rank, cfg.tolerance, f)
    }

    /// Constructs a multi-rank Chebyshev-Lobatto TT-Cross approximation on a grid with
    /// per-axis polynomial degrees `degrees[k].max(1)`.
    pub fn from_function_with_degrees<F>(
        lower: &[f64],
        upper: &[f64],
        degrees: &[usize],
        max_rank: usize,
        tolerance: f64,
        f: F,
    ) -> Result<Self, ChebyshevTtError>
    where
        F: Fn(&[f64]) -> f64,
    {
        validate_domain_bounds(lower, upper)?;
        if degrees.len() != lower.len() {
            return Err(ChebyshevTtError::DimensionMismatch);
        }
        if max_rank == 0 {
            return Err(ChebyshevTtError::RankDeficient);
        }
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(ChebyshevTtError::InvalidDomain);
        }

        let d = lower.len();
        let max_degree = degrees.iter().copied().max().unwrap_or(1).max(1);
        let width = max_degree
            .checked_add(1)
            .ok_or(ChebyshevTtError::DimensionMismatch)?;
        // Each distinct width needs a square DCT-I matrix.
        let entries = width
            .checked_mul(width)
            .ok_or(ChebyshevTtError::DimensionMismatch)?;
        std::alloc::Layout::array::<f64>(entries)
            .map_err(|_| ChebyshevTtError::DimensionMismatch)?;
        let dims: Vec<_> = degrees.iter().map(|&deg| deg.max(1) + 1).collect();
        let axis_nodes: Vec<Vec<f64>> = (0..d)
            .map(|k| chebyshev_lobatto_axis_nodes(lower[k], upper[k], dims[k]))
            .collect();

        TapeScope::rollback_on_err(|| {
            let (nodal_cores, ranks) = if d == 1 {
                let n0 = dims[0];
                let mut samples = Vec::with_capacity(n0);
                for &x0 in &axis_nodes[0] {
                    let y = f(&[x0]);
                    if !y.is_finite() {
                        return Err(ChebyshevTtError::InvalidDomain);
                    }
                    samples.push(y);
                }
                (vec![samples], vec![1, 1])
            } else if d == 2 {
                let grid_size = dims[0].saturating_mul(dims[1]);
                if grid_size <= 4096 {
                    build_2d_exact_svd(&axis_nodes, max_rank, tolerance, &f)?
                } else {
                    build_2d_cross(&axis_nodes, max_rank, tolerance, &f)?
                }
            } else {
                build_dmrg_tt_cross(&axis_nodes, max_rank, tolerance, &f)?
            };

            let cores =
                transform_cores_nodal_to_chebyshev::<T>(&nodal_cores, &ranks, &dims, width)?;

            Ok(Self {
                lower: lower.to_vec(),
                upper: upper.to_vec(),
                degree: max_degree,
                ranks,
                cores,
            })
        })
    }

    fn axis_z(&self, axis: usize, x_axis: T) -> T {
        let a = self.lower[axis];
        let b = self.upper[axis];
        let mid = 0.5 * a + 0.5 * b;
        let half = 0.5 * b - 0.5 * a;
        let xv = x_axis.val();
        if xv < a {
            return T::from_f64(-1.0);
        } else if xv > b {
            return T::from_f64(1.0);
        }
        (x_axis - T::from_f64(mid)) / half
    }

    fn validate_structure_and_inputs(&self, x: &[T]) -> Result<usize, ChebyshevTtError> {
        let d = self.lower.len();
        if d == 0
            || x.len() != d
            || self.upper.len() != d
            || self.cores.len() != d
            || self.ranks.len() != d + 1
            || self.ranks[0] != 1
            || self.ranks[d] != 1
        {
            return Err(ChebyshevTtError::DimensionMismatch);
        }
        if self.ranks.contains(&0) {
            return Err(ChebyshevTtError::RankDeficient);
        }
        let n = self
            .degree
            .checked_add(1)
            .ok_or(ChebyshevTtError::DimensionMismatch)?;
        for k in 0..d {
            let expected = self.ranks[k]
                .checked_mul(n)
                .and_then(|v| v.checked_mul(self.ranks[k + 1]))
                .ok_or(ChebyshevTtError::DimensionMismatch)?;
            if self.cores[k].len() != expected {
                return Err(ChebyshevTtError::DimensionMismatch);
            }
        }
        validate_domain_bounds(&self.lower, &self.upper)?;
        if x.iter().any(|v| !v.all_lanes_finite()) {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        if self
            .cores
            .iter()
            .any(|core| core.iter().any(|c| !c.all_lanes_finite()))
        {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        Ok(n)
    }

    /// Evaluates the Chebyshev tensor train at `x` via $O(\sum_k r_k r_{k+1} n)$ contractions.
    pub fn evaluate(&self, x: &[T]) -> Result<T, ChebyshevTtError> {
        TapeScope::rollback_on_err(|| {
            let n = self.validate_structure_and_inputs(x)?;
            let d = x.len();

            let mut v = vec![T::from_f64(1.0)];
            for (k, &xk) in x.iter().enumerate().take(d) {
                let r_left = self.ranks[k];
                let r_right = self.ranks[k + 1];
                let u = self.axis_z(k, xk);
                let basis = eval_chebyshev_basis(u, n);
                let core = &self.cores[k];

                let mut v_next = vec![T::zero(); r_right];
                for (alpha, &va) in v.iter().enumerate().take(r_left) {
                    let row_base = alpha * r_right;
                    for (beta, out) in v_next.iter_mut().enumerate().take(r_right) {
                        let off = (row_base + beta) * n;
                        let mut m_ab = T::zero();
                        for (j, &tj) in basis.iter().enumerate() {
                            m_ab += core[off + j] * tj;
                        }
                        *out += va * m_ab;
                    }
                }
                v = v_next;
            }

            let value = v[0];
            if !value.all_lanes_finite() {
                return Err(ChebyshevTtError::InvalidDomain);
            }
            Ok(value)
        })
    }

    /// Evaluates the value, exact analytical gradient (`delta`), exact analytical diagonal
    /// Gamma (`cross_gamma[i][i]`), and exact analytical off-diagonal cross-Gammas
    /// (`cross_gamma[i][j] = cross_gamma[j][i]`) via prefix/suffix TT contractions.
    pub fn eval_value_delta_gamma(&self, x: &[T]) -> Result<TtGreekReport<T>, ChebyshevTtError> {
        TapeScope::rollback_on_err(|| {
            let n = self.validate_structure_and_inputs(x)?;
            let d = x.len();

            // Step 1: Contract each core along mode-2 with T_j(u_k), s_k T'_j(u_k), s_k^2 T''_j(u_k).
            let mut m0: Vec<Vec<T>> = Vec::with_capacity(d);
            let mut m1: Vec<Vec<T>> = Vec::with_capacity(d);
            let mut m2: Vec<Vec<T>> = Vec::with_capacity(d);

            for (k, &xk) in x.iter().enumerate().take(d) {
                let r_left = self.ranks[k];
                let r_right = self.ranks[k + 1];
                let u = self.axis_z(k, xk);
                let (t_vals, dt_vals, d2t_vals) = eval_chebyshev_basis_with_derivs(u, n);
                let in_bounds = xk.val() >= self.lower[k] && xk.val() <= self.upper[k];
                let half = 0.5 * self.upper[k] - 0.5 * self.lower[k];
                let dz_dx = 1.0 / half;
                let s1 = if in_bounds { dz_dx } else { 0.0 };
                let s2 = if in_bounds { dz_dx * dz_dx } else { 0.0 };

                let core = &self.cores[k];
                let total_ab = r_left * r_right;
                let mut mk0 = vec![T::zero(); total_ab];
                let mut mk1 = vec![T::zero(); total_ab];
                let mut mk2 = vec![T::zero(); total_ab];

                for ab in 0..total_ab {
                    let off = ab * n;
                    let mut c0 = T::zero();
                    let mut c1 = T::zero();
                    let mut c2 = T::zero();
                    for j in 0..n {
                        let g = core[off + j];
                        c0 += g * t_vals[j];
                        c1 += g * dt_vals[j];
                        c2 += g * d2t_vals[j];
                    }
                    mk0[ab] = c0;
                    mk1[ab] = c1 * s1;
                    mk2[ab] = c2 * s2;
                }
                m0.push(mk0);
                m1.push(mk1);
                m2.push(mk2);
            }

            // Step 2: Prefix row vectors L[k] (len ranks[k]) and suffix column vectors R[k] (len ranks[k]).
            let mut left_env: Vec<Vec<T>> = Vec::with_capacity(d + 1);
            left_env.push(vec![T::from_f64(1.0)]);
            for k in 0..d {
                let next = tt_contract_left(&left_env[k], &m0[k], self.ranks[k], self.ranks[k + 1]);
                left_env.push(next);
            }
            let value = left_env[d][0];

            let mut right_env: Vec<Vec<T>> = vec![Vec::new(); d + 1];
            right_env[d] = vec![T::from_f64(1.0)];
            for k in (0..d).rev() {
                right_env[k] =
                    tt_contract_right(&m0[k], &right_env[k + 1], self.ranks[k], self.ranks[k + 1]);
            }

            // Precompute right-derivative vectors q[j] = M'_j * R[j + 1] (len ranks[j]).
            let right_d1: Vec<Vec<T>> = (0..d)
                .map(|j| {
                    tt_contract_right(&m1[j], &right_env[j + 1], self.ranks[j], self.ranks[j + 1])
                })
                .collect();

            // Step 3: Exact analytical Delta and diagonal Gamma.
            let mut delta = vec![T::zero(); d];
            let mut gamma = vec![vec![T::zero(); d]; d];

            for i in 0..d {
                delta[i] = tt_dot(&left_env[i], &right_d1[i]);
                let q2 =
                    tt_contract_right(&m2[i], &right_env[i + 1], self.ranks[i], self.ranks[i + 1]);
                gamma[i][i] = tt_dot(&left_env[i], &q2);
            }

            // Step 4: Exact analytical off-diagonal cross-Gammas for all 0 <= i < j < d.
            for i in 0..d.saturating_sub(1) {
                let mut w =
                    tt_contract_left(&left_env[i], &m1[i], self.ranks[i], self.ranks[i + 1]);

                for j in (i + 1)..d {
                    let g_ij = tt_dot(&w, &right_d1[j]);
                    gamma[i][j] = g_ij;
                    gamma[j][i] = g_ij;

                    if j + 1 < d {
                        w = tt_contract_left(&w, &m0[j], self.ranks[j], self.ranks[j + 1]);
                    }
                }
            }

            if !value.all_lanes_finite()
                || delta.iter().any(|v| !v.all_lanes_finite())
                || gamma.iter().flatten().any(|v| !v.all_lanes_finite())
            {
                return Err(ChebyshevTtError::InvalidDomain);
            }

            Ok(TtGreekReport {
                value,
                delta,
                cross_gamma: gamma,
            })
        })
    }
}

impl ChebyshevTensorTrain<f64> {
    /// Converts a trained `f64` Chebyshev tensor train to any `ql_ad::Real` scalar type
    /// (`Dual`, `Dual2`, `TapeVar`, etc.) without rebuilding the TT-Cross decomposition.
    pub fn to_scalar<U: Real>(&self) -> ChebyshevTensorTrain<U> {
        ChebyshevTensorTrain {
            lower: self.lower.clone(),
            upper: self.upper.clone(),
            degree: self.degree,
            ranks: self.ranks.clone(),
            cores: self
                .cores
                .iter()
                .map(|core| core.iter().map(|&c| U::from_f64(c)).collect())
                .collect(),
        }
    }

    fn axis_z_generic<U: Real>(&self, axis: usize, x_axis: U) -> U {
        let a = self.lower[axis];
        let b = self.upper[axis];
        let mid = 0.5 * a + 0.5 * b;
        let half = 0.5 * b - 0.5 * a;
        let xv = x_axis.val();
        if xv < a {
            return U::from_f64(-1.0);
        } else if xv > b {
            return U::from_f64(1.0);
        }
        (x_axis - U::from_f64(mid)) / half
    }

    fn validate_structure_and_inputs_generic<U: Real>(
        &self,
        x: &[U],
    ) -> Result<usize, ChebyshevTtError> {
        let d = self.lower.len();
        if d == 0
            || x.len() != d
            || self.upper.len() != d
            || self.cores.len() != d
            || self.ranks.len() != d + 1
            || self.ranks[0] != 1
            || self.ranks[d] != 1
        {
            return Err(ChebyshevTtError::DimensionMismatch);
        }
        if self.ranks.contains(&0) {
            return Err(ChebyshevTtError::RankDeficient);
        }
        let n = self
            .degree
            .checked_add(1)
            .ok_or(ChebyshevTtError::DimensionMismatch)?;
        for k in 0..d {
            let expected = self.ranks[k]
                .checked_mul(n)
                .and_then(|v| v.checked_mul(self.ranks[k + 1]))
                .ok_or(ChebyshevTtError::DimensionMismatch)?;
            if self.cores[k].len() != expected {
                return Err(ChebyshevTtError::DimensionMismatch);
            }
        }
        validate_domain_bounds(&self.lower, &self.upper)?;
        if x.iter().any(|v| !v.all_lanes_finite()) {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        if self
            .cores
            .iter()
            .any(|core| core.iter().any(|c| !c.is_finite()))
        {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        Ok(n)
    }

    /// Evaluates an `f64`-trained tensor train directly at a generic `<U: Real>` point
    /// by contracting `f64` cores directly against `<U>` Chebyshev basis vectors without
    /// cloning cores into `Vec<Vec<U>>`.
    pub fn evaluate_generic<U: Real>(&self, x: &[U]) -> Result<U, ChebyshevTtError> {
        TapeScope::rollback_on_err(|| {
            let n = self.validate_structure_and_inputs_generic(x)?;
            let d = x.len();

            let mut v = vec![U::from_f64(1.0)];
            for (k, &xk) in x.iter().enumerate().take(d) {
                let r_left = self.ranks[k];
                let r_right = self.ranks[k + 1];
                let u = self.axis_z_generic(k, xk);
                let basis = eval_chebyshev_basis(u, n);
                let core = &self.cores[k];

                let mut v_next = vec![U::zero(); r_right];
                for (alpha, &va) in v.iter().enumerate().take(r_left) {
                    let row_base = alpha * r_right;
                    for (beta, out) in v_next.iter_mut().enumerate().take(r_right) {
                        let off = (row_base + beta) * n;
                        let mut m_ab = U::zero();
                        for (j, &tj) in basis.iter().enumerate() {
                            m_ab += tj * core[off + j];
                        }
                        *out += va * m_ab;
                    }
                }
                v = v_next;
            }

            let value = v[0];
            if !value.all_lanes_finite() {
                return Err(ChebyshevTtError::InvalidDomain);
            }
            Ok(value)
        })
    }

    /// Evaluates value, delta, and full cross-Gamma matrix of an `f64`-trained tensor train
    /// directly at a generic `<U: Real>` point without cloning cores into `Vec<Vec<U>>`.
    pub fn eval_value_delta_gamma_generic<U: Real>(
        &self,
        x: &[U],
    ) -> Result<TtGreekReport<U>, ChebyshevTtError> {
        TapeScope::rollback_on_err(|| {
            let n = self.validate_structure_and_inputs_generic(x)?;
            let d = x.len();

            let mut m0: Vec<Vec<U>> = Vec::with_capacity(d);
            let mut m1: Vec<Vec<U>> = Vec::with_capacity(d);
            let mut m2: Vec<Vec<U>> = Vec::with_capacity(d);

            for (k, &xk) in x.iter().enumerate().take(d) {
                let r_left = self.ranks[k];
                let r_right = self.ranks[k + 1];
                let u = self.axis_z_generic(k, xk);
                let (t_vals, dt_vals, d2t_vals) = eval_chebyshev_basis_with_derivs(u, n);
                let in_bounds = xk.val() >= self.lower[k] && xk.val() <= self.upper[k];
                let half = 0.5 * self.upper[k] - 0.5 * self.lower[k];
                let dz_dx = 1.0 / half;
                let s1 = if in_bounds { dz_dx } else { 0.0 };
                let s2 = if in_bounds { dz_dx * dz_dx } else { 0.0 };

                let core = &self.cores[k];
                let total_ab = r_left * r_right;
                let mut mk0 = vec![U::zero(); total_ab];
                let mut mk1 = vec![U::zero(); total_ab];
                let mut mk2 = vec![U::zero(); total_ab];

                for ab in 0..total_ab {
                    let off = ab * n;
                    let mut c0 = U::zero();
                    let mut c1 = U::zero();
                    let mut c2 = U::zero();
                    for j in 0..n {
                        let g = core[off + j];
                        c0 += t_vals[j] * g;
                        c1 += dt_vals[j] * g;
                        c2 += d2t_vals[j] * g;
                    }
                    mk0[ab] = c0;
                    mk1[ab] = c1 * s1;
                    mk2[ab] = c2 * s2;
                }
                m0.push(mk0);
                m1.push(mk1);
                m2.push(mk2);
            }

            let mut left_env: Vec<Vec<U>> = Vec::with_capacity(d + 1);
            left_env.push(vec![U::from_f64(1.0)]);
            for k in 0..d {
                let next = tt_contract_left(&left_env[k], &m0[k], self.ranks[k], self.ranks[k + 1]);
                left_env.push(next);
            }
            let value = left_env[d][0];

            let mut right_env: Vec<Vec<U>> = vec![Vec::new(); d + 1];
            right_env[d] = vec![U::from_f64(1.0)];
            for k in (0..d).rev() {
                right_env[k] =
                    tt_contract_right(&m0[k], &right_env[k + 1], self.ranks[k], self.ranks[k + 1]);
            }

            let right_d1: Vec<Vec<U>> = (0..d)
                .map(|j| {
                    tt_contract_right(&m1[j], &right_env[j + 1], self.ranks[j], self.ranks[j + 1])
                })
                .collect();

            let mut delta = vec![U::zero(); d];
            let mut gamma = vec![vec![U::zero(); d]; d];

            for i in 0..d {
                delta[i] = tt_dot(&left_env[i], &right_d1[i]);
                let q2 =
                    tt_contract_right(&m2[i], &right_env[i + 1], self.ranks[i], self.ranks[i + 1]);
                gamma[i][i] = tt_dot(&left_env[i], &q2);
            }

            for i in 0..d.saturating_sub(1) {
                let mut w =
                    tt_contract_left(&left_env[i], &m1[i], self.ranks[i], self.ranks[i + 1]);

                for j in (i + 1)..d {
                    let g_ij = tt_dot(&w, &right_d1[j]);
                    gamma[i][j] = g_ij;
                    gamma[j][i] = g_ij;

                    if j + 1 < d {
                        w = tt_contract_left(&w, &m0[j], self.ranks[j], self.ranks[j + 1]);
                    }
                }
            }

            if !value.all_lanes_finite()
                || delta.iter().any(|v| !v.all_lanes_finite())
                || gamma.iter().flatten().any(|v| !v.all_lanes_finite())
            {
                return Err(ChebyshevTtError::InvalidDomain);
            }

            Ok(TtGreekReport {
                value,
                delta,
                cross_gamma: gamma,
            })
        })
    }
}
