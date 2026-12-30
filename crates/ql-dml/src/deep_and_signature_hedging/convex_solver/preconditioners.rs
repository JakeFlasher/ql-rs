use super::objectives::{ConvexSignatureProblem, MatrixFreeEval, OceHessOp, PathLossEval};
use super::{
    MAX_BLOCK_TRIDIAG_DIM, MAX_WOODBURY_RANK, add_sym_mat_outer_lower, dot_slice, inf_norm,
    mirror_lower_to_upper,
};
use crate::deep_and_signature_hedging::{
    DeepHedgingError, OceRiskMeasure, SignaturePolicyMode, block_off_len,
    evaluate_oce_risk_and_weights, soft_exceedance_curvature,
};
use nalgebra::{DMatrix, DVector, DVectorView, SVector};
use std::ops::{Div, Mul, SubAssign};

const SCHUR_PANEL: usize = 32;
const PANEL_WIDTH: usize = 8;
type PanelRow = SVector<f64, PANEL_WIDTH>;

fn factor_spd_block(
    mat: &mut DMatrix<f64>,
    use_full: bool,
    init_jitter: f64,
) -> (DMatrix<f64>, bool) {
    let len = mat.nrows();
    if !use_full || len <= 1 {
        let mut had_floor = false;
        let l = DMatrix::from_diagonal(&DVector::from_fn(len, |a, _| {
            let v = mat[(a, a)];
            if !v.is_finite() || v < 1e-12 {
                had_floor = true;
                1e-6
            } else {
                v.sqrt()
            }
        }));
        return (l, had_floor);
    }
    let mut had_floor = false;
    let diag_scale: Vec<f64> = (0..len)
        .map(|a| {
            let v = mat[(a, a)];
            if !v.is_finite() || v <= 1e-12 {
                had_floor = true;
                1e-6
            } else {
                v.sqrt()
            }
        })
        .collect();
    let mut scaled = DMatrix::<f64>::zeros(len, len);
    for r in 0..len {
        scaled[(r, r)] = 1.0;
        for c in (r + 1)..len {
            let v = 0.5 * (mat[(r, c)] + mat[(c, r)]) / (diag_scale[r] * diag_scale[c]);
            scaled[(r, c)] = v;
            scaled[(c, r)] = v;
        }
    }
    let mut jitter = 0.0_f64;
    for attempt in 0..10 {
        let mut m_try = scaled.clone();
        if jitter > 0.0 {
            for a in 0..len {
                m_try[(a, a)] += jitter;
            }
        }
        if let Some(ch) = m_try.cholesky() {
            let mut l = ch.unpack();
            if l.iter().all(|v| v.is_finite()) && (0..len).all(|a| l[(a, a)] > 0.0) {
                for r in 0..len {
                    let sr = diag_scale[r];
                    for c in 0..=r {
                        l[(r, c)] *= sr;
                    }
                }
                return (l, had_floor || jitter > 0.0);
            }
        }
        jitter = if attempt == 0 {
            init_jitter
        } else {
            jitter * 10.0
        };
    }
    let l = DMatrix::from_diagonal(&DVector::from_fn(len, |a, _| mat[(a, a)].max(1e-12).sqrt()));
    (l, true)
}

// Wide bases use one contiguous diagonal instead of one 1×1 matrix per coordinate.
enum Factors<B> {
    Diagonal(Vec<f64>),
    Blocks(Vec<B>),
}

pub(super) struct BlockPreconditioner {
    factors: Factors<(usize, usize, DMatrix<f64>)>,
    pub(super) min_grad_scale: f64,
}

impl BlockPreconditioner {
    pub(super) fn x_to_y(&self, x: &[f64]) -> Vec<f64> {
        let blocks = match &self.factors {
            Factors::Diagonal(diag) => {
                return diag.iter().zip(x).map(|(&s, &v)| 0.0 + s * v).collect();
            }
            Factors::Blocks(blocks) => blocks,
        };
        let mut y = vec![0.0_f64; x.len()];
        for (off, len, l) in blocks {
            for r in 0..*len {
                let mut acc = 0.0;
                for c in r..*len {
                    acc += l[(c, r)] * x[off + c];
                }
                y[off + r] = acc;
            }
        }
        y
    }

    pub(super) fn y_to_x(&self, y: &[f64], x: &mut [f64]) {
        let blocks = match &self.factors {
            Factors::Diagonal(diag) => return divide_by_diagonal(y, diag, x),
            Factors::Blocks(blocks) => blocks,
        };
        for (off, len, l) in blocks {
            for r in (0..*len).rev() {
                let mut acc = y[off + r];
                for c in (r + 1)..*len {
                    acc -= l[(c, r)] * x[off + c];
                }
                x[off + r] = acc / l[(r, r)];
            }
        }
    }

    pub(super) fn gx_to_gy(&self, gx: &[f64], gy: &mut [f64]) {
        let blocks = match &self.factors {
            Factors::Diagonal(diag) => return divide_by_diagonal(gx, diag, gy),
            Factors::Blocks(blocks) => blocks,
        };
        for (off, len, l) in blocks {
            for r in 0..*len {
                let mut acc = gx[off + r];
                for c in 0..r {
                    acc -= l[(r, c)] * gy[off + c];
                }
                gy[off + r] = acc / l[(r, r)];
            }
        }
    }
}

fn divide_by_diagonal(rhs: &[f64], diag: &[f64], out: &mut [f64]) {
    for ((x, &s), &v) in out.iter_mut().zip(diag).zip(rhs) {
        *x = v / s;
    }
}

struct BlockTridiagChain {
    blocks: Vec<(usize, usize)>,
    diag_l: Vec<DMatrix<f64>>,
    sub_e: Vec<DMatrix<f64>>,
}

struct BlockTridiagPreconditioner {
    factors: Factors<BlockTridiagChain>,
    is_exact_pathwise: bool,
}

struct WoodburySchur {
    v_mat: DMatrix<f64>,
    diag: Vec<f64>,
    chol: nalgebra::Cholesky<f64, nalgebra::Dyn>,
    max_diag: f64,
}

impl BlockTridiagPreconditioner {
    fn chains_or_solve_diagonal<T: Copy + Div<f64, Output = T>>(
        &self,
        out: &mut [T],
    ) -> &[BlockTridiagChain] {
        match &self.factors {
            Factors::Blocks(chains) => chains,
            Factors::Diagonal(diag) => {
                for (x, &s) in out.iter_mut().zip(diag) {
                    *x = *x / s;
                }
                &[]
            }
        }
    }

    fn solve_l_in_place<T: Copy + SubAssign + Div<f64, Output = T>>(&self, out: &mut [T])
    where
        f64: Mul<T, Output = T>,
    {
        for chain in self.chains_or_solve_diagonal(out) {
            let n_b = chain.blocks.len();
            for k in 0..n_b {
                let (off, len) = chain.blocks[k];
                let l_k = &chain.diag_l[k];
                for r in 0..len {
                    let mut acc = out[off + r];
                    if k > 0 {
                        let (prev_off, prev_len) = chain.blocks[k - 1];
                        let e_k = &chain.sub_e[k - 1];
                        for c in 0..prev_len {
                            acc -= e_k[(r, c)] * out[prev_off + c];
                        }
                    }
                    for c in 0..r {
                        acc -= l_k[(r, c)] * out[off + c];
                    }
                    out[off + r] = acc / l_k[(r, r)];
                }
            }
        }
    }

    fn solve_lt_in_place<T: Copy + SubAssign + Div<f64, Output = T>>(&self, out: &mut [T])
    where
        f64: Mul<T, Output = T>,
    {
        for chain in self.chains_or_solve_diagonal(out) {
            let n_b = chain.blocks.len();
            for k in (0..n_b).rev() {
                let (off, len) = chain.blocks[k];
                let l_k = &chain.diag_l[k];
                for r in (0..len).rev() {
                    let mut acc = out[off + r];
                    if k + 1 < n_b {
                        let (next_off, next_len) = chain.blocks[k + 1];
                        let e_next = &chain.sub_e[k];
                        for row in 0..next_len {
                            acc -= e_next[(row, r)] * out[next_off + row];
                        }
                    }
                    for c in (r + 1)..len {
                        acc -= l_k[(c, r)] * out[off + c];
                    }
                    out[off + r] = acc / l_k[(r, r)];
                }
            }
        }
    }

    fn solve_l(&self, rhs: &[f64], out: &mut [f64]) {
        out.copy_from_slice(rhs);
        self.solve_l_in_place(out);
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        self.solve_l(rhs, out);
        self.solve_lt_in_place(out);
    }

    // Pack independent right-hand sides across lanes, preserving the scalar recurrence.
    fn solve_panel(&self, cols: &mut [f64], rows: &mut [PanelRow], backsolve: bool) {
        let n = rows.len();
        for (i, col) in cols.chunks_exact(n).enumerate() {
            for (row, &v) in rows.iter_mut().zip(col) {
                row[i] = v;
            }
        }
        self.solve_l_in_place(rows);
        if backsolve {
            self.solve_lt_in_place(rows);
        }
        for (i, col) in cols.chunks_exact_mut(n).enumerate() {
            for (row, v) in rows.iter().zip(col) {
                *v = row[i];
            }
        }
    }

    // Factor I + Uᵀ M₀⁻¹ U. Reject oversized diagonals before committing to the Gram product.
    fn woodbury_schur(&self, u_mat: &DMatrix<f64>) -> Option<WoodburySchur> {
        let (p_dim, k) = u_mat.shape();
        let mut v_mat = u_mat.clone();
        let mut max_diag = 1.0_f64;
        let mut rows = vec![PanelRow::zeros(); p_dim];
        let mut u_cols = u_mat.column_iter();
        for cols in v_mat.as_mut_slice().chunks_mut(p_dim * PANEL_WIDTH) {
            self.solve_panel(cols, &mut rows, true);
            for (v, u) in cols.chunks_exact(p_dim).zip(u_cols.by_ref()) {
                let diag = 1.0 + dot_slice(u.as_slice(), v);
                if !diag.is_finite() || diag > 1e12 {
                    return None;
                }
                max_diag = max_diag.max(diag);
            }
        }

        // Reuse a panel of V in cache without changing nalgebra's dot order.
        let mut schur = DMatrix::zeros(k, k);
        for j in (0..k).step_by(SCHUR_PANEL) {
            let n = (k - j).min(SCHUR_PANEL);
            u_mat.tr_mul_to(&v_mat.columns(j, n), &mut schur.columns_mut(j, n));
        }
        let diag: Vec<_> = (0..k)
            .map(|i| (schur[(i, i)] + 1.0).abs().max(1e-12).sqrt())
            .collect();
        // Cholesky reads only the lower triangle. Retain the original symmetric average.
        for i in 0..k {
            schur[(i, i)] = ((schur[(i, i)] + 1.0) / diag[i]) / diag[i];
            for j in i + 1..k {
                let sym = 0.5 * (schur[(i, j)] + schur[(j, i)]);
                schur[(j, i)] = (sym / diag[i]) / diag[j];
            }
        }
        Some(WoodburySchur {
            v_mat,
            diag,
            chol: schur.cholesky()?,
            max_diag,
        })
    }
}

enum WhitenedBasis {
    None,
    Svd {
        q_mat: DMatrix<f64>,
        inv_1p_s2: Vec<f64>,
    },
    FactoredSvd {
        q0: DMatrix<f64>,
        u_r: DMatrix<f64>,
        inv_1p_s2: Vec<f64>,
    },
    FactoredQr {
        q0: DMatrix<f64>,
        r_b: DMatrix<f64>,
    },
}

struct WhitenedLowRankFactor {
    basis: WhitenedBasis,
}

impl WhitenedLowRankFactor {
    pub(super) fn build(
        p_dim: usize,
        u_cols: &[Vec<f64>],
        mut solve_l: impl FnMut(&[f64], &mut [f64]),
    ) -> Option<Self> {
        let mut u_tilde = DMatrix::<f64>::zeros(p_dim, u_cols.len());
        for (u, mut col) in u_cols.iter().zip(u_tilde.column_iter_mut()) {
            solve_l(u, col.as_mut_slice());
        }
        Self::from_whitened_matrix(u_tilde)
    }

    fn build_from_mat(mut u_tilde: DMatrix<f64>, m0: &BlockTridiagPreconditioner) -> Option<Self> {
        let p_dim = u_tilde.nrows();
        let mut rows = vec![PanelRow::zeros(); p_dim];
        for cols in u_tilde.as_mut_slice().chunks_mut(p_dim * PANEL_WIDTH) {
            m0.solve_panel(cols, &mut rows, false);
        }
        Self::from_whitened_matrix(u_tilde)
    }

    fn from_whitened_matrix(mut u_tilde: DMatrix<f64>) -> Option<Self> {
        let (p_dim, k) = u_tilde.shape();
        if !u_tilde.iter().all(|v| v.is_finite()) {
            return None;
        }
        let max_abs = inf_norm(u_tilde.as_slice());
        if max_abs == 0.0 {
            return Some(Self {
                basis: WhitenedBasis::None,
            });
        }
        let inv_from_sv = |sv: &DVector<f64>| -> Vec<f64> {
            sv.iter()
                .map(|&s| {
                    let sigma = s * max_abs;
                    if !sigma.is_finite() || sigma > 1e150 {
                        0.0
                    } else if sigma > 1.0 {
                        let inv = 1.0 / sigma;
                        (inv * inv) / (1.0 + inv * inv)
                    } else {
                        1.0 / (1.0 + sigma * sigma)
                    }
                })
                .collect()
        };
        // Repeated paths can stall implicit-shift SVD. Keep its default precision and
        // let the caller use the existing fallback if the iteration budget runs out.
        let svd_iters = k.saturating_mul(64);
        if k > 96 && p_dim >= 2 * k {
            let qr = u_tilde.qr();
            let q0 = qr.q();
            let mut r0 = qr.r();
            // The augmented QR retains the identity on rank-deficient updates.
            // R_B^T R_B = [R_0^T; I]^T [R_0^T; I] = I + R_0 R_0^T.
            if max_abs <= 1e11 {
                let mut aug = DMatrix::<f64>::zeros(2 * k, k);
                for r in 0..k {
                    for c in r..k {
                        aug[(c, r)] = r0[(r, c)];
                    }
                    aug[(k + r, r)] = 1.0;
                }
                let r_b = aug.qr().r();
                if r_b.iter().all(|v| v.is_finite()) && (0..k).all(|i| r_b[(i, i)].abs() > 1e-15) {
                    return Some(Self {
                        basis: WhitenedBasis::FactoredQr { q0, r_b },
                    });
                }
            }
            r0 /= max_abs;
            let svd = r0.try_svd(true, false, 5.0 * f64::EPSILON, svd_iters)?;
            let u_r = svd.u?;
            let inv_1p_s2 = inv_from_sv(&svd.singular_values);
            Some(Self {
                basis: WhitenedBasis::FactoredSvd { q0, u_r, inv_1p_s2 },
            })
        } else {
            u_tilde /= max_abs;
            let svd = u_tilde.try_svd(true, false, 5.0 * f64::EPSILON, svd_iters)?;
            let q_mat = svd.u?;
            let inv_1p_s2 = inv_from_sv(&svd.singular_values);
            Some(Self {
                basis: WhitenedBasis::Svd { q_mat, inv_1p_s2 },
            })
        }
    }

    /// Applies `out = (L_0 L_0^T + U U^T)^{-1} rhs` and returns `rhs^T out >= 0`.
    pub(super) fn apply(
        &self,
        rhs: &[f64],
        mut solve_l: impl FnMut(&[f64], &mut [f64]),
        mut solve_lt_in_place: impl FnMut(&mut [f64]),
        out: &mut [f64],
    ) -> Option<f64> {
        solve_l(rhs, out);
        if !out.iter().all(|v| v.is_finite()) {
            return None;
        }
        let quad = match &self.basis {
            WhitenedBasis::None => dot_slice(out, out),
            WhitenedBasis::Svd { q_mat, inv_1p_s2 } => {
                let r_rank = inv_1p_s2.len();
                let mut out_dv = DVector::from_column_slice(out);
                let mut c = DVector::<f64>::zeros(r_rank);
                for _ in 0..2 {
                    let d = q_mat.tr_mul(&out_dv);
                    c += &d;
                    out_dv -= q_mat * &d;
                }
                let mut quad_acc = out_dv.dot(&out_dv);
                let mut coeff = DVector::<f64>::zeros(r_rank);
                for i in 0..r_rank {
                    let ci = c[i];
                    let inv_val = inv_1p_s2[i];
                    quad_acc += ci * ci * inv_val;
                    coeff[i] = ci * inv_val;
                }
                out_dv += q_mat * &coeff;
                out.copy_from_slice(out_dv.as_slice());
                quad_acc
            }
            WhitenedBasis::FactoredSvd { q0, u_r, inv_1p_s2 } => {
                let k = q0.ncols();
                let r_rank = inv_1p_s2.len();
                let mut out_dv = DVector::from_column_slice(out);
                let mut c0 = DVector::<f64>::zeros(k);
                for _ in 0..2 {
                    let d = q0.tr_mul(&out_dv);
                    c0 += &d;
                    out_dv -= q0 * &d;
                }
                let c = u_r.tr_mul(&c0);
                let mut quad_acc = out_dv.dot(&out_dv);
                let mut coeff_r = DVector::<f64>::zeros(r_rank);
                for i in 0..r_rank {
                    let ci = c[i];
                    let inv_val = inv_1p_s2[i];
                    quad_acc += ci * ci * inv_val;
                    coeff_r[i] = ci * inv_val;
                }
                let coeff_0 = u_r * &coeff_r;
                out_dv += q0 * &coeff_0;
                out.copy_from_slice(out_dv.as_slice());
                quad_acc
            }
            WhitenedBasis::FactoredQr { q0, r_b } => {
                let k = q0.ncols();
                let mut out_dv = DVector::from_column_slice(out);
                let mut c0 = DVector::<f64>::zeros(k);
                for _ in 0..2 {
                    let d = q0.tr_mul(&out_dv);
                    c0 += &d;
                    out_dv -= q0 * &d;
                }
                // Solve R_B^T y = c0 (R_B upper triangular).
                let mut y = vec![0.0_f64; k];
                for i in 0..k {
                    let mut acc = c0[i];
                    for j in 0..i {
                        acc -= r_b[(j, i)] * y[j];
                    }
                    y[i] = acc / r_b[(i, i)];
                }
                let quad_acc = out_dv.dot(&out_dv) + dot_slice(&y, &y);
                // Solve R_B x = y.
                let mut x = DVector::<f64>::zeros(k);
                for i in (0..k).rev() {
                    let mut acc = y[i];
                    for j in (i + 1)..k {
                        acc -= r_b[(i, j)] * x[j];
                    }
                    x[i] = acc / r_b[(i, i)];
                }
                out_dv += q0 * &x;
                out.copy_from_slice(out_dv.as_slice());
                quad_acc
            }
        };
        solve_lt_in_place(out);
        if !quad.is_finite() || !out.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(quad)
    }
}

/// Backward-stable solver for $(L_0 L_0^T + U U^T) s = -g$ without forming $U U^T$ or
/// $U^T (L_0 L_0^T)^{-1} U$, returning `(s, exact_dec_sq)` where `exact_dec_sq = g^T H^{-1} g >= 0`.
fn solve_whitened_low_rank_spd(
    p_dim: usize,
    rhs_grad: &[f64],
    u_cols: &[Vec<f64>],
    mut solve_l: impl FnMut(&[f64], &mut [f64]),
    solve_lt_in_place: impl FnMut(&mut [f64]),
) -> Option<(Vec<f64>, f64)> {
    let factor = WhitenedLowRankFactor::build(p_dim, u_cols, &mut solve_l)?;
    let mut out = vec![0.0_f64; p_dim];
    let exact_dec_sq = factor.apply(rhs_grad, solve_l, solve_lt_in_place, &mut out)?;
    for v in &mut out {
        *v = -*v;
    }
    Some((out, exact_dec_sq))
}

// A rank-deficient update can leave a poor SVD solve even if H₀ needed no jitter.
// Check the original Newton equation, scaling both norms to avoid overflow.
fn reliable_dense_step(grad: &[f64], step: &[f64], h_step: &[f64]) -> bool {
    let dd = dot_slice(grad, step);
    if !dd.is_finite() || dd >= 0.0 {
        return false;
    }
    let scale = inf_norm(grad);
    let mut norm_sq = 0.0;
    let mut residual_sq = 0.0;
    for (&g, &hs) in grad.iter().zip(h_step) {
        norm_sq += (g / scale).powi(2);
        residual_sq += ((hs + g) / scale).powi(2);
    }
    residual_sq.sqrt() <= 1e-2 * norm_sq.sqrt()
}

fn solve_dense_h0_whitened_low_rank(
    h0: &DMatrix<f64>,
    rhs_grad: &[f64],
    u_cols: &[Vec<f64>],
) -> Option<(Vec<f64>, f64, bool)> {
    let p_dim = rhs_grad.len();
    if p_dim == 0 || !h0.iter().all(|v| v.is_finite()) || !rhs_grad.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut diag_scale = Vec::with_capacity(p_dim);
    for i in 0..p_dim {
        let d = h0[(i, i)];
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        diag_scale.push(d.sqrt());
    }
    let mut h0_scaled = DMatrix::<f64>::zeros(p_dim, p_dim);
    for i in 0..p_dim {
        for j in i..p_dim {
            let v = (h0[(i, j)] / diag_scale[i]) / diag_scale[j];
            if !v.is_finite() {
                return None;
            }
            h0_scaled[(i, j)] = v;
            h0_scaled[(j, i)] = v;
        }
    }
    let (chol, had_jitter) = if let Some(ch) = h0_scaled.clone().cholesky() {
        (ch, false)
    } else {
        let mut jittered = h0_scaled;
        for i in 0..p_dim {
            jittered[(i, i)] += 1e-14;
        }
        (jittered.cholesky()?, true)
    };
    let l_hat = chol.unpack();
    let solve_l = |rhs: &[f64], out: &mut [f64]| {
        for r in 0..p_dim {
            let mut acc = rhs[r] / diag_scale[r];
            for c in 0..r {
                acc -= l_hat[(r, c)] * out[c];
            }
            out[r] = acc / l_hat[(r, r)];
        }
    };
    let solve_lt_in_place = |x: &mut [f64]| {
        for r in (0..p_dim).rev() {
            let mut acc = x[r];
            for c in (r + 1)..p_dim {
                acc -= l_hat[(c, r)] * x[c];
            }
            x[r] = acc / l_hat[(r, r)];
        }
        for r in 0..p_dim {
            x[r] /= diag_scale[r];
        }
    };
    let (s, dec_sq) =
        solve_whitened_low_rank_spd(p_dim, rhs_grad, u_cols, solve_l, solve_lt_in_place)?;
    Some((s, dec_sq, had_jitter))
}

impl ConvexSignatureProblem<'_> {
    pub(super) fn build_lbfgs_preconditioner(
        &self,
        theta: &[f64],
        eps_override: Option<f64>,
        smooth_cvar_override: Option<(f64, f64, f64)>,
    ) -> Result<BlockPreconditioner, DeepHedgingError> {
        let eps_cur = eps_override.unwrap_or(self.config.friction.smoothing_eps);
        let eps_safe = eps_cur.max(1e-5);
        let mf = if let Some((alpha, eta, _)) = smooth_cvar_override {
            self.eval_matrix_free_reduced_cvar(theta, alpha, eta, Some(eps_safe))?
        } else {
            self.eval_matrix_free_convex(theta, Some(eps_safe))?
        };
        let use_full = self.feature_dim <= MAX_BLOCK_TRIDIAG_DIM;
        let reg = self.config.ridge_lambda;

        let mut min_grad_scale = f64::INFINITY;
        let factors = if !use_full {
            let diag = self.diagonal_factor(&mf.eval, &mf.a_w, Some(&mf.oce_op));
            for &s in &diag {
                min_grad_scale = min_grad_scale.min(1.0 / s);
            }
            Factors::Diagonal(diag)
        } else {
            let mut blocks = Vec::new();
            let chain_blocks = self.build_chain_layout(false);
            let mut diag_mats: Vec<Vec<DMatrix<f64>>> = chain_blocks
                .iter()
                .map(|blks| {
                    blks.iter()
                        .map(|&(_, len)| DMatrix::from_diagonal_element(len, len, reg))
                        .collect()
                })
                .collect();
            self.accumulate_pathwise_into_chains(&mf.eval, &mf.a_w, false, &mut diag_mats, None);
            self.accumulate_oce_diag_blocks(&mf.eval, &mf.oce_op, &chain_blocks, &mut diag_mats);
            if let Some((_, _, loss_scale)) = smooth_cvar_override {
                let floor_wt = (1.0 / (self.n_paths as f64)) / loss_scale.max(1.0);
                for gp in &mf.eval.g_paths {
                    for (c_idx, blks) in chain_blocks.iter().enumerate() {
                        for (k, &(off, len)) in blks.iter().enumerate() {
                            add_sym_mat_outer_lower(
                                &mut diag_mats[c_idx][k],
                                0,
                                0,
                                &gp[off..off + len],
                                floor_wt,
                            );
                        }
                    }
                }
            }
            for (c_idx, blks) in chain_blocks.iter().enumerate() {
                for (k, &(off, len)) in blks.iter().enumerate() {
                    mirror_lower_to_upper(&mut diag_mats[c_idx][k], len);
                    let (l_factor, _) = factor_spd_block(&mut diag_mats[c_idx][k], len > 1, 1e-10);
                    let l_inf = (0..len)
                        .map(|r| (0..=r).map(|c| l_factor[(r, c)].abs()).sum::<f64>())
                        .fold(0.0_f64, f64::max);
                    if l_inf.is_finite() && l_inf > 0.0 {
                        min_grad_scale = min_grad_scale.min(1.0 / l_inf);
                    }
                    blocks.push((off, len, l_factor));
                }
            }
            Factors::Blocks(blocks)
        };
        Ok(BlockPreconditioner {
            factors,
            min_grad_scale: if min_grad_scale.is_finite() && min_grad_scale > 0.0 {
                min_grad_scale
            } else {
                1.0
            },
        })
    }

    fn diagonal_factor(
        &self,
        eval: &PathLossEval,
        a_w: &[f64],
        oce_op: Option<&OceHessOp>,
    ) -> Vec<f64> {
        let (p_dim, d, m, f_dim) = (
            self.theta_dim,
            self.asset_dim,
            self.n_steps,
            self.feature_dim,
        );
        let fric = &self.config.friction;
        let term_liq = fric.terminal_liquidation;
        let limits = fric.position_limits.as_deref();
        let mut diag = vec![self.config.ridge_lambda; p_dim];
        let mut dphi = vec![0.0_f64; f_dim];

        for (p, &a_p) in a_w.iter().enumerate() {
            let a_spd = a_p.abs();
            if a_spd == 0.0 {
                continue;
            }
            let pd2 = &eval.d_tridiag[p];
            match self.policy_mode {
                SignaturePolicyMode::TimeIndexed => {
                    for k in 0..m {
                        let phi_k = if k == 0 {
                            &[1.0][..]
                        } else {
                            &self.features[p][k][..]
                        };
                        for i in 0..d {
                            let (off, _) = block_off_len(self.policy_mode, k, i, d, f_dim);
                            let mut c_val = pd2[k * d * d + i * d + i];
                            if k + 1 < m || term_liq {
                                c_val += pd2[(k + 1) * d * d + i * d + i];
                            }
                            if limits.is_some() {
                                c_val += eval.box_curv[p][k * d + i];
                            }
                            let s = a_spd * c_val;
                            for (a, &pa) in phi_k.iter().enumerate() {
                                diag[off + a] += s * pa * pa;
                            }
                        }
                    }
                }
                SignaturePolicyMode::SharedWeights => {
                    for k in 0..=m {
                        if k == m && !term_liq {
                            continue;
                        }
                        for j in 0..f_dim {
                            let cur = if k < m { self.features[p][k][j] } else { 0.0 };
                            let prev = if k > 0 {
                                self.features[p][k - 1][j]
                            } else {
                                0.0
                            };
                            dphi[j] = cur - prev;
                        }
                        for i in 0..d {
                            let s = a_spd * pd2[k * d * d + i * d + i];
                            for (a, &pa) in dphi.iter().enumerate() {
                                diag[i * f_dim + a] += s * pa * pa;
                            }
                        }
                    }
                    if limits.is_some() {
                        for k in 0..m {
                            for i in 0..d {
                                let s = a_spd * eval.box_curv[p][k * d + i];
                                for (a, &pa) in self.features[p][k].iter().enumerate() {
                                    diag[i * f_dim + a] += s * pa * pa;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(op) = oce_op {
            match op {
                OceHessOp::WeightedCov { weights, g_bar } => {
                    for (p, &wp) in weights.iter().enumerate() {
                        if wp != 0.0 {
                            for j in 0..p_dim {
                                let dj = eval.g_paths[p][j] - g_bar[j];
                                diag[j] += wp * dj * dj;
                            }
                        }
                    }
                }
                OceHessOp::SmoothCvarReduced {
                    active_paths,
                    g_bar,
                    h_ww,
                } if *h_ww > 0.0 && h_ww.is_finite() => {
                    for &(p, b_p) in active_paths {
                        for j in 0..p_dim {
                            let dj = eval.g_paths[p][j] - g_bar[j];
                            diag[j] += b_p * dj * dj;
                        }
                    }
                }
                _ => {}
            }
        }
        for s in &mut diag {
            *s = s.max(1e-12).sqrt();
        }
        diag
    }

    fn build_block_tridiag_preconditioner(
        &self,
        eval: &PathLossEval,
        a_w: &[f64],
        oce_op: Option<&OceHessOp>,
    ) -> BlockTridiagPreconditioner {
        let (d, f_dim) = (self.asset_dim, self.feature_dim);
        let has_quad = self.config.friction.has_quadratic();
        let reg = self.config.ridge_lambda;

        let couple_assets = has_quad && d * f_dim <= MAX_BLOCK_TRIDIAG_DIM;
        let per_asset_blocks = !couple_assets && f_dim <= MAX_BLOCK_TRIDIAG_DIM;

        if !couple_assets && !per_asset_blocks {
            return BlockTridiagPreconditioner {
                factors: Factors::Diagonal(self.diagonal_factor(eval, a_w, oce_op)),
                is_exact_pathwise: false,
            };
        }

        let exact_layout = couple_assets || !has_quad;
        let mut chain_blocks = self.build_chain_layout(couple_assets);
        let mut diag_mats: Vec<Vec<DMatrix<f64>>> = chain_blocks
            .iter()
            .map(|blks| {
                blks.iter()
                    .map(|&(_, len)| DMatrix::from_diagonal_element(len, len, reg))
                    .collect()
            })
            .collect();
        let mut sub_mats: Vec<Vec<DMatrix<f64>>> = chain_blocks
            .iter()
            .map(|blks| {
                (1..blks.len())
                    .map(|k| DMatrix::<f64>::zeros(blks[k].1, blks[k - 1].1))
                    .collect()
            })
            .collect();

        let had_neg_weight = self.accumulate_pathwise_into_chains(
            eval,
            a_w,
            couple_assets,
            &mut diag_mats,
            Some(&mut sub_mats),
        );
        if let Some(op) = oce_op {
            self.accumulate_oce_diag_blocks(eval, op, &chain_blocks, &mut diag_mats);
        }

        let mut had_jitter = false;
        let mut chains = Vec::with_capacity(chain_blocks.len());
        for c_idx in 0..chain_blocks.len() {
            let blks = std::mem::take(&mut chain_blocks[c_idx]);
            let mut d_mats = std::mem::take(&mut diag_mats[c_idx]);
            let s_mats = std::mem::take(&mut sub_mats[c_idx]);
            let n_b = blks.len();
            let mut diag_l = Vec::with_capacity(n_b);
            let mut sub_e = Vec::with_capacity(n_b.saturating_sub(1));
            let mut chain_unstable = false;

            for block in &mut d_mats {
                let n = block.nrows();
                mirror_lower_to_upper(block, n);
            }
            let (l0, j0) = factor_spd_block(&mut d_mats[0], blks[0].1 > 1, 1e-14);
            had_jitter |= j0;
            diag_l.push(l0);

            for k in 1..n_b {
                let (len_k, len_prev) = (blks[k].1, blks[k - 1].1);
                let l_prev = &diag_l[k - 1];
                let c_k = &s_mats[k - 1];
                let mut e_k = DMatrix::<f64>::zeros(len_k, len_prev);
                for r in 0..len_k {
                    for col in 0..len_prev {
                        let mut acc = c_k[(r, col)];
                        for t in 0..col {
                            acc -= l_prev[(col, t)] * e_k[(r, t)];
                        }
                        e_k[(r, col)] = acc / l_prev[(col, col)];
                    }
                }
                let a_k = &d_mats[k];
                let mut schur = DMatrix::<f64>::zeros(len_k, len_k);
                for r in 0..len_k {
                    for c in r..len_k {
                        let mut dot = 0.0;
                        for t in 0..len_prev {
                            dot += e_k[(r, t)] * e_k[(c, t)];
                        }
                        let v = 0.5 * (a_k[(r, c)] + a_k[(c, r)]) - dot;
                        schur[(r, c)] = v;
                        schur[(c, r)] = v;
                    }
                }
                if !schur.iter().all(|v| v.is_finite()) || (0..len_k).any(|r| schur[(r, r)] <= 0.0)
                {
                    chain_unstable = true;
                    break;
                }
                let (l_k, jk) = factor_spd_block(&mut schur, len_k > 1, 1e-14);
                had_jitter |= jk;
                diag_l.push(l_k);
                sub_e.push(e_k);
            }

            if chain_unstable {
                // Safe block-diagonal fallback if Schur cancellation ever loses definiteness.
                had_jitter = true;
                let diag_only: Vec<DMatrix<f64>> = (0..n_b)
                    .map(|k| factor_spd_block(&mut d_mats[k], blks[k].1 > 1, 1e-12).0)
                    .collect();
                let zero_e: Vec<DMatrix<f64>> = (1..n_b)
                    .map(|k| DMatrix::<f64>::zeros(blks[k].1, blks[k - 1].1))
                    .collect();
                chains.push(BlockTridiagChain {
                    blocks: blks,
                    diag_l: diag_only,
                    sub_e: zero_e,
                });
            } else {
                chains.push(BlockTridiagChain {
                    blocks: blks,
                    diag_l,
                    sub_e,
                });
            }
        }

        BlockTridiagPreconditioner {
            factors: Factors::Blocks(chains),
            is_exact_pathwise: exact_layout && oce_op.is_none() && !had_neg_weight && !had_jitter,
        }
    }

    pub(super) fn solve_dense_cvar_reduced_whitened(
        &self,
        mf: &MatrixFreeEval,
        rhs_grad: &[f64],
    ) -> Option<(Vec<f64>, f64)> {
        let p_dim = self.theta_dim;
        let OceHessOp::SmoothCvarReduced {
            active_paths,
            g_bar,
            h_ww,
        } = &mf.oce_op
        else {
            return None;
        };
        let sig_paths: Vec<(usize, f64)> = if *h_ww > 0.0 && h_ww.is_finite() {
            active_paths
                .iter()
                .copied()
                .filter(|&(_, b)| b > 0.0)
                .collect()
        } else {
            Vec::new()
        };
        if sig_paths.len() > 256 {
            return None;
        }
        let mut h0 = DMatrix::<f64>::zeros(p_dim, p_dim);
        self.assemble_pathwise_hessian(&mf.eval, &mf.a_w, &mut h0);
        let u_cols: Vec<Vec<f64>> = sig_paths
            .iter()
            .map(|&(p, b_p)| {
                let sb = b_p.sqrt();
                let gp = &mf.eval.g_paths[p];
                (0..p_dim).map(|j| sb * (gp[j] - g_bar[j])).collect()
            })
            .collect();
        let (s, dec_sq, _) = solve_dense_h0_whitened_low_rank(&h0, rhs_grad, &u_cols)?;
        let mut hv = vec![0.0; p_dim];
        self.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &s, &mut hv);
        reliable_dense_step(rhs_grad, &s, &hv).then_some((s, dec_sq))
    }

    pub(super) fn solve_dense_cvar_joint_whitened(
        &self,
        z: &[f64],
        alpha: f64,
        eta: f64,
        eps_override: Option<f64>,
        grad: &[f64],
        hess_check: Option<&DMatrix<f64>>,
    ) -> Option<(Vec<f64>, f64)> {
        let p_dim = self.theta_dim;
        let w = z[p_dim];
        let eval = self
            .eval_paths_with_eps(&z[..p_dim], true, eps_override)
            .ok()?;
        let risk = OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta: eta,
        };
        let (_, _, a_w, _) = evaluate_oce_risk_and_weights(&eval.losses, risk, Some(w)).ok()?;
        let scale = 1.0 / ((self.n_paths as f64) * (1.0 - alpha));
        let mut active_paths = Vec::new();
        let mut h_ww = 0.0_f64;
        for (p, &lp) in eval.losses.iter().enumerate() {
            let b_p = scale * soft_exceedance_curvature(lp, w, eta);
            if b_p > 0.0 {
                h_ww += b_p;
                active_paths.push((p, b_p));
            }
        }
        if !h_ww.is_finite() || h_ww <= 0.0 || active_paths.len() > 256 {
            return None;
        }
        let mut g_bar = vec![0.0_f64; p_dim];
        for &(p, b_p) in &active_paths {
            let wt = b_p / h_ww;
            let gp = &eval.g_paths[p];
            for j in 0..p_dim {
                g_bar[j] += wt * gp[j];
            }
        }
        let g_w = grad[p_dim];
        let g_eff: Vec<f64> = (0..p_dim).map(|j| grad[j] + g_w * g_bar[j]).collect();
        let mut h0 = DMatrix::<f64>::zeros(p_dim, p_dim);
        self.assemble_pathwise_hessian(&eval, &a_w, &mut h0);
        let u_cols: Vec<Vec<f64>> = active_paths
            .iter()
            .map(|&(p, b_p)| {
                let sb = b_p.sqrt();
                let gp = &eval.g_paths[p];
                (0..p_dim).map(|j| sb * (gp[j] - g_bar[j])).collect()
            })
            .collect();
        let (s_theta, dec_sq_theta, had_jitter) =
            solve_dense_h0_whitened_low_rank(&h0, &g_eff, &u_cols)?;
        let s_w = -g_w / h_ww + dot_slice(&g_bar, &s_theta);
        let exact_dec_sq = dec_sq_theta + (g_w * g_w) / h_ww;
        if !s_w.is_finite() || !exact_dec_sq.is_finite() {
            return None;
        }
        let mut s_joint = Vec::with_capacity(p_dim + 1);
        s_joint.extend_from_slice(&s_theta);
        s_joint.push(s_w);
        if let Some(hess) = hess_check {
            let hs = hess * DVectorView::from_slice(&s_joint, s_joint.len());
            if !reliable_dense_step(grad, &s_joint, hs.as_slice()) {
                return None;
            }
        } else if had_jitter {
            return None;
        }
        Some((s_joint, exact_dec_sq))
    }
}

pub(super) fn solve_scaled_spd_system(mat: &DMatrix<f64>, rhs: &[f64]) -> Option<Vec<f64>> {
    let dim = rhs.len();
    if dim == 0 || !mat.iter().all(|v| v.is_finite()) || !rhs.iter().all(|v| v.is_finite()) {
        return None;
    }
    let diag_scale: Vec<f64> = (0..dim)
        .map(|i| mat[(i, i)].abs().max(1e-12).sqrt())
        .collect();
    let mut h_scaled = DMatrix::<f64>::zeros(dim, dim);
    for i in 0..dim {
        for j in i..dim {
            let v = (mat[(i, j)] / diag_scale[i]) / diag_scale[j];
            if !v.is_finite() {
                return None;
            }
            h_scaled[(i, j)] = v;
            h_scaled[(j, i)] = v;
        }
    }
    let b_scaled = DVector::from_fn(dim, |i, _| rhs[i] / diag_scale[i]);
    let mut mu = 0.0_f64;
    for attempt in 0..16 {
        let mut m_try = h_scaled.clone();
        if mu > 0.0 {
            for i in 0..dim {
                m_try[(i, i)] += mu;
            }
        }
        if let Some(chol) = m_try.cholesky() {
            let x_scaled = chol.solve(&b_scaled);
            let x: Vec<f64> = (0..dim).map(|i| x_scaled[i] / diag_scale[i]).collect();
            if x.iter().all(|v| v.is_finite()) {
                return Some(x);
            }
        }
        mu = if attempt == 0 { 1e-14 } else { mu * 10.0 };
    }
    None
}

pub(super) fn compute_damped_newton_step(
    grad: &[f64],
    hess: &DMatrix<f64>,
) -> (DVector<f64>, f64, bool) {
    let dim = grad.len();
    let grad_inf = inf_norm(grad);
    let neg_g: Vec<f64> = grad.iter().map(|&g| -g).collect();
    let step_vec = solve_scaled_spd_system(hess, &neg_g).and_then(|x| {
        let dd = dot_slice(grad, &x);
        (dd.is_finite() && dd < 0.0).then(|| DVector::from_vec(x))
    });
    let mut step = step_vec.unwrap_or_else(|| {
        DVector::from_fn(dim, |i, _| {
            let d = hess[(i, i)];
            if d.is_finite() {
                -grad[i] / d.abs().max(1e-6)
            } else {
                -grad[i]
            }
        })
    });
    let mut dir_deriv: f64 = grad.iter().zip(step.iter()).map(|(&g, &d)| g * d).sum();
    let mut used_sd = false;
    if (!step.iter().all(|v| v.is_finite()) || !dir_deriv.is_finite() || dir_deriv >= 0.0)
        && grad_inf > 0.0
    {
        step = DVector::from_fn(dim, |i, _| -grad[i] / grad_inf);
        dir_deriv = grad.iter().zip(step.iter()).map(|(&g, &d)| g * d).sum();
        used_sd = true;
    }
    (step, dir_deriv, used_sd)
}

enum MfPreconditioner {
    BlockTridiag(BlockTridiagPreconditioner),
    WoodburyCholesky {
        m0: BlockTridiagPreconditioner,
        u_mat: DMatrix<f64>,
        schur: WoodburySchur,
    },
    WoodburyWhitened {
        m0: BlockTridiagPreconditioner,
        factor: WhitenedLowRankFactor,
    },
}

impl MfPreconditioner {
    /// Applies `out = P^{-1} rhs` and returns `Some(rhs^T out)` when finite.
    pub(super) fn solve(&self, rhs: &[f64], out: &mut [f64]) -> Option<f64> {
        match self {
            Self::BlockTridiag(m) => {
                m.solve(rhs, out);
                out.iter()
                    .all(|v| v.is_finite())
                    .then(|| dot_slice(rhs, out))
            }
            Self::WoodburyCholesky { m0, u_mat, schur } => {
                m0.solve(rhs, out);
                let mut q = u_mat.tr_mul(&DVectorView::from_slice(out, out.len()));
                for (qi, &sd) in q.iter_mut().zip(&schur.diag) {
                    *qi /= sd;
                }
                schur.chol.solve_mut(&mut q);
                for (qi, &sd) in q.iter_mut().zip(&schur.diag) {
                    *qi /= sd;
                    if !qi.is_finite() {
                        return None;
                    }
                }
                let corr = &schur.v_mat * &q;
                for (dst, &ci) in out.iter_mut().zip(corr.iter()) {
                    *dst -= ci;
                }
                out.iter()
                    .all(|v| v.is_finite())
                    .then(|| dot_slice(rhs, out))
            }
            Self::WoodburyWhitened { m0, factor } => factor.apply(
                rhs,
                |r, o| m0.solve_l(r, o),
                |x| m0.solve_lt_in_place(x),
                out,
            ),
        }
    }
}

pub(super) fn solve_matrix_free_newton_step(
    prob: &ConvexSignatureProblem<'_>,
    mf: &MatrixFreeEval,
    rhs_grad: &[f64],
    cg_rel_tol: f64,
) -> (DVector<f64>, f64, f64, bool) {
    let p_dim = prob.theta_dim;
    let g_norm = dot_slice(rhs_grad, rhs_grad).sqrt();
    let g_inf = inf_norm(rhs_grad);
    if !g_norm.is_finite() || g_norm == 0.0 {
        return (DVector::zeros(p_dim), 0.0, 0.0, false);
    }

    let neg_g: Vec<f64> = rhs_grad.iter().map(|&g| -g).collect();
    let mut hv_buf = vec![0.0_f64; p_dim];
    let mut warm_s: Option<(Vec<f64>, f64, f64)> = None;
    let mut custom_precond: Option<MfPreconditioner> = None;

    let eval_cand = |s: &[f64], hv_buf: &mut [f64]| -> Option<(f64, f64, f64)> {
        if !s.iter().all(|v| v.is_finite()) {
            return None;
        }
        prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, s, hv_buf);
        let r_norm = (0..p_dim)
            .map(|j| (neg_g[j] - hv_buf[j]).powi(2))
            .sum::<f64>()
            .sqrt();
        let rel_r = r_norm / g_norm;
        let dd = dot_slice(rhs_grad, s);
        (r_norm.is_finite() && rel_r.is_finite() && dd.is_finite()).then_some((r_norm, rel_r, dd))
    };

    let solve_refined =
        |op: &MfPreconditioner, hv_buf: &mut [f64]| -> Option<(Vec<f64>, f64, f64, f64)> {
            let mut s = vec![0.0_f64; p_dim];
            op.solve(&neg_g, &mut s)?;
            let (mut r_norm, mut rel_r, mut dd) = eval_cand(&s, hv_buf)?;
            if r_norm > 1e-10 * g_norm {
                let r: Vec<f64> = (0..p_dim).map(|j| neg_g[j] - hv_buf[j]).collect();
                let mut ds = vec![0.0_f64; p_dim];
                if op.solve(&r, &mut ds).is_some() {
                    let s_ref: Vec<f64> = s.iter().zip(ds.iter()).map(|(&a, &b)| a + b).collect();
                    if let Some((r_ref, rel_ref, dd_ref)) = eval_cand(&s_ref, hv_buf)
                        && r_ref < r_norm
                        && (dd_ref < 0.0 || dd >= 0.0)
                    {
                        s = s_ref;
                        r_norm = r_ref;
                        rel_r = rel_ref;
                        dd = dd_ref;
                    }
                }
            }
            Some((s, r_norm, rel_r, dd))
        };

    // Low-rank Woodbury / whitened-SVD solve & PCG preconditioner for SmoothCvar on block-tridiagonal M_0.
    if let OceHessOp::SmoothCvarReduced {
        active_paths,
        g_bar,
        h_ww,
    } = &mf.oce_op
    {
        let b_max = active_paths.iter().map(|&(_, b)| b).fold(0.0_f64, f64::max);
        let sig_paths: Vec<(usize, f64)> = if *h_ww > 0.0 && h_ww.is_finite() && b_max > 0.0 {
            let cut = 1e-16 * b_max;
            active_paths
                .iter()
                .copied()
                .filter(|&(_, b)| b >= cut)
                .collect()
        } else {
            Vec::new()
        };
        let woodbury_cap = MAX_WOODBURY_RANK.min(p_dim / 2 + 128);
        if sig_paths.len() <= woodbury_cap {
            let m0 = prob.build_block_tridiag_preconditioner(&mf.eval, &mf.a_w, None);
            let direct_tol = if m0.is_exact_pathwise {
                cg_rel_tol.clamp(1e-6, 1e-3)
            } else {
                cg_rel_tol
            };
            match sig_paths.len() {
                0 => {
                    let op = MfPreconditioner::BlockTridiag(m0);
                    if let Some((s, r_norm, rel_r, dd)) = solve_refined(&op, &mut hv_buf) {
                        if dd < 0.0 && rel_r <= direct_tol {
                            return (DVector::from_vec(s), dd, rel_r, false);
                        }
                        if dd < 0.0 && rel_r < 1.0 {
                            warm_s = Some((s, r_norm, dd));
                        }
                    }
                    custom_precond = Some(op);
                }
                k => {
                    let mut u_mat = DMatrix::<f64>::zeros(p_dim, k);
                    for (col_idx, &(p, b_p)) in sig_paths.iter().enumerate() {
                        let sb = b_p.sqrt();
                        let gp = &mf.eval.g_paths[p];
                        let dst = &mut u_mat.as_mut_slice()[col_idx * p_dim..(col_idx + 1) * p_dim];
                        for j in 0..p_dim {
                            dst[j] = sb * (gp[j] - g_bar[j]);
                        }
                    }

                    let mut whiten = None;
                    if let Some(schur) = m0.woodbury_schur(&u_mat) {
                        let max_diag = schur.max_diag;
                        let op = MfPreconditioner::WoodburyCholesky { m0, u_mat, schur };
                        let mut chol_ok = false;
                        if let Some((s, r_norm, rel_r, dd)) = solve_refined(&op, &mut hv_buf) {
                            if dd < 0.0 && rel_r <= direct_tol {
                                return (DVector::from_vec(s), dd, rel_r, false);
                            }
                            if dd < 0.0 && rel_r < 1.0 {
                                warm_s = Some((s, r_norm, dd));
                                chol_ok = rel_r <= 1e-2;
                            }
                        }
                        if max_diag <= 1e6 || (max_diag <= 1e10 && chol_ok) {
                            custom_precond = Some(op);
                        } else if let MfPreconditioner::WoodburyCholesky { m0, u_mat, .. } = op {
                            whiten = Some((m0, u_mat));
                        }
                    } else {
                        whiten = Some((m0, u_mat));
                    }

                    // Use the whitened QR/SVD operator when the Schur system is ill-conditioned.
                    if let Some((m0, u_mat)) = whiten
                        && let Some(factor) = WhitenedLowRankFactor::build_from_mat(u_mat, &m0)
                    {
                        let op = MfPreconditioner::WoodburyWhitened { m0, factor };
                        if let Some((s, r_norm, rel_r, dd)) = solve_refined(&op, &mut hv_buf) {
                            if dd < 0.0 && rel_r <= direct_tol {
                                return (DVector::from_vec(s), dd, rel_r, false);
                            }
                            if dd < 0.0
                                && rel_r < 1.0
                                && warm_s.as_ref().is_none_or(|(_, wr, _)| r_norm < *wr)
                            {
                                warm_s = Some((s, r_norm, dd));
                            }
                        }
                        custom_precond = Some(op);
                    }
                }
            }
        }
    }

    // Matrix-free Preconditioned Conjugate Gradient with Woodbury-augmented or block-tridiagonal preconditioner.
    let precond = custom_precond.unwrap_or_else(|| {
        MfPreconditioner::BlockTridiag(prob.build_block_tridiag_preconditioner(
            &mf.eval,
            &mf.a_w,
            Some(&mf.oce_op),
        ))
    });
    let mut s = warm_s
        .as_ref()
        .map(|(v, _, _)| v.clone())
        .unwrap_or_else(|| vec![0.0_f64; p_dim]);
    let mut r = vec![0.0_f64; p_dim];
    if s.iter().any(|&v| v != 0.0) {
        prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &s, &mut hv_buf);
        for j in 0..p_dim {
            r[j] = neg_g[j] - hv_buf[j];
        }
    } else {
        r.copy_from_slice(&neg_g);
    }

    let mut best_s = s.clone();
    let mut best_r_norm = dot_slice(&r, &r).sqrt();
    let mut best_dd = dot_slice(rhs_grad, &s);

    let mut z = vec![0.0_f64; p_dim];
    let mut rz = precond.solve(&r, &mut z).unwrap_or(0.0);
    let mut p = z.clone();
    let max_cg = p_dim.clamp(80, 250);
    let abs_tol = cg_rel_tol * g_norm;

    if rz.is_finite() && rz > 0.0 {
        for iter in 0..max_cg {
            if best_r_norm <= abs_tol && best_dd < 0.0 {
                break;
            }
            prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &p, &mut hv_buf);
            let pap = dot_slice(&p, &hv_buf);
            if !pap.is_finite() || pap <= 0.0 {
                break;
            }
            let alpha_cg = rz / pap;
            if !alpha_cg.is_finite() || alpha_cg <= 0.0 {
                break;
            }
            for j in 0..p_dim {
                s[j] += alpha_cg * p[j];
            }
            if (iter + 1) % 40 == 0 {
                prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &s, &mut hv_buf);
                for j in 0..p_dim {
                    r[j] = neg_g[j] - hv_buf[j];
                }
            } else {
                for j in 0..p_dim {
                    r[j] -= alpha_cg * hv_buf[j];
                }
            }
            let r_norm = dot_slice(&r, &r).sqrt();
            let dd = dot_slice(rhs_grad, &s);
            if r_norm.is_finite() && dd.is_finite() && dd < 0.0 && r_norm < best_r_norm {
                best_r_norm = r_norm;
                best_dd = dd;
                best_s.copy_from_slice(&s);
            }
            if !r_norm.is_finite() || r_norm <= abs_tol {
                break;
            }
            let Some(rz_new) = precond.solve(&r, &mut z) else {
                break;
            };
            if !rz_new.is_finite() || rz_new <= 0.0 {
                break;
            }
            let beta = rz_new / rz;
            for j in 0..p_dim {
                p[j] = z[j] + beta * p[j];
            }
            rz = rz_new;
        }
    }

    if best_s.iter().all(|v| v.is_finite()) && best_dd.is_finite() && best_dd < 0.0 {
        prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &best_s, &mut hv_buf);
        let true_r = (0..p_dim)
            .map(|j| (neg_g[j] - hv_buf[j]).powi(2))
            .sum::<f64>()
            .sqrt();
        if let Some((ws, wr, wdd)) = warm_s
            && wr < true_r
            && wdd < 0.0
        {
            return (DVector::from_vec(ws), wdd, wr / g_norm, false);
        }
        return (DVector::from_vec(best_s), best_dd, true_r / g_norm, false);
    }
    if let Some((ws, wr, wdd)) = warm_s
        && wdd < 0.0
    {
        return (DVector::from_vec(ws), wdd, wr / g_norm, false);
    }

    if precond.solve(&neg_g, &mut z).is_some() {
        let dd_p = dot_slice(rhs_grad, &z);
        if z.iter().all(|v| v.is_finite()) && dd_p.is_finite() && dd_p < 0.0 {
            prob.apply_hess_vec(&mf.eval, &mf.a_w, &mf.oce_op, &z, &mut hv_buf);
            let true_r = (0..p_dim)
                .map(|j| (neg_g[j] - hv_buf[j]).powi(2))
                .sum::<f64>()
                .sqrt();
            return (DVector::from_vec(z), dd_p, true_r / g_norm, false);
        }
    }

    let sd = DVector::from_fn(p_dim, |i, _| -rhs_grad[i] / g_inf);
    let dd_sd: f64 = rhs_grad.iter().zip(sd.iter()).map(|(&g, &d)| g * d).sum();
    (sd, dd_sd, 1.0, true)
}
