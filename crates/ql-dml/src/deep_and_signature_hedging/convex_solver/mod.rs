//! Path-signature optimization with safeguarded damped Newton,
//! smooth-CVaR and friction continuation, and matrix-free preconditioned
//! Newton-Krylov (block-tridiagonal PCG + low-rank Woodbury) polishing.

mod driver;
mod objectives;
mod preconditioners;

pub(super) use driver::{
    smooth_cvar_eta_ulp_floor, smooth_cvar_loss_scale, solve_convex_signature_problem,
};
pub(super) use objectives::ConvexSignatureProblem;

use nalgebra::DMatrix;

const EPS_ULP_FLOOR: f64 = 4096.0 * f64::EPSILON;
const MAX_BLOCK_TRIDIAG_DIM: usize = 128;
const MAX_WOODBURY_RANK: usize = 1024;

#[inline]
fn mirror_lower_to_upper(hess: &mut DMatrix<f64>, n: usize) {
    for col in 0..n {
        for row in (col + 1)..n {
            hess[(col, row)] = hess[(row, col)];
        }
    }
}

#[inline]
fn add_sym_mat_outer_lower(
    mat: &mut DMatrix<f64>,
    off1: usize,
    off2: usize,
    v: &[f64],
    scale: f64,
) {
    if scale == 0.0 {
        return;
    }
    debug_assert!(off1 == off2 || off1 + v.len() <= off2);
    for (a, &va) in v.iter().enumerate() {
        let x = scale * va;
        if x == 0.0 {
            continue;
        }
        let first = if off1 == off2 { a } else { 0 };
        let mut col = mat.column_mut(off1 + a);
        let dst = &mut col.as_mut_slice()[off2 + first..off2 + v.len()];
        for (d, &y) in dst.iter_mut().zip(&v[first..]) {
            *d += x * y;
        }
    }
}

#[inline]
fn add_rect_mat_outer(
    mat: &mut DMatrix<f64>,
    row_off: usize,
    v_row: &[f64],
    col_off: usize,
    v_col: &[f64],
    scale: f64,
) {
    if scale == 0.0 {
        return;
    }
    for (c, &vc) in v_col.iter().enumerate() {
        let mut col = mat.column_mut(col_off + c);
        let dst = &mut col.as_mut_slice()[row_off..row_off + v_row.len()];
        for (d, &vr) in dst.iter_mut().zip(v_row) {
            *d += (scale * vr) * vc;
        }
    }
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn inf_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
}

#[inline]
fn coord_sens_from_g_paths(g_paths: &[Vec<f64>], p_dim: usize) -> Vec<f64> {
    let mut sens = vec![0.0_f64; p_dim];
    for gp in g_paths {
        for (s, &g) in sens.iter_mut().zip(gp.iter()) {
            *s = s.max(g.abs());
        }
    }
    sens
}
