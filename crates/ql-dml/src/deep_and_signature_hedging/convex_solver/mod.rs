//! Globally convex path-signature optimization: safeguarded damped Newton,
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
fn add_sym_full_outer_lower(hess: &mut DMatrix<f64>, v: &[f64], scale: f64) {
    if scale == 0.0 {
        return;
    }
    let n = v.len();
    let nrows = hess.nrows();
    let data = hess.as_mut_slice();
    for col in 0..n {
        let vc = scale * v[col];
        if vc == 0.0 {
            continue;
        }
        let col_slice = &mut data[col * nrows + col..col * nrows + n];
        let v_slice = &v[col..n];
        for (dst, &vr) in col_slice.iter_mut().zip(v_slice) {
            *dst += vc * vr;
        }
    }
}

#[inline]
fn mirror_lower_to_upper(hess: &mut DMatrix<f64>, n: usize) {
    for col in 0..n {
        for row in (col + 1)..n {
            hess[(col, row)] = hess[(row, col)];
        }
    }
}

#[inline]
fn add_sym_mat_outer(mat: &mut DMatrix<f64>, off1: usize, off2: usize, v: &[f64], scale: f64) {
    if scale == 0.0 {
        return;
    }
    let n = v.len();
    if off1 == off2 {
        for a in 0..n {
            let va = scale * v[a];
            for b in a..n {
                let add = va * v[b];
                mat[(off1 + a, off1 + b)] += add;
                if a != b {
                    mat[(off1 + b, off1 + a)] += add;
                }
            }
        }
    } else {
        for a in 0..n {
            let va = scale * v[a];
            for b in 0..n {
                let add = va * v[b];
                mat[(off1 + a, off2 + b)] += add;
                mat[(off2 + b, off1 + a)] += add;
            }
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
    for (r, &vr) in v_row.iter().enumerate() {
        let sr = scale * vr;
        for (c, &vc) in v_col.iter().enumerate() {
            mat[(row_off + r, col_off + c)] += sr * vc;
        }
    }
}

#[inline]
fn add_rect_sym_outer(
    hess: &mut DMatrix<f64>,
    off1: usize,
    phi1: &[f64],
    off2: usize,
    phi2: &[f64],
    scale: f64,
) {
    if scale == 0.0 {
        return;
    }
    for (a, &p1) in phi1.iter().enumerate() {
        let pa = scale * p1;
        for (b, &p2) in phi2.iter().enumerate() {
            let add = pa * p2;
            hess[(off1 + a, off2 + b)] += add;
            hess[(off2 + b, off1 + a)] += add;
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
