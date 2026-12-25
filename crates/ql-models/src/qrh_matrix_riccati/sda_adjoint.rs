use super::sda_primal::{
    DynShape, FixedShape, QrhPrimalParams, SdaCoeffsF64, SdaShape, SdaStateF64,
    complex_lu_invert_and_det_f64, sda_doubling_count, unwrapped_ln_det_i_minus_b_f64,
    with_qrh_dbl_tape,
};
use super::{MAX_FACTORS, QrhMatrixRiccatiModel};
use crate::{Complex, ModelsError};
use ql_ad::{Real, ScaledJetCoeff};

/// Flat contiguous layout offsets for one Redheffer doubling tape frame inside the
/// reusable thread-local `QRH_DBL_TAPE` arena.
struct DoublingTapeLayout {
    n2: usize,
    np1_2: usize,
    off_e: usize,
    off_ev: usize,
    off_g: usize,
    off_w: usize,
    off_pe: usize,
    off_rhs_v: usize,
    off_pv: usize,
    off_mp: usize,
    off_wg: usize,
    stride: usize,
}

impl DoublingTapeLayout {
    #[inline(always)]
    fn new(n: usize) -> Self {
        let np1 = n + 1;
        let n2 = n * n;
        let np1_2 = np1 * np1;
        let off_e = np1_2;
        let off_ev = off_e + n2;
        let off_g = off_ev + n;
        let off_w = off_g + n2;
        let off_pe = off_w + n2;
        let off_rhs_v = off_pe + n2;
        let off_pv = off_rhs_v + n;
        let off_mp = off_pv + n;
        let off_wg = off_mp + np1_2;
        let stride = off_wg + n2;
        Self {
            n2,
            np1_2,
            off_e,
            off_ev,
            off_g,
            off_w,
            off_pe,
            off_rhs_v,
            off_pv,
            off_mp,
            off_wg,
            stride,
        }
    }
}

pub(super) struct QrhAdjointGrads {
    pub(super) val: Complex<f64>,
    pub(super) bar_a: Complex<f64>,
    pub(super) bar_b: Complex<f64>,
    pub(super) bar_lambda: Complex<f64>,
    pub(super) bar_theta0: Complex<f64>,
    pub(super) bar_eta: Complex<f64>,
    pub(super) bar_rho: Complex<f64>,
    pub(super) bar_expiry: Complex<f64>,
    pub(super) bar_u_cf: Complex<f64>,
    pub(super) bar_weights: [Complex<f64>; MAX_FACTORS],
    pub(super) bar_gammas: [Complex<f64>; MAX_FACTORS],
    pub(super) bar_y0: [Complex<f64>; MAX_FACTORS],
}

impl QrhAdjointGrads {
    #[inline]
    pub(super) fn zeroed() -> Self {
        Self {
            val: Complex::zero(),
            bar_a: Complex::zero(),
            bar_b: Complex::zero(),
            bar_lambda: Complex::zero(),
            bar_theta0: Complex::zero(),
            bar_eta: Complex::zero(),
            bar_rho: Complex::zero(),
            bar_expiry: Complex::zero(),
            bar_u_cf: Complex::zero(),
            bar_weights: [Complex::zero(); MAX_FACTORS],
            bar_gammas: [Complex::zero(); MAX_FACTORS],
            bar_y0: [Complex::zero(); MAX_FACTORS],
        }
    }
}

struct Rk4States<S: SdaShape> {
    st0: SdaStateF64<S>,
    st1: SdaStateF64<S>,
    st2: SdaStateF64<S>,
    st3: SdaStateF64<S>,
}

impl<S: SdaShape> Rk4States<S> {
    #[inline]
    fn zero(shape: S) -> Self {
        Self {
            st0: SdaStateF64::zero(shape),
            st1: SdaStateF64::zero(shape),
            st2: SdaStateF64::zero(shape),
            st3: SdaStateF64::zero(shape),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_riccati_sda_complex_adjoint_impl<S: SdaShape>(
    shape: S,
    primal: &QrhPrimalParams,
    u_cf: Complex<f64>,
    q: Complex<f64>,
    expiry: f64,
    need_expiry: bool,
    need_factors: bool,
    out: &mut QrhAdjointGrads,
) -> Result<(), ModelsError> {
    let n = shape.n();
    let np1 = shape.np1();
    let coeffs = SdaCoeffsF64::build(shape, primal, u_cf, q);
    let k_double = sda_doubling_count(primal, u_cf, q, expiry);
    let scale_pow2 = 2.0_f64.powi(-(k_double as i32));
    let h_base = expiry * scale_pow2;
    let sub_dt = h_base * 0.5;
    let w_rk = sub_dt / 6.0;

    let mut state = SdaStateF64::initial(shape);
    let mut rk4_tape: [Rk4States<S>; 2] = std::array::from_fn(|_| Rk4States::zero(shape));
    let mut rk4_ks: Option<[Rk4States<S>; 2]> =
        need_expiry.then(|| std::array::from_fn(|_| Rk4States::zero(shape)));
    let mut k1 = SdaStateF64::zero(shape);
    let mut k2 = SdaStateF64::zero(shape);
    let mut k3 = SdaStateF64::zero(shape);
    let mut k4 = SdaStateF64::zero(shape);

    for (sub_idx, rec) in rk4_tape.iter_mut().enumerate() {
        rec.st0.copy_from(&state);
        coeffs.rhs_into(&rec.st0, &mut k1);
        rec.st0.add_scaled(shape, &k1, sub_dt * 0.5, &mut rec.st1);
        coeffs.rhs_into(&rec.st1, &mut k2);
        rec.st0.add_scaled(shape, &k2, sub_dt * 0.5, &mut rec.st2);
        coeffs.rhs_into(&rec.st2, &mut k3);
        rec.st0.add_scaled(shape, &k3, sub_dt, &mut rec.st3);
        coeffs.rhs_into(&rec.st3, &mut k4);

        if let Some(ks) = rk4_ks.as_mut() {
            ks[sub_idx].st0.copy_from(&k1);
            ks[sub_idx].st1.copy_from(&k2);
            ks[sub_idx].st2.copy_from(&k3);
            ks[sub_idx].st3.copy_from(&k4);
        }

        state.rk4_update(shape, &rec.st0, &k1, &k2, &k3, &k4, w_rk);
    }

    let layout = DoublingTapeLayout::new(n);

    let mut bar_st = with_qrh_dbl_tape((k_double as usize) * layout.stride, |arena| {
        let mut b_mat = shape.mat_n();
        let mut i_minus_b = shape.mat_n();
        let mut w_inv = shape.mat_n();
        let mut pe = shape.mat_n();
        let mut rhs_v = shape.vec_n();
        let mut pv = shape.vec_n();
        let mut mp = shape.mat_np1();
        let mut m_new = shape.mat_np1();
        let mut e_new = shape.mat_n();
        let mut ev_new = shape.vec_n();
        let mut wg = shape.mat_n();
        let mut ewg = shape.mat_n();
        let mut g_new = shape.mat_n();

        for step_idx in 0..(k_double as usize) {
            for i in 0..n {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + state.g_mat[i * n + k] * state.m_hat[k * np1 + j];
                    }
                    b_mat[i * n + j] = s;
                    let diag = if i == j {
                        Complex::one()
                    } else {
                        Complex::zero()
                    };
                    i_minus_b[i * n + j] = diag - s;
                }
            }
            let det_ib = complex_lu_invert_and_det_f64(
                S::mat_n_slice(&i_minus_b),
                n,
                S::mat_n_mut(&mut w_inv),
            )?;
            let ln_det = unwrapped_ln_det_i_minus_b_f64(S::mat_n_slice(&b_mat), n, det_ib)?;
            state.alpha = state.alpha * 2.0 - ln_det * 0.5;

            for i in 0..n {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + w_inv[i * n + k] * state.e_mat[k * n + j];
                    }
                    pe[i * n + j] = s;
                }
            }
            for i in 0..n {
                let mut gp = Complex::zero();
                for k in 0..n {
                    gp = gp + state.g_mat[i * n + k] * state.m_hat[k * np1 + n];
                }
                rhs_v[i] = state.e_vec[i] + gp;
            }
            for i in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + w_inv[i * n + k] * rhs_v[k];
                }
                pv[i] = s;
            }

            for i in 0..np1 {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + state.m_hat[i * np1 + k] * pe[k * n + j];
                    }
                    mp[i * np1 + j] = s;
                }
                let mut last = state.m_hat[i * np1 + n];
                for k in 0..n {
                    last = last + state.m_hat[i * np1 + k] * pv[k];
                }
                mp[i * np1 + n] = last;
            }

            for i in 0..np1 {
                for j in 0..np1 {
                    let mut add = Complex::zero();
                    if i < n {
                        for k in 0..n {
                            add = add + state.e_mat[k * n + i] * mp[k * np1 + j];
                        }
                    } else {
                        for k in 0..n {
                            add = add + state.e_vec[k] * mp[k * np1 + j];
                        }
                        add = add + mp[n * np1 + j];
                    }
                    m_new[i * np1 + j] = state.m_hat[i * np1 + j] + add;
                }
            }
            for i in 0..np1 {
                for j in (i + 1)..np1 {
                    let avg = (m_new[i * np1 + j] + m_new[j * np1 + i]) * 0.5;
                    m_new[i * np1 + j] = avg;
                    m_new[j * np1 + i] = avg;
                }
            }

            for i in 0..n {
                let mut sv = state.e_vec[i];
                for k in 0..n {
                    sv = sv + state.e_mat[i * n + k] * pv[k];
                }
                ev_new[i] = sv;
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + state.e_mat[i * n + k] * pe[k * n + j];
                    }
                    e_new[i * n + j] = s;
                }
            }

            for i in 0..n {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + w_inv[i * n + k] * state.g_mat[k * n + j];
                    }
                    wg[i * n + j] = s;
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + state.e_mat[i * n + k] * wg[k * n + j];
                    }
                    ewg[i * n + j] = s;
                }
            }
            for i in 0..n {
                for j in i..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + ewg[i * n + k] * state.e_mat[j * n + k];
                    }
                    let val = state.g_mat[i * n + j] + s;
                    g_new[i * n + j] = val;
                    g_new[j * n + i] = val;
                }
            }

            let base = step_idx * layout.stride;
            let frame = &mut arena[base..(base + layout.stride)];
            frame[..layout.np1_2].copy_from_slice(S::mat_np1_slice(&state.m_hat));
            frame[layout.off_e..layout.off_e + layout.n2]
                .copy_from_slice(S::mat_n_slice(&state.e_mat));
            frame[layout.off_ev..layout.off_ev + n].copy_from_slice(S::vec_n_slice(&state.e_vec));
            frame[layout.off_g..layout.off_g + layout.n2]
                .copy_from_slice(S::mat_n_slice(&state.g_mat));
            frame[layout.off_w..layout.off_w + layout.n2].copy_from_slice(S::mat_n_slice(&w_inv));
            frame[layout.off_pe..layout.off_pe + layout.n2].copy_from_slice(S::mat_n_slice(&pe));
            frame[layout.off_rhs_v..layout.off_rhs_v + n].copy_from_slice(S::vec_n_slice(&rhs_v));
            frame[layout.off_pv..layout.off_pv + n].copy_from_slice(S::vec_n_slice(&pv));
            frame[layout.off_mp..layout.off_mp + layout.np1_2]
                .copy_from_slice(S::mat_np1_slice(&mp));
            frame[layout.off_wg..layout.off_wg + layout.n2].copy_from_slice(S::mat_n_slice(&wg));

            std::mem::swap(&mut state.m_hat, &mut m_new);
            std::mem::swap(&mut state.e_mat, &mut e_new);
            std::mem::swap(&mut state.e_vec, &mut ev_new);
            std::mem::swap(&mut state.g_mat, &mut g_new);
        }

        // Terminal readout: f = alpha + 0.5 * y0_hat^T * M_hat * y0_hat.
        let mut quad = Complex::zero();
        for i in 0..np1 {
            let mut row = Complex::zero();
            for j in 0..np1 {
                row = row + state.m_hat[i * np1 + j] * coeffs.y0_hat[j];
            }
            quad = quad + row * coeffs.y0_hat[i];
            if need_factors && i < n {
                out.bar_y0[i] = row;
            }
        }
        out.val = state.alpha + quad * 0.5;

        // Seed terminal holomorphic adjoints.
        let mut bar_st = SdaStateF64::zero(shape);
        bar_st.alpha = Complex::one();
        for i in 0..np1 {
            for j in 0..np1 {
                bar_st.m_hat[i * np1 + j] =
                    Complex::from_real(0.5 * coeffs.y0_hat[i] * coeffs.y0_hat[j]);
            }
        }

        // Reverse Redheffer doublings over the reusable thread-local arena.
        let mut bar_prev = SdaStateF64::zero(shape);
        let mut bar_m_sym = shape.mat_np1();
        let mut bar_g_sym = shape.mat_n();
        let mut t_ge = shape.mat_n();
        let mut bar_wg = shape.mat_n();
        let mut bar_w = shape.mat_n();
        let mut bar_pe = shape.mat_n();
        let mut bar_mp = shape.mat_np1();
        let mut bar_b = shape.mat_n();
        let mut tmp_wt_bw = shape.mat_n();
        let mut bar_pv = shape.vec_n();
        let mut bar_rhs_v = shape.vec_n();

        for step_idx in (0..(k_double as usize)).rev() {
            let base = step_idx * layout.stride;
            let frame = &arena[base..(base + layout.stride)];
            let step_m_hat = shape.view_mat_np1(&frame[..layout.np1_2]);
            let step_e_mat = shape.view_mat_n(&frame[layout.off_e..layout.off_e + layout.n2]);
            let step_e_vec = shape.view_vec_n(&frame[layout.off_ev..layout.off_ev + n]);
            let step_g_mat = shape.view_mat_n(&frame[layout.off_g..layout.off_g + layout.n2]);
            let step_w_inv = shape.view_mat_n(&frame[layout.off_w..layout.off_w + layout.n2]);
            let step_pe = shape.view_mat_n(&frame[layout.off_pe..layout.off_pe + layout.n2]);
            let step_rhs_v = shape.view_vec_n(&frame[layout.off_rhs_v..layout.off_rhs_v + n]);
            let step_pv = shape.view_vec_n(&frame[layout.off_pv..layout.off_pv + n]);
            let step_mp = shape.view_mat_np1(&frame[layout.off_mp..layout.off_mp + layout.np1_2]);
            let step_wg = shape.view_mat_n(&frame[layout.off_wg..layout.off_wg + layout.n2]);

            bar_prev.fill_zero();
            S::mat_n_mut(&mut bar_w).fill(Complex::zero());
            S::mat_n_mut(&mut bar_pe).fill(Complex::zero());
            S::mat_np1_mut(&mut bar_mp).fill(Complex::zero());
            S::vec_n_mut(&mut bar_pv).fill(Complex::zero());
            S::vec_n_mut(&mut bar_rhs_v).fill(Complex::zero());

            // 1+2. Exact combined adjoint of G_new = sym(G + E * WG * E^T).
            for i in 0..n {
                for j in 0..n {
                    let s = (bar_st.g_mat[i * n + j] + bar_st.g_mat[j * n + i]) * 0.5;
                    bar_g_sym[i * n + j] = s;
                    bar_prev.g_mat[i * n + j] = s;
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + bar_g_sym[i * n + k] * step_e_mat[k * n + j];
                    }
                    t_ge[i * n + j] = s;
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let tg = t_ge[i * n + j];
                    for k in 0..n {
                        bar_prev.e_mat[i * n + k] = bar_prev.e_mat[i * n + k]
                            + tg * (step_wg[j * n + k] + step_wg[k * n + j]);
                    }
                }
            }
            for j in 0..n {
                for k in 0..n {
                    let mut s = Complex::zero();
                    for i in 0..n {
                        s = s + step_e_mat[i * n + j] * t_ge[i * n + k];
                    }
                    bar_wg[j * n + k] = s;
                }
            }

            // 3. WG = W * G
            for i in 0..n {
                for j in 0..n {
                    let b = bar_wg[i * n + j];
                    for k in 0..n {
                        bar_w[i * n + k] = bar_w[i * n + k] + b * step_g_mat[k * n + j];
                        bar_prev.g_mat[k * n + j] =
                            bar_prev.g_mat[k * n + j] + step_w_inv[i * n + k] * b;
                    }
                }
            }

            // 4. E_new = E * PE, ev_new = ev + E * pv
            for i in 0..n {
                let bev = bar_st.e_vec[i];
                bar_prev.e_vec[i] = bar_prev.e_vec[i] + bev;
                for k in 0..n {
                    bar_prev.e_mat[i * n + k] = bar_prev.e_mat[i * n + k] + bev * step_pv[k];
                    bar_pv[k] = bar_pv[k] + step_e_mat[i * n + k] * bev;
                }
                for j in 0..n {
                    let be = bar_st.e_mat[i * n + j];
                    for k in 0..n {
                        bar_prev.e_mat[i * n + k] =
                            bar_prev.e_mat[i * n + k] + be * step_pe[k * n + j];
                        bar_pe[k * n + j] = bar_pe[k * n + j] + step_e_mat[i * n + k] * be;
                    }
                }
            }

            // 5. M_new = sym(M + E_hat^T * MP)
            for i in 0..np1 {
                for j in 0..np1 {
                    let s = (bar_st.m_hat[i * np1 + j] + bar_st.m_hat[j * np1 + i]) * 0.5;
                    bar_m_sym[i * np1 + j] = s;
                    bar_prev.m_hat[i * np1 + j] = s;
                }
            }
            for i in 0..n {
                for j in 0..np1 {
                    let bm = bar_m_sym[i * np1 + j];
                    for k in 0..n {
                        bar_prev.e_mat[k * n + i] =
                            bar_prev.e_mat[k * n + i] + bm * step_mp[k * np1 + j];
                        bar_mp[k * np1 + j] = bar_mp[k * np1 + j] + step_e_mat[k * n + i] * bm;
                    }
                }
            }
            for j in 0..np1 {
                let bm = bar_m_sym[n * np1 + j];
                bar_mp[n * np1 + j] = bar_mp[n * np1 + j] + bm;
                for k in 0..n {
                    bar_prev.e_vec[k] = bar_prev.e_vec[k] + bm * step_mp[k * np1 + j];
                    bar_mp[k * np1 + j] = bar_mp[k * np1 + j] + step_e_vec[k] * bm;
                }
            }

            // 6. MP = M * P
            for i in 0..np1 {
                for j in 0..n {
                    let b = bar_mp[i * np1 + j];
                    for k in 0..n {
                        bar_prev.m_hat[i * np1 + k] =
                            bar_prev.m_hat[i * np1 + k] + b * step_pe[k * n + j];
                        bar_pe[k * n + j] = bar_pe[k * n + j] + step_m_hat[i * np1 + k] * b;
                    }
                }
                let bn = bar_mp[i * np1 + n];
                bar_prev.m_hat[i * np1 + n] = bar_prev.m_hat[i * np1 + n] + bn;
                for k in 0..n {
                    bar_prev.m_hat[i * np1 + k] = bar_prev.m_hat[i * np1 + k] + bn * step_pv[k];
                    bar_pv[k] = bar_pv[k] + step_m_hat[i * np1 + k] * bn;
                }
            }

            // 7. pv = W * rhs_v, rhs_v = ev + G * psi
            for i in 0..n {
                let bp = bar_pv[i];
                for k in 0..n {
                    bar_w[i * n + k] = bar_w[i * n + k] + bp * step_rhs_v[k];
                    bar_rhs_v[k] = bar_rhs_v[k] + step_w_inv[i * n + k] * bp;
                }
            }
            for i in 0..n {
                let br = bar_rhs_v[i];
                bar_prev.e_vec[i] = bar_prev.e_vec[i] + br;
                for k in 0..n {
                    bar_prev.g_mat[i * n + k] =
                        bar_prev.g_mat[i * n + k] + br * step_m_hat[k * np1 + n];
                    bar_prev.m_hat[k * np1 + n] =
                        bar_prev.m_hat[k * np1 + n] + br * step_g_mat[i * n + k];
                }
            }

            // 8. PE = W * E
            for i in 0..n {
                for j in 0..n {
                    let b = bar_pe[i * n + j];
                    for k in 0..n {
                        bar_w[i * n + k] = bar_w[i * n + k] + b * step_e_mat[k * n + j];
                        bar_prev.e_mat[k * n + j] =
                            bar_prev.e_mat[k * n + j] + step_w_inv[i * n + k] * b;
                    }
                }
            }

            // 9. alpha_new = 2 * alpha - 0.5 * ln_det, W = (I - B)^{-1}, ln_det = ln det(I - B)
            bar_prev.alpha = bar_st.alpha * 2.0;
            let bar_ln_det = bar_st.alpha * -0.5;
            for i in 0..n {
                for k in 0..n {
                    let mut s = Complex::zero();
                    for p in 0..n {
                        s = s + step_w_inv[p * n + i] * bar_w[p * n + k];
                    }
                    tmp_wt_bw[i * n + k] = s;
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let mut s = -bar_ln_det * step_w_inv[j * n + i];
                    for k in 0..n {
                        s = s + tmp_wt_bw[i * n + k] * step_w_inv[j * n + k];
                    }
                    bar_b[i * n + j] = s;
                }
            }

            // 10. B = G * M_{0..n, 0..n}
            for i in 0..n {
                for j in 0..n {
                    let bb = bar_b[i * n + j];
                    for k in 0..n {
                        bar_prev.g_mat[i * n + k] =
                            bar_prev.g_mat[i * n + k] + bb * step_m_hat[k * np1 + j];
                        bar_prev.m_hat[k * np1 + j] =
                            bar_prev.m_hat[k * np1 + j] + step_g_mat[i * n + k] * bb;
                    }
                }
            }

            std::mem::swap(&mut bar_st, &mut bar_prev);
        }

        Ok(bar_st)
    })?;

    // Reverse 2 RK4 substeps.
    let mut bar_a_tilde = shape.mat_n();
    let mut bar_mu_tilde = shape.vec_n();
    let mut bar_q0_hat = shape.mat_np1();
    let mut bar_lam_eta = Complex::zero();
    let mut bar_sub_dt = Complex::zero();

    let mut row_m = shape.vec_np1();
    let mut ms = shape.vec_np1();
    let mut row_e = shape.vec_n();
    let mut es = shape.vec_n();
    let mut bar_ms = shape.vec_np1();
    let mut bar_es = shape.vec_n();
    let mut bm_sym = shape.mat_np1();

    let mut rhs_vjp =
        |st: &SdaStateF64<S>, bar_out: &SdaStateF64<S>, bar_in: &mut SdaStateF64<S>| {
            bar_in.fill_zero();
            let lam_eta = coeffs.lam_eta;

            for i in 0..np1 {
                let mut s = Complex::zero();
                for j in 0..n {
                    s = s + st.m_hat[i * np1 + j];
                }
                row_m[i] = s;
                ms[i] = s * lam_eta;
                bar_ms[i] = Complex::zero();
            }
            for i in 0..n {
                let mut s = Complex::zero();
                for j in 0..n {
                    s = s + st.e_mat[i * n + j];
                }
                row_e[i] = s;
                es[i] = s * lam_eta;
                bar_es[i] = Complex::zero();
            }

            let mut sum_ms = Complex::zero();
            for i in 0..n {
                sum_ms = sum_ms + ms[i];
                bar_ms[i] = bar_ms[i] + bar_out.alpha * (0.5 * lam_eta);
            }
            bar_lam_eta = bar_lam_eta + bar_out.alpha * (sum_ms * 0.5);

            for i in 0..n {
                for j in 0..n {
                    let b = bar_out.e_mat[i * n + j];
                    bar_es[i] = bar_es[i] + b * ms[j];
                    bar_ms[j] = bar_ms[j] + b * es[i];
                    for k in 0..n {
                        bar_in.e_mat[i * n + k] =
                            bar_in.e_mat[i * n + k] + b * coeffs.a_tilde[k * n + j];
                        bar_a_tilde[k * n + j] = bar_a_tilde[k * n + j] + st.e_mat[i * n + k] * b;
                    }
                }
            }

            for i in 0..n {
                let b = bar_out.e_vec[i];
                bar_es[i] = bar_es[i] + b * ms[n];
                bar_ms[n] = bar_ms[n] + b * es[i];
                for k in 0..n {
                    bar_in.e_mat[i * n + k] = bar_in.e_mat[i * n + k] + b * coeffs.mu_tilde[k];
                    bar_mu_tilde[k] = bar_mu_tilde[k] + st.e_mat[i * n + k] * b;
                }
            }

            for i in 0..n {
                for j in 0..n {
                    let bg = (bar_out.g_mat[i * n + j] + bar_out.g_mat[j * n + i]) * 0.5;
                    bar_es[i] = bar_es[i] + bg * (es[j] * 2.0);
                }
            }

            for i in 0..n {
                bar_lam_eta = bar_lam_eta + bar_es[i] * row_e[i];
                let bes_l = bar_es[i] * lam_eta;
                for j in 0..n {
                    bar_in.e_mat[i * n + j] = bar_in.e_mat[i * n + j] + bes_l;
                }
            }

            // Exact symmetry-exploiting adjoint of dM = Q0_hat + A_hat^T M + M A_hat + ms * ms^T:
            // Since M and bm = sym(bar_out.m_hat) are symmetric:
            //   bar_M += (A_hat * bm) + (A_hat * bm)^T,
            //   bar_A_hat += 2 * (M * bm).
            for i in 0..np1 {
                for j in 0..np1 {
                    let bm = (bar_out.m_hat[i * np1 + j] + bar_out.m_hat[j * np1 + i]) * 0.5;
                    bm_sym[i * np1 + j] = bm;
                    bar_q0_hat[i * np1 + j] = bar_q0_hat[i * np1 + j] + bm;
                    bar_ms[i] = bar_ms[i] + bm * (ms[j] * 2.0);
                }
            }
            for k in 0..n {
                for j in 0..np1 {
                    let mut t_ab = coeffs.mu_tilde[k] * bm_sym[n * np1 + j];
                    for i in 0..n {
                        t_ab = t_ab + coeffs.a_tilde[k * n + i] * bm_sym[i * np1 + j];
                    }
                    bar_in.m_hat[k * np1 + j] = bar_in.m_hat[k * np1 + j] + t_ab;
                    bar_in.m_hat[j * np1 + k] = bar_in.m_hat[j * np1 + k] + t_ab;
                }
                for i in 0..n {
                    let mut mb = Complex::zero();
                    for j in 0..np1 {
                        mb = mb + st.m_hat[k * np1 + j] * bm_sym[i * np1 + j];
                    }
                    bar_a_tilde[k * n + i] = bar_a_tilde[k * n + i] + mb * 2.0;
                }
                let mut mb_n = Complex::zero();
                for j in 0..np1 {
                    mb_n = mb_n + st.m_hat[k * np1 + j] * bm_sym[n * np1 + j];
                }
                bar_mu_tilde[k] = bar_mu_tilde[k] + mb_n * 2.0;
            }

            for i in 0..np1 {
                bar_lam_eta = bar_lam_eta + bar_ms[i] * row_m[i];
                let bms_l = bar_ms[i] * lam_eta;
                for j in 0..n {
                    bar_in.m_hat[i * np1 + j] = bar_in.m_hat[i * np1 + j] + bms_l;
                }
            }
        };

    let mut bar_k = SdaStateF64::zero(shape);
    let mut bar_st3 = SdaStateF64::zero(shape);
    let mut bar_st2 = SdaStateF64::zero(shape);
    let mut bar_st1 = SdaStateF64::zero(shape);
    let mut bar_st0_rhs = SdaStateF64::zero(shape);

    for (sub_idx, rec) in rk4_tape.iter().enumerate().rev() {
        if let Some(ks) = rk4_ks.as_ref() {
            let krec = &ks[sub_idx];
            bar_sub_dt = bar_sub_dt
                + (bar_st.inner(shape, &krec.st0)
                    + bar_st.inner(shape, &krec.st1) * 2.0
                    + bar_st.inner(shape, &krec.st2) * 2.0
                    + bar_st.inner(shape, &krec.st3))
                    * (1.0 / 6.0);
        }

        bar_st.scale_into(shape, sub_dt / 6.0, &mut bar_k);
        rhs_vjp(&rec.st3, &bar_k, &mut bar_st3);

        if let Some(ks) = rk4_ks.as_ref() {
            bar_sub_dt = bar_sub_dt + bar_st3.inner(shape, &ks[sub_idx].st2);
        }
        SdaStateF64::comb_into(shape, &bar_st, sub_dt / 3.0, &bar_st3, sub_dt, &mut bar_k);
        rhs_vjp(&rec.st2, &bar_k, &mut bar_st2);

        if let Some(ks) = rk4_ks.as_ref() {
            bar_sub_dt = bar_sub_dt + bar_st2.inner(shape, &ks[sub_idx].st1) * 0.5;
        }
        SdaStateF64::comb_into(
            shape,
            &bar_st,
            sub_dt / 3.0,
            &bar_st2,
            0.5 * sub_dt,
            &mut bar_k,
        );
        rhs_vjp(&rec.st1, &bar_k, &mut bar_st1);

        if let Some(ks) = rk4_ks.as_ref() {
            bar_sub_dt = bar_sub_dt + bar_st1.inner(shape, &ks[sub_idx].st0) * 0.5;
        }
        SdaStateF64::comb_into(
            shape,
            &bar_st,
            sub_dt / 6.0,
            &bar_st1,
            0.5 * sub_dt,
            &mut bar_k,
        );
        rhs_vjp(&rec.st0, &bar_k, &mut bar_st0_rhs);

        bar_st.add_four_in_place(shape, &bar_st1, &bar_st2, &bar_st3, &bar_st0_rhs);
    }

    backprop_sda_coeffs_to_params(
        primal,
        u_cf,
        q,
        need_expiry,
        need_factors,
        scale_pow2,
        &coeffs.w_hat[..np1],
        coeffs.two_q_a,
        coeffs.rank1_coeff,
        coeffs.tilt_coeff,
        coeffs.sqrt_a,
        coeffs.lam_eta,
        S::mat_np1_slice(&bar_q0_hat),
        S::mat_n_slice(&bar_a_tilde),
        S::vec_n_slice(&bar_mu_tilde),
        bar_lam_eta,
        bar_sub_dt,
        out,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn backprop_sda_coeffs_to_params(
    primal: &QrhPrimalParams,
    u_cf: Complex<f64>,
    q: Complex<f64>,
    need_expiry: bool,
    need_factors: bool,
    scale_pow2: f64,
    w_hat: &[f64],
    two_q_a: Complex<f64>,
    rank1_coeff: Complex<f64>,
    tilt_coeff: Complex<f64>,
    sqrt_a: f64,
    lam_eta: f64,
    bar_q0_hat: &[Complex<f64>],
    bar_a_tilde: &[Complex<f64>],
    bar_mu_tilde: &[Complex<f64>],
    mut bar_lam_eta: Complex<f64>,
    bar_sub_dt: Complex<f64>,
    out: &mut QrhAdjointGrads,
) {
    let n = primal.n;
    let np1 = n + 1;
    out.bar_expiry = if need_expiry {
        bar_sub_dt * (0.5 * scale_pow2)
    } else {
        Complex::zero()
    };

    let mut bar_two_q_a = Complex::zero();
    let mut bar_w_hat = [Complex::<f64>::zero(); MAX_FACTORS + 1];
    for i in 0..np1 {
        for j in 0..np1 {
            let bq = bar_q0_hat[i * np1 + j];
            bar_two_q_a = bar_two_q_a + bq * (w_hat[i] * w_hat[j]);
            bar_w_hat[i] = bar_w_hat[i] + bq * (two_q_a * w_hat[j]);
            bar_w_hat[j] = bar_w_hat[j] + bq * (two_q_a * w_hat[i]);
        }
    }
    let bar_q = bar_two_q_a * (2.0 * primal.a);
    let mut bar_a = bar_two_q_a * (q * 2.0);
    let mut bar_b = -bar_w_hat[n];
    if need_factors {
        out.bar_weights[..n].copy_from_slice(&bar_w_hat[..n]);
    }

    let mut bar_rank1_coeff = Complex::zero();
    for i in 0..n {
        if need_factors {
            out.bar_gammas[i] = -bar_a_tilde[i * n + i];
        }
        for j in 0..n {
            let ba = bar_a_tilde[i * n + j];
            bar_rank1_coeff = bar_rank1_coeff + ba * primal.weights[j];
            if need_factors {
                out.bar_weights[j] = out.bar_weights[j] + ba * rank1_coeff;
            }
        }
    }

    let mut bar_mu_entry = Complex::zero();
    for &bm in &bar_mu_tilde[..n] {
        bar_mu_entry = bar_mu_entry + bm;
    }
    let mut bar_lambda = bar_mu_entry * primal.theta0 - bar_rank1_coeff;
    let bar_theta0 = bar_mu_entry * primal.lambda;
    let bar_tilt_coeff = bar_rank1_coeff - bar_mu_entry * primal.b;
    bar_b = bar_b - bar_mu_entry * tilt_coeff;

    let bar_u_cf = bar_tilt_coeff * (primal.rho * sqrt_a * lam_eta) + bar_q * (u_cf - 0.5);
    let bar_rho = bar_tilt_coeff * (u_cf * (sqrt_a * lam_eta));
    let bar_sqrt_a = bar_tilt_coeff * (u_cf * (primal.rho * lam_eta));
    bar_a = bar_a + bar_sqrt_a * (0.5 / sqrt_a);
    bar_lam_eta = bar_lam_eta + bar_tilt_coeff * (u_cf * (primal.rho * sqrt_a));

    bar_lambda = bar_lambda + bar_lam_eta * primal.eta;
    let bar_eta = bar_lam_eta * primal.lambda;

    out.bar_a = bar_a;
    out.bar_b = bar_b;
    out.bar_lambda = bar_lambda;
    out.bar_theta0 = bar_theta0;
    out.bar_eta = bar_eta;
    out.bar_rho = bar_rho;
    out.bar_u_cf = bar_u_cf;
}

#[inline]
pub(super) fn solve_riccati_sda_complex_adjoint_into(
    primal: &QrhPrimalParams,
    u_cf: Complex<f64>,
    q: Complex<f64>,
    expiry: f64,
    need_expiry: bool,
    need_factors: bool,
    out: &mut QrhAdjointGrads,
) -> Result<(), ModelsError> {
    match primal.n {
        1 => solve_riccati_sda_complex_adjoint_impl(
            FixedShape::<1, 2, 1, 4>,
            primal,
            u_cf,
            q,
            expiry,
            need_expiry,
            need_factors,
            out,
        ),
        2 => solve_riccati_sda_complex_adjoint_impl(
            FixedShape::<2, 3, 4, 9>,
            primal,
            u_cf,
            q,
            expiry,
            need_expiry,
            need_factors,
            out,
        ),
        3 => solve_riccati_sda_complex_adjoint_impl(
            FixedShape::<3, 4, 9, 16>,
            primal,
            u_cf,
            q,
            expiry,
            need_expiry,
            need_factors,
            out,
        ),
        4 => solve_riccati_sda_complex_adjoint_impl(
            FixedShape::<4, 5, 16, 25>,
            primal,
            u_cf,
            q,
            expiry,
            need_expiry,
            need_factors,
            out,
        ),
        n => solve_riccati_sda_complex_adjoint_impl(
            DynShape { n },
            primal,
            u_cf,
            q,
            expiry,
            need_expiry,
            need_factors,
            out,
        ),
    }
}

/// Exact holomorphic reverse-mode adjoint of the Redheffer doubling Riccati ODE in pure
/// `Complex<f64>`, lifting both real and imaginary parts into first-order `<T: Real>` via
/// `T::lift_jet2_fn` in O(1) cost independent of AD lane count.
pub(super) fn solve_riccati_sda_complex_adjoint<T: Real>(
    model: &QrhMatrixRiccatiModel<T>,
    primal: &QrhPrimalParams,
    u_cf_t: Complex<T>,
    q_t: Complex<T>,
    expiry_t: T,
) -> Result<Complex<T>, ModelsError> {
    let n = primal.n;
    let u_cf = Complex::new(u_cf_t.re.val(), u_cf_t.im.val());
    let q = Complex::new(q_t.re.val(), q_t.im.val());
    let expiry = expiry_t.val();
    let need_expiry = expiry_t.has_nonzero_derivative_lanes();
    let need_factors = model.weights.iter().any(Real::has_nonzero_derivative_lanes)
        || model.gammas.iter().any(Real::has_nonzero_derivative_lanes)
        || model
            .initial_factors
            .iter()
            .any(Real::has_nonzero_derivative_lanes);

    let mut grads = QrhAdjointGrads::zeroed();
    solve_riccati_sda_complex_adjoint_into(
        primal,
        u_cf,
        q,
        expiry,
        need_expiry,
        need_factors,
        &mut grads,
    )?;

    const MAX_SLOTS: usize = 9 + 3 * MAX_FACTORS;
    let mut inputs = [T::zero(); MAX_SLOTS];
    let mut grad_re = [0.0_f64; MAX_SLOTS];
    let mut grad_im = [0.0_f64; MAX_SLOTS];
    let mut count = 0usize;
    let mut push_real = |x: T, g: Complex<f64>| {
        if x.has_nonzero_derivative_lanes() {
            inputs[count] = x;
            grad_re[count] = g.re;
            grad_im[count] = g.im;
            count += 1;
        }
    };
    push_real(model.a, grads.bar_a);
    push_real(model.b, grads.bar_b);
    push_real(model.lambda, grads.bar_lambda);
    push_real(model.theta0, grads.bar_theta0);
    push_real(model.eta, grads.bar_eta);
    push_real(model.rho, grads.bar_rho);
    push_real(expiry_t, grads.bar_expiry);
    push_real(u_cf_t.re, grads.bar_u_cf);
    push_real(
        u_cf_t.im,
        Complex::new(-grads.bar_u_cf.im, grads.bar_u_cf.re),
    );
    if need_factors {
        for i in 0..n {
            push_real(model.weights[i], grads.bar_weights[i]);
            push_real(model.gammas[i], grads.bar_gammas[i]);
            push_real(model.initial_factors[i], grads.bar_y0[i]);
        }
    }

    if !grads.val.re.is_finite()
        || !grads.val.im.is_finite()
        || !grad_re[..count].iter().all(|g| g.is_finite())
        || !grad_im[..count].iter().all(|g| g.is_finite())
    {
        return Err(ModelsError::InvalidInput(
            "non-finite adjoint gradient in QRH Matrix-Riccati solver",
        ));
    }

    let active_in = &inputs[..count];
    let re = T::lift_jet2_fn(
        active_in,
        grads.val.re,
        |i| ScaledJetCoeff::from_f64(grad_re[i]),
        |_, _| ScaledJetCoeff::ZERO,
    );
    let im = T::lift_jet2_fn(
        active_in,
        grads.val.im,
        |i| ScaledJetCoeff::from_f64(grad_im[i]),
        |_, _| ScaledJetCoeff::ZERO,
    );
    Ok(q_t * (model.c * expiry_t) + Complex::new(re, im))
}
