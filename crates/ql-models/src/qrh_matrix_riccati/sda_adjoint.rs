use super::sda_primal::{
    QrhPrimalParams, SdaCoeffsF64, SdaCoeffsFixed, SdaComplexStateF64, SdaStateFixed, SmallBuf,
    complex_lu_invert_and_det_f64, sda_add_scaled_f64, sda_doubling_count,
    unwrapped_ln_det_i_minus_b_f64, with_qrh_dbl_tape,
};
use super::{MAX_FACTORS, QrhMatrixRiccatiModel};
use crate::{Complex, ModelsError};
use ql_ad::{Real, ScaledJetCoeff};

#[derive(Clone)]
struct Rk4SubstepTape {
    st0: SdaComplexStateF64,
    st1: SdaComplexStateF64,
    st2: SdaComplexStateF64,
    st3: SdaComplexStateF64,
    k1: SdaComplexStateF64,
    k2: SdaComplexStateF64,
    k3: SdaComplexStateF64,
    k4: SdaComplexStateF64,
}

/// Flat contiguous layout offsets for one Redheffer doubling tape frame inside a
/// single stack-backed `SmallBuf<Complex<f64>, 1024>` arena (zero heap allocations for `n <= 3`).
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
    off_ewg: usize,
    stride: usize,
}

impl DoublingTapeLayout {
    #[inline]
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
        let off_ewg = off_wg + n2;
        let stride = off_ewg + n2;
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
            off_ewg,
            stride,
        }
    }
}

#[inline]
fn sda_inner_f64(a: &SdaComplexStateF64, b: &SdaComplexStateF64) -> Complex<f64> {
    let mut acc = a.alpha * b.alpha;
    for (&x, &y) in a.m_hat.as_slice().iter().zip(b.m_hat.as_slice()) {
        acc = acc + x * y;
    }
    for (&x, &y) in a.e_mat.as_slice().iter().zip(b.e_mat.as_slice()) {
        acc = acc + x * y;
    }
    for (&x, &y) in a.e_vec.as_slice().iter().zip(b.e_vec.as_slice()) {
        acc = acc + x * y;
    }
    for (&x, &y) in a.g_mat.as_slice().iter().zip(b.g_mat.as_slice()) {
        acc = acc + x * y;
    }
    acc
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

#[derive(Copy, Clone)]
struct Rk4StatesFixed<const N: usize, const N2: usize, const NP1_2: usize> {
    st0: SdaStateFixed<N, N2, NP1_2>,
    st1: SdaStateFixed<N, N2, NP1_2>,
    st2: SdaStateFixed<N, N2, NP1_2>,
    st3: SdaStateFixed<N, N2, NP1_2>,
}

impl<const N: usize, const N2: usize, const NP1_2: usize> Rk4StatesFixed<N, N2, NP1_2> {
    #[inline]
    fn zero() -> Self {
        let z = SdaStateFixed::zero();
        Self {
            st0: z,
            st1: z,
            st2: z,
            st3: z,
        }
    }
}

#[allow(clippy::needless_range_loop)]
fn solve_riccati_sda_complex_adjoint_fixed<
    const N: usize,
    const NP1: usize,
    const N2: usize,
    const NP1_2: usize,
>(
    primal: &QrhPrimalParams,
    u_cf: Complex<f64>,
    q: Complex<f64>,
    expiry: f64,
    need_expiry: bool,
    need_factors: bool,
    out: &mut QrhAdjointGrads,
) -> Result<(), ModelsError> {
    let coeffs = SdaCoeffsFixed::<N, NP1, N2, NP1_2>::build(primal, u_cf, q);
    let k_double = sda_doubling_count(primal, u_cf, q, expiry);
    let scale_pow2 = 2.0_f64.powi(-(k_double as i32));
    let h_base = expiry * scale_pow2;
    let sub_dt = h_base * 0.5;
    let w_rk = sub_dt / 6.0;

    let mut state = SdaStateFixed::<N, N2, NP1_2>::initial();
    let mut rk4_tape = [Rk4StatesFixed::<N, N2, NP1_2>::zero(); 2];
    let mut rk4_ks: Option<[Rk4StatesFixed<N, N2, NP1_2>; 2]> = if need_expiry {
        Some([Rk4StatesFixed::<N, N2, NP1_2>::zero(); 2])
    } else {
        None
    };
    let mut k1 = SdaStateFixed::<N, N2, NP1_2>::zero();
    let mut k2 = SdaStateFixed::<N, N2, NP1_2>::zero();
    let mut k3 = SdaStateFixed::<N, N2, NP1_2>::zero();
    let mut k4 = SdaStateFixed::<N, N2, NP1_2>::zero();
    for (sub_idx, rec) in rk4_tape.iter_mut().enumerate() {
        rec.st0 = state;
        coeffs.rhs_into(&rec.st0, &mut k1);
        rec.st0.add_scaled(&k1, sub_dt * 0.5, &mut rec.st1);
        coeffs.rhs_into(&rec.st1, &mut k2);
        rec.st0.add_scaled(&k2, sub_dt * 0.5, &mut rec.st2);
        coeffs.rhs_into(&rec.st2, &mut k3);
        rec.st0.add_scaled(&k3, sub_dt, &mut rec.st3);
        coeffs.rhs_into(&rec.st3, &mut k4);

        if let Some(ks) = rk4_ks.as_mut() {
            ks[sub_idx].st0 = k1;
            ks[sub_idx].st1 = k2;
            ks[sub_idx].st2 = k3;
            ks[sub_idx].st3 = k4;
        }

        for idx in 0..NP1_2 {
            state.m_hat[idx] = rec.st0.m_hat[idx]
                + (k1.m_hat[idx] + k2.m_hat[idx] * 2.0 + k3.m_hat[idx] * 2.0 + k4.m_hat[idx])
                    * w_rk;
        }
        for idx in 0..N2 {
            state.e_mat[idx] = rec.st0.e_mat[idx]
                + (k1.e_mat[idx] + k2.e_mat[idx] * 2.0 + k3.e_mat[idx] * 2.0 + k4.e_mat[idx])
                    * w_rk;
            state.g_mat[idx] = rec.st0.g_mat[idx]
                + (k1.g_mat[idx] + k2.g_mat[idx] * 2.0 + k3.g_mat[idx] * 2.0 + k4.g_mat[idx])
                    * w_rk;
        }
        for idx in 0..N {
            state.e_vec[idx] = rec.st0.e_vec[idx]
                + (k1.e_vec[idx] + k2.e_vec[idx] * 2.0 + k3.e_vec[idx] * 2.0 + k4.e_vec[idx])
                    * w_rk;
        }
        state.alpha =
            rec.st0.alpha + (k1.alpha + k2.alpha * 2.0 + k3.alpha * 2.0 + k4.alpha) * w_rk;
    }

    let off_e = NP1_2;
    let off_ev = off_e + N2;
    let off_g = off_ev + N;
    let off_w = off_g + N2;
    let off_pe = off_w + N2;
    let off_rhs_v = off_pe + N2;
    let off_pv = off_rhs_v + N;
    let off_mp = off_pv + N;
    let off_wg = off_mp + NP1_2;
    let stride = off_wg + N2;

    let mut bar_st = with_qrh_dbl_tape((k_double as usize) * stride, |arena| {
        let mut b_mat = [Complex::zero(); N2];
        let mut i_minus_b = [Complex::zero(); N2];
        let mut w_inv = [Complex::zero(); N2];
        let mut pe = [Complex::zero(); N2];
        let mut rhs_v = [Complex::zero(); N];
        let mut pv = [Complex::zero(); N];
        let mut mp = [Complex::zero(); NP1_2];
        let mut m_new = [Complex::zero(); NP1_2];
        let mut e_new = [Complex::zero(); N2];
        let mut ev_new = [Complex::zero(); N];
        let mut wg = [Complex::zero(); N2];
        let mut ewg = [Complex::zero(); N2];
        let mut g_new = [Complex::zero(); N2];

        for step_idx in 0..(k_double as usize) {
            for i in 0..N {
                for j in 0..N {
                    let mut s = Complex::zero();
                    for k in 0..N {
                        s = s + state.g_mat[i * N + k] * state.m_hat[k * NP1 + j];
                    }
                    b_mat[i * N + j] = s;
                    let diag = if i == j {
                        Complex::one()
                    } else {
                        Complex::zero()
                    };
                    i_minus_b[i * N + j] = diag - s;
                }
            }
            let det_ib = complex_lu_invert_and_det_f64(&i_minus_b, N, &mut w_inv)?;
            let ln_det = unwrapped_ln_det_i_minus_b_f64(&b_mat, N, det_ib)?;
            state.alpha = state.alpha * 2.0 - ln_det * 0.5;

            for i in 0..N {
                for j in 0..N {
                    let mut s = Complex::zero();
                    for k in 0..N {
                        s = s + w_inv[i * N + k] * state.e_mat[k * N + j];
                    }
                    pe[i * N + j] = s;
                }
            }
            for i in 0..N {
                let mut gp = Complex::zero();
                for k in 0..N {
                    gp = gp + state.g_mat[i * N + k] * state.m_hat[k * NP1 + N];
                }
                rhs_v[i] = state.e_vec[i] + gp;
            }
            for i in 0..N {
                let mut s = Complex::zero();
                for k in 0..N {
                    s = s + w_inv[i * N + k] * rhs_v[k];
                }
                pv[i] = s;
            }

            for i in 0..NP1 {
                for j in 0..N {
                    let mut s = Complex::zero();
                    for k in 0..N {
                        s = s + state.m_hat[i * NP1 + k] * pe[k * N + j];
                    }
                    mp[i * NP1 + j] = s;
                }
                let mut last = state.m_hat[i * NP1 + N];
                for k in 0..N {
                    last = last + state.m_hat[i * NP1 + k] * pv[k];
                }
                mp[i * NP1 + N] = last;
            }

            for i in 0..NP1 {
                for j in 0..NP1 {
                    let mut add = Complex::zero();
                    if i < N {
                        for k in 0..N {
                            add = add + state.e_mat[k * N + i] * mp[k * NP1 + j];
                        }
                    } else {
                        for k in 0..N {
                            add = add + state.e_vec[k] * mp[k * NP1 + j];
                        }
                        add = add + mp[N * NP1 + j];
                    }
                    m_new[i * NP1 + j] = state.m_hat[i * NP1 + j] + add;
                }
            }
            for i in 0..NP1 {
                for j in (i + 1)..NP1 {
                    let avg = (m_new[i * NP1 + j] + m_new[j * NP1 + i]) * 0.5;
                    m_new[i * NP1 + j] = avg;
                    m_new[j * NP1 + i] = avg;
                }
            }

            for i in 0..N {
                let mut sv = state.e_vec[i];
                for k in 0..N {
                    sv = sv + state.e_mat[i * N + k] * pv[k];
                }
                ev_new[i] = sv;
                for j in 0..N {
                    let mut s = Complex::zero();
                    for k in 0..N {
                        s = s + state.e_mat[i * N + k] * pe[k * N + j];
                    }
                    e_new[i * N + j] = s;
                }
            }

            for i in 0..N {
                for j in 0..N {
                    let mut s = Complex::zero();
                    for k in 0..N {
                        s = s + w_inv[i * N + k] * state.g_mat[k * N + j];
                    }
                    wg[i * N + j] = s;
                }
            }
            for i in 0..N {
                for j in 0..N {
                    let mut s = Complex::zero();
                    for k in 0..N {
                        s = s + state.e_mat[i * N + k] * wg[k * N + j];
                    }
                    ewg[i * N + j] = s;
                }
            }
            for i in 0..N {
                for j in i..N {
                    let mut s = Complex::zero();
                    for k in 0..N {
                        s = s + ewg[i * N + k] * state.e_mat[j * N + k];
                    }
                    let val = state.g_mat[i * N + j] + s;
                    g_new[i * N + j] = val;
                    g_new[j * N + i] = val;
                }
            }

            let base = step_idx * stride;
            let frame = &mut arena[base..(base + stride)];
            frame[..NP1_2].copy_from_slice(&state.m_hat);
            frame[off_e..off_e + N2].copy_from_slice(&state.e_mat);
            frame[off_ev..off_ev + N].copy_from_slice(&state.e_vec);
            frame[off_g..off_g + N2].copy_from_slice(&state.g_mat);
            frame[off_w..off_w + N2].copy_from_slice(&w_inv);
            frame[off_pe..off_pe + N2].copy_from_slice(&pe);
            frame[off_rhs_v..off_rhs_v + N].copy_from_slice(&rhs_v);
            frame[off_pv..off_pv + N].copy_from_slice(&pv);
            frame[off_mp..off_mp + NP1_2].copy_from_slice(&mp);
            frame[off_wg..off_wg + N2].copy_from_slice(&wg);

            state.m_hat = m_new;
            state.e_mat = e_new;
            state.e_vec = ev_new;
            state.g_mat = g_new;
        }

        // Terminal readout: f = alpha + 0.5 * y0_hat^T * M_hat * y0_hat.
        let mut quad = Complex::zero();
        for i in 0..NP1 {
            let mut row = Complex::zero();
            for j in 0..NP1 {
                row = row + state.m_hat[i * NP1 + j] * coeffs.y0_hat[j];
            }
            quad = quad + row * coeffs.y0_hat[i];
            if need_factors && i < N {
                out.bar_y0[i] = row;
            }
        }
        out.val = state.alpha + quad * 0.5;

        // Seed terminal holomorphic adjoints.
        let mut bar_st = SdaStateFixed::<N, N2, NP1_2>::zero();
        bar_st.alpha = Complex::one();
        for i in 0..NP1 {
            for j in 0..NP1 {
                bar_st.m_hat[i * NP1 + j] =
                    Complex::from_real(0.5 * coeffs.y0_hat[i] * coeffs.y0_hat[j]);
            }
        }

        // Reverse Redheffer doublings over the reusable thread-local arena using fixed-length
        // array views so LLVM eliminates every inner-loop bounds check.
        for step_idx in (0..(k_double as usize)).rev() {
            let base = step_idx * stride;
            let frame = &arena[base..(base + stride)];
            let step_m_hat: &[Complex<f64>; NP1_2] = frame[..NP1_2].try_into().unwrap();
            let step_e_mat: &[Complex<f64>; N2] = frame[off_e..off_e + N2].try_into().unwrap();
            let step_e_vec: &[Complex<f64>; N] = frame[off_ev..off_ev + N].try_into().unwrap();
            let step_g_mat: &[Complex<f64>; N2] = frame[off_g..off_g + N2].try_into().unwrap();
            let step_w_inv: &[Complex<f64>; N2] = frame[off_w..off_w + N2].try_into().unwrap();
            let step_pe: &[Complex<f64>; N2] = frame[off_pe..off_pe + N2].try_into().unwrap();
            let step_rhs_v: &[Complex<f64>; N] =
                frame[off_rhs_v..off_rhs_v + N].try_into().unwrap();
            let step_pv: &[Complex<f64>; N] = frame[off_pv..off_pv + N].try_into().unwrap();
            let step_mp: &[Complex<f64>; NP1_2] = frame[off_mp..off_mp + NP1_2].try_into().unwrap();
            let step_wg: &[Complex<f64>; N2] = frame[off_wg..off_wg + N2].try_into().unwrap();

            let mut bar_prev = SdaStateFixed::<N, N2, NP1_2>::zero();
            let mut bar_m_sym = [Complex::zero(); NP1_2];
            let mut bar_g_sym = [Complex::zero(); N2];
            let mut t_ge = [Complex::zero(); N2];
            let mut bar_wg = [Complex::zero(); N2];
            let mut bar_w = [Complex::zero(); N2];
            let mut bar_pe = [Complex::zero(); N2];
            let mut bar_mp = [Complex::zero(); NP1_2];
            let mut bar_b = [Complex::zero(); N2];
            let mut tmp_wt_bw = [Complex::zero(); N2];
            let mut bar_pv = [Complex::zero(); N];
            let mut bar_rhs_v = [Complex::zero(); N];

            // 1+2. Exact combined adjoint of G_new = sym(G + E * WG * E^T).
            for i in 0..N {
                for j in 0..N {
                    let s = (bar_st.g_mat[i * N + j] + bar_st.g_mat[j * N + i]) * 0.5;
                    bar_g_sym[i * N + j] = s;
                    bar_prev.g_mat[i * N + j] = s;
                }
            }
            for i in 0..N {
                for j in 0..N {
                    let mut s = Complex::zero();
                    for k in 0..N {
                        s = s + bar_g_sym[i * N + k] * step_e_mat[k * N + j];
                    }
                    t_ge[i * N + j] = s;
                }
            }
            for i in 0..N {
                for j in 0..N {
                    let tg = t_ge[i * N + j];
                    for k in 0..N {
                        bar_prev.e_mat[i * N + k] = bar_prev.e_mat[i * N + k]
                            + tg * (step_wg[j * N + k] + step_wg[k * N + j]);
                    }
                }
            }
            for j in 0..N {
                for k in 0..N {
                    let mut s = Complex::zero();
                    for i in 0..N {
                        s = s + step_e_mat[i * N + j] * t_ge[i * N + k];
                    }
                    bar_wg[j * N + k] = s;
                }
            }

            // 3. WG = W * G
            for i in 0..N {
                for j in 0..N {
                    let b = bar_wg[i * N + j];
                    for k in 0..N {
                        bar_w[i * N + k] = bar_w[i * N + k] + b * step_g_mat[k * N + j];
                        bar_prev.g_mat[k * N + j] =
                            bar_prev.g_mat[k * N + j] + step_w_inv[i * N + k] * b;
                    }
                }
            }

            // 4. E_new = E * PE, ev_new = ev + E * pv
            for i in 0..N {
                let bev = bar_st.e_vec[i];
                bar_prev.e_vec[i] = bar_prev.e_vec[i] + bev;
                for k in 0..N {
                    bar_prev.e_mat[i * N + k] = bar_prev.e_mat[i * N + k] + bev * step_pv[k];
                    bar_pv[k] = bar_pv[k] + step_e_mat[i * N + k] * bev;
                }
                for j in 0..N {
                    let be = bar_st.e_mat[i * N + j];
                    for k in 0..N {
                        bar_prev.e_mat[i * N + k] =
                            bar_prev.e_mat[i * N + k] + be * step_pe[k * N + j];
                        bar_pe[k * N + j] = bar_pe[k * N + j] + step_e_mat[i * N + k] * be;
                    }
                }
            }

            // 5. M_new = sym(M + E_hat^T * MP)
            for i in 0..NP1 {
                for j in 0..NP1 {
                    let s = (bar_st.m_hat[i * NP1 + j] + bar_st.m_hat[j * NP1 + i]) * 0.5;
                    bar_m_sym[i * NP1 + j] = s;
                    bar_prev.m_hat[i * NP1 + j] = s;
                }
            }
            for i in 0..N {
                for j in 0..NP1 {
                    let bm = bar_m_sym[i * NP1 + j];
                    for k in 0..N {
                        bar_prev.e_mat[k * N + i] =
                            bar_prev.e_mat[k * N + i] + bm * step_mp[k * NP1 + j];
                        bar_mp[k * NP1 + j] = bar_mp[k * NP1 + j] + step_e_mat[k * N + i] * bm;
                    }
                }
            }
            for j in 0..NP1 {
                let bm = bar_m_sym[N * NP1 + j];
                bar_mp[N * NP1 + j] = bar_mp[N * NP1 + j] + bm;
                for k in 0..N {
                    bar_prev.e_vec[k] = bar_prev.e_vec[k] + bm * step_mp[k * NP1 + j];
                    bar_mp[k * NP1 + j] = bar_mp[k * NP1 + j] + step_e_vec[k] * bm;
                }
            }

            // 6. MP = M * P
            for i in 0..NP1 {
                for j in 0..N {
                    let b = bar_mp[i * NP1 + j];
                    for k in 0..N {
                        bar_prev.m_hat[i * NP1 + k] =
                            bar_prev.m_hat[i * NP1 + k] + b * step_pe[k * N + j];
                        bar_pe[k * N + j] = bar_pe[k * N + j] + step_m_hat[i * NP1 + k] * b;
                    }
                }
                let bn = bar_mp[i * NP1 + N];
                bar_prev.m_hat[i * NP1 + N] = bar_prev.m_hat[i * NP1 + N] + bn;
                for k in 0..N {
                    bar_prev.m_hat[i * NP1 + k] = bar_prev.m_hat[i * NP1 + k] + bn * step_pv[k];
                    bar_pv[k] = bar_pv[k] + step_m_hat[i * NP1 + k] * bn;
                }
            }

            // 7. pv = W * rhs_v, rhs_v = ev + G * psi
            for i in 0..N {
                let bp = bar_pv[i];
                for k in 0..N {
                    bar_w[i * N + k] = bar_w[i * N + k] + bp * step_rhs_v[k];
                    bar_rhs_v[k] = bar_rhs_v[k] + step_w_inv[i * N + k] * bp;
                }
            }
            for i in 0..N {
                let br = bar_rhs_v[i];
                bar_prev.e_vec[i] = bar_prev.e_vec[i] + br;
                for k in 0..N {
                    bar_prev.g_mat[i * N + k] =
                        bar_prev.g_mat[i * N + k] + br * step_m_hat[k * NP1 + N];
                    bar_prev.m_hat[k * NP1 + N] =
                        bar_prev.m_hat[k * NP1 + N] + br * step_g_mat[i * N + k];
                }
            }

            // 8. PE = W * E
            for i in 0..N {
                for j in 0..N {
                    let b = bar_pe[i * N + j];
                    for k in 0..N {
                        bar_w[i * N + k] = bar_w[i * N + k] + b * step_e_mat[k * N + j];
                        bar_prev.e_mat[k * N + j] =
                            bar_prev.e_mat[k * N + j] + step_w_inv[i * N + k] * b;
                    }
                }
            }

            // 9. alpha_new = 2 * alpha - 0.5 * ln_det, W = (I - B)^{-1}, ln_det = ln det(I - B)
            bar_prev.alpha = bar_st.alpha * 2.0;
            let bar_ln_det = bar_st.alpha * -0.5;
            for i in 0..N {
                for k in 0..N {
                    let mut s = Complex::zero();
                    for p in 0..N {
                        s = s + step_w_inv[p * N + i] * bar_w[p * N + k];
                    }
                    tmp_wt_bw[i * N + k] = s;
                }
            }
            for i in 0..N {
                for j in 0..N {
                    let mut s = -bar_ln_det * step_w_inv[j * N + i];
                    for k in 0..N {
                        s = s + tmp_wt_bw[i * N + k] * step_w_inv[j * N + k];
                    }
                    bar_b[i * N + j] = s;
                }
            }

            // 10. B = G * M_{0..N, 0..N}
            for i in 0..N {
                for j in 0..N {
                    let bb = bar_b[i * N + j];
                    for k in 0..N {
                        bar_prev.g_mat[i * N + k] =
                            bar_prev.g_mat[i * N + k] + bb * step_m_hat[k * NP1 + j];
                        bar_prev.m_hat[k * NP1 + j] =
                            bar_prev.m_hat[k * NP1 + j] + step_g_mat[i * N + k] * bb;
                    }
                }
            }

            bar_st = bar_prev;
        }

        Ok(bar_st)
    })?;

    // Reverse 2 RK4 substeps.
    let mut bar_a_tilde = [Complex::zero(); N2];
    let mut bar_mu_tilde = [Complex::zero(); N];
    let mut bar_q0_hat = [Complex::zero(); NP1_2];
    let mut bar_lam_eta = Complex::zero();
    let mut bar_sub_dt = Complex::zero();

    let mut rhs_vjp = |st: &SdaStateFixed<N, N2, NP1_2>,
                       bar_out: &SdaStateFixed<N, N2, NP1_2>,
                       bar_in: &mut SdaStateFixed<N, N2, NP1_2>| {
        *bar_in = SdaStateFixed::zero();
        let lam_eta = coeffs.lam_eta;

        let mut row_m = [Complex::zero(); NP1];
        let mut ms = [Complex::zero(); NP1];
        for i in 0..NP1 {
            let mut s = Complex::zero();
            for j in 0..N {
                s = s + st.m_hat[i * NP1 + j];
            }
            row_m[i] = s;
            ms[i] = s * lam_eta;
        }
        let mut row_e = [Complex::zero(); N];
        let mut es = [Complex::zero(); N];
        for i in 0..N {
            let mut s = Complex::zero();
            for j in 0..N {
                s = s + st.e_mat[i * N + j];
            }
            row_e[i] = s;
            es[i] = s * lam_eta;
        }

        let mut bar_ms = [Complex::zero(); NP1];
        let mut bar_es = [Complex::zero(); N];

        let mut sum_ms = Complex::zero();
        for i in 0..N {
            sum_ms = sum_ms + ms[i];
            bar_ms[i] = bar_ms[i] + bar_out.alpha * (0.5 * lam_eta);
        }
        bar_lam_eta = bar_lam_eta + bar_out.alpha * (sum_ms * 0.5);

        for i in 0..N {
            for j in 0..N {
                let b = bar_out.e_mat[i * N + j];
                bar_es[i] = bar_es[i] + b * ms[j];
                bar_ms[j] = bar_ms[j] + b * es[i];
                for k in 0..N {
                    bar_in.e_mat[i * N + k] =
                        bar_in.e_mat[i * N + k] + b * coeffs.a_tilde[k * N + j];
                    bar_a_tilde[k * N + j] = bar_a_tilde[k * N + j] + st.e_mat[i * N + k] * b;
                }
            }
        }

        for i in 0..N {
            let b = bar_out.e_vec[i];
            bar_es[i] = bar_es[i] + b * ms[N];
            bar_ms[N] = bar_ms[N] + b * es[i];
            for k in 0..N {
                bar_in.e_mat[i * N + k] = bar_in.e_mat[i * N + k] + b * coeffs.mu_tilde[k];
                bar_mu_tilde[k] = bar_mu_tilde[k] + st.e_mat[i * N + k] * b;
            }
        }

        for i in 0..N {
            for j in 0..N {
                let bg = (bar_out.g_mat[i * N + j] + bar_out.g_mat[j * N + i]) * 0.5;
                bar_es[i] = bar_es[i] + bg * (es[j] * 2.0);
            }
        }

        for i in 0..N {
            bar_lam_eta = bar_lam_eta + bar_es[i] * row_e[i];
            let bes_l = bar_es[i] * lam_eta;
            for j in 0..N {
                bar_in.e_mat[i * N + j] = bar_in.e_mat[i * N + j] + bes_l;
            }
        }

        // Exact symmetry-exploiting adjoint of dM = Q0_hat + A_hat^T M + M A_hat + ms * ms^T:
        // Since M and bm = sym(bar_out.m_hat) are symmetric:
        //   bar_M += (A_hat * bm) + (A_hat * bm)^T,
        //   bar_A_hat += 2 * (M * bm).
        let mut bm_sym = [Complex::zero(); NP1_2];
        for i in 0..NP1 {
            for j in 0..NP1 {
                let bm = (bar_out.m_hat[i * NP1 + j] + bar_out.m_hat[j * NP1 + i]) * 0.5;
                bm_sym[i * NP1 + j] = bm;
                bar_q0_hat[i * NP1 + j] = bar_q0_hat[i * NP1 + j] + bm;
                bar_ms[i] = bar_ms[i] + bm * (ms[j] * 2.0);
            }
        }
        for k in 0..N {
            for j in 0..NP1 {
                let mut t_ab = coeffs.mu_tilde[k] * bm_sym[N * NP1 + j];
                for i in 0..N {
                    t_ab = t_ab + coeffs.a_tilde[k * N + i] * bm_sym[i * NP1 + j];
                }
                bar_in.m_hat[k * NP1 + j] = bar_in.m_hat[k * NP1 + j] + t_ab;
                bar_in.m_hat[j * NP1 + k] = bar_in.m_hat[j * NP1 + k] + t_ab;
            }
            for i in 0..N {
                let mut mb = Complex::zero();
                for j in 0..NP1 {
                    mb = mb + st.m_hat[k * NP1 + j] * bm_sym[i * NP1 + j];
                }
                bar_a_tilde[k * N + i] = bar_a_tilde[k * N + i] + mb * 2.0;
            }
            let mut mb_n = Complex::zero();
            for j in 0..NP1 {
                mb_n = mb_n + st.m_hat[k * NP1 + j] * bm_sym[N * NP1 + j];
            }
            bar_mu_tilde[k] = bar_mu_tilde[k] + mb_n * 2.0;
        }

        for i in 0..NP1 {
            bar_lam_eta = bar_lam_eta + bar_ms[i] * row_m[i];
            let bms_l = bar_ms[i] * lam_eta;
            for j in 0..N {
                bar_in.m_hat[i * NP1 + j] = bar_in.m_hat[i * NP1 + j] + bms_l;
            }
        }
    };

    let mut bar_k = SdaStateFixed::<N, N2, NP1_2>::zero();
    let mut bar_st3 = SdaStateFixed::<N, N2, NP1_2>::zero();
    let mut bar_st2 = SdaStateFixed::<N, N2, NP1_2>::zero();
    let mut bar_st1 = SdaStateFixed::<N, N2, NP1_2>::zero();
    let mut bar_st0_rhs = SdaStateFixed::<N, N2, NP1_2>::zero();

    for (sub_idx, rec) in rk4_tape.iter().enumerate().rev() {
        if let Some(ks) = rk4_ks.as_ref() {
            let krec = &ks[sub_idx];
            bar_sub_dt = bar_sub_dt
                + (bar_st.inner(&krec.st0)
                    + bar_st.inner(&krec.st1) * 2.0
                    + bar_st.inner(&krec.st2) * 2.0
                    + bar_st.inner(&krec.st3))
                    * (1.0 / 6.0);
        }

        bar_st.scale_into(sub_dt / 6.0, &mut bar_k);
        rhs_vjp(&rec.st3, &bar_k, &mut bar_st3);

        if let Some(ks) = rk4_ks.as_ref() {
            bar_sub_dt = bar_sub_dt + bar_st3.inner(&ks[sub_idx].st2);
        }
        SdaStateFixed::comb_into(&bar_st, sub_dt / 3.0, &bar_st3, sub_dt, &mut bar_k);
        rhs_vjp(&rec.st2, &bar_k, &mut bar_st2);

        if let Some(ks) = rk4_ks.as_ref() {
            bar_sub_dt = bar_sub_dt + bar_st2.inner(&ks[sub_idx].st1) * 0.5;
        }
        SdaStateFixed::comb_into(&bar_st, sub_dt / 3.0, &bar_st2, 0.5 * sub_dt, &mut bar_k);
        rhs_vjp(&rec.st1, &bar_k, &mut bar_st1);

        if let Some(ks) = rk4_ks.as_ref() {
            bar_sub_dt = bar_sub_dt + bar_st1.inner(&ks[sub_idx].st0) * 0.5;
        }
        SdaStateFixed::comb_into(&bar_st, sub_dt / 6.0, &bar_st1, 0.5 * sub_dt, &mut bar_k);
        rhs_vjp(&rec.st0, &bar_k, &mut bar_st0_rhs);

        for idx in 0..NP1_2 {
            bar_st.m_hat[idx] = bar_st.m_hat[idx]
                + bar_st1.m_hat[idx]
                + bar_st2.m_hat[idx]
                + bar_st3.m_hat[idx]
                + bar_st0_rhs.m_hat[idx];
        }
        for idx in 0..N2 {
            bar_st.e_mat[idx] = bar_st.e_mat[idx]
                + bar_st1.e_mat[idx]
                + bar_st2.e_mat[idx]
                + bar_st3.e_mat[idx]
                + bar_st0_rhs.e_mat[idx];
            bar_st.g_mat[idx] = bar_st.g_mat[idx]
                + bar_st1.g_mat[idx]
                + bar_st2.g_mat[idx]
                + bar_st3.g_mat[idx]
                + bar_st0_rhs.g_mat[idx];
        }
        for idx in 0..N {
            bar_st.e_vec[idx] = bar_st.e_vec[idx]
                + bar_st1.e_vec[idx]
                + bar_st2.e_vec[idx]
                + bar_st3.e_vec[idx]
                + bar_st0_rhs.e_vec[idx];
        }
        bar_st.alpha =
            bar_st.alpha + bar_st1.alpha + bar_st2.alpha + bar_st3.alpha + bar_st0_rhs.alpha;
    }

    backprop_sda_coeffs_to_params(
        primal,
        u_cf,
        q,
        need_expiry,
        need_factors,
        scale_pow2,
        &coeffs.w_hat[..NP1],
        coeffs.two_q_a,
        coeffs.rank1_coeff,
        coeffs.tilt_coeff,
        coeffs.sqrt_a,
        coeffs.lam_eta,
        &bar_q0_hat,
        &bar_a_tilde,
        &bar_mu_tilde,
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
        1 => solve_riccati_sda_complex_adjoint_fixed::<1, 2, 1, 4>(
            primal,
            u_cf,
            q,
            expiry,
            need_expiry,
            need_factors,
            out,
        ),
        2 => solve_riccati_sda_complex_adjoint_fixed::<2, 3, 4, 9>(
            primal,
            u_cf,
            q,
            expiry,
            need_expiry,
            need_factors,
            out,
        ),
        3 => solve_riccati_sda_complex_adjoint_fixed::<3, 4, 9, 16>(
            primal,
            u_cf,
            q,
            expiry,
            need_expiry,
            need_factors,
            out,
        ),
        4 => solve_riccati_sda_complex_adjoint_fixed::<4, 5, 16, 25>(
            primal,
            u_cf,
            q,
            expiry,
            need_expiry,
            need_factors,
            out,
        ),
        _ => solve_riccati_sda_complex_adjoint_dynamic(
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

fn solve_riccati_sda_complex_adjoint_dynamic(
    primal: &QrhPrimalParams,
    u_cf: Complex<f64>,
    q: Complex<f64>,
    expiry: f64,
    need_expiry: bool,
    need_factors: bool,
    out: &mut QrhAdjointGrads,
) -> Result<(), ModelsError> {
    let n = primal.n;
    let np1 = n + 1;

    let coeffs = SdaCoeffsF64::build(primal, u_cf, q);
    let k_double = sda_doubling_count(primal, u_cf, q, expiry);
    let scale_pow2 = 2.0_f64.powi(-(k_double as i32));
    let h_base = expiry * scale_pow2;
    let sub_dt = h_base * 0.5;

    let mut state = SdaComplexStateF64::new_initial(n);
    let mut rk4_tape: [Option<Rk4SubstepTape>; 2] = [None, None];
    for slot in &mut rk4_tape {
        let st0 = state.clone();
        let mut k1 = SdaComplexStateF64::new_zero(n);
        let mut k2 = SdaComplexStateF64::new_zero(n);
        let mut k3 = SdaComplexStateF64::new_zero(n);
        let mut k4 = SdaComplexStateF64::new_zero(n);
        let mut st1 = SdaComplexStateF64::new_zero(n);
        let mut st2 = SdaComplexStateF64::new_zero(n);
        let mut st3 = SdaComplexStateF64::new_zero(n);

        coeffs.rhs_into(&st0, &mut k1);
        sda_add_scaled_f64(&st0, &k1, sub_dt * 0.5, &mut st1);
        coeffs.rhs_into(&st1, &mut k2);
        sda_add_scaled_f64(&st0, &k2, sub_dt * 0.5, &mut st2);
        coeffs.rhs_into(&st2, &mut k3);
        sda_add_scaled_f64(&st0, &k3, sub_dt, &mut st3);
        coeffs.rhs_into(&st3, &mut k4);

        let w = sub_dt / 6.0;
        for idx in 0..(np1 * np1) {
            state.m_hat[idx] = st0.m_hat[idx]
                + (k1.m_hat[idx] + k2.m_hat[idx] * 2.0 + k3.m_hat[idx] * 2.0 + k4.m_hat[idx]) * w;
        }
        for idx in 0..(n * n) {
            state.e_mat[idx] = st0.e_mat[idx]
                + (k1.e_mat[idx] + k2.e_mat[idx] * 2.0 + k3.e_mat[idx] * 2.0 + k4.e_mat[idx]) * w;
            state.g_mat[idx] = st0.g_mat[idx]
                + (k1.g_mat[idx] + k2.g_mat[idx] * 2.0 + k3.g_mat[idx] * 2.0 + k4.g_mat[idx]) * w;
        }
        for idx in 0..n {
            state.e_vec[idx] = st0.e_vec[idx]
                + (k1.e_vec[idx] + k2.e_vec[idx] * 2.0 + k3.e_vec[idx] * 2.0 + k4.e_vec[idx]) * w;
        }
        state.alpha = st0.alpha + (k1.alpha + k2.alpha * 2.0 + k3.alpha * 2.0 + k4.alpha) * w;

        *slot = Some(Rk4SubstepTape {
            st0,
            st1,
            st2,
            st3,
            k1,
            k2,
            k3,
            k4,
        });
    }

    let layout = DoublingTapeLayout::new(n);
    let mut bar_st = with_qrh_dbl_tape((k_double as usize) * layout.stride, |arena_slice| {
        let mut b_mat = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
        let mut i_minus_b = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
        let mut m_new = SmallBuf::<Complex<f64>, 16>::new(np1 * np1, Complex::zero());
        let mut e_new = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
        let mut ev_new = SmallBuf::<Complex<f64>, 4>::new(n, Complex::zero());
        let mut g_new = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());

        for step_idx in 0..(k_double as usize) {
            let base = step_idx * layout.stride;
            let frame = &mut arena_slice[base..(base + layout.stride)];
            // Save pre-doubling state directly into the contiguous arena frame.
            frame[..layout.np1_2].copy_from_slice(state.m_hat.as_slice());
            frame[layout.off_e..layout.off_e + layout.n2].copy_from_slice(state.e_mat.as_slice());
            frame[layout.off_ev..layout.off_ev + n].copy_from_slice(state.e_vec.as_slice());
            frame[layout.off_g..layout.off_g + layout.n2].copy_from_slice(state.g_mat.as_slice());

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
                i_minus_b.as_slice(),
                n,
                &mut frame[layout.off_w..layout.off_w + layout.n2],
            )?;
            let ln_det = unwrapped_ln_det_i_minus_b_f64(b_mat.as_slice(), n, det_ib)?;
            state.alpha = state.alpha * 2.0 - ln_det * 0.5;

            for i in 0..n {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + frame[layout.off_w + i * n + k] * state.e_mat[k * n + j];
                    }
                    frame[layout.off_pe + i * n + j] = s;
                }
            }
            for i in 0..n {
                let mut gp = Complex::zero();
                for k in 0..n {
                    gp = gp + state.g_mat[i * n + k] * state.m_hat[k * np1 + n];
                }
                frame[layout.off_rhs_v + i] = state.e_vec[i] + gp;
            }
            for i in 0..n {
                let mut s = Complex::zero();
                for k in 0..n {
                    s = s + frame[layout.off_w + i * n + k] * frame[layout.off_rhs_v + k];
                }
                frame[layout.off_pv + i] = s;
            }

            for i in 0..np1 {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + state.m_hat[i * np1 + k] * frame[layout.off_pe + k * n + j];
                    }
                    frame[layout.off_mp + i * np1 + j] = s;
                }
                let mut last = state.m_hat[i * np1 + n];
                for k in 0..n {
                    last = last + state.m_hat[i * np1 + k] * frame[layout.off_pv + k];
                }
                frame[layout.off_mp + i * np1 + n] = last;
            }

            for i in 0..np1 {
                for j in 0..np1 {
                    let mut add = Complex::zero();
                    if i < n {
                        for k in 0..n {
                            add = add + state.e_mat[k * n + i] * frame[layout.off_mp + k * np1 + j];
                        }
                    } else {
                        for k in 0..n {
                            add = add + state.e_vec[k] * frame[layout.off_mp + k * np1 + j];
                        }
                        add = add + frame[layout.off_mp + n * np1 + j];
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
                    sv = sv + state.e_mat[i * n + k] * frame[layout.off_pv + k];
                }
                ev_new[i] = sv;
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + state.e_mat[i * n + k] * frame[layout.off_pe + k * n + j];
                    }
                    e_new[i * n + j] = s;
                }
            }

            for i in 0..n {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + frame[layout.off_w + i * n + k] * state.g_mat[k * n + j];
                    }
                    frame[layout.off_wg + i * n + j] = s;
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + state.e_mat[i * n + k] * frame[layout.off_wg + k * n + j];
                    }
                    frame[layout.off_ewg + i * n + j] = s;
                }
            }
            for i in 0..n {
                for j in i..n {
                    let mut s = Complex::zero();
                    for k in 0..n {
                        s = s + frame[layout.off_ewg + i * n + k] * state.e_mat[j * n + k];
                    }
                    let val = state.g_mat[i * n + j] + s;
                    g_new[i * n + j] = val;
                    g_new[j * n + i] = val;
                }
            }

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
        let mut bar_st = SdaComplexStateF64::new_zero(n);
        bar_st.alpha = Complex::one();
        for i in 0..np1 {
            for j in 0..np1 {
                bar_st.m_hat[i * np1 + j] =
                    Complex::from_real(0.5 * coeffs.y0_hat[i] * coeffs.y0_hat[j]);
            }
        }

        // Reverse Redheffer doublings over the flat contiguous arena.
        let mut bar_prev = SdaComplexStateF64::new_zero(n);
        let mut bar_m_sym = SmallBuf::<Complex<f64>, 16>::new(np1 * np1, Complex::zero());
        let mut bar_g_sym = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
        let mut bar_ewg = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
        let mut bar_wg = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
        let mut bar_w = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
        let mut bar_pe = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
        let mut bar_mp = SmallBuf::<Complex<f64>, 16>::new(np1 * np1, Complex::zero());
        let mut bar_b = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
        let mut tmp_wt_bw = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());

        for step_idx in (0..(k_double as usize)).rev() {
            let base = step_idx * layout.stride;
            let frame = &arena_slice[base..(base + layout.stride)];
            let step_m_hat = &frame[..layout.np1_2];
            let step_e_mat = &frame[layout.off_e..layout.off_e + layout.n2];
            let step_e_vec = &frame[layout.off_ev..layout.off_ev + n];
            let step_g_mat = &frame[layout.off_g..layout.off_g + layout.n2];
            let step_w_inv = &frame[layout.off_w..layout.off_w + layout.n2];
            let step_pe = &frame[layout.off_pe..layout.off_pe + layout.n2];
            let step_rhs_v = &frame[layout.off_rhs_v..layout.off_rhs_v + n];
            let step_pv = &frame[layout.off_pv..layout.off_pv + n];
            let step_mp = &frame[layout.off_mp..layout.off_mp + layout.np1_2];
            let step_wg = &frame[layout.off_wg..layout.off_wg + layout.n2];
            let step_ewg = &frame[layout.off_ewg..layout.off_ewg + layout.n2];

            bar_prev.m_hat.fill(Complex::zero());
            bar_prev.e_mat.fill(Complex::zero());
            bar_prev.e_vec.fill(Complex::zero());
            bar_prev.g_mat.fill(Complex::zero());
            bar_ewg.fill(Complex::zero());
            bar_wg.fill(Complex::zero());
            bar_w.fill(Complex::zero());
            bar_pe.fill(Complex::zero());
            bar_mp.fill(Complex::zero());
            let mut bar_pv = [Complex::<f64>::zero(); MAX_FACTORS];
            let mut bar_rhs_v = [Complex::<f64>::zero(); MAX_FACTORS];

            // 1. G_new = sym(G + EWG * E^T)
            for i in 0..n {
                for j in 0..n {
                    let s = (bar_st.g_mat[i * n + j] + bar_st.g_mat[j * n + i]) * 0.5;
                    bar_g_sym[i * n + j] = s;
                    bar_prev.g_mat[i * n + j] = s;
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let bg = bar_g_sym[i * n + j];
                    for k in 0..n {
                        bar_ewg[i * n + k] = bar_ewg[i * n + k] + bg * step_e_mat[j * n + k];
                        bar_prev.e_mat[j * n + k] =
                            bar_prev.e_mat[j * n + k] + bg * step_ewg[i * n + k];
                    }
                }
            }

            // 2. EWG = E * WG
            for i in 0..n {
                for j in 0..n {
                    let b = bar_ewg[i * n + j];
                    for k in 0..n {
                        bar_prev.e_mat[i * n + k] =
                            bar_prev.e_mat[i * n + k] + b * step_wg[k * n + j];
                        bar_wg[k * n + j] = bar_wg[k * n + j] + step_e_mat[i * n + k] * b;
                    }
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
            for (i, &br) in bar_rhs_v.iter().take(n).enumerate() {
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
            // bar_B = W^T * bar_W * W^T - bar_ln_det * W^T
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
    let mut bar_a_tilde = SmallBuf::<Complex<f64>, 16>::new(n * n, Complex::zero());
    let mut bar_mu_tilde = SmallBuf::<Complex<f64>, 4>::new(n, Complex::zero());
    let mut bar_q0_hat = SmallBuf::<Complex<f64>, 16>::new(np1 * np1, Complex::zero());
    let mut bar_lam_eta = Complex::zero();
    let mut bar_sub_dt = Complex::zero();

    let mut rhs_vjp = |st: &SdaComplexStateF64,
                       bar_out: &SdaComplexStateF64,
                       bar_in: &mut SdaComplexStateF64| {
        bar_in.m_hat.fill(Complex::zero());
        bar_in.e_mat.fill(Complex::zero());
        bar_in.e_vec.fill(Complex::zero());
        bar_in.g_mat.fill(Complex::zero());
        bar_in.alpha = Complex::zero();

        let lam_eta = coeffs.lam_eta;
        let a_tilde = coeffs.a_tilde.as_slice();
        let mu_tilde = coeffs.mu_tilde.as_slice();
        let m_hat = st.m_hat.as_slice();
        let e_mat = st.e_mat.as_slice();

        let mut row_m = [Complex::<f64>::zero(); MAX_FACTORS + 1];
        let mut ms = [Complex::<f64>::zero(); MAX_FACTORS + 1];
        for i in 0..np1 {
            let mut s = Complex::zero();
            for j in 0..n {
                s = s + m_hat[i * np1 + j];
            }
            row_m[i] = s;
            ms[i] = s * lam_eta;
        }
        let mut row_e = [Complex::<f64>::zero(); MAX_FACTORS];
        let mut es = [Complex::<f64>::zero(); MAX_FACTORS];
        for i in 0..n {
            let mut s = Complex::zero();
            for j in 0..n {
                s = s + e_mat[i * n + j];
            }
            row_e[i] = s;
            es[i] = s * lam_eta;
        }

        let mut bar_ms = [Complex::<f64>::zero(); MAX_FACTORS + 1];
        let mut bar_es = [Complex::<f64>::zero(); MAX_FACTORS];

        // 7. d_alpha = 0.5 * lam_eta * sum_{i<n} ms[i]
        let mut sum_ms = Complex::zero();
        for i in 0..n {
            sum_ms = sum_ms + ms[i];
            bar_ms[i] = bar_ms[i] + bar_out.alpha * (0.5 * lam_eta);
        }
        bar_lam_eta = bar_lam_eta + bar_out.alpha * (sum_ms * 0.5);

        // 6. de_mat[i, j] = sum_k E[i, k] * a_tilde[k, j] + es[i] * ms[j]
        for i in 0..n {
            for j in 0..n {
                let b = bar_out.e_mat[i * n + j];
                bar_es[i] = bar_es[i] + b * ms[j];
                bar_ms[j] = bar_ms[j] + b * es[i];
                for k in 0..n {
                    bar_in.e_mat[i * n + k] = bar_in.e_mat[i * n + k] + b * a_tilde[k * n + j];
                    bar_a_tilde[k * n + j] = bar_a_tilde[k * n + j] + e_mat[i * n + k] * b;
                }
            }
        }

        // 5. de_vec[i] = sum_k E[i, k] * mu_tilde[k] + es[i] * ms[n]
        for i in 0..n {
            let b = bar_out.e_vec[i];
            bar_es[i] = bar_es[i] + b * ms[n];
            bar_ms[n] = bar_ms[n] + b * es[i];
            for k in 0..n {
                bar_in.e_mat[i * n + k] = bar_in.e_mat[i * n + k] + b * mu_tilde[k];
                bar_mu_tilde[k] = bar_mu_tilde[k] + e_mat[i * n + k] * b;
            }
        }

        // 4. dG[i, j] = es[i] * es[j]
        for i in 0..n {
            for j in 0..n {
                let bg = (bar_out.g_mat[i * n + j] + bar_out.g_mat[j * n + i]) * 0.5;
                bar_es[i] = bar_es[i] + bg * (es[j] * 2.0);
            }
        }

        // 3. es[i] = lam_eta * sum_{j<n} E[i, j]
        for i in 0..n {
            bar_lam_eta = bar_lam_eta + bar_es[i] * row_e[i];
            let bes_l = bar_es[i] * lam_eta;
            for j in 0..n {
                bar_in.e_mat[i * n + j] = bar_in.e_mat[i * n + j] + bes_l;
            }
        }

        // 2. dM = Q0_hat + A_hat^T M + M A_hat + ms * ms^T
        for i in 0..np1 {
            for j in 0..np1 {
                let bm = (bar_out.m_hat[i * np1 + j] + bar_out.m_hat[j * np1 + i]) * 0.5;
                bar_q0_hat[i * np1 + j] = bar_q0_hat[i * np1 + j] + bm;
                bar_ms[i] = bar_ms[i] + bm * (ms[j] * 2.0);
                // From A_hat^T M: sum_{k<n} A_hat[k, i] * M[k, j]
                if i < n {
                    for k in 0..n {
                        bar_a_tilde[k * n + i] = bar_a_tilde[k * n + i] + bm * m_hat[k * np1 + j];
                        bar_in.m_hat[k * np1 + j] =
                            bar_in.m_hat[k * np1 + j] + a_tilde[k * n + i] * bm;
                    }
                } else {
                    for k in 0..n {
                        bar_mu_tilde[k] = bar_mu_tilde[k] + bm * m_hat[k * np1 + j];
                        bar_in.m_hat[k * np1 + j] = bar_in.m_hat[k * np1 + j] + mu_tilde[k] * bm;
                    }
                }
                // From M A_hat: sum_{k<n} M[i, k] * A_hat[k, j]
                if j < n {
                    for k in 0..n {
                        bar_in.m_hat[i * np1 + k] =
                            bar_in.m_hat[i * np1 + k] + bm * a_tilde[k * n + j];
                        bar_a_tilde[k * n + j] = bar_a_tilde[k * n + j] + m_hat[i * np1 + k] * bm;
                    }
                } else {
                    for k in 0..n {
                        bar_in.m_hat[i * np1 + k] = bar_in.m_hat[i * np1 + k] + bm * mu_tilde[k];
                        bar_mu_tilde[k] = bar_mu_tilde[k] + m_hat[i * np1 + k] * bm;
                    }
                }
            }
        }

        // 1. ms[i] = lam_eta * sum_{j<n} M[i, j]
        for i in 0..np1 {
            bar_lam_eta = bar_lam_eta + bar_ms[i] * row_m[i];
            let bms_l = bar_ms[i] * lam_eta;
            for j in 0..n {
                bar_in.m_hat[i * np1 + j] = bar_in.m_hat[i * np1 + j] + bms_l;
            }
        }
    };

    let mut bar_k = SdaComplexStateF64::new_zero(n);
    let mut bar_st3 = SdaComplexStateF64::new_zero(n);
    let mut bar_st2 = SdaComplexStateF64::new_zero(n);
    let mut bar_st1 = SdaComplexStateF64::new_zero(n);
    let mut bar_st0_rhs = SdaComplexStateF64::new_zero(n);

    for slot in rk4_tape.iter().rev() {
        let Some(rec) = slot.as_ref() else {
            continue;
        };
        // bar_sub_dt += (1/6) * <bar_st, k1 + 2*k2 + 2*k3 + k4>
        bar_sub_dt = bar_sub_dt
            + (sda_inner_f64(&bar_st, &rec.k1)
                + sda_inner_f64(&bar_st, &rec.k2) * 2.0
                + sda_inner_f64(&bar_st, &rec.k3) * 2.0
                + sda_inner_f64(&bar_st, &rec.k4))
                * (1.0 / 6.0);

        // k4 = rhs(st3), bar_k4 = (sub_dt / 6) * bar_st
        scale_state_into(&bar_st, sub_dt / 6.0, &mut bar_k);
        rhs_vjp(&rec.st3, &bar_k, &mut bar_st3);

        // st3 = st0 + sub_dt * k3
        bar_sub_dt = bar_sub_dt + sda_inner_f64(&bar_st3, &rec.k3);
        comb_state_into(&bar_st, sub_dt / 3.0, &bar_st3, sub_dt, &mut bar_k);
        rhs_vjp(&rec.st2, &bar_k, &mut bar_st2);

        // st2 = st0 + 0.5 * sub_dt * k2
        bar_sub_dt = bar_sub_dt + sda_inner_f64(&bar_st2, &rec.k2) * 0.5;
        comb_state_into(&bar_st, sub_dt / 3.0, &bar_st2, 0.5 * sub_dt, &mut bar_k);
        rhs_vjp(&rec.st1, &bar_k, &mut bar_st1);

        // st1 = st0 + 0.5 * sub_dt * k1
        bar_sub_dt = bar_sub_dt + sda_inner_f64(&bar_st1, &rec.k1) * 0.5;
        comb_state_into(&bar_st, sub_dt / 6.0, &bar_st1, 0.5 * sub_dt, &mut bar_k);
        rhs_vjp(&rec.st0, &bar_k, &mut bar_st0_rhs);

        // bar_st_prev = bar_st + bar_st1 + bar_st2 + bar_st3 + bar_st0_rhs
        for idx in 0..(np1 * np1) {
            bar_st.m_hat[idx] = bar_st.m_hat[idx]
                + bar_st1.m_hat[idx]
                + bar_st2.m_hat[idx]
                + bar_st3.m_hat[idx]
                + bar_st0_rhs.m_hat[idx];
        }
        for idx in 0..(n * n) {
            bar_st.e_mat[idx] = bar_st.e_mat[idx]
                + bar_st1.e_mat[idx]
                + bar_st2.e_mat[idx]
                + bar_st3.e_mat[idx]
                + bar_st0_rhs.e_mat[idx];
            bar_st.g_mat[idx] = bar_st.g_mat[idx]
                + bar_st1.g_mat[idx]
                + bar_st2.g_mat[idx]
                + bar_st3.g_mat[idx]
                + bar_st0_rhs.g_mat[idx];
        }
        for idx in 0..n {
            bar_st.e_vec[idx] = bar_st.e_vec[idx]
                + bar_st1.e_vec[idx]
                + bar_st2.e_vec[idx]
                + bar_st3.e_vec[idx]
                + bar_st0_rhs.e_vec[idx];
        }
        bar_st.alpha =
            bar_st.alpha + bar_st1.alpha + bar_st2.alpha + bar_st3.alpha + bar_st0_rhs.alpha;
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
        bar_q0_hat.as_slice(),
        bar_a_tilde.as_slice(),
        bar_mu_tilde.as_slice(),
        bar_lam_eta,
        bar_sub_dt,
        out,
    );
    Ok(())
}

#[inline]
fn scale_state_into(src: &SdaComplexStateF64, s: f64, dst: &mut SdaComplexStateF64) {
    for (o, &v) in dst
        .m_hat
        .as_mut_slice()
        .iter_mut()
        .zip(src.m_hat.as_slice())
    {
        *o = v * s;
    }
    for (o, &v) in dst
        .e_mat
        .as_mut_slice()
        .iter_mut()
        .zip(src.e_mat.as_slice())
    {
        *o = v * s;
    }
    for (o, &v) in dst
        .e_vec
        .as_mut_slice()
        .iter_mut()
        .zip(src.e_vec.as_slice())
    {
        *o = v * s;
    }
    for (o, &v) in dst
        .g_mat
        .as_mut_slice()
        .iter_mut()
        .zip(src.g_mat.as_slice())
    {
        *o = v * s;
    }
    dst.alpha = src.alpha * s;
}

#[inline]
fn comb_state_into(
    a: &SdaComplexStateF64,
    sa: f64,
    b: &SdaComplexStateF64,
    sb: f64,
    dst: &mut SdaComplexStateF64,
) {
    for ((o, &va), &vb) in dst
        .m_hat
        .as_mut_slice()
        .iter_mut()
        .zip(a.m_hat.as_slice())
        .zip(b.m_hat.as_slice())
    {
        *o = va * sa + vb * sb;
    }
    for ((o, &va), &vb) in dst
        .e_mat
        .as_mut_slice()
        .iter_mut()
        .zip(a.e_mat.as_slice())
        .zip(b.e_mat.as_slice())
    {
        *o = va * sa + vb * sb;
    }
    for ((o, &va), &vb) in dst
        .e_vec
        .as_mut_slice()
        .iter_mut()
        .zip(a.e_vec.as_slice())
        .zip(b.e_vec.as_slice())
    {
        *o = va * sa + vb * sb;
    }
    for ((o, &va), &vb) in dst
        .g_mat
        .as_mut_slice()
        .iter_mut()
        .zip(a.g_mat.as_slice())
        .zip(b.g_mat.as_slice())
    {
        *o = va * sa + vb * sb;
    }
    dst.alpha = a.alpha * sa + b.alpha * sb;
}
