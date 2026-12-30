use super::sda_primal::{QrhPrimalParams, base_doublings};
use super::{MAX_FACTORS, QrhMatrixRiccatiModel};
use crate::contour_and_certified_cos::{TaylorPoly9 as Poly9, poly9_to_cumulants8};
use crate::{Complex, ModelsError};
use ql_ad::Real;
use ql_math::quadrature::gauss_legendre;
use std::f64::consts::{FRAC_1_PI, PI};

// ============================================================================
// 2. Exact Degree-8 Truncated Taylor Ring (T[w]/(w^9)) Redheffer Doubling
//    for Exact Log-Return Cumulants [kappa_1, ..., kappa_8]
// ============================================================================

struct SdaPolyState<T: Real> {
    m_hat: Vec<Poly9<T>>,
    e_mat: Vec<Poly9<T>>,
    e_vec: Vec<Poly9<T>>,
    g_mat: Vec<Poly9<T>>,
    alpha: Poly9<T>,
}

impl<T: Real> SdaPolyState<T> {
    fn new_zero(n: usize) -> Self {
        let np1 = n + 1;
        Self {
            m_hat: vec![Poly9::zero(); np1 * np1],
            e_mat: vec![Poly9::zero(); n * n],
            e_vec: vec![Poly9::zero(); n],
            g_mat: vec![Poly9::zero(); n * n],
            alpha: Poly9::zero(),
        }
    }
}

/// Computes exact `[kappa_1, ..., kappa_8]` of `ln(S_T / F_T)` by running the Redheffer doubling
/// algorithm in the real truncated polynomial ring `T[w]/(w^9)` using degree-by-degree triangular
/// forward substitution (`W_m = B_m + sum_{r=1}^{m-1} B_r W_{m-r}`) and exact trace-derivative
/// log-determinant (`m * [ln det(I - B)]_m = -sum_{r=1}^m r * tr(W_{m-r} B_r)`).
pub(super) fn solve_riccati_cumulants_8<T: Real>(
    model: &QrhMatrixRiccatiModel<T>,
    expiry: T,
) -> [T; 8] {
    let any_active = [
        model.a,
        model.b,
        model.c,
        model.lambda,
        model.theta0,
        model.eta,
        model.rho,
        expiry,
    ]
    .iter()
    .chain(&model.weights)
    .chain(&model.gammas)
    .chain(&model.initial_factors)
    .any(Real::has_nonzero_derivative_lanes);

    if !any_active {
        let primal = QrhPrimalParams::from_model(model);
        return solve_riccati_cumulants_8_f64(&primal, expiry.val()).map(T::from_f64);
    }

    solve_riccati_cumulants_8_core(
        model.a,
        model.b,
        model.c,
        model.lambda,
        model.theta0,
        model.eta,
        model.rho,
        &model.weights,
        &model.gammas,
        &model.initial_factors,
        expiry,
    )
}

pub(super) fn solve_riccati_cumulants_8_f64(primal: &QrhPrimalParams, expiry: f64) -> [f64; 8] {
    let n = primal.n;
    solve_riccati_cumulants_8_core(
        primal.a,
        primal.b,
        primal.c,
        primal.lambda,
        primal.theta0,
        primal.eta,
        primal.rho,
        &primal.weights[..n],
        &primal.gammas[..n],
        &primal.initial_factors[..n],
        expiry,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_riccati_cumulants_8_core<T: Real>(
    a: T,
    b: T,
    c: T,
    lambda: T,
    theta0: T,
    eta: T,
    rho: T,
    weights: &[T],
    gammas: &[T],
    initial_factors: &[T],
    expiry: T,
) -> [T; 8] {
    let n = weights.len();
    let np1 = n + 1;
    let sqrt_a = a.sqrt();
    let lam_eta = lambda * eta;

    let mut q_poly = Poly9::zero();
    q_poly.0[1] = T::from_f64(-0.5);
    q_poly.0[2] = T::from_f64(0.5);

    // Degree-1 drift coefficients: a_tilde = a0 + a1 * w, mu_tilde = mu0 + mu1 * w.
    let tilt1 = rho * sqrt_a * lam_eta;
    let mu0 = lambda * theta0;
    let mu1 = -tilt1 * b;
    let mut a0_mat = vec![T::zero(); n * n];
    let mut a1_mat = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            let diag = if i == j { -gammas[i] } else { T::zero() };
            a0_mat[i * n + j] = diag - lambda * weights[j];
            a1_mat[i * n + j] = tilt1 * weights[j];
        }
    }

    let mut w_hat = [T::zero(); MAX_FACTORS + 1];
    w_hat[..n].copy_from_slice(&weights[..n]);
    w_hat[n] = -b;

    let two_q_a = q_poly.scale(a * 2.0);
    let mut q0_hat = vec![Poly9::zero(); np1 * np1];
    for i in 0..np1 {
        for j in 0..np1 {
            q0_hat[i * np1 + j] = two_q_a.scale(w_hat[i] * w_hat[j]);
        }
    }

    let g_max = gammas.iter().map(|g| g.val()).fold(0.0_f64, f64::max);
    let w_l1: f64 = weights.iter().map(|w| w.val().abs()).sum();
    let scale = g_max + lambda.val() * w_l1 + 1.0;
    let k_double = base_doublings(scale, expiry.val());
    let h_base = expiry / 2.0_f64.powi(k_double as i32);

    let mut state = SdaPolyState::new_zero(n);
    for i in 0..n {
        state.e_mat[i * n + i] = Poly9::constant(T::one());
    }
    let mut tmp_st = SdaPolyState::new_zero(n);
    let mut k1 = SdaPolyState::new_zero(n);
    let mut k2 = SdaPolyState::new_zero(n);
    let mut k3 = SdaPolyState::new_zero(n);
    let mut k4 = SdaPolyState::new_zero(n);

    let mut ms_buf = vec![Poly9::zero(); np1];
    let mut es_buf = vec![Poly9::zero(); n];

    let mut rhs_into = |st: &SdaPolyState<T>, out: &mut SdaPolyState<T>| {
        for (i, msi) in ms_buf.iter_mut().enumerate().take(np1) {
            let mut s = Poly9::zero();
            for j in 0..n {
                s = s.add(st.m_hat[i * np1 + j]);
            }
            *msi = s.scale(lam_eta);
        }
        for i in 0..np1 {
            for j in i..np1 {
                let mut at_m = Poly9::zero();
                if i < n {
                    for k in 0..n {
                        at_m = at_m.add(Poly9::mul_deg1(
                            a0_mat[k * n + i],
                            a1_mat[k * n + i],
                            st.m_hat[k * np1 + j],
                        ));
                    }
                } else {
                    for k in 0..n {
                        at_m = at_m.add(Poly9::mul_deg1(mu0, mu1, st.m_hat[k * np1 + j]));
                    }
                }
                let mut m_a = Poly9::zero();
                if j < n {
                    for k in 0..n {
                        m_a = m_a.add(Poly9::mul_deg1(
                            a0_mat[k * n + j],
                            a1_mat[k * n + j],
                            st.m_hat[i * np1 + k],
                        ));
                    }
                } else {
                    for k in 0..n {
                        m_a = m_a.add(Poly9::mul_deg1(mu0, mu1, st.m_hat[i * np1 + k]));
                    }
                }
                let val = q0_hat[i * np1 + j]
                    .add(at_m)
                    .add(m_a)
                    .add(ms_buf[i].mul_both_zero0(ms_buf[j]));
                out.m_hat[i * np1 + j] = val;
                out.m_hat[j * np1 + i] = val;
            }
        }
        for (i, esi) in es_buf.iter_mut().enumerate().take(n) {
            let mut s = Poly9::zero();
            for j in 0..n {
                s = s.add(st.e_mat[i * n + j]);
            }
            *esi = s.scale(lam_eta);
        }
        for i in 0..n {
            for j in i..n {
                let val = es_buf[i].mul(es_buf[j]);
                out.g_mat[i * n + j] = val;
                out.g_mat[j * n + i] = val;
            }
        }
        for i in 0..n {
            let mut mv = Poly9::zero();
            for k in 0..n {
                mv = mv.add(Poly9::mul_deg1(mu0, mu1, st.e_mat[i * n + k]));
            }
            out.e_vec[i] = mv.add(es_buf[i].mul_rhs_zero0(ms_buf[n]));
            for j in 0..n {
                let mut ea = Poly9::zero();
                for k in 0..n {
                    ea = ea.add(Poly9::mul_deg1(
                        a0_mat[k * n + j],
                        a1_mat[k * n + j],
                        st.e_mat[i * n + k],
                    ));
                }
                out.e_mat[i * n + j] = ea.add(es_buf[i].mul_rhs_zero0(ms_buf[j]));
            }
        }
        let mut d_alpha = Poly9::zero();
        for ms_i in ms_buf.iter().take(n) {
            d_alpha = d_alpha.add(*ms_i);
        }
        out.alpha = d_alpha.scale(lam_eta * 0.5);
    };

    let add_scaled_into =
        |base: &SdaPolyState<T>, k_st: &SdaPolyState<T>, dt: T, out: &mut SdaPolyState<T>| {
            for idx in 0..(np1 * np1) {
                out.m_hat[idx] = base.m_hat[idx].add(k_st.m_hat[idx].scale(dt));
            }
            for idx in 0..(n * n) {
                out.e_mat[idx] = base.e_mat[idx].add(k_st.e_mat[idx].scale(dt));
                out.g_mat[idx] = base.g_mat[idx].add(k_st.g_mat[idx].scale(dt));
            }
            for idx in 0..n {
                out.e_vec[idx] = base.e_vec[idx].add(k_st.e_vec[idx].scale(dt));
            }
            out.alpha = base.alpha.add(k_st.alpha.scale(dt));
        };

    let sub_dt = h_base * 0.5;
    for _ in 0..2 {
        rhs_into(&state, &mut k1);
        add_scaled_into(&state, &k1, sub_dt * 0.5, &mut tmp_st);
        rhs_into(&tmp_st, &mut k2);
        add_scaled_into(&state, &k2, sub_dt * 0.5, &mut tmp_st);
        rhs_into(&tmp_st, &mut k3);
        add_scaled_into(&state, &k3, sub_dt, &mut tmp_st);
        rhs_into(&tmp_st, &mut k4);
        let w = sub_dt / 6.0;
        let two = T::from_f64(2.0);
        for idx in 0..(np1 * np1) {
            state.m_hat[idx] = state.m_hat[idx].add(
                k1.m_hat[idx]
                    .add(k2.m_hat[idx].scale(two))
                    .add(k3.m_hat[idx].scale(two))
                    .add(k4.m_hat[idx])
                    .scale(w),
            );
        }
        for idx in 0..(n * n) {
            state.e_mat[idx] = state.e_mat[idx].add(
                k1.e_mat[idx]
                    .add(k2.e_mat[idx].scale(two))
                    .add(k3.e_mat[idx].scale(two))
                    .add(k4.e_mat[idx])
                    .scale(w),
            );
            state.g_mat[idx] = state.g_mat[idx].add(
                k1.g_mat[idx]
                    .add(k2.g_mat[idx].scale(two))
                    .add(k3.g_mat[idx].scale(two))
                    .add(k4.g_mat[idx])
                    .scale(w),
            );
        }
        for idx in 0..n {
            state.e_vec[idx] = state.e_vec[idx].add(
                k1.e_vec[idx]
                    .add(k2.e_vec[idx].scale(two))
                    .add(k3.e_vec[idx].scale(two))
                    .add(k4.e_vec[idx])
                    .scale(w),
            );
        }
        state.alpha = state.alpha.add(
            k1.alpha
                .add(k2.alpha.scale(two))
                .add(k3.alpha.scale(two))
                .add(k4.alpha)
                .scale(w),
        );
    }

    // Preallocated scratch buffers reused across all K doublings.
    let mut b_mat = vec![Poly9::zero(); n * n];
    let mut w_inv = vec![Poly9::zero(); n * n];
    let mut pe = vec![Poly9::zero(); n * n];
    let mut rhs_v = vec![Poly9::zero(); n];
    let mut pv = vec![Poly9::zero(); n];
    let mut mp = vec![Poly9::zero(); np1 * np1];
    let mut m_new = vec![Poly9::zero(); np1 * np1];
    let mut e_new = vec![Poly9::zero(); n * n];
    let mut ev_new = vec![Poly9::zero(); n];
    let mut wg = vec![Poly9::zero(); n * n];
    let mut ewg = vec![Poly9::zero(); n * n];
    let mut g_new = vec![Poly9::zero(); n * n];

    for _ in 0..k_double {
        // B = G * M has constant term B[0] == 0 identically (since M[0] == 0).
        for i in 0..n {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(state.g_mat[i * n + k].mul_rhs_zero0(state.m_hat[k * np1 + j]));
                }
                b_mat[i * n + j] = s;
            }
        }

        // Exact degree-by-degree forward substitution for W = (I - B)^{-1}:
        //   W_0 = I,  W_m = B_m + sum_{r=1}^{m-1} B_r * W_{m-r}  (28 matmuls vs 315!)
        w_inv.fill(Poly9::zero());
        for i in 0..n {
            w_inv[i * n + i].0[0] = T::one();
        }
        #[allow(clippy::needless_range_loop)]
        for m in 1..9 {
            for i in 0..n {
                for j in 0..n {
                    let mut acc = b_mat[i * n + j].0[m];
                    for r in 1..m {
                        let mr = m - r;
                        for k in 0..n {
                            acc += b_mat[i * n + k].0[r] * w_inv[k * n + j].0[mr];
                        }
                    }
                    w_inv[i * n + j].0[m] = acc;
                }
            }
        }

        // Exact trace-derivative log-determinant:
        //   d/dw ln det(I - B) = -tr(W * B')  =>  [ln det]_m = -(1/m) * sum_{r=1}^m r * tr(W_{m-r} B_r)
        let mut ln_det = Poly9::zero();
        #[allow(clippy::needless_range_loop)]
        for m in 1..9 {
            let mut tr_sum = T::zero();
            // r = m: W_0 = I => tr(W_0 * B_m) = tr(B_m).
            let mut tr_bm = T::zero();
            for i in 0..n {
                tr_bm += b_mat[i * n + i].0[m];
            }
            tr_sum += tr_bm * (m as f64);
            for r in 1..m {
                let mr = m - r;
                let mut tr_wb = T::zero();
                for i in 0..n {
                    for j in 0..n {
                        tr_wb += w_inv[i * n + j].0[mr] * b_mat[j * n + i].0[r];
                    }
                }
                tr_sum += tr_wb * (r as f64);
            }
            ln_det.0[m] = -tr_sum / (m as f64);
        }

        state.alpha = state
            .alpha
            .scale(T::from_f64(2.0))
            .sub(ln_det.scale(T::from_f64(0.5)));

        for i in 0..n {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(w_inv[i * n + k].mul(state.e_mat[k * n + j]));
                }
                pe[i * n + j] = s;
            }
        }
        for i in 0..n {
            let mut gp = Poly9::zero();
            for k in 0..n {
                gp = gp.add(state.g_mat[i * n + k].mul_rhs_zero0(state.m_hat[k * np1 + n]));
            }
            rhs_v[i] = state.e_vec[i].add(gp);
        }
        for i in 0..n {
            let mut s = Poly9::zero();
            for k in 0..n {
                s = s.add(w_inv[i * n + k].mul(rhs_v[k]));
            }
            pv[i] = s;
        }

        for i in 0..np1 {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(pe[k * n + j].mul_rhs_zero0(state.m_hat[i * np1 + k]));
                }
                mp[i * np1 + j] = s;
            }
            let mut last = state.m_hat[i * np1 + n];
            for k in 0..n {
                last = last.add(pv[k].mul_rhs_zero0(state.m_hat[i * np1 + k]));
            }
            mp[i * np1 + n] = last;
        }

        for i in 0..np1 {
            for j in 0..np1 {
                let mut add = Poly9::zero();
                if i < n {
                    for k in 0..n {
                        add = add.add(state.e_mat[k * n + i].mul_rhs_zero0(mp[k * np1 + j]));
                    }
                } else {
                    for k in 0..n {
                        add = add.add(state.e_vec[k].mul_rhs_zero0(mp[k * np1 + j]));
                    }
                    add = add.add(mp[n * np1 + j]);
                }
                m_new[i * np1 + j] = state.m_hat[i * np1 + j].add(add);
            }
        }
        for i in 0..np1 {
            for j in (i + 1)..np1 {
                let avg = m_new[i * np1 + j]
                    .add(m_new[j * np1 + i])
                    .scale(T::from_f64(0.5));
                m_new[i * np1 + j] = avg;
                m_new[j * np1 + i] = avg;
            }
        }

        for i in 0..n {
            let mut sv = state.e_vec[i];
            for k in 0..n {
                sv = sv.add(state.e_mat[i * n + k].mul(pv[k]));
            }
            ev_new[i] = sv;
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(state.e_mat[i * n + k].mul(pe[k * n + j]));
                }
                e_new[i * n + j] = s;
            }
        }

        for i in 0..n {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(w_inv[i * n + k].mul(state.g_mat[k * n + j]));
                }
                wg[i * n + j] = s;
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(state.e_mat[i * n + k].mul(wg[k * n + j]));
                }
                ewg[i * n + j] = s;
            }
        }
        for i in 0..n {
            for j in i..n {
                let mut s = Poly9::zero();
                for k in 0..n {
                    s = s.add(ewg[i * n + k].mul(state.e_mat[j * n + k]));
                }
                let val = state.g_mat[i * n + j].add(s);
                g_new[i * n + j] = val;
                g_new[j * n + i] = val;
            }
        }

        std::mem::swap(&mut state.m_hat, &mut m_new);
        std::mem::swap(&mut state.e_mat, &mut e_new);
        std::mem::swap(&mut state.e_vec, &mut ev_new);
        std::mem::swap(&mut state.g_mat, &mut g_new);
    }

    let mut y0_hat = [T::zero(); MAX_FACTORS + 1];
    y0_hat[..n].copy_from_slice(&initial_factors[..n]);
    y0_hat[n] = T::one();
    let mut quad = Poly9::zero();
    for i in 0..np1 {
        let mut row = Poly9::zero();
        for j in 0..np1 {
            row = row.add(state.m_hat[i * np1 + j].scale(y0_hat[j]));
        }
        quad = quad.add(row.scale(y0_hat[i]));
    }
    let log_mgf = q_poly
        .scale(c * expiry)
        .add(state.alpha)
        .add(quad.scale(T::from_f64(0.5)));
    poly9_to_cumulants8(log_mgf)
}

// ============================================================================
// 3. Real OU Semigroup (E(tau), d(tau), Sigma(tau)) & Exact Quadratic VIX Engine
// ============================================================================

fn multiply<T: Real>(a: &[T], b: &[T], m: usize) -> Vec<T> {
    let size = m * m;
    let mut out = vec![T::zero(); size];
    for i in 0..m {
        for j in 0..m {
            let mut sum = T::zero();
            for r in 0..m {
                sum += a[i * m + r] * b[r * m + j];
            }
            out[i * m + j] = sum;
        }
    }
    out
}

/// For a linear system with drift B and input v, compute E = exp(B t),
/// C = ∫₀¹ g(s)g(s)ᵀ ds, W = ∫₀¹ (1-s)g(s)g(s)ᵀ ds, g(s) = exp(B t s)v.
/// The last coordinate of the state is 1, so its drift column encodes
/// the constant forcing. For the VIX window use the transposed system
/// with the variance observation in place of the noise. Centering the
/// state first keeps the small floor when the aggregate is near b.
fn ou_moments<T: Real>(
    model: &QrhMatrixRiccatiModel<T>,
    t: T,
    window_center: Option<&[T]>,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let window = window_center.is_some();
    let center = window_center.unwrap_or_default();
    let z = center
        .iter()
        .zip(&model.weights)
        .fold(T::zero(), |a, (&x, &w)| a + x * w);
    let n = model.num_factors();
    let m = n + 1;
    let size = m * m;
    let max_speed = model.gammas.iter().map(|g| g.val()).fold(0., f64::max);
    let feedback = model.lambda.val() * model.weights.iter().map(|w| w.val().abs()).sum::<f64>();
    // Scale to h ||A|| <= 1/512. The neglected seventh-order term
    // of the second moment is then below 4e-21.
    let k = (t.val().log2() + (max_speed + feedback).log2() + 9.)
        .ceil()
        .clamp(0., 1023.) as i32;
    let h = t * 2_f64.powi(-k);
    let mut b = vec![T::zero(); size];
    let mut v = vec![T::zero(); m];
    for i in 0..n {
        for j in 0..n {
            let diag = if i == j { -model.gammas[i] } else { T::zero() };
            let idx = if window { j * m + i } else { i * m + j };
            b[idx] = (diag - model.lambda * model.weights[j]) * h;
        }
        let idx = if window { n * m + i } else { i * m + n };
        b[idx] = (model.lambda * h) * (model.theta0 - z);
        if let Some(&state) = center.get(i) {
            b[idx] -= (model.gammas[i] * h) * state;
        }
        v[i] = if window {
            model.weights[i]
        } else {
            model.lambda * model.eta
        };
    }
    if window {
        v[n] = z - model.b;
    }

    // Taylor coefficients of E and G = ggᵀ, using G' = B G + G Bᵀ.
    let mut e = vec![T::zero(); size];
    let mut term = b.clone();
    let mut g: Vec<T> = v
        .iter()
        .flat_map(|&x| v.iter().map(move |&y| x * y))
        .collect();
    let mut c = g.clone();
    let mut w = if window {
        g.iter().map(|&x| x * 0.5).collect()
    } else {
        Vec::new()
    };
    for p in 1..=6 {
        let d = p as f64;
        if p > 1 {
            term = multiply(&b, &term, m);
            for x in &mut term {
                *x = *x / d;
            }
        }
        let bg = multiply(&b, &g, m);
        for i in 0..m {
            for j in 0..m {
                let idx = i * m + j;
                e[idx] += term[idx];
                g[idx] = (bg[idx] + bg[j * m + i]) / d;
                c[idx] += g[idx] / (d + 1.);
                if window {
                    w[idx] += g[idx] / ((d + 1.) * (d + 2.));
                }
            }
        }
    }
    let mut diag_delta = Vec::with_capacity(m);
    for i in 0..m {
        diag_delta.push(e[i * m + i]);
        e[i * m + i] += T::one();
    }
    for _ in 0..k {
        // Split each integral at 1/2 and propagate the second half by E.
        let extend = |x: &mut [T], extra: Option<&[T]>| {
            let ex = multiply(&e, x, m);
            for i in 0..m {
                for j in i..m {
                    let mut sum = T::zero();
                    for r in 0..m {
                        sum += ex[i * m + r] * e[j * m + r];
                    }
                    let idx = i * m + j;
                    let value = if let Some(c) = extra {
                        (x[idx] + c[idx] + sum) * 0.25
                    } else {
                        (x[idx] + sum) * 0.5
                    };
                    x[idx] = value;
                    x[j * m + i] = value;
                }
            }
        };
        if window {
            extend(&mut w, Some(&c));
        }
        extend(&mut c, None);
        let mut next = multiply(&e, &e, m);
        // Keep slow diagonal decays as E_ii - 1 while squaring. A fast
        // factor can force the initial step below their rounding unit.
        for i in 0..m {
            let d = diag_delta[i];
            if d.val().abs() < 0.5 {
                let mut change = d * (d + 2.);
                for j in 0..m {
                    if j != i {
                        change += e[i * m + j] * e[j * m + i];
                    }
                }
                diag_delta[i] = change;
                next[i * m + i] = T::one() + change;
            }
        }
        e = next;
    }
    (e, c, w)
}

pub(super) fn factor_moments<T: Real>(model: &QrhMatrixRiccatiModel<T>, t: T) -> (Vec<T>, Vec<T>) {
    let n = model.num_factors();
    let m = n + 1;
    let (e, c, _) = ou_moments(model, t, None);
    let mut mean = vec![T::zero(); n];
    let mut cov = vec![T::zero(); n * n];
    for i in 0..n {
        let mut value = T::zero();
        for j in 0..n {
            value += e[i * m + j] * model.initial_factors[j];
            cov[i * n + j] = c[i * m + j] * t;
        }
        mean[i] = e[i * m + n] + value;
    }
    (mean, cov)
}

pub(super) fn window_coefficients<T: Real>(
    model: &QrhMatrixRiccatiModel<T>,
    window: f64,
    center: &[T],
) -> Result<(T, Vec<T>, Vec<T>), ModelsError> {
    let n = model.num_factors();
    let m = n + 1;
    let (_, c, w) = ou_moments(model, T::from_f64(window), Some(center));
    let mut beta = vec![T::zero(); n];
    let mut gamma = vec![T::zero(); n * n];
    let mut noise = T::zero();
    for i in 0..n {
        beta[i] = model.a * c[i * m + n] * 2.;
        for j in 0..n {
            gamma[i * n + j] = model.a * c[i * m + j];
            noise += w[i * m + j];
        }
    }
    // Interchanging the time and covariance integrals gives the weight
    // (1-s) for the shared noise. The normalized window contributes one t.
    let sigma = model.lambda * model.eta;
    let alpha = model.c + model.a * (c[n * m + n] + noise * window * sigma * sigma);
    if !alpha.all_lanes_finite() || !beta.iter().chain(&gamma).all(Real::all_lanes_finite) {
        return Err(ModelsError::InvalidInput(
            "non-finite QRH VIX² quadratic-form coefficients",
        ));
    }
    Ok((alpha, beta, gamma))
}

// Take traces directly in the original coordinates. At zero expiry
// Cholesky has rank zero while the covariance still has active lanes.
pub(super) fn quadratic_cumulants<T: Real>(q0: T, g: &[T], gamma: &[T], cov: &[T]) -> [T; 4] {
    let n = g.len();
    let p = multiply(gamma, cov, n);
    let p2 = multiply(&p, &p, n);
    let mut tr1 = T::zero();
    let mut tr2 = T::zero();
    let mut tr3 = T::zero();
    let mut tr4 = T::zero();
    for i in 0..n {
        tr1 += p[i * n + i];
        tr2 += p2[i * n + i];
        for j in 0..n {
            tr3 += p2[i * n + j] * p[j * n + i];
            tr4 += p2[i * n + j] * p2[j * n + i];
        }
    }
    let dot = |u: &[T], v: &[T]| u.iter().zip(v).fold(T::zero(), |a, (&x, &y)| a + x * y);
    let mv = |a: &[T], v: &[T]| a.chunks_exact(n).map(|row| dot(row, v)).collect::<Vec<_>>();
    let v = mv(cov, g);
    let w = mv(gamma, &v);
    [
        q0 + tr1,
        tr2 * 2. + dot(g, &v),
        tr3 * 8. + dot(&v, &w) * 6.,
        (tr4 + dot(&w, &mv(cov, &w))) * 48.,
    ]
}

/// Complete-pivoting Cholesky `C = L * L^T` for symmetric PSD `n x n` matrix, returning
/// compact L, rank and any active second-order Schur complement.
pub(super) fn psd_cholesky_compact<T: Real>(cov: &[T], n: usize) -> (Vec<T>, usize, Vec<T>) {
    let mut trace = 0.0_f64;
    for i in 0..n {
        trace += cov[i * n + i].val().max(0.0);
    }
    if trace <= 0.0 {
        return (Vec::new(), 0, Vec::new());
    }
    let zero_tol = 1e-26 * trace;
    let mut work = cov.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut l_full = vec![T::zero(); n * n];
    let mut rank = 0usize;
    for k in 0..n {
        let mut best_pos = k;
        let mut best_diag = work[perm[k] * n + perm[k]].val();
        for (pos, &row_idx) in perm.iter().enumerate().skip(k) {
            let d = work[row_idx * n + row_idx].val();
            if d > best_diag {
                best_diag = d;
                best_pos = pos;
            }
        }
        if best_diag <= zero_tol {
            break;
        }
        perm.swap(k, best_pos);
        let piv = perm[k];
        let l_kk = work[piv * n + piv].sqrt();
        l_full[piv * n + k] = l_kk;
        for &r in &perm[(k + 1)..n] {
            l_full[r * n + k] = work[r * n + piv] / l_kk;
        }
        for a in (k + 1)..n {
            let ra = perm[a];
            let l_ak = l_full[ra * n + k];
            for &rb in &perm[a..n] {
                let upd = work[ra * n + rb] - l_ak * l_full[rb * n + k];
                work[ra * n + rb] = upd;
                work[rb * n + ra] = upd;
            }
        }
        rank = k + 1;
    }
    let mut compact = vec![T::zero(); n * rank];
    for i in 0..n {
        for j in 0..rank {
            compact[i * rank + j] = l_full[i * n + j];
        }
    }
    let mut residual = Vec::new();
    if rank < n && rank > 0 && T::needs_second_order() {
        residual.resize(n * n, T::zero());
        for &i in &perm[rank..] {
            for &j in &perm[rank..] {
                let p = i * n + j;
                residual[p] = work[p] - work[p].val();
            }
        }
    }
    (compact, rank, residual)
}

// When two rates coincide, the discarded conditional covariance R is
// second order in their separation. Integrating out this noise adds
// tr(Gamma R) + s (g+2 Gamma L x)ᵀ R (g+2 Gamma L x)/2 to W in the
// exponential transform, exactly through second order in the rates.
pub(super) fn residual_shift<T: Real>(
    residual: &[T],
    gamma: &[T],
    g: &[T],
    gl: &[T],
    unit2: f64,
) -> (T, Vec<T>) {
    if residual.is_empty() {
        return (T::zero(), Vec::new());
    }
    let n = g.len();
    let r = gl.len() / n;
    let m = r + 1;
    let mut trace = T::zero();
    let mut rf = vec![T::zero(); n * m];
    let entry = |i: usize, j: usize| {
        if j == r {
            g[i] / unit2
        } else {
            gl[i * r + j] / unit2
        }
    };
    for i in 0..n {
        for j in 0..n {
            let x = residual[i * n + j];
            trace += gamma[i * n + j] * x;
            for k in 0..m {
                rf[i * m + k] += x * entry(j, k);
            }
        }
    }
    let mut shift = vec![T::zero(); m * m];
    for i in 0..m {
        for j in i..m {
            let mut s = T::zero();
            for k in 0..n {
                s += entry(k, i) * rf[k * m + j];
            }
            // Last column holds linear terms, last diagonal the constant.
            let value = s * if i == r { 0.5 } else { 2. };
            shift[i * m + j] = value;
            shift[j * m + i] = value;
        }
    }
    (trace / unit2, shift)
}

/// Log Laplace transform `log E[exp(-s * W)]` for `W = q0 + ell^T xi + xi^T Q xi`,
/// `xi ~ N(0, I_r)`, `Q >= 0`, `s >= 0`, using SPD Cholesky of `I_r + 2*s*Q`.
fn quad_form_log_laplace<T: Real>(q0: T, ell: &[T], q_mat: &[T], h: &[T], s: T) -> T {
    let r = ell.len();
    let adjusted = |x: T, i: usize, j: usize| {
        if h.is_empty() {
            x
        } else {
            x - s * h[i * (r + 1) + j]
        }
    };
    // Cholesky M = I + 2*s*Q = L * L^T (strictly SPD for all s >= 0 since Q >= 0).
    let mut l_mat = vec![T::zero(); r * r];
    let mut log_det_half = T::zero();
    for i in 0..r {
        for j in 0..=i {
            let mut sum = adjusted(q_mat[i * r + j], i, j) * (s * 2.);
            for k in 0..j {
                sum -= l_mat[i * r + k] * l_mat[j * r + k];
            }
            if i == j {
                l_mat[i * r + i] = (sum + 1.).sqrt();
                log_det_half += sum.ln_1p() * 0.5;
            } else {
                l_mat[i * r + j] = sum / l_mat[j * r + j];
            }
        }
    }
    // Solve L * y = ell => ell^T M^{-1} ell = ||y||^2.
    let mut y = vec![T::zero(); r];
    let mut quad_ell = T::zero();
    for i in 0..r {
        let mut sum = adjusted(ell[i], i, r);
        for k in 0..i {
            sum -= l_mat[i * r + k] * y[k];
        }
        y[i] = sum / l_mat[i * r + i];
        quad_ell += y[i] * y[i];
    }
    -s * adjusted(q0, r, r) + s * s * quad_ell * 0.5 - log_det_half
}

/// For M = I - 2sQ, return s ellᵀM⁻¹ell / 2 and log(det M) / 2.
/// The LDLᵀ pivots remain below the real axis for Im(s) > 0, so their
/// individual principal logs continue the determinant without wrapping.
fn quadratic_transform<T: Real>(
    ell: &[T],
    q_mat: &[T],
    h: &[T],
    s: Complex<T>,
) -> (Complex<T>, Complex<T>) {
    let r = ell.len();
    let adjusted = |x: T, i: usize, j: usize| {
        if h.is_empty() {
            Complex::from_real(x)
        } else {
            s * h[i * (r + 1) + j] + x
        }
    };
    let mut l_mat = vec![Complex::zero(); r * r];
    let mut d_diag = vec![Complex::zero(); r];
    let two_s = s * T::from_f64(2.);
    let mut log_det_half = Complex::zero();

    for j in 0..r {
        let mut sum = Complex::one() - two_s * adjusted(q_mat[j * r + j], j, j);
        for k in 0..j {
            let l_jk = l_mat[j * r + k];
            sum = sum - l_jk * l_jk * d_diag[k];
        }
        d_diag[j] = sum;
        log_det_half = log_det_half + sum.ln() * T::from_f64(0.5);
        l_mat[j * r + j] = Complex::one();
        for i in (j + 1)..r {
            let mut s_ij = -two_s * adjusted(q_mat[i * r + j], i, j);
            for k in 0..j {
                s_ij = s_ij - l_mat[i * r + k] * l_mat[j * r + k] * d_diag[k];
            }
            l_mat[i * r + j] = s_ij / sum;
        }
    }

    // Solve L * y = ell, then ell^T M^{-1} ell = sum_k y_k^2 / d_k.
    let mut y = vec![Complex::zero(); r];
    let mut quad_ell = Complex::zero();
    for i in 0..r {
        let mut s = adjusted(ell[i], i, r);
        for k in 0..i {
            s = s - l_mat[i * r + k] * y[k];
        }
        y[i] = s;
        quad_ell = quad_ell + (s * s) / d_diag[i];
    }

    (
        s * quad_ell * T::from_f64(0.5) + adjusted(T::zero(), r, r),
        log_det_half,
    )
}

/// exp(s K²) ∫_K^∞ exp(-s x²) dx, continued into the upper half-plane.
/// At large |s K²|, substitute y = s(x² - K²) and integrate the resulting
/// exp(-y) / sqrt(s K² + y) on the positive ray to avoid cancellation.
fn scaled_fresnel_tail<T: Real>(
    s: Complex<T>,
    strike: T,
    lag_nodes: &[f64],
    lag_weights: &[f64],
) -> Complex<T> {
    let z = s * strike * strike;
    let scale = Complex::from_f64(0.5, 0.) / s.sqrt();
    // On the negative real ray the Laguerre form has a nearby
    // square-root singularity. Switch later on that side.
    let left = z.re.val() < 0.;
    let cutoff = if left { 40. } else { 5. };
    if z.re.val().hypot(z.im.val()) < cutoff {
        let rule = gauss_legendre(if left { 32 } else { 16 });
        let mut sum = Complex::zero();
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let u = 0.5 * (1. + x);
            sum = sum + (-z * T::from_f64(u * u)).exp() * T::from_f64(w * 0.5);
        }
        z.exp() * (scale * T::from_f64(PI.sqrt()) - sum * strike)
    } else {
        let mut sum = Complex::zero();
        for (&x, &w) in lag_nodes.iter().zip(lag_weights) {
            sum = sum + Complex::from_f64(w, 0.) / (z + T::from_f64(x)).sqrt();
        }
        scale * sum
    }
}

/// Exact VIX future $\mathbb{E}[\sqrt{W}]$ via the real Laplace identity
/// $\mathbb{E}[\sqrt{W}] = \frac{1}{\sqrt{\pi} s_0} \int_0^{\pi/2} \frac{1 - \mathcal{L}_W(s_0^2 \tan^2\phi)}{\sin^2\phi}\,d\phi$.
pub(super) fn exact_vix_future_laplace<T: Real>(
    q0: T,
    ell: &[T],
    q_mat: &[T],
    h: &[T],
    vix2_mean: T,
) -> T {
    if ell.is_empty() || vix2_mean.val() <= 0.0 {
        return q0.max_val(T::zero()).sqrt();
    }
    // Split at pi/4. Use x=tan(phi) on the first half, x=cot(phi)
    // on the second. Near a zero floor the remaining Laplace transform
    // can vary sharply at x=0, so refine that end geometrically.
    let scale = vix2_mean.val().sqrt();
    let log_lap =
        |x: f64| quad_form_log_laplace(q0, ell, q_mat, h, T::from_f64(x * x / vix2_mean.val()));
    let rule = gauss_legendre(24);
    let mut integral = T::one();
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
        let x = 0.5 * (node + 1.);
        integral -= log_lap(x).exp_m1() * (0.5 * weight / (x * x));
    }
    (integral - laplace_tail(log_lap)) * (scale / PI.sqrt())
}

// Integral of E[exp(-a W/x²)] over 0 < x < 1.
fn laplace_tail<T: Real>(log_lap: impl Fn(f64) -> T) -> T {
    let rule = gauss_legendre(24);
    let mut integral = T::zero();
    let mut upper = 1.;
    for _ in 0..16 {
        let mut panel = T::zero();
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let x = upper * (0.625 + 0.375 * node);
            panel += log_lap(1. / x).exp() * weight;
        }
        panel *= T::from_f64(upper * 0.375);
        integral += panel;
        // The integrand is nonnegative and increases with x. The
        // remaining interval is a third the width of the previous one.
        if panel.val() <= f64::EPSILON * integral.val() {
            break;
        }
        upper *= 0.25;
    }
    integral
}

// Bracket a negative contour origin by minimizing the log Chernoff
// bound for W <= K². A bound below the binary64 range needs no inversion.
fn put_tilt(gap: f64, ell: &[f64], q: &[f64], norm: f64, mut a: f64) -> Option<f64> {
    if gap >= 40. * norm {
        return None;
    }
    if gap > 0. {
        a = a.max(gap / (norm * norm));
    }
    let loss = |x: f64| quad_form_log_laplace(gap, ell, q, &[], x);
    let mut best = loss(a);
    for _ in 0..60 {
        if best < -745. {
            return None;
        }
        let next = loss(2. * a);
        if next >= best {
            break;
        }
        a *= 2.;
        best = next;
    }
    let (mut lo, mut hi) = (0.5 * a, 2. * a);
    for _ in 0..5 {
        let mid = 0.5 * (lo + hi);
        if loss(0.5 * (lo + mid)) < loss(0.5 * (hi + mid)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

/// Integrate E[exp(s(W-K²))] times the scaled Fresnel tail divided by s.
/// Start in the payoff's moment strip. On the imaginary axis the
/// effective coefficient of s is q0 - K² + Re(s ellᵀ(I-2sQ)⁻¹ell / 2).
/// Tilt each panel against its sign so the tails decay even when the
/// quadratic form is almost deterministic. Only the mesh is passive.
pub(super) fn vix_premium<T: Real>(
    q0: T,
    ell: &[T],
    q_mat: &[T],
    h: &[T],
    strike: T,
    is_call: bool,
    lag: (&[f64], &[f64]),
) -> T {
    let n = ell.len();
    let q: Vec<f64> = q_mat.iter().copied().map(Real::val).collect();
    let l: Vec<f64> = ell.iter().copied().map(Real::val).collect();
    let trace = (0..n).map(|i| q[i * n + i]).sum::<f64>();
    let norm = l.iter().fold(0_f64, |x, &y| x.hypot(y));
    let gap = q0 - strike * strike;
    let mut start = 0.25 / trace.max(norm).max(gap.val());
    let d = -gap.val();
    if is_call && d > trace && trace > 0. {
        // The scalar saddle bounds the multidimensional one from below
        // since every eigenvalue is <= trace. Solve the quadratic in
        // 1-2s trace, rationalizing the small root near the mean.
        let shift = 0.25 * (norm / trace.sqrt()).powi(2);
        let x = d + shift;
        let root = trace.hypot(2. * (shift * x).sqrt());
        let saddle = ((d - trace) / (2. * x - trace + root)) / trace;
        start = start.max(saddle);
    }
    let mut value = T::zero();
    let (intercept, mut height) = if !is_call {
        let Some(a) = put_tilt(gap.val(), &l, &q, norm, start) else {
            return T::zero();
        };
        // The put kernel subtracts sqrt(pi)/(2 sqrt(s)) from the
        // unscaled call tail. Deform that term onto the negative
        // real ray from -a to -infinity, giving the same Laplace tail.
        value = laplace_tail(|x| quad_form_log_laplace(q0, ell, q_mat, h, T::from_f64(a * x * x)))
            * (PI / a).sqrt();
        start = -a;
        (start, a / 8.)
    } else if d > 0. {
        (start, start.min(1. / d))
    } else {
        (0., start)
    };
    let mut left = Complex::from_f64(start, 0.);
    let rule = gauss_legendre(32);
    for panel in 0..56 {
        let phase = if gap.val() > 0. {
            gap.val()
                + quadratic_transform(&l, &q, &[], Complex::new(0., height))
                    .0
                    .re
        } else {
            gap.val()
        };
        let right = Complex::from_f64(intercept - 0.35_f64.copysign(phase) * height, height);
        let step = (right - left) * T::from_f64(0.5);
        let mut largest = 0_f64;
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let s = left + step * T::from_f64(1. + x);
            let (shift, log_det_half) = quadratic_transform(ell, q_mat, h, s);
            let log_mgf = s * (shift + gap) - log_det_half;
            if log_mgf.re.val() < -745. {
                continue;
            }
            let tail = scaled_fresnel_tail(s, strike, lag.0, lag.1);
            let term = (log_mgf.exp() * tail * (step / s)).im;
            value += term * w;
            largest = largest.max(term.val().abs());
        }
        if panel >= 5 && largest < 1e-15 * value.val().abs().max(1e-300) {
            break;
        }
        left = right;
        height *= 2.;
    }
    value * FRAC_1_PI
}
