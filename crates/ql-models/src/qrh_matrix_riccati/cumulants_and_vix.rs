use super::sda_primal::QrhPrimalParams;
use super::{MAX_FACTORS, QrhMatrixRiccatiModel};
use crate::Complex;
use ql_ad::Real;
use ql_math::quadrature::gauss_legendre;
use std::f64::consts::{FRAC_1_PI, FRAC_PI_2, FRAC_PI_4, PI, SQRT_2};

// ============================================================================
// 2. Exact Degree-8 Truncated Taylor Ring (T[w]/(w^9)) Redheffer Doubling
//    for Exact Log-Return Cumulants [kappa_1, ..., kappa_8]
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct Poly9<T: Real>([T; 9]);

impl<T: Real> Poly9<T> {
    #[inline]
    fn zero() -> Self {
        Self([T::zero(); 9])
    }

    #[inline]
    fn constant(c0: T) -> Self {
        let mut a = [T::zero(); 9];
        a[0] = c0;
        Self(a)
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }

    #[inline]
    fn scale(self, s: T) -> Self {
        Self(self.0.map(|x| x * s))
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut out = [T::zero(); 9];
        for i in 0..9 {
            let a = self.0[i];
            for j in 0..(9 - i) {
                out[i + j] += a * rhs.0[j];
            }
        }
        Self(out)
    }

    /// Product `(a0 + a1*w) * rhs` for degree-1 left operands (`a_tilde`, `mu_tilde`).
    #[inline]
    fn mul_deg1(a0: T, a1: T, rhs: Self) -> Self {
        let mut out = [T::zero(); 9];
        out[0] = a0 * rhs.0[0];
        for j in 1..9 {
            out[j] = a0 * rhs.0[j] + a1 * rhs.0[j - 1];
        }
        Self(out)
    }

    /// Product `lhs * rhs` where `rhs.0[0] == 0` identically (`M_hat`).
    #[inline]
    fn mul_rhs_zero0(self, rhs: Self) -> Self {
        let mut out = [T::zero(); 9];
        for i in 0..8 {
            let a = self.0[i];
            for j in 1..(9 - i) {
                out[i + j] += a * rhs.0[j];
            }
        }
        Self(out)
    }

    /// Product `lhs * rhs` where both `lhs.0[0] == 0` and `rhs.0[0] == 0` (`ms * ms`).
    #[inline]
    fn mul_both_zero0(self, rhs: Self) -> Self {
        let mut out = [T::zero(); 9];
        for i in 1..8 {
            let a = self.0[i];
            for j in 1..(9 - i) {
                out[i + j] += a * rhs.0[j];
            }
        }
        Self(out)
    }
}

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
    let target_steps = (expiry.val() * scale / 0.01).ceil().max(1.0);
    let k_double = (target_steps.log2().ceil().max(0.0) as u32).clamp(4, 24);
    let h_base = expiry / (1_u64 << k_double) as f64;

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
    const FACT: [f64; 8] = [1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0];
    std::array::from_fn(|idx| log_mgf.0[idx + 1] * FACT[idx])
}

// ============================================================================
// 3. Real OU Semigroup (E(tau), d(tau), Sigma(tau)) & Exact Quadratic VIX Engine
// ============================================================================

/// Exact real OU semigroup on `[0, tau]` via RK4 base step + exact semigroup doubling:
/// - `E(tau) = exp(A * tau)`
/// - `d(tau) = (int_0^tau exp(A s) ds) * mu0`
/// - `Sigma(tau) = int_0^tau exp(A s) sigma_Y sigma_Y^T exp(A^T s) ds`
pub(super) fn solve_real_ou_semigroup<T: Real>(
    model: &QrhMatrixRiccatiModel<T>,
    tau: T,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let n = model.num_factors();
    if tau.val() <= 0.0 {
        let mut e = vec![T::zero(); n * n];
        for i in 0..n {
            e[i * n + i] = T::one();
        }
        return (e, vec![T::zero(); n], vec![T::zero(); n * n]);
    }
    let lam_eta = model.lambda * model.eta;
    let mu0 = model.lambda * model.theta0;
    let mut a_mat = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            let diag = if i == j { -model.gammas[i] } else { T::zero() };
            a_mat[i * n + j] = diag - model.lambda * model.weights[j];
        }
    }

    let g_max = model.gammas.iter().map(|g| g.val()).fold(0.0_f64, f64::max);
    let w_l1: f64 = model.weights.iter().map(|w| w.val().abs()).sum();
    let scale = g_max + model.lambda.val() * w_l1 + 1.0;
    let target_steps = (tau.val() * scale / 0.01).ceil().max(1.0);
    let k_double = (target_steps.log2().ceil().max(0.0) as u32).clamp(3, 24);
    let h = tau / (1_u64 << k_double) as f64;

    // Initialize E(h), d(h), Sigma(h) via 2 RK4 substeps on [0, h].
    let mut e_mat = vec![T::zero(); n * n];
    for i in 0..n {
        e_mat[i * n + i] = T::one();
    }
    let mut d_vec = vec![T::zero(); n];
    let mut cov = vec![T::zero(); n * n];

    let ou_rhs = |e: &[T]| -> (Vec<T>, Vec<T>, Vec<T>) {
        // dE = E * A, dd = E * mu0_vec, dCov = (E * sigma_Y) * (E * sigma_Y)^T.
        let mut de = vec![T::zero(); n * n];
        let mut dd = vec![T::zero(); n];
        let mut es = vec![T::zero(); n];
        for i in 0..n {
            let mut row_sum = T::zero();
            for j in 0..n {
                row_sum += e[i * n + j];
                let mut acc = T::zero();
                for k in 0..n {
                    acc += e[i * n + k] * a_mat[k * n + j];
                }
                de[i * n + j] = acc;
            }
            dd[i] = row_sum * mu0;
            es[i] = row_sum * lam_eta;
        }
        let mut dc = vec![T::zero(); n * n];
        for i in 0..n {
            for j in i..n {
                let v = es[i] * es[j];
                dc[i * n + j] = v;
                dc[j * n + i] = v;
            }
        }
        (de, dd, dc)
    };

    let sub_dt = h * 0.5;
    for _ in 0..2 {
        let (ke1, kd1, kc1) = ou_rhs(&e_mat);
        let e2: Vec<T> = e_mat
            .iter()
            .zip(&ke1)
            .map(|(&a, &b)| a + b * (sub_dt * 0.5))
            .collect();
        let (ke2, kd2, kc2) = ou_rhs(&e2);
        let e3: Vec<T> = e_mat
            .iter()
            .zip(&ke2)
            .map(|(&a, &b)| a + b * (sub_dt * 0.5))
            .collect();
        let (ke3, kd3, kc3) = ou_rhs(&e3);
        let e4: Vec<T> = e_mat
            .iter()
            .zip(&ke3)
            .map(|(&a, &b)| a + b * sub_dt)
            .collect();
        let (ke4, kd4, kc4) = ou_rhs(&e4);

        let w = sub_dt / 6.0;
        for idx in 0..(n * n) {
            e_mat[idx] += (ke1[idx] + ke2[idx] * 2.0 + ke3[idx] * 2.0 + ke4[idx]) * w;
            cov[idx] += (kc1[idx] + kc2[idx] * 2.0 + kc3[idx] * 2.0 + kc4[idx]) * w;
        }
        for idx in 0..n {
            d_vec[idx] += (kd1[idx] + kd2[idx] * 2.0 + kd3[idx] * 2.0 + kd4[idx]) * w;
        }
    }

    // Exact semigroup doublings: d_{2h} = d_h + E_h d_h, Cov_{2h} = Cov_h + E_h Cov_h E_h^T, E_{2h} = E_h^2.
    for _ in 0..k_double {
        let mut d_next = vec![T::zero(); n];
        for i in 0..n {
            let mut s = d_vec[i];
            for k in 0..n {
                s += e_mat[i * n + k] * d_vec[k];
            }
            d_next[i] = s;
        }
        let mut ec = vec![T::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = T::zero();
                for k in 0..n {
                    s += e_mat[i * n + k] * cov[k * n + j];
                }
                ec[i * n + j] = s;
            }
        }
        let mut cov_next = vec![T::zero(); n * n];
        for i in 0..n {
            for j in i..n {
                let mut s = T::zero();
                for k in 0..n {
                    s += ec[i * n + k] * e_mat[j * n + k];
                }
                let val = cov[i * n + j] + s;
                cov_next[i * n + j] = val;
                cov_next[j * n + i] = val;
            }
        }
        let mut e_next = vec![T::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = T::zero();
                for k in 0..n {
                    s += e_mat[i * n + k] * e_mat[k * n + j];
                }
                e_next[i * n + j] = s;
            }
        }
        d_vec = d_next;
        cov = cov_next;
        e_mat = e_next;
    }

    (e_mat, d_vec, cov)
}

/// Complete-pivoting Cholesky `C = L * L^T` for symmetric PSD `n x n` matrix, returning
/// compact `(L_n_by_r, rank)`.
pub(super) fn psd_cholesky_compact<T: Real>(cov: &[T], n: usize) -> (Vec<T>, usize) {
    let mut trace = 0.0_f64;
    for i in 0..n {
        trace += cov[i * n + i].val().max(0.0);
    }
    if trace <= 0.0 {
        return (Vec::new(), 0);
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
    (compact, rank)
}

/// Real Laplace transform `L_W(s) = E[exp(-s * W)]` for `W = q0 + ell^T xi + xi^T Q xi`,
/// `xi ~ N(0, I_r)`, `Q >= 0`, `s >= 0`, using SPD Cholesky of `I_r + 2*s*Q`.
fn quad_form_laplace_real<T: Real>(q0: T, ell: &[T], q_mat: &[T], r: usize, s: T) -> T {
    if r == 0 || s.val() == 0.0 {
        return (-s * q0).exp();
    }
    // Cholesky M = I + 2*s*Q = L * L^T (strictly SPD for all s >= 0 since Q >= 0).
    let mut l_mat = vec![T::zero(); r * r];
    let mut log_det_half = T::zero();
    for i in 0..r {
        for j in 0..=i {
            let mut sum = if i == j {
                T::one() + q_mat[i * r + i] * (s * 2.0)
            } else {
                q_mat[i * r + j] * (s * 2.0)
            };
            for k in 0..j {
                sum -= l_mat[i * r + k] * l_mat[j * r + k];
            }
            if i == j {
                let diag = sum.max_val(T::from_f64(1e-30)).sqrt();
                l_mat[i * r + i] = diag;
                log_det_half += diag.ln();
            } else {
                l_mat[i * r + j] = sum / l_mat[j * r + j];
            }
        }
    }
    // Solve L * y = ell => ell^T M^{-1} ell = ||y||^2.
    let mut y = vec![T::zero(); r];
    let mut quad_ell = T::zero();
    for i in 0..r {
        let mut sum = ell[i];
        for k in 0..i {
            sum -= l_mat[i * r + k] * y[k];
        }
        y[i] = sum / l_mat[i * r + i];
        quad_ell += y[i] * y[i];
    }
    let exponent = -s * q0 + s * s * quad_ell * 0.5 - log_det_half;
    if exponent.val() < -730.0 {
        T::zero()
    } else {
        exponent.exp()
    }
}

/// Branch-cut-free complex characteristic function `psi_W(u) = E[exp(i u W)]` for `u >= 0`
/// via symmetric `L D L^T` factorization of `I_r - 2 i u Q`.
///
/// By Cauchy's interlacing theorem on symmetric PSD `Q`, every diagonal pivot `d_k` satisfies
/// `arg(d_k) in (-pi/2, 0]` with `Re(d_k) >= 1`, so `sum_k ln(d_k)` has zero branch cuts.
fn quad_form_cf_imhof<T: Real>(q0: T, ell: &[T], q_mat: &[T], r: usize, u: f64) -> Complex<T> {
    if r == 0 || u == 0.0 {
        return Complex::new((q0 * u).cos(), (q0 * u).sin());
    }
    // Symmetric L D L^T factorization (ordinary transpose, no conjugation) of M = I - 2*i*u*Q.
    let mut l_mat = vec![Complex::zero(); r * r];
    let mut d_diag = vec![Complex::zero(); r];
    let two_u = 2.0 * u;
    let mut log_det_half = Complex::zero();

    for j in 0..r {
        let mut sum = Complex::new(T::one(), -q_mat[j * r + j] * two_u);
        for k in 0..j {
            let l_jk = l_mat[j * r + k];
            sum = sum - l_jk * l_jk * d_diag[k];
        }
        d_diag[j] = sum;
        log_det_half = log_det_half + sum.ln() * T::from_f64(0.5);
        l_mat[j * r + j] = Complex::one();
        for i in (j + 1)..r {
            let mut s_ij = Complex::new(T::zero(), -q_mat[i * r + j] * two_u);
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
        let mut s = Complex::from_real(ell[i]);
        for k in 0..i {
            s = s - l_mat[i * r + k] * y[k];
        }
        y[i] = s;
        quad_ell = quad_ell + (s * s) / d_diag[i];
    }

    let exponent =
        Complex::new(T::zero(), q0 * u) - quad_ell * T::from_f64(0.5 * u * u) - log_det_half;
    if exponent.re.val() < -730.0 {
        Complex::zero()
    } else {
        exponent.exp()
    }
}

/// Exact Fresnel integral $C_K(u) = \int_0^K e^{-i u v^2}\,dv = K \int_0^1 e^{-i z x^2}\,dx$
/// for small/moderate $z = u K^2 \le 4.5$ via 16-point Gauss–Legendre.
fn fresnel_c_small<T: Real>(k: T, u: f64) -> Complex<T> {
    let z = k * k * u;
    let rule = gauss_legendre(16);
    let mut re = T::zero();
    let mut im = T::zero();
    for (&xn, &wn) in rule.nodes().iter().zip(rule.weights().iter()) {
        let x = 0.5 * (xn + 1.0);
        let w = 0.5 * wn;
        let phase = -z * (x * x);
        re += phase.cos() * w;
        im += phase.sin() * w;
    }
    Complex::new(re * k, im * k)
}

/// Exact Fresnel tail integral $T_K(u) = \int_K^\infty e^{-i u v^2}\,dv$ for $z = u K^2 \ge 1$
/// via steepest-descent contour $x(t) = 1 + t e^{-i\pi/4}$ and 16-point Gauss–Laguerre.
fn fresnel_tail_steepest<T: Real>(
    k: T,
    u: f64,
    lag_nodes: &[f64],
    lag_weights: &[f64],
) -> Complex<T> {
    let z = k * k * u;
    let inv_2z = T::from_f64(0.5) / z;
    let mut sum_re = T::zero();
    let mut sum_im = T::zero();
    for (&s, &w) in lag_nodes.iter().zip(lag_weights.iter()) {
        let decay = (-inv_2z * (s * s)).exp();
        let factor = decay * w;
        sum_re += factor * s.cos();
        sum_im -= factor * s.sin();
    }
    let phase = -z - T::from_f64(FRAC_PI_4);
    let pref = Complex::new(phase.cos(), phase.sin()) * (k / (z * SQRT_2));
    pref * Complex::new(sum_re, sum_im)
}

/// Exact VIX future $\mathbb{E}[\sqrt{W}]$ via the real Laplace identity
/// $\mathbb{E}[\sqrt{W}] = \frac{1}{\sqrt{\pi} s_0} \int_0^{\pi/2} \frac{1 - \mathcal{L}_W(s_0^2 \tan^2\phi)}{\sin^2\phi}\,d\phi$.
pub(super) fn exact_vix_future_laplace<T: Real>(
    q0: T,
    ell: &[T],
    q_mat: &[T],
    r: usize,
    vix2_mean: T,
) -> T {
    if r == 0 || vix2_mean.val() <= 0.0 {
        return q0.max_val(T::zero()).sqrt();
    }
    let s0 = 1.0 / vix2_mean.val().max(1e-12).sqrt();
    let rule = gauss_legendre(64);
    let mut integral = T::zero();
    for (&xn, &wn) in rule.nodes().iter().zip(rule.weights().iter()) {
        let phi = 0.5 * FRAC_PI_2 * (xn + 1.0);
        let w_phi = 0.5 * FRAC_PI_2 * wn;
        let sin_p = phi.sin();
        let tan_p = phi.tan();
        let s = T::from_f64(s0 * s0 * tan_p * tan_p);
        let lap = quad_form_laplace_real(q0, ell, q_mat, r, s);
        integral += (T::one() - lap) * (w_phi / (sin_p * sin_p));
    }
    integral / (PI.sqrt() * s0)
}

/// Exact 1D Gaussian VIX put $\mathbb{E}[(K - \sqrt{q_0 + \ell \xi + \lambda \xi^2})_+]$
/// by integrating over the exact closed-form parabolic exercise interval $[\xi_-, \xi_+]$.
pub(super) fn exact_vix_put_1d<T: Real>(q0: T, ell: T, lam: T, strike: T) -> T {
    let k2 = strike * strike;
    if lam.val() <= 1e-18 {
        // Pure linear variance W = q0 + ell * xi (degenerate a == 0 or constant slope).
        if ell.val().abs() <= 1e-18 {
            return (strike - q0.max_val(T::zero()).sqrt()).max_val(T::zero());
        }
        let xi_k = (k2 - q0) / ell;
        let rule = gauss_legendre(32);
        let (a_xi, b_xi) = if ell.val() > 0.0 {
            let lo = (-q0 / ell).max_val(T::from_f64(-10.0));
            (lo, xi_k.min_val(T::from_f64(10.0)))
        } else {
            let hi = (-q0 / ell).min_val(T::from_f64(10.0));
            (xi_k.max_val(T::from_f64(-10.0)), hi)
        };
        if b_xi.val() <= a_xi.val() {
            return T::zero();
        }
        let mid = (a_xi + b_xi) * 0.5;
        let half = (b_xi - a_xi) * 0.5;
        let mut sum = T::zero();
        for (&xn, &wn) in rule.nodes().iter().zip(rule.weights().iter()) {
            let xi = mid + half * xn;
            let w_val = (q0 + ell * xi).max_val(T::zero());
            sum += (strike - w_val.sqrt()) * xi.norm_pdf() * wn;
        }
        return (sum * half).max_val(T::zero());
    }

    // Vertex xi_v = -ell / (2 * lam), minimum value w_min = q0 - ell^2 / (4 * lam) >= c >= 0.
    let xi_v = -ell / (lam * 2.0);
    let w_min = q0 - ell * ell / (lam * 4.0);
    let excess = k2 - w_min;
    if excess.val() <= 0.0 {
        return T::zero();
    }
    let radius = (excess / lam).sqrt();
    let xi_lo = (xi_v - radius).max_val(T::from_f64(-10.0));
    let xi_hi = (xi_v + radius).min_val(T::from_f64(10.0));
    if xi_hi.val() <= xi_lo.val() {
        return T::zero();
    }

    // Split at vertex xi_v so sqrt(W(xi)) is C^infinity on each half even when w_min == 0.
    let rule = gauss_legendre(32);
    let integrate_seg = |a_s: T, b_s: T| -> T {
        if b_s.val() <= a_s.val() {
            return T::zero();
        }
        let mid = (a_s + b_s) * 0.5;
        let half = (b_s - a_s) * 0.5;
        let mut acc = T::zero();
        for (&xn, &wn) in rule.nodes().iter().zip(rule.weights().iter()) {
            let xi = mid + half * xn;
            let d = xi - xi_v;
            let w_val = (w_min + lam * d * d).max_val(T::zero());
            acc += (strike - w_val.sqrt()) * xi.norm_pdf() * wn;
        }
        acc * half
    };

    let split_v = xi_v.max_val(xi_lo).min_val(xi_hi);
    (integrate_seg(xi_lo, split_v) + integrate_seg(split_v, xi_hi)).max_val(T::zero())
}

/// Exact multi-factor VIX call $\mathbb{E}[(\sqrt{W} - K)_+]$ via the split Imhof–Fresnel integral
/// with $O(u^{-2 - r/2})$ tail decay and branch-cut-free $L D L^\top$ characteristic function.
#[allow(clippy::too_many_arguments)]
pub(super) fn exact_vix_call_imhof<T: Real>(
    q0: T,
    ell: &[T],
    q_mat: &[T],
    r: usize,
    strike: T,
    vix_future: T,
    floor_c: T,
    lag_nodes: &[f64],
    lag_weights: &[f64],
) -> T {
    if strike.val() * strike.val() <= floor_c.val() {
        return (vix_future - strike).max_val(T::zero());
    }
    let k_val = strike.val().max(1e-8);
    let u_star = 4.0 / (k_val * k_val);
    let sqrt_u_star = u_star.sqrt();
    let e_neg_i_pi4 = Complex::from_f64(FRAC_PI_4.cos(), -FRAC_PI_4.sin());
    let half_sqrt_pi = 0.5 * PI.sqrt();

    // 1. Compact low-frequency integral on t in [0, sqrt(u_star)] with u = t^2, du = 2*t dt.
    let gl32 = gauss_legendre(32);
    let mut low_int = T::zero();
    for (&xn, &wn) in gl32.nodes().iter().zip(gl32.weights().iter()) {
        let t = 0.5 * sqrt_u_star * (xn + 1.0);
        let wt = 0.5 * sqrt_u_star * wn;
        let u = t * t;
        let psi = quad_form_cf_imhof(q0, ell, q_mat, r, u);
        let c_k = fresnel_c_small(strike, u);
        let term1 = (psi - Complex::one()) * e_neg_i_pi4 * T::from_f64(half_sqrt_pi / t);
        let term2 = psi * c_k;
        // 2 * t * Im[(term1 - term2) / t^2] = 2 * Im[term1 - term2] / t.
        low_int += (term1.im - term2.im) * (2.0 * wt / t);
    }

    // 2. High-frequency tail integral on [u_star, +inf) over geometric panels [a, 2a].
    let mut tail_int = T::zero();
    let mut panel_lo = u_star;
    for panel_idx in 0..22 {
        let panel_hi = panel_lo * 2.0;
        let mid = 0.5 * (panel_lo + panel_hi);
        let half = 0.5 * (panel_hi - panel_lo);
        let mut p_sum = T::zero();
        let mut p_abs = 0.0_f64;
        for (&xn, &wn) in gl32.nodes().iter().zip(gl32.weights().iter()) {
            let u = mid + half * xn;
            let psi = quad_form_cf_imhof(q0, ell, q_mat, r, u);
            let t_k = fresnel_tail_steepest(strike, u, lag_nodes, lag_weights);
            let val = (psi * t_k).im / u;
            p_abs = p_abs.max(val.val().abs());
            p_sum += val * wn;
        }
        let contrib = p_sum * half;
        tail_int += contrib;
        if panel_idx >= 4 && p_abs * (panel_hi - panel_lo) < 1e-13 * (1.0 + k_val) {
            break;
        }
        panel_lo = panel_hi;
    }

    let raw = -strike * 0.5
        + T::from_f64(1.0 / (2.0 * PI * u_star).sqrt())
        + (low_int + tail_int) * FRAC_1_PI;
    let intrinsic = (vix_future - strike).max_val(T::zero());
    raw.max_val(intrinsic)
}
