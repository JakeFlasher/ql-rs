//! Optional Jarrow–Yildirim (`InfJy`) Overlay, Option Forward Observables, Analytical
//! Trade State Gradients (`<T: Real>` and `TapeVar8`), and CVA Differential Labels `(Y, Z, CS)`.

use super::*;
use crate::cam_amc_cube::XccyLegKind;
use crate::cg_xva_checkpoint::date_window_lo;
use crate::cg_xva_extensions::TradePrecompEntry;
use crate::cg_xva_simd_aad::SimdPricingCtx;
use ql_ad::{Real, TapeVar8};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_mc::PhiloxRng;
use ql_models::{CrossAssetModel, InfJyComponent, IrLgm1fParametrization};

// ===========================================================================
// 1. Optional Jarrow–Yildirim (`InfJy`) 2-Factor Inflation Overlay
// ===========================================================================

pub(crate) struct InfJyPathSim<T: Real> {
    pub(crate) t0_per_trade: Vec<T>,
    pub(crate) v_all: Vec<T>,
    pub(crate) cf_all: Vec<T>,
    pub(crate) cf_date_all: Vec<T>,
    pub(crate) v_tr: Vec<T>,
    pub(crate) cf_tr: Vec<T>,
    pub(crate) cf_date_tr: Vec<T>,
    /// Local nominal IR state derivative `dV / dz_0` across `(m, p)`.
    pub(crate) dv_dz0_all: Vec<T>,
    pub(crate) dv_dz0_tr: Vec<T>,
    /// Local real-rate sensitivity `-dV / dz_r = (H_r(T) - H_r(t_k)) * N * sgn * cpi_leg` across `(m, p)`.
    pub(crate) dv_dzr_neg_all: Vec<T>,
    pub(crate) dv_dzr_neg_tr: Vec<T>,
    /// Local log-CPI sensitivity `dV / dy_I = N * sgn * cpi_leg` across `(m, p)`.
    pub(crate) dv_dyi_all: Vec<T>,
    pub(crate) dv_dyi_tr: Vec<T>,
    /// Real-rate LGM function `H_r(t_k)` at each exposure date `k = 0..nt`.
    pub(crate) h_r_exp: Vec<f64>,
}

pub(crate) fn build_inf_jy_component<T: Real>(
    overlay: &DynamicInfJyOverlay<T>,
    dom_ir: &IrLgm1fParametrization<T>,
    dom_curve: &ZeroCurve<T>,
) -> DynResult<(ZeroCurve<T>, InfJyComponent<T>)> {
    let real_curve = ZeroCurve::try_new(
        dom_curve.reference_date(),
        overlay.real_zero_curve.pillar_times.clone(),
        overlay.real_zero_curve.zero_rates.clone(),
    )
    .map_err(|e| {
        DynamicCapitalKvaError::InvalidConfig(format!("invalid InfJy real_zero_curve: {e}"))
    })?;
    let real_ir = IrLgm1fParametrization::from_hull_white_constant(
        T::from_f64(overlay.real_reversion),
        T::from_f64(overlay.real_vol),
    )?;
    let jy = InfJyComponent::constant_cpi_vol(
        dom_ir.clone(),
        real_ir,
        T::from_f64(overlay.base_cpi),
        T::from_f64(overlay.cpi_vol),
        T::from_f64(overlay.rho_nom_real),
        T::from_f64(overlay.rho_nom_cpi),
        T::from_f64(overlay.rho_real_cpi),
    )?;
    Ok((real_curve, jy))
}

/// Unpivoted lower-triangular $3 \times 3$ Cholesky factor `(l00, l10, l20, l11, l21, l22)` of a
/// PSD step covariance matrix `C` for exact conditioning of `(z_r, y_I) | Δz_0`.
#[inline]
fn unpivoted_cholesky_3x3<T: Real>(cov: [[T; 3]; 3]) -> [T; 6] {
    let (c00, c01, c02) = (cov[0][0], cov[0][1], cov[0][2]);
    let (c11, c12, c22) = (cov[1][1], cov[1][2], cov[2][2]);
    let (l00, l10, l20) = if c00.val() > 1e-28 {
        let s = c00.sqrt();
        (s, c01 / s, c02 / s)
    } else {
        (T::zero(), T::zero(), T::zero())
    };
    let s11 = c11 - l10 * l10;
    let s12 = c12 - l10 * l20;
    let s22 = c22 - l20 * l20;
    let (l11, l21, l22) = if s11.val() > 1e-28 {
        let s = s11.sqrt();
        let l21 = s12 / s;
        let r22 = s22 - l21 * l21;
        let l22 = if r22.val() > 1e-28 {
            r22.sqrt()
        } else {
            T::zero()
        };
        (s, l21, l22)
    } else {
        let l22 = if s22.val() > 1e-28 {
            s22.sqrt()
        } else {
            T::zero()
        };
        (T::zero(), T::zero(), l22)
    };
    [l00, l10, l20, l11, l21, l22]
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_inf_jy_overlay<T: Real>(
    overlay: &DynamicInfJyOverlay<T>,
    cam: &CrossAssetModel<T>,
    dom_curve: &ZeroCurve<T>,
    sim_times: &[f64],
    exp_to_sim: &[usize],
    exp_times: &[f64],
    cam_states: &[T],
    cam_nums: &[T],
    np: usize,
    seed: u64,
    need_cfd: bool,
) -> DynResult<InfJyPathSim<T>> {
    let (real_curve, jy) = build_inf_jy_component(overlay, &cam.ir[0], dom_curve)?;

    let n_sim = sim_times.len();
    let nt = exp_times.len();
    let dim = cam.state_dim();
    let z0_idx = cam.ir_state_idx(0);
    let n_tr = overlay.trades.len();

    let mut steps = Vec::with_capacity(n_sim.saturating_sub(1));
    let mut step_chol = Vec::with_capacity(n_sim.saturating_sub(1));
    for s in 0..n_sim.saturating_sub(1) {
        let stp = jy.step_kernel(dom_curve, &real_curve, sim_times[s], sim_times[s + 1])?;
        step_chol.push(unpivoted_cholesky_3x3(stp.covariance));
        steps.push(stp);
    }

    // Evolve (z_r, y_I) conditional on the already-simulated domestic nominal z_0 path via the
    // unpivoted lower-triangular 3x3 Cholesky of stp.covariance (preserving exact Q^{N_0} law).
    let rng = PhiloxRng::new(seed ^ 0x4A59_494E_464C_u64);
    let mut zr_sim = vec![T::zero(); n_sim * np];
    let mut yi_sim = vec![T::zero(); n_sim * np];

    for pair in 0..np.div_ceil(2) {
        let p_plus = 2 * pair;
        let p_minus = p_plus + 1;
        let has_minus = p_minus < np;
        for (s, (stp, &[l00, l10, l20, l11, l21, l22])) in steps.iter().zip(&step_chol).enumerate()
        {
            let draw = rng.normal4(pair as u64, (s as u32).wrapping_add(0x1000));
            for &(p, sgn) in &[(p_plus, 1.0), (p_minus, -1.0)] {
                if p == p_minus && !has_minus {
                    continue;
                }
                let z0_prev = cam_states[(s * np + p) * dim + z0_idx];
                let z0_next = cam_states[((s + 1) * np + p) * dim + z0_idx];
                let xi0 = if l00.val() > 1e-14 {
                    (z0_next - z0_prev) / l00
                } else {
                    T::zero()
                };
                let xi_r = T::from_f64(sgn * draw[0]);
                let xi_i = T::from_f64(sgn * draw[1]);
                let mean = stp.mean_given([z0_prev, zr_sim[s * np + p], yi_sim[s * np + p]]);
                zr_sim[(s + 1) * np + p] = mean[1] + l10 * xi0 + l11 * xi_r;
                yi_sim[(s + 1) * np + p] = mean[2] + l20 * xi0 + l21 * xi_r + l22 * xi_i;
            }
        }
    }

    let mut t0_per_trade = Vec::with_capacity(n_tr);
    for tr in &overlay.trades {
        t0_per_trade.push(jy.zciis_npv(
            dom_curve,
            &real_curve,
            0.0,
            tr.maturity,
            tr.fixed_rate,
            tr.notional,
            tr.receive_inflation,
            [T::zero(); 3],
        )?);
    }

    let mut v_all = vec![T::zero(); nt * np];
    let mut cf_all = vec![T::zero(); nt * np];
    let mut cf_date_all = vec![T::zero(); if need_cfd { nt * np } else { 0 }];
    let mut v_tr = vec![T::zero(); n_tr * nt * np];
    let mut cf_tr = vec![T::zero(); n_tr * nt * np];
    let mut cf_date_tr = vec![T::zero(); if need_cfd { n_tr * nt * np } else { 0 }];
    let mut dv_dz0_all = vec![T::zero(); nt * np];
    let mut dv_dz0_tr = vec![T::zero(); n_tr * nt * np];
    let mut dv_dzr_neg_all = vec![T::zero(); nt * np];
    let mut dv_dzr_neg_tr = vec![T::zero(); n_tr * nt * np];
    let mut dv_dyi_all = vec![T::zero(); nt * np];
    let mut dv_dyi_tr = vec![T::zero(); n_tr * nt * np];
    let h_r_exp: Vec<f64> = exp_times.iter().map(|&t| jy.real_ir().h(t).val()).collect();

    let mut prev_t = 0.0;
    for (m, (&t_m, &sk)) in exp_times.iter().zip(exp_to_sim).enumerate() {
        let dt = t_m - prev_t;
        let t_dlo = need_cfd.then(|| date_window_lo(t_m, prev_t)).flatten();
        for p in 0..np {
            let idx = m * np + p;
            let z0 = cam_states[(sk * np + p) * dim + z0_idx];
            let zr = zr_sim[sk * np + p];
            let yi = yi_sim[sk * np + p];
            let n0_m = cam_nums[sk * np + p];

            for (ji, tr) in overlay.trades.iter().enumerate() {
                let sgn = if tr.receive_inflation {
                    T::one()
                } else {
                    -T::one()
                };
                let (vt, dz0, dzr_neg, dyi) = if t_m < tr.maturity - time_tol(tr.maturity) {
                    let pn = cam.ir[0].discount_bond(dom_curve, t_m, tr.maturity, z0);
                    let pr = jy
                        .real_ir()
                        .discount_bond(&real_curve, t_m, tr.maturity, zr);
                    let k_g = (T::one() + tr.fixed_rate).powf(tr.maturity);
                    let cpi_leg = yi.exp() * pr;
                    let fix_leg = pn * k_g;
                    let val = tr.notional * sgn * (cpi_leg - fix_leg);
                    let dh0 = cam.ir[0].h(tr.maturity) - cam.ir[0].h(t_m);
                    let dhr = jy.real_ir().h(tr.maturity) - jy.real_ir().h(t_m);
                    // d(fix_leg)/dz0 = -dh0 * fix_leg => d(-fix_leg)/dz0 = +dh0 * fix_leg
                    let g_z0 = tr.notional * sgn * dh0 * fix_leg;
                    let g_yi = tr.notional * sgn * cpi_leg;
                    let g_zr_neg = dhr * g_yi;
                    (val, g_z0, g_zr_neg, g_yi)
                } else {
                    (T::zero(), T::zero(), T::zero(), T::zero())
                };
                let eval_cf = |lo: f64| -> T {
                    if !time_in_interval(tr.maturity, lo, t_m) {
                        return T::zero();
                    }
                    let Some(pk) = nearest_time_index(sim_times, tr.maturity) else {
                        return T::zero();
                    };
                    let y_mat = yi_sim[pk * np + p];
                    let k_g = (T::one() + tr.fixed_rate).powf(tr.maturity);
                    let cf_raw = tr.notional * sgn * (y_mat.exp() - k_g);
                    if tr.maturity < t_m - time_tol(t_m) {
                        cf_raw * (n0_m / cam_nums[pk * np + p])
                    } else {
                        cf_raw
                    }
                };
                let cft = if dt > 0.0 { eval_cf(prev_t) } else { T::zero() };
                let cfd = t_dlo.map_or_else(T::zero, eval_cf);
                let ti_idx = (ji * nt + m) * np + p;
                v_tr[ti_idx] = vt;
                cf_tr[ti_idx] = cft;
                dv_dz0_tr[ti_idx] = dz0;
                dv_dzr_neg_tr[ti_idx] = dzr_neg;
                dv_dyi_tr[ti_idx] = dyi;
                v_all[idx] += vt;
                cf_all[idx] += cft;
                dv_dz0_all[idx] += dz0;
                dv_dzr_neg_all[idx] += dzr_neg;
                dv_dyi_all[idx] += dyi;
                if need_cfd {
                    cf_date_tr[ti_idx] = cfd;
                    cf_date_all[idx] += cfd;
                }
            }
        }
        prev_t = t_m;
    }

    Ok(InfJyPathSim {
        t0_per_trade,
        v_all,
        cf_all,
        cf_date_all,
        v_tr,
        cf_tr,
        cf_date_tr,
        dv_dz0_all,
        dv_dz0_tr,
        dv_dzr_neg_all,
        dv_dzr_neg_tr,
        dv_dyi_all,
        dv_dyi_tr,
        h_r_exp,
    })
}

// ===========================================================================
// 2. Option Forward Rate/FX & Analytical Trade State Gradients (`<T: Real>`)
// ===========================================================================

/// Past-reset state derivative entry `(trade_idx, reset_time, state_idx, dV/dX_reset)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TradeResetDeriv<T: Real> {
    pub(crate) trade_idx: usize,
    pub(crate) reset_time: f64,
    pub(crate) state_idx: usize,
    pub(crate) deriv: T,
    /// `Some((berm_idx, ex_idx))` for post-exercise physical Bermudan swap resets;
    /// `None` for deterministic non-Bermudan resets.
    pub(crate) berm_ex: Option<(usize, usize)>,
}

/// Returns the active past floating reset time of a vanilla swap at `t_m`, if any.
pub(crate) fn vanilla_swap_active_reset_time(
    s: &crate::cam_amc_cube::CamVanillaSwap<f64>,
    t_m: f64,
) -> Option<f64> {
    let &t_last = s.payment_times.last()?;
    if t_m >= t_last - time_tol(t_last) {
        return None;
    }
    let first_idx = s
        .payment_times
        .iter()
        .position(|&tp| tp > t_m + time_tol(tp))?;
    let s_first = if first_idx == 0 {
        s.start_time
    } else {
        s.payment_times[first_idx - 1]
    };
    (s_first < t_m - time_tol(t_m)).then_some(s_first)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_option_fwds_at<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    trades: &[CgXvaTradeSpec],
    layout: &DynSaccrLayout<T>,
    berm_policies: &[FittedBermudanPolicy],
    t_m: f64,
    sim_k: usize,
    p: usize,
    state: &[T],
) -> Vec<T> {
    let mut out = vec![T::zero(); layout.n_opt_obs];
    for tm in &layout.trades {
        match tm.option {
            DynSaccrOptionMeta::FxOption {
                opt_idx, expiry, ..
            } => {
                if t_m < expiry - time_tol(expiry)
                    && let CgXvaTradeSpec::FxOption(o) = &trades[tm.trade_idx]
                {
                    let z0 = state[cam.ir_state_idx(0)];
                    let zf = state[cam.ir_state_idx(o.foreign_ccy_idx)];
                    let s_fx = state[cam.fx_state_idx(o.foreign_ccy_idx - 1)].exp();
                    let p0 = cam.ir[0].discount_bond(&curves[0], t_m, expiry, z0);
                    let pf = cam.ir[o.foreign_ccy_idx].discount_bond(
                        &curves[o.foreign_ccy_idx],
                        t_m,
                        expiry,
                        zf,
                    );
                    out[opt_idx] = s_fx * pf / p0;
                }
            }
            DynSaccrOptionMeta::BermudanSwaption {
                opt_idx, berm_idx, ..
            } => {
                if let CgXvaTradeSpec::BermudanSwaption(b) = &trades[tm.trade_idx] {
                    let exercised = berm_policies.get(berm_idx).is_some_and(|pol| {
                        pol.tau_star[p].is_some_and(|j| pol.ex_sim_indices[j] <= sim_k)
                    });
                    if exercised {
                        out[opt_idx] = T::from_f64(b.fixed_rate);
                        continue;
                    }
                    let next_idx = b
                        .exercise_times
                        .iter()
                        .position(|&te| te > t_m + time_tol(te));
                    let Some(ej) = next_idx else {
                        out[opt_idx] = T::from_f64(b.fixed_rate);
                        continue;
                    };
                    let start = b
                        .swap_start_times
                        .as_ref()
                        .and_then(|v| v.get(ej).copied())
                        .unwrap_or(b.exercise_times[ej]);
                    let end = b.payment_times.last().copied().unwrap_or(start);
                    let zc = state[cam.ir_state_idx(b.ccy_idx)];
                    let ir = &cam.ir[b.ccy_idx];
                    let crv = &curves[b.ccy_idx];
                    let ps = ir.discount_bond(crv, t_m, start, zc);
                    let pe = ir.discount_bond(crv, t_m, end, zc);
                    let mut ann = T::zero();
                    for (&tp, &tau) in b.payment_times.iter().zip(&b.accruals) {
                        if tp > start + time_tol(tp) {
                            ann += ir.discount_bond(crv, t_m, tp, zc) * T::from_f64(tau);
                        }
                    }
                    out[opt_idx] = if ann.val() > 1e-12 {
                        (ps - pe) / ann
                    } else {
                        T::from_f64(b.fixed_rate)
                    };
                }
            }
            DynSaccrOptionMeta::None => {}
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn floating_leg_pv_and_grad<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    ccy_idx: usize,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    spread: f64,
    t_m: f64,
    z_now: T,
    mut z_at_reset: impl FnMut(f64) -> Option<T>,
) -> (T, T, Option<(f64, T)>) {
    let Some(first_idx) = payment_times.iter().position(|&tp| tp > t_m + time_tol(tp)) else {
        return (T::zero(), T::zero(), None);
    };
    let s_first = if first_idx == 0 {
        start_time
    } else {
        payment_times[first_idx - 1]
    };
    let t_first = payment_times[first_idx];
    let Some(&t_last) = payment_times.last() else {
        return (T::zero(), T::zero(), None);
    };
    let ir = &cam.ir[ccy_idx];
    let curve = &curves[ccy_idx];
    let h_tm = ir.h(t_m);

    let p_last = ir.discount_bond(curve, t_m, t_last, z_now);
    let dp_last = -(ir.h(t_last) - h_tm) * p_last;

    let (head, d_head_curr, reset_opt) = if s_first >= t_m - time_tol(t_m) {
        let ts = s_first.max(t_m);
        let h = ir.discount_bond(curve, t_m, ts, z_now);
        (h, -(ir.h(ts) - h_tm) * h, None)
    } else {
        let z_r = z_at_reset(s_first).unwrap_or(z_now);
        let p_r = ir.discount_bond(curve, s_first, t_first, z_r);
        let h = ir.discount_bond(curve, t_m, t_first, z_now) / p_r;
        let dh_curr = -(ir.h(t_first) - h_tm) * h;
        let dh_reset = (ir.h(t_first) - ir.h(s_first)) * h;
        (h, dh_curr, Some((s_first, dh_reset)))
    };

    let mut pv = head - p_last;
    let mut dpv = d_head_curr - dp_last;
    if spread != 0.0 {
        for j in first_idx..payment_times.len() {
            let tp = payment_times[j];
            let pj = ir.discount_bond(curve, t_m, tp, z_now);
            let coeff = T::from_f64(spread * accruals[j]);
            pv += coeff * pj;
            dpv -= coeff * (ir.h(tp) - h_tm) * pj;
        }
    }
    (pv, dpv, reset_opt)
}

#[allow(clippy::too_many_arguments)]
fn fixed_leg_pv_and_grad<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    ccy_idx: usize,
    payment_times: &[f64],
    accruals: &[f64],
    fixed_rate: f64,
    t_m: f64,
    z_now: T,
) -> (T, T) {
    let ir = &cam.ir[ccy_idx];
    let curve = &curves[ccy_idx];
    let h_tm = ir.h(t_m);
    let (mut pv, mut dpv) = (T::zero(), T::zero());
    for (&tp, &tau) in payment_times.iter().zip(accruals) {
        if tp > t_m + time_tol(tp) {
            let pj = ir.discount_bond(curve, t_m, tp, z_now);
            let w = T::from_f64(fixed_rate * tau);
            pv += w * pj;
            dpv -= w * (ir.h(tp) - h_tm) * pj;
        }
    }
    (pv, dpv)
}

#[allow(clippy::too_many_arguments)]
fn xccy_leg_pv_and_grad<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    ccy_idx: usize,
    notional: f64,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    leg: XccyLegKind<f64>,
    ex_init: bool,
    ex_final: bool,
    t_m: f64,
    z_now: T,
    z_at_reset: impl FnMut(f64) -> Option<T>,
) -> (T, T, Option<(f64, T)>) {
    let Some(&t_last) = payment_times.last() else {
        return (T::zero(), T::zero(), None);
    };
    if t_m >= t_last - time_tol(t_last) {
        return (T::zero(), T::zero(), None);
    }
    let ir = &cam.ir[ccy_idx];
    let curve = &curves[ccy_idx];
    let h_tm = ir.h(t_m);
    let (mut pv, mut dpv, mut rst) = match leg {
        XccyLegKind::Fixed { rate } => {
            let (p, dp) = fixed_leg_pv_and_grad(
                cam,
                curves,
                ccy_idx,
                payment_times,
                accruals,
                rate,
                t_m,
                z_now,
            );
            (p, dp, None)
        }
        XccyLegKind::Floating { spread } => floating_leg_pv_and_grad(
            cam,
            curves,
            ccy_idx,
            start_time,
            payment_times,
            accruals,
            spread,
            t_m,
            z_now,
            z_at_reset,
        ),
    };
    if ex_final {
        let pl = ir.discount_bond(curve, t_m, t_last, z_now);
        pv += pl;
        dpv -= (ir.h(t_last) - h_tm) * pl;
    }
    if ex_init && t_m < start_time - time_tol(start_time) {
        let ps = ir.discount_bond(curve, t_m, start_time, z_now);
        pv -= ps;
        dpv += (ir.h(start_time) - h_tm) * ps;
    }
    let nt_f = T::from_f64(notional);
    if let Some((_, ref mut dr)) = rst {
        *dr *= nt_f;
    }
    (pv * nt_f, dpv * nt_f, rst)
}

#[allow(clippy::too_many_arguments)]
fn eval_vanilla_swap_state_grad<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    s: &crate::cam_amc_cube::CamVanillaSwap<f64>,
    t_m: f64,
    state: &[T],
    mut state_at_time: impl FnMut(usize, f64) -> Option<T>,
    trade_idx: usize,
    berm_ex: Option<(usize, usize)>,
    grad_out: &mut [T],
    resets_out: &mut Vec<TradeResetDeriv<T>>,
) {
    let Some(&t_last) = s.payment_times.last() else {
        return;
    };
    if t_m >= t_last - time_tol(t_last) {
        return;
    }
    let zi = cam.ir_state_idx(s.ccy_idx);
    let z_c = state[zi];
    let (fl_pv, fl_dz, fl_rst) = floating_leg_pv_and_grad(
        cam,
        curves,
        s.ccy_idx,
        s.start_time,
        &s.payment_times,
        &s.accruals,
        0.0,
        t_m,
        z_c,
        |ts| state_at_time(zi, ts),
    );
    let (fx_pv, fx_dz) = fixed_leg_pv_and_grad(
        cam,
        curves,
        s.ccy_idx,
        &s.payment_times,
        &s.accruals,
        s.fixed_rate,
        t_m,
        z_c,
    );
    let sgn = T::from_f64(if s.is_payer { s.notional } else { -s.notional });
    let s_fx = if s.ccy_idx == 0 {
        T::one()
    } else {
        state[cam.fx_state_idx(s.ccy_idx - 1)].exp()
    };
    let ccy_pv = sgn * (fl_pv - fx_pv);
    let ccy_dz = sgn * (fl_dz - fx_dz);
    grad_out[zi] += ccy_dz * s_fx;
    if s.ccy_idx > 0 {
        grad_out[cam.fx_state_idx(s.ccy_idx - 1)] += ccy_pv * s_fx;
    }
    if let Some((rt, dr)) = fl_rst {
        resets_out.push(TradeResetDeriv {
            trade_idx,
            reset_time: rt,
            state_idx: zi,
            deriv: sgn * dr * s_fx,
            berm_ex,
        });
    }
}

/// Exact analytical state gradient $\nabla_{X_k} V_i(t_k, X_k)$ (plus any in-progress reset
/// state derivatives) for every trade in [`CgXvaTradeSpec`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_trade_state_grad_ext<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    trade: &CgXvaTradeSpec,
    precomp: &TradePrecompEntry<T>,
    eval_idx: usize,
    t_m: f64,
    state: &[T],
    mut state_at_time: impl FnMut(usize, f64) -> Option<T>,
    trade_idx: usize,
    grad_out: &mut [T],
    resets_out: &mut Vec<TradeResetDeriv<T>>,
) {
    match (trade, precomp) {
        (CgXvaTradeSpec::VanillaSwap(s), _) => {
            eval_vanilla_swap_state_grad(
                cam,
                curves,
                s,
                t_m,
                state,
                state_at_time,
                trade_idx,
                None,
                grad_out,
                resets_out,
            );
        }
        (CgXvaTradeSpec::FxForward(f), _) => {
            if t_m >= f.maturity - time_tol(f.maturity) {
                return;
            }
            let z0_i = cam.ir_state_idx(0);
            let zf_i = cam.ir_state_idx(f.foreign_ccy_idx);
            let fx_i = cam.fx_state_idx(f.foreign_ccy_idx - 1);
            let s_fx = state[fx_i].exp();
            let p0 = cam.ir[0].discount_bond(&curves[0], t_m, f.maturity, state[z0_i]);
            let pf = cam.ir[f.foreign_ccy_idx].discount_bond(
                &curves[f.foreign_ccy_idx],
                t_m,
                f.maturity,
                state[zf_i],
            );
            let sgn = T::from_f64(if f.receive_foreign { 1.0 } else { -1.0 });
            let f_leg = T::from_f64(f.foreign_notional) * s_fx * pf;
            let d_leg = T::from_f64(f.domestic_notional) * p0;
            grad_out[fx_i] += sgn * f_leg;
            grad_out[zf_i] -= sgn
                * (cam.ir[f.foreign_ccy_idx].h(f.maturity) - cam.ir[f.foreign_ccy_idx].h(t_m))
                * f_leg;
            grad_out[z0_i] += sgn * (cam.ir[0].h(f.maturity) - cam.ir[0].h(t_m)) * d_leg;
        }
        (CgXvaTradeSpec::ConstNotionalXccy(x), _) => {
            let z0_i = cam.ir_state_idx(0);
            let zf_i = cam.ir_state_idx(x.foreign_ccy_idx);
            let fx_i = cam.fx_state_idx(x.foreign_ccy_idx - 1);
            let s_fx = state[fx_i].exp();
            let (_, dom_dz, dom_rst) = xccy_leg_pv_and_grad(
                cam,
                curves,
                0,
                x.domestic_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.domestic_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                state[z0_i],
                |ts| state_at_time(z0_i, ts),
            );
            let (for_pv, for_dz, for_rst) = xccy_leg_pv_and_grad(
                cam,
                curves,
                x.foreign_ccy_idx,
                x.foreign_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.foreign_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                state[zf_i],
                |ts| state_at_time(zf_i, ts),
            );
            let sgn = T::from_f64(if x.receive_foreign_leg { 1.0 } else { -1.0 });
            grad_out[fx_i] += sgn * s_fx * for_pv;
            grad_out[zf_i] += sgn * s_fx * for_dz;
            grad_out[z0_i] -= sgn * dom_dz;
            if let Some((rt, dr)) = dom_rst {
                resets_out.push(TradeResetDeriv {
                    trade_idx,
                    reset_time: rt,
                    state_idx: z0_i,
                    deriv: -sgn * dr,
                    berm_ex: None,
                });
            }
            if let Some((rt, dr)) = for_rst {
                resets_out.push(TradeResetDeriv {
                    trade_idx,
                    reset_time: rt,
                    state_idx: zf_i,
                    deriv: sgn * s_fx * dr,
                    berm_ex: None,
                });
            }
        }
        (CgXvaTradeSpec::FxOption(opt), TradePrecompEntry::FxOption { std_per_eval }) => {
            if t_m >= opt.expiry - time_tol(opt.expiry) {
                return;
            }
            let Some(std) = std_per_eval[eval_idx] else {
                return;
            };
            let z0_i = cam.ir_state_idx(0);
            let zf_i = cam.ir_state_idx(opt.foreign_ccy_idx);
            let fx_i = cam.fx_state_idx(opt.foreign_ccy_idx - 1);
            let s_fx = state[fx_i].exp();
            let p0 = cam.ir[0].discount_bond(&curves[0], t_m, opt.expiry, state[z0_i]);
            let pf = cam.ir[opt.foreign_ccy_idx].discount_bond(
                &curves[opt.foreign_ccy_idx],
                t_m,
                opt.expiry,
                state[zf_i],
            );
            let fwd = s_fx * pf / p0;
            let k = T::from_f64(opt.strike);
            let phi = T::from_f64(if opt.is_call { 1.0 } else { -1.0 });
            let sgn = T::from_f64(if opt.is_long {
                opt.foreign_notional
            } else {
                -opt.foreign_notional
            });
            let (n1, n2) = if std.val() <= 1e-12 {
                let itm = if (fwd.val() > opt.strike) == opt.is_call {
                    T::one()
                } else {
                    T::zero()
                };
                (itm, itm)
            } else {
                let d1 = ((fwd / k).ln() + T::from_f64(0.5) * std * std) / std;
                let d2 = d1 - std;
                ((phi * d1).norm_cdf(), (phi * d2).norm_cdf())
            };
            // Exact Black-76 envelope derivatives: V = sgn * phi * (S_fx * P_f * N1 - K * P_0 * N2)
            let d_fx = sgn * phi * s_fx * pf * n1;
            grad_out[fx_i] += d_fx;
            grad_out[zf_i] -= (cam.ir[opt.foreign_ccy_idx].h(opt.expiry)
                - cam.ir[opt.foreign_ccy_idx].h(t_m))
                * d_fx;
            grad_out[z0_i] +=
                sgn * phi * k * (cam.ir[0].h(opt.expiry) - cam.ir[0].h(t_m)) * p0 * n2;
        }
        (CgXvaTradeSpec::MtmResetXccy(x), TradePrecompEntry::MtmResetXccy { conv_per_eval }) => {
            let Some(&t_last) = x.payment_times.last() else {
                return;
            };
            if t_m >= t_last - time_tol(t_last) {
                return;
            }
            let f_ccy = x.foreign_ccy_idx;
            let z0_i = cam.ir_state_idx(0);
            let zf_i = cam.ir_state_idx(f_ccy);
            let fx_i = cam.fx_state_idx(f_ccy - 1);
            let s_fx = state[fx_i].exp();
            let sgn = T::from_f64(if x.receive_foreign_leg { 1.0 } else { -1.0 });
            let (for_pv, for_dz, for_rst) = xccy_leg_pv_and_grad(
                cam,
                curves,
                f_ccy,
                x.foreign_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.foreign_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                state[zf_i],
                |ts| state_at_time(zf_i, ts),
            );
            grad_out[fx_i] += sgn * s_fx * for_pv;
            grad_out[zf_i] += sgn * s_fx * for_dz;
            if let Some((rt, dr)) = for_rst {
                resets_out.push(TradeResetDeriv {
                    trade_idx,
                    reset_time: rt,
                    state_idx: zf_i,
                    deriv: sgn * s_fx * dr,
                    berm_ex: None,
                });
            }
            // Domestic FX-resetting leg gradient.
            let ir0 = &cam.ir[0];
            let irf = &cam.ir[f_ccy];
            let c0 = &curves[0];
            let cf = &curves[f_ccy];
            let h0_tm = ir0.h(t_m);
            let hf_tm = irf.h(t_m);
            let nf = T::from_f64(x.foreign_notional);
            let conv = &conv_per_eval[eval_idx];
            if x.exchange_initial_notional && t_m < x.start_time - time_tol(x.start_time) {
                let pf_s = irf.discount_bond(cf, t_m, x.start_time, state[zf_i]);
                let term = nf * s_fx * pf_s;
                grad_out[fx_i] += sgn * term;
                grad_out[zf_i] -= sgn * (irf.h(x.start_time) - hf_tm) * term;
            }
            let Some(first_idx) = x
                .payment_times
                .iter()
                .position(|&tp| tp > t_m + time_tol(tp))
            else {
                return;
            };
            let n_per = x.payment_times.len();
            for j in first_idx..n_per {
                let s_j = if j == 0 {
                    x.start_time
                } else {
                    x.payment_times[j - 1]
                };
                let t_j = x.payment_times[j];
                let tau_j = T::from_f64(x.accruals[j]);
                if s_j <= t_m + time_tol(t_m) {
                    let z0_s = state_at_time(z0_i, s_j).unwrap_or(state[z0_i]);
                    let fx_s = state_at_time(fx_i, s_j).map_or(s_fx, |xv| xv.exp());
                    let p0_tj = ir0.discount_bond(c0, t_m, t_j, state[z0_i]);
                    let (mult, dr_z0s) = match x.domestic_leg {
                        XccyLegKind::Fixed { rate } => {
                            let pr = if x.exchange_final_notional {
                                T::one()
                            } else {
                                T::zero()
                            };
                            (T::from_f64(rate) * tau_j + pr, T::zero())
                        }
                        XccyLegKind::Floating { spread } => {
                            let p0_st = ir0.discount_bond(c0, s_j, t_j, z0_s);
                            let inv_p = T::one() / p0_st;
                            let ex = if x.exchange_final_notional {
                                T::zero()
                            } else {
                                -T::one()
                            };
                            (
                                inv_p + T::from_f64(spread) * tau_j + ex,
                                (ir0.h(t_j) - ir0.h(s_j)) * inv_p,
                            )
                        }
                    };
                    let term = nf * fx_s * mult * p0_tj;
                    grad_out[z0_i] += sgn * (ir0.h(t_j) - h0_tm) * term;
                    resets_out.push(TradeResetDeriv {
                        trade_idx,
                        reset_time: s_j,
                        state_idx: fx_i,
                        deriv: -sgn * term,
                        berm_ex: None,
                    });
                    if dr_z0s.val() != 0.0 || dr_z0s.has_nonzero_derivative_lanes() {
                        resets_out.push(TradeResetDeriv {
                            trade_idx,
                            reset_time: s_j,
                            state_idx: z0_i,
                            deriv: -sgn * nf * fx_s * dr_z0s * p0_tj,
                            berm_ex: None,
                        });
                    }
                } else {
                    let pf_sj = irf.discount_bond(cf, t_m, s_j, state[zf_i]);
                    let p0_sj = ir0.discount_bond(c0, t_m, s_j, state[z0_i]);
                    let p0_tj = ir0.discount_bond(c0, t_m, t_j, state[z0_i]);
                    let a_j = s_fx * pf_sj * (p0_tj / p0_sj) * conv[j];
                    let add_a = |c_a: T, g: &mut [T]| {
                        let t_a = nf * c_a * a_j;
                        g[fx_i] -= sgn * t_a;
                        g[zf_i] += sgn * (irf.h(s_j) - hf_tm) * t_a;
                        g[z0_i] += sgn * (ir0.h(t_j) - ir0.h(s_j)) * t_a;
                    };
                    match x.domestic_leg {
                        XccyLegKind::Fixed { rate } => {
                            let mult = if x.exchange_final_notional {
                                1.0 + rate * x.accruals[j]
                            } else {
                                rate * x.accruals[j]
                            };
                            add_a(T::from_f64(mult), grad_out);
                        }
                        XccyLegKind::Floating { spread } => {
                            let f_t = nf * s_fx * pf_sj;
                            grad_out[fx_i] -= sgn * f_t;
                            grad_out[zf_i] += sgn * (irf.h(s_j) - hf_tm) * f_t;
                            let am = if x.exchange_final_notional {
                                spread * x.accruals[j]
                            } else {
                                spread * x.accruals[j] - 1.0
                            };
                            if am != 0.0 {
                                add_a(T::from_f64(am), grad_out);
                            }
                        }
                    }
                }
                if x.exchange_final_notional && j + 1 < n_per {
                    let pf_tj = irf.discount_bond(cf, t_m, t_j, state[zf_i]);
                    let term = nf * s_fx * pf_tj;
                    grad_out[fx_i] += sgn * term;
                    grad_out[zf_i] -= sgn * (irf.h(t_j) - hf_tm) * term;
                }
            }
        }
        (
            CgXvaTradeSpec::Zciis(z),
            TradePrecompEntry::Zciis {
                g0,
                delta_v_per_eval,
                ..
            },
        ) => {
            if t_m >= z.maturity - time_tol(z.maturity) {
                return;
            }
            let inf_comp = &cam.inf[z.inf_idx];
            let ccy = inf_comp.currency_idx();
            let (zi, yi) = cam.inf_state_indices(z.inf_idx);
            let zc_i = cam.ir_state_idx(ccy);
            let nom = cam.ir[ccy].discount_bond(&curves[ccy], t_m, z.maturity, state[zc_i]);
            let h_it = inf_comp.h(z.maturity);
            let cpi_b =
                *g0 * (h_it * state[zi] - state[yi] + delta_v_per_eval[eval_idx]).exp() * nom;
            let ff = T::from_f64(((1.0 + z.fixed_rate).ln() * z.fixed_term_years).exp());
            let fix_b = ff * nom;
            let sgn = T::from_f64(if z.receive_inflation {
                z.notional
            } else {
                -z.notional
            });
            let s_fx = if ccy == 0 {
                T::one()
            } else {
                state[cam.fx_state_idx(ccy - 1)].exp()
            };
            let v_ccy = sgn * (cpi_b - fix_b);
            grad_out[zc_i] -= (cam.ir[ccy].h(z.maturity) - cam.ir[ccy].h(t_m)) * v_ccy * s_fx;
            grad_out[zi] += sgn * h_it * cpi_b * s_fx;
            grad_out[yi] -= sgn * cpi_b * s_fx;
            if ccy > 0 {
                grad_out[cam.fx_state_idx(ccy - 1)] += v_ccy * s_fx;
            }
        }
        (
            CgXvaTradeSpec::Cds(c),
            TradePrecompEntry::Cds {
                s0_start,
                s0_pay,
                dv_s_per_eval,
                dv_s_at_start,
                dv_t_mid_per_eval,
                dv_t_pay_per_eval,
                ..
            },
        ) => {
            let Some(&t_last) = c.payment_times.last() else {
                return;
            };
            if t_m >= t_last - time_tol(t_last) {
                return;
            }
            let ccy = c.ccy_idx;
            let cr_comp = &cam.cr[c.cr_idx];
            let (zcr_i, ycr_i) = cam.cr_state_indices(c.cr_idx);
            let zc_i = cam.ir_state_idx(ccy);
            let z_cr = state[zcr_i];
            let y_cr = state[ycr_i];
            let z_c = state[zc_i];
            let ir_c = &cam.ir[ccy];
            let crv_c = &curves[ccy];
            let h_tm = ir_c.h(t_m);
            let lgd = 1.0 - c.recovery_rate;
            let sgn = T::from_f64(if c.buy_protection {
                c.notional
            } else {
                -c.notional
            });
            let s_fx = if ccy == 0 {
                T::one()
            } else {
                state[cam.fx_state_idx(ccy - 1)].exp()
            };
            let mut v_ccy = T::zero();
            let mut dz_c = T::zero();
            let mut dz_cr = T::zero();
            let mut dy_cr = T::zero();
            for (j, (&t_j, &tau_j)) in c.payment_times.iter().zip(&c.accruals).enumerate() {
                if t_m >= t_j - time_tol(t_j) {
                    continue;
                }
                let s_j = if j == 0 {
                    c.start_time
                } else {
                    c.payment_times[j - 1]
                };
                let m_j = 0.5 * (s_j + t_j);
                let h_tj = cr_comp.h(t_j);
                let q_pay =
                    s0_pay[j] * (-h_tj * z_cr + y_cr + dv_t_pay_per_eval[eval_idx][j]).exp();
                let p_pay = ir_c.discount_bond(crv_c, t_m, t_j, z_c);
                let coup = T::from_f64(c.spread * tau_j) * q_pay * p_pay;
                v_ccy -= coup;
                dz_c += (ir_c.h(t_j) - h_tm) * coup;
                dz_cr += h_tj * coup;
                dy_cr -= coup;

                if t_m < m_j - time_tol(m_j) {
                    let h_sj = cr_comp.h(s_j);
                    let p_mid = ir_c.discount_bond(crv_c, t_m, m_j, z_c);
                    let net_c = T::from_f64(lgd - 0.5 * c.spread * tau_j);
                    let q_end =
                        s0_pay[j] * (-h_tj * z_cr + y_cr + dv_t_mid_per_eval[eval_idx][j]).exp();
                    let t_end = net_c * q_end * p_mid;
                    let q_start = if s_j <= t_m + time_tol(t_m) {
                        let zs = state_at_time(zcr_i, s_j).unwrap_or(z_cr);
                        let ys = state_at_time(ycr_i, s_j).unwrap_or(y_cr);
                        let qs = s0_start[j] * (-h_sj * zs + ys + dv_s_at_start[j]).exp();
                        let t_s = net_c * qs * p_mid;
                        resets_out.push(TradeResetDeriv {
                            trade_idx,
                            reset_time: s_j,
                            state_idx: zcr_i,
                            deriv: -sgn * s_fx * h_sj * t_s,
                            berm_ex: None,
                        });
                        resets_out.push(TradeResetDeriv {
                            trade_idx,
                            reset_time: s_j,
                            state_idx: ycr_i,
                            deriv: sgn * s_fx * t_s,
                            berm_ex: None,
                        });
                        qs
                    } else {
                        let qs =
                            s0_start[j] * (-h_sj * z_cr + y_cr + dv_s_per_eval[eval_idx][j]).exp();
                        let t_s = net_c * qs * p_mid;
                        dz_cr -= h_sj * t_s;
                        dy_cr += t_s;
                        qs
                    };
                    let t_net = net_c * (q_start - q_end) * p_mid;
                    v_ccy += t_net;
                    dz_c -= (ir_c.h(m_j) - h_tm) * t_net;
                    dz_cr += h_tj * t_end;
                    dy_cr -= t_end;
                }
            }
            grad_out[zc_i] += sgn * s_fx * dz_c;
            grad_out[zcr_i] += sgn * s_fx * dz_cr;
            grad_out[ycr_i] += sgn * s_fx * dy_cr;
            if ccy > 0 {
                grad_out[cam.fx_state_idx(ccy - 1)] += sgn * s_fx * v_ccy;
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_bermudan_state_grad<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    berm_idx: usize,
    pol: &FittedBermudanPolicy,
    m: usize,
    sk: usize,
    p: usize,
    t_m: f64,
    state: &[T],
    berm_mtm_mp: T,
    state_at_time: impl FnMut(usize, f64) -> Option<T>,
    grad_out: &mut [T],
    resets_out: &mut Vec<TradeResetDeriv<T>>,
) {
    if let Some(j_star) = pol.tau_star[p]
        && pol.ex_sim_indices[j_star] <= sk
    {
        if matches!(pol.settlement, BermudanSettlement::Physical) {
            eval_vanilla_swap_state_grad(
                cam,
                curves,
                &pol.ex_swaps[j_star],
                t_m,
                state,
                state_at_time,
                pol.trade_idx,
                Some((berm_idx, j_star)),
                grad_out,
                resets_out,
            );
        }
    } else if let Some(u_hat) = pol.exp_u_hat[m].as_ref()
        && u_hat[p] > 0.0
    {
        // Pre-exercise continuation value V = N_0(t_m) * u_hat: numeraire sensitivity.
        let z0_i = cam.ir_state_idx(0);
        grad_out[z0_i] += cam.ir[0].h(t_m) * berm_mtm_mp;
    }
}

// ===========================================================================
// 3. Pathwise CVA Differential Labels `(Y, Z, CS)` & Reverse Unfolding
// ===========================================================================

pub(crate) struct CvaDiffLabels<T: Real> {
    pub(crate) y: Vec<T>,
    pub(crate) z: Vec<T>,
    pub(crate) cs: Vec<T>,
    pub(crate) z_t0: Vec<T>,
    pub(crate) cs_t0: Vec<T>,
    pub(crate) y_tr: Vec<T>,
    pub(crate) z_tr: Vec<T>,
    pub(crate) cs_tr: Vec<T>,
    pub(crate) jy_grad: Vec<T>,
    pub(crate) jy_grad_t0: Vec<T>,
    pub(crate) jy_grad_tr: Vec<T>,
}

pub(crate) fn mat_mul_sq(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut c = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut s = 0.0;
            for k in 0..d {
                s += a[i * d + k] * b[k * d + j];
            }
            c[i * d + j] = s;
        }
    }
    c
}

/// Computes `(Y_{m,p}, Z_{m,p} = grad_{X_m} Y_{m,p}, CS_{m,p,b} = dY_{m,p}/ds_{c,b})` for every
/// exposure step `m = 0..nt` and for `t = 0`, plus per-trade Euler decompositions when requested.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_cva_differential_labels<T: Real>(
    market: &CgXvaMarketInputs<T>,
    options: &DynamicCapitalKvaOptions<T>,
    cam: &CrossAssetModel<T>,
    times: &[f64],
    dts: &[f64],
    fmap: &FactorMappingSchedule,
    j_step: &[Vec<f64>],
    exp_net: &[T],
    v_all: &[T],
    c_all: &[T],
    n0: &[T],
    sc: &[T],
    sb: &[T],
    dv_dx_all: &[T],
    resets_all: &[Vec<TradeResetDeriv<T>>],
    inf_jy_sim: Option<&InfJyPathSim<T>>,
    np: usize,
    want_euler: bool,
    total_tr: usize,
    exp_tr: &[T],
    dv_dx_tr: &[T],
    t0_mtm: T,
) -> CvaDiffLabels<T> {
    let (nt, dim) = (times.len(), cam.state_dim());
    let mode = options.capital.smooth_mode;
    let z0_i = cam.ir_state_idx(0);
    let lgdc = market.lgd_counterparty;

    let mut y = vec![T::zero(); nt * np];
    let mut z = vec![T::zero(); nt * np * dim];
    let mut cs = vec![T::zero(); nt * np * 5];
    let mut z_t0 = vec![T::zero(); np * dim];
    let mut cs_t0 = vec![T::zero(); np * 5];
    let mut y_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut z_tr = vec![
        T::zero();
        if want_euler {
            total_tr * nt * np * dim
        } else {
            0
        }
    ];
    let mut cs_tr = vec![
        T::zero();
        if want_euler {
            total_tr * nt * np * 5
        } else {
            0
        }
    ];
    let mut jy_grad = vec![T::zero(); if inf_jy_sim.is_some() { nt * np } else { 0 }];
    let mut jy_grad_t0 = vec![T::zero(); if inf_jy_sim.is_some() { np } else { 0 }];
    let mut jy_grad_tr = vec![
        T::zero();
        if want_euler && inf_jy_sim.is_some() {
            total_tr * nt * np
        } else {
            0
        }
    ];
    let n_jy_tr = inf_jy_sim.map_or(0, |s| s.t0_per_trade.len());
    let n_base_tr = total_tr - n_jy_tr;
    let mut fx_ccy_of_state = vec![None; dim];
    for f in 0..cam.fx.len() {
        fx_ccy_of_state[cam.fx_state_idx(f)] = Some(f + 1);
    }

    // Precompute J_{k | e} for eval_step e = 0 (t=0) and e = m+1 (times[m]).
    let mut j_cum: Vec<Vec<Vec<f64>>> = Vec::with_capacity(nt + 1);
    for e in 0..=nt {
        let mut row = vec![vec![0.0; dim * dim]; nt];
        let mut cur = vec![0.0; dim * dim];
        for i in 0..dim {
            cur[i * dim + i] = 1.0;
        }
        let start_k = e;
        if e == 0 {
            for k in 0..nt {
                cur = mat_mul_sq(&j_step[k], &cur, dim);
                row[k] = cur.clone();
            }
        } else {
            row[e - 1] = cur.clone();
            for k in start_k..nt {
                cur = mat_mul_sq(&j_step[k], &cur, dim);
                row[k] = cur.clone();
            }
        }
        j_cum.push(row);
    }

    let cr_h_vec = |cr_opt: Option<usize>, t: f64| -> Vec<f64> {
        let mut h = vec![0.0; dim];
        if let Some(k) = cr_opt {
            let (zi, yi) = cam.cr_state_indices(k);
            h[zi] = -cam.cr[k].h(t).val();
            h[yi] = 1.0;
        }
        h
    };
    let h0_t: Vec<f64> = times.iter().map(|&t| cam.ir[0].h(t).val()).collect();
    let hc_t: Vec<Vec<f64>> = times
        .iter()
        .map(|&t| cr_h_vec(options.wwr.cpty_cr_idx, t))
        .collect();
    let hb_t: Vec<Vec<f64>> = times
        .iter()
        .map(|&t| cr_h_vec(options.wwr.own_cr_idx, t))
        .collect();

    // Precompute CSA sensitivity weights per (k, p) so gradient propagation through CSA matches primal.
    let csa_lag = options.csa.as_ref().map_or(0, |c| c.mpor_steps);
    let mut csa_th = vec![0.0; if options.csa.is_some() { nt * np } else { 0 }];
    let mut csa_dv = vec![0.0; if options.csa.is_some() { nt * np } else { 0 }];
    if let Some(csa) = &options.csa {
        let c0 = eval_csa_target(t0_mtm, csa).val();
        for p in 0..np {
            let mut cp = c0;
            for k in 0..nt {
                let idx = k * np + p;
                let vl = if k >= csa_lag {
                    v_all[(k - csa_lag) * np + p].val()
                } else {
                    t0_mtm.val()
                };
                let tgt = eval_csa_target(T::from_f64(vl), csa).val();
                let d = tgt - cp;
                let (th, _, _) = mta_partials(d, csa);
                let (dv, _, _, _) = csa_partials(vl, csa);
                csa_th[idx] = th;
                csa_dv[idx] = dv;
                cp = c_all[idx].val();
            }
        }
    }

    // For each eval step e in 0..=nt (e == 0 is t=0; e == m+1 is times[m]):
    let mut grad_v_e = vec![T::zero(); nt * dim];
    let mut grad_c_e = vec![T::zero(); nt * dim];
    let mut grad_e_e = vec![T::zero(); nt * dim];

    for p in 0..np {
        for e in 0..=nt {
            let t_now = if e == 0 { 0.0 } else { times[e - 1] };
            let h0_now = if e == 0 { 0.0 } else { h0_t[e - 1] };
            let hr_now =
                inf_jy_sim.map_or(0.0, |jy_s| if e == 0 { 0.0 } else { jy_s.h_r_exp[e - 1] });
            let start_k = e;
            let scale_m = if e == 0 {
                T::one()
            } else {
                let idx_m = (e - 1) * np + p;
                let den = sc[idx_m] * sb[idx_m];
                if den.val() > 1e-18 {
                    n0[idx_m] / den
                } else {
                    T::zero()
                }
            };

            // Compute grad_{X_e} V_k and grad_{X_e} E_k for k = start_k..nt.
            for k in start_k..nt {
                let idx_k = k * np + p;
                let j_mat = &j_cum[e][k];
                let dv_k = &dv_dx_all[idx_k * dim..(idx_k + 1) * dim];
                for c in 0..dim {
                    let mut s = T::zero();
                    for r in 0..dim {
                        let a = j_mat[r * dim + c];
                        if a != 0.0 {
                            s += T::from_f64(a) * dv_k[r];
                        }
                    }
                    grad_v_e[k * dim + c] = s;
                }
                // InfJy drift coupling dy_I(t_k)/dz_0(t_now) = H_0(t_k) - H_0(t_now).
                if let Some(jy_s) = inf_jy_sim {
                    grad_v_e[k * dim + z0_i] +=
                        T::from_f64(h0_t[k] - h0_now) * jy_s.dv_dyi_all[idx_k];
                }
                for rst in &resets_all[idx_k] {
                    let rtol = time_tol(rst.reset_time.max(t_now));
                    if rst.reset_time >= t_now - rtol {
                        grad_v_e[k * dim + rst.state_idx] += rst.deriv;
                        if rst.reset_time > t_now + rtol
                            && let Some(f_ccy) = fx_ccy_of_state[rst.state_idx]
                        {
                            let dh0 = cam.ir[0].h(rst.reset_time) - cam.ir[0].h(t_now);
                            let dhf = cam.ir[f_ccy].h(rst.reset_time) - cam.ir[f_ccy].h(t_now);
                            grad_v_e[k * dim + z0_i] += dh0 * rst.deriv;
                            grad_v_e[k * dim + cam.ir_state_idx(f_ccy)] -= dhf * rst.deriv;
                        }
                    }
                }
            }
            if options.csa.is_some() {
                for k in start_k..nt {
                    let idx_k = k * np + p;
                    let th = T::from_f64(csa_th[idx_k]);
                    let dv = T::from_f64(csa_dv[idx_k]);
                    let om_th = T::one() - th;
                    let has_prev = k > start_k;
                    let has_lag = k >= csa_lag && (k - csa_lag) >= start_k;
                    for d in 0..dim {
                        let mut gc = T::zero();
                        if has_prev {
                            gc += om_th * grad_c_e[(k - 1) * dim + d];
                        }
                        if has_lag {
                            gc += th * dv * grad_v_e[(k - csa_lag) * dim + d];
                        }
                        grad_c_e[k * dim + d] = gc;
                        grad_e_e[k * dim + d] = grad_v_e[k * dim + d] - gc;
                    }
                }
            } else if let Some(h) = market.csa_threshold {
                for k in start_k..nt {
                    let active = v_all[k * np + p].val().abs() <= h.val();
                    for d in 0..dim {
                        grad_e_e[k * dim + d] = if active {
                            grad_v_e[k * dim + d]
                        } else {
                            T::zero()
                        };
                    }
                }
            } else {
                for k in start_k..nt {
                    for d in 0..dim {
                        grad_e_e[k * dim + d] = grad_v_e[k * dim + d];
                    }
                }
            }

            let mut u_sum = T::zero();
            let mut g_u = vec![T::zero(); dim];
            let mut cs_acc = [T::zero(); 5];
            let mut jy_acc = T::zero();

            for k in start_k..nt {
                if dts[k] <= 0.0 {
                    continue;
                }
                let idx_k = k * np + p;
                let (ep, dep, _) = spos_mode(exp_net[idx_k], mode);
                let (sc_p, sb_p) = if k == 0 {
                    (T::one(), T::one())
                } else {
                    (sc[(k - 1) * np + p], sb[(k - 1) * np + p])
                };
                let (sc_c, n0_k) = (sc[idx_k], n0[idx_k]);
                let dsc = sc_p - sc_c;
                let w_k = lgdc * sb_p * dsc / n0_k;
                let du_k = w_k * ep;
                u_sum += du_k;

                // 1. Exposure gradient contribution.
                let wg = w_k * dep;
                for d in 0..dim {
                    g_u[d] += wg * grad_e_e[k * dim + d];
                }
                // 2. Numeraire gradient contribution (-du_k * H_0(t_k) * e_{z0}).
                g_u[z0_i] -= du_k * T::from_f64(h0_t[k]);
                // 3. WWR counterparty survival gradient contribution.
                if options.wwr.cpty_cr_idx.is_some() {
                    let base = lgdc * sb_p * ep / n0_k;
                    let j_k = &j_cum[e][k];
                    for d in 0..dim {
                        let mut h_k_d = 0.0;
                        for r in 0..dim {
                            h_k_d += j_k[r * dim + d] * hc_t[k][r];
                        }
                        let mut h_p_d = 0.0;
                        if k > start_k {
                            let j_p = &j_cum[e][k - 1];
                            for r in 0..dim {
                                h_p_d += j_p[r * dim + d] * hc_t[k - 1][r];
                            }
                        } else if k == start_k && e > 0 {
                            h_p_d = hc_t[e - 1][d];
                        }
                        g_u[d] += base * (sc_p * T::from_f64(h_p_d) - sc_c * T::from_f64(h_k_d));
                    }
                }
                // 4. WWR own survival gradient contribution.
                if options.wwr.own_cr_idx.is_some() && k > 0 {
                    for d in 0..dim {
                        let mut h_p_d = 0.0;
                        if k > start_k {
                            let j_p = &j_cum[e][k - 1];
                            for r in 0..dim {
                                h_p_d += j_p[r * dim + d] * hb_t[k - 1][r];
                            }
                        } else if e > 0 {
                            h_p_d = hb_t[e - 1][d];
                        }
                        g_u[d] += du_k * T::from_f64(h_p_d);
                    }
                }
                // 5. Exact MAR50 counterparty credit spread tenor derivative dY/ds_{c,b}.
                let om_k = &fmap.cr_omega[e][k];
                let om_p = if k > start_k {
                    fmap.cr_omega[e][k - 1]
                } else {
                    [0.0; 5]
                };
                let cs_w = (sb_p / n0_k) * ep;
                for b in 0..5 {
                    cs_acc[b] += cs_w * (T::from_f64(om_k[b]) * sc_c - T::from_f64(om_p[b]) * sc_p);
                }
                // 6. Optional InfJy annualized inflation-rate sensitivity:
                //    -dV(t_k)/dz_r(t_now) = [(H_r(T) - H_r(t_k)) + (H_r(t_k) - H_r(t_now))] * N * sgn * cpi_leg
                //                         = (H_r(T) - H_r(t_now)) * N * sgn * cpi_leg.
                if let Some(jy_s) = inf_jy_sim {
                    let d_inf_k = jy_s.dv_dzr_neg_all[idx_k]
                        + T::from_f64(jy_s.h_r_exp[k] - hr_now) * jy_s.dv_dyi_all[idx_k];
                    jy_acc += wg * d_inf_k;
                }
            }

            if e == 0 {
                z_t0[p * dim..(p + 1) * dim].copy_from_slice(&g_u);
                cs_t0[p * 5..(p + 1) * 5].copy_from_slice(&cs_acc);
                if inf_jy_sim.is_some() {
                    jy_grad_t0[p] = jy_acc;
                }
            } else {
                let m = e - 1;
                let idx_m = m * np + p;
                y[idx_m] = scale_m * u_sum;
                for d in 0..dim {
                    let bnd = (if d == z0_i { h0_t[m] } else { 0.0 }) - hc_t[m][d] - hb_t[m][d];
                    z[idx_m * dim + d] = scale_m * (g_u[d] + u_sum * T::from_f64(bnd));
                }
                for b in 0..5 {
                    cs[idx_m * 5 + b] = scale_m * cs_acc[b];
                }
                if inf_jy_sim.is_some() {
                    jy_grad[idx_m] = scale_m * jy_acc;
                }
            }

            // Per-trade Euler labels (for e >= 1) preserving sum_i Y_i == Y, sum_i Z_i == Z, sum_i CS_i == CS.
            if want_euler && e >= 1 {
                let m = e - 1;
                let idx_m = m * np + p;
                for ti in 0..total_tr {
                    let mut ui = T::zero();
                    let mut gi = vec![T::zero(); dim];
                    let mut csi = [T::zero(); 5];
                    let mut jyi = T::zero();
                    for k in start_k..nt {
                        if dts[k] <= 0.0 {
                            continue;
                        }
                        let idx_k = k * np + p;
                        let (_, dep, _) = spos_mode(exp_net[idx_k], mode);
                        let ei = exp_tr[ti * nt * np + idx_k];
                        let epi = dep * ei;
                        let (sc_p, sb_p) = if k == 0 {
                            (T::one(), T::one())
                        } else {
                            (sc[(k - 1) * np + p], sb[(k - 1) * np + p])
                        };
                        let (sc_c, n0_k) = (sc[idx_k], n0[idx_k]);
                        let w_k = lgdc * sb_p * (sc_p - sc_c) / n0_k;
                        let du_i = w_k * epi;
                        ui += du_i;
                        let j_mat = &j_cum[e][k];
                        let dv_ti = &dv_dx_tr
                            [((ti * nt + k) * np + p) * dim..((ti * nt + k) * np + p + 1) * dim];
                        let wg = w_k * dep;
                        for c in 0..dim {
                            let mut s = T::zero();
                            for r in 0..dim {
                                let a = j_mat[r * dim + c];
                                if a != 0.0 {
                                    s += T::from_f64(a) * dv_ti[r];
                                }
                            }
                            gi[c] += wg * s;
                        }
                        for rst in &resets_all[idx_k] {
                            let rtol = time_tol(rst.reset_time.max(t_now));
                            if rst.trade_idx == ti && rst.reset_time >= t_now - rtol {
                                gi[rst.state_idx] += wg * rst.deriv;
                                if rst.reset_time > t_now + rtol
                                    && let Some(f_ccy) = fx_ccy_of_state[rst.state_idx]
                                {
                                    let dh0 = cam.ir[0].h(rst.reset_time) - cam.ir[0].h(t_now);
                                    let dhf =
                                        cam.ir[f_ccy].h(rst.reset_time) - cam.ir[f_ccy].h(t_now);
                                    gi[z0_i] += wg * dh0 * rst.deriv;
                                    gi[cam.ir_state_idx(f_ccy)] -= wg * dhf * rst.deriv;
                                }
                            }
                        }
                        gi[z0_i] -= du_i * T::from_f64(h0_t[k]);
                        let om_k = &fmap.cr_omega[e][k];
                        let om_p = if k > start_k {
                            fmap.cr_omega[e][k - 1]
                        } else {
                            [0.0; 5]
                        };
                        let cs_wi = (sb_p / n0_k) * epi;
                        for b in 0..5 {
                            csi[b] +=
                                cs_wi * (T::from_f64(om_k[b]) * sc_c - T::from_f64(om_p[b]) * sc_p);
                        }
                        if ti >= n_base_tr
                            && let Some(jy_s) = inf_jy_sim
                        {
                            let ji = ti - n_base_tr;
                            let j_idx = (ji * nt + k) * np + p;
                            gi[z0_i] += wg * T::from_f64(h0_t[k] - h0_now) * jy_s.dv_dyi_tr[j_idx];
                            let d_inf_ti = jy_s.dv_dzr_neg_tr[j_idx]
                                + T::from_f64(jy_s.h_r_exp[k] - hr_now) * jy_s.dv_dyi_tr[j_idx];
                            jyi += wg * d_inf_ti;
                        }
                    }
                    let tr_idx = (ti * nt + m) * np + p;
                    y_tr[tr_idx] = scale_m * ui;
                    for d in 0..dim {
                        let bnd = (if d == z0_i { h0_t[m] } else { 0.0 }) - hc_t[m][d] - hb_t[m][d];
                        z_tr[tr_idx * dim + d] = scale_m * (gi[d] + ui * T::from_f64(bnd));
                    }
                    for b in 0..5 {
                        cs_tr[tr_idx * 5 + b] = scale_m * csi[b];
                    }
                    if inf_jy_sim.is_some() {
                        jy_grad_tr[tr_idx] = scale_m * jyi;
                    }
                }
                // Enforce exact per-node conservation on z_tr when CSA or smoothing creates small residual.
                for d in 0..dim {
                    let mut sum_zd = T::zero();
                    for ti in 0..total_tr {
                        sum_zd += z_tr[((ti * nt + m) * np + p) * dim + d];
                    }
                    let rem = z[idx_m * dim + d] - sum_zd;
                    if rem.val().abs() > 1e-15 {
                        let inv_n = T::from_f64(1.0 / total_tr as f64);
                        for ti in 0..total_tr {
                            z_tr[((ti * nt + m) * np + p) * dim + d] += rem * inv_n;
                        }
                    }
                }
            }
        }
    }

    CvaDiffLabels {
        y,
        z,
        cs,
        z_t0,
        cs_t0,
        y_tr,
        z_tr,
        cs_tr,
        jy_grad,
        jy_grad_t0,
        jy_grad_tr,
    }
}

// ===========================================================================
// 5. 8-Lane SIMD (`TapeVar8`) Option Forward & Trade State Gradient Helpers
// ===========================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_option_fwds_simd_step(
    pricing: &SimdPricingCtx<'_>,
    trades: &[CgXvaTradeSpec],
    layout: &DynSaccrLayout<f64>,
    t_m: f64,
    state: &[TapeVar8],
    out: &mut [TapeVar8],
) {
    for tm in &layout.trades {
        match tm.option {
            DynSaccrOptionMeta::FxOption {
                opt_idx, expiry, ..
            } => {
                if t_m < expiry - time_tol(expiry)
                    && let CgXvaTradeSpec::FxOption(o) = &trades[tm.trade_idx]
                {
                    let z0 = state[pricing.cam.ir_state_idx(0)];
                    let zf = state[pricing.cam.ir_state_idx(o.foreign_ccy_idx)];
                    let s_fx = pricing.fx_spot(state, o.foreign_ccy_idx);
                    let p0 = pricing.discount_bond(0, t_m, expiry, z0);
                    let pf = pricing.discount_bond(o.foreign_ccy_idx, t_m, expiry, zf);
                    out[opt_idx] = s_fx * pf / p0;
                } else {
                    out[opt_idx] = TapeVar8::zero();
                }
            }
            DynSaccrOptionMeta::BermudanSwaption { opt_idx, .. } => {
                if let CgXvaTradeSpec::BermudanSwaption(b) = &trades[tm.trade_idx] {
                    if let Some(ej) = b
                        .exercise_times
                        .iter()
                        .position(|&te| te > t_m + time_tol(te))
                    {
                        let start = b
                            .swap_start_times
                            .as_ref()
                            .and_then(|v| v.get(ej).copied())
                            .unwrap_or(b.exercise_times[ej]);
                        let end = b.payment_times.last().copied().unwrap_or(start);
                        let zc = state[pricing.cam.ir_state_idx(b.ccy_idx)];
                        let ps = pricing.discount_bond(b.ccy_idx, t_m, start, zc);
                        let pe = pricing.discount_bond(b.ccy_idx, t_m, end, zc);
                        let mut ann = TapeVar8::zero();
                        for (&tp, &tau) in b.payment_times.iter().zip(&b.accruals) {
                            if tp > start + time_tol(tp) {
                                ann += pricing.discount_bond(b.ccy_idx, t_m, tp, zc) * tau;
                            }
                        }
                        let ann_arr = ann.val.to_array();
                        if ann_arr.iter().all(|&a| a <= 1e-12) {
                            out[opt_idx] = TapeVar8::from_f64(b.fixed_rate);
                        } else if ann_arr.iter().all(|&a| a > 1e-12) {
                            out[opt_idx] = (ps - pe) / ann;
                        } else {
                            let mask = TapeVar8::from_array(std::array::from_fn(|l| {
                                if ann_arr[l] > 1e-12 { 1.0 } else { -1.0 }
                            }));
                            let safe_ann = mask.select_ge_zero(ann, TapeVar8::one());
                            out[opt_idx] = mask.select_ge_zero(
                                (ps - pe) / safe_ann,
                                TapeVar8::from_f64(b.fixed_rate),
                            );
                        }
                    } else {
                        out[opt_idx] = TapeVar8::from_f64(b.fixed_rate);
                    }
                }
            }
            DynSaccrOptionMeta::None => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn simd_floating_leg_pv_and_grad(
    p: &SimdPricingCtx<'_>,
    ccy_idx: usize,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    spread: f64,
    t_m: f64,
    z_now: TapeVar8,
    mut z_at_reset: impl FnMut(f64) -> Option<TapeVar8>,
) -> (TapeVar8, TapeVar8, Option<TapeVar8>) {
    let Some(first_idx) = payment_times.iter().position(|&tp| tp > t_m + time_tol(tp)) else {
        return (TapeVar8::zero(), TapeVar8::zero(), None);
    };
    let s_first = if first_idx == 0 {
        start_time
    } else {
        payment_times[first_idx - 1]
    };
    let t_first = payment_times[first_idx];
    let Some(&t_last) = payment_times.last() else {
        return (TapeVar8::zero(), TapeVar8::zero(), None);
    };
    let ir = &p.cam.ir[ccy_idx];
    let h_tm = ir.h(t_m);
    let p_last = p.discount_bond(ccy_idx, t_m, t_last, z_now);
    let dp_last = p_last * (-(ir.h(t_last) - h_tm));

    let (head, d_head, rst) = if s_first >= t_m - time_tol(t_m) {
        let ts = s_first.max(t_m);
        let h = p.discount_bond(ccy_idx, t_m, ts, z_now);
        (h, h * (-(ir.h(ts) - h_tm)), None)
    } else {
        let z_r = z_at_reset(s_first).unwrap_or(z_now);
        let p_r = p.discount_bond(ccy_idx, s_first, t_first, z_r);
        let h = p.discount_bond(ccy_idx, t_m, t_first, z_now) / p_r;
        (
            h,
            h * (-(ir.h(t_first) - h_tm)),
            Some(h * (ir.h(t_first) - ir.h(s_first))),
        )
    };
    let mut pv = head - p_last;
    let mut dpv = d_head - dp_last;
    if spread != 0.0 {
        for j in first_idx..payment_times.len() {
            let tp = payment_times[j];
            let pj = p.discount_bond(ccy_idx, t_m, tp, z_now);
            let w = spread * accruals[j];
            pv += pj * w;
            dpv -= pj * (w * (ir.h(tp) - h_tm));
        }
    }
    (pv, dpv, rst)
}

#[allow(clippy::too_many_arguments)]
fn simd_fixed_leg_pv_and_grad(
    p: &SimdPricingCtx<'_>,
    ccy_idx: usize,
    payment_times: &[f64],
    accruals: &[f64],
    fixed_rate: f64,
    t_m: f64,
    z_now: TapeVar8,
) -> (TapeVar8, TapeVar8) {
    let ir = &p.cam.ir[ccy_idx];
    let h_tm = ir.h(t_m);
    let (mut pv, mut dpv) = (TapeVar8::zero(), TapeVar8::zero());
    for (&tp, &tau) in payment_times.iter().zip(accruals) {
        if tp > t_m + time_tol(tp) {
            let pj = p.discount_bond(ccy_idx, t_m, tp, z_now);
            let w = fixed_rate * tau;
            pv += pj * w;
            dpv -= pj * (w * (ir.h(tp) - h_tm));
        }
    }
    (pv, dpv)
}

#[allow(clippy::too_many_arguments)]
fn simd_xccy_leg_pv_and_grad(
    p: &SimdPricingCtx<'_>,
    ccy_idx: usize,
    notional: f64,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    leg: XccyLegKind<f64>,
    ex_init: bool,
    ex_final: bool,
    t_m: f64,
    z_now: TapeVar8,
    z_at_reset: impl FnMut(f64) -> Option<TapeVar8>,
) -> (TapeVar8, TapeVar8, Option<TapeVar8>) {
    let Some(&t_last) = payment_times.last() else {
        return (TapeVar8::zero(), TapeVar8::zero(), None);
    };
    if t_m >= t_last - time_tol(t_last) {
        return (TapeVar8::zero(), TapeVar8::zero(), None);
    }
    let ir = &p.cam.ir[ccy_idx];
    let h_tm = ir.h(t_m);
    let (mut pv, mut dpv, mut rst) = match leg {
        XccyLegKind::Fixed { rate } => {
            let (v, dv) =
                simd_fixed_leg_pv_and_grad(p, ccy_idx, payment_times, accruals, rate, t_m, z_now);
            (v, dv, None)
        }
        XccyLegKind::Floating { spread } => simd_floating_leg_pv_and_grad(
            p,
            ccy_idx,
            start_time,
            payment_times,
            accruals,
            spread,
            t_m,
            z_now,
            z_at_reset,
        ),
    };
    if ex_final {
        let pl = p.discount_bond(ccy_idx, t_m, t_last, z_now);
        pv += pl;
        dpv -= pl * (ir.h(t_last) - h_tm);
    }
    if ex_init && t_m < start_time - time_tol(start_time) {
        let ps = p.discount_bond(ccy_idx, t_m, start_time, z_now);
        pv -= ps;
        dpv += ps * (ir.h(start_time) - h_tm);
    }
    if let Some(ref mut dr) = rst {
        *dr *= notional;
    }
    (pv * notional, dpv * notional, rst)
}

struct SimdVanillaSwapGrad {
    zi: usize,
    dz: TapeVar8,
    dfx: Option<(usize, TapeVar8)>,
    dr: Option<TapeVar8>,
}

#[allow(clippy::too_many_arguments)]
fn simd_vanilla_swap_state_grad(
    p: &SimdPricingCtx<'_>,
    s: &crate::cam_amc_cube::CamVanillaSwap<f64>,
    t_m: f64,
    state: &[TapeVar8],
    mut state_at_time: impl FnMut(usize, f64) -> Option<TapeVar8>,
) -> Option<SimdVanillaSwapGrad> {
    let &t_last = s.payment_times.last()?;
    if t_m >= t_last - time_tol(t_last) {
        return None;
    }
    let zi = p.cam.ir_state_idx(s.ccy_idx);
    let (fl_pv, fl_dz, fl_rst) = simd_floating_leg_pv_and_grad(
        p,
        s.ccy_idx,
        s.start_time,
        &s.payment_times,
        &s.accruals,
        0.0,
        t_m,
        state[zi],
        |ts| state_at_time(zi, ts),
    );
    let (fx_pv, fx_dz) = simd_fixed_leg_pv_and_grad(
        p,
        s.ccy_idx,
        &s.payment_times,
        &s.accruals,
        s.fixed_rate,
        t_m,
        state[zi],
    );
    let sgn = if s.is_payer { s.notional } else { -s.notional };
    let s_fx = p.fx_spot(state, s.ccy_idx);
    let dz = (fl_dz - fx_dz) * s_fx * sgn;
    let dfx = (s.ccy_idx > 0).then(|| {
        (
            p.cam.fx_state_idx(s.ccy_idx - 1),
            (fl_pv - fx_pv) * s_fx * sgn,
        )
    });
    let dr = fl_rst.map(|r| r * s_fx * sgn);
    Some(SimdVanillaSwapGrad { zi, dz, dfx, dr })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_berm_physical_state_grad_simd_step(
    pricing: &SimdPricingCtx<'_>,
    berm_policies: &[FittedBermudanPolicy],
    sim_k: usize,
    base_path: usize,
    valid_lanes: usize,
    t_m: f64,
    state: &[TapeVar8],
    mut state_at_time: impl FnMut(usize, f64) -> Option<TapeVar8>,
    grad_out: &mut [TapeVar8],
    berm_reset_out: &mut [TapeVar8],
    berm_reset_cursor: &mut usize,
) {
    if berm_policies.is_empty() {
        return;
    }
    for pol in berm_policies {
        if !matches!(pol.settlement, BermudanSettlement::Physical) {
            continue;
        }
        for j in 0..pol.ex_times.len() {
            if pol.ex_sim_indices[j] > sim_k {
                continue;
            }
            let swap_j = &pol.ex_swaps[j];
            let has_rst = vanilla_swap_active_reset_time(swap_j, t_m).is_some();
            let slot_idx = if has_rst {
                let s = *berm_reset_cursor;
                *berm_reset_cursor += 1;
                Some(s)
            } else {
                None
            };
            let mut cond_arr = [-1.0_f64; 8];
            let mut any_lane = false;
            for (lane, cond_slot) in cond_arr.iter_mut().enumerate().take(valid_lanes) {
                if pol.tau_star[base_path + lane] == Some(j) {
                    *cond_slot = 1.0;
                    any_lane = true;
                }
            }
            if any_lane
                && let Some(g) =
                    simd_vanilla_swap_state_grad(pricing, swap_j, t_m, state, &mut state_at_time)
            {
                let cond_mask = TapeVar8::from_array(cond_arr);
                grad_out[g.zi] += cond_mask.select_ge_zero(g.dz, TapeVar8::zero());
                if let Some((fx_i, g_fx)) = g.dfx {
                    grad_out[fx_i] += cond_mask.select_ge_zero(g_fx, TapeVar8::zero());
                }
                if let (Some(r), Some(si)) = (g.dr, slot_idx)
                    && si < berm_reset_out.len()
                {
                    berm_reset_out[si] = cond_mask.select_ge_zero(r, TapeVar8::zero());
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_trade_state_grad_simd(
    p: &SimdPricingCtx<'_>,
    trade: &CgXvaTradeSpec,
    ti: usize,
    eval_idx: usize,
    t_m: f64,
    state: &[TapeVar8],
    mut state_at_time: impl FnMut(usize, f64) -> Option<TapeVar8>,
    grad_out: &mut [TapeVar8],
    resets_out: &mut Vec<TapeVar8>,
) {
    match (trade, &p.precomp.entries[ti]) {
        (CgXvaTradeSpec::VanillaSwap(s), _) => {
            if let Some(g) = simd_vanilla_swap_state_grad(p, s, t_m, state, state_at_time) {
                grad_out[g.zi] += g.dz;
                if let Some((fx_i, g_fx)) = g.dfx {
                    grad_out[fx_i] += g_fx;
                }
                if let Some(r) = g.dr {
                    resets_out.push(r);
                }
            }
        }
        (CgXvaTradeSpec::FxForward(f), _) => {
            if t_m >= f.maturity - time_tol(f.maturity) {
                return;
            }
            let z0_i = p.cam.ir_state_idx(0);
            let zf_i = p.cam.ir_state_idx(f.foreign_ccy_idx);
            let fx_i = p.cam.fx_state_idx(f.foreign_ccy_idx - 1);
            let s_fx = state[fx_i].exp();
            let p0 = p.discount_bond(0, t_m, f.maturity, state[z0_i]);
            let pf = p.discount_bond(f.foreign_ccy_idx, t_m, f.maturity, state[zf_i]);
            let sgn = if f.receive_foreign { 1.0 } else { -1.0 };
            let f_leg = s_fx * pf * (sgn * f.foreign_notional);
            let d_leg = p0 * (sgn * f.domestic_notional);
            grad_out[fx_i] += f_leg;
            grad_out[zf_i] -= f_leg
                * (p.cam.ir[f.foreign_ccy_idx].h(f.maturity) - p.cam.ir[f.foreign_ccy_idx].h(t_m));
            grad_out[z0_i] += d_leg * (p.cam.ir[0].h(f.maturity) - p.cam.ir[0].h(t_m));
        }
        (CgXvaTradeSpec::ConstNotionalXccy(x), _) => {
            let z0_i = p.cam.ir_state_idx(0);
            let zf_i = p.cam.ir_state_idx(x.foreign_ccy_idx);
            let fx_i = p.cam.fx_state_idx(x.foreign_ccy_idx - 1);
            let s_fx = state[fx_i].exp();
            let (_, dom_dz, dom_rst) = simd_xccy_leg_pv_and_grad(
                p,
                0,
                x.domestic_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.domestic_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                state[z0_i],
                |ts| state_at_time(z0_i, ts),
            );
            let (for_pv, for_dz, for_rst) = simd_xccy_leg_pv_and_grad(
                p,
                x.foreign_ccy_idx,
                x.foreign_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.foreign_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                state[zf_i],
                |ts| state_at_time(zf_i, ts),
            );
            let sgn = if x.receive_foreign_leg { 1.0 } else { -1.0 };
            grad_out[fx_i] += s_fx * for_pv * sgn;
            grad_out[zf_i] += s_fx * for_dz * sgn;
            grad_out[z0_i] -= dom_dz * sgn;
            if let Some(dr) = dom_rst {
                resets_out.push(dr * (-sgn));
            }
            if let Some(dr) = for_rst {
                resets_out.push(dr * s_fx * sgn);
            }
        }
        (CgXvaTradeSpec::FxOption(opt), TradePrecompEntry::FxOption { std_per_eval }) => {
            if t_m >= opt.expiry - time_tol(opt.expiry) {
                return;
            }
            let Some(std) = std_per_eval[eval_idx] else {
                return;
            };
            let z0_i = p.cam.ir_state_idx(0);
            let zf_i = p.cam.ir_state_idx(opt.foreign_ccy_idx);
            let fx_i = p.cam.fx_state_idx(opt.foreign_ccy_idx - 1);
            let s_fx = state[fx_i].exp();
            let p0 = p.discount_bond(0, t_m, opt.expiry, state[z0_i]);
            let pf = p.discount_bond(opt.foreign_ccy_idx, t_m, opt.expiry, state[zf_i]);
            let fwd = s_fx * pf / p0;
            let phi = if opt.is_call { 1.0 } else { -1.0 };
            let sgn = if opt.is_long {
                opt.foreign_notional
            } else {
                -opt.foreign_notional
            };
            let (n1, n2) = if std.val.to_array()[0] <= 1e-12 {
                let fwd_arr = fwd.val.to_array();
                let itm_arr = std::array::from_fn(|l| {
                    if (fwd_arr[l] > opt.strike) == opt.is_call {
                        1.0
                    } else {
                        0.0
                    }
                });
                let itm = TapeVar8::from_array(itm_arr);
                (itm, itm)
            } else {
                let d1 = ((fwd / opt.strike).ln() + std * std * 0.5) / std;
                let d2 = d1 - std;
                ((d1 * phi).norm_cdf(), (d2 * phi).norm_cdf())
            };
            let d_fx = s_fx * pf * n1 * (sgn * phi);
            grad_out[fx_i] += d_fx;
            grad_out[zf_i] -= d_fx
                * (p.cam.ir[opt.foreign_ccy_idx].h(opt.expiry)
                    - p.cam.ir[opt.foreign_ccy_idx].h(t_m));
            grad_out[z0_i] += p0
                * n2
                * (sgn * phi * opt.strike * (p.cam.ir[0].h(opt.expiry) - p.cam.ir[0].h(t_m)));
        }
        (CgXvaTradeSpec::MtmResetXccy(x), TradePrecompEntry::MtmResetXccy { conv_per_eval }) => {
            let Some(&t_last) = x.payment_times.last() else {
                return;
            };
            if t_m >= t_last - time_tol(t_last) {
                return;
            }
            let f_ccy = x.foreign_ccy_idx;
            let z0_i = p.cam.ir_state_idx(0);
            let zf_i = p.cam.ir_state_idx(f_ccy);
            let fx_i = p.cam.fx_state_idx(f_ccy - 1);
            let s_fx = state[fx_i].exp();
            let sgn = if x.receive_foreign_leg { 1.0 } else { -1.0 };
            let (for_pv, for_dz, for_rst) = simd_xccy_leg_pv_and_grad(
                p,
                f_ccy,
                x.foreign_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.foreign_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                state[zf_i],
                |ts| state_at_time(zf_i, ts),
            );
            grad_out[fx_i] += s_fx * for_pv * sgn;
            grad_out[zf_i] += s_fx * for_dz * sgn;
            if let Some(dr) = for_rst {
                resets_out.push(dr * s_fx * sgn);
            }
            let h0_tm = p.cam.ir[0].h(t_m);
            let hf_tm = p.cam.ir[f_ccy].h(t_m);
            let nf = x.foreign_notional;
            let conv = &conv_per_eval[eval_idx];
            if x.exchange_initial_notional && t_m < x.start_time - time_tol(x.start_time) {
                let pf_s = p.discount_bond(f_ccy, t_m, x.start_time, state[zf_i]);
                let term = s_fx * pf_s * nf;
                grad_out[fx_i] += term * sgn;
                grad_out[zf_i] -= term * (sgn * (p.cam.ir[f_ccy].h(x.start_time) - hf_tm));
            }
            let Some(first_idx) = x
                .payment_times
                .iter()
                .position(|&tp| tp > t_m + time_tol(tp))
            else {
                return;
            };
            let n_per = x.payment_times.len();
            for j in first_idx..n_per {
                let s_j = if j == 0 {
                    x.start_time
                } else {
                    x.payment_times[j - 1]
                };
                let t_j = x.payment_times[j];
                let tau_j = x.accruals[j];
                if s_j <= t_m + time_tol(t_m) {
                    let z0_s = state_at_time(z0_i, s_j).unwrap_or(state[z0_i]);
                    let fx_s = state_at_time(fx_i, s_j).map_or(s_fx, |xv| xv.exp());
                    let p0_tj = p.discount_bond(0, t_m, t_j, state[z0_i]);
                    let (mult, dr_z0s) = match x.domestic_leg {
                        XccyLegKind::Fixed { rate } => {
                            let pr = if x.exchange_final_notional { 1.0 } else { 0.0 };
                            (TapeVar8::from_f64(rate * tau_j + pr), None)
                        }
                        XccyLegKind::Floating { spread } => {
                            let p0_st = p.discount_bond(0, s_j, t_j, z0_s);
                            let inv_p = TapeVar8::one() / p0_st;
                            let ex = if x.exchange_final_notional { 0.0 } else { -1.0 };
                            (
                                inv_p + (spread * tau_j + ex),
                                Some(inv_p * (p.cam.ir[0].h(t_j) - p.cam.ir[0].h(s_j))),
                            )
                        }
                    };
                    let term = fx_s * mult * p0_tj * nf;
                    grad_out[z0_i] += term * (sgn * (p.cam.ir[0].h(t_j) - h0_tm));
                    resets_out.push(term * (-sgn));
                    if let Some(dr) = dr_z0s {
                        resets_out.push(fx_s * dr * p0_tj * (-sgn * nf));
                    }
                } else {
                    let pf_sj = p.discount_bond(f_ccy, t_m, s_j, state[zf_i]);
                    let p0_sj = p.discount_bond(0, t_m, s_j, state[z0_i]);
                    let p0_tj = p.discount_bond(0, t_m, t_j, state[z0_i]);
                    let a_j = s_fx * pf_sj * (p0_tj / p0_sj) * conv[j];
                    let add_a = |c_a: f64, g: &mut [TapeVar8]| {
                        let t_a = a_j * (nf * c_a);
                        g[fx_i] -= t_a * sgn;
                        g[zf_i] += t_a * (sgn * (p.cam.ir[f_ccy].h(s_j) - hf_tm));
                        g[z0_i] += t_a * (sgn * (p.cam.ir[0].h(t_j) - p.cam.ir[0].h(s_j)));
                    };
                    match x.domestic_leg {
                        XccyLegKind::Fixed { rate } => {
                            let mult = if x.exchange_final_notional {
                                1.0 + rate * tau_j
                            } else {
                                rate * tau_j
                            };
                            add_a(mult, grad_out);
                        }
                        XccyLegKind::Floating { spread } => {
                            let f_t = s_fx * pf_sj * nf;
                            grad_out[fx_i] -= f_t * sgn;
                            grad_out[zf_i] += f_t * (sgn * (p.cam.ir[f_ccy].h(s_j) - hf_tm));
                            let am = if x.exchange_final_notional {
                                spread * tau_j
                            } else {
                                spread * tau_j - 1.0
                            };
                            if am != 0.0 {
                                add_a(am, grad_out);
                            }
                        }
                    }
                }
                if x.exchange_final_notional && j + 1 < n_per {
                    let pf_tj = p.discount_bond(f_ccy, t_m, t_j, state[zf_i]);
                    let term = s_fx * pf_tj * nf;
                    grad_out[fx_i] += term * sgn;
                    grad_out[zf_i] -= term * (sgn * (p.cam.ir[f_ccy].h(t_j) - hf_tm));
                }
            }
        }
        (
            CgXvaTradeSpec::Zciis(z),
            TradePrecompEntry::Zciis {
                g0,
                delta_v_per_eval,
                ..
            },
        ) => {
            if t_m >= z.maturity - time_tol(z.maturity) {
                return;
            }
            let inf_comp = &p.cam.inf[z.inf_idx];
            let ccy = inf_comp.currency_idx();
            let (zi, yi) = p.cam.inf_state_indices(z.inf_idx);
            let zc_i = p.cam.ir_state_idx(ccy);
            let nom = p.discount_bond(ccy, t_m, z.maturity, state[zc_i]);
            let h_it = inf_comp.h(z.maturity);
            let cpi_b =
                *g0 * (state[zi] * h_it - state[yi] + delta_v_per_eval[eval_idx]).exp() * nom;
            let ff = ((1.0 + z.fixed_rate).ln() * z.fixed_term_years).exp();
            let fix_b = nom * ff;
            let sgn = if z.receive_inflation {
                z.notional
            } else {
                -z.notional
            };
            let s_fx = p.fx_spot(state, ccy);
            let v_ccy = (cpi_b - fix_b) * sgn;
            grad_out[zc_i] -= v_ccy * s_fx * (p.cam.ir[ccy].h(z.maturity) - p.cam.ir[ccy].h(t_m));
            grad_out[zi] += cpi_b * s_fx * (sgn * h_it);
            grad_out[yi] -= cpi_b * s_fx * sgn;
            if ccy > 0 {
                grad_out[p.cam.fx_state_idx(ccy - 1)] += v_ccy * s_fx;
            }
        }
        (
            CgXvaTradeSpec::Cds(c),
            TradePrecompEntry::Cds {
                s0_start,
                s0_pay,
                dv_s_per_eval,
                dv_s_at_start,
                dv_t_mid_per_eval,
                dv_t_pay_per_eval,
                ..
            },
        ) => {
            let Some(&t_last) = c.payment_times.last() else {
                return;
            };
            if t_m >= t_last - time_tol(t_last) {
                return;
            }
            let ccy = c.ccy_idx;
            let cr_comp = &p.cam.cr[c.cr_idx];
            let (zcr_i, ycr_i) = p.cam.cr_state_indices(c.cr_idx);
            let zc_i = p.cam.ir_state_idx(ccy);
            let z_cr = state[zcr_i];
            let y_cr = state[ycr_i];
            let z_c = state[zc_i];
            let h_tm = p.cam.ir[ccy].h(t_m);
            let lgd = 1.0 - c.recovery_rate;
            let sgn = if c.buy_protection {
                c.notional
            } else {
                -c.notional
            };
            let s_fx = p.fx_spot(state, ccy);
            let (mut v_ccy, mut dz_c, mut dz_cr, mut dy_cr) = (
                TapeVar8::zero(),
                TapeVar8::zero(),
                TapeVar8::zero(),
                TapeVar8::zero(),
            );
            for (j, (&t_j, &tau_j)) in c.payment_times.iter().zip(&c.accruals).enumerate() {
                if t_m >= t_j - time_tol(t_j) {
                    continue;
                }
                let s_j = if j == 0 {
                    c.start_time
                } else {
                    c.payment_times[j - 1]
                };
                let m_j = 0.5 * (s_j + t_j);
                let h_tj = cr_comp.h(t_j);
                let q_pay =
                    s0_pay[j] * (z_cr * (-h_tj) + y_cr + dv_t_pay_per_eval[eval_idx][j]).exp();
                let p_pay = p.discount_bond(ccy, t_m, t_j, z_c);
                let coup = q_pay * p_pay * (c.spread * tau_j);
                v_ccy -= coup;
                dz_c += coup * (p.cam.ir[ccy].h(t_j) - h_tm);
                dz_cr += coup * h_tj;
                dy_cr -= coup;
                if t_m < m_j - time_tol(m_j) {
                    let h_sj = cr_comp.h(s_j);
                    let p_mid = p.discount_bond(ccy, t_m, m_j, z_c);
                    let net_c = lgd - 0.5 * c.spread * tau_j;
                    let q_end =
                        s0_pay[j] * (z_cr * (-h_tj) + y_cr + dv_t_mid_per_eval[eval_idx][j]).exp();
                    let t_end = q_end * p_mid * net_c;
                    let q_start = if s_j <= t_m + time_tol(t_m) {
                        let zs = state_at_time(zcr_i, s_j).unwrap_or(z_cr);
                        let ys = state_at_time(ycr_i, s_j).unwrap_or(y_cr);
                        let qs = s0_start[j] * (zs * (-h_sj) + ys + dv_s_at_start[j]).exp();
                        let t_s = qs * p_mid * net_c;
                        resets_out.push(t_s * s_fx * (-sgn * h_sj));
                        resets_out.push(t_s * s_fx * sgn);
                        qs
                    } else {
                        let qs = s0_start[j]
                            * (z_cr * (-h_sj) + y_cr + dv_s_per_eval[eval_idx][j]).exp();
                        let t_s = qs * p_mid * net_c;
                        dz_cr -= t_s * h_sj;
                        dy_cr += t_s;
                        qs
                    };
                    let t_net = (q_start - q_end) * p_mid * net_c;
                    v_ccy += t_net;
                    dz_c -= t_net * (p.cam.ir[ccy].h(m_j) - h_tm);
                    dz_cr += t_end * h_tj;
                    dy_cr -= t_end;
                }
            }
            grad_out[zc_i] += dz_c * s_fx * sgn;
            grad_out[zcr_i] += dz_cr * s_fx * sgn;
            grad_out[ycr_i] += dy_cr * s_fx * sgn;
            if ccy > 0 {
                grad_out[p.cam.fx_state_idx(ccy - 1)] += v_ccy * s_fx * sgn;
            }
        }
        _ => {}
    }
}
