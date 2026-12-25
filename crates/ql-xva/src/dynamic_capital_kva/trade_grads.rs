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
// 2. Option Forward Rate/FX & Unified Analytical Trade State Gradients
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

trait GradPricingOps {
    type S: Copy
        + std::ops::Add<Output = Self::S>
        + std::ops::Sub<Output = Self::S>
        + std::ops::Mul<Output = Self::S>
        + std::ops::Div<Output = Self::S>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::Neg<Output = Self::S>;
    fn zero(&self) -> Self::S;
    fn one(&self) -> Self::S;
    fn scalar(&self, v: f64) -> Self::S;
    fn scale(&self, x: Self::S, c: f64) -> Self::S;
    fn add_f64(&self, x: Self::S, c: f64) -> Self::S;
    fn exp(&self, x: Self::S) -> Self::S;
    fn black_option_n1_n2(
        &self,
        fwd: Self::S,
        strike: f64,
        std: Self::S,
        is_call: bool,
    ) -> (Self::S, Self::S);
    fn ir_state_idx(&self, ccy_idx: usize) -> usize;
    fn fx_state_idx(&self, fx_idx: usize) -> usize;
    fn inf_state_indices(&self, inf_idx: usize) -> (usize, usize);
    fn inf_currency_idx(&self, inf_idx: usize) -> usize;
    fn cr_state_indices(&self, cr_idx: usize) -> (usize, usize);
    fn ir_h(&self, ccy_idx: usize, t: f64) -> Self::S;
    fn inf_h(&self, inf_idx: usize, t: f64) -> Self::S;
    fn cr_h(&self, cr_idx: usize, t: f64) -> Self::S;
    fn discount_bond(&self, ccy_idx: usize, t: f64, mat: f64, z: Self::S) -> Self::S;
    fn fx_spot(&self, state: &[Self::S], ccy_idx: usize) -> Self::S;
}

struct ScalarGradCtx<'a, T: Real> {
    cam: &'a CrossAssetModel<T>,
    curves: &'a [ZeroCurve<T>],
}

impl<T: Real> GradPricingOps for ScalarGradCtx<'_, T> {
    type S = T;
    #[inline]
    fn zero(&self) -> T {
        T::zero()
    }
    #[inline]
    fn one(&self) -> T {
        T::one()
    }
    #[inline]
    fn scalar(&self, v: f64) -> T {
        T::from_f64(v)
    }
    #[inline]
    fn scale(&self, x: T, c: f64) -> T {
        x * T::from_f64(c)
    }
    #[inline]
    fn add_f64(&self, x: T, c: f64) -> T {
        x + T::from_f64(c)
    }
    #[inline]
    fn exp(&self, x: T) -> T {
        Real::exp(x)
    }
    #[inline]
    fn black_option_n1_n2(&self, fwd: T, strike: f64, std: T, is_call: bool) -> (T, T) {
        let phi = T::from_f64(if is_call { 1.0 } else { -1.0 });
        if std.val() <= 1e-12 {
            let itm = if (fwd.val() > strike) == is_call {
                T::one()
            } else {
                T::zero()
            };
            (itm, itm)
        } else {
            let k = T::from_f64(strike);
            let d1 = ((fwd / k).ln() + T::from_f64(0.5) * std * std) / std;
            let d2 = d1 - std;
            ((phi * d1).norm_cdf(), (phi * d2).norm_cdf())
        }
    }
    #[inline]
    fn ir_state_idx(&self, ccy_idx: usize) -> usize {
        self.cam.ir_state_idx(ccy_idx)
    }
    #[inline]
    fn fx_state_idx(&self, fx_idx: usize) -> usize {
        self.cam.fx_state_idx(fx_idx)
    }
    #[inline]
    fn inf_state_indices(&self, inf_idx: usize) -> (usize, usize) {
        self.cam.inf_state_indices(inf_idx)
    }
    #[inline]
    fn inf_currency_idx(&self, inf_idx: usize) -> usize {
        self.cam.inf[inf_idx].currency_idx()
    }
    #[inline]
    fn cr_state_indices(&self, cr_idx: usize) -> (usize, usize) {
        self.cam.cr_state_indices(cr_idx)
    }
    #[inline]
    fn ir_h(&self, ccy_idx: usize, t: f64) -> T {
        self.cam.ir[ccy_idx].h(t)
    }
    #[inline]
    fn inf_h(&self, inf_idx: usize, t: f64) -> T {
        self.cam.inf[inf_idx].h(t)
    }
    #[inline]
    fn cr_h(&self, cr_idx: usize, t: f64) -> T {
        self.cam.cr[cr_idx].h(t)
    }
    #[inline]
    fn discount_bond(&self, ccy_idx: usize, t: f64, mat: f64, z: T) -> T {
        self.cam.ir[ccy_idx].discount_bond(&self.curves[ccy_idx], t, mat, z)
    }
    #[inline]
    fn fx_spot(&self, state: &[T], ccy_idx: usize) -> T {
        if ccy_idx == 0 {
            T::one()
        } else {
            state[self.cam.fx_state_idx(ccy_idx - 1)].exp()
        }
    }
}

impl GradPricingOps for SimdPricingCtx<'_> {
    type S = TapeVar8;
    #[inline]
    fn zero(&self) -> TapeVar8 {
        TapeVar8::zero()
    }
    #[inline]
    fn one(&self) -> TapeVar8 {
        TapeVar8::one()
    }
    #[inline]
    fn scalar(&self, v: f64) -> TapeVar8 {
        TapeVar8::from_f64(v)
    }
    #[inline]
    fn scale(&self, x: TapeVar8, c: f64) -> TapeVar8 {
        x * c
    }
    #[inline]
    fn add_f64(&self, x: TapeVar8, c: f64) -> TapeVar8 {
        x + c
    }
    #[inline]
    fn exp(&self, x: TapeVar8) -> TapeVar8 {
        TapeVar8::exp(x)
    }
    #[inline]
    fn black_option_n1_n2(
        &self,
        fwd: TapeVar8,
        strike: f64,
        std: TapeVar8,
        is_call: bool,
    ) -> (TapeVar8, TapeVar8) {
        let phi = if is_call { 1.0 } else { -1.0 };
        if std.val.to_array()[0] <= 1e-12 {
            let fwd_arr = fwd.val.to_array();
            let itm_arr = std::array::from_fn(|l| {
                if (fwd_arr[l] > strike) == is_call {
                    1.0
                } else {
                    0.0
                }
            });
            let itm = TapeVar8::from_array(itm_arr);
            (itm, itm)
        } else {
            let d1 = ((fwd / strike).ln() + std * std * 0.5) / std;
            let d2 = d1 - std;
            ((d1 * phi).norm_cdf(), (d2 * phi).norm_cdf())
        }
    }
    #[inline]
    fn ir_state_idx(&self, ccy_idx: usize) -> usize {
        self.cam.ir_state_idx(ccy_idx)
    }
    #[inline]
    fn fx_state_idx(&self, fx_idx: usize) -> usize {
        self.cam.fx_state_idx(fx_idx)
    }
    #[inline]
    fn inf_state_indices(&self, inf_idx: usize) -> (usize, usize) {
        self.cam.inf_state_indices(inf_idx)
    }
    #[inline]
    fn inf_currency_idx(&self, inf_idx: usize) -> usize {
        self.cam.inf[inf_idx].currency_idx()
    }
    #[inline]
    fn cr_state_indices(&self, cr_idx: usize) -> (usize, usize) {
        self.cam.cr_state_indices(cr_idx)
    }
    #[inline]
    fn ir_h(&self, ccy_idx: usize, t: f64) -> TapeVar8 {
        TapeVar8::from_f64(self.cam.ir[ccy_idx].h(t))
    }
    #[inline]
    fn inf_h(&self, inf_idx: usize, t: f64) -> TapeVar8 {
        TapeVar8::from_f64(self.cam.inf[inf_idx].h(t))
    }
    #[inline]
    fn cr_h(&self, cr_idx: usize, t: f64) -> TapeVar8 {
        TapeVar8::from_f64(self.cam.cr[cr_idx].h(t))
    }
    #[inline]
    fn discount_bond(&self, ccy_idx: usize, t: f64, mat: f64, z: TapeVar8) -> TapeVar8 {
        SimdPricingCtx::discount_bond(self, ccy_idx, t, mat, z)
    }
    #[inline]
    fn fx_spot(&self, state: &[TapeVar8], ccy_idx: usize) -> TapeVar8 {
        SimdPricingCtx::fx_spot(self, state, ccy_idx)
    }
}

trait ResetSink<S> {
    fn push_reset(&mut self, reset_time: f64, state_idx: usize, deriv: S);
}

struct ScalarResetSink<'a, T: Real> {
    out: &'a mut Vec<TradeResetDeriv<T>>,
    trade_idx: usize,
    berm_ex: Option<(usize, usize)>,
}

impl<T: Real> ResetSink<T> for ScalarResetSink<'_, T> {
    #[inline]
    fn push_reset(&mut self, reset_time: f64, state_idx: usize, deriv: T) {
        self.out.push(TradeResetDeriv {
            trade_idx: self.trade_idx,
            reset_time,
            state_idx,
            deriv,
            berm_ex: self.berm_ex,
        });
    }
}

impl ResetSink<TapeVar8> for Vec<TapeVar8> {
    #[inline]
    fn push_reset(&mut self, _reset_time: f64, _state_idx: usize, deriv: TapeVar8) {
        self.push(deriv);
    }
}

type LegGradWithReset<S> = (S, S, Option<(f64, S)>);

#[allow(clippy::too_many_arguments)]
fn floating_leg_pv_and_grad_generic<P: GradPricingOps>(
    ctx: &P,
    ccy_idx: usize,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    spread: f64,
    t_m: f64,
    z_now: P::S,
    mut z_at_reset: impl FnMut(f64) -> Option<P::S>,
) -> LegGradWithReset<P::S> {
    let Some(first_idx) = payment_times.iter().position(|&tp| tp > t_m + time_tol(tp)) else {
        return (ctx.zero(), ctx.zero(), None);
    };
    let s_first = if first_idx == 0 {
        start_time
    } else {
        payment_times[first_idx - 1]
    };
    let t_first = payment_times[first_idx];
    let Some(&t_last) = payment_times.last() else {
        return (ctx.zero(), ctx.zero(), None);
    };
    let h_tm = ctx.ir_h(ccy_idx, t_m);

    let p_last = ctx.discount_bond(ccy_idx, t_m, t_last, z_now);
    let dp_last = -(ctx.ir_h(ccy_idx, t_last) - h_tm) * p_last;

    let (head, d_head_curr, reset_opt) = if s_first >= t_m - time_tol(t_m) {
        let ts = s_first.max(t_m);
        let h = ctx.discount_bond(ccy_idx, t_m, ts, z_now);
        (h, -(ctx.ir_h(ccy_idx, ts) - h_tm) * h, None)
    } else {
        let z_r = z_at_reset(s_first).unwrap_or(z_now);
        let p_r = ctx.discount_bond(ccy_idx, s_first, t_first, z_r);
        let h = ctx.discount_bond(ccy_idx, t_m, t_first, z_now) / p_r;
        let dh_curr = -(ctx.ir_h(ccy_idx, t_first) - h_tm) * h;
        let dh_reset = (ctx.ir_h(ccy_idx, t_first) - ctx.ir_h(ccy_idx, s_first)) * h;
        (h, dh_curr, Some((s_first, dh_reset)))
    };

    let mut pv = head - p_last;
    let mut dpv = d_head_curr - dp_last;
    if spread != 0.0 {
        for j in first_idx..payment_times.len() {
            let tp = payment_times[j];
            let pj = ctx.discount_bond(ccy_idx, t_m, tp, z_now);
            let coeff = spread * accruals[j];
            pv += ctx.scale(pj, coeff);
            dpv -= ctx.scale((ctx.ir_h(ccy_idx, tp) - h_tm) * pj, coeff);
        }
    }
    (pv, dpv, reset_opt)
}

#[allow(clippy::too_many_arguments)]
fn fixed_leg_pv_and_grad_generic<P: GradPricingOps>(
    ctx: &P,
    ccy_idx: usize,
    payment_times: &[f64],
    accruals: &[f64],
    fixed_rate: f64,
    t_m: f64,
    z_now: P::S,
) -> (P::S, P::S) {
    let h_tm = ctx.ir_h(ccy_idx, t_m);
    let (mut pv, mut dpv) = (ctx.zero(), ctx.zero());
    for (&tp, &tau) in payment_times.iter().zip(accruals) {
        if tp > t_m + time_tol(tp) {
            let pj = ctx.discount_bond(ccy_idx, t_m, tp, z_now);
            let w = fixed_rate * tau;
            pv += ctx.scale(pj, w);
            dpv -= ctx.scale((ctx.ir_h(ccy_idx, tp) - h_tm) * pj, w);
        }
    }
    (pv, dpv)
}

#[allow(clippy::too_many_arguments)]
fn xccy_leg_pv_and_grad_generic<P: GradPricingOps>(
    ctx: &P,
    ccy_idx: usize,
    notional: f64,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    leg: XccyLegKind<f64>,
    ex_init: bool,
    ex_final: bool,
    t_m: f64,
    z_now: P::S,
    z_at_reset: impl FnMut(f64) -> Option<P::S>,
) -> LegGradWithReset<P::S> {
    let Some(&t_last) = payment_times.last() else {
        return (ctx.zero(), ctx.zero(), None);
    };
    if t_m >= t_last - time_tol(t_last) {
        return (ctx.zero(), ctx.zero(), None);
    }
    let h_tm = ctx.ir_h(ccy_idx, t_m);
    let (mut pv, mut dpv, mut rst) = match leg {
        XccyLegKind::Fixed { rate } => {
            let (p, dp) = fixed_leg_pv_and_grad_generic(
                ctx,
                ccy_idx,
                payment_times,
                accruals,
                rate,
                t_m,
                z_now,
            );
            (p, dp, None)
        }
        XccyLegKind::Floating { spread } => floating_leg_pv_and_grad_generic(
            ctx,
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
        let pl = ctx.discount_bond(ccy_idx, t_m, t_last, z_now);
        pv += pl;
        dpv -= (ctx.ir_h(ccy_idx, t_last) - h_tm) * pl;
    }
    if ex_init && t_m < start_time - time_tol(start_time) {
        let ps = ctx.discount_bond(ccy_idx, t_m, start_time, z_now);
        pv -= ps;
        dpv += (ctx.ir_h(ccy_idx, start_time) - h_tm) * ps;
    }
    if let Some((_, ref mut dr)) = rst {
        *dr = ctx.scale(*dr, notional);
    }
    (ctx.scale(pv, notional), ctx.scale(dpv, notional), rst)
}

struct VanillaSwapGradParts<S> {
    zi: usize,
    dz: S,
    dfx: Option<(usize, S)>,
    dr: Option<(f64, S)>,
}

fn eval_vanilla_swap_parts<P: GradPricingOps>(
    ctx: &P,
    s: &crate::cam_amc_cube::CamVanillaSwap<f64>,
    t_m: f64,
    state: &[P::S],
    mut state_at_time: impl FnMut(usize, f64) -> Option<P::S>,
) -> Option<VanillaSwapGradParts<P::S>> {
    let &t_last = s.payment_times.last()?;
    if t_m >= t_last - time_tol(t_last) {
        return None;
    }
    let zi = ctx.ir_state_idx(s.ccy_idx);
    let z_c = state[zi];
    let (fl_pv, fl_dz, fl_rst) = floating_leg_pv_and_grad_generic(
        ctx,
        s.ccy_idx,
        s.start_time,
        &s.payment_times,
        &s.accruals,
        0.0,
        t_m,
        z_c,
        |ts| state_at_time(zi, ts),
    );
    let (fx_pv, fx_dz) = fixed_leg_pv_and_grad_generic(
        ctx,
        s.ccy_idx,
        &s.payment_times,
        &s.accruals,
        s.fixed_rate,
        t_m,
        z_c,
    );
    let sgn = if s.is_payer { s.notional } else { -s.notional };
    let s_fx = ctx.fx_spot(state, s.ccy_idx);
    let dz = ctx.scale((fl_dz - fx_dz) * s_fx, sgn);
    let dfx = (s.ccy_idx > 0).then(|| {
        (
            ctx.fx_state_idx(s.ccy_idx - 1),
            ctx.scale((fl_pv - fx_pv) * s_fx, sgn),
        )
    });
    let dr = fl_rst.map(|(rt, r)| (rt, ctx.scale(r * s_fx, sgn)));
    Some(VanillaSwapGradParts { zi, dz, dfx, dr })
}

/// Unified analytical state gradient $\nabla_{X_k} V_i(t_k, X_k)$ shared by `<T: Real>` and
/// 8-lane SIMD `TapeVar8`, guaranteeing identical reset-slot layout across scalar and SIMD paths.
#[allow(clippy::too_many_arguments)]
fn eval_trade_state_grad_generic<P: GradPricingOps>(
    ctx: &P,
    trade: &CgXvaTradeSpec,
    precomp: &TradePrecompEntry<P::S>,
    eval_idx: usize,
    t_m: f64,
    state: &[P::S],
    mut state_at_time: impl FnMut(usize, f64) -> Option<P::S>,
    grad_out: &mut [P::S],
    resets: &mut impl ResetSink<P::S>,
) {
    match (trade, precomp) {
        (CgXvaTradeSpec::VanillaSwap(s), _) => {
            if let Some(g) = eval_vanilla_swap_parts(ctx, s, t_m, state, state_at_time) {
                grad_out[g.zi] += g.dz;
                if let Some((fx_i, g_fx)) = g.dfx {
                    grad_out[fx_i] += g_fx;
                }
                if let Some((rt, r)) = g.dr {
                    resets.push_reset(rt, g.zi, r);
                }
            }
        }
        (CgXvaTradeSpec::FxForward(f), _) => {
            if t_m >= f.maturity - time_tol(f.maturity) {
                return;
            }
            let z0_i = ctx.ir_state_idx(0);
            let zf_i = ctx.ir_state_idx(f.foreign_ccy_idx);
            let fx_i = ctx.fx_state_idx(f.foreign_ccy_idx - 1);
            let s_fx = ctx.exp(state[fx_i]);
            let p0 = ctx.discount_bond(0, t_m, f.maturity, state[z0_i]);
            let pf = ctx.discount_bond(f.foreign_ccy_idx, t_m, f.maturity, state[zf_i]);
            let sgn = if f.receive_foreign { 1.0 } else { -1.0 };
            let f_leg = ctx.scale(s_fx * pf, sgn * f.foreign_notional);
            let d_leg = ctx.scale(p0, sgn * f.domestic_notional);
            grad_out[fx_i] += f_leg;
            grad_out[zf_i] -= (ctx.ir_h(f.foreign_ccy_idx, f.maturity)
                - ctx.ir_h(f.foreign_ccy_idx, t_m))
                * f_leg;
            grad_out[z0_i] += (ctx.ir_h(0, f.maturity) - ctx.ir_h(0, t_m)) * d_leg;
        }
        (CgXvaTradeSpec::ConstNotionalXccy(x), _) => {
            let z0_i = ctx.ir_state_idx(0);
            let zf_i = ctx.ir_state_idx(x.foreign_ccy_idx);
            let fx_i = ctx.fx_state_idx(x.foreign_ccy_idx - 1);
            let s_fx = ctx.exp(state[fx_i]);
            let (_, dom_dz, dom_rst) = xccy_leg_pv_and_grad_generic(
                ctx,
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
            let (for_pv, for_dz, for_rst) = xccy_leg_pv_and_grad_generic(
                ctx,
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
            grad_out[fx_i] += ctx.scale(s_fx * for_pv, sgn);
            grad_out[zf_i] += ctx.scale(s_fx * for_dz, sgn);
            grad_out[z0_i] -= ctx.scale(dom_dz, sgn);
            if let Some((rt, dr)) = dom_rst {
                resets.push_reset(rt, z0_i, ctx.scale(dr, -sgn));
            }
            if let Some((rt, dr)) = for_rst {
                resets.push_reset(rt, zf_i, ctx.scale(s_fx * dr, sgn));
            }
        }
        (CgXvaTradeSpec::FxOption(opt), TradePrecompEntry::FxOption { std_per_eval }) => {
            if t_m >= opt.expiry - time_tol(opt.expiry) {
                return;
            }
            let Some(std) = std_per_eval[eval_idx] else {
                return;
            };
            let z0_i = ctx.ir_state_idx(0);
            let zf_i = ctx.ir_state_idx(opt.foreign_ccy_idx);
            let fx_i = ctx.fx_state_idx(opt.foreign_ccy_idx - 1);
            let s_fx = ctx.exp(state[fx_i]);
            let p0 = ctx.discount_bond(0, t_m, opt.expiry, state[z0_i]);
            let pf = ctx.discount_bond(opt.foreign_ccy_idx, t_m, opt.expiry, state[zf_i]);
            let fwd = s_fx * pf / p0;
            let phi = if opt.is_call { 1.0 } else { -1.0 };
            let sgn = if opt.is_long {
                opt.foreign_notional
            } else {
                -opt.foreign_notional
            };
            let (n1, n2) = ctx.black_option_n1_n2(fwd, opt.strike, std, opt.is_call);
            // Exact Black-76 envelope derivatives: V = sgn * phi * (S_fx * P_f * N1 - K * P_0 * N2)
            let d_fx = ctx.scale(s_fx * pf * n1, sgn * phi);
            grad_out[fx_i] += d_fx;
            grad_out[zf_i] -= (ctx.ir_h(opt.foreign_ccy_idx, opt.expiry)
                - ctx.ir_h(opt.foreign_ccy_idx, t_m))
                * d_fx;
            grad_out[z0_i] += ctx.scale(
                (ctx.ir_h(0, opt.expiry) - ctx.ir_h(0, t_m)) * p0 * n2,
                sgn * phi * opt.strike,
            );
        }
        (CgXvaTradeSpec::MtmResetXccy(x), TradePrecompEntry::MtmResetXccy { conv_per_eval }) => {
            let Some(&t_last) = x.payment_times.last() else {
                return;
            };
            if t_m >= t_last - time_tol(t_last) {
                return;
            }
            let f_ccy = x.foreign_ccy_idx;
            let z0_i = ctx.ir_state_idx(0);
            let zf_i = ctx.ir_state_idx(f_ccy);
            let fx_i = ctx.fx_state_idx(f_ccy - 1);
            let s_fx = ctx.exp(state[fx_i]);
            let sgn = if x.receive_foreign_leg { 1.0 } else { -1.0 };
            let (for_pv, for_dz, for_rst) = xccy_leg_pv_and_grad_generic(
                ctx,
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
            grad_out[fx_i] += ctx.scale(s_fx * for_pv, sgn);
            grad_out[zf_i] += ctx.scale(s_fx * for_dz, sgn);
            if let Some((rt, dr)) = for_rst {
                resets.push_reset(rt, zf_i, ctx.scale(s_fx * dr, sgn));
            }
            // Domestic FX-resetting leg gradient.
            let h0_tm = ctx.ir_h(0, t_m);
            let hf_tm = ctx.ir_h(f_ccy, t_m);
            let nf = x.foreign_notional;
            let conv = &conv_per_eval[eval_idx];
            if x.exchange_initial_notional && t_m < x.start_time - time_tol(x.start_time) {
                let pf_s = ctx.discount_bond(f_ccy, t_m, x.start_time, state[zf_i]);
                let term = ctx.scale(s_fx * pf_s, nf * sgn);
                grad_out[fx_i] += term;
                grad_out[zf_i] -= (ctx.ir_h(f_ccy, x.start_time) - hf_tm) * term;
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
                    let fx_s = state_at_time(fx_i, s_j).map_or(s_fx, |xv| ctx.exp(xv));
                    let p0_tj = ctx.discount_bond(0, t_m, t_j, state[z0_i]);
                    let (mult, dr_z0s) = match x.domestic_leg {
                        XccyLegKind::Fixed { rate } => {
                            let pr = if x.exchange_final_notional { 1.0 } else { 0.0 };
                            (ctx.scalar(rate * tau_j + pr), None)
                        }
                        XccyLegKind::Floating { spread } => {
                            let p0_st = ctx.discount_bond(0, s_j, t_j, z0_s);
                            let inv_p = ctx.one() / p0_st;
                            let ex = if x.exchange_final_notional { 0.0 } else { -1.0 };
                            // Always emit a reset slot for a floating domestic reset (0 when h(t_j) == h(s_j)).
                            (
                                ctx.add_f64(inv_p, spread * tau_j + ex),
                                Some((ctx.ir_h(0, t_j) - ctx.ir_h(0, s_j)) * inv_p),
                            )
                        }
                    };
                    let term = ctx.scale(fx_s * mult * p0_tj, nf);
                    grad_out[z0_i] += ctx.scale((ctx.ir_h(0, t_j) - h0_tm) * term, sgn);
                    resets.push_reset(s_j, fx_i, ctx.scale(term, -sgn));
                    if let Some(dr) = dr_z0s {
                        resets.push_reset(s_j, z0_i, ctx.scale(fx_s * dr * p0_tj, -sgn * nf));
                    }
                } else {
                    let pf_sj = ctx.discount_bond(f_ccy, t_m, s_j, state[zf_i]);
                    let p0_sj = ctx.discount_bond(0, t_m, s_j, state[z0_i]);
                    let p0_tj = ctx.discount_bond(0, t_m, t_j, state[z0_i]);
                    let a_j = s_fx * pf_sj * (p0_tj / p0_sj) * conv[j];
                    let add_a = |c_a: f64, g: &mut [P::S]| {
                        let t_a = ctx.scale(a_j, nf * c_a * sgn);
                        g[fx_i] -= t_a;
                        g[zf_i] += (ctx.ir_h(f_ccy, s_j) - hf_tm) * t_a;
                        g[z0_i] += (ctx.ir_h(0, t_j) - ctx.ir_h(0, s_j)) * t_a;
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
                            let f_t = ctx.scale(s_fx * pf_sj, nf * sgn);
                            grad_out[fx_i] -= f_t;
                            grad_out[zf_i] += (ctx.ir_h(f_ccy, s_j) - hf_tm) * f_t;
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
                    let pf_tj = ctx.discount_bond(f_ccy, t_m, t_j, state[zf_i]);
                    let term = ctx.scale(s_fx * pf_tj, nf * sgn);
                    grad_out[fx_i] += term;
                    grad_out[zf_i] -= (ctx.ir_h(f_ccy, t_j) - hf_tm) * term;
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
            let ccy = ctx.inf_currency_idx(z.inf_idx);
            let (zi, yi) = ctx.inf_state_indices(z.inf_idx);
            let zc_i = ctx.ir_state_idx(ccy);
            let nom = ctx.discount_bond(ccy, t_m, z.maturity, state[zc_i]);
            let h_it = ctx.inf_h(z.inf_idx, z.maturity);
            let cpi_b =
                *g0 * ctx.exp(h_it * state[zi] - state[yi] + delta_v_per_eval[eval_idx]) * nom;
            let ff = ((1.0 + z.fixed_rate).ln() * z.fixed_term_years).exp();
            let fix_b = ctx.scale(nom, ff);
            let sgn = if z.receive_inflation {
                z.notional
            } else {
                -z.notional
            };
            let s_fx = ctx.fx_spot(state, ccy);
            let v_ccy = ctx.scale(cpi_b - fix_b, sgn);
            grad_out[zc_i] -= (ctx.ir_h(ccy, z.maturity) - ctx.ir_h(ccy, t_m)) * v_ccy * s_fx;
            grad_out[zi] += ctx.scale(h_it * cpi_b * s_fx, sgn);
            grad_out[yi] -= ctx.scale(cpi_b * s_fx, sgn);
            if ccy > 0 {
                grad_out[ctx.fx_state_idx(ccy - 1)] += v_ccy * s_fx;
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
            let (zcr_i, ycr_i) = ctx.cr_state_indices(c.cr_idx);
            let zc_i = ctx.ir_state_idx(ccy);
            let z_cr = state[zcr_i];
            let y_cr = state[ycr_i];
            let z_c = state[zc_i];
            let h_tm = ctx.ir_h(ccy, t_m);
            let lgd = 1.0 - c.recovery_rate;
            let sgn = if c.buy_protection {
                c.notional
            } else {
                -c.notional
            };
            let s_fx = ctx.fx_spot(state, ccy);
            let (mut v_ccy, mut dz_c, mut dz_cr, mut dy_cr) =
                (ctx.zero(), ctx.zero(), ctx.zero(), ctx.zero());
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
                let h_tj = ctx.cr_h(c.cr_idx, t_j);
                let q_pay =
                    s0_pay[j] * ctx.exp(-h_tj * z_cr + y_cr + dv_t_pay_per_eval[eval_idx][j]);
                let p_pay = ctx.discount_bond(ccy, t_m, t_j, z_c);
                let coup = ctx.scale(q_pay * p_pay, c.spread * tau_j);
                v_ccy -= coup;
                dz_c += (ctx.ir_h(ccy, t_j) - h_tm) * coup;
                dz_cr += h_tj * coup;
                dy_cr -= coup;

                if t_m < m_j - time_tol(m_j) {
                    let h_sj = ctx.cr_h(c.cr_idx, s_j);
                    let p_mid = ctx.discount_bond(ccy, t_m, m_j, z_c);
                    let net_c = lgd - 0.5 * c.spread * tau_j;
                    let q_end =
                        s0_pay[j] * ctx.exp(-h_tj * z_cr + y_cr + dv_t_mid_per_eval[eval_idx][j]);
                    let t_end = ctx.scale(q_end * p_mid, net_c);
                    let q_start = if s_j <= t_m + time_tol(t_m) {
                        let zs = state_at_time(zcr_i, s_j).unwrap_or(z_cr);
                        let ys = state_at_time(ycr_i, s_j).unwrap_or(y_cr);
                        let qs = s0_start[j] * ctx.exp(-h_sj * zs + ys + dv_s_at_start[j]);
                        let t_s = ctx.scale(qs * p_mid, net_c);
                        resets.push_reset(s_j, zcr_i, ctx.scale(h_sj * t_s * s_fx, -sgn));
                        resets.push_reset(s_j, ycr_i, ctx.scale(t_s * s_fx, sgn));
                        qs
                    } else {
                        let qs =
                            s0_start[j] * ctx.exp(-h_sj * z_cr + y_cr + dv_s_per_eval[eval_idx][j]);
                        let t_s = ctx.scale(qs * p_mid, net_c);
                        dz_cr -= h_sj * t_s;
                        dy_cr += t_s;
                        qs
                    };
                    let t_net = ctx.scale((q_start - q_end) * p_mid, net_c);
                    v_ccy += t_net;
                    dz_c -= (ctx.ir_h(ccy, m_j) - h_tm) * t_net;
                    dz_cr += h_tj * t_end;
                    dy_cr -= t_end;
                }
            }
            grad_out[zc_i] += ctx.scale(dz_c * s_fx, sgn);
            grad_out[zcr_i] += ctx.scale(dz_cr * s_fx, sgn);
            grad_out[ycr_i] += ctx.scale(dy_cr * s_fx, sgn);
            if ccy > 0 {
                grad_out[ctx.fx_state_idx(ccy - 1)] += ctx.scale(v_ccy * s_fx, sgn);
            }
        }
        _ => {}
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
    state_at_time: impl FnMut(usize, f64) -> Option<T>,
    trade_idx: usize,
    grad_out: &mut [T],
    resets_out: &mut Vec<TradeResetDeriv<T>>,
) {
    let ctx = ScalarGradCtx { cam, curves };
    let mut sink = ScalarResetSink {
        out: resets_out,
        trade_idx,
        berm_ex: None,
    };
    eval_trade_state_grad_generic(
        &ctx,
        trade,
        precomp,
        eval_idx,
        t_m,
        state,
        state_at_time,
        grad_out,
        &mut sink,
    );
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
            let ctx = ScalarGradCtx { cam, curves };
            if let Some(g) =
                eval_vanilla_swap_parts(&ctx, &pol.ex_swaps[j_star], t_m, state, state_at_time)
            {
                grad_out[g.zi] += g.dz;
                if let Some((fx_i, g_fx)) = g.dfx {
                    grad_out[fx_i] += g_fx;
                }
                if let Some((rt, r)) = g.dr {
                    resets_out.push(TradeResetDeriv {
                        trade_idx: pol.trade_idx,
                        reset_time: rt,
                        state_idx: g.zi,
                        deriv: r,
                        berm_ex: Some((berm_idx, j_star)),
                    });
                }
            }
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
// 3. Pathwise CVA Differential Labels `(Y, Z, CS)` & Shared State-Grad Sweep
// ===========================================================================

/// Generic `<T: Real>` smooth-MTA derivative $\theta(d) = \partial (g(d) d) / \partial d$
/// preserving exact AD sensitivities wrt both `d` and `mta_call` / `mta_post` when
/// `csa.mta_smooth_eps > 0`.
#[inline]
pub(crate) fn eval_mta_theta_generic<T: Real>(delta: T, csa: &CgXvaCsaSpec<T>) -> T {
    let (mta, abs_d) = if delta.val() >= 0.0 {
        (csa.mta_call, delta)
    } else {
        (csa.mta_post, -delta)
    };
    if mta.val() == 0.0 {
        return T::one();
    }
    if csa.mta_smooth_eps == 0.0 {
        return if abs_d.val() >= mta.val() {
            T::one()
        } else {
            T::zero()
        };
    }
    let km = T::from_f64(4.0) * mta;
    let eps_t = T::from_f64(csa.mta_smooth_eps);
    let eps_eff = km * eps_t / (km * km + eps_t * eps_t).sqrt();
    let u = (abs_d - mta) / eps_eff;
    if u.val() <= 0.0 {
        T::zero()
    } else if u.val() >= 1.0 {
        T::one()
    } else {
        let u2 = u * u;
        let om = T::one() - u;
        let g = u2 * u * (T::from_f64(10.0) - T::from_f64(15.0) * u + T::from_f64(6.0) * u2);
        let dg = T::from_f64(30.0) * u2 * om * om;
        g + abs_d * dg / eps_eff
    }
}

/// Exact partial derivatives `(d_theta / d_delta, d_theta / d_mta, is_call)` of
/// [`eval_mta_theta_generic`] for Pass-1 SIMD reverse-mode unfolding.
#[inline]
pub(crate) fn mta_theta_partials<T: Real>(delta: f64, csa: &CgXvaCsaSpec<T>) -> (f64, f64, bool) {
    let ic = delta >= 0.0;
    let (mta, abs_d, sgn) = if ic {
        (csa.mta_call.val(), delta, 1.0)
    } else {
        (csa.mta_post.val(), -delta, -1.0)
    };
    if mta == 0.0 || csa.mta_smooth_eps == 0.0 {
        return (0.0, 0.0, ic);
    }
    let eps = csa.mta_smooth_eps;
    let km = 4.0 * mta;
    let r2 = km * km + eps * eps;
    let r = r2.sqrt();
    let eps_eff = km * eps / r;
    let inv_eps = 1.0 / eps_eff;
    let u = (abs_d - mta) * inv_eps;
    if u <= 0.0 || u >= 1.0 {
        return (0.0, 0.0, ic);
    }
    let om = 1.0 - u;
    let dg = 30.0 * u * u * om * om;
    let d2g = 60.0 * u * om * (1.0 - 2.0 * u);
    let a_inv = abs_d * inv_eps;
    let dth_dd = sgn * inv_eps * (2.0 * dg + a_inv * d2g);
    let d_eps_dm = 4.0 * (eps * eps * eps) / (r2 * r);
    let du_dm = -(1.0 + u * d_eps_dm) * inv_eps;
    let dth_dm = (dg + a_inv * d2g) * du_dm - a_inv * dg * inv_eps * d_eps_dm;
    (dth_dd, dth_dm, ic)
}

/// Forward state-gradient propagation `(grad_v, grad_c, grad_e)` over `k = start_k..nt`
/// shared by portfolio CVA labels, per-trade Euler labels, and Pass-1 SIMD AAD unfolding.
#[allow(clippy::too_many_arguments)]
pub(crate) fn propagate_cva_state_grads<T: Real>(
    cam: &CrossAssetModel<T>,
    has_csa: bool,
    csa_lag: usize,
    csa_th: &[T],
    csa_dv: &[f64],
    simple_csa_threshold: Option<f64>,
    v_all: &[T],
    j_cum_row: &[Vec<f64>],
    dv_dx_slice: &[T],
    dv_dx_base: usize,
    resets_all: &[Vec<TradeResetDeriv<T>>],
    trade_filter: Option<usize>,
    fx_ccy_of_state: &[Option<usize>],
    h0_t: &[f64],
    h0_now: f64,
    inf_jy_dyi: Option<(&[T], usize)>,
    t_now: f64,
    start_k: usize,
    nt: usize,
    np: usize,
    p: usize,
    dim: usize,
    grad_v: &mut [T],
    grad_c: &mut [T],
    grad_e: &mut [T],
) {
    let z0_i = cam.ir_state_idx(0);
    for k in start_k..nt {
        let idx_k = k * np + p;
        let j_mat = &j_cum_row[k];
        let dv_off = (dv_dx_base + idx_k) * dim;
        let dv_k = &dv_dx_slice[dv_off..dv_off + dim];
        for c in 0..dim {
            let mut s = T::zero();
            for r in 0..dim {
                let a = j_mat[r * dim + c];
                if a != 0.0 {
                    s += T::from_f64(a) * dv_k[r];
                }
            }
            grad_v[k * dim + c] = s;
        }
        if let Some((dyi_slice, dyi_base)) = inf_jy_dyi {
            grad_v[k * dim + z0_i] += T::from_f64(h0_t[k] - h0_now) * dyi_slice[dyi_base + idx_k];
        }
        for rst in &resets_all[idx_k] {
            if trade_filter.is_some_and(|ti| rst.trade_idx != ti) {
                continue;
            }
            let rtol = time_tol(rst.reset_time.max(t_now));
            if rst.reset_time >= t_now - rtol {
                grad_v[k * dim + rst.state_idx] += rst.deriv;
                if rst.reset_time > t_now + rtol
                    && let Some(f_ccy) = fx_ccy_of_state[rst.state_idx]
                {
                    let dh0 = cam.ir[0].h(rst.reset_time) - cam.ir[0].h(t_now);
                    let dhf = cam.ir[f_ccy].h(rst.reset_time) - cam.ir[f_ccy].h(t_now);
                    grad_v[k * dim + z0_i] += dh0 * rst.deriv;
                    grad_v[k * dim + cam.ir_state_idx(f_ccy)] -= dhf * rst.deriv;
                }
            }
        }
    }
    if has_csa {
        for k in start_k..nt {
            let idx_k = k * np + p;
            let th = csa_th[idx_k];
            let dv = T::from_f64(csa_dv[idx_k]);
            let om_th = T::one() - th;
            let has_prev = k > start_k;
            let has_lag = k >= csa_lag && (k - csa_lag) >= start_k;
            for d in 0..dim {
                let mut gc = T::zero();
                if has_prev {
                    gc += om_th * grad_c[(k - 1) * dim + d];
                }
                if has_lag {
                    gc += th * dv * grad_v[(k - csa_lag) * dim + d];
                }
                grad_c[k * dim + d] = gc;
                grad_e[k * dim + d] = grad_v[k * dim + d] - gc;
            }
        }
    } else if let Some(h) = simple_csa_threshold {
        for k in start_k..nt {
            let active = v_all[k * np + p].val().abs() <= h;
            for d in 0..dim {
                grad_e[k * dim + d] = if active {
                    grad_v[k * dim + d]
                } else {
                    T::zero()
                };
            }
        }
    } else {
        for k in start_k..nt {
            for d in 0..dim {
                grad_e[k * dim + d] = grad_v[k * dim + d];
            }
        }
    }
}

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
    let has_csa = options.csa.is_some();
    let simple_h = market.csa_threshold.map(|h| h.val());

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

    // Precompute generic `<T: Real>` CSA sensitivity weights per (k, p) preserving smooth-MTA AD lanes.
    let csa_lag = options.csa.as_ref().map_or(0, |c| c.mpor_steps);
    let mut csa_th = vec![T::zero(); if has_csa { nt * np } else { 0 }];
    let mut csa_dv = vec![0.0; if has_csa { nt * np } else { 0 }];
    if let Some(csa) = &options.csa {
        let c0 = eval_csa_target(t0_mtm, csa);
        for p in 0..np {
            let mut cp = c0;
            for k in 0..nt {
                let idx = k * np + p;
                let vl = if k >= csa_lag {
                    v_all[(k - csa_lag) * np + p]
                } else {
                    t0_mtm
                };
                let tgt = eval_csa_target(vl, csa);
                let d = tgt - cp;
                csa_th[idx] = eval_mta_theta_generic(d, csa);
                csa_dv[idx] = csa_partials(vl.val(), csa).0;
                cp = c_all[idx];
            }
        }
    }

    // For each eval step e in 0..=nt (e == 0 is t=0; e == m+1 is times[m]):
    let mut grad_v_e = vec![T::zero(); nt * dim];
    let mut grad_c_e = vec![T::zero(); nt * dim];
    let mut grad_e_e = vec![T::zero(); nt * dim];
    let mut grad_v_ti = vec![T::zero(); if want_euler { nt * dim } else { 0 }];
    let mut grad_c_ti = vec![T::zero(); if want_euler { nt * dim } else { 0 }];
    let mut grad_e_ti = vec![T::zero(); if want_euler { nt * dim } else { 0 }];
    let mut epi_by_k = vec![T::zero(); if want_euler { nt * total_tr } else { 0 }];
    let mut wwr_cpty_vec = vec![
        T::zero();
        if want_euler && options.wwr.cpty_cr_idx.is_some() {
            nt * dim
        } else {
            0
        }
    ];
    let mut wwr_own_vec = vec![
        0.0;
        if want_euler && options.wwr.own_cr_idx.is_some() {
            nt * dim
        } else {
            0
        }
    ];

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

            propagate_cva_state_grads(
                cam,
                has_csa,
                csa_lag,
                &csa_th,
                &csa_dv,
                simple_h,
                v_all,
                &j_cum[e],
                dv_dx_all,
                0,
                resets_all,
                None,
                &fx_ccy_of_state,
                &h0_t,
                h0_now,
                inf_jy_sim.map(|jy_s| (jy_s.dv_dyi_all.as_slice(), 0)),
                t_now,
                start_k,
                nt,
                np,
                p,
                dim,
                &mut grad_v_e,
                &mut grad_c_e,
                &mut grad_e_e,
            );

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
                        let wwr_c = sc_p * T::from_f64(h_p_d) - sc_c * T::from_f64(h_k_d);
                        g_u[d] += base * wwr_c;
                        if want_euler && e >= 1 {
                            wwr_cpty_vec[k * dim + d] = wwr_c;
                        }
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
                        if want_euler && e >= 1 {
                            wwr_own_vec[k * dim + d] = h_p_d;
                        }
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
                // 6. Optional InfJy annualized inflation-rate sensitivity.
                if let Some(jy_s) = inf_jy_sim {
                    let d_inf_k = jy_s.dv_dzr_neg_all[idx_k]
                        + T::from_f64(jy_s.h_r_exp[k] - hr_now) * jy_s.dv_dyi_all[idx_k];
                    jy_acc += wg * d_inf_k;
                }
                // Precompute Euler-exact per-trade positive exposure shares epi_{k,i} summing to ep.
                if want_euler && e >= 1 {
                    let mut sum_epi = T::zero();
                    for ti in 0..total_tr {
                        let v = dep * exp_tr[ti * nt * np + idx_k];
                        epi_by_k[k * total_tr + ti] = v;
                        sum_epi += v;
                    }
                    let rem = ep - sum_epi;
                    if rem.val().abs() > 1e-15 {
                        if sum_epi.val().abs() > EULER_ZERO_TOL {
                            let sc_ep = ep / sum_epi;
                            for ti in 0..total_tr {
                                epi_by_k[k * total_tr + ti] *= sc_ep;
                            }
                        } else {
                            let sum_abs: f64 = (0..total_tr)
                                .map(|ti| epi_by_k[k * total_tr + ti].val().abs())
                                .sum();
                            if sum_abs > EULER_ZERO_TOL {
                                for ti in 0..total_tr {
                                    let w = epi_by_k[k * total_tr + ti].val().abs() / sum_abs;
                                    epi_by_k[k * total_tr + ti] += rem * T::from_f64(w);
                                }
                            }
                        }
                    }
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

            // Per-trade Euler labels (for e >= 1): propagate per-trade linear CSA collateral
            // gradients and Euler-homogeneous WWR shares so sum_i z_{d,i} == z up to FP rounding
            // and zero-notional / matured trades remain identically 0.0.
            if want_euler && e >= 1 {
                let m = e - 1;
                let idx_m = m * np + p;
                for ti in 0..total_tr {
                    let jy_tr_opt = if ti >= n_base_tr {
                        inf_jy_sim
                            .map(|jy_s| (jy_s.dv_dyi_tr.as_slice(), (ti - n_base_tr) * nt * np))
                    } else {
                        None
                    };
                    propagate_cva_state_grads(
                        cam,
                        has_csa,
                        csa_lag,
                        &csa_th,
                        &csa_dv,
                        simple_h,
                        v_all,
                        &j_cum[e],
                        dv_dx_tr,
                        ti * nt * np,
                        resets_all,
                        Some(ti),
                        &fx_ccy_of_state,
                        &h0_t,
                        h0_now,
                        jy_tr_opt,
                        t_now,
                        start_k,
                        nt,
                        np,
                        p,
                        dim,
                        &mut grad_v_ti,
                        &mut grad_c_ti,
                        &mut grad_e_ti,
                    );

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
                        let epi = epi_by_k[k * total_tr + ti];
                        let (sc_p, sb_p) = if k == 0 {
                            (T::one(), T::one())
                        } else {
                            (sc[(k - 1) * np + p], sb[(k - 1) * np + p])
                        };
                        let (sc_c, n0_k) = (sc[idx_k], n0[idx_k]);
                        let w_k = lgdc * sb_p * (sc_p - sc_c) / n0_k;
                        let du_i = w_k * epi;
                        ui += du_i;
                        let wg = w_k * dep;
                        for d in 0..dim {
                            gi[d] += wg * grad_e_ti[k * dim + d];
                        }
                        gi[z0_i] -= du_i * T::from_f64(h0_t[k]);
                        if options.wwr.cpty_cr_idx.is_some() {
                            let base_i = lgdc * sb_p * epi / n0_k;
                            for d in 0..dim {
                                gi[d] += base_i * wwr_cpty_vec[k * dim + d];
                            }
                        }
                        if options.wwr.own_cr_idx.is_some() && k > 0 {
                            for d in 0..dim {
                                gi[d] += du_i * T::from_f64(wwr_own_vec[k * dim + d]);
                            }
                        }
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
                // Proportional FP-rounding reconciliation only (never smears onto zero-notional/matured trades).
                for d in 0..dim {
                    let mut sum_zd = T::zero();
                    let mut sum_abs_zd = 0.0_f64;
                    for ti in 0..total_tr {
                        let v = z_tr[((ti * nt + m) * np + p) * dim + d];
                        sum_zd += v;
                        sum_abs_zd += v.val().abs();
                    }
                    let target = z[idx_m * dim + d];
                    let rem = target - sum_zd;
                    if rem.val().abs() > 1e-15 {
                        if sum_zd.val().abs() > EULER_ZERO_TOL {
                            let scale = target / sum_zd;
                            for ti in 0..total_tr {
                                z_tr[((ti * nt + m) * np + p) * dim + d] *= scale;
                            }
                        } else if sum_abs_zd > EULER_ZERO_TOL {
                            for ti in 0..total_tr {
                                let w = z_tr[((ti * nt + m) * np + p) * dim + d].val().abs()
                                    / sum_abs_zd;
                                z_tr[((ti * nt + m) * np + p) * dim + d] += rem * T::from_f64(w);
                            }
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
// 4. 8-Lane SIMD (`TapeVar8`) Option Forward & Trade State Gradient Entry Points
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
                    eval_vanilla_swap_parts(pricing, swap_j, t_m, state, &mut state_at_time)
            {
                let cond_mask = TapeVar8::from_array(cond_arr);
                grad_out[g.zi] += cond_mask.select_ge_zero(g.dz, TapeVar8::zero());
                if let Some((fx_i, g_fx)) = g.dfx {
                    grad_out[fx_i] += cond_mask.select_ge_zero(g_fx, TapeVar8::zero());
                }
                if let (Some((_, r)), Some(si)) = (g.dr, slot_idx)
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
    state_at_time: impl FnMut(usize, f64) -> Option<TapeVar8>,
    grad_out: &mut [TapeVar8],
    resets_out: &mut Vec<TapeVar8>,
) {
    eval_trade_state_grad_generic(
        p,
        trade,
        &p.precomp.entries[ti],
        eval_idx,
        t_m,
        state,
        state_at_time,
        grad_out,
        resets_out,
    );
}
