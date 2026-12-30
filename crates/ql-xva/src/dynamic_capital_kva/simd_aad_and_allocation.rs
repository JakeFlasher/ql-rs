//! Pass-1 Reverse-Mode Adjoint Sweep (`FrozenSurrogate` & Exact Cholesky `FullRegressionVjp`)
//! and 8-Lane `ArenaTape<F64x8>` Prefix-Checkpointed SIMD AAD Engine for
//! [`crate::dynamic_capital_kva`].

use super::*;
use crate::cg_xva_checkpoint::{
    BermudanFoldedOmegas, CgXvaParPullback, fold_bermudan_cotangents_f64, lookup_state_at_time,
    try_pullback_cg_xva_gradients_to_par_quotes, validate_pullback,
};
use crate::cg_xva_extensions::{
    CgXvaSwaptionVegaParCurrencySpec, LinearizedScalar, TradeVolJacEntry, VolParamLayout,
    compute_prefix_vol_corr_jacobians_ext, try_convert_ir_par_swaption_vegas_ext,
};
use crate::cg_xva_sensi::fit_conditional_dim_regression_weighted_f64;
use crate::cg_xva_simd_aad::{
    CG_XVA_SIMD_LANES, ChunkSweepCtx, SimdChunkScratch, SimdPass2Prefix,
    collect_berm_exercise_seeds_simd, eval_berm_physical_simd_step,
    extract_extended_gradient_bundle_from_simd, propagate_chunk_metric,
};
use ql_ad::{CONST_IDX, F64x8, SimdAdjointAccumulator, SimdAdjointResult, SimdTapeScope, TapeVar8};

// ===========================================================================
// 1. Pass-1 Reverse-Mode Adjoint Cache & Exact Unfolding
// ===========================================================================

#[derive(Clone, Debug)]
pub(crate) struct SaccrNodeCache {
    pub(crate) d_ead_d_exp: f64,
    pub(crate) d_ead_d_addon: f64,
    pub(crate) d_em_d_exp: f64,
    pub(crate) d_em_d_addon: f64,
    pub(crate) d_rc_d_floor: f64,
    pub(crate) capped: bool,
    pub(crate) addon: AddonRisk<f64>,
    pub(crate) lev30_addon: Option<Box<AddonRisk<f64>>>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CapFloorNodeCache {
    pub(crate) d_kreq_d_rwa_model: f64,
    pub(crate) d_kreq_d_rwa_sa: f64,
    pub(crate) d_kreq_d_em_lr: f64,
    pub(crate) d_kreq_d_cet1: f64,
    pub(crate) d_kreq_d_floor: f64,
    pub(crate) d_kreq_d_lr_min: f64,
    pub(crate) ead: f64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct KvaRecStepCache {
    pub(crate) w_kva: Vec<f64>,
    pub(crate) coeffs: Vec<f64>,
    pub(crate) raw_cont: Vec<f64>,
    pub(crate) kva_cont: Vec<f64>,
    pub(crate) c_risk: Vec<f64>,
    pub(crate) d_cont_draw: Vec<f64>,
    pub(crate) d_crisk_dkreq: Vec<f64>,
    pub(crate) d_crisk_dcont: Vec<f64>,
}

pub(crate) type CsProjCacheStep = ([Vec<f64>; 5], [Vec<f64>; 5]);

pub(crate) struct Pass1ReverseCache {
    pub(crate) dts: Vec<f64>,
    pub(crate) c_all: Vec<f64>,
    pub(crate) cash_vm: Vec<f64>,
    pub(crate) exp_net: Vec<f64>,
    pub(crate) csa_th: Vec<f64>,
    pub(crate) csa_dmta: Vec<f64>,
    pub(crate) csa_vlag: Vec<f64>,
    pub(crate) csa_d: Vec<f64>,
    pub(crate) csa_dv: Vec<f64>,
    pub(crate) saccr_cache: Vec<SaccrNodeCache>,
    pub(crate) y_cva: Vec<f64>,
    pub(crate) z_cva: Vec<f64>,
    pub(crate) cs_labels: Vec<f64>,
    pub(crate) surr_fits: Vec<DiffSurrogateFit<f64>>,
    pub(crate) cs_proj_cache: Vec<CsProjCacheStep>,
    pub(crate) sa_cva_grad_cache: Vec<(Vec<f64>, Vec<f64>)>,
    pub(crate) ba_cva_cache: Vec<(f64, f64)>,
    pub(crate) cap_floor_cache: Vec<CapFloorNodeCache>,
    pub(crate) kva_rec_cache: Vec<KvaRecStepCache>,
    pub(crate) cva_hat_all: Vec<f64>,
    pub(crate) kva_res_all: Vec<f64>,
    pub(crate) legacy_addon_dfx: Vec<f64>,
}

#[derive(Clone, Debug)]
struct DynMetricCotangents {
    alpha_v: Vec<f64>,
    cf_cot: Vec<f64>,
    cf_date_cot: Vec<f64>,
    beta_n0: Vec<f64>,
    d_sc_path: Vec<f64>,
    d_sb_path: Vec<f64>,
    gamma_state: Vec<f64>,
    d_sc0: Vec<f64>,
    d_sb0: Vec<f64>,
    d_df0: Vec<f64>,
    alpha_t0: f64,
    d_borrow: f64,
    d_lend: f64,
    d_im: f64,
    d_fx_addon: Vec<f64>,
    /// Flattened `[nt * n_opt_obs][n_paths]` cotangent wrt option forwards for SA-CCR delta.
    bar_opt_fwd_flat: Vec<f64>,
    /// Flattened `[nt * dim][n_paths]` cotangent wrt `dv_dx_all` for `FullRegressionVjp`.
    bar_dv_dx_flat: Vec<f64>,
    /// Flattened `[n_reset_slots][n_paths]` cotangent wrt deterministic non-Bermudan resets.
    bar_reset_flat: Vec<f64>,
    /// Flattened `[n_berm_reset_slots][n_paths]` cotangent wrt post-exercise physical Bermudan resets.
    bar_berm_reset_flat: Vec<f64>,
    berm_ir: Vec<Vec<f64>>,
    csa: CgXvaCsaGradients,
    capital: DynamicCapitalParamGradients,
}

impl DynMetricCotangents {
    fn zeros(
        nt: usize,
        np: usize,
        dim: usize,
        n_fx: usize,
        n_opt: usize,
        n_reset_slots: usize,
        n_berm_reset_slots: usize,
    ) -> Self {
        let len = nt * np;
        Self {
            alpha_v: vec![0.0; len],
            cf_cot: vec![0.0; len],
            cf_date_cot: vec![0.0; len],
            beta_n0: vec![0.0; len],
            d_sc_path: vec![0.0; len],
            d_sb_path: vec![0.0; len],
            gamma_state: vec![0.0; len * dim],
            d_sc0: vec![0.0; nt],
            d_sb0: vec![0.0; nt],
            d_df0: vec![0.0; nt],
            alpha_t0: 0.0,
            d_borrow: 0.0,
            d_lend: 0.0,
            d_im: 0.0,
            d_fx_addon: vec![0.0; n_fx],
            bar_opt_fwd_flat: vec![0.0; nt * n_opt * np],
            bar_dv_dx_flat: vec![0.0; nt * dim * np],
            bar_reset_flat: vec![0.0; n_reset_slots * np],
            bar_berm_reset_flat: vec![0.0; n_berm_reset_slots * np],
            berm_ir: Vec::new(),
            csa: CgXvaCsaGradients::default(),
            capital: DynamicCapitalParamGradients::default(),
        }
    }
}

/// Reverse the same fixed-policy projection used by [`BermudanRisk`].
/// The value weights join the ordinary exercise sweep. The extra weights
/// multiply the differentiated exercise values in each SIMD tile.
fn fold_bermudan_risk(
    primal: &DynPrimalPathData<f64>,
    times: &[f64],
    cot: &mut DynMetricCotangents,
    omega: &mut [Vec<f64>],
) {
    if omega.is_empty() || cot.bar_dv_dx_flat.iter().all(|&x| x == 0.) {
        return;
    }
    let cam = &primal.cam;
    let dim = cam.state_dim();
    for (i, pol) in primal.berm_policies.iter().enumerate() {
        let np = pol.tau_star.len();
        let ccy = pol.ex_swaps[0].ccy_idx;
        let zi = cam.ir_state_idx(ccy);
        let fx = ccy.checked_sub(1).map(|f| cam.fx_state_idx(f));
        let mut ir_weights = vec![0.; np * pol.ex_times.len()];
        let mut bv = vec![0.; np];
        let mut bg = vec![0.; np];
        for (m, &t) in times.iter().enumerate() {
            let (Some(proj), Some(stops), Some(u)) = (
                &pol.exp_projections[m],
                &pol.exp_tail_stop[m],
                &pol.exp_u_hat[m],
            ) else {
                continue;
            };
            bv.fill(0.);
            bg.fill(0.);
            let sk = primal.grid.exp_to_sim[m];
            let h = cam.ir[ccy].h(t);
            for p in 0..np {
                if u[p] <= 0. || pol.tau_star[p].is_some_and(|j| pol.ex_sim_indices[j] <= sk) {
                    continue;
                }
                let seed = |d| cot.bar_dv_dx_flat[(m * dim + d) * np + p];
                let idx = m * np + p;
                let b_z = seed(zi);
                let b_v = b_z * h + fx.map_or(0., seed);
                cot.beta_n0[idx] += b_v * u[p] + b_z * primal.berm_risk[i].projected[idx];
                bv[p] = b_v * primal.n0[idx];
                bg[p] = b_z * primal.n0[idx];
            }
            for (p, (&j, (w, dw))) in stops
                .iter()
                .zip(proj.project(&bv).into_iter().zip(proj.project(&bg)))
                .enumerate()
            {
                if let Some(j) = j {
                    omega[i][j * np + p] += w;
                    ir_weights[j * np + p] += dw;
                }
            }
        }
        cot.berm_ir.push(ir_weights);
    }
}

/// Fixed deterministic non-Bermudan reset-derivative descriptor slot for Pass-2 SIMD tape seeding.
#[derive(Clone, Copy, Debug)]
struct ResetSlotDesc {
    cashflow: bool,
    m: usize,
    reset_time: f64,
    state_idx: usize,
}

/// Deterministic post-exercise physical Bermudan reset-derivative descriptor slot per `(m, berm_idx, ex_idx)`.
#[derive(Clone, Copy, Debug)]
struct BermResetSlotDesc {
    m: usize,
    berm_idx: usize,
    ex_idx: usize,
    reset_time: f64,
    state_idx: usize,
}

fn build_reset_slot_table(
    resets_all: &[Vec<TradeResetDeriv<f64>>],
    nt: usize,
    np: usize,
) -> Vec<ResetSlotDesc> {
    let mut slots = Vec::new();
    for m in 0..nt {
        let sample = &resets_all[m * np];
        for r in sample {
            if r.berm_ex.is_none() {
                slots.push(ResetSlotDesc {
                    m,
                    reset_time: r.reset_time,
                    cashflow: r.cashflow,
                    state_idx: r.state_idx,
                });
            }
        }
    }
    slots
}

fn build_berm_reset_slot_table(
    berm_policies: &[FittedBermudanPolicy],
    cam: &CrossAssetModel<f64>,
    times: &[f64],
    exp_to_sim: &[usize],
) -> Vec<BermResetSlotDesc> {
    let mut slots = Vec::new();
    if berm_policies.is_empty() {
        return slots;
    }
    for (m, (&t_m, &sim_k)) in times.iter().zip(exp_to_sim).enumerate() {
        for (berm_idx, pol) in berm_policies.iter().enumerate() {
            if !matches!(pol.settlement, BermudanSettlement::Physical) {
                continue;
            }
            for ex_idx in 0..pol.ex_times.len() {
                if pol.ex_sim_indices[ex_idx] > sim_k {
                    continue;
                }
                let swap_j = &pol.ex_swaps[ex_idx];
                if let Some(rt) = vanilla_swap_active_reset_time(swap_j, t_m) {
                    slots.push(BermResetSlotDesc {
                        m,
                        berm_idx,
                        ex_idx,
                        reset_time: rt,
                        state_idx: cam.ir_state_idx(swap_j.ccy_idx),
                    });
                }
            }
        }
    }
    slots
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetMetric {
    Cva,
    Kva,
    TotalXva,
}

struct Pass1RevCtx<'a> {
    config: &'a CgXvaConfig,
    market: &'a CgXvaMarketInputs<f64>,
    options: &'a DynamicCapitalKvaOptions<f64>,
    primal: &'a DynPrimalPathData<f64>,
    cache: &'a Pass1ReverseCache,
    reset_slots: &'a [ResetSlotDesc],
    berm_reset_slots: &'a [BermResetSlotDesc],
    times: &'a [f64],
}

/// Step Rev 7: Seed cotangents from XVA sums (CVA, DVA, Coupled FCA, FBA, ColVA, MVA, KVA).
#[allow(clippy::too_many_arguments)]
fn seed_xva_metric_cotangents(
    ctx: &Pass1RevCtx<'_>,
    metric: TargetMetric,
    bar_exp_net: &mut [f64],
    bar_c_all: &mut [f64],
    bar_c_risk: &mut [f64],
    bar_kva_res: &mut [f64],
    bar_cva_hat: &mut [f64],
    cot: &mut DynMetricCotangents,
) -> DynResult<()> {
    let (nt, np, dim) = (
        ctx.times.len(),
        ctx.config.n_paths,
        ctx.primal.cam.state_dim(),
    );
    let inv_p = 1.0 / np as f64;
    let spec = &ctx.options.capital;
    let mode = spec.smooth_mode;
    let has_csa = ctx.options.csa.is_some();
    let csa_sp = ctx.options.csa.as_ref().map_or(0.0, |c| c.csa_spread);
    let net_hurdle = spec.hurdle_rate - spec.capital_funding_spread;

    let (w_m_cva, w_m_dva, w_m_fca, w_m_fba, w_m_col, w_m_mva, w_m_kva) = match metric {
        TargetMetric::Cva => (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        TargetMetric::Kva => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        TargetMetric::TotalXva => (1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0),
    };

    for m in 0..nt {
        let dt = ctx.cache.dts[m];
        if dt <= 0.0 {
            continue;
        }
        let idt = inv_p * dt;
        for p in 0..np {
            let idx = m * np + p;
            let (exp, n0f, cvf) = (
                ctx.cache.exp_net[idx],
                ctx.primal.n0[idx],
                ctx.cache.c_all[idx],
            );
            let (in0, in02) = (1.0 / n0f, 1.0 / (n0f * n0f));
            let (scc, sbc) = (ctx.primal.sc[idx], ctx.primal.sb[idx]);
            let (scp, sbp) = if m == 0 {
                (1.0, 1.0)
            } else {
                (
                    ctx.primal.sc[(m - 1) * np + p],
                    ctx.primal.sb[(m - 1) * np + p],
                )
            };
            let (scsb, dsc, dsb) = (
                scc * sbc,
                ctx.primal.dc.at(m, idx),
                ctx.primal.db.at(m, idx),
            );
            let (ep, dep, _) = spos_mode(exp, mode);
            let (en, den, _) = spos_mode(-exp, mode);

            if w_m_cva != 0.0 {
                let s = w_m_cva * inv_p * ctx.market.lgd_counterparty;
                bar_exp_net[idx] += s * sbp * dsc * in0 * dep;
                cot.beta_n0[idx] -= s * sbp * dsc * ep * in02;
                cot.d_sc_path[idx] -= s * sbp * ep * in0;
                if m > 0 {
                    let pi = (m - 1) * np + p;
                    cot.d_sc_path[pi] += s * sbp * ep * in0;
                    cot.d_sb_path[pi] += s * dsc * ep * in0;
                }
            }
            if w_m_dva != 0.0 {
                let s = w_m_dva * inv_p * ctx.market.lgd_own;
                bar_exp_net[idx] -= s * scp * dsb * in0 * den;
                cot.beta_n0[idx] -= s * scp * dsb * en * in02;
                cot.d_sb_path[idx] -= s * scp * en * in0;
                if m > 0 {
                    let pi = (m - 1) * np + p;
                    cot.d_sb_path[pi] += s * scp * en * in0;
                    cot.d_sc_path[pi] += s * dsb * en * in0;
                }
            }
            if w_m_fca != 0.0 {
                let (cva_rp, dcva_rp, _) = spos_mode(ctx.cache.cva_hat_all[idx], mode);
                let (kva_rp, dkva_rp, _) = spos_mode(ctx.cache.kva_res_all[idx], mode);
                let e_fund = exp
                    - spec.fca_cva_deduction_weight * cva_rp
                    - spec.fca_kva_deduction_weight * kva_rp;
                let (efp, defp, _) = spos_mode(e_fund, mode);
                let wf = w_m_fca * idt * ctx.market.funding_borrow_spread;
                let bef = wf * scsb * in0 * defp;
                bar_exp_net[idx] += bef;
                bar_cva_hat[idx] -= bef * spec.fca_cva_deduction_weight * dcva_rp;
                bar_kva_res[idx] -= bef * spec.fca_kva_deduction_weight * dkva_rp;
                cot.capital.d_fca_cva_deduction_weight -= bef * cva_rp;
                cot.capital.d_fca_kva_deduction_weight -= bef * kva_rp;
                cot.d_borrow += w_m_fca * idt * scsb * efp * in0;
                cot.beta_n0[idx] -= wf * scsb * efp * in02;
                cot.d_sc_path[idx] += wf * sbc * efp * in0;
                cot.d_sb_path[idx] += wf * scc * efp * in0;
            }
            if w_m_fba != 0.0 {
                let wf = w_m_fba * idt * ctx.market.funding_lend_spread;
                bar_exp_net[idx] -= wf * scsb * in0 * den;
                cot.d_lend += w_m_fba * idt * scsb * en * in0;
                cot.beta_n0[idx] -= wf * scsb * en * in02;
                cot.d_sc_path[idx] += wf * sbc * en * in0;
                cot.d_sb_path[idx] += wf * scc * en * in0;
            }
            if w_m_col != 0.0 && has_csa {
                let wc = w_m_col * idt * csa_sp;
                bar_c_all[idx] += wc * scsb * in0;
                cot.csa.d_csa_spread += w_m_col * idt * scsb * cvf * in0;
                cot.beta_n0[idx] -= wc * scsb * cvf * in02;
                cot.d_sc_path[idx] += wc * sbc * cvf * in0;
                cot.d_sb_path[idx] += wc * scc * cvf * in0;
            }
            if w_m_kva != 0.0 {
                let cr = ctx.cache.kva_rec_cache[m].c_risk[p];
                let wk = w_m_kva * idt * net_hurdle;
                bar_c_risk[idx] += wk * scsb * in0;
                let dnh = w_m_kva * idt * scsb * cr * in0;
                cot.capital.d_hurdle_rate += dnh;
                cot.capital.d_capital_funding_spread -= dnh;
                cot.beta_n0[idx] -= wk * scsb * cr * in02;
                cot.d_sc_path[idx] += wk * sbc * cr * in0;
                cot.d_sb_path[idx] += wk * scc * cr * in0;
            }
        }

        if w_m_mva != 0.0 && ctx.config.mpor_years > 0.0 {
            let dsc = Q_99 * (ctx.config.mpor_years / dt).sqrt();
            let mut dv_buf = vec![0.0; np];
            let mut sw_buf = vec![0.0; np];
            for p in 0..np {
                let idx = m * np + p;
                let dv = ctx.primal.v_all[idx] + ctx.primal.cf_all[idx]
                    - if m == 0 {
                        ctx.primal.t0_mtm
                    } else {
                        ctx.primal.v_all[(m - 1) * np + p]
                    };
                dv_buf[p] = dv;
                sw_buf[p] = ctx.primal.sc[idx] * ctx.primal.sb[idx];
            }
            match ctx.config.dim_mode {
                MvaDimMode::UnconditionalGaussian => {
                    let (sig, scale) = center_dim_increments(&mut dv_buf, inv_p)?;
                    let dim_m = dsc * (sig * scale);
                    let sc0 = ctx.market.cpty_hazard.survival_probability(ctx.times[m]);
                    let sb0 = ctx.market.own_hazard.survival_probability(ctx.times[m]);
                    let df0 = ctx.primal.curves[0].discount_factor(ctx.times[m]);
                    let w0 = sc0 * sb0;
                    let cv_c = if ctx.options.wwr.is_active() {
                        (0..np)
                            .map(|p| (sw_buf[p] - w0) / ctx.primal.n0[m * np + p])
                            .sum::<f64>()
                            * inv_p
                    } else {
                        0.0
                    };
                    let ds = df0 * w0 + cv_c;
                    let bds = w_m_mva * ctx.market.im_funding_spread * dt * dim_m;
                    cot.d_im += w_m_mva * dt * ds * dim_m;
                    cot.d_df0[m] += bds * w0;
                    let in0_m = if ctx.options.wwr.is_active() {
                        (0..np)
                            .map(|p| 1.0 / ctx.primal.n0[m * np + p])
                            .sum::<f64>()
                            * inv_p
                    } else {
                        0.0
                    };
                    cot.d_sc0[m] += bds * (df0 - in0_m) * sb0;
                    cot.d_sb0[m] += bds * (df0 - in0_m) * sc0;
                    if ctx.options.wwr.is_active() {
                        for (p, &sw) in sw_buf.iter().enumerate() {
                            let idx = m * np + p;
                            let n0f = ctx.primal.n0[idx];
                            let i0 = inv_p / n0f;
                            cot.d_sc_path[idx] += bds * ctx.primal.sb[idx] * i0;
                            cot.d_sb_path[idx] += bds * ctx.primal.sc[idx] * i0;
                            cot.beta_n0[idx] -= bds * (sw - w0) * i0 / n0f;
                        }
                    }
                    if sig > 0.0 {
                        let mc =
                            w_m_mva * ctx.market.im_funding_spread * dt * ds * dsc * inv_p / sig;
                        let mg = dv_buf.iter().map(|&d| mc * d).sum::<f64>() * inv_p;
                        for (p, &d) in dv_buf.iter().enumerate() {
                            let g = mc * d - mg;
                            cot.alpha_v[m * np + p] += g;
                            cot.cf_cot[m * np + p] += g;
                            if m > 0 && ctx.primal.grid.exp_to_sim[m - 1] != 0 {
                                cot.alpha_v[(m - 1) * np + p] -= g;
                            } else {
                                cot.alpha_t0 -= g;
                            }
                        }
                    }
                }
                MvaDimMode::ConditionalRegression {
                    regression_degree: deg,
                    basis_kind: bk,
                    ridge_lambda: rl,
                } => {
                    let mw = w_m_mva * ctx.market.im_funding_spread * dt;
                    let st_sl = &ctx.primal.exp_states[m * np * dim..(m + 1) * np * dim];
                    let n0_sl = &ctx.primal.n0[m * np..(m + 1) * np];
                    let reg = fit_conditional_dim_regression_weighted_f64(
                        st_sl,
                        np,
                        dim,
                        &dv_buf,
                        None,
                        n0_sl,
                        Some(&sw_buf),
                        dsc,
                        mw,
                        deg,
                        bk,
                        rl,
                    )?;
                    cot.d_im += w_m_mva * dt * reg.disc_eim;
                    for p in 0..np {
                        let idx = m * np + p;
                        let g = reg.d_dv[p];
                        cot.alpha_v[idx] += g;
                        cot.cf_cot[idx] += g;
                        if m > 0 && ctx.primal.grid.exp_to_sim[m - 1] != 0 {
                            cot.alpha_v[(m - 1) * np + p] -= g;
                        } else {
                            cot.alpha_t0 -= g;
                        }
                        cot.beta_n0[idx] += reg.d_n0[p];
                        let id = reg.im_path[p] / n0_sl[p];
                        cot.d_sc_path[idx] += inv_p * mw * ctx.primal.sb[idx] * id;
                        cot.d_sb_path[idx] += inv_p * mw * ctx.primal.sc[idx] * id;
                    }
                    for i in 0..(np * dim) {
                        cot.gamma_state[m * np * dim + i] += reg.d_state[i];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Step Rev 6: Forward sweep (adjoint of backward Albanese–Crépey KVA recursion).
fn unfold_backward_kva_cotangents(
    ctx: &Pass1RevCtx<'_>,
    bar_c_risk: &mut [f64],
    bar_kva_res: &[f64],
    cot: &mut DynMetricCotangents,
) -> Vec<f64> {
    let (nt, np, dim) = (
        ctx.times.len(),
        ctx.config.n_paths,
        ctx.primal.cam.state_dim(),
    );
    let spec = &ctx.options.capital;
    let adj_mode = ctx.options.surrogate_adjoint_mode;
    let net_hurdle = spec.hurdle_rate - spec.capital_funding_spread;
    let gamma_fung = spec.fungible_reserve_fraction;

    let mut bar_k_req = vec![0.0; nt * np];
    let mut bar_running_tail = vec![0.0; np];

    for m in 0..nt {
        let dt = ctx.cache.dts[m];
        let kc_step = &ctx.cache.kva_rec_cache[m];
        let mut bar_raw_cont = vec![0.0; np];
        for p in 0..np {
            let idx = m * np + p;
            let brt = bar_running_tail[p];
            if brt != 0.0 && dt > 0.0 {
                let (scc, sbc, n0f, cr) = (
                    ctx.primal.sc[idx],
                    ctx.primal.sb[idx],
                    ctx.primal.n0[idx],
                    kc_step.c_risk[p],
                );
                let scsb = scc * sbc;
                let in0 = 1.0 / n0f;
                bar_c_risk[idx] += brt * net_hurdle * scsb * dt * in0;
                let dnh = brt * scsb * dt * cr * in0;
                cot.capital.d_hurdle_rate += dnh;
                cot.capital.d_capital_funding_spread -= dnh;
                cot.beta_n0[idx] -= brt * net_hurdle * scsb * dt * cr * in0 * in0;
                cot.d_sc_path[idx] += brt * net_hurdle * sbc * dt * cr * in0;
                cot.d_sb_path[idx] += brt * net_hurdle * scc * dt * cr * in0;
            }
            let bkr = bar_kva_res[idx];
            let mut bar_kc = bkr;
            if bkr != 0.0 {
                bar_c_risk[idx] += bkr * net_hurdle * dt;
                let dnh = bkr * kc_step.c_risk[p] * dt;
                cot.capital.d_hurdle_rate += dnh;
                cot.capital.d_capital_funding_spread -= dnh;
            }
            let bcr = bar_c_risk[idx];
            if bcr != 0.0 {
                bar_k_req[idx] += bcr * kc_step.d_crisk_dkreq[p];
                bar_kc += bcr * kc_step.d_crisk_dcont[p] * gamma_fung;
                cot.capital.d_fungible_reserve_fraction +=
                    bcr * kc_step.d_crisk_dcont[p] * kc_step.kva_cont[p];
            }
            bar_raw_cont[p] = bar_kc * kc_step.d_cont_draw[p];
        }

        if m + 1 < nt && bar_raw_cont.iter().any(|&x| x != 0.0) {
            let fit = &ctx.cache.surr_fits[m];
            let mut bar_w_kva = vec![0.0; np];
            vjp_primal_projection_f64(
                fit,
                np,
                dim,
                spec.surrogate.degree,
                &kc_step.w_kva,
                &kc_step.coeffs,
                &kc_step.raw_cont,
                adj_mode,
                &bar_raw_cont,
                &mut bar_w_kva,
                &mut cot.gamma_state[m * np * dim..(m + 1) * np * dim],
            );
            for p in 0..np {
                let bw = bar_w_kva[p];
                if bw == 0.0 {
                    continue;
                }
                let idx = m * np + p;
                let (scc, sbc, n0f) = (ctx.primal.sc[idx], ctx.primal.sb[idx], ctx.primal.n0[idx]);
                let den = scc * sbc;
                if den > 0. {
                    bar_running_tail[p] += conditional_amount(n0f, den)(bw);
                    let weighted = bw * kc_step.w_kva[p];
                    cot.beta_n0[idx] += weighted / n0f;
                    cot.d_sc_path[idx] -= weighted / scc;
                    cot.d_sb_path[idx] -= weighted / sbc;
                }
            }
        }
    }
    bar_k_req
}

/// Step Rev 5: Output Floor & Leverage Ratio -> `(bar_ead, bar_em_lr, bar_k_sa_cva, bar_k_ba_cva)`.
fn unfold_output_floor_cotangents(
    ctx: &Pass1RevCtx<'_>,
    bar_k_req: &[f64],
    cot: &mut DynMetricCotangents,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (nt, np) = (ctx.times.len(), ctx.config.n_paths);
    let spec = &ctx.options.capital;
    let mut bar_ead = vec![0.0; nt * np];
    let mut bar_em_lr = vec![0.0; nt * np];
    let mut bar_k_sa_cva = vec![0.0; nt * np];
    let mut bar_k_ba_cva = vec![0.0; nt * np];

    for m in 0..nt {
        let weights = ctx.primal.fmap.weights[m + 1];
        for p in 0..np {
            let idx = m * np + p;
            let bk = bar_k_req[idx];
            if bk == 0.0 {
                continue;
            }
            let cf = ctx.cache.cap_floor_cache[idx];
            cot.capital.d_cet1_plus_buffers_ratio += bk * cf.d_kreq_d_cet1;
            cot.capital.d_output_floor_ratio += bk * cf.d_kreq_d_floor;
            cot.capital.d_leverage_ratio_min += bk * cf.d_kreq_d_lr_min;
            bar_em_lr[idx] += bk * cf.d_kreq_d_em_lr;

            let b_rwa_sa = bk * cf.d_kreq_d_rwa_sa;
            let b_rwa_mod = bk * cf.d_kreq_d_rwa_model;
            let b_rwa_cva = b_rwa_sa + b_rwa_mod * weights.cva;
            bar_ead[idx] += b_rwa_sa * spec.ccr_sa_risk_weight;
            bar_ead[idx] += b_rwa_mod * weights.ccr * weights.imm_scale;
            cot.capital.d_ccr_sa_risk_weight += b_rwa_sa * cf.ead;
            if matches!(
                spec.internal_model_rwa,
                DynamicInternalModelRwaSpec::StandardizedOnly
            ) {
                cot.capital.d_ccr_sa_risk_weight += b_rwa_mod * cf.ead;
            }

            match spec.cva_capital_method {
                DynamicCvaCapitalMethod::SaCva => {
                    bar_k_sa_cva[idx] += b_rwa_cva * 12.5;
                }
                DynamicCvaCapitalMethod::BaCva => {
                    bar_k_ba_cva[idx] += b_rwa_cva * 12.5;
                }
                DynamicCvaCapitalMethod::StaticRiskWeightOnEad => {
                    bar_ead[idx] += b_rwa_cva * spec.cva_static_risk_weight;
                    cot.capital.d_cva_static_risk_weight += b_rwa_cva * cf.ead;
                }
            }
        }
    }
    (bar_ead, bar_em_lr, bar_k_sa_cva, bar_k_ba_cva)
}

/// Step Rev 4: BA-CVA + MAR50 SA-CVA + Differential Surrogate VJP -> label unfolding.
#[allow(clippy::too_many_arguments)]
fn unfold_cva_capital_and_surrogate_cotangents(
    ctx: &Pass1RevCtx<'_>,
    bar_cva_hat: &[f64],
    bar_k_sa_cva: &[f64],
    bar_k_ba_cva: &[f64],
    bar_ead: &mut [f64],
    bar_exp_net: &mut [f64],
    bar_c_all: &mut [f64],
    cot: &mut DynMetricCotangents,
) {
    let (nt, np, dim) = (
        ctx.times.len(),
        ctx.config.n_paths,
        ctx.primal.cam.state_dim(),
    );
    let n_fx = ctx.market.fx_spots.len();
    let spec = &ctx.options.capital;
    let adj_mode = ctx.options.surrogate_adjoint_mode;

    let mut bar_y_cva = vec![0.0; nt * np];
    let mut bar_z_cva = vec![0.0; nt * np * dim];
    let mut bar_cs_lbl = vec![0.0; nt * np * 5];

    for m in 0..nt {
        let mut bar_g_hat_m = vec![0.0; np * dim];
        let mut bar_cs_fit_m = [
            vec![0.0; np],
            vec![0.0; np],
            vec![0.0; np],
            vec![0.0; np],
            vec![0.0; np],
        ];
        let mut any_sacva = false;

        for p in 0..np {
            let idx = m * np + p;
            if bar_k_ba_cva[idx] != 0.0 {
                let (dk_dead, dk_drw) = ctx.cache.ba_cva_cache[idx];
                bar_ead[idx] += bar_k_ba_cva[idx] * dk_dead;
                cot.capital.d_cva_ba_risk_weight += bar_k_ba_cva[idx] * dk_drw;
            }
            let bsa = bar_k_sa_cva[idx];
            if bsa == 0.0 {
                continue;
            }
            any_sacva = true;
            let (d_cva_s, d_h_s) = &ctx.cache.sa_cva_grad_cache[idx];
            let tot_dcva =
                accumulate_total_cva_factor_grad(&ctx.primal.sa_cva_layout, spec, d_cva_s, d_h_s);
            for c in 0..ctx.primal.cam.num_currencies() {
                let jac = ctx.primal.fmap.ir_state_to_rate_jac[m + 1][c];
                let mut g_ir = 0.0;
                for (&fi, &w) in ctx.primal.sa_cva_layout.ir_factor_indices[c]
                    .iter()
                    .zip(&ctx.primal.fmap.ir_tenor_weights[m + 1][c])
                {
                    g_ir += bsa * tot_dcva[fi] * w * jac;
                }
                bar_g_hat_m[p * dim + ctx.primal.cam.ir_state_idx(c)] += g_ir;
                if let Some(inf_fi) = ctx.primal.sa_cva_layout.inf_factor_indices[c] {
                    let g_inf = bsa * tot_dcva[inf_fi];
                    for (ii, ic) in ctx.primal.cam.inf.iter().enumerate() {
                        if ic.currency_idx() == c {
                            let (zi, _) = ctx.primal.cam.inf_state_indices(ii);
                            bar_g_hat_m[p * dim + zi] += g_inf;
                        }
                    }
                }
            }
            for f in 0..n_fx {
                if let Some(fi) = ctx.primal.sa_cva_layout.fx_factor_indices[f] {
                    bar_g_hat_m[p * dim + ctx.primal.cam.fx_state_idx(f)] += bsa * tot_dcva[fi];
                }
            }
            for b in 0..5 {
                let fi = ctx.primal.sa_cva_layout.cr_factor_indices[b];
                bar_cs_fit_m[b][p] += bsa * tot_dcva[fi];
            }
        }

        let bar_y_hat_m = &bar_cva_hat[m * np..(m + 1) * np];
        let any_y_hat = bar_y_hat_m.iter().any(|&x| x != 0.0);
        if any_sacva || any_y_hat {
            let fit = &ctx.cache.surr_fits[m];
            let (by_m, bz_m, bx_m) = vjp_diff_surrogate_f64(
                fit,
                np,
                dim,
                &ctx.cache.y_cva[m * np..(m + 1) * np],
                &ctx.cache.z_cva[m * np * dim..(m + 1) * np * dim],
                &spec.surrogate,
                adj_mode,
                bar_y_hat_m,
                &bar_g_hat_m,
            );
            for p in 0..np {
                bar_y_cva[m * np + p] += by_m[p];
                for d in 0..dim {
                    bar_z_cva[(m * np + p) * dim + d] += bz_m[p * dim + d];
                    cot.gamma_state[(m * np + p) * dim + d] += bx_m[p * dim + d];
                }
            }
            if any_sacva {
                for b in 0..5 {
                    if bar_cs_fit_m[b].iter().any(|&x| x != 0.0) {
                        let lbl_b: Vec<f64> = (0..np)
                            .map(|p| ctx.cache.cs_labels[(m * np + p) * 5 + b])
                            .collect();
                        let mut bar_lbl_b = vec![0.0; np];
                        vjp_primal_projection_f64(
                            fit,
                            np,
                            dim,
                            spec.surrogate.degree,
                            &lbl_b,
                            &ctx.cache.cs_proj_cache[m].0[b],
                            &ctx.cache.cs_proj_cache[m].1[b],
                            adj_mode,
                            &bar_cs_fit_m[b],
                            &mut bar_lbl_b,
                            &mut cot.gamma_state[m * np * dim..(m + 1) * np * dim],
                        );
                        for p in 0..np {
                            bar_cs_lbl[(m * np + p) * 5 + b] += bar_lbl_b[p];
                        }
                    }
                }
            }
        }
    }

    if bar_y_cva.iter().any(|&x| x != 0.0)
        || bar_cs_lbl.iter().any(|&x| x != 0.0)
        || bar_z_cva.iter().any(|&x| x != 0.0)
    {
        unfold_cva_label_cotangents(
            ctx,
            &bar_y_cva,
            &bar_z_cva,
            &bar_cs_lbl,
            bar_exp_net,
            bar_c_all,
            cot,
        );
    }
}

/// Step Rev 3: Pathwise SA-CCR & LEV30 -> `(bar_exp_net, bar_vm, gamma_state, bar_opt_fwd, csa/capital)`.
fn unfold_saccr_cotangents(
    ctx: &Pass1RevCtx<'_>,
    bar_ead: &[f64],
    bar_em_lr: &[f64],
    bar_exp_net: &mut [f64],
    bar_vm: &mut [f64],
    cot: &mut DynMetricCotangents,
) {
    let (nt, np, dim) = (
        ctx.times.len(),
        ctx.config.n_paths,
        ctx.primal.cam.state_dim(),
    );
    let n_fx = ctx.market.fx_spots.len();
    let n_opt = ctx.primal.saccr_layout.n_opt_obs;
    let spec = &ctx.options.capital;

    for m in 0..nt {
        for p in 0..np {
            let idx = m * np + p;
            let (be, bem) = (bar_ead[idx], bar_em_lr[idx]);
            if be == 0.0 && bem == 0.0 {
                continue;
            }
            let sc_n = &ctx.cache.saccr_cache[idx];
            let mut b_credit = be * sc_n.d_ead_d_exp;
            let b_lr = bem * sc_n.d_em_d_exp;
            if spec.saccr_mode == DynamicSaCcrMode::StaticAddonLegacy {
                bar_exp_net[idx] += b_credit + b_lr;
            } else {
                // Both regulatory measures start from the current mark. Only
                // CRE52 includes NICA. Neither uses the closeout cashflow gap.
                cot.alpha_v[idx] += b_credit + b_lr;
                match spec.leverage_exposure_mode {
                    DynamicLeverageExposureMode::DirectRcPlusPfe => b_credit += b_lr,
                    DynamicLeverageExposureMode::Lev30SaCcr {
                        recognize_cash_vm, ..
                    } => {
                        if recognize_cash_vm {
                            bar_vm[idx] -= b_lr;
                        }
                    }
                }
                cot.capital.d_saccr_nica -= b_credit;
                if !sc_n.capped {
                    bar_vm[idx] -= b_credit;
                }
            }
            let credit_seed = be * sc_n.d_ead_d_addon;
            let lr_seed = bem * sc_n.d_em_d_addon;
            if spec.saccr_mode == DynamicSaCcrMode::StaticAddonLegacy {
                for f in 0..n_fx {
                    cot.d_fx_addon[f] +=
                        (credit_seed + lr_seed) * ctx.cache.legacy_addon_dfx[m * n_fx + f];
                }
            } else {
                let mut propagate = |risk: &AddonRisk<f64>, seed: f64| {
                    if seed == 0. {
                        return;
                    }
                    for (f, &dfx) in risk.d_addon_d_fx_state.iter().enumerate() {
                        if dfx != 0.0 {
                            cot.gamma_state[idx * dim + ctx.primal.cam.fx_state_idx(f)] +=
                                seed * dfx;
                        }
                    }
                    for &(opt_slot, dopt) in &risk.d_addon_d_opt_fwd {
                        if dopt != 0.0 {
                            cot.bar_opt_fwd_flat[(m * n_opt + opt_slot) * np + p] += seed * dopt;
                        }
                    }
                };
                if let Some(lr) = &sc_n.lev30_addon {
                    propagate(&sc_n.addon, credit_seed);
                    propagate(lr, lr_seed);
                } else {
                    propagate(&sc_n.addon, credit_seed + lr_seed);
                }
                let b_rc_fl = (be * spec.saccr_alpha
                    + if matches!(
                        spec.leverage_exposure_mode,
                        DynamicLeverageExposureMode::DirectRcPlusPfe
                    ) {
                        bem
                    } else {
                        0.0
                    })
                    * sc_n.d_rc_d_floor;
                if b_rc_fl != 0.0 {
                    cot.capital.d_saccr_nica -= b_rc_fl;
                    if ctx.options.csa.is_some() {
                        cot.csa.d_threshold_call += b_rc_fl;
                        cot.csa.d_mta_call += b_rc_fl;
                    }
                }
            }
        }
    }
}

/// Exact Pass-1 reverse sweep producing all pathwise and prefix cotangents for one target metric
/// (`CVA`, `KVA`, or `TotalXVA`) under either `FrozenSurrogate` or `FullRegressionVjp`.
#[allow(clippy::too_many_arguments)]
fn compute_metric_cotangents_pass1(
    metric: TargetMetric,
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    options: &DynamicCapitalKvaOptions<f64>,
    primal: &DynPrimalPathData<f64>,
    cache: &Pass1ReverseCache,
    reset_slots: &[ResetSlotDesc],
    berm_reset_slots: &[BermResetSlotDesc],
    times: &[f64],
) -> DynResult<DynMetricCotangents> {
    let ctx = Pass1RevCtx {
        config,
        market,
        options,
        primal,
        cache,
        reset_slots,
        berm_reset_slots,
        times,
    };
    let (nt, np, dim) = (times.len(), config.n_paths, primal.cam.state_dim());
    let n_fx = market.fx_spots.len();
    let n_opt = primal.saccr_layout.n_opt_obs;

    let mut cot = DynMetricCotangents::zeros(
        nt,
        np,
        dim,
        n_fx,
        n_opt,
        reset_slots.len(),
        berm_reset_slots.len(),
    );
    let mut bar_exp_net = vec![0.0; nt * np];
    let mut bar_c_all = vec![0.0; nt * np];
    let mut bar_vm = vec![0.0; nt * np];
    let mut bar_c_risk = vec![0.0; nt * np];
    let mut bar_kva_res = vec![0.0; nt * np];
    let mut bar_cva_hat = vec![0.0; nt * np];

    seed_xva_metric_cotangents(
        &ctx,
        metric,
        &mut bar_exp_net,
        &mut bar_c_all,
        &mut bar_c_risk,
        &mut bar_kva_res,
        &mut bar_cva_hat,
        &mut cot,
    )?;
    let bar_k_req = unfold_backward_kva_cotangents(&ctx, &mut bar_c_risk, &bar_kva_res, &mut cot);
    let (mut bar_ead, bar_em_lr, bar_k_sa_cva, bar_k_ba_cva) =
        unfold_output_floor_cotangents(&ctx, &bar_k_req, &mut cot);
    unfold_cva_capital_and_surrogate_cotangents(
        &ctx,
        &bar_cva_hat,
        &bar_k_sa_cva,
        &bar_k_ba_cva,
        &mut bar_ead,
        &mut bar_exp_net,
        &mut bar_c_all,
        &mut cot,
    );
    unfold_saccr_cotangents(
        &ctx,
        &bar_ead,
        &bar_em_lr,
        &mut bar_exp_net,
        &mut bar_vm,
        &mut cot,
    );

    unfold_csa_cotangents_dyn(
        market,
        options,
        primal,
        cache,
        [&bar_exp_net, &bar_c_all, &bar_vm],
        &mut cot,
    );

    Ok(cot)
}

fn unfold_cva_label_cotangents(
    ctx: &Pass1RevCtx<'_>,
    bar_y: &[f64],
    bar_z: &[f64],
    bar_cs: &[f64],
    bar_exp_net: &mut [f64],
    bar_c_all: &mut [f64],
    cot: &mut DynMetricCotangents,
) {
    let (market, options, primal, cache, reset_slots, berm_reset_slots, times) = (
        ctx.market,
        ctx.options,
        ctx.primal,
        ctx.cache,
        ctx.reset_slots,
        ctx.berm_reset_slots,
        ctx.times,
    );
    let (nt, np, dim) = (
        times.len(),
        primal.n0.len() / times.len(),
        primal.cam.state_dim(),
    );
    let mode = options.capital.smooth_mode;
    let z0_i = primal.cam.ir_state_idx(0);
    let lgdc = market.lgd_counterparty;
    let has_csa = options.csa.is_some();
    let csa_lag = options.csa.as_ref().map_or(0, |c| c.mpor_steps);
    let CvaFactors {
        fx_ccy_of_state,
        hc_t,
        hb_t,
        ..
    } = &primal.factors;
    let csa_dv = &cache.csa_dv;
    let mut bar_csa_th = vec![0.0; if has_csa { nt * np } else { 0 }];

    // Index reset slots by exposure step m for O(1) lookup.
    let mut slot_offsets = vec![0usize; nt + 1];
    for s in reset_slots {
        slot_offsets[s.m + 1] += 1;
    }
    for m in 0..nt {
        slot_offsets[m + 1] += slot_offsets[m];
    }
    let mut berm_slot_offsets = vec![0usize; nt + 1];
    for s in berm_reset_slots {
        berm_slot_offsets[s.m + 1] += 1;
    }
    for m in 0..nt {
        berm_slot_offsets[m + 1] += berm_slot_offsets[m];
    }

    let mut grad_v = vec![0.0; nt * dim];
    let mut grad_c = vec![0.0; nt * dim];
    let mut grad_e = vec![0.0; nt * dim];
    let mut bar_grad_e = vec![0.0; nt * dim];
    let mut bar_grad_v = vec![0.0; nt * dim];
    let mut bar_grad_c = vec![0.0; nt * dim];

    for p in 0..np {
        for m in 0..nt {
            let idx_m = m * np + p;
            let by_m = bar_y[idx_m];
            let bz_m = &bar_z[idx_m * dim..(idx_m + 1) * dim];
            let bcs_m = &bar_cs[idx_m * 5..(idx_m + 1) * 5];
            let any_z = bz_m.iter().any(|&x| x != 0.0);
            let any_cs = bcs_m.iter().any(|&x| x != 0.0);
            if by_m == 0.0 && !any_z && !any_cs {
                continue;
            }
            let (n0_m, sc_m, sb_m) = (primal.n0[idx_m], primal.sc[idx_m], primal.sb[idx_m]);
            let den_m = sc_m * sb_m;
            if den_m <= 0. {
                continue;
            }
            let condition = conditional_amount(n0_m, den_m);
            let t_now = times[m];
            let mut weighted = by_m * cache.y_cva[idx_m];
            let mut b_u = condition(by_m);
            let mut b_gu = vec![0.0; dim];
            if any_z {
                for d in 0..dim {
                    weighted += bz_m[d] * cache.z_cva[idx_m * dim + d];
                    let bnd = -hc_t[m][d] - hb_t[m][d];
                    b_gu[d] = condition(bz_m[d]);
                    b_u += b_gu[d] * bnd;
                }
            }
            if any_cs {
                for b in 0..5 {
                    weighted += bcs_m[b] * cache.cs_labels[idx_m * 5 + b];
                }
            }
            cot.beta_n0[idx_m] += weighted / n0_m;
            cot.d_sc_path[idx_m] -= weighted / sc_m;
            cot.d_sb_path[idx_m] -= weighted / sb_m;

            if any_z {
                propagate_cva_state_grads(
                    &primal.cam,
                    has_csa,
                    csa_lag,
                    &cache.csa_th,
                    csa_dv,
                    &[],
                    market.csa_threshold,
                    &primal.v_all,
                    &primal.factors,
                    &primal.dv_dx_all,
                    0,
                    &primal.resets_all,
                    None,
                    None,
                    t_now,
                    m + 1,
                    nt,
                    np,
                    p,
                    dim,
                    &mut grad_v,
                    &mut grad_c,
                    &mut grad_e,
                );
                bar_grad_e.fill(0.0);
            }

            for k in (m + 1)..nt {
                if cache.dts[k] <= 0.0 {
                    continue;
                }
                let idx_k = k * np + p;
                let idx_p = (k - 1) * np + p;
                let (ep, dep, d2ep) = spos_mode(cache.exp_net[idx_k], mode);
                let (sc_p, sb_p) = (primal.sc[idx_p], primal.sb[idx_p]);
                let (sc_c, n0_k) = (primal.sc[idx_k], primal.n0[idx_k]);
                let in0 = 1.0 / n0_k;
                let dsc = primal.dc.at(k, idx_k);
                let w_k = lgdc * sb_p * dsc * in0;

                let mut b_du = b_u;
                if any_z {
                    b_du -= b_gu[z0_i] * primal.factors.carry(m + 1, k)[0];
                    if options.wwr.own_cr_idx.is_some() {
                        for d in 0..dim {
                            b_du += b_gu[d] * hb_t[k - 1][d];
                        }
                    }
                }
                if b_du != 0.0 {
                    bar_exp_net[idx_k] += b_du * w_k * dep;
                    cot.beta_n0[idx_k] -= b_du * w_k * ep * in0;
                    cot.d_sb_path[idx_p] += b_du * lgdc * dsc * ep * in0;
                    cot.d_sc_path[idx_p] += b_du * lgdc * sb_p * ep * in0;
                    cot.d_sc_path[idx_k] -= b_du * lgdc * sb_p * ep * in0;
                }

                if any_z {
                    let dot_ge: f64 = (0..dim).map(|d| b_gu[d] * grad_e[k * dim + d]).sum();
                    if dot_ge != 0.0 {
                        let b_wg = dot_ge;
                        bar_exp_net[idx_k] += b_wg * w_k * d2ep;
                        let b_wk = b_wg * dep;
                        cot.beta_n0[idx_k] -= b_wk * w_k * in0;
                        cot.d_sb_path[idx_p] += b_wk * lgdc * dsc * in0;
                        cot.d_sc_path[idx_p] += b_wk * lgdc * sb_p * in0;
                        cot.d_sc_path[idx_k] -= b_wk * lgdc * sb_p * in0;
                    }
                    let wg = w_k * dep;
                    for d in 0..dim {
                        bar_grad_e[k * dim + d] += b_gu[d] * wg;
                    }

                    if options.wwr.cpty_cr_idx.is_some() {
                        let (mut dot_hp, mut dot_hk) = (0.0, 0.0);
                        for d in 0..dim {
                            dot_hp += b_gu[d] * hc_t[k - 1][d];
                            dot_hk += b_gu[d] * hc_t[k][d];
                        }
                        let comb = sc_p * dot_hp - sc_c * dot_hk;
                        let base = lgdc * sb_p * ep * in0;
                        bar_exp_net[idx_k] += lgdc * sb_p * in0 * dep * comb;
                        cot.beta_n0[idx_k] -= base * in0 * comb;
                        cot.d_sb_path[idx_p] += lgdc * ep * in0 * comb;
                        cot.d_sc_path[idx_p] += base * dot_hp;
                        cot.d_sc_path[idx_k] -= base * dot_hk;
                    }
                }

                if any_cs {
                    let om_k = &primal.fmap.cr_omega[m + 1][k];
                    let om_p = if k > m + 1 {
                        primal.fmap.cr_omega[m + 1][k - 1]
                    } else {
                        [0.0; 5]
                    };
                    let mut sum_om_k = 0.0;
                    let mut sum_om_p = 0.0;
                    for b in 0..5 {
                        let wb = condition(bcs_m[b]);
                        sum_om_k += wb * om_k[b];
                        sum_om_p += wb * om_p[b];
                    }
                    let term = sum_om_k * sc_c - sum_om_p * sc_p;
                    let csw = sb_p * in0;
                    bar_exp_net[idx_k] += csw * dep * term;
                    cot.beta_n0[idx_k] -= csw * ep * in0 * term;
                    cot.d_sb_path[idx_p] += ep * in0 * term;
                    cot.d_sc_path[idx_k] += csw * ep * sum_om_k;
                    cot.d_sc_path[idx_p] -= csw * ep * sum_om_p;
                }
            }

            if any_z {
                bar_grad_v.fill(0.0);
                if has_csa {
                    bar_grad_c.fill(0.0);
                    for k in ((m + 1)..nt).rev() {
                        let idx_k = k * np + p;
                        let th = cache.csa_th[idx_k];
                        let dv = csa_dv[idx_k];
                        let om_th = 1.0 - th;
                        let has_prev = k > m + 1;
                        let has_lag = k >= csa_lag && (k - csa_lag) > m;
                        let mut b_th = 0.0;
                        for d in 0..dim {
                            let bge = bar_grad_e[k * dim + d];
                            bar_grad_v[k * dim + d] += bge;
                            let bgc = bar_grad_c[k * dim + d] - bge;
                            if has_prev {
                                bar_grad_c[(k - 1) * dim + d] += bgc * om_th;
                                b_th -= bgc * grad_c[(k - 1) * dim + d];
                            }
                            if has_lag {
                                bar_grad_v[(k - csa_lag) * dim + d] += bgc * th * dv;
                                b_th += bgc * dv * grad_v[(k - csa_lag) * dim + d];
                            }
                        }
                        bar_csa_th[idx_k] += b_th;
                    }
                } else if let Some(h) = market.csa_threshold {
                    for k in (m + 1)..nt {
                        if primal.v_all[k * np + p].abs() <= h {
                            for d in 0..dim {
                                bar_grad_v[k * dim + d] += bar_grad_e[k * dim + d];
                            }
                        }
                    }
                } else {
                    for k in (m + 1)..nt {
                        for d in 0..dim {
                            bar_grad_v[k * dim + d] += bar_grad_e[k * dim + d];
                        }
                    }
                }

                for k in (m + 1)..nt {
                    let carry = primal.factors.carry(m + 1, k);
                    let seed = &bar_grad_v[k * dim..(k + 1) * dim];
                    for (r, &v) in seed.iter().enumerate() {
                        let s = if let Some(c) = fx_ccy_of_state[r] {
                            carry[0] * seed[z0_i] + carry[c] * seed[primal.cam.ir_state_idx(c)] + v
                        } else {
                            v
                        };
                        if s != 0.0 {
                            cot.bar_dv_dx_flat[(k * dim + r) * np + p] += s;
                        }
                    }
                    for slot_i in slot_offsets[k]..slot_offsets[k + 1] {
                        let sl = reset_slots[slot_i];
                        let seed = if sl.cashflow {
                            &bar_grad_e
                        } else {
                            &bar_grad_v
                        };
                        let rtol = time_tol(sl.reset_time.max(t_now));
                        if sl.reset_time >= t_now - rtol {
                            let mut b_r = seed[k * dim + sl.state_idx];
                            if sl.reset_time > t_now + rtol
                                && let Some(f_ccy) = fx_ccy_of_state[sl.state_idx]
                            {
                                let dh0 = primal.cam.ir[0].h_increment(t_now, sl.reset_time);
                                let dhf = primal.cam.ir[f_ccy].h_increment(t_now, sl.reset_time);
                                b_r += dh0 * seed[k * dim + z0_i]
                                    - dhf * seed[k * dim + primal.cam.ir_state_idx(f_ccy)];
                            }
                            cot.bar_reset_flat[slot_i * np + p] += b_r;
                        }
                    }
                    for bslot_i in berm_slot_offsets[k]..berm_slot_offsets[k + 1] {
                        let bsl = berm_reset_slots[bslot_i];
                        if primal.berm_policies[bsl.berm_idx].tau_star[p] == Some(bsl.ex_idx)
                            && bsl.reset_time >= t_now - time_tol(bsl.reset_time.max(t_now))
                        {
                            cot.bar_berm_reset_flat[bslot_i * np + p] +=
                                bar_grad_v[k * dim + bsl.state_idx];
                        }
                    }
                }
            }
        }
    }

    // Unfold smooth-MTA theta cotangents bar_csa_th -> (mta_call/post, threshold/IA, alpha_v, bar_c_all).
    if let Some(csa) = &options.csa
        && csa.mta_smooth_eps > 0.0
    {
        let rules = MtaRules::new(csa);
        for p in 0..np {
            for k in 0..nt {
                let idx_k = k * np + p;
                let bth = bar_csa_th[idx_k];
                if bth == 0.0 {
                    continue;
                }
                let delta = cache.csa_d[idx_k];
                let (dth_dd, dth_dm) = rules.transfer(delta).slope_partials(delta);
                if dth_dm != 0.0 {
                    if delta >= 0.0 {
                        cot.csa.d_mta_call += bth * dth_dm;
                    } else {
                        cot.csa.d_mta_post += bth * dth_dm;
                    }
                }
                let bd = bth * dth_dd;
                if bd != 0.0 {
                    let (dv, dhc, dhp, dia) = csa_partials(cache.csa_vlag[idx_k], csa);
                    cot.csa.d_threshold_call += bd * dhc;
                    cot.csa.d_threshold_post += bd * dhp;
                    cot.csa.d_independent_amount += bd * dia;
                    if k >= csa_lag {
                        cot.alpha_v[(k - csa_lag) * np + p] += bd * dv;
                    } else {
                        cot.alpha_t0 += bd * dv;
                    }
                    if k > 0 {
                        bar_c_all[(k - 1) * np + p] -= bd;
                    } else {
                        let (dv0, dhc0, dhp0, dia0) = csa_partials(primal.t0_mtm, csa);
                        cot.csa.d_threshold_call -= bd * dhc0;
                        cot.csa.d_threshold_post -= bd * dhp0;
                        cot.csa.d_independent_amount -= bd * dia0;
                        cot.alpha_t0 -= bd * dv0;
                    }
                }
            }
        }
    }
}

fn unfold_csa_cotangents_dyn(
    market: &CgXvaMarketInputs<f64>,
    options: &DynamicCapitalKvaOptions<f64>,
    primal: &DynPrimalPathData<f64>,
    cache: &Pass1ReverseCache,
    [bar_e, bar_c, bar_vm]: [&[f64]; 3],
    cot: &mut DynMetricCotangents,
) {
    let nt = cache.dts.len();
    let np = primal.n0.len() / nt;
    if let Some(csa) = &options.csa {
        let (lag, inc_cf) = (csa.mpor_steps, csa.include_mpor_cashflow_gap);
        let rules = MtaRules::new(csa);
        for p in 0..np {
            for m in 0..nt {
                let idx = m * np + p;
                let be = bar_e[idx];
                if be == 0.0 {
                    continue;
                }
                cot.alpha_v[idx] += be;
                if inc_cf && lag == 0 {
                    cot.cf_date_cot[idx] += be;
                } else if inc_cf {
                    let n0m = primal.n0[idx];
                    for j in (m + 1).saturating_sub(lag)..=m {
                        let ji = j * np + p;
                        if j == m {
                            cot.cf_cot[ji] += be;
                        } else {
                            let (n0j, cfj) = (primal.n0[ji], primal.cf_all[ji]);
                            let r = n0m / n0j;
                            cot.cf_cot[ji] += be * r;
                            cot.beta_n0[idx] += be * (cfj / n0j);
                            cot.beta_n0[ji] -= be * (cfj * r / n0j);
                        }
                    }
                }
            }
            let mut apply_csa = |v: f64, w: f64, vm_seed: f64, dst: Option<usize>| {
                if w == 0. && vm_seed == 0. {
                    return;
                }
                let (dv, dhc, dhp, dia) = csa_partials(v, csa);
                let vm = cash_vm_target(v, csa);
                let bvm = if vm == 0. { 0. } else { vm_seed };
                cot.csa.d_threshold_call += w * dhc - if vm > 0. { bvm } else { 0. };
                cot.csa.d_threshold_post += w * dhp + if vm < 0. { bvm } else { 0. };
                cot.csa.d_independent_amount += w * dia;
                if let Some(i) = dst {
                    cot.alpha_v[i] += w * dv + bvm;
                } else {
                    cot.alpha_t0 += w * dv + bvm;
                }
            };
            let mut carry = 0.;
            let mut carry_vm = 0.;
            for m in (0..nt).rev() {
                let idx = m * np + p;
                let bc = bar_c[idx] - bar_e[idx] + carry;
                let bvm = if cache.cash_vm[idx] == 0. {
                    0.
                } else {
                    bar_vm[idx] + carry_vm
                };
                let delta = cache.csa_d[idx];
                let gate = rules.transfer(delta).gate;
                let theta = cache.csa_th[idx];
                // The VM update shares the contractual MTA gate. Recover
                // delta * dg/ddelta = theta - g from its existing partials.
                let extra = if bvm != 0. && gate > 0. && gate < 1. && delta != 0. {
                    let before = if m == 0 {
                        cash_vm_target(primal.t0_mtm, csa)
                    } else {
                        cache.cash_vm[idx - np]
                    };
                    bvm * ((cash_vm_target(cache.csa_vlag[idx], csa) - before) / delta)
                } else {
                    0.
                };
                let gate_seed = extra * (theta - gate);
                let bt = bc * theta + gate_seed;
                carry = bc * (1. - theta) - gate_seed;
                carry_vm = bvm * (1. - gate);
                let dm = (bc + extra) * cache.csa_dmta[idx];
                if delta >= 0.0 {
                    cot.csa.d_mta_call += dm;
                } else {
                    cot.csa.d_mta_post += dm;
                }
                apply_csa(
                    cache.csa_vlag[idx],
                    bt,
                    bvm * gate,
                    (m >= lag).then(|| (m - lag) * np + p),
                );
            }
            apply_csa(primal.t0_mtm, carry, carry_vm, None);
        }
    } else if let Some(h) = market.csa_threshold {
        for i in 0..(nt * np) {
            cot.alpha_v[i] += if primal.v_all[i].abs() <= h {
                bar_e[i]
            } else {
                bar_vm[i]
            };
        }
    } else {
        for i in 0..(nt * np) {
            cot.alpha_v[i] += bar_e[i];
        }
    }
    for (is_none, dst, src) in [
        (
            options.wwr.cpty_cr_idx.is_none(),
            &mut cot.d_sc0,
            &mut cot.d_sc_path,
        ),
        (
            options.wwr.own_cr_idx.is_none(),
            &mut cot.d_sb0,
            &mut cot.d_sb_path,
        ),
    ] {
        if is_none {
            for m in 0..nt {
                dst[m] += src[m * np..(m + 1) * np].iter().sum::<f64>();
            }
            src.fill(0.0);
        }
    }
}

// ===========================================================================
// 2. 8-Lane `ArenaTape<F64x8>` Prefix-Checkpointed SIMD AAD Engine
// ===========================================================================

impl DynamicCapitalSimdAadReport {
    /// Pulls back `cva`, `kva`, `total_xva`, and `t0_mtm` gradients into par-quote sensitivities
    /// via [`ql_ad::IftSystemSensitivity::vjp`].
    pub fn try_pullback_to_par_quotes(
        &self,
        market: &CgXvaMarketInputs<f64>,
        pullback: CgXvaParPullback<'_>,
    ) -> DynResult<DynamicCapitalParQuoteSensitivities> {
        let pb = |g: &DynamicCapitalGradientBundle| {
            try_pullback_cg_xva_gradients_to_par_quotes(&g.ext.base, market, pullback)
        };
        Ok(DynamicCapitalParQuoteSensitivities {
            d_cva_d_par_quotes: pb(&self.cva_gradients)?,
            d_kva_d_par_quotes: pb(&self.kva_gradients)?,
            d_total_xva_d_par_quotes: pb(&self.total_xva_gradients)?,
            d_t0_mtm_d_par_quotes: pb(&self.t0_mtm_gradients)?,
        })
    }

    /// Converts model IR step-alpha (or 1-pillar HW) sensitivities into market par swaption vegas.
    pub fn try_convert_ir_par_swaption_vegas(
        &self,
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        specs: &[CgXvaSwaptionVegaParCurrencySpec],
    ) -> DynResult<CgXvaParSwaptionVegaReport> {
        Ok(try_convert_ir_par_swaption_vegas_ext(
            market,
            extensions,
            &self.cva_gradients.ext,
            &self.total_xva_gradients.ext,
            &self.t0_mtm_gradients.ext,
            specs,
        )?)
    }
}

/// Evaluates the full Dynamic Pathwise Basel III / Endgame Capital-Integrated XVA Engine and
/// computes exact 8-lane `ArenaTape<F64x8>` prefix-checkpointed SIMD AAD gradients for
/// `cva`, `kva`, `total_xva`, and `t0_mtm`, supporting both `FrozenSurrogate` and exact
/// Cholesky `FullRegressionVjp`, plus optional [`CgXvaParPullback`] quote projection.
///
/// Wraps execution in [`SimdTapeScope::rollback_on_err`] and scopes Pass 2 inside
/// [`SimdTapeScope::guard`], guaranteeing zero leaked SIMD tape nodes on success or error.
pub fn try_compute_dynamic_capital_kva_simd_aad(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    options: &DynamicCapitalKvaOptions<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    pullback: Option<CgXvaParPullback<'_>>,
) -> DynResult<DynamicCapitalSimdAadReport> {
    SimdTapeScope::rollback_on_err(|| {
        if options.inf_jy.is_some() {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "8-lane SIMD AAD does not currently differentiate DynamicInfJyOverlay; use try_evaluate_dynamic_capital_kva::<Dual<_>> or ::<TapeVar<f64>>".into(),
            ));
        }
        if let Some(pb) = pullback {
            validate_pullback(market, pb)?;
        }
        let layout = VolParamLayout::build(market, extensions);
        let mut primal = evaluate_dynamic_primal_bundle(
            config,
            market,
            extensions,
            options,
            trades,
            exposure_times,
            true,
        )?;
        let cache = primal.pass1_cache.take().ok_or_else(|| {
            DynamicCapitalKvaError::InvalidConfig("missing Pass-1 reverse cache".into())
        })?;
        let (nt, np, dim) = (exposure_times.len(), config.n_paths, primal.cam.state_dim());
        let reset_slots = build_reset_slot_table(&primal.resets_all, nt, np);
        let berm_reset_slots = build_berm_reset_slot_table(
            &primal.berm_policies,
            &primal.cam,
            exposure_times,
            &primal.grid.exp_to_sim,
        );

        let mut cot_cva = compute_metric_cotangents_pass1(
            TargetMetric::Cva,
            config,
            market,
            options,
            &primal,
            &cache,
            &reset_slots,
            &berm_reset_slots,
            exposure_times,
        )?;
        let mut cot_kva = compute_metric_cotangents_pass1(
            TargetMetric::Kva,
            config,
            market,
            options,
            &primal,
            &cache,
            &reset_slots,
            &berm_reset_slots,
            exposure_times,
        )?;
        let mut cot_tot = compute_metric_cotangents_pass1(
            TargetMetric::TotalXva,
            config,
            market,
            options,
            &primal,
            &cache,
            &reset_slots,
            &berm_reset_slots,
            exposure_times,
        )?;

        let fold_berm =
            |c1: &mut DynMetricCotangents, c2: &mut DynMetricCotangents| -> BermudanFoldedOmegas {
                let (mut t0_1, mut t0_2) = (c1.alpha_t0, c2.alpha_t0);
                for (m, &t_m) in exposure_times.iter().enumerate() {
                    if t_m <= time_tol(0.0) {
                        t0_1 += c1.alpha_v[m * np..(m + 1) * np].iter().sum::<f64>();
                        t0_2 += c2.alpha_v[m * np..(m + 1) * np].iter().sum::<f64>();
                    }
                }
                fold_bermudan_cotangents_f64(
                    &primal.berm_policies,
                    exposure_times,
                    &primal.grid.exp_to_sim,
                    np,
                    &primal.n0,
                    t0_1,
                    t0_2,
                    &c1.alpha_v,
                    &c2.alpha_v,
                    Some(&c1.cf_cot),
                    &c2.cf_cot,
                    Some(&c1.cf_date_cot),
                    Some(&c2.cf_date_cot),
                    &mut c1.beta_n0,
                    &mut c2.beta_n0,
                )
            };
        let mut omegas_cva_tot = fold_berm(&mut cot_cva, &mut cot_tot);
        let mut dummy_cot = DynMetricCotangents::zeros(nt, np, dim, market.fx_spots.len(), 0, 0, 0);
        let mut omegas_kva = fold_berm(&mut cot_kva, &mut dummy_cot);
        fold_bermudan_risk(&primal, exposure_times, &mut cot_kva, &mut omegas_kva.cva);
        fold_bermudan_risk(
            &primal,
            exposure_times,
            &mut cot_tot,
            &mut omegas_cva_tot.tot,
        );

        // Compute prefix vol + correlation + WWR convexity Jacobians once in Dual<1>.
        let inc_corr = options.compute_correlation_sensitivities || options.wwr.is_active();
        let corr_f = extensions.resolved_correlation(market)?;
        let (mut corr_pairs, mut corr_primals) = (Vec::new(), Vec::new());
        if inc_corr {
            for (i, r) in corr_f.iter().enumerate() {
                for (j, &v) in r.iter().enumerate().skip(i + 1) {
                    corr_pairs.push((i, j));
                    corr_primals.push(v);
                }
            }
        }
        let init_vd = |opt: Option<usize>| -> Vec<LinearizedScalar> {
            opt.map_or_else(Vec::new, |k| {
                exposure_times
                    .iter()
                    .map(|&t| LinearizedScalar::from_primal(compute_cr_v_dom(&primal.cam, k, t)))
                    .collect()
            })
        };
        let (mut v_dom_c, mut v_dom_b) = (
            init_vd(options.wwr.cpty_cr_idx),
            init_vd(options.wwr.own_cr_idx),
        );
        let pjac = compute_prefix_vol_corr_jacobians_ext(
            market,
            extensions,
            &layout,
            &primal.cam,
            trades,
            &primal.grid.times,
            exposure_times,
            &corr_pairs,
            true,
            |pi, cam_d| {
                for (idx, dst) in [
                    (options.wwr.cpty_cr_idx, &mut v_dom_c),
                    (options.wwr.own_cr_idx, &mut v_dom_b),
                ] {
                    if let Some(k) = idx {
                        for (m, &t) in exposure_times.iter().enumerate() {
                            dst[m].push_deriv(pi, compute_cr_v_dom(cam_d, k, t).d[0]);
                        }
                    }
                }
            },
        )?;

        // Pass 2: 8-lane SIMD prefix-checkpointed sweep on ArenaTape<F64x8>.
        let (g_cva, g_kva, g_tot, g_t0, diagnostics) = run_dynamic_pass2_simd(
            market,
            extensions,
            options,
            &layout,
            &primal,
            trades,
            exposure_times,
            np,
            &pjac.prop,
            &pjac.trade_jacs,
            corr_f.len(),
            &corr_pairs,
            &corr_primals,
            &v_dom_c,
            &v_dom_b,
            &reset_slots,
            &berm_reset_slots,
            &cot_cva,
            &cot_kva,
            &cot_tot,
            &omegas_cva_tot.cva,
            &omegas_kva.cva,
            &omegas_cva_tot.tot,
            &omegas_cva_tot.t0,
        )?;

        let mut report = DynamicCapitalSimdAadReport {
            valuation: primal.valuation,
            cva_gradients: g_cva,
            kva_gradients: g_kva,
            total_xva_gradients: g_tot,
            t0_mtm_gradients: g_t0,
            par_quote_sensitivities: None,
            par_swaption_vegas: None,
            diagnostics,
            surrogate_adjoint_mode: options.surrogate_adjoint_mode,
        };
        if let Some(pb) = pullback {
            report.par_quote_sensitivities = Some(report.try_pullback_to_par_quotes(market, pb)?);
        }
        if !extensions.swaption_vega_par_specs.is_empty() {
            report.par_swaption_vegas = Some(report.try_convert_ir_par_swaption_vegas(
                market,
                extensions,
                &extensions.swaption_vega_par_specs,
            )?);
        }
        Ok(report)
    })
}

type DynPass2Out = (
    DynamicCapitalGradientBundle,
    DynamicCapitalGradientBundle,
    DynamicCapitalGradientBundle,
    DynamicCapitalGradientBundle,
    CgXvaSimdAadDiagnostics,
);

#[allow(clippy::too_many_arguments)]
fn run_dynamic_pass2_simd(
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    options: &DynamicCapitalKvaOptions<f64>,
    layout: &VolParamLayout,
    primal: &DynPrimalPathData<f64>,
    trades: &[CgXvaTradeSpec],
    times: &[f64],
    np: usize,
    prop_jacs: &crate::cg_xva_checkpoint::PropagatorVolJacobians,
    trade_jacs: &[TradeVolJacEntry],
    corr_dim: usize,
    corr_pairs: &[(usize, usize)],
    corr_primals: &[f64],
    v_dom_c: &[LinearizedScalar],
    v_dom_b: &[LinearizedScalar],
    reset_slots: &[ResetSlotDesc],
    berm_reset_slots: &[BermResetSlotDesc],
    cot_cva: &DynMetricCotangents,
    cot_kva: &DynMetricCotangents,
    cot_tot: &DynMetricCotangents,
    omega_cva: &[Vec<f64>],
    omega_kva: &[Vec<f64>],
    omega_tot: &[Vec<f64>],
    omega_t0: &[Vec<f64>],
) -> DynResult<DynPass2Out> {
    let guard = SimdTapeScope::guard();
    let res = SimdTapeScope::rollback_on_err(|| {
        let (grid, cam) = (&primal.grid, &primal.cam);
        let n_chunks = np.div_ceil(CG_XVA_SIMD_LANES);
        let (n_sim, nt, state_dim, z0_idx) = (
            grid.times.len(),
            times.len(),
            cam.state_dim(),
            cam.ir_state_idx(0),
        );
        let n_opt = primal.saccr_layout.n_opt_obs;
        let need_cfd = options.need_cf_date();

        let any_opt_fwd = [cot_cva, cot_kva, cot_tot]
            .iter()
            .any(|c| c.bar_opt_fwd_flat.iter().any(|&x| x != 0.0));
        let any_dv_dx = [cot_cva, cot_kva, cot_tot]
            .iter()
            .any(|c| c.bar_dv_dx_flat.iter().any(|&x| x != 0.0));
        let any_reset = [cot_cva, cot_kva, cot_tot]
            .iter()
            .any(|c| c.bar_reset_flat.iter().any(|&x| x != 0.0));
        let any_berm_reset = [cot_cva, cot_kva, cot_tot]
            .iter()
            .any(|c| c.bar_berm_reset_flat.iter().any(|&x| x != 0.0));

        let pfx = SimdPass2Prefix::build(
            market,
            extensions,
            cam,
            &primal.curves,
            layout,
            grid,
            trades,
            &primal.berm_policies,
            times,
            corr_primals,
            prop_jacs,
            trade_jacs,
            None,
        )?;
        let pricing = pfx.pricing(cam);
        let vc_8: Vec<TapeVar8> = v_dom_c
            .iter()
            .map(|l| l.to_tape_var8(&pfx.p_deltas))
            .collect();
        let vb_8: Vec<TapeVar8> = v_dom_b
            .iter()
            .map(|l| l.to_tape_var8(&pfx.p_deltas))
            .collect();
        let cr_h = |o: Option<usize>| -> Vec<f64> {
            o.map_or_else(Vec::new, |k| {
                times.iter().map(|&t| cam.cr[k].h(t)).collect()
            })
        };
        let (hc_c, hc_b) = (cr_h(options.wwr.cpty_cr_idx), cr_h(options.wwr.own_cr_idx));

        // Prefix checkpoint mark + 4 SimdAdjointAccumulators (cva, kva, tot, t0).
        SimdTapeScope::set_mark();
        let prefix_tape_ops = SimdTapeScope::with_active(|tape| tape.mark());
        let mut peak_tape_ops = prefix_tape_ops;

        let [mut acc_cva, mut acc_kva, mut acc_tot, mut acc_t0] =
            [0; 4].map(|_| SimdAdjointAccumulator::new());
        SimdTapeScope::with_active(|tape| {
            acc_cva.reset_for_mark(tape);
            acc_kva.reset_for_mark(tape);
            acc_tot.reset_for_mark(tape);
            acc_t0.reset_for_mark(tape);
        });

        let mut scratch = SimdChunkScratch::new(n_sim, state_dim, grid.max_rank);
        let [mut v_chunk, mut cf_chunk] = [0; 2].map(|_| vec![TapeVar8::zero(); nt]);
        let mut n0_chunk = vec![TapeVar8::one(); nt];
        let mut cfd_chunk = vec![TapeVar8::zero(); if need_cfd { nt } else { 0 }];
        let mut sc_chunk = vec![
            TapeVar8::one();
            if options.wwr.cpty_cr_idx.is_some() {
                nt
            } else {
                0
            }
        ];
        let mut sb_chunk = vec![
            TapeVar8::one();
            if options.wwr.own_cr_idx.is_some() {
                nt
            } else {
                0
            }
        ];
        let mut opt_fwd_chunk = vec![TapeVar8::zero(); if any_opt_fwd { nt * n_opt } else { 0 }];
        let mut dv_dx_chunk = vec![
            TapeVar8::zero();
            if any_dv_dx || any_reset || any_berm_reset {
                nt * state_dim
            } else {
                0
            }
        ];
        let mut reset_chunk = Vec::with_capacity(if any_reset { reset_slots.len() } else { 0 });
        let mut berm_reset_chunk = vec![
            TapeVar8::zero();
            if any_berm_reset {
                berm_reset_slots.len()
            } else {
                0
            }
        ];
        let [mut seeds_cva, mut seeds_kva, mut seeds_tot, mut seeds_t0] =
            [0; 4].map(|_| Vec::new());

        for b in 0..n_chunks {
            let base_path = b * CG_XVA_SIMD_LANES;
            let valid_lanes = (np - base_path).min(CG_XVA_SIMD_LANES);
            let mut active_arr = [0.0; CG_XVA_SIMD_LANES];
            active_arr[..valid_lanes].fill(1.0);
            let active_seed = F64x8::from_array(active_arr);

            scratch.advance(&pfx, grid, z0_idx, base_path, valid_lanes);
            let (states_chunk, num_chunk) = (&scratch.states, &scratch.nums);
            let state_at =
                |idx, ts| lookup_state_at_time(&grid.times, states_chunk, state_dim, idx, ts);
            reset_chunk.clear();
            if any_berm_reset {
                berm_reset_chunk.fill(TapeVar8::zero());
            }
            let mut berm_reset_cursor = 0usize;

            let mut prev_t_chunk = 0.0_f64;
            for (m, (&t_m, &sim_k)) in times.iter().zip(&grid.exp_to_sim).enumerate() {
                let dt = t_m - prev_t_chunk;
                let n0_m = num_chunk[sim_k];
                n0_chunk[m] = n0_m;
                let st = &states_chunk[sim_k * state_dim..(sim_k + 1) * state_dim];
                if let Some(k) = options.wwr.cpty_cr_idx {
                    let (zi, yi) = cam.cr_state_indices(k);
                    sc_chunk[m] = pfx.sc_8[m] * (st[zi] * (-hc_c[m]) + st[yi] - vc_8[m]).exp();
                }
                if let Some(k) = options.wwr.own_cr_idx {
                    let (zi, yi) = cam.cr_state_indices(k);
                    sb_chunk[m] = pfx.sb_8[m] * (st[zi] * (-hc_b[m]) + st[yi] - vb_8[m]).exp();
                }
                if any_opt_fwd {
                    // Exercised lanes have zero option cotangent in pass one.
                    eval_option_fwds(
                        &pricing,
                        trades,
                        &primal.saccr_layout,
                        t_m,
                        st,
                        |_| false,
                        &mut opt_fwd_chunk[m * n_opt..(m + 1) * n_opt],
                    );
                }
                if any_dv_dx || any_reset || any_berm_reset {
                    dv_dx_chunk[m * state_dim..(m + 1) * state_dim].fill(TapeVar8::zero());
                }
                let window = CashflowWindow::new(prev_t_chunk, t_m);
                let (mut v, mut cf, mut cfd) =
                    (TapeVar8::zero(), TapeVar8::zero(), TapeVar8::zero());
                for (ti, tr) in trades.iter().enumerate() {
                    v += pricing.eval_trade(ti, tr, m + 1, t_m, st, state_at);
                    let cf_at = |period| {
                        pricing.eval_trade_cashflows_in_interval(
                            ti,
                            tr,
                            period,
                            &grid.times,
                            states_chunk,
                            num_chunk,
                            n0_m,
                        )
                    };
                    if dt > 0.0 {
                        cf += cf_at(window);
                    }
                    if need_cfd {
                        cfd += cf_at(window.on_date());
                    }
                    if any_dv_dx || any_reset || any_berm_reset {
                        eval_trade_state_grad_simd(
                            &pricing,
                            tr,
                            ti,
                            m + 1,
                            t_m,
                            st,
                            state_at,
                            &mut dv_dx_chunk[m * state_dim..(m + 1) * state_dim],
                            &mut reset_chunk,
                        );
                    }
                }
                if (any_dv_dx || any_reset || any_berm_reset)
                    && let Some(gap) = options.gap_window(m, times)
                {
                    gap_gradients(
                        &pricing,
                        trades,
                        pricing.precomp,
                        &primal.berm_policies,
                        |pol, j| {
                            TapeVar8::from_array(std::array::from_fn(|l| {
                                if l < valid_lanes && pol.tau_star[base_path + l] == Some(j) {
                                    1.
                                } else {
                                    0.
                                }
                            }))
                        },
                        gap,
                        &grid.times,
                        states_chunk,
                        state_dim,
                        num_chunk,
                        1,
                        n0_m,
                        |_, _, _, deriv| reset_chunk.push(deriv),
                    );
                }
                eval_berm_physical_simd_step(
                    &pricing,
                    &primal.berm_policies,
                    &grid.times,
                    states_chunk,
                    num_chunk,
                    sim_k,
                    base_path,
                    valid_lanes,
                    window,
                    n0_m,
                    &mut v,
                    &mut cf,
                    need_cfd.then_some(&mut cfd),
                );
                if any_dv_dx || any_reset || any_berm_reset {
                    eval_berm_physical_state_grad_simd_step(
                        &pricing,
                        &primal.berm_policies,
                        sim_k,
                        base_path,
                        valid_lanes,
                        t_m,
                        st,
                        state_at,
                        &mut dv_dx_chunk[m * state_dim..(m + 1) * state_dim],
                        &mut berm_reset_chunk,
                        &mut berm_reset_cursor,
                    );
                }
                v_chunk[m] = v;
                cf_chunk[m] = cf;
                if need_cfd {
                    cfd_chunk[m] = cfd;
                }
                prev_t_chunk = t_m;
            }

            collect_berm_exercise_seeds_simd(
                &pricing,
                &primal.berm_policies,
                omega_cva,
                omega_tot,
                omega_t0,
                np,
                base_path,
                valid_lanes,
                states_chunk,
                num_chunk,
                &mut seeds_cva,
                &mut seeds_tot,
                &mut seeds_t0,
            );
            let mut dummy_t = Vec::new();
            let mut dummy_0 = Vec::new();
            collect_berm_exercise_seeds_simd(
                &pricing,
                &primal.berm_policies,
                omega_kva,
                omega_tot,
                omega_t0,
                np,
                base_path,
                valid_lanes,
                states_chunk,
                num_chunk,
                &mut seeds_kva,
                &mut dummy_t,
                &mut dummy_0,
            );

            if !cot_kva.berm_ir.is_empty() || !cot_tot.berm_ir.is_empty() {
                for (i, pol) in primal.berm_policies.iter().enumerate() {
                    for (j, &sk) in pol.ex_sim_indices.iter().enumerate() {
                        let mut delta = None;
                        let start = j * np + base_path;
                        for (cot, seeds) in [(cot_kva, &mut seeds_kva), (cot_tot, &mut seeds_tot)] {
                            let Some(weights) = cot.berm_ir.get(i) else {
                                continue;
                            };
                            let part = &weights[start..start + valid_lanes];
                            if part.iter().any(|&v| v != 0.) {
                                let mut w = [0.; CG_XVA_SIMD_LANES];
                                w[..valid_lanes].copy_from_slice(part);
                                let d = delta.get_or_insert_with(|| {
                                    exercise_ir_delta(
                                        &pricing,
                                        pol,
                                        j,
                                        &states_chunk[sk * state_dim..],
                                        num_chunk[sk],
                                    )
                                });
                                seeds.push((*d, F64x8::from_array(w)));
                            }
                        }
                    }
                }
            }

            let chunk_base_len = SimdTapeScope::with_active(|tape| tape.len());
            peak_tape_ops = peak_tape_ops.max(chunk_base_len);
            let sweep_ctx = ChunkSweepCtx {
                chunk_base_len,
                mark: prefix_tape_ops,
                base_path,
                valid_lanes,
                n_paths: np,
                active_seed,
            };

            if (any_dv_dx || any_reset || any_berm_reset) && reset_chunk.len() != reset_slots.len()
            {
                return Err(DynamicCapitalKvaError::InvalidInput(format!(
                    "SIMD reset slot count mismatch: got {}, expected {}",
                    reset_chunk.len(),
                    reset_slots.len()
                )));
            }

            let prop_one = |acc: &mut SimdAdjointAccumulator,
                            cot: &DynMetricCotangents,
                            bm: &[(TapeVar8, F64x8)],
                            pk: &mut usize|
             -> DynResult<()> {
                let extra: [(&[TapeVar8], &[f64]); 7] = [
                    (&cfd_chunk, &cot.cf_date_cot),
                    (&sc_chunk, &cot.d_sc_path),
                    (&sb_chunk, &cot.d_sb_path),
                    (&opt_fwd_chunk, &cot.bar_opt_fwd_flat),
                    (&dv_dx_chunk, &cot.bar_dv_dx_flat),
                    (
                        if any_dv_dx || any_reset || any_berm_reset {
                            &reset_chunk
                        } else {
                            &[]
                        },
                        &cot.bar_reset_flat,
                    ),
                    (&berm_reset_chunk, &cot.bar_berm_reset_flat),
                ];
                propagate_chunk_metric(
                    acc,
                    &sweep_ctx,
                    pk,
                    &v_chunk,
                    &cf_chunk,
                    &n0_chunk,
                    states_chunk,
                    &grid.exp_to_sim,
                    state_dim,
                    Some((&cot.alpha_v, &cot.beta_n0)),
                    Some(&cot.cf_cot),
                    &extra,
                    Some(&cot.gamma_state),
                    bm,
                )?;
                Ok(())
            };

            prop_one(&mut acc_cva, cot_cva, &seeds_cva, &mut peak_tape_ops)?;
            prop_one(&mut acc_kva, cot_kva, &seeds_kva, &mut peak_tape_ops)?;
            prop_one(&mut acc_tot, cot_tot, &seeds_tot, &mut peak_tape_ops)?;
            if !seeds_t0.is_empty() {
                propagate_chunk_metric(
                    &mut acc_t0,
                    &sweep_ctx,
                    &mut peak_tape_ops,
                    &v_chunk,
                    &cf_chunk,
                    &n0_chunk,
                    states_chunk,
                    &grid.exp_to_sim,
                    state_dim,
                    None,
                    None,
                    &[],
                    None,
                    &seeds_t0,
                )?;
            }
            SimdTapeScope::rewind_to_mark();
        }

        // Prefix-level seeds in lane 0 + mark-to-start sweep.
        let lane0_seed = |w: f64| F64x8::from_array([w, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        SimdTapeScope::with_active(|tape| -> DynResult<()> {
            let seed_prefix =
                |acc: &mut SimdAdjointAccumulator, var: TapeVar8, w: f64| -> DynResult<()> {
                    if w != 0.0 && var.idx != CONST_IDX {
                        acc.try_propagate_to_mark_with_seed(tape, var, lane0_seed(w))
                            .map_err(|e| DynamicCapitalKvaError::InvalidConfig(e.to_string()))?;
                    }
                    Ok(())
                };
            for (acc, cot) in [
                (&mut acc_cva, cot_cva),
                (&mut acc_kva, cot_kva),
                (&mut acc_tot, cot_tot),
            ] {
                for m in 0..nt {
                    seed_prefix(acc, pfx.df0_8[m], cot.d_df0[m])?;
                    seed_prefix(acc, pfx.sc_8[m], cot.d_sc0[m])?;
                    seed_prefix(acc, pfx.sb_8[m], cot.d_sb0[m])?;
                }
                for (v, w) in [
                    (pfx.t0_8, cot.alpha_t0),
                    (pfx.handles.funding_borrow_spread, cot.d_borrow),
                    (pfx.handles.funding_lend_spread, cot.d_lend),
                    (pfx.handles.im_funding_spread, cot.d_im),
                ] {
                    seed_prefix(acc, v, w)?;
                }
                for (f, &w) in cot.d_fx_addon.iter().enumerate() {
                    seed_prefix(acc, pfx.handles.fx_spots[f], w)?;
                }
            }
            seed_prefix(&mut acc_t0, pfx.t0_8, 1.0)?;

            acc_cva.propagate_mark_to_start(tape);
            acc_kva.propagate_mark_to_start(tape);
            acc_tot.propagate_mark_to_start(tape);
            acc_t0.propagate_mark_to_start(tape);
            Ok(())
        })?;

        let extract_corr = |adj: &SimdAdjointResult| -> DynResult<Vec<Vec<f64>>> {
            if corr_pairs.is_empty() {
                return Ok(Vec::new());
            }
            let mut dc = vec![vec![0.0; corr_dim]; corr_dim];
            for (&(i, j), &var) in corr_pairs.iter().zip(&pfx.extra_vars) {
                let g = adj.reduce_lanes_to_f64(var.idx);
                if !g.is_finite() {
                    return Err(DynamicCapitalKvaError::NonFinite(
                        "correlation adjoint".into(),
                    ));
                }
                (dc[i][j], dc[j][i]) = (g, g);
            }
            Ok(dc)
        };
        let check_fin = |c: &DynMetricCotangents| -> DynResult<()> {
            let csa_ok = [
                c.csa.d_threshold_call,
                c.csa.d_threshold_post,
                c.csa.d_mta_call,
                c.csa.d_mta_post,
                c.csa.d_independent_amount,
                c.csa.d_csa_spread,
            ]
            .iter()
            .all(|x| x.is_finite());
            if !csa_ok || !c.capital.all_finite() {
                return Err(DynamicCapitalKvaError::NonFinite(
                    "CSA or capital parameter gradient".into(),
                ));
            }
            Ok(())
        };
        check_fin(cot_cva)?;
        check_fin(cot_kva)?;
        check_fin(cot_tot)?;

        let (r_cva, r_kva, r_tot, r_t0) = (
            acc_cva.into_result(),
            acc_kva.into_result(),
            acc_tot.into_result(),
            acc_t0.into_result(),
        );
        let mk_bundle = |r: &SimdAdjointResult,
                         csa: CgXvaCsaGradients,
                         capital: DynamicCapitalParamGradients|
         -> DynResult<DynamicCapitalGradientBundle> {
            Ok(DynamicCapitalGradientBundle {
                ext: extract_extended_gradient_bundle_from_simd(r, &pfx.handles)?,
                d_correlation: extract_corr(r)?,
                csa,
                capital,
            })
        };
        Ok((
            mk_bundle(&r_cva, cot_cva.csa, cot_cva.capital)?,
            mk_bundle(&r_kva, cot_kva.csa, cot_kva.capital)?,
            mk_bundle(&r_tot, cot_tot.csa, cot_tot.capital)?,
            mk_bundle(
                &r_t0,
                CgXvaCsaGradients::default(),
                DynamicCapitalParamGradients::default(),
            )?,
            CgXvaSimdAadDiagnostics {
                simd_lanes: CG_XVA_SIMD_LANES,
                n_simd_chunks: n_chunks,
                prefix_tape_ops,
                peak_tape_ops,
            },
        ))
    });
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
    res
}
