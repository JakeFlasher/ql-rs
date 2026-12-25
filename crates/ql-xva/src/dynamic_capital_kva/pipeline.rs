//! Generic `<T: Real>` Dynamic Pathwise Basel III / Endgame Capital-Integrated XVA Pipeline,
//! Albanese–Crépey Backward Fungible-Reserve KVA Recursion, Coupled FCA, and 1-Pass Euler Allocation.

use super::*;

// ===========================================================================
// 1. Generic `<T: Real>` Valuation Entry Point
// ===========================================================================

/// Evaluates the full Dynamic Pathwise Basel III / Endgame Capital-Integrated XVA Engine
/// over generic `T: Real` (`f64`, `Dual<N>`, `TapeVar`).
///
/// Wraps execution in [`TapeScope::rollback_on_err`] so failed or invalid evaluations leave
/// any active reverse-mode tape untouched.
pub fn try_evaluate_dynamic_capital_kva<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    options: &DynamicCapitalKvaOptions<T>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> DynResult<DynamicCapitalKvaValuation<T>> {
    TapeScope::rollback_on_err(|| {
        let bundle = evaluate_dynamic_primal_bundle(
            config,
            market,
            extensions,
            options,
            trades,
            exposure_times,
            false,
        )?;
        Ok(bundle.valuation)
    })
}

pub(crate) struct DynPrimalPathData<T: Real> {
    pub(crate) curves: Vec<ZeroCurve<T>>,
    pub(crate) cam: CrossAssetModel<T>,
    pub(crate) grid: CgSimulationGrid<T>,
    pub(crate) n0: Vec<T>,
    pub(crate) sc: Vec<T>,
    pub(crate) sb: Vec<T>,
    pub(crate) exp_states: Vec<T>,
    pub(crate) t0_mtm: T,
    pub(crate) v_all: Vec<T>,
    pub(crate) cf_all: Vec<T>,
    pub(crate) berm_policies: Vec<FittedBermudanPolicy>,
    pub(crate) saccr_layout: DynSaccrLayout<T>,
    pub(crate) sa_cva_layout: DynSaCvaLayout,
    pub(crate) fmap: FactorMappingSchedule,
    pub(crate) dv_dx_all: Vec<T>,
    pub(crate) resets_all: Vec<Vec<TradeResetDeriv<T>>>,
    pub(crate) j_step: Vec<Vec<f64>>,
    pub(crate) valuation: DynamicCapitalKvaValuation<T>,
    pub(crate) pass1_cache: Option<Pass1ReverseCache>,
}

pub(crate) fn evaluate_dynamic_primal_bundle<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    options: &DynamicCapitalKvaOptions<T>,
    trades: &[CgXvaTradeSpec],
    times: &[f64],
    record_cache: bool,
) -> DynResult<DynPrimalPathData<T>> {
    validate_cg_inputs_ext(config, market, extensions, trades, times)?;
    options.validate(market, extensions, trades.len())?;

    let (curves, inf_curves, cam) = build_curves_and_cam_ext(market, extensions)?;
    let precomp = TradeEvalPrecomp::build(&cam, &inf_curves, extensions, trades, times)?;
    let grid = if let Some(jy) = &options.inf_jy {
        let mut sim_times = build_sim_grid(trades, times);
        let max_exp = times.last().copied().unwrap_or(0.0);
        for tr in &jy.trades {
            if tr.maturity > 0.0 && tr.maturity <= max_exp + time_tol(max_exp) {
                sim_times.push(tr.maturity);
            }
        }
        sim_times.sort_by(f64::total_cmp);
        sim_times.dedup_by(|a, b| (*a - *b).abs() <= time_tol(a.abs().max(b.abs())));
        CgSimulationGrid::from_sim_grid(config, sim_times, times, &cam, &curves)?
    } else {
        CgSimulationGrid::new(config, trades, times, &cam, &curves)?
    };
    let (states, nums) = grid.simulate(&cam, &curves, &cam.initial_state())?;
    let np = config.n_paths;
    let nt = times.len();
    let dim = cam.state_dim();
    let n_tr = trades.len();
    let n_jy_tr = options.inf_jy.as_ref().map_or(0, |j| j.trades.len());
    let total_tr = n_tr + n_jy_tr;
    let want_euler = options.compute_euler_allocation && total_tr > 0;
    let need_cfd = options.need_cf_date();

    let (m_f64, ext_f64) = (primal_market(market), extensions.primal_extensions());
    let mut t0_per_trade = vec![T::zero(); total_tr];
    let x0 = cam.initial_state();
    for (ti, tr) in trades.iter().enumerate() {
        t0_per_trade[ti] = eval_trade_at_ext(
            &cam,
            &curves,
            tr,
            &precomp.entries[ti],
            0,
            0.0,
            &x0,
            |k, _| Some(x0[k]),
        );
    }

    // Optional InfJy 2-factor inflation simulation & ZCIIS pricing.
    let inf_jy_sim = if let Some(jy) = &options.inf_jy {
        let sim = simulate_inf_jy_overlay(
            jy,
            &cam,
            &curves[0],
            &grid.times,
            &grid.exp_to_sim,
            times,
            &states,
            &nums,
            np,
            config.seed,
            need_cfd,
        )?;
        for (ji, &v0) in sim.t0_per_trade.iter().enumerate() {
            t0_per_trade[n_tr + ji] = v0;
        }
        Some(sim)
    } else {
        None
    };

    let mut v_all = path_buffer(nt, np, 1, T::zero())?;
    let mut cf_all = path_buffer(nt, np, 1, T::zero())?;
    let mut cf_date_all = vec![T::zero(); if need_cfd { nt * np } else { 0 }];
    let mut v_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut cf_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut cf_date_tr = vec![
        T::zero();
        if want_euler && need_cfd {
            total_tr * nt * np
        } else {
            0
        }
    ];

    // Fit Bermudan swaption AMC policies once in f64 (Danskin envelope).
    let mut berm_policies = Vec::new();
    let mut berm_mtm: Vec<Vec<T>> = Vec::new();
    if trades
        .iter()
        .any(|t| matches!(t, CgXvaTradeSpec::BermudanSwaption(_)))
    {
        let (cf, _, camf) = build_curves_and_cam_ext(&m_f64, &ext_f64)?;
        let sf: Vec<f64> = states.iter().map(|x| x.val()).collect();
        let nf: Vec<f64> = nums.iter().map(|x| x.val()).collect();
        for (ti, tr) in trades.iter().enumerate() {
            if let CgXvaTradeSpec::BermudanSwaption(b) = tr {
                berm_policies.push(
                    fit_single_bermudan_policy(
                        ti,
                        b,
                        &camf,
                        &cf,
                        &grid.times,
                        times,
                        &grid.exp_to_sim,
                        np,
                        &sf,
                        &nf,
                    )?
                    .0,
                );
            }
        }
        for pol in &berm_policies {
            let fp = CgXvaFrozenBermudanPolicy {
                n_paths: np,
                exposure_times: times.to_vec(),
                policies: vec![pol.clone()],
            };
            let (bt0, bm, bcf) = eval_frozen_policy_on_states(
                &fp,
                &cam,
                &curves,
                &grid.times,
                times,
                &grid.exp_to_sim,
                np,
                &states,
                &nums,
            );
            t0_per_trade[pol.trade_idx] = bt0;
            let off = pol.trade_idx * nt * np;
            for i in 0..(nt * np) {
                v_all[i] += bm[i];
                cf_all[i] += bcf[i];
                if want_euler {
                    v_tr[off + i] += bm[i];
                    cf_tr[off + i] += bcf[i];
                }
            }
            berm_mtm.push(bm);
            if need_cfd {
                let mut prev_t = 0.0;
                for (m, (&t_m, &sk)) in times.iter().zip(&grid.exp_to_sim).enumerate() {
                    let t_lo_opt = date_window_lo(t_m, prev_t);
                    prev_t = t_m;
                    let Some(t_lo) = t_lo_opt else { continue };
                    for p in 0..np {
                        let Some(j) = pol.tau_star[p].filter(|&j| pol.ex_sim_indices[j] <= sk)
                        else {
                            continue;
                        };
                        let cfd = match pol.settlement {
                            BermudanSettlement::Physical => {
                                eval_vanilla_swap_cashflows_in_interval(
                                    &cam,
                                    &curves,
                                    &pol.ex_swaps[j],
                                    t_lo.max(pol.ex_times[j]),
                                    t_m,
                                    &grid.times,
                                    &states[p * dim..],
                                    np * dim,
                                    &nums[p..],
                                    np,
                                    nums[sk * np + p],
                                )
                            }
                            BermudanSettlement::CashSettled => {
                                if time_in_interval(pol.ex_times[j], t_lo, t_m) {
                                    bcf[m * np + p]
                                } else {
                                    T::zero()
                                }
                            }
                        };
                        cf_date_all[m * np + p] += cfd;
                        if want_euler {
                            cf_date_tr[off + m * np + p] += cfd;
                        }
                    }
                }
            }
        }
    }

    let t0_mtm = t0_per_trade.iter().copied().fold(T::zero(), |a, x| a + x);

    // Evaluate non-Bermudan trades + analytical state gradients across all exposure dates & paths.
    let need_surrogate = matches!(
        options.capital.cva_capital_method,
        DynamicCvaCapitalMethod::SaCva
    ) || options.capital.fca_cva_deduction_weight.val() > 0.0
        || options
            .capital
            .fca_cva_deduction_weight
            .has_nonzero_derivative_lanes()
        || options.record_t0_snapshot
        || record_cache;

    let saccr_layout = build_saccr_layout(market, extensions, options, trades);
    let sa_cva_layout = build_sa_cva_layout(market, extensions, options)?;
    let fmap = build_factor_mapping_schedule(&cam, &saccr_layout, &sa_cva_layout, trades, times);

    let mut dv_dx_all = vec![T::zero(); if need_surrogate { nt * np * dim } else { 0 }];
    let mut dv_dx_tr = vec![
        T::zero();
        if need_surrogate && want_euler {
            total_tr * nt * np * dim
        } else {
            0
        }
    ];
    let mut resets_all: Vec<Vec<TradeResetDeriv<T>>> = if need_surrogate {
        vec![Vec::new(); nt * np]
    } else {
        Vec::new()
    };
    let mut opt_fwds = vec![T::zero(); nt * np * saccr_layout.n_opt_obs];
    let opt_fwds_t0 = eval_option_fwds_at(
        &cam,
        &curves,
        trades,
        &saccr_layout,
        &berm_policies,
        0.0,
        0,
        0,
        &x0,
    );

    let mut prev_t = 0.0_f64;
    for (m, (&t_m, &sk)) in times.iter().zip(&grid.exp_to_sim).enumerate() {
        let dt = t_m - prev_t;
        let t_dlo = need_cfd.then(|| date_window_lo(t_m, prev_t)).flatten();
        for p in 0..np {
            let n0_m = nums[sk * np + p];
            let st = &states[(sk * np + p) * dim..(sk * np + p + 1) * dim];
            let idx = m * np + p;
            let st_at =
                |i, t| nearest_time_index(&grid.times, t).map(|rk| states[(rk * np + p) * dim + i]);

            if saccr_layout.n_opt_obs > 0 {
                let fwds = eval_option_fwds_at(
                    &cam,
                    &curves,
                    trades,
                    &saccr_layout,
                    &berm_policies,
                    t_m,
                    sk,
                    p,
                    st,
                );
                let off = idx * saccr_layout.n_opt_obs;
                opt_fwds[off..off + saccr_layout.n_opt_obs].copy_from_slice(&fwds);
            }

            for (ti, tr) in trades.iter().enumerate() {
                if matches!(tr, CgXvaTradeSpec::BermudanSwaption(_)) {
                    continue;
                }
                let vt = eval_trade_at_ext(
                    &cam,
                    &curves,
                    tr,
                    &precomp.entries[ti],
                    m + 1,
                    t_m,
                    st,
                    st_at,
                );
                let cft = if dt > 0.0 {
                    eval_trade_cashflows_in_interval_ext(
                        &cam,
                        &curves,
                        tr,
                        &precomp.entries[ti],
                        prev_t,
                        t_m,
                        &grid.times,
                        &states[p * dim..],
                        np * dim,
                        &nums[p..],
                        np,
                        n0_m,
                    )
                } else {
                    T::zero()
                };
                let cfd = t_dlo.map_or_else(T::zero, |lo| {
                    eval_trade_cashflows_in_interval_ext(
                        &cam,
                        &curves,
                        tr,
                        &precomp.entries[ti],
                        lo,
                        t_m,
                        &grid.times,
                        &states[p * dim..],
                        np * dim,
                        &nums[p..],
                        np,
                        n0_m,
                    )
                });
                v_all[idx] += vt;
                cf_all[idx] += cft;
                if need_cfd {
                    cf_date_all[idx] += cfd;
                }
                if want_euler {
                    let ti_idx = (ti * nt + m) * np + p;
                    v_tr[ti_idx] = vt;
                    cf_tr[ti_idx] = cft;
                    if need_cfd {
                        cf_date_tr[ti_idx] = cfd;
                    }
                }
                if need_surrogate {
                    let g_off = idx * dim;
                    let mut tr_grad = vec![T::zero(); dim];
                    eval_trade_state_grad_ext(
                        &cam,
                        &curves,
                        tr,
                        &precomp.entries[ti],
                        m + 1,
                        t_m,
                        st,
                        st_at,
                        ti,
                        &mut tr_grad,
                        &mut resets_all[idx],
                    );
                    for d in 0..dim {
                        dv_dx_all[g_off + d] += tr_grad[d];
                    }
                    if want_euler {
                        let off = ((ti * nt + m) * np + p) * dim;
                        dv_dx_tr[off..off + dim].copy_from_slice(&tr_grad);
                    }
                }
            }

            // Add Bermudan state gradients (physical swap post-exercise; continuation pre-exercise).
            if need_surrogate && !berm_policies.is_empty() {
                for (bi, pol) in berm_policies.iter().enumerate() {
                    let mut tr_grad = vec![T::zero(); dim];
                    eval_bermudan_state_grad(
                        &cam,
                        &curves,
                        bi,
                        pol,
                        m,
                        sk,
                        p,
                        t_m,
                        st,
                        berm_mtm[bi][idx],
                        st_at,
                        &mut tr_grad,
                        &mut resets_all[idx],
                    );
                    let g_off = idx * dim;
                    for d in 0..dim {
                        dv_dx_all[g_off + d] += tr_grad[d];
                    }
                    if want_euler {
                        let off = ((pol.trade_idx * nt + m) * np + p) * dim;
                        for d in 0..dim {
                            dv_dx_tr[off + d] += tr_grad[d];
                        }
                    }
                }
            }

            // Add optional InfJy ZCIIS trade MtMs, cashflows, and nominal-IR state gradients.
            if let Some(jy_sim) = &inf_jy_sim {
                v_all[idx] += jy_sim.v_all[idx];
                cf_all[idx] += jy_sim.cf_all[idx];
                if need_cfd {
                    cf_date_all[idx] += jy_sim.cf_date_all[idx];
                }
                if want_euler {
                    for ji in 0..n_jy_tr {
                        let ti_idx = ((n_tr + ji) * nt + m) * np + p;
                        let jy_idx = (ji * nt + m) * np + p;
                        v_tr[ti_idx] = jy_sim.v_tr[jy_idx];
                        cf_tr[ti_idx] = jy_sim.cf_tr[jy_idx];
                        if need_cfd {
                            cf_date_tr[ti_idx] = jy_sim.cf_date_tr[jy_idx];
                        }
                    }
                }
                if need_surrogate {
                    let z0_i = cam.ir_state_idx(0);
                    dv_dx_all[idx * dim + z0_i] += jy_sim.dv_dz0_all[idx];
                    if want_euler {
                        for ji in 0..n_jy_tr {
                            let off = (((n_tr + ji) * nt + m) * np + p) * dim;
                            dv_dx_tr[off + z0_i] += jy_sim.dv_dz0_tr[(ji * nt + m) * np + p];
                        }
                    }
                }
            }
        }
        prev_t = t_m;
    }

    // Exposure path states: numeraire N0, marginal/WWR survival Sc & Sb, states at exposure times.
    let mut n0 = path_buffer(nt, np, 1, T::one())?;
    let mut sc = path_buffer(nt, np, 1, T::one())?;
    let mut sb = path_buffer(nt, np, 1, T::one())?;
    let mut exp_states = path_buffer(nt, np, dim, T::zero())?;
    let v_dom_c: Vec<T> = options.wwr.cpty_cr_idx.map_or_else(Vec::new, |k| {
        times
            .iter()
            .map(|&t| compute_cr_v_dom(&cam, k, t))
            .collect()
    });
    let v_dom_b: Vec<T> = options.wwr.own_cr_idx.map_or_else(Vec::new, |k| {
        times
            .iter()
            .map(|&t| compute_cr_v_dom(&cam, k, t))
            .collect()
    });
    for (m, (&t_m, &sk)) in times.iter().zip(&grid.exp_to_sim).enumerate() {
        let sc0 = market.cpty_hazard.survival_probability(t_m);
        let sb0 = market.own_hazard.survival_probability(t_m);
        for p in 0..np {
            let idx = m * np + p;
            let st = &states[(sk * np + p) * dim..(sk * np + p + 1) * dim];
            n0[idx] = nums[sk * np + p];
            exp_states[idx * dim..(idx + 1) * dim].copy_from_slice(st);
            sc[idx] = options.wwr.cpty_cr_idx.map_or(sc0, |k| {
                let (zi, yi) = cam.cr_state_indices(k);
                sc0 * (-cam.cr[k].h(t_m) * st[zi] + st[yi] - v_dom_c[m]).exp()
            });
            sb[idx] = options.wwr.own_cr_idx.map_or(sb0, |k| {
                let (zi, yi) = cam.cr_state_indices(k);
                sb0 * (-cam.cr[k].h(t_m) * st[zi] + st[yi] - v_dom_b[m]).exp()
            });
        }
    }

    // Cumulative CAM step transition matrices J_{step} between consecutive exposure times.
    let j_step = build_cumulative_a_matrices(&grid, dim, nt);

    // Optional legacy static add-on schedule (used only in StaticAddonLegacy mode).
    let (legacy_addon_tr, legacy_addon_agg, legacy_addon_dfx) =
        if options.capital.saccr_mode == DynamicSaCcrMode::StaticAddonLegacy {
            build_addon_schedule_from_specs(
                &options.capital.legacy_trade_addons,
                trades,
                market,
                extensions,
                times,
                options.csa.is_some() || market.csa_threshold.is_some(),
                config.mpor_years,
            )
        } else {
            (
                Vec::new(),
                vec![T::zero(); nt],
                vec![0.0; nt * market.fx_spots.len()],
            )
        };

    // Execute full dynamic capital, differential-surrogate SA-CVA, output-floor, LR, KVA recursion,
    // coupled FCA, MVA, and Euler allocation pipeline.
    let (valuation, pass1_cache) = run_dynamic_capital_pipeline(&PipelineInputs {
        config,
        market,
        options,
        curves: &curves,
        cam: &cam,
        grid: &grid,
        times,
        saccr_layout: &saccr_layout,
        sa_cva_layout: &sa_cva_layout,
        fmap: &fmap,
        j_step: &j_step,
        berm_policies: &berm_policies,
        t0_mtm,
        t0_per_trade: &t0_per_trade,
        v_all: &v_all,
        cf_all: &cf_all,
        cf_date_all: &cf_date_all,
        v_tr: &v_tr,
        cf_tr: &cf_tr,
        cf_date_tr: &cf_date_tr,
        n0: &n0,
        sc: &sc,
        sb: &sb,
        exp_states: &exp_states,
        opt_fwds: &opt_fwds,
        opt_fwds_t0: &opt_fwds_t0,
        dv_dx_all: &dv_dx_all,
        dv_dx_tr: &dv_dx_tr,
        resets_all: &resets_all,
        inf_jy_sim: inf_jy_sim.as_ref(),
        legacy_addon_tr: &legacy_addon_tr,
        legacy_addon_agg: &legacy_addon_agg,
        legacy_addon_dfx: &legacy_addon_dfx,
        want_euler,
        record_cache,
    })?;

    Ok(DynPrimalPathData {
        curves,
        cam,
        grid,
        n0,
        sc,
        sb,
        exp_states,
        t0_mtm,
        v_all,
        cf_all,
        berm_policies,
        saccr_layout,
        sa_cva_layout,
        fmap,
        dv_dx_all,
        resets_all,
        j_step,
        valuation,
        pass1_cache,
    })
}

/// Builds the step-to-step CAM state transition matrices `J_step[m]` (`dim x dim` row-major)
/// mapping `X(t_{m-1}) -> X(t_m)` (with `t_{-1} = 0.0` at `sim_k = 0`).
pub(crate) fn build_cumulative_a_matrices<T: Real>(
    grid: &CgSimulationGrid<T>,
    dim: usize,
    nt: usize,
) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(nt);
    let mut prev_sk = 0usize;
    let steps = grid.propagator.as_ref().map(|p| p.steps());
    for &sk in grid.exp_to_sim.iter().take(nt) {
        let mut mat = vec![0.0; dim * dim];
        for i in 0..dim {
            mat[i * dim + i] = 1.0;
        }
        if let Some(st_slice) = steps {
            for step in &st_slice[prev_sk..sk] {
                let mut next = vec![0.0; dim * dim];
                for r in 0..dim {
                    for c in 0..dim {
                        let mut s = 0.0;
                        for k in 0..dim {
                            s += step.a_matrix[r * dim + k].val() * mat[k * dim + c];
                        }
                        next[r * dim + c] = s;
                    }
                }
                mat = next;
            }
        }
        out.push(mat);
        prev_sk = sk;
    }
    out
}

/// Enforces exact per-node Euler conservation $\sum_i x_i = \text{target}$ by scaling
/// proportionally when $|\sum_i x_i| > \text{EULER\_ZERO\_TOL}$, or distributing by $|x_i|$
/// (and structurally active fallback weights when all $|x_i| \approx 0$) so zero-notional and
/// pre-grid-matured trades remain identically `0.0`.
#[inline]
fn enforce_euler_sum<T: Real>(
    buf: &mut [T],
    n_tr: usize,
    stride: usize,
    idx: usize,
    target: T,
    sum: T,
    fallback_weights: &[f64],
) {
    let rem = target - sum;
    if rem.val().abs() <= 1e-15 {
        return;
    }
    if sum.val().abs() > EULER_ZERO_TOL {
        let scale = target / sum;
        for ti in 0..n_tr {
            buf[ti * stride + idx] *= scale;
        }
    } else {
        let sum_abs: f64 = (0..n_tr).map(|ti| buf[ti * stride + idx].val().abs()).sum();
        if sum_abs > EULER_ZERO_TOL {
            for ti in 0..n_tr {
                let w = buf[ti * stride + idx].val().abs() / sum_abs;
                if w > 0.0 {
                    buf[ti * stride + idx] += rem * T::from_f64(w);
                }
            }
        } else {
            for (ti, &w) in fallback_weights.iter().enumerate().take(n_tr) {
                if w > 0.0 {
                    buf[ti * stride + idx] += rem * T::from_f64(w);
                }
            }
        }
    }
}

/// Computes normalized fallback allocation weights for residual collateral/capital when all
/// per-trade terms vanish simultaneously: prefers trades with non-zero exposure-grid MTM,
/// then structurally active trades (non-zero $t=0$ MTM, cashflows, or SA-CCR notional), and
/// falls back to `1 / total_tr` only if every trade is identically inactive.
fn compute_euler_fallback_weights<T: Real>(inp: &PipelineInputs<'_, T>) -> Vec<f64> {
    let total_tr = inp.t0_per_trade.len();
    if !inp.want_euler || total_tr == 0 {
        return Vec::new();
    }
    let stride = inp.times.len() * inp.config.n_paths;
    let mut live_mtm = vec![false; total_tr];
    let mut active = vec![false; total_tr];
    for (ti, &t0_i) in inp.t0_per_trade.iter().enumerate() {
        let off = ti * stride;
        let has_grid_mtm = inp.v_tr.len() >= off + stride
            && inp.v_tr[off..off + stride]
                .iter()
                .any(|v| v.val().abs() > 0.0);
        live_mtm[ti] = has_grid_mtm;
        let has_cf = (inp.cf_tr.len() >= off + stride
            && inp.cf_tr[off..off + stride]
                .iter()
                .any(|v| v.val().abs() > 0.0))
            || (inp.cf_date_tr.len() >= off + stride
                && inp.cf_date_tr[off..off + stride]
                    .iter()
                    .any(|v| v.val().abs() > 0.0));
        let has_notional = inp
            .saccr_layout
            .trades
            .get(ti)
            .is_some_and(|tm| tm.base_notional.val().abs() > 0.0);
        active[ti] = has_grid_mtm || t0_i.val().abs() > 0.0 || has_cf || has_notional;
    }
    let n_live = live_mtm.iter().filter(|&&b| b).count();
    if n_live > 0 {
        let w = 1.0 / n_live as f64;
        return live_mtm
            .into_iter()
            .map(|b| if b { w } else { 0.0 })
            .collect();
    }
    let n_active = active.iter().filter(|&&b| b).count();
    if n_active > 0 {
        let w = 1.0 / n_active as f64;
        return active
            .into_iter()
            .map(|b| if b { w } else { 0.0 })
            .collect();
    }
    vec![1.0 / total_tr as f64; total_tr]
}

// ===========================================================================
// 2. Staged Dynamic Capital Pipeline
// ===========================================================================

struct PipelineInputs<'a, T: Real> {
    config: &'a CgXvaConfig,
    market: &'a CgXvaMarketInputs<T>,
    options: &'a DynamicCapitalKvaOptions<T>,
    curves: &'a [ZeroCurve<T>],
    cam: &'a CrossAssetModel<T>,
    grid: &'a CgSimulationGrid<T>,
    times: &'a [f64],
    saccr_layout: &'a DynSaccrLayout<T>,
    sa_cva_layout: &'a DynSaCvaLayout,
    fmap: &'a FactorMappingSchedule,
    j_step: &'a [Vec<f64>],
    berm_policies: &'a [FittedBermudanPolicy],
    t0_mtm: T,
    t0_per_trade: &'a [T],
    v_all: &'a [T],
    cf_all: &'a [T],
    cf_date_all: &'a [T],
    v_tr: &'a [T],
    cf_tr: &'a [T],
    cf_date_tr: &'a [T],
    n0: &'a [T],
    sc: &'a [T],
    sb: &'a [T],
    exp_states: &'a [T],
    opt_fwds: &'a [T],
    opt_fwds_t0: &'a [T],
    dv_dx_all: &'a [T],
    dv_dx_tr: &'a [T],
    resets_all: &'a [Vec<TradeResetDeriv<T>>],
    inf_jy_sim: Option<&'a InfJyPathSim<T>>,
    legacy_addon_tr: &'a [T],
    legacy_addon_agg: &'a [T],
    legacy_addon_dfx: &'a [f64],
    want_euler: bool,
    record_cache: bool,
}

struct CsaExposureStage<T: Real> {
    dts: Vec<f64>,
    c_all: Vec<T>,
    exp_net: Vec<T>,
    c_tr: Vec<T>,
    exp_tr: Vec<T>,
    csa_th: Vec<f64>,
    csa_dmta: Vec<f64>,
    csa_vlag: Vec<f64>,
    csa_d: Vec<f64>,
    csa_icall: Vec<bool>,
}

fn compute_csa_and_exposures<T: Real>(
    inp: &PipelineInputs<'_, T>,
    fallback_weights: &[f64],
) -> DynResult<CsaExposureStage<T>> {
    let (nt, np) = (inp.times.len(), inp.config.n_paths);
    let total_tr = inp.t0_per_trade.len();
    let has_csa = inp.options.csa.is_some();
    let lag = inp.options.csa.as_ref().map_or(0, |c| c.mpor_steps);
    let inc_cf = inp
        .options
        .csa
        .as_ref()
        .is_some_and(|c| c.include_mpor_cashflow_gap);

    let mut c_all = path_buffer(nt, np, 1, T::zero())?;
    let mut exp_net = path_buffer(nt, np, 1, T::zero())?;
    let mut csa_th = vec![0.0; if inp.record_cache { nt * np } else { 0 }];
    let mut csa_dmta = vec![0.0; if inp.record_cache { nt * np } else { 0 }];
    let mut csa_vlag = vec![0.0; if inp.record_cache { nt * np } else { 0 }];
    let mut csa_d = vec![0.0; if inp.record_cache { nt * np } else { 0 }];
    let mut csa_icall = vec![false; if inp.record_cache { nt * np } else { 0 }];

    if let Some(csa) = &inp.options.csa {
        let c0 = eval_csa_target(inp.t0_mtm, csa);
        for p in 0..np {
            let mut cp = c0;
            for m in 0..nt {
                let idx = m * np + p;
                let vl = if m >= lag {
                    inp.v_all[(m - lag) * np + p]
                } else {
                    inp.t0_mtm
                };
                let tgt = eval_csa_target(vl, csa);
                let d = tgt - cp;
                if inp.record_cache {
                    let (th, dm, ic) = mta_partials(d.val(), csa);
                    (
                        csa_vlag[idx],
                        csa_d[idx],
                        csa_th[idx],
                        csa_dmta[idx],
                        csa_icall[idx],
                    ) = (vl.val(), d.val(), th, dm, ic);
                }
                let g = eval_mta_gate(d, csa);
                cp = if g.val() == 1.0 && !g.has_nonzero_derivative_lanes() {
                    tgt
                } else {
                    cp + g * d
                };
                c_all[idx] = cp;
            }
        }
    } else if let Some(h) = inp.market.csa_threshold {
        for i in 0..(nt * np) {
            let v = inp.v_all[i];
            c_all[i] = v - clamp_threshold(v, h);
        }
    }

    let mut dts = vec![0.0; nt];
    let mut prev_t = 0.0;
    for m in 0..nt {
        dts[m] = inp.times[m] - prev_t;
        prev_t = inp.times[m];
        for p in 0..np {
            let idx = m * np + p;
            let cfu = eval_unpaid_cf(
                inc_cf,
                lag,
                m,
                p,
                np,
                inp.n0[idx],
                inp.cf_all,
                inp.cf_date_all,
                inp.n0,
                0,
            );
            exp_net[idx] = inp.v_all[idx] - c_all[idx] + cfu;
        }
    }

    let mut exp_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];
    let mut c_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];
    if inp.want_euler {
        for m in 0..nt {
            let dt_pos = dts[m] > 0.0;
            for p in 0..np {
                let idx = m * np + p;
                let (v_ns, c_val, n0_m) = (inp.v_all[idx], c_all[idx], inp.n0[idx]);
                let v_lag = if !has_csa {
                    v_ns
                } else if m >= lag {
                    inp.v_all[(m - lag) * np + p]
                } else {
                    inp.t0_mtm
                };
                let use_lag = has_csa && v_lag.val().abs() > EULER_ZERO_TOL;
                let use_curr = !use_lag && v_ns.val().abs() > EULER_ZERO_TOL;
                let c_zero = c_val.val() == 0.0 && !c_val.has_nonzero_derivative_lanes();
                let mut abs_sum_fallback = 0.0_f64;
                let mut prev_c_sum = T::zero();
                let mut prev_c_abs_sum = 0.0_f64;
                if !c_zero && !use_lag && !use_curr {
                    for (ti, &t0_i) in inp.t0_per_trade.iter().enumerate() {
                        let off = ti * nt * np;
                        let v_ref = if has_csa {
                            if m >= lag {
                                inp.v_tr[off + (m - lag) * np + p]
                            } else {
                                t0_i
                            }
                        } else {
                            inp.v_tr[off + idx]
                        };
                        abs_sum_fallback += v_ref.val().abs();
                    }
                    if abs_sum_fallback <= EULER_ZERO_TOL && m > 0 {
                        let prev_idx = (m - 1) * np + p;
                        for ti in 0..total_tr {
                            let cp = c_tr[ti * nt * np + prev_idx];
                            prev_c_sum += cp;
                            prev_c_abs_sum += cp.val().abs();
                        }
                    }
                }
                let use_prev_signed = abs_sum_fallback <= EULER_ZERO_TOL
                    && m > 0
                    && prev_c_sum.val().abs() > EULER_ZERO_TOL;
                let use_prev_abs = !use_prev_signed
                    && abs_sum_fallback <= EULER_ZERO_TOL
                    && m > 0
                    && prev_c_abs_sum > EULER_ZERO_TOL;
                for (ti, &t0_i) in inp.t0_per_trade.iter().enumerate() {
                    let off = ti * nt * np;
                    let vi = inp.v_tr[off + idx];
                    let ci = if c_zero {
                        T::zero()
                    } else if use_lag {
                        c_val
                            * (if m >= lag {
                                inp.v_tr[off + (m - lag) * np + p]
                            } else {
                                t0_i
                            } / v_lag)
                    } else if use_curr {
                        c_val * (vi / v_ns)
                    } else if abs_sum_fallback > EULER_ZERO_TOL {
                        let v_ref = if has_csa {
                            if m >= lag {
                                inp.v_tr[off + (m - lag) * np + p]
                            } else {
                                t0_i
                            }
                        } else {
                            vi
                        };
                        let w = v_ref.val().abs() / abs_sum_fallback;
                        if w > 0.0 {
                            c_val * T::from_f64(w)
                        } else {
                            T::zero()
                        }
                    } else if use_prev_signed {
                        let cp = c_tr[off + (m - 1) * np + p];
                        if cp.val() == 0.0 && !cp.has_nonzero_derivative_lanes() {
                            T::zero()
                        } else {
                            c_val * (cp / prev_c_sum)
                        }
                    } else if use_prev_abs {
                        let w = c_tr[off + (m - 1) * np + p].val().abs() / prev_c_abs_sum;
                        if w > 0.0 {
                            c_val * T::from_f64(w)
                        } else {
                            T::zero()
                        }
                    } else {
                        let w = fallback_weights[ti];
                        if w > 0.0 {
                            c_val * T::from_f64(w)
                        } else {
                            T::zero()
                        }
                    };
                    let cfui = if dt_pos || lag == 0 {
                        eval_unpaid_cf(
                            inc_cf,
                            lag,
                            m,
                            p,
                            np,
                            n0_m,
                            inp.cf_tr,
                            inp.cf_date_tr,
                            inp.n0,
                            off,
                        )
                    } else {
                        T::zero()
                    };
                    c_tr[off + idx] = ci;
                    exp_tr[off + idx] = vi - ci + cfui;
                }
            }
        }
    }

    Ok(CsaExposureStage {
        dts,
        c_all,
        exp_net,
        c_tr,
        exp_tr,
        csa_th,
        csa_dmta,
        csa_vlag,
        csa_d,
        csa_icall,
    })
}

struct SaCcrStage<T: Real> {
    ead_all: Vec<T>,
    rc_all: Vec<T>,
    pfe_all: Vec<T>,
    addon_all: Vec<T>,
    em_lr_all: Vec<T>,
    ead_tr: Vec<T>,
    em_lr_tr: Vec<T>,
    saccr_cache: Vec<SaccrNodeCache>,
}

fn eval_pathwise_saccr_stage<T: Real>(
    inp: &PipelineInputs<'_, T>,
    csa_stage: &CsaExposureStage<T>,
    fallback_weights: &[f64],
) -> DynResult<SaCcrStage<T>> {
    let (nt, np, dim) = (inp.times.len(), inp.config.n_paths, inp.cam.state_dim());
    let total_tr = inp.t0_per_trade.len();
    let spec = &inp.options.capital;
    let n_fx = inp.market.fx_spots.len();

    let mut ead_all = path_buffer(nt, np, 1, T::zero())?;
    let mut rc_all = path_buffer(nt, np, 1, T::zero())?;
    let mut pfe_all = path_buffer(nt, np, 1, T::zero())?;
    let mut addon_all = path_buffer(nt, np, 1, T::zero())?;
    let mut em_lr_all = path_buffer(nt, np, 1, T::zero())?;
    let mut ead_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];
    let mut em_lr_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];
    let mut saccr_cache = Vec::with_capacity(if inp.record_cache { nt * np } else { 0 });

    let mut fx_buf = vec![T::one(); n_fx];
    let mut berm_ex_buf: Vec<Option<DynBermSaccrState>> = vec![None; inp.berm_policies.len()];

    for m in 0..nt {
        let t_m = inp.times[m];
        let sk = inp.grid.exp_to_sim[m];
        for p in 0..np {
            let idx = m * np + p;
            if spec.saccr_mode == DynamicSaCcrMode::StaticAddonLegacy {
                let a_m = inp.legacy_addon_agg[m];
                let e = csa_stage.exp_net[idx];
                let (rc_v, d_rc) = if e.val() > 0.0 {
                    (e, T::one())
                } else {
                    (T::zero(), T::zero())
                };
                let (pfe_v, dpe, dpa) = if a_m.val() <= 0.0 {
                    (T::zero(), T::zero(), T::zero())
                } else if e.val() >= 0.0 {
                    (a_m, T::zero(), T::one())
                } else {
                    let em = (e / (T::from_f64(1.9) * a_m)).exp();
                    let mul = T::from_f64(0.05) + T::from_f64(0.95) * em;
                    let dpe_v = T::from_f64(0.5) * em;
                    (mul * a_m, dpe_v, mul - (e / a_m) * dpe_v)
                };
                let al = T::from_f64(spec.saccr_alpha);
                rc_all[idx] = rc_v;
                addon_all[idx] = a_m;
                pfe_all[idx] = pfe_v;
                ead_all[idx] = al * (rc_v + pfe_v);
                em_lr_all[idx] = rc_v + pfe_v;
                if inp.want_euler {
                    for ti in 0..total_tr {
                        let ei = csa_stage.exp_tr[ti * nt * np + idx];
                        let rci = if e.val() > 0.0 { ei } else { T::zero() };
                        let ai = if ti < inp.legacy_addon_tr.len() / nt.max(1) {
                            inp.legacy_addon_tr[ti * nt + m]
                        } else {
                            T::zero()
                        };
                        let pfei = dpe * ei + dpa * ai;
                        ead_tr[ti * nt * np + idx] = al * (rci + pfei);
                        em_lr_tr[ti * nt * np + idx] = rci + pfei;
                    }
                }
                if inp.record_cache {
                    saccr_cache.push(SaccrNodeCache {
                        d_ead_d_exp: (al * (d_rc + dpe)).val(),
                        d_ead_d_addon: (al * dpa).val(),
                        d_em_d_exp: (d_rc + dpe).val(),
                        d_em_d_addon: dpa.val(),
                        d_rc_d_floor: 0.0,
                        d_addon_d_fx_state: vec![0.0; n_fx],
                        d_addon_d_opt_fwd: Vec::new(),
                    });
                }
            } else {
                let st = &inp.exp_states[idx * dim..(idx + 1) * dim];
                for f in 0..n_fx {
                    fx_buf[f] = st[inp.cam.fx_state_idx(f)].exp();
                }
                for (bi, pol) in inp.berm_policies.iter().enumerate() {
                    berm_ex_buf[bi] = if let Some(j_star) = pol.tau_star[p]
                        && pol.ex_sim_indices[j_star] <= sk
                    {
                        match pol.settlement {
                            BermudanSettlement::Physical => Some(DynBermSaccrState::PhysicalSwap {
                                swap_start: pol.ex_swaps[j_star].start_time,
                            }),
                            BermudanSettlement::CashSettled => Some(DynBermSaccrState::Dead),
                        }
                    } else if let Some((ej, &nxt)) = pol
                        .ex_times
                        .iter()
                        .enumerate()
                        .find(|&(_, &te)| te > t_m + time_tol(te))
                    {
                        Some(DynBermSaccrState::ActiveOption {
                            next_ex_time: nxt,
                            swap_start: pol.ex_swaps[ej].start_time,
                        })
                    } else {
                        Some(DynBermSaccrState::Dead)
                    };
                }
                let of_off = idx * inp.saccr_layout.n_opt_obs;
                let opt_sl = &inp.opt_fwds[of_off..of_off + inp.saccr_layout.n_opt_obs];
                let ev = eval_pathwise_cre52_saccr(
                    inp.saccr_layout,
                    spec,
                    inp.options.csa.as_ref(),
                    inp.market.csa_threshold,
                    inp.config.mpor_years,
                    t_m,
                    inp.v_all[idx],
                    csa_stage.exp_net[idx],
                    &fx_buf,
                    opt_sl,
                    &berm_ex_buf,
                    inp.want_euler,
                );
                rc_all[idx] = ev.report.rc;
                addon_all[idx] = ev.report.add_on_aggregate;
                pfe_all[idx] = ev.report.pfe;
                ead_all[idx] = ev.report.ead;
                em_lr_all[idx] = ev.em_lr;
                if inp.want_euler {
                    let mut sum_ead_i = T::zero();
                    let mut sum_em_i = T::zero();
                    for ti in 0..total_tr {
                        let ei = csa_stage.exp_tr[ti * nt * np + idx];
                        let ai = ev.trade_addon_euler[ti];
                        let ead_i = ev.d_ead_d_exp * ei + ev.d_ead_d_addon * ai;
                        let em_i = ev.d_em_d_exp * ei + ev.d_em_d_addon * ai;
                        ead_tr[ti * nt * np + idx] = ead_i;
                        em_lr_tr[ti * nt * np + idx] = em_i;
                        sum_ead_i += ead_i;
                        sum_em_i += em_i;
                    }
                    enforce_euler_sum(
                        &mut ead_tr,
                        total_tr,
                        nt * np,
                        idx,
                        ev.report.ead,
                        sum_ead_i,
                        fallback_weights,
                    );
                    enforce_euler_sum(
                        &mut em_lr_tr,
                        total_tr,
                        nt * np,
                        idx,
                        ev.em_lr,
                        sum_em_i,
                        fallback_weights,
                    );
                }
                if inp.record_cache {
                    saccr_cache.push(SaccrNodeCache {
                        d_ead_d_exp: ev.d_ead_d_exp.val(),
                        d_ead_d_addon: ev.d_ead_d_addon.val(),
                        d_em_d_exp: ev.d_em_d_exp.val(),
                        d_em_d_addon: ev.d_em_d_addon.val(),
                        d_rc_d_floor: ev.d_rc_d_floor.val(),
                        d_addon_d_fx_state: ev.d_addon_d_fx_state.iter().map(|x| x.val()).collect(),
                        d_addon_d_opt_fwd: ev
                            .d_addon_d_opt_fwd
                            .iter()
                            .map(|&(slot, v)| (slot, v.val()))
                            .collect(),
                    });
                }
            }
        }
    }

    Ok(SaCcrStage {
        ead_all,
        rc_all,
        pfe_all,
        addon_all,
        em_lr_all,
        ead_tr,
        em_lr_tr,
        saccr_cache,
    })
}

struct CvaSurrogateStage<T: Real> {
    need_cva_surr: bool,
    cva_hat_all: Vec<T>,
    cva_hat_tr: Vec<T>,
    k_sa_cva_all: Vec<T>,
    k_ba_cva_all: Vec<T>,
    k_sa_cva_tr: Vec<T>,
    k_ba_cva_tr: Vec<T>,
    y_cva: Vec<T>,
    z_cva: Vec<T>,
    cs_labels: Vec<T>,
    z_cva_t0: Vec<T>,
    cs_labels_t0: Vec<T>,
    jy_cva_grad_t0: Vec<T>,
    surr_fits: Vec<Option<DiffSurrogateFit<T>>>,
    surr_fits_f64: Vec<Option<DiffSurrogateFit<f64>>>,
    cs_proj_cache: Vec<CsProjCacheStep>,
    sa_cva_grad_cache: Vec<(Vec<f64>, Vec<f64>)>,
    ba_cva_cache: Vec<(f64, f64)>,
}

fn eval_cva_surrogate_and_capital_stage<T: Real>(
    inp: &PipelineInputs<'_, T>,
    csa_stage: &CsaExposureStage<T>,
    saccr_stage: &SaCcrStage<T>,
    fallback_weights: &[f64],
) -> DynResult<CvaSurrogateStage<T>> {
    let (nt, np, dim) = (inp.times.len(), inp.config.n_paths, inp.cam.state_dim());
    let total_tr = inp.t0_per_trade.len();
    let spec = &inp.options.capital;
    let n_fac = inp.sa_cva_layout.prepared.spec().factors.len();

    let need_cva_surr = matches!(spec.cva_capital_method, DynamicCvaCapitalMethod::SaCva)
        || spec.fca_cva_deduction_weight.val() > 0.0
        || spec.fca_cva_deduction_weight.has_nonzero_derivative_lanes()
        || inp.options.record_t0_snapshot
        || inp.record_cache;

    let mut cva_hat_all = path_buffer(nt, np, 1, T::zero())?;
    let mut cva_hat_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];
    let mut k_sa_cva_all = path_buffer(nt, np, 1, T::zero())?;
    let mut k_ba_cva_all = path_buffer(nt, np, 1, T::zero())?;
    let mut k_sa_cva_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];
    let mut k_ba_cva_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];

    let (mut y_cva, mut z_cva, mut cs_labels, mut z_cva_t0, mut cs_labels_t0) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut y_cva_tr = Vec::new();
    let mut z_cva_tr = Vec::new();
    let mut cs_labels_tr = Vec::new();
    let mut jy_cva_grad = Vec::new();
    let mut jy_cva_grad_t0 = Vec::new();
    let mut jy_cva_grad_tr = Vec::new();

    if need_cva_surr {
        let lbls = build_cva_differential_labels(
            inp.market,
            inp.options,
            inp.cam,
            inp.times,
            &csa_stage.dts,
            inp.fmap,
            inp.j_step,
            &csa_stage.exp_net,
            inp.v_all,
            &csa_stage.c_all,
            inp.n0,
            inp.sc,
            inp.sb,
            inp.dv_dx_all,
            inp.resets_all,
            inp.inf_jy_sim,
            np,
            inp.want_euler,
            total_tr,
            &csa_stage.exp_tr,
            inp.dv_dx_tr,
            inp.t0_mtm,
        );
        y_cva = lbls.y;
        z_cva = lbls.z;
        cs_labels = lbls.cs;
        z_cva_t0 = lbls.z_t0;
        cs_labels_t0 = lbls.cs_t0;
        y_cva_tr = lbls.y_tr;
        z_cva_tr = lbls.z_tr;
        cs_labels_tr = lbls.cs_tr;
        jy_cva_grad = lbls.jy_grad;
        jy_cva_grad_t0 = lbls.jy_grad_t0;
        jy_cva_grad_tr = lbls.jy_grad_tr;
    }

    let mut surr_fits: Vec<Option<DiffSurrogateFit<T>>> = (0..nt).map(|_| None).collect();
    let mut surr_fits_f64: Vec<Option<DiffSurrogateFit<f64>>> = Vec::new();
    let mut cs_proj_cache: Vec<CsProjCacheStep> = Vec::new();
    let mut sa_cva_grad_cache: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut ba_cva_cache: Vec<(f64, f64)> = Vec::new();

    if inp.record_cache {
        surr_fits_f64 = (0..nt).map(|_| None).collect();
        cs_proj_cache = vec![(Default::default(), Default::default()); nt];
        sa_cva_grad_cache = vec![(Vec::new(), Vec::new()); nt * np];
        ba_cva_cache = vec![(0.0, 0.0); nt * np];
    }

    let mut cva_s_buf = vec![T::zero(); n_fac];
    let mut hedge_s_buf = vec![T::zero(); n_fac];
    let mut tr_cva_s_buf = vec![T::zero(); if inp.want_euler { n_fac } else { 0 }];
    let mut tr_h_s_buf = vec![T::zero(); if inp.want_euler { n_fac } else { 0 }];
    let primal_only_cfg = DifferentialSurrogateConfig {
        lambda_diff: 0.0,
        ..spec.surrogate.clone()
    };

    for m in 0..nt {
        let t_m = inp.times[m];
        let m_eff_m = inp.fmap.m_eff[m + 1];

        for p in 0..np {
            let idx = m * np + p;
            let (k_ba, dk_dead, dk_drw) = eval_pathwise_ba_cva(
                spec,
                saccr_stage.ead_all[idx],
                m_eff_m,
                t_m,
                spec.smooth_mode,
            );
            k_ba_cva_all[idx] = k_ba;
            if inp.record_cache {
                ba_cva_cache[idx] = (dk_dead.val(), dk_drw.val());
            }
            if inp.want_euler {
                let ratio = if saccr_stage.ead_all[idx].val().abs() > EULER_ZERO_TOL {
                    k_ba / saccr_stage.ead_all[idx]
                } else {
                    T::zero()
                };
                for ti in 0..total_tr {
                    k_ba_cva_tr[ti * nt * np + idx] =
                        ratio * saccr_stage.ead_tr[ti * nt * np + idx];
                }
            }
        }

        let st_m = &inp.exp_states[m * np * dim..(m + 1) * np * dim];
        let (y_sl, z_sl) = if need_cva_surr {
            (
                &y_cva[m * np..(m + 1) * np],
                &z_cva[m * np * dim..(m + 1) * np * dim],
            )
        } else {
            (&[][..], &[][..])
        };
        let dummy_y = if need_cva_surr {
            Vec::new()
        } else {
            vec![T::zero(); np]
        };
        let dummy_z = if need_cva_surr {
            Vec::new()
        } else {
            vec![T::zero(); np * dim]
        };
        let fit = fit_diff_surrogate_internal(
            st_m,
            np,
            dim,
            if need_cva_surr { y_sl } else { &dummy_y },
            if need_cva_surr { z_sl } else { &dummy_z },
            if need_cva_surr {
                &spec.surrogate
            } else {
                &primal_only_cfg
            },
            true,
        )?;

        if need_cva_surr {
            for p in 0..np {
                cva_hat_all[m * np + p] = fit.y_hat[p];
            }
            let mut cs_fitted = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for b in 0..5 {
                let lbl_b: Vec<T> = (0..np).map(|p| cs_labels[(m * np + p) * 5 + b]).collect();
                let (coeffs_b, fit_b) = project_on_primal_basis(&fit, &lbl_b, np);
                if inp.record_cache {
                    cs_proj_cache[m].0[b] = coeffs_b.iter().map(|x| x.val()).collect();
                    cs_proj_cache[m].1[b] = fit_b.iter().map(|x| x.val()).collect();
                }
                cs_fitted[b] = fit_b;
            }
            let jy_fitted = if inp.inf_jy_sim.is_some() {
                let lbl_j = &jy_cva_grad[m * np..(m + 1) * np];
                Some(project_on_primal_basis(&fit, lbl_j, np).1)
            } else {
                None
            };

            let mut tr_g_hat = Vec::new();
            let mut tr_cs_fit = Vec::new();
            let mut tr_jy_fit: Option<Vec<T>> = None;
            if inp.want_euler {
                let (ty, tg, tcs) = project_trade_cva_surrogates(
                    &fit,
                    np,
                    dim,
                    total_tr,
                    &spec.surrogate,
                    &y_cva_tr,
                    &z_cva_tr,
                    &cs_labels_tr,
                    m,
                    nt,
                );
                for ti in 0..total_tr {
                    for p in 0..np {
                        cva_hat_tr[(ti * nt + m) * np + p] = ty[ti * np + p];
                    }
                }
                tr_g_hat = tg;
                tr_cs_fit = tcs;
                if inp.inf_jy_sim.is_some() {
                    let mut tjy = vec![T::zero(); total_tr * np];
                    let n_base_tr = total_tr - inp.inf_jy_sim.map_or(0, |s| s.t0_per_trade.len());
                    for ti in n_base_tr..total_tr {
                        let lbl_ji = &jy_cva_grad_tr[(ti * nt + m) * np..(ti * nt + m + 1) * np];
                        let (_, fit_ji) = project_on_primal_basis(&fit, lbl_ji, np);
                        tjy[ti * np..(ti + 1) * np].copy_from_slice(&fit_ji);
                    }
                    tr_jy_fit = Some(tjy);
                }
            }

            let need_sacva_grad = inp.record_cache || inp.want_euler;
            for p in 0..np {
                let idx = m * np + p;
                let g_p = &fit.g_hat[p * dim..(p + 1) * dim];
                let cs_p = [
                    cs_fitted[0][p],
                    cs_fitted[1][p],
                    cs_fitted[2][p],
                    cs_fitted[3][p],
                    cs_fitted[4][p],
                ];
                let gj_p = jy_fitted.as_ref().map(|v| v[p]);
                map_to_mar50_sensitivities(
                    inp.cam,
                    inp.sa_cva_layout,
                    inp.fmap,
                    spec,
                    m + 1,
                    t_m,
                    g_p,
                    &cs_p,
                    gj_p,
                    &mut cva_s_buf,
                    &mut hedge_s_buf,
                );
                let (k_sa, d_cva_s, d_hedge_s) = eval_mar50_sa_cva_with_grad(
                    &inp.sa_cva_layout.prepared,
                    &cva_s_buf,
                    &hedge_s_buf,
                    spec.smooth_mode,
                    need_sacva_grad,
                )?;
                k_sa_cva_all[idx] = k_sa;
                if inp.record_cache {
                    sa_cva_grad_cache[idx] = (
                        d_cva_s.iter().map(|x| x.val()).collect(),
                        d_hedge_s.iter().map(|x| x.val()).collect(),
                    );
                }
                if inp.want_euler {
                    let tot_dcva = accumulate_total_cva_factor_grad(
                        inp.sa_cva_layout,
                        spec,
                        &d_cva_s,
                        &d_hedge_s,
                    );
                    let mut sum_ki = T::zero();
                    for ti in 0..total_tr {
                        let gp_i = &tr_g_hat[(ti * np + p) * dim..(ti * np + p + 1) * dim];
                        let cs_i = [
                            tr_cs_fit[(ti * np + p) * 5],
                            tr_cs_fit[(ti * np + p) * 5 + 1],
                            tr_cs_fit[(ti * np + p) * 5 + 2],
                            tr_cs_fit[(ti * np + p) * 5 + 3],
                            tr_cs_fit[(ti * np + p) * 5 + 4],
                        ];
                        let gj_i = tr_jy_fit.as_ref().map(|v| v[ti * np + p]);
                        map_to_mar50_sensitivities(
                            inp.cam,
                            inp.sa_cva_layout,
                            inp.fmap,
                            spec,
                            m + 1,
                            t_m,
                            gp_i,
                            &cs_i,
                            gj_i,
                            &mut tr_cva_s_buf,
                            &mut tr_h_s_buf,
                        );
                        let mut ki = T::zero();
                        for f in 0..n_fac {
                            ki += tot_dcva[f] * tr_cva_s_buf[f];
                        }
                        k_sa_cva_tr[ti * nt * np + idx] = ki;
                        sum_ki += ki;
                    }
                    enforce_euler_sum(
                        &mut k_sa_cva_tr,
                        total_tr,
                        nt * np,
                        idx,
                        k_sa,
                        sum_ki,
                        fallback_weights,
                    );
                }
            }
        }

        if inp.record_cache {
            surr_fits_f64[m] = Some(lift_fit_to_f64(&fit));
        }
        surr_fits[m] = Some(fit);
    }

    Ok(CvaSurrogateStage {
        need_cva_surr,
        cva_hat_all,
        cva_hat_tr,
        k_sa_cva_all,
        k_ba_cva_all,
        k_sa_cva_tr,
        k_ba_cva_tr,
        y_cva,
        z_cva,
        cs_labels,
        z_cva_t0,
        cs_labels_t0,
        jy_cva_grad_t0,
        surr_fits,
        surr_fits_f64,
        cs_proj_cache,
        sa_cva_grad_cache,
        ba_cva_cache,
    })
}

struct OutputFloorStage<T: Real> {
    rwa_sa_all: Vec<T>,
    rwa_model_all: Vec<T>,
    rwa_eff_all: Vec<T>,
    k_req_all: Vec<T>,
    k_req_tr: Vec<T>,
    floor_bind_prob: Vec<f64>,
    lr_bind_prob: Vec<f64>,
    model_bind_prob: Vec<f64>,
    cap_floor_cache: Vec<CapFloorNodeCache>,
}

fn eval_output_floor_stage<T: Real>(
    inp: &PipelineInputs<'_, T>,
    saccr_stage: &SaCcrStage<T>,
    cva_stage: &CvaSurrogateStage<T>,
    fallback_weights: &[f64],
) -> DynResult<OutputFloorStage<T>> {
    let (nt, np) = (inp.times.len(), inp.config.n_paths);
    let total_tr = inp.t0_per_trade.len();
    let spec = &inp.options.capital;

    let mut rwa_sa_all = path_buffer(nt, np, 1, T::zero())?;
    let mut rwa_model_all = path_buffer(nt, np, 1, T::zero())?;
    let mut rwa_eff_all = path_buffer(nt, np, 1, T::zero())?;
    let mut k_req_all = path_buffer(nt, np, 1, T::zero())?;
    let mut k_req_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];
    let mut floor_bind_prob = vec![0.0; nt];
    let mut lr_bind_prob = vec![0.0; nt];
    let mut model_bind_prob = vec![0.0; nt];
    let mut cap_floor_cache = Vec::with_capacity(if inp.record_cache { nt * np } else { 0 });

    for m in 0..nt {
        let m_eff_m = inp.fmap.m_eff[m + 1];
        let (mut n_fl, mut n_lr, mut n_mod) = (0usize, 0usize, 0usize);
        for p in 0..np {
            let idx = m * np + p;
            let k_cva_cap = match spec.cva_capital_method {
                DynamicCvaCapitalMethod::SaCva => cva_stage.k_sa_cva_all[idx],
                DynamicCvaCapitalMethod::BaCva => cva_stage.k_ba_cva_all[idx],
                DynamicCvaCapitalMethod::StaticRiskWeightOnEad => T::zero(),
            };
            let cf = eval_output_floor_and_leverage(
                spec,
                saccr_stage.ead_all[idx],
                k_cva_cap,
                saccr_stage.em_lr_all[idx],
                m_eff_m,
            );
            rwa_sa_all[idx] = cf.rwa_sa;
            rwa_model_all[idx] = cf.rwa_model;
            rwa_eff_all[idx] = cf.rwa_eff;
            k_req_all[idx] = cf.k_req;
            if cf.floor_binding {
                n_fl += 1;
            }
            if cf.lr_binding {
                n_lr += 1;
            } else if !cf.floor_binding {
                n_mod += 1;
            }
            if inp.record_cache {
                cap_floor_cache.push(CapFloorNodeCache {
                    d_kreq_d_rwa_model: cf.d_kreq_d_rwa_model.val(),
                    d_kreq_d_rwa_sa: cf.d_kreq_d_rwa_sa.val(),
                    d_kreq_d_em_lr: cf.d_kreq_d_em_lr.val(),
                    d_kreq_d_cet1: cf.d_kreq_d_cet1.val(),
                    d_kreq_d_floor: cf.d_kreq_d_floor.val(),
                    d_kreq_d_lr_min: cf.d_kreq_d_lr_min.val(),
                    ead: saccr_stage.ead_all[idx].val(),
                });
            }
            if inp.want_euler {
                let mut sum_ki = T::zero();
                for ti in 0..total_tr {
                    let ead_i = saccr_stage.ead_tr[ti * nt * np + idx];
                    let em_i = saccr_stage.em_lr_tr[ti * nt * np + idx];
                    let rwa_cva_i = match spec.cva_capital_method {
                        DynamicCvaCapitalMethod::SaCva => {
                            cva_stage.k_sa_cva_tr[ti * nt * np + idx] * T::from_f64(12.5)
                        }
                        DynamicCvaCapitalMethod::BaCva => {
                            cva_stage.k_ba_cva_tr[ti * nt * np + idx] * T::from_f64(12.5)
                        }
                        DynamicCvaCapitalMethod::StaticRiskWeightOnEad => {
                            spec.cva_static_risk_weight * ead_i
                        }
                    };
                    let rwa_sa_i = spec.ccr_sa_risk_weight * ead_i + rwa_cva_i;
                    let rwa_mod_i = match spec.internal_model_rwa {
                        DynamicInternalModelRwaSpec::StandardizedOnly => rwa_sa_i,
                        DynamicInternalModelRwaSpec::ExplicitRiskWeight {
                            ccr_rw_model,
                            cva_rwa_scale,
                        } => ccr_rw_model * ead_i + cva_rwa_scale * rwa_cva_i,
                        DynamicInternalModelRwaSpec::IrbVasicek {
                            pd,
                            lgd,
                            ead_imm_scale,
                            include_cva_rwa,
                        } => {
                            let rw_irb = irb_vasicek_risk_weight(pd, lgd, m_eff_m);
                            let cva_p = if include_cva_rwa {
                                rwa_cva_i
                            } else {
                                T::zero()
                            };
                            rw_irb * (ead_imm_scale * ead_i) + cva_p
                        }
                    };
                    let ki = cf.d_kreq_d_rwa_model * rwa_mod_i
                        + cf.d_kreq_d_rwa_sa * rwa_sa_i
                        + cf.d_kreq_d_em_lr * em_i;
                    k_req_tr[ti * nt * np + idx] = ki;
                    sum_ki += ki;
                }
                enforce_euler_sum(
                    &mut k_req_tr,
                    total_tr,
                    nt * np,
                    idx,
                    cf.k_req,
                    sum_ki,
                    fallback_weights,
                );
            }
        }
        floor_bind_prob[m] = n_fl as f64 / np as f64;
        lr_bind_prob[m] = n_lr as f64 / np as f64;
        model_bind_prob[m] = n_mod as f64 / np as f64;
    }

    Ok(OutputFloorStage {
        rwa_sa_all,
        rwa_model_all,
        rwa_eff_all,
        k_req_all,
        k_req_tr,
        floor_bind_prob,
        lr_bind_prob,
        model_bind_prob,
        cap_floor_cache,
    })
}

struct KvaRecursionStage<T: Real> {
    c_risk_all: Vec<T>,
    kva_res_all: Vec<T>,
    c_risk_tr: Vec<T>,
    kva_res_tr: Vec<T>,
    kva_rec_cache: Vec<KvaRecStepCache>,
}

fn run_backward_kva_recursion_stage<T: Real>(
    inp: &PipelineInputs<'_, T>,
    csa_stage: &CsaExposureStage<T>,
    cva_stage: &CvaSurrogateStage<T>,
    floor_stage: &OutputFloorStage<T>,
    fallback_weights: &[f64],
) -> DynResult<KvaRecursionStage<T>> {
    let (nt, np) = (inp.times.len(), inp.config.n_paths);
    let total_tr = inp.t0_per_trade.len();
    let spec = &inp.options.capital;
    let net_hurdle = spec.hurdle_rate - spec.capital_funding_spread;
    let gamma_fung = spec.fungible_reserve_fraction;

    let mut c_risk_all = path_buffer(nt, np, 1, T::zero())?;
    let mut kva_cont_all = path_buffer(nt, np, 1, T::zero())?;
    let mut kva_res_all = path_buffer(nt, np, 1, T::zero())?;
    let mut c_risk_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];
    let mut kva_res_tr = vec![
        T::zero();
        if inp.want_euler {
            total_tr * nt * np
        } else {
            0
        }
    ];
    let mut kva_rec_cache: Vec<KvaRecStepCache> = if inp.record_cache {
        vec![KvaRecStepCache::default(); nt]
    } else {
        Vec::new()
    };

    let mut running_tail = vec![T::zero(); np];
    let mut running_tail_tr = vec![T::zero(); if inp.want_euler { total_tr * np } else { 0 }];

    for m in (0..nt).rev() {
        let dt_t = T::from_f64(csa_stage.dts[m]);
        let mut w_kva_m = vec![T::zero(); np];
        let mut raw_cont = vec![T::zero(); np];
        let mut coeffs_m = Vec::new();
        if m + 1 < nt {
            for p in 0..np {
                let idx = m * np + p;
                let denom = inp.sc[idx] * inp.sb[idx];
                w_kva_m[p] = if denom.val() > 1e-18 {
                    (inp.n0[idx] / denom) * running_tail[p]
                } else {
                    T::zero()
                };
            }
            if let Some(fit) = cva_stage.surr_fits[m].as_ref() {
                let (c_m, f_m) = project_on_primal_basis(fit, &w_kva_m, np);
                coeffs_m = c_m;
                raw_cont = f_m;
            }
        }
        let mut raw_cont_tr = vec![
            T::zero();
            if inp.want_euler && m + 1 < nt {
                total_tr * np
            } else {
                0
            }
        ];
        if inp.want_euler
            && m + 1 < nt
            && let Some(fit) = cva_stage.surr_fits[m].as_ref()
        {
            let mut wt_buf = vec![T::zero(); np];
            for ti in 0..total_tr {
                for p in 0..np {
                    let idx = m * np + p;
                    let denom = inp.sc[idx] * inp.sb[idx];
                    wt_buf[p] = if denom.val() > 1e-18 {
                        (inp.n0[idx] / denom) * running_tail_tr[ti * np + p]
                    } else {
                        T::zero()
                    };
                }
                let (_, ft) = project_on_primal_basis(fit, &wt_buf, np);
                raw_cont_tr[ti * np..(ti + 1) * np].copy_from_slice(&ft);
            }
        }

        let mut d_cont_draw = vec![0.0; if inp.record_cache { np } else { 0 }];
        let mut d_crisk_dkreq = vec![0.0; if inp.record_cache { np } else { 0 }];
        let mut d_crisk_dcont = vec![0.0; if inp.record_cache { np } else { 0 }];

        for p in 0..np {
            let idx = m * np + p;
            let (kc, dkc_dr, _) = spos_mode(raw_cont[p], spec.smooth_mode);
            kva_cont_all[idx] = kc;
            let (cr, dcr_dk, _) = spos_mode(
                floor_stage.k_req_all[idx] - gamma_fung * kc,
                spec.smooth_mode,
            );
            let dcr_doff = -dcr_dk;
            c_risk_all[idx] = cr;
            kva_res_all[idx] = kc + net_hurdle * cr * dt_t;
            if inp.record_cache {
                d_cont_draw[p] = dkc_dr.val();
                d_crisk_dkreq[p] = dcr_dk.val();
                d_crisk_dcont[p] = dcr_doff.val();
            }
            if csa_stage.dts[m] > 0.0 {
                running_tail[p] += net_hurdle * inp.sc[idx] * inp.sb[idx] * dt_t * cr / inp.n0[idx];
            }
            if inp.want_euler {
                let mut sum_cr = T::zero();
                let mut sum_kr = T::zero();
                for ti in 0..total_tr {
                    let kc_i = if m + 1 < nt {
                        dkc_dr * raw_cont_tr[ti * np + p]
                    } else {
                        T::zero()
                    };
                    let cr_i =
                        dcr_dk * (floor_stage.k_req_tr[ti * nt * np + idx] - gamma_fung * kc_i);
                    let kr_i = kc_i + net_hurdle * cr_i * dt_t;
                    c_risk_tr[ti * nt * np + idx] = cr_i;
                    kva_res_tr[ti * nt * np + idx] = kr_i;
                    sum_cr += cr_i;
                    sum_kr += kr_i;
                }
                enforce_euler_sum(
                    &mut c_risk_tr,
                    total_tr,
                    nt * np,
                    idx,
                    cr,
                    sum_cr,
                    fallback_weights,
                );
                enforce_euler_sum(
                    &mut kva_res_tr,
                    total_tr,
                    nt * np,
                    idx,
                    kva_res_all[idx],
                    sum_kr,
                    fallback_weights,
                );
                if csa_stage.dts[m] > 0.0 {
                    for ti in 0..total_tr {
                        running_tail_tr[ti * np + p] += net_hurdle
                            * inp.sc[idx]
                            * inp.sb[idx]
                            * dt_t
                            * c_risk_tr[ti * nt * np + idx]
                            / inp.n0[idx];
                    }
                }
            }
        }
        if inp.record_cache {
            kva_rec_cache[m] = KvaRecStepCache {
                w_kva: w_kva_m.iter().map(|x| x.val()).collect(),
                coeffs: coeffs_m.iter().map(|x| x.val()).collect(),
                raw_cont: raw_cont.iter().map(|x| x.val()).collect(),
                kva_cont: kva_cont_all[m * np..(m + 1) * np]
                    .iter()
                    .map(|x| x.val())
                    .collect(),
                c_risk: c_risk_all[m * np..(m + 1) * np]
                    .iter()
                    .map(|x| x.val())
                    .collect(),
                d_cont_draw,
                d_crisk_dkreq,
                d_crisk_dcont,
            };
        }
    }

    Ok(KvaRecursionStage {
        c_risk_all,
        kva_res_all,
        c_risk_tr,
        kva_res_tr,
        kva_rec_cache,
    })
}

fn build_t0_regulatory_snapshot<T: Real>(
    inp: &PipelineInputs<'_, T>,
    cva_stage: &CvaSurrogateStage<T>,
) -> DynResult<Option<DynamicCapitalT0Snapshot<T>>> {
    if !inp.options.record_t0_snapshot {
        return Ok(None);
    }
    let (np, dim) = (inp.config.n_paths, inp.cam.state_dim());
    let inv_np = T::from_f64(1.0 / np as f64);
    let spec = &inp.options.capital;
    let n_fx = inp.market.fx_spots.len();
    let n_fac = inp.sa_cva_layout.prepared.spec().factors.len();

    let fx0: Vec<T> = inp.market.fx_spots.clone();
    let c0 = if let Some(csa) = &inp.options.csa {
        eval_csa_target(inp.t0_mtm, csa)
    } else if let Some(h) = inp.market.csa_threshold {
        inp.t0_mtm - clamp_threshold(inp.t0_mtm, h)
    } else {
        T::zero()
    };
    let exp0 = inp.t0_mtm - c0;
    let berm0: Vec<Option<DynBermSaccrState>> = inp
        .berm_policies
        .iter()
        .map(|pol| {
            pol.ex_times
                .first()
                .copied()
                .map(|te| DynBermSaccrState::ActiveOption {
                    next_ex_time: te,
                    swap_start: pol.ex_swaps[0].start_time,
                })
        })
        .collect();
    let sc0_eval = eval_pathwise_cre52_saccr(
        inp.saccr_layout,
        spec,
        inp.options.csa.as_ref(),
        inp.market.csa_threshold,
        inp.config.mpor_years,
        0.0,
        inp.t0_mtm,
        exp0,
        &fx0,
        inp.opt_fwds_t0,
        &berm0,
        false,
    );
    let mut g_state_t0 = vec![T::zero(); dim];
    let mut cs_t0 = [T::zero(); 5];
    if cva_stage.need_cva_surr {
        for p in 0..np {
            for j in 0..dim {
                g_state_t0[j] += cva_stage.z_cva_t0[p * dim + j];
            }
            for b in 0..5 {
                cs_t0[b] += cva_stage.cs_labels_t0[p * 5 + b];
            }
        }
        for g in &mut g_state_t0 {
            *g *= inv_np;
        }
        for c_s in &mut cs_t0 {
            *c_s *= inv_np;
        }
    }
    let g_jy_t0 = if inp.inf_jy_sim.is_some() && !cva_stage.jy_cva_grad_t0.is_empty() {
        Some(
            cva_stage
                .jy_cva_grad_t0
                .iter()
                .copied()
                .fold(T::zero(), |a, x| a + x)
                * inv_np,
        )
    } else {
        None
    };
    let mut cva_s0 = vec![T::zero(); n_fac];
    let mut h_s0 = vec![T::zero(); n_fac];
    map_to_mar50_sensitivities(
        inp.cam,
        inp.sa_cva_layout,
        inp.fmap,
        spec,
        0,
        0.0,
        &g_state_t0,
        &cs_t0,
        g_jy_t0,
        &mut cva_s0,
        &mut h_s0,
    );
    let (sa_cva_cap0, _, _) = eval_mar50_sa_cva_with_grad(
        &inp.sa_cva_layout.prepared,
        &cva_s0,
        &h_s0,
        spec.smooth_mode,
        false,
    )?;
    let (ba_cva_cap0, _, _) = eval_pathwise_ba_cva(
        spec,
        sc0_eval.report.ead,
        inp.fmap.m_eff[0],
        0.0,
        spec.smooth_mode,
    );
    let k_cva_sel0 = match spec.cva_capital_method {
        DynamicCvaCapitalMethod::SaCva => sa_cva_cap0,
        DynamicCvaCapitalMethod::BaCva => ba_cva_cap0,
        DynamicCvaCapitalMethod::StaticRiskWeightOnEad => T::zero(),
    };
    let cf0 = eval_output_floor_and_leverage(
        spec,
        sc0_eval.report.ead,
        k_cva_sel0,
        sc0_eval.em_lr,
        inp.fmap.m_eff[0],
    );
    let cva_fx_deltas: Vec<T> = (0..n_fx)
        .map(|f| g_state_t0[inp.cam.fx_state_idx(f)] / inp.market.fx_spots[f])
        .collect();
    let cva_ir_lgm: Vec<T> = (0..inp.cam.num_currencies())
        .map(|c| g_state_t0[inp.cam.ir_state_idx(c)])
        .collect();
    let cva_ir_par: Vec<T> = (0..inp.cam.num_currencies())
        .map(|c| cva_ir_lgm[c] * T::from_f64(inp.fmap.ir_state_to_rate_jac[0][c]))
        .collect();
    let haz_par = cs_t0.iter().copied().fold(T::zero(), |a, x| a + x) * inp.market.lgd_counterparty;
    Ok(Some(DynamicCapitalT0Snapshot {
        sa_ccr: sc0_eval.report,
        sa_cva_factors: inp.sa_cva_layout.prepared.spec().factors.clone(),
        sa_cva_cva_sensis: cva_s0,
        sa_cva_hedge_sensis: h_s0,
        sa_cva_capital: sa_cva_cap0,
        sa_cva_rwa: sa_cva_cap0 * T::from_f64(12.5),
        ba_cva_capital: ba_cva_cap0,
        ba_cva_rwa: ba_cva_cap0 * T::from_f64(12.5),
        rwa_model: cf0.rwa_model,
        rwa_sa: cf0.rwa_sa,
        rwa_effective: cf0.rwa_eff,
        output_floor_binding: cf0.floor_binding,
        leverage_exposure: sc0_eval.em_lr,
        k_req_rwa: cf0.k_rwa,
        k_req_lr: cf0.k_lr,
        k_req: cf0.k_req,
        leverage_ratio_binding: cf0.lr_binding,
        cva_state_gradient: g_state_t0,
        cva_fx_deltas_cash_per_spot: cva_fx_deltas,
        cva_ir_parallel_dv01_raw: cva_ir_par,
        cva_ir_lgm_state_sensi: cva_ir_lgm,
        cva_credit_spread_sensis: cs_t0.to_vec(),
        cva_hazard_parallel_sensi: haz_par,
    }))
}

/// Core pipeline computing CSA collateral, CRE52/Legacy SA-CCR, Differential-Surrogate MAR50
/// SA-CVA & BA-CVA, 72.5% Output-Floor + LEV30 Leverage Ratio, Albanese–Crépey Fungible-Reserve
/// backward KVA recursion, coupled FCA, MVA, t=0 regulatory snapshot, and 1-pass Euler attribution.
fn run_dynamic_capital_pipeline<T: Real>(
    inp: &PipelineInputs<'_, T>,
) -> DynResult<(DynamicCapitalKvaValuation<T>, Option<Pass1ReverseCache>)> {
    let (nt, np, dim) = (inp.times.len(), inp.config.n_paths, inp.cam.state_dim());
    let total_tr = inp.t0_per_trade.len();
    let inv_np = T::from_f64(1.0 / np as f64);
    let spec = &inp.options.capital;
    let has_csa = inp.options.csa.is_some();
    let csa_sp = inp
        .options
        .csa
        .as_ref()
        .map_or_else(T::zero, |c| c.csa_spread);
    let net_hurdle = spec.hurdle_rate - spec.capital_funding_spread;

    let fallback_weights = compute_euler_fallback_weights(inp);
    let csa_stage = compute_csa_and_exposures(inp, &fallback_weights)?;
    let saccr_stage = eval_pathwise_saccr_stage(inp, &csa_stage, &fallback_weights)?;
    let cva_stage =
        eval_cva_surrogate_and_capital_stage(inp, &csa_stage, &saccr_stage, &fallback_weights)?;
    let floor_stage = eval_output_floor_stage(inp, &saccr_stage, &cva_stage, &fallback_weights)?;
    let kva_stage = run_backward_kva_recursion_stage(
        inp,
        &csa_stage,
        &cva_stage,
        &floor_stage,
        &fallback_weights,
    )?;

    // 6. Aggregate XVA metrics (CVA, DVA, Coupled FCA, FBA, ColVA, MVA, KVA, TotalXVA) + profiles.
    let mut epe = Vec::with_capacity(nt);
    let mut ene = Vec::with_capacity(nt);
    let mut ecol = Vec::with_capacity(nt);
    let mut dim_p = Vec::with_capacity(nt);
    let mut e_ead = Vec::with_capacity(nt);
    let mut e_rc = Vec::with_capacity(nt);
    let mut e_pfe = Vec::with_capacity(nt);
    let mut e_add = Vec::with_capacity(nt);
    let mut e_sacva = Vec::with_capacity(nt);
    let mut e_bacva = Vec::with_capacity(nt);
    let mut e_rwam = Vec::with_capacity(nt);
    let mut e_rwas = Vec::with_capacity(nt);
    let mut e_rwae = Vec::with_capacity(nt);
    let mut e_emlr = Vec::with_capacity(nt);
    let mut e_kreq = Vec::with_capacity(nt);
    let mut e_crisk = Vec::with_capacity(nt);
    let mut e_kres = Vec::with_capacity(nt);

    let [
        mut cva,
        mut dva,
        mut fca,
        mut fba,
        mut colva,
        mut mva,
        mut kva,
    ] = [T::zero(); 7];
    let mut eu_epe = vec![vec![T::zero(); nt]; if inp.want_euler { total_tr } else { 0 }];
    let mut eu_ene = vec![vec![T::zero(); nt]; if inp.want_euler { total_tr } else { 0 }];
    let mut eu_comp = vec![[T::zero(); 7]; if inp.want_euler { total_tr } else { 0 }];
    let mut eu_dv_buf = vec![vec![T::zero(); np]; if inp.want_euler { total_tr } else { 0 }];
    let mut pos_tr_p = vec![T::zero(); if inp.want_euler { total_tr } else { 0 }];
    let mut neg_tr_p = vec![T::zero(); if inp.want_euler { total_tr } else { 0 }];
    let mut ef_tr_p = vec![T::zero(); if inp.want_euler { total_tr } else { 0 }];
    let mut dv_buf = vec![T::zero(); np];
    let mut sw_buf = vec![T::zero(); np];

    for m in 0..nt {
        let dt = csa_stage.dts[m];
        let dt_t = T::from_f64(dt);
        let [mut sp, mut sn, mut sc_s, mut sdv] = [T::zero(); 4];
        let [
            mut s_ead,
            mut s_rc,
            mut s_pfe,
            mut s_add,
            mut s_sacva,
            mut s_bacva,
        ] = [T::zero(); 6];
        let [
            mut s_rwam,
            mut s_rwas,
            mut s_rwae,
            mut s_emlr,
            mut s_kreq,
            mut s_crisk,
            mut s_kres,
        ] = [T::zero(); 7];
        let [mut scva, mut sdva, mut sfca, mut sfba, mut scol, mut skva] = [T::zero(); 6];

        for p in 0..np {
            let idx = m * np + p;
            let (v, cf, n0_m, cv, exp) = (
                inp.v_all[idx],
                inp.cf_all[idx],
                inp.n0[idx],
                csa_stage.c_all[idx],
                csa_stage.exp_net[idx],
            );
            let dv = v + cf
                - if m == 0 {
                    inp.t0_mtm
                } else {
                    inp.v_all[(m - 1) * np + p]
                };
            dv_buf[p] = dv;
            sdv += dv;
            sc_s += cv;
            let (exp_pos, de_pos, _) = spos_mode(exp, spec.smooth_mode);
            let (exp_neg, de_neg, _) = spos_mode(-exp, spec.smooth_mode);
            sp += exp_pos / n0_m;
            sn += exp_neg / n0_m;

            s_ead += saccr_stage.ead_all[idx];
            s_rc += saccr_stage.rc_all[idx];
            s_pfe += saccr_stage.pfe_all[idx];
            s_add += saccr_stage.addon_all[idx];
            s_sacva += cva_stage.k_sa_cva_all[idx];
            s_bacva += cva_stage.k_ba_cva_all[idx];
            s_rwam += floor_stage.rwa_model_all[idx];
            s_rwas += floor_stage.rwa_sa_all[idx];
            s_rwae += floor_stage.rwa_eff_all[idx];
            s_emlr += saccr_stage.em_lr_all[idx];
            s_kreq += floor_stage.k_req_all[idx];
            s_crisk += kva_stage.c_risk_all[idx];
            s_kres += kva_stage.kva_res_all[idx];

            let (sc_c, sb_c) = (inp.sc[idx], inp.sb[idx]);
            let (sc_p, sb_p) = if m == 0 {
                (T::one(), T::one())
            } else {
                (inp.sc[(m - 1) * np + p], inp.sb[(m - 1) * np + p])
            };
            let (scsb, dsc, dsb) = (sc_c * sb_c, sc_p - sc_c, sb_p - sb_c);
            sw_buf[p] = scsb;

            let (cva_res_pos, dcva_rp, _) = spos_mode(cva_stage.cva_hat_all[idx], spec.smooth_mode);
            let (kva_res_pos, dkva_rp, _) = spos_mode(kva_stage.kva_res_all[idx], spec.smooth_mode);
            let e_fund = exp
                - spec.fca_cva_deduction_weight * cva_res_pos
                - spec.fca_kva_deduction_weight * kva_res_pos;
            let (ef_pos, def_pos, _) = spos_mode(e_fund, spec.smooth_mode);

            let w_cva = inp.market.lgd_counterparty * sb_p * dsc / n0_m;
            let w_dva = inp.market.lgd_own * sc_p * dsb / n0_m;
            let w_fca = inp.market.funding_borrow_spread * scsb * dt_t / n0_m;
            let w_fba = inp.market.funding_lend_spread * scsb * dt_t / n0_m;
            let w_col = csa_sp * scsb * dt_t / n0_m;
            let w_kva = net_hurdle * scsb * dt_t / n0_m;

            if dt > 0.0 {
                scva += w_cva * exp_pos;
                sdva += w_dva * exp_neg;
                sfca += w_fca * ef_pos;
                sfba += w_fba * exp_neg;
                if has_csa {
                    scol += w_col * cv;
                }
                skva += w_kva * kva_stage.c_risk_all[idx];
            }

            if inp.want_euler {
                let mut sum_pos_i = T::zero();
                let mut sum_neg_i = T::zero();
                let mut sum_ef_i = T::zero();
                for ti in 0..total_tr {
                    let off = ti * nt * np;
                    let vi = inp.v_tr[off + idx];
                    let cfi = inp.cf_tr[off + idx];
                    eu_dv_buf[ti][p] = vi + cfi
                        - if m == 0 {
                            inp.t0_per_trade[ti]
                        } else {
                            inp.v_tr[off + (m - 1) * np + p]
                        };
                    let ei = csa_stage.exp_tr[off + idx];
                    let pos_i = de_pos * ei;
                    let neg_i = de_neg * (-ei);
                    let ef_i = def_pos
                        * (ei
                            - spec.fca_cva_deduction_weight
                                * dcva_rp
                                * cva_stage.cva_hat_tr[off + idx]
                            - spec.fca_kva_deduction_weight
                                * dkva_rp
                                * kva_stage.kva_res_tr[off + idx]);
                    pos_tr_p[ti] = pos_i;
                    neg_tr_p[ti] = neg_i;
                    ef_tr_p[ti] = ef_i;
                    sum_pos_i += pos_i;
                    sum_neg_i += neg_i;
                    sum_ef_i += ef_i;
                }
                enforce_euler_sum(
                    &mut pos_tr_p,
                    total_tr,
                    1,
                    0,
                    exp_pos,
                    sum_pos_i,
                    &fallback_weights,
                );
                enforce_euler_sum(
                    &mut neg_tr_p,
                    total_tr,
                    1,
                    0,
                    exp_neg,
                    sum_neg_i,
                    &fallback_weights,
                );
                enforce_euler_sum(
                    &mut ef_tr_p,
                    total_tr,
                    1,
                    0,
                    ef_pos,
                    sum_ef_i,
                    &fallback_weights,
                );
                for ti in 0..total_tr {
                    let off = ti * nt * np;
                    let pos_i = pos_tr_p[ti];
                    let neg_i = neg_tr_p[ti];
                    let ef_i = ef_tr_p[ti];
                    eu_epe[ti][m] += pos_i / n0_m;
                    eu_ene[ti][m] += neg_i / n0_m;
                    if dt > 0.0 {
                        eu_comp[ti][0] += w_cva * pos_i;
                        eu_comp[ti][1] += w_dva * neg_i;
                        eu_comp[ti][2] += w_fca * ef_i;
                        eu_comp[ti][3] += w_fba * neg_i;
                        if has_csa {
                            eu_comp[ti][4] += w_col * csa_stage.c_tr[off + idx];
                        }
                        eu_comp[ti][6] += w_kva * kva_stage.c_risk_tr[off + idx];
                    }
                }
            }
        }

        epe.push(sp * inv_np);
        ene.push(sn * inv_np);
        ecol.push(sc_s * inv_np);
        e_ead.push(s_ead * inv_np);
        e_rc.push(s_rc * inv_np);
        e_pfe.push(s_pfe * inv_np);
        e_add.push(s_add * inv_np);
        e_sacva.push(s_sacva * inv_np);
        e_bacva.push(s_bacva * inv_np);
        e_rwam.push(s_rwam * inv_np);
        e_rwas.push(s_rwas * inv_np);
        e_rwae.push(s_rwae * inv_np);
        e_emlr.push(s_emlr * inv_np);
        e_kreq.push(s_kreq * inv_np);
        e_crisk.push(s_crisk * inv_np);
        e_kres.push(s_kres * inv_np);

        if inp.want_euler {
            for ti in 0..total_tr {
                eu_epe[ti][m] *= inv_np;
                eu_ene[ti][m] *= inv_np;
            }
        }

        let mut dim_m = T::zero();
        if dt > 0.0 {
            cva += scva * inv_np;
            dva += sdva * inv_np;
            fca += sfca * inv_np;
            fba += sfba * inv_np;
            colva += scol * inv_np;
            kva += skva * inv_np;
            if inp.config.mpor_years > 0.0 {
                let dsc = Q_99 * (inp.config.mpor_years / dt).sqrt();
                match inp.config.dim_mode {
                    MvaDimMode::UnconditionalGaussian => {
                        let mdv = sdv * inv_np;
                        let sig = safe_pos_sqrt(
                            dv_buf
                                .iter()
                                .fold(T::zero(), |a, &d| a + (d - mdv) * (d - mdv))
                                * inv_np,
                        );
                        dim_m = T::from_f64(dsc) * sig;
                        let (sc0, sb0, df0) = (
                            inp.market.cpty_hazard.survival_probability(inp.times[m]),
                            inp.market.own_hazard.survival_probability(inp.times[m]),
                            inp.curves[0].discount_factor(inp.times[m]),
                        );
                        let w0 = sc0 * sb0;
                        let cv_c = if inp.options.wwr.is_active() {
                            (0..np)
                                .fold(T::zero(), |a, p| a + (sw_buf[p] - w0) / inp.n0[m * np + p])
                                * inv_np
                        } else {
                            T::zero()
                        };
                        let wm = inp.market.im_funding_spread * dt_t * (df0 * w0 + cv_c);
                        mva += wm * dim_m;
                        if inp.want_euler && sig.val() > 0.0 {
                            let dc = T::from_f64(dsc) / sig;
                            for ti in 0..total_tr {
                                let mi =
                                    eu_dv_buf[ti].iter().copied().fold(T::zero(), |a, x| a + x)
                                        * inv_np;
                                let cov = (0..np).fold(T::zero(), |a, p| {
                                    a + (eu_dv_buf[ti][p] - mi) * (dv_buf[p] - mdv)
                                }) * inv_np;
                                eu_comp[ti][5] += wm * dc * cov;
                            }
                        }
                    }
                    MvaDimMode::ConditionalRegression {
                        regression_degree: deg,
                        basis_kind: bk,
                        ridge_lambda: rl,
                    } => {
                        let mw = inp.market.im_funding_spread * dt_t;
                        let st_sl = &inp.exp_states[m * np * dim..(m + 1) * np * dim];
                        let n0_sl = &inp.n0[m * np..(m + 1) * np];
                        let tr_dv = inp.want_euler.then_some(eu_dv_buf.as_slice());
                        let (mim, dsim, tds) = eval_conditional_regression_dim_weighted_generic(
                            st_sl,
                            np,
                            dim,
                            &dv_buf,
                            tr_dv,
                            n0_sl,
                            Some(&sw_buf),
                            dsc,
                            deg,
                            bk,
                            rl,
                        )?;
                        dim_m = mim;
                        mva += mw * dsim;
                        if inp.want_euler {
                            for (ti, &v) in tds.iter().enumerate() {
                                eu_comp[ti][5] += mw * v;
                            }
                        }
                    }
                }
            }
        }
        dim_p.push(dim_m);
    }

    let t0_snapshot = build_t0_regulatory_snapshot(inp, &cva_stage)?;

    let total_xva = cva - dva + fca - fba + colva + mva + kva;
    if ![inp.t0_mtm, cva, dva, fca, fba, colva, mva, kva, total_xva]
        .iter()
        .all(|x| x.all_lanes_finite())
    {
        return Err(DynamicCapitalKvaError::NonFinite(
            "dynamic capital XVA scalar totals".into(),
        ));
    }

    let mut trade_allocations = Vec::with_capacity(if inp.want_euler { total_tr } else { 0 });
    if inp.want_euler {
        for ti in 0..total_tr {
            let c = eu_comp[ti];
            let [tcva, tdva, tfca, tfba, tcol, tmva, tkva] = [
                c[0] * inv_np,
                c[1] * inv_np,
                c[2] * inv_np,
                c[3] * inv_np,
                c[4] * inv_np,
                c[5],
                c[6] * inv_np,
            ];
            let ttot = tcva - tdva + tfca - tfba + tcol + tmva + tkva;
            if !ttot.all_lanes_finite() {
                return Err(DynamicCapitalKvaError::NonFinite(format!(
                    "Euler trade {ti} total_xva"
                )));
            }
            trade_allocations.push(DynamicCapitalTradeAllocation {
                trade_index: ti,
                t0_mtm: inp.t0_per_trade[ti],
                allocated_epe: std::mem::take(&mut eu_epe[ti]),
                allocated_ene: std::mem::take(&mut eu_ene[ti]),
                cva: tcva,
                dva: tdva,
                fca: tfca,
                fba: tfba,
                colva: tcol,
                mva: tmva,
                kva: tkva,
                total_xva: ttot,
            });
        }
    }

    let pass1_cache = inp.record_cache.then(|| Pass1ReverseCache {
        dts: csa_stage.dts,
        c_all: csa_stage.c_all.iter().map(|x| x.val()).collect(),
        exp_net: csa_stage.exp_net.iter().map(|x| x.val()).collect(),
        csa_th: csa_stage.csa_th,
        csa_dmta: csa_stage.csa_dmta,
        csa_vlag: csa_stage.csa_vlag,
        csa_d: csa_stage.csa_d,
        csa_icall: csa_stage.csa_icall,
        saccr_cache: saccr_stage.saccr_cache,
        y_cva: cva_stage.y_cva.iter().map(|x| x.val()).collect(),
        z_cva: cva_stage.z_cva.iter().map(|x| x.val()).collect(),
        cs_labels: cva_stage.cs_labels.iter().map(|x| x.val()).collect(),
        surr_fits: cva_stage.surr_fits_f64,
        cs_proj_cache: cva_stage.cs_proj_cache,
        sa_cva_grad_cache: cva_stage.sa_cva_grad_cache,
        ba_cva_cache: cva_stage.ba_cva_cache,
        cap_floor_cache: floor_stage.cap_floor_cache,
        kva_rec_cache: kva_stage.kva_rec_cache,
        cva_hat_all: cva_stage.cva_hat_all.iter().map(|x| x.val()).collect(),
        kva_res_all: kva_stage.kva_res_all.iter().map(|x| x.val()).collect(),
        legacy_addon_dfx: inp.legacy_addon_dfx.to_vec(),
    });

    Ok((
        DynamicCapitalKvaValuation {
            exposure_times: inp.times.to_vec(),
            discounted_epe: epe,
            discounted_ene: ene,
            expected_collateral: ecol,
            dynamic_im_profile: dim_p,
            expected_ead_profile: e_ead,
            expected_rc_profile: e_rc,
            expected_pfe_profile: e_pfe,
            expected_addon_profile: e_add,
            expected_sa_cva_profile: e_sacva,
            expected_ba_cva_profile: e_bacva,
            expected_rwa_model_profile: e_rwam,
            expected_rwa_sa_profile: e_rwas,
            expected_rwa_effective_profile: e_rwae,
            expected_em_lr_profile: e_emlr,
            expected_k_req_profile: e_kreq,
            expected_capital_at_risk_profile: e_crisk,
            expected_kva_reserve_profile: e_kres,
            output_floor_binding_prob: floor_stage.floor_bind_prob,
            leverage_ratio_binding_prob: floor_stage.lr_bind_prob,
            rwa_model_binding_prob: floor_stage.model_bind_prob,
            t0_mtm: inp.t0_mtm,
            cva,
            dva,
            fca,
            fba,
            colva,
            mva,
            kva,
            total_xva,
            t0_snapshot,
            trade_allocations,
        },
        pass1_cache,
    ))
}
