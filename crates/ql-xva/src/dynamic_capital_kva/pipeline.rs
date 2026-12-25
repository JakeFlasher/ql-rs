//! Generic `<T: Real>` Dynamic Pathwise Basel III / Endgame Capital-Integrated XVA Pipeline,
//! Albanese–Crépey Backward Fungible-Reserve KVA Recursion, Coupled FCA, and 1-Pass Euler Allocation.

use super::*;

// ===========================================================================
// 6. Generic `<T: Real>` Valuation Entry Point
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
    pub(crate) saccr_layout: DynSaccrLayout,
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
    let grid = CgSimulationGrid::new(config, trades, times, &cam, &curves)?;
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
        || options.record_t0_snapshot;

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
                for pol in &berm_policies {
                    let mut tr_grad = vec![T::zero(); dim];
                    eval_bermudan_state_grad(
                        &cam,
                        &curves,
                        pol,
                        m,
                        sk,
                        p,
                        t_m,
                        st,
                        n0_m,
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
            build_legacy_addon_schedule(
                &options.capital,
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
    let (valuation, pass1_cache) = run_dynamic_capital_pipeline(
        config,
        market,
        options,
        &curves,
        &cam,
        &grid,
        times,
        &saccr_layout,
        &sa_cva_layout,
        &fmap,
        &j_step,
        &berm_policies,
        t0_mtm,
        &t0_per_trade,
        &v_all,
        &cf_all,
        &cf_date_all,
        &v_tr,
        &cf_tr,
        &cf_date_tr,
        &n0,
        &sc,
        &sb,
        &exp_states,
        &opt_fwds,
        &opt_fwds_t0,
        &dv_dx_all,
        &dv_dx_tr,
        &resets_all,
        inf_jy_sim.as_ref(),
        &legacy_addon_tr,
        &legacy_addon_agg,
        &legacy_addon_dfx,
        want_euler,
        record_cache,
    )?;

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

pub(crate) fn build_legacy_addon_schedule<T: Real>(
    spec: &DynamicCapitalKvaSpec<T>,
    trades: &[CgXvaTradeSpec],
    mkt: &CgXvaMarketInputs<T>,
    ext: &CgXvaMarketExtensions<T>,
    times: &[f64],
    margined: bool,
    mpor: f64,
) -> (Vec<T>, Vec<T>, Vec<f64>) {
    let (nt, n_fx) = (times.len(), mkt.fx_spots.len());
    let addon_at = |a: &CgXvaKvaTradeAddonSpec, t_m: f64| -> f64 {
        if t_m >= a.maturity - time_tol(a.maturity) {
            return 0.0;
        }
        let tau = (a.maturity - t_m).max(1e-8);
        let sd = if a.use_supervisory_duration {
            (1.0 - (-0.05 * tau).exp()) / 0.05
        } else {
            1.0
        };
        let mf_u = tau.clamp(10.0 / 252.0, 1.0).sqrt();
        let mf = if margined {
            mf_u.min(1.5 * mpor.max(10.0 / 252.0).sqrt())
        } else {
            mf_u
        };
        a.supervisory_factor * a.effective_notional * sd * mf
    };
    let pairs: Vec<(CgXvaKvaTradeAddonSpec, Option<usize>)> = if spec.legacy_trade_addons.is_empty()
    {
        trades
            .iter()
            .map(|t| {
                let a = CgXvaKvaTradeAddonSpec::from_trade_with_extensions(t, mkt, ext);
                let fx_i = legacy_trade_fx_idx(t, mkt, ext);
                (a, fx_i)
            })
            .collect()
    } else {
        spec.legacy_trade_addons
            .iter()
            .map(|a| (a.clone(), None))
            .collect()
    };
    let mut per_tr = vec![T::zero(); pairs.len() * nt];
    let mut agg = vec![T::zero(); nt];
    let mut dfx = vec![0.0; nt * n_fx];
    for (i, (a, fx_i)) in pairs.iter().enumerate() {
        for (m, &t) in times.iter().enumerate() {
            let v = addon_at(a, t);
            let vt = if let Some(f) = *fx_i
                && let Some(&sp) = mkt.fx_spots.get(f)
                && sp.val().abs() > 0.0
            {
                let sc = v / sp.val().abs();
                dfx[m * n_fx + f] += sc * sp.val().signum();
                T::from_f64(sc) * if sp.val() >= 0.0 { sp } else { -sp }
            } else {
                T::from_f64(v)
            };
            per_tr[i * nt + m] = vt;
            agg[m] += vt;
        }
    }
    (per_tr, agg, dfx)
}

fn legacy_trade_fx_idx<T: Real>(
    trade: &CgXvaTradeSpec,
    mkt: &CgXvaMarketInputs<T>,
    ext: &CgXvaMarketExtensions<T>,
) -> Option<usize> {
    let fx = |c: usize| {
        if c == 0 {
            1.0
        } else {
            mkt.fx_spots.get(c - 1).map_or(1.0, |s| s.val().abs())
        }
    };
    match trade {
        CgXvaTradeSpec::VanillaSwap(s) => s.ccy_idx.checked_sub(1),
        CgXvaTradeSpec::FxForward(f) => {
            if f.foreign_ccy_idx > 0
                && f.foreign_notional.abs() * fx(f.foreign_ccy_idx) > f.domestic_notional.abs()
            {
                Some(f.foreign_ccy_idx - 1)
            } else {
                None
            }
        }
        CgXvaTradeSpec::ConstNotionalXccy(x) => {
            if x.foreign_ccy_idx > 0
                && x.foreign_notional.abs() * fx(x.foreign_ccy_idx) > x.domestic_notional.abs()
            {
                Some(x.foreign_ccy_idx - 1)
            } else {
                None
            }
        }
        CgXvaTradeSpec::BermudanSwaption(b) => b.ccy_idx.checked_sub(1),
        CgXvaTradeSpec::FxOption(o) => o.foreign_ccy_idx.checked_sub(1),
        CgXvaTradeSpec::MtmResetXccy(x) => x.foreign_ccy_idx.checked_sub(1),
        CgXvaTradeSpec::Zciis(z) => ext
            .inflation_factors
            .get(z.inf_idx)
            .and_then(|f| f.ccy_idx.checked_sub(1)),
        CgXvaTradeSpec::Cds(c) => c.ccy_idx.checked_sub(1),
    }
}

#[inline]
pub(crate) fn eval_mta_gate_dyn<T: Real>(delta: T, csa: &CgXvaCsaSpec<T>) -> T {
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
        u2 * u * (T::from_f64(10.0) - T::from_f64(15.0) * u + T::from_f64(6.0) * u2)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_unpaid_cf_dyn<T: Real>(
    inc: bool,
    lag: usize,
    m: usize,
    p: usize,
    np: usize,
    n0_m: T,
    cf: &[T],
    cfd: &[T],
    n0: &[T],
    off: usize,
) -> T {
    if !inc {
        return T::zero();
    }
    if lag == 0 {
        return cfd[off + m * np + p];
    }
    let mut acc = T::zero();
    for j in (m + 1).saturating_sub(lag)..=m {
        let cj = cf[off + j * np + p];
        acc += if j == m {
            cj
        } else {
            cj * (n0_m / n0[j * np + p])
        };
    }
    acc
}

/// Core pipeline computing CSA collateral, CRE52/Legacy SA-CCR, Differential-Surrogate MAR50
/// SA-CVA & BA-CVA, 72.5% Output-Floor + LEV30 Leverage Ratio, Albanese–Crépey Fungible-Reserve
/// backward KVA recursion, coupled FCA, MVA, t=0 regulatory snapshot, and 1-pass Euler attribution.
#[allow(clippy::too_many_arguments)]
fn run_dynamic_capital_pipeline<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    options: &DynamicCapitalKvaOptions<T>,
    curves: &[ZeroCurve<T>],
    cam: &CrossAssetModel<T>,
    grid: &CgSimulationGrid<T>,
    times: &[f64],
    saccr_layout: &DynSaccrLayout,
    sa_cva_layout: &DynSaCvaLayout,
    fmap: &FactorMappingSchedule,
    j_step: &[Vec<f64>],
    berm_policies: &[FittedBermudanPolicy],
    t0_mtm: T,
    t0_per_trade: &[T],
    v_all: &[T],
    cf_all: &[T],
    cf_date_all: &[T],
    v_tr: &[T],
    cf_tr: &[T],
    cf_date_tr: &[T],
    n0: &[T],
    sc: &[T],
    sb: &[T],
    exp_states: &[T],
    opt_fwds: &[T],
    opt_fwds_t0: &[T],
    dv_dx_all: &[T],
    dv_dx_tr: &[T],
    resets_all: &[Vec<TradeResetDeriv<T>>],
    inf_jy_sim: Option<&InfJyPathSim<T>>,
    legacy_addon_tr: &[T],
    legacy_addon_agg: &[T],
    legacy_addon_dfx: &[f64],
    want_euler: bool,
    record_cache: bool,
) -> DynResult<(DynamicCapitalKvaValuation<T>, Option<Pass1ReverseCache>)> {
    let (nt, np, dim) = (times.len(), config.n_paths, cam.state_dim());
    let total_tr = t0_per_trade.len();
    let inv_np = T::from_f64(1.0 / np as f64);
    let spec = &options.capital;
    let n_fx = market.fx_spots.len();
    let n_fac = sa_cva_layout.prepared.spec().factors.len();
    let has_csa = options.csa.is_some();
    let lag = options.csa.as_ref().map_or(0, |c| c.mpor_steps);
    let inc_cf = options
        .csa
        .as_ref()
        .is_some_and(|c| c.include_mpor_cashflow_gap);
    let csa_sp = options.csa.as_ref().map_or_else(T::zero, |c| c.csa_spread);

    // 1. MPoR-CSA collateral & net exposure path arrays.
    let mut c_all = path_buffer(nt, np, 1, T::zero())?;
    let mut exp_net = path_buffer(nt, np, 1, T::zero())?;
    let mut csa_th = vec![0.0; if record_cache { nt * np } else { 0 }];
    let mut csa_dmta = vec![0.0; if record_cache { nt * np } else { 0 }];
    let mut csa_vlag = vec![0.0; if record_cache { nt * np } else { 0 }];
    let mut csa_icall = vec![false; if record_cache { nt * np } else { 0 }];

    if let Some(csa) = &options.csa {
        let c0 = eval_csa_target_dyn(t0_mtm, csa);
        for p in 0..np {
            let mut cp = c0;
            for m in 0..nt {
                let idx = m * np + p;
                let vl = if m >= lag {
                    v_all[(m - lag) * np + p]
                } else {
                    t0_mtm
                };
                let tgt = eval_csa_target_dyn(vl, csa);
                let d = tgt - cp;
                if record_cache {
                    let (th, dm, ic) = mta_partials_dyn(d.val(), csa);
                    (csa_vlag[idx], csa_th[idx], csa_dmta[idx], csa_icall[idx]) =
                        (vl.val(), th, dm, ic);
                }
                let g = eval_mta_gate_dyn(d, csa);
                cp = if g.val() == 1.0 && !g.has_nonzero_derivative_lanes() {
                    tgt
                } else {
                    cp + g * d
                };
                c_all[idx] = cp;
            }
        }
    } else if let Some(h) = market.csa_threshold {
        for i in 0..(nt * np) {
            let v = v_all[i];
            c_all[i] = v - clamp_threshold(v, h);
        }
    }

    let mut dts = vec![0.0; nt];
    let mut prev_t = 0.0;
    for m in 0..nt {
        dts[m] = times[m] - prev_t;
        prev_t = times[m];
        for p in 0..np {
            let idx = m * np + p;
            let cfu =
                eval_unpaid_cf_dyn(inc_cf, lag, m, p, np, n0[idx], cf_all, cf_date_all, n0, 0);
            exp_net[idx] = v_all[idx] - c_all[idx] + cfu;
        }
    }

    // Per-trade Euler exposures E_{i, m, p} & collateral C_{i, m, p} (for Euler conservation).
    let mut exp_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut c_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    if want_euler {
        let inv_n = T::from_f64(1.0 / total_tr as f64);
        for m in 0..nt {
            let dt_pos = dts[m] > 0.0;
            for p in 0..np {
                let idx = m * np + p;
                let (v_ns, c_val, n0_m) = (v_all[idx], c_all[idx], n0[idx]);
                let v_lag = if !has_csa {
                    v_ns
                } else if m >= lag {
                    v_all[(m - lag) * np + p]
                } else {
                    t0_mtm
                };
                let use_lag = has_csa && v_lag.val().abs() > EULER_ZERO_TOL;
                let use_curr = !use_lag && v_ns.val().abs() > EULER_ZERO_TOL;
                let c_zero = c_val.val() == 0.0 && !c_val.has_nonzero_derivative_lanes();
                for (ti, &t0_i) in t0_per_trade.iter().enumerate() {
                    let off = ti * nt * np;
                    let vi = v_tr[off + idx];
                    let ci = if c_zero {
                        T::zero()
                    } else if use_lag {
                        c_val
                            * (if m >= lag {
                                v_tr[off + (m - lag) * np + p]
                            } else {
                                t0_i
                            } / v_lag)
                    } else if use_curr {
                        c_val * (vi / v_ns)
                    } else {
                        c_val * inv_n
                    };
                    let cfui = if dt_pos || lag == 0 {
                        eval_unpaid_cf_dyn(inc_cf, lag, m, p, np, n0_m, cf_tr, cf_date_tr, n0, off)
                    } else {
                        T::zero()
                    };
                    c_tr[off + idx] = ci;
                    exp_tr[off + idx] = vi - ci + cfui;
                }
            }
        }
    }

    // 2. Pathwise CRE52 SA-CCR & LEV30 across all (m, p).
    let mut ead_all = path_buffer(nt, np, 1, T::zero())?;
    let mut rc_all = path_buffer(nt, np, 1, T::zero())?;
    let mut pfe_all = path_buffer(nt, np, 1, T::zero())?;
    let mut addon_all = path_buffer(nt, np, 1, T::zero())?;
    let mut em_lr_all = path_buffer(nt, np, 1, T::zero())?;
    let mut ead_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut em_lr_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut saccr_cache = Vec::with_capacity(if record_cache { nt * np } else { 0 });

    let mut fx_buf = vec![T::one(); n_fx];
    let mut berm_ex_buf: Vec<Option<(usize, f64)>> = vec![None; berm_policies.len()];

    for m in 0..nt {
        let t_m = times[m];
        let sk = grid.exp_to_sim[m];
        for p in 0..np {
            let idx = m * np + p;
            if spec.saccr_mode == DynamicSaCcrMode::StaticAddonLegacy {
                let a_m = legacy_addon_agg[m];
                let e = exp_net[idx];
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
                if want_euler {
                    for ti in 0..total_tr {
                        let ei = exp_tr[ti * nt * np + idx];
                        let rci = if e.val() > 0.0 { ei } else { T::zero() };
                        let ai = if ti < legacy_addon_tr.len() / nt.max(1) {
                            legacy_addon_tr[ti * nt + m]
                        } else {
                            T::zero()
                        };
                        let pfei = dpe * ei + dpa * ai;
                        ead_tr[ti * nt * np + idx] = al * (rci + pfei);
                        em_lr_tr[ti * nt * np + idx] = rci + pfei;
                    }
                }
                if record_cache {
                    saccr_cache.push(SaccrNodeCache {
                        d_ead_d_exp: (al * (d_rc + dpe)).val(),
                        d_ead_d_addon: (al * dpa).val(),
                        d_em_d_exp: (d_rc + dpe).val(),
                        d_em_d_addon: dpa.val(),
                        d_rc_d_th_mta_nica: 0.0,
                        d_addon_d_fx_state: vec![0.0; n_fx],
                        d_addon_d_opt_fwd: Vec::new(),
                    });
                }
            } else {
                let st = &exp_states[idx * dim..(idx + 1) * dim];
                for f in 0..n_fx {
                    fx_buf[f] = st[cam.fx_state_idx(f)].exp();
                }
                for (bi, pol) in berm_policies.iter().enumerate() {
                    berm_ex_buf[bi] = if let Some(j_star) = pol.tau_star[p]
                        && pol.ex_sim_indices[j_star] <= sk
                    {
                        match pol.settlement {
                            BermudanSettlement::Physical => Some((1, 0.0)),
                            BermudanSettlement::CashSettled => Some((2, 0.0)),
                        }
                    } else if let Some(&nxt) =
                        pol.ex_times.iter().find(|&&te| te > t_m + time_tol(te))
                    {
                        Some((0, nxt))
                    } else {
                        Some((2, 0.0))
                    };
                }
                let of_off = idx * saccr_layout.n_opt_obs;
                let opt_sl = &opt_fwds[of_off..of_off + saccr_layout.n_opt_obs];
                let ev = eval_pathwise_cre52_saccr(
                    saccr_layout,
                    spec,
                    options.csa.as_ref(),
                    market.csa_threshold,
                    config.mpor_years,
                    t_m,
                    v_all[idx],
                    c_all[idx],
                    exp_net[idx],
                    &fx_buf,
                    opt_sl,
                    &berm_ex_buf,
                    want_euler,
                );
                rc_all[idx] = ev.report.rc;
                addon_all[idx] = ev.report.add_on_aggregate;
                pfe_all[idx] = ev.report.pfe;
                ead_all[idx] = ev.report.ead;
                em_lr_all[idx] = ev.em_lr;
                if want_euler {
                    let e_tot = exp_net[idx];
                    let rc_tot = ev.report.rc;
                    let e_pos = e_tot.val() > 0.0;
                    // Exact Euler attribution for RC + PFE + EM_LR preserving sum_i = net.
                    let rc_ratio = if e_pos && e_tot.val().abs() > EULER_ZERO_TOL {
                        rc_tot / e_tot
                    } else {
                        T::zero()
                    };
                    let inv_n = T::from_f64(1.0 / total_tr as f64);
                    let mut sum_ead_i = T::zero();
                    let mut sum_em_i = T::zero();
                    for ti in 0..total_tr {
                        let ei = exp_tr[ti * nt * np + idx];
                        let ai = ev.trade_addon_euler[ti];
                        let rci = if e_pos && e_tot.val().abs() > EULER_ZERO_TOL {
                            rc_ratio * ei
                        } else {
                            rc_tot * inv_n
                        };
                        let pfe_i = (ev.d_ead_d_exp / T::from_f64(spec.saccr_alpha)
                            - if e_pos { T::one() } else { T::zero() })
                            * ei
                            + (ev.d_ead_d_addon / T::from_f64(spec.saccr_alpha)) * ai;
                        // Simpler exact degree-1 decomposition: d_ead_d_exp * ei + d_ead_d_addon * ai
                        let _ = (rci, pfe_i);
                        let ead_i = ev.d_ead_d_exp * ei + ev.d_ead_d_addon * ai;
                        let em_i = ev.d_em_d_exp * ei + ev.d_em_d_addon * ai;
                        ead_tr[ti * nt * np + idx] = ead_i;
                        em_lr_tr[ti * nt * np + idx] = em_i;
                        sum_ead_i += ead_i;
                        sum_em_i += em_i;
                    }
                    // Distribute any non-homogeneous residual (e.g. non-zero CSA threshold/MTA/NICA
                    // or absolute SmoothC2 offset) proportionally to Euler weights so sum_i == net.
                    let rem_ead = ev.report.ead - sum_ead_i;
                    if rem_ead.val().abs() > 1e-15 {
                        if sum_ead_i.val().abs() > EULER_ZERO_TOL {
                            let scale = ev.report.ead / sum_ead_i;
                            for ti in 0..total_tr {
                                ead_tr[ti * nt * np + idx] *= scale;
                            }
                        } else {
                            for ti in 0..total_tr {
                                ead_tr[ti * nt * np + idx] += rem_ead * inv_n;
                            }
                        }
                    }
                    let rem_em = ev.em_lr - sum_em_i;
                    if rem_em.val().abs() > 1e-15 {
                        if sum_em_i.val().abs() > EULER_ZERO_TOL {
                            let scale = ev.em_lr / sum_em_i;
                            for ti in 0..total_tr {
                                em_lr_tr[ti * nt * np + idx] *= scale;
                            }
                        } else {
                            for ti in 0..total_tr {
                                em_lr_tr[ti * nt * np + idx] += rem_em * inv_n;
                            }
                        }
                    }
                }
                if record_cache {
                    saccr_cache.push(SaccrNodeCache {
                        d_ead_d_exp: ev.d_ead_d_exp.val(),
                        d_ead_d_addon: ev.d_ead_d_addon.val(),
                        d_em_d_exp: ev.d_em_d_exp.val(),
                        d_em_d_addon: ev.d_em_d_addon.val(),
                        d_rc_d_th_mta_nica: ev.d_rc_d_th_mta_nica.val(),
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

    // 3. Zero-Nested-MC Differential Conditional CVA Surrogate & MAR50 SA-CVA / BA-CVA.
    let need_cva_surr = matches!(spec.cva_capital_method, DynamicCvaCapitalMethod::SaCva)
        || spec.fca_cva_deduction_weight.val() > 0.0
        || options.record_t0_snapshot;
    let need_kva_proj =
        spec.fungible_reserve_fraction.val() > 0.0 || spec.fca_kva_deduction_weight.val() > 0.0;

    let mut cva_hat_all = path_buffer(nt, np, 1, T::zero())?;
    let mut cva_hat_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut k_sa_cva_all = path_buffer(nt, np, 1, T::zero())?;
    let mut k_ba_cva_all = path_buffer(nt, np, 1, T::zero())?;
    let mut k_sa_cva_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut k_ba_cva_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];

    // Build pathwise remaining CVA Y_{m,p}, exact pathwise state gradient Z_{m,p}, and
    // credit-spread tenor labels CS_{m,p,b} across all m (plus t=0 when requested).
    let (mut y_cva, mut z_cva, mut cs_labels, mut z_cva_t0, mut cs_labels_t0) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut y_cva_tr = Vec::new();
    let mut z_cva_tr = Vec::new();
    let mut cs_labels_tr = Vec::new();
    let mut jy_cva_grad = Vec::new();
    let mut jy_cva_grad_t0 = Vec::new();

    if need_cva_surr {
        let lbls = build_cva_differential_labels(
            market, options, cam, times, &dts, fmap, j_step, &exp_net, v_all, &c_all, n0, sc, sb,
            dv_dx_all, resets_all, inf_jy_sim, np, want_euler, total_tr, &exp_tr, dv_dx_tr, t0_mtm,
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
    }

    let mut surr_fits: Vec<Option<DiffSurrogateFit<T>>> = (0..nt).map(|_| None).collect();
    let mut surr_fits_f64: Vec<Option<DiffSurrogateFit<f64>>> = Vec::new();
    let mut cs_proj_cache: Vec<CsProjCacheStep> = Vec::new();
    let mut sa_cva_grad_cache: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut ba_cva_cache: Vec<(f64, f64)> = Vec::new();

    if record_cache {
        surr_fits_f64 = (0..nt).map(|_| None).collect();
        cs_proj_cache = vec![(Default::default(), Default::default()); nt];
        sa_cva_grad_cache = vec![(Vec::new(), Vec::new()); nt * np];
        ba_cva_cache = vec![(0.0, 0.0); nt * np];
    }

    let mut cva_s_buf = vec![T::zero(); n_fac];
    let mut hedge_s_buf = vec![T::zero(); n_fac];
    let mut tr_cva_s_buf = vec![T::zero(); if want_euler { n_fac } else { 0 }];
    let mut tr_h_s_buf = vec![T::zero(); if want_euler { n_fac } else { 0 }];

    for m in 0..nt {
        let t_m = times[m];
        let m_eff_m = fmap.m_eff[m + 1];

        // Pathwise BA-CVA at step m (always computed for diagnostic profiles & BA-CVA mode).
        for p in 0..np {
            let idx = m * np + p;
            let (k_ba, dk_dead, dk_drw) =
                eval_pathwise_ba_cva(spec, ead_all[idx], m_eff_m, t_m, spec.smooth_mode);
            k_ba_cva_all[idx] = k_ba;
            if record_cache {
                ba_cva_cache[idx] = (dk_dead.val(), dk_drw.val());
            }
            if want_euler {
                let ratio = if ead_all[idx].val().abs() > EULER_ZERO_TOL {
                    k_ba / ead_all[idx]
                } else {
                    T::zero()
                };
                for ti in 0..total_tr {
                    k_ba_cva_tr[ti * nt * np + idx] = ratio * ead_tr[ti * nt * np + idx];
                }
            }
        }

        // Fit Differential CVA Surrogate (and/or primal basis for KVA recursion) at step m.
        if need_cva_surr || need_kva_proj {
            let st_m = &exp_states[m * np * dim..(m + 1) * np * dim];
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
                &spec.surrogate,
                true,
            )?;

            if need_cva_surr {
                for p in 0..np {
                    cva_hat_all[m * np + p] = fit.y_hat[p];
                }
                // Project MAR50 credit spread tenor derivatives onto primal basis.
                let mut cs_fitted = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for b in 0..5 {
                    let lbl_b: Vec<T> = (0..np).map(|p| cs_labels[(m * np + p) * 5 + b]).collect();
                    let (coeffs_b, fit_b) = project_on_primal_basis(&fit, &lbl_b, np);
                    if record_cache {
                        cs_proj_cache[m].0[b] = coeffs_b.iter().map(|x| x.val()).collect();
                        cs_proj_cache[m].1[b] = fit_b.iter().map(|x| x.val()).collect();
                    }
                    cs_fitted[b] = fit_b;
                }
                let jy_fitted = if inf_jy_sim.is_some() {
                    let lbl_j = &jy_cva_grad[m * np..(m + 1) * np];
                    Some(project_on_primal_basis(&fit, lbl_j, np).1)
                } else {
                    None
                };

                // Per-trade projection onto the SAME factored differential & primal Cholesky systems
                // for exact 1-pass Euler conservation sum_i s_i == s_net.
                let mut tr_y_hat = Vec::new();
                let mut tr_g_hat = Vec::new();
                let mut tr_cs_fit = Vec::new();
                if want_euler {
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
                    tr_y_hat = ty;
                    tr_g_hat = tg;
                    tr_cs_fit = tcs;
                }
                let _ = tr_y_hat;

                let need_sacva_grad = record_cache || want_euler;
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
                        cam,
                        sa_cva_layout,
                        fmap,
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
                        &sa_cva_layout.prepared,
                        &cva_s_buf,
                        &hedge_s_buf,
                        spec.smooth_mode,
                        need_sacva_grad,
                    )?;
                    k_sa_cva_all[idx] = k_sa;
                    if record_cache {
                        sa_cva_grad_cache[idx] = (
                            d_cva_s.iter().map(|x| x.val()).collect(),
                            d_hedge_s.iter().map(|x| x.val()).collect(),
                        );
                    }
                    if want_euler {
                        // Compute total marginal sensitivity dK/ds_cva including proportional hedge terms.
                        let mut tot_dcva = d_cva_s.clone();
                        for h in &spec.cva_hedges {
                            match h {
                                DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio { ratio, .. } => {
                                    for &fi in &sa_cva_layout.cr_factor_indices {
                                        tot_dcva[fi] += *ratio * d_hedge_s[fi];
                                    }
                                }
                                DynamicCvaHedgeSpec::InterestRateDeltaRatio { ccy_idx, ratio } => {
                                    for &fi in &sa_cva_layout.ir_factor_indices[*ccy_idx] {
                                        tot_dcva[fi] += *ratio * d_hedge_s[fi];
                                    }
                                }
                                DynamicCvaHedgeSpec::FxDeltaRatio {
                                    foreign_ccy_idx,
                                    ratio,
                                } => {
                                    if let Some(fi) =
                                        sa_cva_layout.fx_factor_indices[*foreign_ccy_idx - 1]
                                    {
                                        tot_dcva[fi] += *ratio * d_hedge_s[fi];
                                    }
                                }
                                DynamicCvaHedgeSpec::SingleNameCdsFixed { .. } => {}
                            }
                        }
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
                            map_to_mar50_sensitivities(
                                cam,
                                sa_cva_layout,
                                fmap,
                                spec,
                                m + 1,
                                t_m,
                                gp_i,
                                &cs_i,
                                None,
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
                        let rem = k_sa - sum_ki;
                        if rem.val().abs() > 1e-15 {
                            if sum_ki.val().abs() > EULER_ZERO_TOL {
                                let sc_f = k_sa / sum_ki;
                                for ti in 0..total_tr {
                                    k_sa_cva_tr[ti * nt * np + idx] *= sc_f;
                                }
                            } else {
                                let inv_n = T::from_f64(1.0 / total_tr as f64);
                                for ti in 0..total_tr {
                                    k_sa_cva_tr[ti * nt * np + idx] += rem * inv_n;
                                }
                            }
                        }
                    }
                }
            }

            if record_cache {
                surr_fits_f64[m] = Some(lift_fit_to_f64(&fit));
            }
            surr_fits[m] = Some(fit);
        }
    }

    // 4. Basel Endgame 72.5% Output-Floor + LEV30 Leverage Ratio at every (m, p).
    let mut rwa_sa_all = path_buffer(nt, np, 1, T::zero())?;
    let mut rwa_model_all = path_buffer(nt, np, 1, T::zero())?;
    let mut rwa_eff_all = path_buffer(nt, np, 1, T::zero())?;
    let mut k_req_all = path_buffer(nt, np, 1, T::zero())?;
    let mut k_req_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut floor_bind_prob = vec![0.0; nt];
    let mut lr_bind_prob = vec![0.0; nt];
    let mut model_bind_prob = vec![0.0; nt];
    let mut cap_floor_cache = Vec::with_capacity(if record_cache { nt * np } else { 0 });

    for m in 0..nt {
        let m_eff_m = fmap.m_eff[m + 1];
        let (mut n_fl, mut n_lr, mut n_mod) = (0usize, 0usize, 0usize);
        for p in 0..np {
            let idx = m * np + p;
            let k_cva_cap = match spec.cva_capital_method {
                DynamicCvaCapitalMethod::SaCva => k_sa_cva_all[idx],
                DynamicCvaCapitalMethod::BaCva => k_ba_cva_all[idx],
                DynamicCvaCapitalMethod::StaticRiskWeightOnEad => T::zero(),
            };
            let cf = eval_output_floor_and_leverage(
                spec,
                ead_all[idx],
                k_cva_cap,
                em_lr_all[idx],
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
            if record_cache {
                cap_floor_cache.push(CapFloorNodeCache {
                    d_kreq_d_rwa_model: cf.d_kreq_d_rwa_model.val(),
                    d_kreq_d_rwa_sa: cf.d_kreq_d_rwa_sa.val(),
                    d_kreq_d_em_lr: cf.d_kreq_d_em_lr.val(),
                    d_kreq_d_cet1: cf.d_kreq_d_cet1.val(),
                    d_kreq_d_floor: cf.d_kreq_d_floor.val(),
                    d_kreq_d_lr_min: cf.d_kreq_d_lr_min.val(),
                    ead: ead_all[idx].val(),
                });
            }
            if want_euler {
                let mut sum_ki = T::zero();
                for ti in 0..total_tr {
                    let ead_i = ead_tr[ti * nt * np + idx];
                    let em_i = em_lr_tr[ti * nt * np + idx];
                    let rwa_cva_i = match spec.cva_capital_method {
                        DynamicCvaCapitalMethod::SaCva => {
                            k_sa_cva_tr[ti * nt * np + idx] * T::from_f64(12.5)
                        }
                        DynamicCvaCapitalMethod::BaCva => {
                            k_ba_cva_tr[ti * nt * np + idx] * T::from_f64(12.5)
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
                let rem = cf.k_req - sum_ki;
                if rem.val().abs() > 1e-15 {
                    if sum_ki.val().abs() > EULER_ZERO_TOL {
                        let sc_f = cf.k_req / sum_ki;
                        for ti in 0..total_tr {
                            k_req_tr[ti * nt * np + idx] *= sc_f;
                        }
                    } else {
                        let inv_n = T::from_f64(1.0 / total_tr as f64);
                        for ti in 0..total_tr {
                            k_req_tr[ti * nt * np + idx] += rem * inv_n;
                        }
                    }
                }
            }
        }
        floor_bind_prob[m] = n_fl as f64 / np as f64;
        lr_bind_prob[m] = n_lr as f64 / np as f64;
        model_bind_prob[m] = n_mod as f64 / np as f64;
    }

    // 5. Backward Albanese–Crépey Fungible-Reserve KVA Recursion.
    let net_hurdle = spec.hurdle_rate - spec.capital_funding_spread;
    let gamma_fung = spec.fungible_reserve_fraction;
    let mut c_risk_all = path_buffer(nt, np, 1, T::zero())?;
    let mut kva_cont_all = path_buffer(nt, np, 1, T::zero())?;
    let mut kva_res_all = path_buffer(nt, np, 1, T::zero())?;
    let mut c_risk_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut kva_res_tr = vec![T::zero(); if want_euler { total_tr * nt * np } else { 0 }];
    let mut kva_rec_cache: Vec<KvaRecStepCache> = if record_cache {
        vec![KvaRecStepCache::default(); nt]
    } else {
        Vec::new()
    };

    let mut running_tail = vec![T::zero(); np];
    let mut running_tail_tr = vec![T::zero(); if want_euler { total_tr * np } else { 0 }];

    for m in (0..nt).rev() {
        let dt_t = T::from_f64(dts[m]);
        let mut w_kva_m = vec![T::zero(); np];
        let mut raw_cont = vec![T::zero(); np];
        let mut coeffs_m = Vec::new();
        if m + 1 < nt && need_kva_proj {
            for p in 0..np {
                let idx = m * np + p;
                let denom = sc[idx] * sb[idx];
                w_kva_m[p] = if denom.val() > 1e-18 {
                    (n0[idx] / denom) * running_tail[p]
                } else {
                    T::zero()
                };
            }
            if let Some(fit) = surr_fits[m].as_ref() {
                let (c_m, f_m) = project_on_primal_basis(fit, &w_kva_m, np);
                coeffs_m = c_m;
                raw_cont = f_m;
            }
        }
        let mut raw_cont_tr = vec![
            T::zero();
            if want_euler && need_kva_proj && m + 1 < nt {
                total_tr * np
            } else {
                0
            }
        ];
        if want_euler
            && need_kva_proj
            && m + 1 < nt
            && let Some(fit) = surr_fits[m].as_ref()
        {
            let mut wt_buf = vec![T::zero(); np];
            for ti in 0..total_tr {
                for p in 0..np {
                    let idx = m * np + p;
                    let denom = sc[idx] * sb[idx];
                    wt_buf[p] = if denom.val() > 1e-18 {
                        (n0[idx] / denom) * running_tail_tr[ti * np + p]
                    } else {
                        T::zero()
                    };
                }
                let (_, ft) = project_on_primal_basis(fit, &wt_buf, np);
                raw_cont_tr[ti * np..(ti + 1) * np].copy_from_slice(&ft);
            }
        }

        let mut d_cont_draw = vec![0.0; if record_cache { np } else { 0 }];
        let mut d_crisk_dkreq = vec![0.0; if record_cache { np } else { 0 }];
        let mut d_crisk_dcont = vec![0.0; if record_cache { np } else { 0 }];

        for p in 0..np {
            let idx = m * np + p;
            let (kc, dkc_dr, _) = spos_mode(raw_cont[p], spec.smooth_mode);
            kva_cont_all[idx] = kc;
            let (cr, dcr_dk, dcr_doff) =
                if gamma_fung.val() > 0.0 || gamma_fung.has_nonzero_derivative_lanes() {
                    let off = gamma_fung * kc;
                    let (v, dv, _) = spos_mode(k_req_all[idx] - off, spec.smooth_mode);
                    (v, dv, -dv)
                } else {
                    (k_req_all[idx], T::one(), T::zero())
                };
            c_risk_all[idx] = cr;
            kva_res_all[idx] = kc + net_hurdle * cr * dt_t;
            if record_cache {
                d_cont_draw[p] = dkc_dr.val();
                d_crisk_dkreq[p] = dcr_dk.val();
                d_crisk_dcont[p] = dcr_doff.val();
            }
            if dts[m] > 0.0 {
                running_tail[p] += net_hurdle * sc[idx] * sb[idx] * dt_t * cr / n0[idx];
            }
            if want_euler {
                let mut sum_cr = T::zero();
                let mut sum_kr = T::zero();
                for ti in 0..total_tr {
                    let kc_i = if need_kva_proj && m + 1 < nt {
                        dkc_dr * raw_cont_tr[ti * np + p]
                    } else {
                        T::zero()
                    };
                    let cr_i = if gamma_fung.val() > 0.0 {
                        dcr_dk * (k_req_tr[ti * nt * np + idx] - gamma_fung * kc_i)
                    } else {
                        k_req_tr[ti * nt * np + idx]
                    };
                    let kr_i = kc_i + net_hurdle * cr_i * dt_t;
                    c_risk_tr[ti * nt * np + idx] = cr_i;
                    kva_res_tr[ti * nt * np + idx] = kr_i;
                    sum_cr += cr_i;
                    sum_kr += kr_i;
                }
                let rem_cr = cr - sum_cr;
                if rem_cr.val().abs() > 1e-15 {
                    if sum_cr.val().abs() > EULER_ZERO_TOL {
                        let sc_f = cr / sum_cr;
                        for ti in 0..total_tr {
                            c_risk_tr[ti * nt * np + idx] *= sc_f;
                        }
                    } else {
                        let inv_n = T::from_f64(1.0 / total_tr as f64);
                        for ti in 0..total_tr {
                            c_risk_tr[ti * nt * np + idx] += rem_cr * inv_n;
                        }
                    }
                }
                let rem_kr = kva_res_all[idx] - sum_kr;
                if rem_kr.val().abs() > 1e-15 {
                    if sum_kr.val().abs() > EULER_ZERO_TOL {
                        let sc_f = kva_res_all[idx] / sum_kr;
                        for ti in 0..total_tr {
                            kva_res_tr[ti * nt * np + idx] *= sc_f;
                        }
                    } else {
                        let inv_n = T::from_f64(1.0 / total_tr as f64);
                        for ti in 0..total_tr {
                            kva_res_tr[ti * nt * np + idx] += rem_kr * inv_n;
                        }
                    }
                }
                if dts[m] > 0.0 {
                    for ti in 0..total_tr {
                        running_tail_tr[ti * np + p] +=
                            net_hurdle * sc[idx] * sb[idx] * dt_t * c_risk_tr[ti * nt * np + idx]
                                / n0[idx];
                    }
                }
            }
        }
        if record_cache {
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
    let mut eu_epe = vec![vec![T::zero(); nt]; if want_euler { total_tr } else { 0 }];
    let mut eu_ene = vec![vec![T::zero(); nt]; if want_euler { total_tr } else { 0 }];
    let mut eu_comp = vec![[T::zero(); 7]; if want_euler { total_tr } else { 0 }];
    let mut eu_dv_buf = vec![vec![T::zero(); np]; if want_euler { total_tr } else { 0 }];
    let mut dv_buf = vec![T::zero(); np];
    let mut sw_buf = vec![T::zero(); np];

    for m in 0..nt {
        let dt = dts[m];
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
            let (v, cf, n0_m, cv, exp) =
                (v_all[idx], cf_all[idx], n0[idx], c_all[idx], exp_net[idx]);
            let dv = v + cf
                - if m == 0 {
                    t0_mtm
                } else {
                    v_all[(m - 1) * np + p]
                };
            dv_buf[p] = dv;
            sdv += dv;
            sc_s += cv;
            let (exp_pos, de_pos, _) = spos_mode(exp, spec.smooth_mode);
            let (exp_neg, de_neg, _) = spos_mode(-exp, spec.smooth_mode);
            sp += exp_pos / n0_m;
            sn += exp_neg / n0_m;

            s_ead += ead_all[idx];
            s_rc += rc_all[idx];
            s_pfe += pfe_all[idx];
            s_add += addon_all[idx];
            s_sacva += k_sa_cva_all[idx];
            s_bacva += k_ba_cva_all[idx];
            s_rwam += rwa_model_all[idx];
            s_rwas += rwa_sa_all[idx];
            s_rwae += rwa_eff_all[idx];
            s_emlr += em_lr_all[idx];
            s_kreq += k_req_all[idx];
            s_crisk += c_risk_all[idx];
            s_kres += kva_res_all[idx];

            let (sc_c, sb_c) = (sc[idx], sb[idx]);
            let (sc_p, sb_p) = if m == 0 {
                (T::one(), T::one())
            } else {
                (sc[(m - 1) * np + p], sb[(m - 1) * np + p])
            };
            let (scsb, dsc, dsb) = (sc_c * sb_c, sc_p - sc_c, sb_p - sb_c);
            sw_buf[p] = scsb;

            // Coupled FCA exposure: (E - C - w_cva * CVA_t^+ - w_kva * KVA_t^+)_+
            let (cva_res_pos, dcva_rp, _) = spos_mode(cva_hat_all[idx], spec.smooth_mode);
            let (kva_res_pos, dkva_rp, _) = spos_mode(kva_res_all[idx], spec.smooth_mode);
            let e_fund = exp
                - spec.fca_cva_deduction_weight * cva_res_pos
                - spec.fca_kva_deduction_weight * kva_res_pos;
            let (ef_pos, def_pos, _) = spos_mode(e_fund, spec.smooth_mode);

            let w_cva = market.lgd_counterparty * sb_p * dsc / n0_m;
            let w_dva = market.lgd_own * sc_p * dsb / n0_m;
            let w_fca = market.funding_borrow_spread * scsb * dt_t / n0_m;
            let w_fba = market.funding_lend_spread * scsb * dt_t / n0_m;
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
                skva += w_kva * c_risk_all[idx];
            }

            if want_euler {
                let inv_n = T::from_f64(1.0 / total_tr as f64);
                let mut sum_pos_i = T::zero();
                let mut sum_neg_i = T::zero();
                let mut sum_ef_i = T::zero();
                let mut ef_tr_p = vec![T::zero(); total_tr];
                for ti in 0..total_tr {
                    let off = ti * nt * np;
                    let vi = v_tr[off + idx];
                    let cfi = cf_tr[off + idx];
                    eu_dv_buf[ti][p] = vi + cfi
                        - if m == 0 {
                            t0_per_trade[ti]
                        } else {
                            v_tr[off + (m - 1) * np + p]
                        };
                    let ei = exp_tr[off + idx];
                    let pos_i = de_pos * ei;
                    let neg_i = de_neg * (-ei);
                    sum_pos_i += pos_i;
                    sum_neg_i += neg_i;
                    let ef_i = def_pos
                        * (ei
                            - spec.fca_cva_deduction_weight * dcva_rp * cva_hat_tr[off + idx]
                            - spec.fca_kva_deduction_weight * dkva_rp * kva_res_tr[off + idx]);
                    ef_tr_p[ti] = ef_i;
                    sum_ef_i += ef_i;
                }
                let rem_pos = exp_pos - sum_pos_i;
                let rem_neg = exp_neg - sum_neg_i;
                let rem_ef = ef_pos - sum_ef_i;
                for ti in 0..total_tr {
                    let off = ti * nt * np;
                    let ei = exp_tr[off + idx];
                    let pos_i = de_pos * ei
                        + if rem_pos.val().abs() > 1e-15 {
                            if sum_pos_i.val().abs() > EULER_ZERO_TOL {
                                (de_pos * ei) * (rem_pos / sum_pos_i)
                            } else {
                                rem_pos * inv_n
                            }
                        } else {
                            T::zero()
                        };
                    let neg_i = de_neg * (-ei)
                        + if rem_neg.val().abs() > 1e-15 {
                            if sum_neg_i.val().abs() > EULER_ZERO_TOL {
                                (de_neg * (-ei)) * (rem_neg / sum_neg_i)
                            } else {
                                rem_neg * inv_n
                            }
                        } else {
                            T::zero()
                        };
                    let ef_i = ef_tr_p[ti]
                        + if rem_ef.val().abs() > 1e-15 {
                            if sum_ef_i.val().abs() > EULER_ZERO_TOL {
                                ef_tr_p[ti] * (rem_ef / sum_ef_i)
                            } else {
                                rem_ef * inv_n
                            }
                        } else {
                            T::zero()
                        };
                    eu_epe[ti][m] += pos_i / n0_m;
                    eu_ene[ti][m] += neg_i / n0_m;
                    if dt > 0.0 {
                        eu_comp[ti][0] += w_cva * pos_i;
                        eu_comp[ti][1] += w_dva * neg_i;
                        eu_comp[ti][2] += w_fca * ef_i;
                        eu_comp[ti][3] += w_fba * neg_i;
                        if has_csa {
                            eu_comp[ti][4] += w_col * c_tr[off + idx];
                        }
                        eu_comp[ti][6] += w_kva * c_risk_tr[off + idx];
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

        if want_euler {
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
            if config.mpor_years > 0.0 {
                let dsc = Q_99 * (config.mpor_years / dt).sqrt();
                match config.dim_mode {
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
                            market.cpty_hazard.survival_probability(times[m]),
                            market.own_hazard.survival_probability(times[m]),
                            curves[0].discount_factor(times[m]),
                        );
                        let w0 = sc0 * sb0;
                        let cv_c = if options.wwr.is_active() {
                            (0..np).fold(T::zero(), |a, p| a + (sw_buf[p] - w0) / n0[m * np + p])
                                * inv_np
                        } else {
                            T::zero()
                        };
                        let wm = market.im_funding_spread * dt_t * (df0 * w0 + cv_c);
                        mva += wm * dim_m;
                        if want_euler && sig.val() > 0.0 {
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
                        let mw = market.im_funding_spread * dt_t;
                        let st_sl = &exp_states[m * np * dim..(m + 1) * np * dim];
                        let n0_sl = &n0[m * np..(m + 1) * np];
                        let tr_dv = want_euler.then_some(eu_dv_buf.as_slice());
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
                        if want_euler {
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

    // 7. Exact t = 0 regulatory snapshot & Differential-Surrogate CVA sensitivities.
    let t0_snapshot = if options.record_t0_snapshot {
        let fx0: Vec<T> = market.fx_spots.clone();
        let c0 = if let Some(csa) = &options.csa {
            eval_csa_target_dyn(t0_mtm, csa)
        } else if let Some(h) = market.csa_threshold {
            t0_mtm - clamp_threshold(t0_mtm, h)
        } else {
            T::zero()
        };
        let exp0 = t0_mtm - c0;
        let berm0: Vec<Option<(usize, f64)>> = berm_policies
            .iter()
            .map(|pol| pol.ex_times.first().copied().map(|te| (0, te)))
            .collect();
        let sc0_eval = eval_pathwise_cre52_saccr(
            saccr_layout,
            spec,
            options.csa.as_ref(),
            market.csa_threshold,
            config.mpor_years,
            0.0,
            t0_mtm,
            c0,
            exp0,
            &fx0,
            opt_fwds_t0,
            &berm0,
            false,
        );
        // Deterministic t = 0 Differential Surrogate: exact means of Y_0, Z_0, CS_0.
        let mut g_state_t0 = vec![T::zero(); dim];
        let mut cs_t0 = [T::zero(); 5];
        if need_cva_surr {
            for p in 0..np {
                for j in 0..dim {
                    g_state_t0[j] += z_cva_t0[p * dim + j];
                }
                for b in 0..5 {
                    cs_t0[b] += cs_labels_t0[p * 5 + b];
                }
            }
            for g in &mut g_state_t0 {
                *g *= inv_np;
            }
            for c_s in &mut cs_t0 {
                *c_s *= inv_np;
            }
        }
        let g_jy_t0 = if inf_jy_sim.is_some() && !jy_cva_grad_t0.is_empty() {
            Some(jy_cva_grad_t0.iter().copied().fold(T::zero(), |a, x| a + x) * inv_np)
        } else {
            None
        };
        let mut cva_s0 = vec![T::zero(); n_fac];
        let mut h_s0 = vec![T::zero(); n_fac];
        map_to_mar50_sensitivities(
            cam,
            sa_cva_layout,
            fmap,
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
            &sa_cva_layout.prepared,
            &cva_s0,
            &h_s0,
            spec.smooth_mode,
            false,
        )?;
        let (ba_cva_cap0, _, _) = eval_pathwise_ba_cva(
            spec,
            sc0_eval.report.ead,
            fmap.m_eff[0],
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
            fmap.m_eff[0],
        );
        let cva_fx_deltas: Vec<T> = (0..n_fx)
            .map(|f| g_state_t0[cam.fx_state_idx(f)] / market.fx_spots[f])
            .collect();
        let cva_ir_lgm: Vec<T> = (0..cam.num_currencies())
            .map(|c| g_state_t0[cam.ir_state_idx(c)])
            .collect();
        let cva_ir_par: Vec<T> = (0..cam.num_currencies())
            .map(|c| cva_ir_lgm[c] * T::from_f64(fmap.ir_state_to_rate_jac[0][c]))
            .collect();
        let haz_par = cs_t0.iter().copied().fold(T::zero(), |a, x| a + x) * market.lgd_counterparty;
        Some(DynamicCapitalT0Snapshot {
            sa_ccr: sc0_eval.report,
            sa_cva_factors: sa_cva_layout.prepared.spec().factors.clone(),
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
        })
    } else {
        None
    };

    let total_xva = cva - dva + fca - fba + colva + mva + kva;
    if ![t0_mtm, cva, dva, fca, fba, colva, mva, kva, total_xva]
        .iter()
        .all(|x| x.all_lanes_finite())
    {
        return Err(DynamicCapitalKvaError::NonFinite(
            "dynamic capital XVA scalar totals".into(),
        ));
    }

    let mut trade_allocations = Vec::with_capacity(if want_euler { total_tr } else { 0 });
    if want_euler {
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
                t0_mtm: t0_per_trade[ti],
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

    let pass1_cache = record_cache.then(|| Pass1ReverseCache {
        dts,
        c_all: c_all.iter().map(|x| x.val()).collect(),
        exp_net: exp_net.iter().map(|x| x.val()).collect(),
        csa_th,
        csa_dmta,
        csa_vlag,
        csa_icall,
        saccr_cache,
        y_cva: y_cva.iter().map(|x| x.val()).collect(),
        z_cva: z_cva.iter().map(|x| x.val()).collect(),
        cs_labels: cs_labels.iter().map(|x| x.val()).collect(),
        surr_fits: surr_fits_f64,
        cs_proj_cache,
        sa_cva_grad_cache,
        ba_cva_cache,
        cap_floor_cache,
        kva_rec_cache,
        cva_hat_all: cva_hat_all.iter().map(|x| x.val()).collect(),
        kva_res_all: kva_res_all.iter().map(|x| x.val()).collect(),
        legacy_addon_dfx: legacy_addon_dfx.to_vec(),
    });

    Ok((
        DynamicCapitalKvaValuation {
            exposure_times: times.to_vec(),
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
            output_floor_binding_prob: floor_bind_prob,
            leverage_ratio_binding_prob: lr_bind_prob,
            rwa_model_binding_prob: model_bind_prob,
            t0_mtm,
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
