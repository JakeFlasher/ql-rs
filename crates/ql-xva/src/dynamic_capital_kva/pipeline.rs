//! Generic `<T: Real>` Dynamic Pathwise Basel III / Endgame Capital-Integrated XVA Pipeline,
//! Albanese–Crépey Backward Fungible-Reserve KVA Recursion, Coupled FCA, and 1-Pass Euler Allocation.

use super::*;
use crate::cg_xva_csa_wwr_predeal::EulerAccum;
use crate::cg_xva_sensi::{clean_pnl, closeout_exposure};
use crate::metrics::ExposureSum;
use ql_math::sample_moments::OrderedSum;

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
    pub(crate) dc: DefaultIncrements<T>,
    pub(crate) db: DefaultIncrements<T>,
    pub(crate) exp_states: Vec<T>,
    pub(crate) t0_mtm: T,
    pub(crate) v_all: Vec<T>,
    pub(crate) cf_all: Vec<T>,
    pub(crate) berm_policies: Vec<FittedBermudanPolicy>,
    pub(super) berm_risk: Vec<BermudanRisk<T>>,
    pub(crate) saccr_layout: DynSaccrLayout<T>,
    pub(crate) sa_cva_layout: DynSaCvaLayout,
    pub(crate) fmap: FactorMappingSchedule<T>,
    pub(crate) dv_dx_all: Vec<T>,
    pub(crate) resets_all: Vec<Vec<TradeResetDeriv<T>>>,
    pub(super) factors: CvaFactors,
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
    let max_exp = times.last().copied().unwrap_or(0.0);
    let overlay_dates = options
        .inf_jy
        .iter()
        .flat_map(|jy| &jy.trades)
        .map(|tr| tr.maturity)
        .filter(|&t| t > 0. && t <= max_exp + time_tol(max_exp));
    let sim_times = build_sim_grid(trades, times, overlay_dates);
    let grid = CgSimulationGrid::from_sim_grid(config, sim_times, times, &cam, &curves)?;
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
            options,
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
            let (bt0, bm, bcf) = eval_frozen_policy_on_states(
                std::slice::from_ref(pol),
                &cam,
                &curves,
                &grid.times,
                times,
                &grid.exp_to_sim,
                np,
                &states,
                &nums,
            )?;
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
                    let window = CashflowWindow::new(prev_t, t_m).on_date();
                    prev_t = t_m;
                    if window.is_empty() {
                        continue;
                    }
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
                                    window.after(pol.ex_times[j]),
                                    &grid.times,
                                    &states[p * dim..],
                                    np * dim,
                                    &nums[p..],
                                    np,
                                    nums[sk * np + p],
                                )
                            }
                            BermudanSettlement::CashSettled => {
                                if window.contains(pol.ex_times[j]) {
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

    let t0_mtm = crate::saccr::signed_sum(t0_per_trade.iter().copied());

    // Evaluate non-Bermudan trades + analytical state gradients across all exposure dates & paths.
    let need_surrogate = options.report_sa_cva()
        || record_cache
        || options
            .capital
            .fca_cva_deduction_weight
            .has_nonzero_derivative_lanes();

    let berm_risk: Vec<_> = if need_surrogate {
        berm_policies
            .iter()
            .map(|pol| BermudanRisk::fit(&cam, &curves, pol, times, &states, &nums))
            .collect()
    } else {
        Vec::new()
    };
    let opening = if options.record_t0_snapshot
        && options
            .csa
            .as_ref()
            .is_some_and(|c| csa_partials(t0_mtm.val(), c).0 != 0.)
    {
        let mut grad = opening_mark_grad(
            &cam,
            &curves,
            trades,
            &precomp,
            &berm_policies,
            options.inf_jy.as_ref(),
            &berm_risk,
            &t0_per_trade,
        );
        if let Some(sim) = &inf_jy_sim {
            grad.push(sim.initial_inflation_delta);
        }
        grad
    } else {
        Vec::new()
    };

    let saccr_layout = build_saccr_layout(market, extensions, options, trades);
    let sa_cva_layout = build_sa_cva_layout(market, extensions, options)?;
    let fmap = build_factor_mapping_schedule(
        &cam,
        &saccr_layout,
        &sa_cva_layout,
        trades,
        times,
        &options.capital,
    )?;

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
    let pricing = ScalarGradCtx {
        cam: &cam,
        curves: &curves,
    };
    let mut opt_fwds_t0 = vec![T::zero(); saccr_layout.n_opt_obs];
    if options.record_t0_snapshot {
        eval_option_fwds(
            &pricing,
            trades,
            &saccr_layout,
            0.,
            &x0,
            |_| false,
            &mut opt_fwds_t0,
        );
    }

    let mut tr_grad = vec![T::zero(); if need_surrogate { dim } else { 0 }];
    let mut grad_sum = vec![OrderedSum::default(); tr_grad.len()];
    let mut prev_t = 0.0_f64;
    for (m, (&t_m, &sk)) in times.iter().zip(&grid.exp_to_sim).enumerate() {
        let dt = t_m - prev_t;
        let window = CashflowWindow::new(prev_t, t_m);
        for p in 0..np {
            let n0_m = nums[sk * np + p];
            let st = &states[(sk * np + p) * dim..(sk * np + p + 1) * dim];
            let idx = m * np + p;
            let st_at =
                |i, t| nearest_time_index(&grid.times, t).map(|rk| states[(rk * np + p) * dim + i]);

            if saccr_layout.n_opt_obs > 0 {
                let off = idx * saccr_layout.n_opt_obs;
                eval_option_fwds(
                    &pricing,
                    trades,
                    &saccr_layout,
                    t_m,
                    st,
                    |i| {
                        let pol = &berm_policies[i];
                        pol.tau_star[p].is_some_and(|j| pol.ex_sim_indices[j] <= sk)
                    },
                    &mut opt_fwds[off..off + saccr_layout.n_opt_obs],
                );
            }

            let [mut mark, mut cash, mut dated] = [OrderedSum::default(); 3];
            if !berm_policies.is_empty() {
                mark.add(v_all[idx]);
                cash.add(cf_all[idx]);
                if need_cfd {
                    dated.add(cf_date_all[idx]);
                }
            }
            grad_sum.fill(OrderedSum::default());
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
                let cf_at = |period| {
                    eval_trade_cashflows_in_interval_ext(
                        &cam,
                        &curves,
                        tr,
                        &precomp.entries[ti],
                        period,
                        &grid.times,
                        &states[p * dim..],
                        np * dim,
                        &nums[p..],
                        np,
                        n0_m,
                    )
                };
                let cft = if dt > 0. { cf_at(window) } else { T::zero() };
                let cfd = if need_cfd {
                    cf_at(window.on_date())
                } else {
                    T::zero()
                };
                mark.add(vt);
                cash.add(cft);
                if need_cfd {
                    dated.add(cfd);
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
                    tr_grad.fill(T::zero());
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
                    for (sum, &delta) in grad_sum.iter_mut().zip(&tr_grad) {
                        sum.add(delta);
                    }
                    if want_euler {
                        let off = ((ti * nt + m) * np + p) * dim;
                        dv_dx_tr[off..off + dim].copy_from_slice(&tr_grad);
                    }
                }
            }

            if need_surrogate && let Some(gap) = options.gap_window(m, times) {
                gap_gradients(
                    &pricing,
                    trades,
                    &precomp,
                    &berm_policies,
                    |pol, j| {
                        if pol.tau_star[p] == Some(j) {
                            T::one()
                        } else {
                            T::zero()
                        }
                    },
                    gap,
                    &grid.times,
                    &states[p * dim..],
                    np * dim,
                    &nums[p..],
                    np,
                    n0_m,
                    |trade_idx, reset_time, state_idx, deriv| {
                        resets_all[idx].push(TradeResetDeriv {
                            trade_idx,
                            reset_time,
                            state_idx,
                            deriv,
                            cashflow: true,
                            berm_ex: None,
                        })
                    },
                );
            }

            // Add Bermudan state gradients (physical swap post-exercise; continuation pre-exercise).
            if need_surrogate && !berm_policies.is_empty() {
                for (bi, pol) in berm_policies.iter().enumerate() {
                    tr_grad.fill(T::zero());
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
                        n0_m * berm_risk[bi].projected[idx],
                        st_at,
                        &mut tr_grad,
                        &mut resets_all[idx],
                    );
                    for (sum, &delta) in grad_sum.iter_mut().zip(&tr_grad) {
                        sum.add(delta);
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
                mark.add(jy_sim.v_all[idx]);
                cash.add(jy_sim.cf_all[idx]);
                if need_cfd {
                    dated.add(jy_sim.cf_date_all[idx]);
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
                    grad_sum[z0_i].add(jy_sim.dv_dz0_all[idx]);
                    if want_euler {
                        for ji in 0..n_jy_tr {
                            let off = (((n_tr + ji) * nt + m) * np + p) * dim;
                            dv_dx_tr[off + z0_i] += jy_sim.dv_dz0_tr[(ji * nt + m) * np + p];
                        }
                    }
                }
            }
            v_all[idx] = mark.value();
            cf_all[idx] = cash.value();
            if need_cfd {
                cf_date_all[idx] = dated.value();
            }
            for (d, sum) in grad_sum.iter().enumerate() {
                dv_dx_all[idx * dim + d] = sum.value();
            }
        }
        prev_t = t_m;
    }

    let ExposurePathState {
        n0,
        sc,
        sb,
        dc,
        db,
        exp_states,
    } = build_exposure_state(
        &cam,
        market,
        options.wwr,
        times,
        &grid.exp_to_sim,
        np,
        &states,
        &nums,
        true,
    )?;

    let factors = if need_surrogate {
        CvaFactors::build(&cam, &grid, times, options.wwr)
    } else {
        CvaFactors::default()
    };

    // Optional legacy static add-on schedule (used only in StaticAddonLegacy mode).
    let (legacy_addon_tr, legacy_addon_agg, legacy_addon_dfx) =
        if options.capital.saccr_mode == DynamicSaCcrMode::StaticAddonLegacy {
            let margined = options.csa.is_some() || market.csa_threshold.is_some();
            let (mut per_trade, mut total, fx) = build_addon_schedule_from_specs(
                &options.capital.legacy_trade_addons,
                trades,
                market,
                extensions,
                times,
                margined,
                config.mpor_years,
            );
            if let Some(jy) = &options.inf_jy {
                for tr in &jy.trades {
                    let unit = CgXvaKvaTradeAddonSpec {
                        maturity: tr.maturity,
                        effective_notional: 1.,
                        supervisory_factor: 0.005,
                        use_supervisory_duration: true,
                    };
                    for (dst, &t) in total.iter_mut().zip(times) {
                        let amount = tr.notional * unit.addon_at(t, margined, config.mpor_years);
                        *dst += amount;
                        per_trade.push(amount);
                    }
                }
            }
            (per_trade, total, fx)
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
        factors: &factors,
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
        dc: &dc,
        db: &db,
        opening: &opening,
        need_surrogate,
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
        dc,
        db,
        exp_states,
        t0_mtm,
        v_all,
        cf_all,
        berm_policies,
        berm_risk,
        saccr_layout,
        sa_cva_layout,
        fmap,
        dv_dx_all,
        resets_all,
        factors,
        valuation,
        pass1_cache,
    })
}

pub(crate) fn center_dim_increments<T: Real>(deltas: &mut [T], inv_n: T) -> DynResult<(T, f64)> {
    gaussian_dim(deltas, inv_n)
        .map_err(|_| DynamicCapitalKvaError::NonFinite("Gaussian DIM variance".into()))
}

// Distinguish cancellation from small currency units. Normalizing the gross
// weights first also keeps a pair of opposing near-maximum positions finite.
#[derive(Clone, Copy)]
enum EulerBasis<T> {
    Signed(T),
    Gross { peak: f64, total: f64 },
    Empty,
}

impl<T: Real> EulerBasis<T> {
    fn new(net: T, n: usize, part: impl Fn(usize) -> T) -> Self {
        let peak = (0..n).map(|i| part(i).val().abs()).fold(0., f64::max);
        if peak == 0. {
            Self::Empty
        } else if net.val().abs() > 1e-12 * peak {
            Self::Signed(net)
        } else {
            let total = (0..n).map(|i| part(i).val().abs() / peak).sum();
            Self::Gross { peak, total }
        }
    }

    fn share(self, part: T, fallback: f64) -> T {
        match self {
            Self::Signed(net) => part / net,
            Self::Gross { peak, total } => T::from_f64((part.val().abs() / peak) / total),
            Self::Empty => T::from_f64(fallback),
        }
    }
}

/// Reconcile one path's trade contributions, preserving zero and offsetting positions.
pub(super) fn enforce_euler_sum<T: Real>(
    buf: &mut [T],
    stride: usize,
    idx: usize,
    target: T,
    fallback_weights: &[f64],
) {
    let n_tr = fallback_weights.len();
    let sum = crate::saccr::signed_sum((0..n_tr).map(|i| buf[i * stride + idx]));
    let rem = target - sum;
    let tolerance = 1e-15 * target.val().abs().max(sum.val().abs());
    if rem.val().abs() <= tolerance && !rem.has_nonzero_derivative_lanes() {
        return;
    }
    let basis = EulerBasis::new(sum, n_tr, |i| buf[i * stride + idx]);
    if let EulerBasis::Signed(net) = basis {
        let scale = target / net;
        for i in 0..n_tr {
            buf[i * stride + idx] *= scale;
        }
    } else {
        for (i, &fallback) in fallback_weights.iter().enumerate() {
            let part = &mut buf[i * stride + idx];
            let weight = basis.share(*part, fallback);
            if weight.val() > 0. {
                *part += rem * weight;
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
    fmap: &'a FactorMappingSchedule<T>,
    factors: &'a CvaFactors,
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
    dc: &'a DefaultIncrements<T>,
    db: &'a DefaultIncrements<T>,
    opening: &'a [T],
    need_surrogate: bool,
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
    cash_vm: Vec<T>,
    exp_net: Vec<T>,
    c_tr: Vec<T>,
    exp_tr: Vec<T>,
    csa_th: Vec<T>,
    csa_dv: Vec<f64>,
    csa_dmta: Vec<f64>,
    csa_vlag: Vec<f64>,
    csa_d: Vec<f64>,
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
    // A simple threshold has no independent amount, so all its cash is VM.
    let mut cash_vm = Vec::new();
    let mut exp_net = path_buffer(nt, np, 1, T::zero())?;
    let n_labels = if has_csa && inp.need_surrogate {
        nt * np
    } else {
        0
    };
    let n_cache = if has_csa && inp.record_cache {
        nt * np
    } else {
        0
    };
    let mut csa_th = vec![T::zero(); n_labels];
    let mut csa_dv = vec![0.0; n_labels];
    let mut csa_dmta = vec![0.0; n_cache];
    let mut csa_vlag = vec![0.0; n_cache];
    let mut csa_d = vec![0.0; n_cache];

    if let Some(csa) = &inp.options.csa {
        let vm0 = cash_vm_target(inp.t0_mtm, csa);
        cash_vm = path_buffer(nt, np, 1, T::zero())?;
        build_csa_balances(
            csa,
            inp.t0_mtm,
            inp.v_all,
            np,
            &mut c_all,
            |idx, vl, d, step, cp| {
                if n_labels != 0 {
                    let (slope, dm) = step.partials(d);
                    csa_th[idx] = slope;
                    csa_dv[idx] = csa_partials(vl.val(), csa).0;
                    if inp.record_cache {
                        csa_vlag[idx] = vl.val();
                        csa_d[idx] = d.val();
                        csa_dmta[idx] = dm;
                    }
                }
                // Eligible VM follows the same transfer gate, without the
                // contractual independent amount or any unpaid cashflows.
                let target = cash_vm_target(vl, csa);
                cash_vm[idx] = if step.full() {
                    target
                } else {
                    let prev = if idx < np { vm0 } else { cash_vm[idx - np] };
                    let vm = prev + step.amount(d, target - prev);
                    if cp.val() == 0.0
                        || vm.val() == 0.0
                        || vm.val().is_sign_negative() != cp.val().is_sign_negative()
                    {
                        T::zero()
                    } else {
                        vm
                    }
                };
            },
        );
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
            exp_net[idx] = closeout_exposure(inp.v_all[idx], c_all[idx], cfu);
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
                let c_zero = c_val.val() == 0. && !c_val.has_nonzero_derivative_lanes();
                let mut basis = EulerBasis::Empty;
                if !c_zero {
                    // Prefer signed lagged marks, then signed current marks. If
                    // both net to zero, use gross lagged marks or the prior shares.
                    for (ti, &t0_i) in inp.t0_per_trade.iter().enumerate() {
                        let off = ti * nt * np;
                        c_tr[off + idx] = if !has_csa {
                            inp.v_tr[off + idx]
                        } else if m >= lag {
                            inp.v_tr[off + (m - lag) * np + p]
                        } else {
                            t0_i
                        };
                    }
                    basis = EulerBasis::new(v_lag, total_tr, |i| c_tr[i * nt * np + idx]);
                    if has_csa && !matches!(basis, EulerBasis::Signed(_)) {
                        let current = |i: usize| inp.v_tr[i * nt * np + idx];
                        if let signed @ EulerBasis::Signed(_) =
                            EulerBasis::new(v_ns, total_tr, current)
                        {
                            basis = signed;
                            for i in 0..total_tr {
                                c_tr[i * nt * np + idx] = current(i);
                            }
                        }
                    }
                    if matches!(basis, EulerBasis::Empty) && m > 0 {
                        let mut net = T::zero();
                        for i in 0..total_tr {
                            let j = i * nt * np + idx;
                            c_tr[j] = c_tr[j - np];
                            net += c_tr[j];
                        }
                        basis = EulerBasis::new(net, total_tr, |i| c_tr[i * nt * np + idx]);
                    }
                }
                for (ti, &fallback) in fallback_weights.iter().enumerate() {
                    let off = ti * nt * np;
                    let vi = inp.v_tr[off + idx];
                    let ci = if c_zero {
                        T::zero()
                    } else {
                        c_val * basis.share(c_tr[off + idx], fallback)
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
                    exp_tr[off + idx] = closeout_exposure(vi, ci, cfui);
                }
            }
        }
    }

    Ok(CsaExposureStage {
        dts,
        c_all,
        cash_vm,
        exp_net,
        c_tr,
        exp_tr,
        csa_th,
        csa_dmta,
        csa_vlag,
        csa_d,
        csa_dv,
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
    let mut berm_ex_buf = vec![DynBermSaccrState::Dead; inp.berm_policies.len()];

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
                let (pfe_v, dpe, dpa) = crate::saccr::static_pfe(e, a_m);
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
                        let ai = inp.legacy_addon_tr[ti * nt + m];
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
                        capped: false,
                        addon: AddonRisk::default(),
                        lev30_addon: None,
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
                            BermudanSettlement::Physical => DynBermSaccrState::PhysicalSwap {
                                swap_start: pol.ex_swaps[j_star].start_time,
                            },
                            BermudanSettlement::CashSettled => DynBermSaccrState::Dead,
                        }
                    } else if let Some(&next_ex_time) =
                        pol.ex_times.iter().find(|&&te| te > t_m + time_tol(te))
                    {
                        DynBermSaccrState::ActiveOption { next_ex_time }
                    } else {
                        DynBermSaccrState::Dead
                    };
                }
                let of_off = idx * inp.saccr_layout.n_opt_obs;
                let opt_sl = &inp.opt_fwds[of_off..of_off + inp.saccr_layout.n_opt_obs];
                let cash_vm = csa_stage
                    .cash_vm
                    .get(idx)
                    .copied()
                    .unwrap_or(csa_stage.c_all[idx]);
                let ev = eval_pathwise_cre52_saccr(
                    inp.saccr_layout,
                    spec,
                    inp.options.csa.as_ref(),
                    inp.market.csa_threshold,
                    inp.config.mpor_years,
                    t_m,
                    inp.v_all[idx],
                    cash_vm,
                    &fx_buf,
                    opt_sl,
                    &berm_ex_buf,
                    inp.want_euler,
                )?;
                rc_all[idx] = ev.report.rc;
                addon_all[idx] = ev.report.add_on_aggregate;
                pfe_all[idx] = ev.report.pfe;
                ead_all[idx] = ev.report.ead;
                em_lr_all[idx] = ev.em_lr;
                if inp.want_euler {
                    let lr_addon = ev.lev30_addon.as_deref().unwrap_or(&ev.addon);
                    let vm_share = if csa_stage.c_all[idx].val() == 0. {
                        T::zero()
                    } else {
                        cash_vm / csa_stage.c_all[idx]
                    };
                    for ti in 0..total_tr {
                        let i = ti * nt * np + idx;
                        let vi = inp.v_tr[i];
                        let after_vm = vi - vm_share * csa_stage.c_tr[i];
                        let credit_exp = if ev.capped { vi } else { after_vm };
                        let lr_exp = match spec.leverage_exposure_mode {
                            DynamicLeverageExposureMode::Lev30SaCcr {
                                recognize_cash_vm: true,
                                ..
                            } => after_vm,
                            DynamicLeverageExposureMode::Lev30SaCcr {
                                recognize_cash_vm: false,
                                ..
                            } => vi,
                            DynamicLeverageExposureMode::DirectRcPlusPfe => credit_exp,
                        };
                        let ead_i = ev.d_ead_d_exp * credit_exp
                            + ev.d_ead_d_addon * ev.addon.trade_addon_euler[ti];
                        let em_i = ev.d_em_d_exp * lr_exp
                            + ev.d_em_d_addon * lr_addon.trade_addon_euler[ti];
                        ead_tr[ti * nt * np + idx] = ead_i;
                        em_lr_tr[ti * nt * np + idx] = em_i;
                    }
                    enforce_euler_sum(&mut ead_tr, nt * np, idx, ev.report.ead, fallback_weights);
                    enforce_euler_sum(&mut em_lr_tr, nt * np, idx, ev.em_lr, fallback_weights);
                }
                if inp.record_cache {
                    saccr_cache.push(SaccrNodeCache {
                        d_ead_d_exp: ev.d_ead_d_exp.val(),
                        d_ead_d_addon: ev.d_ead_d_addon.val(),
                        d_em_d_exp: ev.d_em_d_exp.val(),
                        d_em_d_addon: ev.d_em_d_addon.val(),
                        d_rc_d_floor: ev.d_rc_d_floor.val(),
                        capped: ev.capped,
                        addon: ev.addon.cache(),
                        lev30_addon: ev.lev30_addon.as_ref().map(|a| Box::new(a.cache())),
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
    surr_fits: Vec<DiffSurrogateFit<T>>,
    surr_fits_f64: Vec<DiffSurrogateFit<f64>>,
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

    let need_cva_surr = inp.need_surrogate;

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

    let CvaDiffLabels {
        y: y_cva,
        z: z_cva,
        cs: cs_labels,
        z_t0: z_cva_t0,
        cs_t0: cs_labels_t0,
        y_tr: y_cva_tr,
        z_tr: z_cva_tr,
        cs_tr: cs_labels_tr,
        jy_grad: jy_cva_grad,
        jy_grad_t0: jy_cva_grad_t0,
        jy_grad_tr: jy_cva_grad_tr,
    } = if need_cva_surr {
        build_cva_differential_labels(
            inp.market,
            inp.options,
            inp.cam,
            inp.times,
            &csa_stage.dts,
            inp.fmap,
            inp.factors,
            &csa_stage.exp_net,
            inp.v_all,
            &csa_stage.csa_th,
            &csa_stage.csa_dv,
            inp.opening,
            inp.n0,
            inp.sc,
            inp.sb,
            inp.dc,
            inp.dv_dx_all,
            inp.resets_all,
            inp.inf_jy_sim,
            np,
            fallback_weights,
            &csa_stage.exp_tr,
            inp.dv_dx_tr,
        )
    } else {
        CvaDiffLabels::default()
    };
    let cache_steps = if inp.record_cache { nt } else { 0 };
    let mut surr_fits = Vec::with_capacity(nt);
    let mut surr_fits_f64 = Vec::with_capacity(cache_steps);
    let mut cs_proj_cache: Vec<CsProjCacheStep> = vec![Default::default(); cache_steps];
    let mut sa_cva_grad_cache = vec![(Vec::new(), Vec::new()); cache_steps * np];
    let mut ba_cva_cache = vec![(0., 0.); cache_steps * np];

    let mut cva_s_buf = vec![T::zero(); n_fac];
    let mut hedge_s_buf = vec![T::zero(); n_fac];
    let mut tr_cva_s_buf = vec![T::zero(); if inp.want_euler { n_fac } else { 0 }];
    let mut tr_h_s_buf = vec![T::zero(); if inp.want_euler { n_fac } else { 0 }];
    let empty_labels = vec![T::zero(); if need_cva_surr { 0 } else { np * dim }];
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
            let ead = saccr_stage.ead_all[idx];
            if inp.want_euler && ead.val() != 0. {
                for ti in 0..total_tr {
                    let slot = ti * nt * np + idx;
                    k_ba_cva_tr[slot] =
                        ql_math::scaled_math::mul_ratio(saccr_stage.ead_tr[slot], k_ba, ead);
                }
            }
        }

        let st_m = &inp.exp_states[m * np * dim..(m + 1) * np * dim];
        let (values, gradients, config) = if need_cva_surr {
            (
                &y_cva[m * np..(m + 1) * np],
                &z_cva[m * np * dim..(m + 1) * np * dim],
                &spec.surrogate,
            )
        } else {
            (
                &empty_labels[..np],
                empty_labels.as_slice(),
                &primal_only_cfg,
            )
        };
        let fit = fit_diff_surrogate_internal(st_m, np, dim, values, gradients, config, true)?;

        if need_cva_surr {
            cva_hat_all[m * np..(m + 1) * np].copy_from_slice(&fit.y_hat);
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

            if inp.options.report_sa_cva() {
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
                        }
                        enforce_euler_sum(&mut k_sa_cva_tr, nt * np, idx, k_sa, fallback_weights);
                    }
                }
            }
        }
        if inp.record_cache {
            surr_fits_f64.push(lift_fit_to_f64(&fit));
        }
        surr_fits.push(fit);
    }

    Ok(CvaSurrogateStage {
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
        let weights = inp.fmap.weights[m + 1];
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
                weights,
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
                for ti in 0..total_tr {
                    let slot = ti * nt * np + idx;
                    let ead_i = saccr_stage.ead_tr[slot];
                    let em_i = saccr_stage.em_lr_tr[slot];
                    let k_cva_i = match spec.cva_capital_method {
                        DynamicCvaCapitalMethod::SaCva => cva_stage.k_sa_cva_tr[slot],
                        DynamicCvaCapitalMethod::BaCva => cva_stage.k_ba_cva_tr[slot],
                        DynamicCvaCapitalMethod::StaticRiskWeightOnEad => T::zero(),
                    };
                    let (rwa_sa_i, rwa_mod_i) = weights.amounts(spec, ead_i, k_cva_i);
                    let ki = cf.d_kreq_d_rwa_model * rwa_mod_i
                        + cf.d_kreq_d_rwa_sa * rwa_sa_i
                        + cf.d_kreq_d_em_lr * em_i;
                    k_req_tr[slot] = ki;
                }
                enforce_euler_sum(&mut k_req_tr, nt * np, idx, cf.k_req, fallback_weights);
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
        let mut raw_cont_tr = Vec::new();
        let (coeffs_m, raw_cont) = if m + 1 < nt {
            let fit = &cva_stage.surr_fits[m];
            let project = |tail: &[T], weights: &mut [T]| {
                for (p, (&cash, w)) in tail.iter().zip(weights.iter_mut()).enumerate() {
                    let idx = m * np + p;
                    *w = conditional_amount(inp.n0[idx], inp.sc[idx] * inp.sb[idx])(cash);
                }
                project_on_primal_basis(fit, weights, np)
            };
            let aggregate = project(&running_tail, &mut w_kva_m);
            if inp.want_euler {
                let mut weights = vec![T::zero(); np];
                raw_cont_tr.reserve(total_tr * np);
                for tail in running_tail_tr.chunks_exact(np) {
                    raw_cont_tr.extend(project(tail, &mut weights).1);
                }
            }
            aggregate
        } else {
            (Vec::new(), vec![T::zero(); np])
        };

        let mut kva_cont = Vec::with_capacity(if inp.record_cache { np } else { 0 });
        let mut d_cont_draw = vec![0.0; if inp.record_cache { np } else { 0 }];
        let mut d_crisk_dkreq = vec![0.0; if inp.record_cache { np } else { 0 }];
        let mut d_crisk_dcont = vec![0.0; if inp.record_cache { np } else { 0 }];

        for p in 0..np {
            let idx = m * np + p;
            let (kc, dkc_dr, _) = spos_mode(raw_cont[p], spec.smooth_mode);
            let (cr, dcr_dk, _) = spos_mode(
                floor_stage.k_req_all[idx] - gamma_fung * kc,
                spec.smooth_mode,
            );
            let dcr_doff = -dcr_dk;
            c_risk_all[idx] = cr;
            kva_res_all[idx] = kc + net_hurdle * cr * dt_t;
            if inp.record_cache {
                kva_cont.push(kc.val());
                d_cont_draw[p] = dkc_dr.val();
                d_crisk_dkreq[p] = dcr_dk.val();
                d_crisk_dcont[p] = dcr_doff.val();
            }
            if csa_stage.dts[m] > 0.0 {
                running_tail[p] += net_hurdle * inp.sc[idx] * inp.sb[idx] * dt_t * cr / inp.n0[idx];
            }
            if inp.want_euler {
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
                }
                enforce_euler_sum(&mut c_risk_tr, nt * np, idx, cr, fallback_weights);
                enforce_euler_sum(
                    &mut kva_res_tr,
                    nt * np,
                    idx,
                    kva_res_all[idx],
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
                kva_cont,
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
    let vm0 = opening_vm(
        inp.t0_mtm,
        inp.options.csa.as_ref(),
        inp.market.csa_threshold,
    );
    let berm0: Vec<_> = inp
        .berm_policies
        .iter()
        .map(|pol| DynBermSaccrState::ActiveOption {
            next_ex_time: pol.ex_times[0],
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
        vm0,
        &fx0,
        inp.opt_fwds_t0,
        &berm0,
        false,
    )?;
    let mut states = vec![ExposureSum::new(); dim];
    let mut spreads = [ExposureSum::new(); 5];
    for p in 0..np {
        for j in 0..dim {
            states[j].push(cva_stage.z_cva_t0[p * dim + j]);
        }
        for b in 0..5 {
            spreads[b].push(cva_stage.cs_labels_t0[p * 5 + b]);
        }
    }
    let mean = |s: ExposureSum<T>| s.per_path(inv_np, T::one());
    let g_state_t0: Vec<_> = states.into_iter().map(mean).collect();
    let cs_t0 = spreads.map(mean);
    let g_jy_t0 = (inp.inf_jy_sim.is_some() && !cva_stage.jy_cva_grad_t0.is_empty())
        .then(|| path_mean(&cva_stage.jy_cva_grad_t0, inv_np));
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
        inp.fmap.weights[0],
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
    let snapshot = DynamicCapitalT0Snapshot {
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
    };
    let sc = &snapshot.sa_ccr;
    let amounts = [
        sc.rc,
        sc.add_on_ir,
        sc.add_on_fx,
        sc.add_on_credit,
        sc.add_on_equity,
        sc.add_on_commodity,
        sc.add_on_aggregate,
        sc.multiplier,
        sc.pfe,
        sc.ead,
        snapshot.leverage_exposure,
        snapshot.sa_cva_capital,
        snapshot.sa_cva_rwa,
        snapshot.ba_cva_capital,
        snapshot.ba_cva_rwa,
        snapshot.rwa_model,
        snapshot.rwa_sa,
        snapshot.rwa_effective,
        snapshot.k_req_rwa,
        snapshot.k_req_lr,
        snapshot.k_req,
        snapshot.cva_hazard_parallel_sensi,
    ];
    if amounts
        .iter()
        .chain(&snapshot.cva_state_gradient)
        .chain(&snapshot.cva_fx_deltas_cash_per_spot)
        .chain(&snapshot.cva_ir_parallel_dv01_raw)
        .chain(&snapshot.cva_ir_lgm_state_sensi)
        .chain(&snapshot.cva_credit_spread_sensis)
        .chain(&snapshot.sa_cva_cva_sensis)
        .chain(&snapshot.sa_cva_hedge_sensis)
        .any(|x| !x.all_lanes_finite())
    {
        return Err(DynamicCapitalKvaError::NonFinite(
            "t0 capital snapshot".into(),
        ));
    }
    Ok(Some(snapshot))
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
    let mut dim_p = Vec::with_capacity(nt);
    let [
        mut cva,
        mut dva,
        mut fca,
        mut fba,
        mut colva,
        mut mva,
        mut kva,
    ] = [T::zero(); 7];
    let mut eu = EulerAccum::new(if inp.want_euler { total_tr } else { 0 }, nt, np);
    let mut pos_tr_p = vec![T::zero(); if inp.want_euler { total_tr } else { 0 }];
    let mut neg_tr_p = vec![T::zero(); if inp.want_euler { total_tr } else { 0 }];
    let mut ef_tr_p = vec![T::zero(); if inp.want_euler { total_tr } else { 0 }];
    let mut dv_buf = vec![T::zero(); np];
    let mut sw_buf = vec![T::zero(); np];

    for m in 0..nt {
        let dt = csa_stage.dts[m];
        let dt_t = T::from_f64(dt);
        let [mut sp, mut sn] = [ExposureSum::new(); 2];
        let [mut scva, mut sdva, mut sfca, mut sfba, mut scol, mut skva] = [ExposureSum::new(); 6];

        for p in 0..np {
            let idx = m * np + p;
            let (v, cf, n0_m, cv, exp) = (
                inp.v_all[idx],
                inp.cf_all[idx],
                inp.n0[idx],
                csa_stage.c_all[idx],
                csa_stage.exp_net[idx],
            );
            let dv = clean_pnl(
                v,
                cf,
                if m == 0 {
                    inp.t0_mtm
                } else {
                    inp.v_all[(m - 1) * np + p]
                },
            );
            if !exp.all_lanes_finite()
                || !dv.all_lanes_finite()
                || !n0_m.all_lanes_finite()
                || n0_m.val() <= 0.
            {
                return Err(DynamicCapitalKvaError::NonFinite(
                    "dynamic exposure, P&L or numeraire".into(),
                ));
            }
            dv_buf[p] = dv;
            let (exp_pos, de_pos, _) = spos_mode(exp, spec.smooth_mode);
            let (exp_neg, de_neg, _) = spos_mode(-exp, spec.smooth_mode);
            sp.push(exp_pos / n0_m);
            sn.push(exp_neg / n0_m);

            let (sc_c, sb_c) = (inp.sc[idx], inp.sb[idx]);
            let (sc_p, sb_p) = if m == 0 {
                (T::one(), T::one())
            } else {
                (inp.sc[(m - 1) * np + p], inp.sb[(m - 1) * np + p])
            };
            let (scsb, dsc, dsb) = (sc_c * sb_c, inp.dc.at(m, idx), inp.db.at(m, idx));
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
                scva.push(w_cva * exp_pos);
                sdva.push(w_dva * exp_neg);
                sfca.push(w_fca * ef_pos);
                sfba.push(w_fba * exp_neg);
                if has_csa {
                    scol.push(w_col * cv);
                }
                skva.push(w_kva * kva_stage.c_risk_all[idx]);
            }

            if inp.want_euler {
                for ti in 0..total_tr {
                    let off = ti * nt * np;
                    let vi = inp.v_tr[off + idx];
                    let cfi = inp.cf_tr[off + idx];
                    eu.dv_buf[ti][p] = clean_pnl(
                        vi,
                        cfi,
                        if m == 0 {
                            inp.t0_per_trade[ti]
                        } else {
                            inp.v_tr[off + (m - 1) * np + p]
                        },
                    );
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
                }
                enforce_euler_sum(&mut pos_tr_p, 1, 0, exp_pos, &fallback_weights);
                enforce_euler_sum(&mut neg_tr_p, 1, 0, exp_neg, &fallback_weights);
                enforce_euler_sum(&mut ef_tr_p, 1, 0, ef_pos, &fallback_weights);
                for ti in 0..total_tr {
                    let off = ti * nt * np;
                    let pos_i = pos_tr_p[ti];
                    let neg_i = neg_tr_p[ti];
                    let ef_i = ef_tr_p[ti];
                    eu.current[ti][0].push(pos_i / n0_m);
                    eu.current[ti][1].push(neg_i / n0_m);
                    if dt > 0.0 {
                        eu.comp[ti][0].push(w_cva * pos_i);
                        eu.comp[ti][1].push(w_dva * neg_i);
                        eu.comp[ti][2].push(w_fca * ef_i);
                        eu.comp[ti][3].push(w_fba * neg_i);
                        if has_csa {
                            eu.comp[ti][4].push(w_col * csa_stage.c_tr[off + idx]);
                        }
                        eu.comp[ti][6].push(w_kva * kva_stage.c_risk_tr[off + idx]);
                    }
                }
            }
        }

        epe.push(sp.per_path(inv_np, T::one()));
        ene.push(sn.per_path(inv_np, T::one()));
        eu.finish_date(m, inv_np);

        let mut dim_m = T::zero();
        if dt > 0.0 {
            cva += scva.per_path(inv_np, T::one());
            dva += sdva.per_path(inv_np, T::one());
            fca += sfca.per_path(inv_np, T::one());
            fba += sfba.per_path(inv_np, T::one());
            colva += scol.per_path(inv_np, T::one());
            kva += skva.per_path(inv_np, T::one());
            if inp.config.mpor_years > 0.0 {
                let dsc = Q_99 * (inp.config.mpor_years / dt).sqrt();
                match inp.config.dim_mode {
                    MvaDimMode::UnconditionalGaussian => {
                        let (sig, scale) = center_dim_increments(&mut dv_buf, inv_np)?;
                        dim_m = T::from_f64(dsc) * (sig * scale);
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
                            eu.add_gaussian_mva(&dv_buf, inv_np, wm * (T::from_f64(dsc) / sig));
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
                        let tr_dv = inp.want_euler.then_some(eu.dv_buf.as_slice());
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
                                eu.comp[ti][5].push(mw * v);
                            }
                        }
                    }
                }
            }
        }
        dim_p.push(dim_m);
    }

    let checked_profile = |v: Vec<T>| {
        if v.iter().any(|x| !x.all_lanes_finite()) {
            return Err(DynamicCapitalKvaError::NonFinite(
                "dynamic capital profile".into(),
            ));
        }
        Ok(v)
    };
    let profile = |paths: &[T]| {
        checked_profile(
            paths
                .chunks_exact(np)
                .map(|row| path_mean(row, inv_np))
                .collect(),
        )
    };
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
        for (ti, &mark) in inp.t0_per_trade.iter().enumerate() {
            let a = eu
                .take_trade(ti, mark, inv_np)
                .ok_or_else(|| DynamicCapitalKvaError::NonFinite(format!("Euler trade {ti}")))?;
            trade_allocations.push(DynamicCapitalTradeAllocation {
                trade_index: ti,
                t0_mtm: a.t0_mtm,
                allocated_epe: a.allocated_epe,
                allocated_ene: a.allocated_ene,
                cva: a.cva,
                dva: a.dva,
                fca: a.fca,
                fba: a.fba,
                colva: a.colva,
                mva: a.mva,
                kva: a.kva,
                total_xva: a.total_xva,
            });
        }
    }

    let pass1_cache = inp.record_cache.then(|| Pass1ReverseCache {
        dts: csa_stage.dts,
        c_all: csa_stage.c_all.iter().map(|x| x.val()).collect(),
        cash_vm: csa_stage.cash_vm.iter().map(|x| x.val()).collect(),
        exp_net: csa_stage.exp_net.iter().map(|x| x.val()).collect(),
        csa_th: csa_stage.csa_th.iter().map(|x| x.val()).collect(),
        csa_dmta: csa_stage.csa_dmta,
        csa_vlag: csa_stage.csa_vlag,
        csa_d: csa_stage.csa_d,
        csa_dv: csa_stage.csa_dv,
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
            discounted_epe: checked_profile(epe)?,
            discounted_ene: checked_profile(ene)?,
            expected_collateral: profile(&csa_stage.c_all)?,
            dynamic_im_profile: checked_profile(dim_p)?,
            expected_ead_profile: profile(&saccr_stage.ead_all)?,
            expected_rc_profile: profile(&saccr_stage.rc_all)?,
            expected_pfe_profile: profile(&saccr_stage.pfe_all)?,
            expected_addon_profile: profile(&saccr_stage.addon_all)?,
            expected_sa_cva_profile: profile(&cva_stage.k_sa_cva_all)?,
            expected_ba_cva_profile: profile(&cva_stage.k_ba_cva_all)?,
            expected_rwa_model_profile: profile(&floor_stage.rwa_model_all)?,
            expected_rwa_sa_profile: profile(&floor_stage.rwa_sa_all)?,
            expected_rwa_effective_profile: profile(&floor_stage.rwa_eff_all)?,
            expected_em_lr_profile: profile(&saccr_stage.em_lr_all)?,
            expected_k_req_profile: profile(&floor_stage.k_req_all)?,
            expected_capital_at_risk_profile: profile(&kva_stage.c_risk_all)?,
            expected_kva_reserve_profile: profile(&kva_stage.kva_res_all)?,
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
