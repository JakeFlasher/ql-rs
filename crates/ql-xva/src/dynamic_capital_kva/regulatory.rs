//! Dynamic Pathwise CRE52 `SA-CCR`, MAR50 `SA-CVA` / `BA-CVA`, Basel Endgame 72.5%
//! Output-Floor (`RBC20.11`), and `LEV30` Leverage Ratio Exposure Measure.

use super::*;

// ===========================================================================
// 4. Dynamic Pathwise CRE52 SA-CCR, MAR50 SA-CVA / BA-CVA, Output Floor & LEV30
// ===========================================================================

#[inline]
pub(crate) fn saccr_sd(start: f64, end: f64) -> f64 {
    let dur = (end - start).max(0.0);
    (-0.05 * start).exp() * dur * phi1_decay_v16(0.05 * dur)
}

#[inline]
fn canonical_fx_pair(dom: &str, fgn: &str) -> (String, bool) {
    let (a, b) = (
        dom.trim().to_ascii_uppercase(),
        fgn.trim().to_ascii_uppercase(),
    );
    if a <= b {
        (format!("{a}/{b}"), false)
    } else {
        (format!("{b}/{a}"), true)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum DynSaccrClassMeta {
    Ir {
        ccy_idx: usize,
        start_time: f64,
        end_time: f64,
    },
    Fx {
        pair_idx: usize,
        inverted: bool,
    },
    Credit {
        entity_idx: usize,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum DynSaccrOptionMeta {
    None,
    FxOption {
        opt_idx: usize,
        strike: f64,
        expiry: f64,
        is_call: bool,
        is_bought: bool,
    },
    BermudanSwaption {
        opt_idx: usize,
        berm_idx: usize,
        strike: f64,
        shift: f64,
        is_payer: bool,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct DynSaccrTradeMeta<T: Real = f64> {
    pub(crate) trade_idx: usize,
    pub(crate) maturity: f64,
    pub(crate) base_notional: T,
    pub(crate) fx_ccy_idx: usize,
    pub(crate) is_long_primary: bool,
    pub(crate) class: DynSaccrClassMeta,
    pub(crate) option: DynSaccrOptionMeta,
}

#[derive(Clone, Debug)]
pub(crate) struct DynSaccrLayout<T: Real = f64> {
    pub(crate) trades: Vec<DynSaccrTradeMeta<T>>,
    pub(crate) n_ccy: usize,
    pub(crate) fx_pairs: Vec<String>,
    pub(crate) credit_entities: Vec<(String, f64, f64)>,
    pub(crate) n_opt_obs: usize,
}

pub(crate) fn build_saccr_layout<T: Real, M: Real>(
    market: &CgXvaMarketInputs<M>,
    extensions: &CgXvaMarketExtensions<M>,
    options: &DynamicCapitalKvaOptions<T>,
    trades: &[CgXvaTradeSpec],
) -> DynSaccrLayout<T> {
    let n_ccy = market.zero_curves.len();
    let dom_ccy = &market.zero_curves[0].ccy;
    let mut fx_pairs: Vec<String> = Vec::new();
    let mut credit_entities: Vec<(String, f64, f64)> = Vec::new();
    let mut meta =
        Vec::with_capacity(trades.len() + options.inf_jy.as_ref().map_or(0, |j| j.trades.len()));
    let mut n_opt_obs = 0usize;
    let mut berm_counter = 0usize;

    let mut get_pair = |f_ccy: usize| -> (usize, bool) {
        let (pair, inv) = canonical_fx_pair(dom_ccy, &market.zero_curves[f_ccy].ccy);
        if let Some(pos) = fx_pairs.iter().position(|p| p == &pair) {
            (pos, inv)
        } else {
            fx_pairs.push(pair);
            (fx_pairs.len() - 1, inv)
        }
    };
    let mut get_entity = |name: String, sf: f64, rho: f64| -> usize {
        if let Some(pos) = credit_entities.iter().position(|(e, _, _)| e == &name) {
            pos
        } else {
            credit_entities.push((name, sf, rho));
            credit_entities.len() - 1
        }
    };

    for (ti, tr) in trades.iter().enumerate() {
        match tr {
            CgXvaTradeSpec::VanillaSwap(s) => {
                let end = s.payment_times.last().copied().unwrap_or(0.0);
                meta.push(DynSaccrTradeMeta {
                    trade_idx: ti,
                    maturity: end,
                    base_notional: T::from_f64(s.notional.abs()),
                    fx_ccy_idx: s.ccy_idx,
                    is_long_primary: s.is_payer,
                    class: DynSaccrClassMeta::Ir {
                        ccy_idx: s.ccy_idx,
                        start_time: s.start_time,
                        end_time: end,
                    },
                    option: DynSaccrOptionMeta::None,
                });
            }
            CgXvaTradeSpec::FxForward(f) => {
                let (pair_idx, inv) = get_pair(f.foreign_ccy_idx);
                meta.push(DynSaccrTradeMeta {
                    trade_idx: ti,
                    maturity: f.maturity,
                    base_notional: T::from_f64(f.foreign_notional.abs()),
                    fx_ccy_idx: f.foreign_ccy_idx,
                    is_long_primary: f.receive_foreign,
                    class: DynSaccrClassMeta::Fx {
                        pair_idx,
                        inverted: inv,
                    },
                    option: DynSaccrOptionMeta::None,
                });
            }
            CgXvaTradeSpec::ConstNotionalXccy(x) => {
                let end = x.payment_times.last().copied().unwrap_or(0.0);
                let (pair_idx, inv) = get_pair(x.foreign_ccy_idx);
                meta.push(DynSaccrTradeMeta {
                    trade_idx: ti,
                    maturity: end,
                    base_notional: T::from_f64(x.foreign_notional.abs()),
                    fx_ccy_idx: x.foreign_ccy_idx,
                    is_long_primary: x.receive_foreign_leg,
                    class: DynSaccrClassMeta::Fx {
                        pair_idx,
                        inverted: inv,
                    },
                    option: DynSaccrOptionMeta::None,
                });
            }
            CgXvaTradeSpec::MtmResetXccy(x) => {
                let end = x.payment_times.last().copied().unwrap_or(0.0);
                let (pair_idx, inv) = get_pair(x.foreign_ccy_idx);
                meta.push(DynSaccrTradeMeta {
                    trade_idx: ti,
                    maturity: end,
                    base_notional: T::from_f64(x.foreign_notional.abs()),
                    fx_ccy_idx: x.foreign_ccy_idx,
                    is_long_primary: x.receive_foreign_leg,
                    class: DynSaccrClassMeta::Fx {
                        pair_idx,
                        inverted: inv,
                    },
                    option: DynSaccrOptionMeta::None,
                });
            }
            CgXvaTradeSpec::FxOption(o) => {
                let (pair_idx, inv) = get_pair(o.foreign_ccy_idx);
                let opt_idx = n_opt_obs;
                n_opt_obs += 1;
                meta.push(DynSaccrTradeMeta {
                    trade_idx: ti,
                    maturity: o.expiry,
                    base_notional: T::from_f64(o.foreign_notional.abs()),
                    fx_ccy_idx: o.foreign_ccy_idx,
                    is_long_primary: o.is_call == o.is_long,
                    class: DynSaccrClassMeta::Fx {
                        pair_idx,
                        inverted: inv,
                    },
                    option: DynSaccrOptionMeta::FxOption {
                        opt_idx,
                        strike: o.strike,
                        expiry: o.expiry,
                        is_call: o.is_call,
                        is_bought: o.is_long,
                    },
                });
            }
            CgXvaTradeSpec::BermudanSwaption(b) => {
                let end = b.payment_times.last().copied().unwrap_or(0.0);
                let start = b
                    .swap_start_times
                    .as_ref()
                    .and_then(|v| v.first().copied())
                    .unwrap_or_else(|| b.exercise_times.first().copied().unwrap_or(0.0));
                let opt_idx = n_opt_obs;
                n_opt_obs += 1;
                let berm_idx = berm_counter;
                berm_counter += 1;
                meta.push(DynSaccrTradeMeta {
                    trade_idx: ti,
                    maturity: end,
                    base_notional: T::from_f64(b.notional.abs()),
                    fx_ccy_idx: b.ccy_idx,
                    is_long_primary: b.is_payer,
                    class: DynSaccrClassMeta::Ir {
                        ccy_idx: b.ccy_idx,
                        start_time: start,
                        end_time: end,
                    },
                    option: DynSaccrOptionMeta::BermudanSwaption {
                        opt_idx,
                        berm_idx,
                        strike: b.fixed_rate,
                        shift: options.capital.saccr_ir_option_shift,
                        is_payer: b.is_payer,
                    },
                });
            }
            CgXvaTradeSpec::Zciis(z) => {
                let inf_ccy = extensions
                    .inflation_factors
                    .get(z.inf_idx)
                    .map_or(0, |f| f.ccy_idx);
                meta.push(DynSaccrTradeMeta {
                    trade_idx: ti,
                    maturity: z.maturity,
                    base_notional: T::from_f64(z.notional.abs()),
                    fx_ccy_idx: inf_ccy,
                    is_long_primary: z.receive_inflation,
                    class: DynSaccrClassMeta::Ir {
                        ccy_idx: inf_ccy,
                        start_time: 0.0,
                        end_time: z.maturity,
                    },
                    option: DynSaccrOptionMeta::None,
                });
            }
            CgXvaTradeSpec::Cds(c) => {
                let end = c.payment_times.last().copied().unwrap_or(0.0);
                let ent = get_entity(
                    format!("CR_{}", c.cr_idx),
                    options.capital.saccr_credit_sf,
                    0.5,
                );
                meta.push(DynSaccrTradeMeta {
                    trade_idx: ti,
                    maturity: end,
                    base_notional: T::from_f64(c.notional.abs()),
                    fx_ccy_idx: c.ccy_idx,
                    is_long_primary: c.buy_protection,
                    class: DynSaccrClassMeta::Credit { entity_idx: ent },
                    option: DynSaccrOptionMeta::None,
                });
            }
        }
    }
    if let Some(jy) = &options.inf_jy {
        for (ji, tr) in jy.trades.iter().enumerate() {
            meta.push(DynSaccrTradeMeta {
                trade_idx: trades.len() + ji,
                maturity: tr.maturity,
                base_notional: tr.notional.abs(),
                fx_ccy_idx: 0,
                is_long_primary: tr.receive_inflation,
                class: DynSaccrClassMeta::Ir {
                    ccy_idx: 0,
                    start_time: 0.0,
                    end_time: tr.maturity,
                },
                option: DynSaccrOptionMeta::None,
            });
        }
    }
    DynSaccrLayout {
        trades: meta,
        n_ccy,
        fx_pairs,
        credit_entities,
        n_opt_obs,
    }
}

#[inline]
pub(crate) fn black76_saccr_delta<T: Real>(
    fwd: T,
    strike: f64,
    expiry: f64,
    sup_vol: f64,
    shift: f64,
    is_call: bool,
    is_bought: bool,
) -> (T, T) {
    let phi = if is_call { 1.0 } else { -1.0 };
    let omega = if is_bought { 1.0 } else { -1.0 };
    let st = sup_vol * expiry.max(0.0).sqrt();
    let f = (fwd + T::from_f64(shift)).max_val(T::from_f64(1e-10));
    let k = (strike + shift).max(1e-10);
    if st <= 1e-15 {
        let p = if (f.val() > k) == is_call { 1.0 } else { 0.0 };
        return (T::from_f64(omega * phi * p), T::zero());
    }
    let ratio = f.val() / k;
    let log_ratio = if (0.5..=2.0).contains(&ratio) {
        ((f - T::from_f64(k)) / T::from_f64(k)).ln_1p()
    } else {
        f.ln() - T::from_f64(k.ln())
    };
    let d = (log_ratio + T::from_f64(0.5 * st * st)) / T::from_f64(st);
    let sd = T::from_f64(phi) * d;
    let delta = T::from_f64(omega * phi) * sd.norm_cdf();
    let ddelta_dfwd = T::from_f64(omega / st) * sd.norm_pdf() / f;
    (delta, ddelta_dfwd)
}

#[derive(Clone, Debug)]
pub(crate) struct PathwiseSaCcrEval<T: Real> {
    pub(crate) report: SaCcrReport<T>,
    pub(crate) em_lr: T,
    pub(crate) d_ead_d_exp: T,
    pub(crate) d_ead_d_addon: T,
    pub(crate) d_em_d_exp: T,
    pub(crate) d_em_d_addon: T,
    pub(crate) d_rc_d_floor: T,
    /// Exact per-trade Euler add-on contribution satisfying $\sum_i a_i = \mathrm{AddOn}^{\mathrm{agg}}$.
    pub(crate) trade_addon_euler: Vec<T>,
    /// Per-trade `d(AddOn_agg) / d(opt_fwd)` for option trades.
    pub(crate) d_addon_d_opt_fwd: Vec<(usize, T)>,
    /// Per-foreign-currency `d(AddOn_agg) / d(x_fx)` (log FX spot state!).
    pub(crate) d_addon_d_fx_state: Vec<T>,
}

/// Evaluates exact or $C^2$-smoothed Basel CRE52 `SA-CCR` and `LEV30` Leverage Exposure Measure
/// at one `(t_m, path)` node, returning both primal values and exact analytical sensitivities
/// for Euler attribution and reverse-mode AAD.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_pathwise_cre52_saccr<T: Real>(
    layout: &DynSaccrLayout<T>,
    spec: &DynamicCapitalKvaSpec<T>,
    csa: Option<&CgXvaCsaSpec<T>>,
    simple_csa_threshold: Option<T>,
    mpor_years: f64,
    t_m: f64,
    v_net: T,
    exp_net: T,
    fx_spots: &[T],
    opt_fwds: &[T],
    berm_exercised: &[Option<(usize, f64)>],
    need_euler: bool,
) -> PathwiseSaCcrEval<T> {
    let is_margined = csa.is_some() || simple_csa_threshold.is_some();
    let mode = spec.smooth_mode;
    let mpor_eff = mpor_years.max(10.0 / 250.0);

    // 1. Replacement cost (CRE52.10 / CRE52.18).
    let (rc, d_rc_d_exp, d_rc_d_floor) = if is_margined {
        let (th, mta) = if let Some(c) = csa {
            (c.threshold_call, c.mta_call)
        } else {
            (simple_csa_threshold.unwrap_or_else(T::zero), T::zero())
        };
        let fl = th + mta - spec.saccr_nica;
        let (m1, dm1_e, dm1_f) = smax_signed_mode(exp_net, fl, mode);
        let (rc_v, drc_m1, _) = spos_mode(m1, mode);
        (rc_v, drc_m1 * dm1_e, drc_m1 * dm1_f)
    } else {
        let (rc_v, drc_e, _) = spos_mode(exp_net, mode);
        (rc_v, drc_e, T::zero())
    };

    // 2. Trade-level signed effective notionals into IR, FX, and Credit hedging sets.
    let n_tr = layout.trades.len();
    let mut ir_b = vec![[T::zero(); 3]; layout.n_ccy];
    let mut fx_b = vec![T::zero(); layout.fx_pairs.len()];
    let mut cr_b = vec![T::zero(); layout.credit_entities.len()];
    // Store per-trade `(eff_notional, d_eff_d_opt_fwd, bucket_info)` for exact Euler & AAD.
    let mut tr_eff = vec![T::zero(); n_tr];
    let mut tr_dopt = vec![(usize::MAX, T::zero()); n_tr];
    let mut tr_bucket: Vec<(u8, usize, usize)> = vec![(0, 0, 0); n_tr];

    for (k, tm) in layout.trades.iter().enumerate() {
        let rem_mat = tm.maturity - t_m;
        if rem_mat <= time_tol(tm.maturity) {
            continue;
        }
        let fx_s = if tm.fx_ccy_idx == 0 {
            T::one()
        } else {
            fx_spots[tm.fx_ccy_idx - 1]
        };
        let mf = if is_margined {
            1.5 * mpor_eff.sqrt()
        } else {
            rem_mat.clamp(10.0 / 250.0, 1.0).sqrt()
        };

        let (delta, ddelta_dfwd, opt_slot, adj_start) = match tm.option {
            DynSaccrOptionMeta::None => (
                if tm.is_long_primary {
                    T::one()
                } else {
                    -T::one()
                },
                T::zero(),
                usize::MAX,
                None,
            ),
            DynSaccrOptionMeta::FxOption {
                opt_idx,
                strike,
                expiry,
                is_call,
                is_bought,
            } => {
                let rem_ex = expiry - t_m;
                if rem_ex <= time_tol(expiry) {
                    continue;
                }
                let (d, dd) = black76_saccr_delta(
                    opt_fwds[opt_idx],
                    strike,
                    rem_ex,
                    0.15,
                    0.0,
                    is_call,
                    is_bought,
                );
                (d, dd, opt_idx, None)
            }
            DynSaccrOptionMeta::BermudanSwaption {
                opt_idx,
                berm_idx,
                strike,
                shift,
                is_payer,
            } => {
                if let Some((is_ex, next_ex_or_start)) =
                    berm_exercised.get(berm_idx).copied().flatten()
                {
                    if is_ex == 1 {
                        // Already physically exercised -> live vanilla swap.
                        (
                            if is_payer { T::one() } else { -T::one() },
                            T::zero(),
                            usize::MAX,
                            Some(0.0),
                        )
                    } else if is_ex == 2 {
                        // Cash-settled or expired -> dead.
                        continue;
                    } else {
                        let rem_ex = (next_ex_or_start - t_m).max(0.0);
                        let (d, dd) = black76_saccr_delta(
                            opt_fwds[opt_idx],
                            strike,
                            rem_ex,
                            0.50,
                            shift,
                            is_payer,
                            true,
                        );
                        (d, dd, opt_idx, Some(rem_ex))
                    }
                } else {
                    let rem_ex = match tm.class {
                        DynSaccrClassMeta::Ir { start_time, .. } => (start_time - t_m).max(0.0),
                        _ => 0.0,
                    };
                    let (d, dd) = black76_saccr_delta(
                        opt_fwds[opt_idx],
                        strike,
                        rem_ex,
                        0.50,
                        shift,
                        is_payer,
                        true,
                    );
                    (d, dd, opt_idx, Some(rem_ex))
                }
            }
        };

        let base_scaled = tm.base_notional * T::from_f64(mf) * fx_s;
        match tm.class {
            DynSaccrClassMeta::Ir {
                ccy_idx,
                start_time,
                end_time,
            } => {
                let s_rem = adj_start.unwrap_or_else(|| (start_time - t_m).max(0.0));
                let e_rem = (end_time - t_m).max(s_rem);
                let bucket = if e_rem < 1.0 {
                    0
                } else if e_rem <= 5.0 {
                    1
                } else {
                    2
                };
                let sd = saccr_sd(s_rem, e_rem);
                let eff = delta * base_scaled * T::from_f64(sd);
                ir_b[ccy_idx][bucket] += eff;
                tr_eff[k] = eff;
                tr_dopt[k] = (opt_slot, ddelta_dfwd * base_scaled * T::from_f64(sd));
                tr_bucket[k] = (1, ccy_idx, bucket);
            }
            DynSaccrClassMeta::Fx {
                pair_idx, inverted, ..
            } => {
                let sgn = if inverted { -1.0 } else { 1.0 };
                let eff = delta * base_scaled * T::from_f64(sgn);
                fx_b[pair_idx] += eff;
                tr_eff[k] = eff;
                tr_dopt[k] = (opt_slot, ddelta_dfwd * base_scaled * T::from_f64(sgn));
                tr_bucket[k] = (2, pair_idx, 0);
            }
            DynSaccrClassMeta::Credit { entity_idx, .. } => {
                let sd = saccr_sd(0.0, rem_mat);
                let eff = delta * base_scaled * T::from_f64(sd);
                cr_b[entity_idx] += eff;
                tr_eff[k] = eff;
                tr_dopt[k] = (opt_slot, ddelta_dfwd * base_scaled * T::from_f64(sd));
                tr_bucket[k] = (3, entity_idx, 0);
            }
        }
    }

    // 3. Asset-class aggregation and exact derivatives wrt bucket effective notionals.
    let mut add_ir = T::zero();
    let mut d_ir_b = vec![[T::zero(); 3]; layout.n_ccy];
    for c in 0..layout.n_ccy {
        let b = ir_b[c];
        let q = b[0] * b[0]
            + b[1] * b[1]
            + b[2] * b[2]
            + T::from_f64(1.4) * b[0] * b[1]
            + T::from_f64(1.4) * b[1] * b[2]
            + T::from_f64(0.6) * b[0] * b[2];
        let (sq, dsq_dq) = ssqrt_nonneg_mode(q, mode);
        add_ir += sq * T::from_f64(0.005);
        if dsq_dq.val() != 0.0 || dsq_dq.has_nonzero_derivative_lanes() {
            let sc = T::from_f64(0.005) * dsq_dq;
            d_ir_b[c][0] =
                sc * (T::from_f64(2.0) * b[0] + T::from_f64(1.4) * b[1] + T::from_f64(0.6) * b[2]);
            d_ir_b[c][1] =
                sc * (T::from_f64(2.0) * b[1] + T::from_f64(1.4) * b[0] + T::from_f64(1.4) * b[2]);
            d_ir_b[c][2] =
                sc * (T::from_f64(2.0) * b[2] + T::from_f64(1.4) * b[1] + T::from_f64(0.6) * b[0]);
        }
    }

    let mut add_fx = T::zero();
    let mut d_fx_b = vec![T::zero(); layout.fx_pairs.len()];
    for (j, &x) in fx_b.iter().enumerate() {
        let (ax, dax) = sabs_mode(x, mode);
        add_fx += ax * T::from_f64(0.04);
        d_fx_b[j] = dax * T::from_f64(0.04);
    }

    let mut cr_sys = T::zero();
    let mut cr_idio = T::zero();
    for (e, &(_, sf, rho)) in layout.credit_entities.iter().enumerate() {
        let a = cr_b[e] * T::from_f64(sf);
        cr_sys += a * T::from_f64(rho);
        cr_idio += a * a * T::from_f64(1.0 - rho * rho);
    }
    let cr_q = cr_sys * cr_sys + cr_idio;
    let (add_cr, dcr_dq) = ssqrt_nonneg_mode(cr_q, mode);
    let mut d_cr_b = vec![T::zero(); layout.credit_entities.len()];
    if dcr_dq.val() != 0.0 || dcr_dq.has_nonzero_derivative_lanes() {
        for (e, &(_, sf, rho)) in layout.credit_entities.iter().enumerate() {
            let a = cr_b[e] * T::from_f64(sf);
            let dq_da = T::from_f64(2.0 * rho) * cr_sys + T::from_f64(2.0 * (1.0 - rho * rho)) * a;
            d_cr_b[e] = dcr_dq * dq_da * T::from_f64(sf);
        }
    }

    let agg = add_ir + add_fx + add_cr;

    // 4. CRE52.23 exponential PFE multiplier.
    let (multiplier, d_pfe_d_exp, d_pfe_d_agg) = if agg.val() <= 1e-18 {
        let m_v = if exp_net.val() < 0.0 {
            T::from_f64(0.05)
        } else {
            T::one()
        };
        (m_v, T::zero(), T::zero())
    } else {
        let arg = exp_net / (agg * T::from_f64(1.9));
        if arg.val() > 20.0 {
            (T::one(), T::zero(), T::one())
        } else {
            let em = arg.exp();
            let raw_m = T::from_f64(0.05) + T::from_f64(0.95) * em;
            let (m_clamped, dm_draw) = smin_unit_mode(raw_m, mode);
            let dm_darg = dm_draw * T::from_f64(0.95) * em;
            let dpe = dm_darg * T::from_f64(1.0 / 1.9);
            let dpa = m_clamped - dpe * (exp_net / agg);
            (m_clamped, dpe, dpa)
        }
    };
    let pfe = multiplier * agg;
    let alpha = T::from_f64(spec.saccr_alpha);
    let ead = alpha * (rc + pfe);

    // 5. Basel LEV30 Leverage Ratio Exposure Measure.
    let (em_lr, d_em_d_exp, d_em_d_addon) = match spec.leverage_exposure_mode {
        DynamicLeverageExposureMode::Lev30SaCcr {
            alpha: lr_a,
            recognize_cash_vm,
        } => {
            let lr_base = if recognize_cash_vm { exp_net } else { v_net };
            let (rc_lr, drc_lr, _) = spos_mode(lr_base, mode);
            let a_t = T::from_f64(lr_a);
            (a_t * (rc_lr + agg), a_t * drc_lr, a_t)
        }
        DynamicLeverageExposureMode::DirectRcPlusPfe => {
            (rc + pfe, d_rc_d_exp + d_pfe_d_exp, d_pfe_d_agg)
        }
    };

    // 6. Per-trade Euler add-on attribution & sensitivities wrt FX states and option fwds.
    let mut trade_addon_euler = if need_euler {
        vec![T::zero(); n_tr]
    } else {
        Vec::new()
    };
    let mut d_addon_d_opt_fwd = Vec::new();
    let mut d_addon_d_fx_state = vec![T::zero(); layout.n_ccy.saturating_sub(1)];

    for (k, tm) in layout.trades.iter().enumerate() {
        let (cls, g1, g2) = tr_bucket[k];
        if cls == 0 {
            continue;
        }
        let d_agg_d_eff = match cls {
            1 => d_ir_b[g1][g2],
            2 => d_fx_b[g1],
            3 => d_cr_b[g1],
            _ => T::zero(),
        };
        if need_euler {
            trade_addon_euler[k] = d_agg_d_eff * tr_eff[k];
        }
        if tm.fx_ccy_idx > 0 {
            // Since fx_spot = exp(x_fx), d(eff)/d(x_fx) = eff!
            d_addon_d_fx_state[tm.fx_ccy_idx - 1] += d_agg_d_eff * tr_eff[k];
        }
        let (opt_slot, deff_dopt) = tr_dopt[k];
        if opt_slot != usize::MAX {
            d_addon_d_opt_fwd.push((opt_slot, d_agg_d_eff * deff_dopt));
        }
    }

    PathwiseSaCcrEval {
        report: SaCcrReport {
            rc,
            add_on_ir: add_ir,
            add_on_fx: add_fx,
            add_on_credit: add_cr,
            add_on_equity: T::zero(),
            add_on_commodity: T::zero(),
            add_on_aggregate: agg,
            multiplier,
            pfe,
            ead,
        },
        em_lr,
        d_ead_d_exp: alpha * (d_rc_d_exp + d_pfe_d_exp),
        d_ead_d_addon: alpha * d_pfe_d_agg,
        d_em_d_exp,
        d_em_d_addon,
        d_rc_d_floor,
        trade_addon_euler,
        d_addon_d_opt_fwd,
        d_addon_d_fx_state,
    }
}

/// Builds a matching [`SaCcrNettingSet<T>`] at $t = 0$ for direct cross-checking against
/// [`crate::saccr::try_compute_sa_ccr_ead`].
pub fn build_t0_sa_ccr_netting_set<T: Real>(
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    options: &DynamicCapitalKvaOptions<T>,
    trades: &[CgXvaTradeSpec],
    mpor_years: f64,
) -> DynResult<SaCcrNettingSet<T>> {
    TapeScope::rollback_on_err(|| {
        validate_cg_inputs_ext(
            &CgXvaConfig::default().with_mpor_years(mpor_years),
            market,
            extensions,
            trades,
            &[0.0],
        )?;
        options.validate(market, extensions, trades.len())?;
        let (curves, inf_curves, cam) = build_curves_and_cam_ext(market, extensions)?;
        let precomp = TradeEvalPrecomp::build(&cam, &inf_curves, extensions, trades, &[0.0])?;
        let x0 = cam.initial_state();
        let fx_spots: Vec<T> = (1..market.zero_curves.len())
            .map(|c| market.fx_spots[c - 1])
            .collect();
        let dom_ccy = &market.zero_curves[0].ccy;
        let mut sc_trades = Vec::with_capacity(
            trades.len() + options.inf_jy.as_ref().map_or(0, |j| j.trades.len()),
        );
        let mut v_t0 = T::zero();
        for (ti, tr) in trades.iter().enumerate() {
            let mtm = eval_trade_at_ext(
                &cam,
                &curves,
                tr,
                &precomp.entries[ti],
                0,
                0.0,
                &x0,
                |k, _| Some(x0[k]),
            );
            v_t0 += mtm;
            let fx = |c: usize| if c == 0 { T::one() } else { fx_spots[c - 1] };
            match tr {
                CgXvaTradeSpec::VanillaSwap(s) => {
                    let end = s.payment_times.last().copied().unwrap_or(0.0);
                    sc_trades.push(SaCcrTrade {
                        mtm,
                        notional: T::from_f64(s.notional.abs()) * fx(s.ccy_idx),
                        maturity: end,
                        asset_class: SaCcrAssetClass::InterestRate {
                            ccy: market.zero_curves[s.ccy_idx].ccy.clone(),
                            start_time: s.start_time,
                            end_time: end,
                        },
                        is_long_primary: s.is_payer,
                        option_spec: None,
                    });
                }
                CgXvaTradeSpec::FxForward(f) => {
                    let pair = format!("{dom_ccy}/{}", market.zero_curves[f.foreign_ccy_idx].ccy);
                    sc_trades.push(SaCcrTrade {
                        mtm,
                        notional: T::from_f64(f.foreign_notional.abs()) * fx(f.foreign_ccy_idx),
                        maturity: f.maturity,
                        asset_class: SaCcrAssetClass::Fx { pair },
                        is_long_primary: f.receive_foreign,
                        option_spec: None,
                    });
                }
                CgXvaTradeSpec::ConstNotionalXccy(x) => {
                    let end = x.payment_times.last().copied().unwrap_or(0.0);
                    let pair = format!("{dom_ccy}/{}", market.zero_curves[x.foreign_ccy_idx].ccy);
                    sc_trades.push(SaCcrTrade {
                        mtm,
                        notional: T::from_f64(x.foreign_notional.abs()) * fx(x.foreign_ccy_idx),
                        maturity: end,
                        asset_class: SaCcrAssetClass::Fx { pair },
                        is_long_primary: x.receive_foreign_leg,
                        option_spec: None,
                    });
                }
                CgXvaTradeSpec::MtmResetXccy(x) => {
                    let end = x.payment_times.last().copied().unwrap_or(0.0);
                    let pair = format!("{dom_ccy}/{}", market.zero_curves[x.foreign_ccy_idx].ccy);
                    sc_trades.push(SaCcrTrade {
                        mtm,
                        notional: T::from_f64(x.foreign_notional.abs()) * fx(x.foreign_ccy_idx),
                        maturity: end,
                        asset_class: SaCcrAssetClass::Fx { pair },
                        is_long_primary: x.receive_foreign_leg,
                        option_spec: None,
                    });
                }
                CgXvaTradeSpec::FxOption(o) => {
                    let pair = format!("{dom_ccy}/{}", market.zero_curves[o.foreign_ccy_idx].ccy);
                    let p0 = curves[0].discount_factor(o.expiry);
                    let pf = curves[o.foreign_ccy_idx].discount_factor(o.expiry);
                    let fwd = fx(o.foreign_ccy_idx) * pf / p0;
                    sc_trades.push(SaCcrTrade {
                        mtm,
                        notional: T::from_f64(o.foreign_notional.abs()) * fx(o.foreign_ccy_idx),
                        maturity: o.expiry,
                        asset_class: SaCcrAssetClass::Fx { pair },
                        is_long_primary: o.is_call == o.is_long,
                        option_spec: Some(SaCcrOptionSpec {
                            underlying_price: fwd,
                            strike: T::from_f64(o.strike),
                            expiry: o.expiry,
                            supervisory_vol: 0.15,
                            shift: 0.0,
                            is_call: o.is_call,
                            is_bought: o.is_long,
                        }),
                    });
                }
                CgXvaTradeSpec::BermudanSwaption(b) => {
                    let end = b.payment_times.last().copied().unwrap_or(0.0);
                    let start = b
                        .swap_start_times
                        .as_ref()
                        .and_then(|v| v.first().copied())
                        .unwrap_or_else(|| b.exercise_times[0]);
                    let p_start = curves[b.ccy_idx].discount_factor(start);
                    let p_end = curves[b.ccy_idx].discount_factor(end);
                    let mut ann = T::zero();
                    for (&tp, &tau) in b.payment_times.iter().zip(&b.accruals) {
                        if tp > start + time_tol(tp) {
                            ann += curves[b.ccy_idx].discount_factor(tp) * T::from_f64(tau);
                        }
                    }
                    let par_rate = if ann.val() > 1e-12 {
                        (p_start - p_end) / ann
                    } else {
                        T::from_f64(b.fixed_rate)
                    };
                    sc_trades.push(SaCcrTrade {
                        mtm,
                        notional: T::from_f64(b.notional.abs()) * fx(b.ccy_idx),
                        maturity: end,
                        asset_class: SaCcrAssetClass::InterestRate {
                            ccy: market.zero_curves[b.ccy_idx].ccy.clone(),
                            start_time: start,
                            end_time: end,
                        },
                        is_long_primary: b.is_payer,
                        option_spec: Some(SaCcrOptionSpec {
                            underlying_price: par_rate,
                            strike: T::from_f64(b.fixed_rate),
                            expiry: b.exercise_times[0],
                            supervisory_vol: 0.50,
                            shift: options.capital.saccr_ir_option_shift,
                            is_call: b.is_payer,
                            is_bought: true,
                        }),
                    });
                }
                CgXvaTradeSpec::Zciis(z) => {
                    let inf_ccy = extensions
                        .inflation_factors
                        .get(z.inf_idx)
                        .map_or(0, |f| f.ccy_idx);
                    sc_trades.push(SaCcrTrade {
                        mtm,
                        notional: T::from_f64(z.notional.abs()) * fx(inf_ccy),
                        maturity: z.maturity,
                        asset_class: SaCcrAssetClass::InterestRate {
                            ccy: market.zero_curves[inf_ccy].ccy.clone(),
                            start_time: 0.0,
                            end_time: z.maturity,
                        },
                        is_long_primary: z.receive_inflation,
                        option_spec: None,
                    });
                }
                CgXvaTradeSpec::Cds(c) => {
                    let end = c.payment_times.last().copied().unwrap_or(0.0);
                    sc_trades.push(SaCcrTrade {
                        mtm,
                        notional: T::from_f64(c.notional.abs()) * fx(c.ccy_idx),
                        maturity: end,
                        asset_class: SaCcrAssetClass::Credit {
                            entity: format!("CR_{}", c.cr_idx),
                            is_index: false,
                            supervisory_factor: options.capital.saccr_credit_sf,
                        },
                        is_long_primary: c.buy_protection,
                        option_spec: None,
                    });
                }
            }
        }
        if let Some(jy) = &options.inf_jy {
            let (real_curve, jy_comp) = build_inf_jy_component(jy, &cam.ir[0], &curves[0])?;
            for tr in &jy.trades {
                let mtm = jy_comp.zciis_npv(
                    &curves[0],
                    &real_curve,
                    0.0,
                    tr.maturity,
                    tr.fixed_rate,
                    tr.notional,
                    tr.receive_inflation,
                    [T::zero(); 3],
                )?;
                v_t0 += mtm;
                sc_trades.push(SaCcrTrade {
                    mtm,
                    notional: tr.notional.abs(),
                    maturity: tr.maturity,
                    asset_class: SaCcrAssetClass::InterestRate {
                        ccy: dom_ccy.clone(),
                        start_time: 0.0,
                        end_time: tr.maturity,
                    },
                    is_long_primary: tr.receive_inflation,
                    option_spec: None,
                });
            }
        }
        let is_margined = options.csa.is_some() || market.csa_threshold.is_some();
        let (collateral, threshold, mta) = if let Some(csa) = &options.csa {
            let c0 = eval_csa_target(v_t0, csa);
            (c0, csa.threshold_call, csa.mta_call)
        } else if let Some(h) = market.csa_threshold {
            let c0 = v_t0 - clamp_threshold(v_t0, h);
            (c0, h, T::zero())
        } else {
            (T::zero(), T::zero(), T::zero())
        };
        Ok(SaCcrNettingSet {
            trades: sc_trades,
            collateral,
            is_margined,
            threshold,
            mta,
            nica: options.capital.saccr_nica,
            mpor_years: mpor_years.max(10.0 / 250.0),
        })
    })
}

#[inline]
pub(crate) fn clamp_threshold<T: Real>(v: T, h: T) -> T {
    if v.val() > h.val() {
        h
    } else if v.val() < -h.val() {
        -h
    } else {
        v
    }
}

// ===========================================================================
// 5. MAR50 SA-CVA Layout, Mapping, Evaluation, VJP & BA-CVA
// ===========================================================================

#[derive(Clone, Debug)]
pub(crate) struct DynSaCvaLayout {
    pub(crate) prepared: PreparedSaCvaV16,
    /// Factor indices for each currency's IR yield tenors (`len == 5` for liquid, `1` for non-liquid).
    pub(crate) ir_factor_indices: Vec<Vec<usize>>,
    /// Optional inflation parallel factor index per currency.
    pub(crate) inf_factor_indices: Vec<Option<usize>>,
    /// FX delta factor index per foreign currency `f = 0..C-1`.
    pub(crate) fx_factor_indices: Vec<Option<usize>>,
    /// Counterparty credit spread delta factor indices for `[M6, Y1, Y3, Y5, Y10]`.
    pub(crate) cr_factor_indices: [usize; 5],
}

pub(crate) fn build_sa_cva_layout<T: Real, M: Real>(
    market: &CgXvaMarketInputs<M>,
    extensions: &CgXvaMarketExtensions<M>,
    options: &DynamicCapitalKvaOptions<T>,
) -> DynResult<DynSaCvaLayout> {
    let reporting = market.zero_curves[0].ccy.trim().to_ascii_uppercase();
    let mut factors = Vec::new();
    let mut ir_factor_indices = Vec::with_capacity(market.zero_curves.len());
    let mut inf_factor_indices = vec![None; market.zero_curves.len()];
    let mut fx_factor_indices = Vec::with_capacity(market.zero_curves.len().saturating_sub(1));

    let has_inf_in_ccy = |c: usize| -> bool {
        extensions.inflation_factors.iter().any(|f| f.ccy_idx == c)
            || (c == 0 && options.inf_jy.is_some())
    };

    for (c, crv) in market.zero_curves.iter().enumerate() {
        let ccy = crv.ccy.trim().to_ascii_uppercase();
        let liquid = ccy == reporting || SA_CVA_LIQUID_CCYS.contains(&ccy.as_str());
        let mut idxs = Vec::new();
        if liquid {
            for (tenor, _) in MAR50_IR_TENORS {
                let idx = factors.len();
                factors.push(SaCvaFactorV16 {
                    factor_id: format!("IR_{ccy}_{tenor:?}"),
                    risk_class: SaCvaRiskClassV16::InterestRate,
                    risk_type: SaCvaRiskTypeV16::Delta,
                    unit: SaCvaUnitV16::CashPerAbsoluteMove,
                    component: SaCvaComponentV16::Yield,
                    currency: Some(ccy.clone()),
                    bucket: 0,
                    sector: None,
                    quality: None,
                    tenor,
                    name_id: None,
                    legal_group_id: None,
                    index_series: None,
                    qualified_index: false,
                });
                idxs.push(idx);
            }
        } else {
            let idx = factors.len();
            factors.push(SaCvaFactorV16 {
                factor_id: format!("IR_{ccy}_Parallel"),
                risk_class: SaCvaRiskClassV16::InterestRate,
                risk_type: SaCvaRiskTypeV16::Delta,
                unit: SaCvaUnitV16::CashPerAbsoluteMove,
                component: SaCvaComponentV16::Yield,
                currency: Some(ccy.clone()),
                bucket: 0,
                sector: None,
                quality: None,
                tenor: SaCvaTenorV16::Parallel,
                name_id: None,
                legal_group_id: None,
                index_series: None,
                qualified_index: false,
            });
            idxs.push(idx);
        }
        ir_factor_indices.push(idxs);
        if has_inf_in_ccy(c) {
            let idx = factors.len();
            factors.push(SaCvaFactorV16 {
                factor_id: format!("INF_{ccy}_Parallel"),
                risk_class: SaCvaRiskClassV16::InterestRate,
                risk_type: SaCvaRiskTypeV16::Delta,
                unit: SaCvaUnitV16::CashPerAbsoluteMove,
                component: SaCvaComponentV16::Inflation,
                currency: Some(ccy.clone()),
                bucket: 0,
                sector: None,
                quality: None,
                tenor: SaCvaTenorV16::Parallel,
                name_id: None,
                legal_group_id: None,
                index_series: None,
                qualified_index: false,
            });
            inf_factor_indices[c] = Some(idx);
        }
    }

    for crv in market.zero_curves.iter().skip(1) {
        let ccy = crv.ccy.trim().to_ascii_uppercase();
        if ccy == reporting {
            fx_factor_indices.push(None);
            continue;
        }
        let idx = factors.len();
        factors.push(SaCvaFactorV16 {
            factor_id: format!("FX_{ccy}"),
            risk_class: SaCvaRiskClassV16::ForeignExchange,
            risk_type: SaCvaRiskTypeV16::Delta,
            unit: SaCvaUnitV16::CashPerRelativeMove,
            component: SaCvaComponentV16::Spot,
            currency: Some(ccy),
            bucket: 0,
            sector: None,
            quality: None,
            tenor: SaCvaTenorV16::None,
            name_id: None,
            legal_group_id: None,
            index_series: None,
            qualified_index: false,
        });
        fx_factor_indices.push(Some(idx));
    }

    let sector = options.capital.cva_sa_sector;
    let cr_bucket = u16::from(if sector <= 2 { 1 } else { sector - 1 });
    let mut cr_factor_indices = [0usize; 5];
    for (b, (tenor, _)) in MAR50_CR_TENORS.iter().enumerate() {
        let idx = factors.len();
        factors.push(SaCvaFactorV16 {
            factor_id: format!("CR_CPTY_{tenor:?}"),
            risk_class: SaCvaRiskClassV16::CounterpartyCredit,
            risk_type: SaCvaRiskTypeV16::Delta,
            unit: SaCvaUnitV16::CashPerAbsoluteMove,
            component: SaCvaComponentV16::Spread,
            currency: None,
            bucket: cr_bucket,
            sector: Some(sector),
            quality: Some(options.capital.cva_sa_quality),
            tenor: *tenor,
            name_id: Some("COUNTERPARTY".to_string()),
            legal_group_id: None,
            index_series: None,
            qualified_index: false,
        });
        cr_factor_indices[b] = idx;
    }

    let hedges = vec![
        SaCvaHedgeV16 {
            trade_id: "CVA_HEDGE_CPTY_CDS".into(),
            kind: SaCvaHedgeKindV16::SingleNameCds,
            recognition: SaCvaHedgeRecognitionV16::EligibleExternalWhole,
            credit_designation: Some(SaCvaRiskClassV16::CounterpartyCredit),
        },
        SaCvaHedgeV16 {
            trade_id: "CVA_HEDGE_MARKET_RISK".into(),
            kind: SaCvaHedgeKindV16::MarketRisk,
            recognition: SaCvaHedgeRecognitionV16::EligibleExternalWhole,
            credit_designation: None,
        },
    ];
    let spec = SaCvaSpecV16 {
        reporting_currency: reporting,
        m_cva: options.capital.sa_cva_m_cva,
        factors,
        hedges,
    };
    let prepared = prepare_sa_cva_v16(&spec)?;
    Ok(DynSaCvaLayout {
        prepared,
        ir_factor_indices,
        inf_factor_indices,
        fx_factor_indices,
        cr_factor_indices,
    })
}

/// Evaluates MAR50 `SA-CVA` capital and exact partial derivatives wrt `cva_sensis` and
/// aggregate `hedge_sensis` (`len == n_factors`). When `mode == SmoothClampMode::Exact`,
/// matches [`try_evaluate_sa_cva_v16`] to `< 1e-14`.
pub(crate) fn eval_mar50_sa_cva_with_grad<T: Real>(
    prepared: &PreparedSaCvaV16,
    cva_sensis: &[T],
    agg_hedge_sensis: &[T],
    mode: SmoothClampMode,
    need_grad: bool,
) -> DynResult<(T, Vec<T>, Vec<T>)> {
    let n = prepared.spec().factors.len();
    let rws = prepared.risk_weights();
    if matches!(mode, SmoothClampMode::Exact) && !need_grad {
        let mut ws = SaCvaWorkspaceV16::new(prepared);
        let mut hedge_mat = vec![T::zero(); 2 * n];
        for (k, f) in prepared.spec().factors.iter().enumerate() {
            if f.risk_class == SaCvaRiskClassV16::CounterpartyCredit {
                hedge_mat[k] = agg_hedge_sensis[k];
            } else {
                hedge_mat[n + k] = agg_hedge_sensis[k];
            }
        }
        let totals = try_evaluate_sa_cva_v16(
            prepared,
            SaCvaInputV16 {
                cva: cva_sensis,
                hedges: &hedge_mat,
            },
            &mut ws,
        )?;
        return Ok((totals.total, Vec::new(), Vec::new()));
    }

    let mut ws_cva = vec![T::zero(); n];
    let mut ws_h = vec![T::zero(); n];
    let mut ws_net = vec![T::zero(); n];
    for k in 0..n {
        let rw = T::from_f64(rws[k]);
        ws_cva[k] = cva_sensis[k] * rw;
        ws_h[k] = agg_hedge_sensis[k] * rw;
        ws_net[k] = ws_cva[k] - ws_h[k];
    }

    let n_b = prepared.buckets().len();
    let mut b_cap = vec![T::zero(); n_b];
    let mut b_dk_dq = vec![T::zero(); n_b];
    let mut b_sum = vec![T::zero(); n_b];
    let mut b_csum = vec![T::zero(); n_b];
    let mut b_dcs_ds = vec![T::zero(); n_b];
    let mut b_dcs_dk = vec![T::zero(); n_b];

    for (bi, b) in prepared.buckets().iter().enumerate() {
        let m = b.factor_indices.len();
        let mut sum = T::zero();
        let mut q = T::zero();
        for i in 0..m {
            let ki = b.factor_indices[i];
            sum += ws_net[ki];
            q += T::from_f64(SA_CVA_HEDGE_DISALLOWANCE_R_V16) * ws_h[ki] * ws_h[ki];
            for j in 0..m {
                let kj = b.factor_indices[j];
                q += T::from_f64(b.rho[i * m + j]) * ws_net[ki] * ws_net[kj];
            }
        }
        let (kb, dkb_dq) = ssqrt_nonneg_mode(q, mode);
        // Capped sum: S_b = max(min(sum, kb), -kb).
        let (cs, dcs_s, dcs_k) = match mode {
            SmoothClampMode::Exact | SmoothClampMode::HomogeneousSmoothC2 { .. } => {
                if sum.val() > kb.val() {
                    (kb, T::zero(), T::one())
                } else if sum.val() < -kb.val() {
                    (-kb, T::zero(), -T::one())
                } else {
                    (sum, T::one(), T::zero())
                }
            }
            SmoothClampMode::SmoothC2 { eps } => {
                let (p_hi, g_hi, _) = spos_c2_val_deriv(sum - kb, eps);
                let (p_lo, g_lo, _) = spos_c2_val_deriv(-sum - kb, eps);
                let cs_v = sum - p_hi + p_lo;
                let d_s = T::one() - g_hi - g_lo;
                let d_k = g_hi - g_lo;
                (cs_v, d_s, d_k)
            }
        };
        b_cap[bi] = kb;
        b_dk_dq[bi] = dkb_dq;
        b_sum[bi] = sum;
        b_csum[bi] = cs;
        b_dcs_ds[bi] = dcs_s;
        b_dcs_dk[bi] = dcs_k;
    }

    let m_cva = T::from_f64(prepared.spec().m_cva);
    let mut total = T::zero();
    let mut bar_kb = vec![T::zero(); n_b];
    let mut bar_cs = vec![T::zero(); n_b];

    for c in prepared.classes() {
        let m = c.bucket_indices.len();
        if m == 0 {
            continue;
        }
        let mut q = T::zero();
        for i in 0..m {
            let bi = c.bucket_indices[i];
            q += b_cap[bi] * b_cap[bi];
            for j in 0..m {
                if i != j {
                    let bj = c.bucket_indices[j];
                    q += T::from_f64(c.gamma[i * m + j]) * b_csum[bi] * b_csum[bj];
                }
            }
        }
        let (kc, dkc_dq) = ssqrt_nonneg_mode(q, mode);
        total += kc * m_cva;
        if need_grad && (dkc_dq.val() != 0.0 || dkc_dq.has_nonzero_derivative_lanes()) {
            let w_q = m_cva * dkc_dq;
            for i in 0..m {
                let bi = c.bucket_indices[i];
                bar_kb[bi] += w_q * T::from_f64(2.0) * b_cap[bi];
                let mut cross = T::zero();
                for j in 0..m {
                    if i != j {
                        let bj = c.bucket_indices[j];
                        cross += T::from_f64(c.gamma[i * m + j] + c.gamma[j * m + i]) * b_csum[bj];
                    }
                }
                bar_cs[bi] += w_q * cross;
            }
        }
    }

    if !need_grad {
        return Ok((total, Vec::new(), Vec::new()));
    }

    let mut d_cva = vec![T::zero(); n];
    let mut d_hedge = vec![T::zero(); n];
    for (bi, b) in prepared.buckets().iter().enumerate() {
        let bk = bar_kb[bi] + bar_cs[bi] * b_dcs_dk[bi];
        let bs = bar_cs[bi] * b_dcs_ds[bi];
        let bq = bk * b_dk_dq[bi];
        let m = b.factor_indices.len();
        for i in 0..m {
            let ki = b.factor_indices[i];
            let mut dq_dnet_i = T::zero();
            for j in 0..m {
                let kj = b.factor_indices[j];
                dq_dnet_i += T::from_f64(b.rho[i * m + j] + b.rho[j * m + i]) * ws_net[kj];
            }
            let d_net_i = bs + bq * dq_dnet_i;
            let d_h_direct = bq * T::from_f64(2.0 * SA_CVA_HEDGE_DISALLOWANCE_R_V16) * ws_h[ki];
            let rw = T::from_f64(rws[ki]);
            d_cva[ki] += d_net_i * rw;
            d_hedge[ki] += (d_h_direct - d_net_i) * rw;
        }
    }
    Ok((total, d_cva, d_hedge))
}

/// Accumulates total marginal sensitivity `dK_SA_CVA / ds_cva` including proportional CVA hedges.
pub(crate) fn accumulate_total_cva_factor_grad<T: Real>(
    sa_cva: &DynSaCvaLayout,
    spec: &DynamicCapitalKvaSpec<T>,
    d_cva_s: &[T],
    d_hedge_s: &[T],
) -> Vec<T> {
    let mut tot_dcva = d_cva_s.to_vec();
    for h in &spec.cva_hedges {
        match h {
            DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio { ratio, .. } => {
                for &fi in &sa_cva.cr_factor_indices {
                    tot_dcva[fi] += *ratio * d_hedge_s[fi];
                }
            }
            DynamicCvaHedgeSpec::InterestRateDeltaRatio { ccy_idx, ratio } => {
                for &fi in &sa_cva.ir_factor_indices[*ccy_idx] {
                    tot_dcva[fi] += *ratio * d_hedge_s[fi];
                }
            }
            DynamicCvaHedgeSpec::FxDeltaRatio {
                foreign_ccy_idx,
                ratio,
            } => {
                if let Some(fi) = sa_cva.fx_factor_indices[*foreign_ccy_idx - 1] {
                    tot_dcva[fi] += *ratio * d_hedge_s[fi];
                }
            }
            DynamicCvaHedgeSpec::SingleNameCdsFixed { .. } => {}
        }
    }
    tot_dcva
}

/// Computes remaining effective maturity $M_{\mathrm{eff}}(t_m)$ floored at `1.0` year for
/// BA-CVA and IRB-CCR.
pub(crate) fn effective_portfolio_maturity<T: Real>(layout: &DynSaccrLayout<T>, t_m: f64) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for tm in &layout.trades {
        let rem = tm.maturity - t_m;
        if rem > time_tol(tm.maturity) {
            let n = tm.base_notional.val();
            num += n * rem;
            den += n;
        }
    }
    if den > 0.0 { (num / den).max(1.0) } else { 1.0 }
}

/// Evaluates single-counterparty MAR50 `BA-CVA` capital alongside exact EAD derivative.
pub(crate) fn eval_pathwise_ba_cva<T: Real>(
    spec: &DynamicCapitalKvaSpec<T>,
    ead: T,
    m_eff: f64,
    t_m: f64,
    mode: SmoothClampMode,
) -> (T, T, T) {
    let df_c = phi1_decay_v16(0.05 * m_eff);
    let scva_per_ead = spec.cva_ba_risk_weight * T::from_f64(m_eff * df_c / 1.4);
    let scva = scva_per_ead * ead;
    let k_reduced = scva;

    let mut snh = T::zero();
    let mut hma = T::zero();
    let mut ratio_h_total = T::zero();
    let mut ratio_hma_coeff = T::zero();
    for h in &spec.cva_hedges {
        match h {
            DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
                ratio,
                ba_cva_hedge_correlation,
            } => {
                let r_hc = ba_cva_hedge_correlation.clamp(0.0, 1.0);
                ratio_h_total += *ratio * T::from_f64(r_hc);
                ratio_hma_coeff += *ratio * *ratio * T::from_f64(1.0 - r_hc * r_hc);
            }
            DynamicCvaHedgeSpec::SingleNameCdsFixed {
                notional,
                maturity,
                reference_rw,
                ba_cva_hedge_correlation,
                ..
            } => {
                let rem = maturity - t_m;
                if rem > time_tol(*maturity) {
                    let df_h = phi1_decay_v16(0.05 * rem);
                    let h_term = *reference_rw * *notional * T::from_f64(rem * df_h);
                    let r_hc = ba_cva_hedge_correlation.clamp(0.0, 1.0);
                    snh += h_term * T::from_f64(r_hc);
                    hma += h_term * h_term * T::from_f64(1.0 - r_hc * r_hc);
                }
            }
            _ => {}
        }
    }
    let snh_tot = snh + scva * ratio_h_total;
    let hma_tot = hma + scva * scva * ratio_hma_coeff;
    let net_c = scva - snh_tot;
    let q_hedged = net_c * net_c + hma_tot;
    let (k_hedged, dkh_dq) = ssqrt_nonneg_mode(q_hedged, mode);
    let k_full = k_reduced * T::from_f64(0.25) + k_hedged * T::from_f64(0.75);
    let k_ba = k_full * T::from_f64(0.65);

    let dnet_dscva = T::one() - ratio_h_total;
    let dq_dscva = T::from_f64(2.0) * (net_c * dnet_dscva + scva * ratio_hma_coeff);
    let dk_dscva = T::from_f64(0.65) * (T::from_f64(0.25) + T::from_f64(0.75) * dkh_dq * dq_dscva);
    let dk_dead = dk_dscva * scva_per_ead;
    let dk_drw = dk_dscva * ead * T::from_f64(m_eff * df_c / 1.4);
    (k_ba, dk_dead, dk_drw)
}

/// Builds a matching [`BaCvaPortfolioSpecWithHedgeRw<T>`] at $t = 0$ for direct cross-checking
/// against [`crate::saccr::try_compute_ba_cva_capital_with_hedge_rw`].
pub fn build_t0_ba_cva_spec<T: Real>(
    spec: &DynamicCapitalKvaSpec<T>,
    ead_t0: T,
    m_eff_t0: f64,
    risk_free_rate: T,
) -> BaCvaPortfolioSpecWithHedgeRw<T> {
    let mut hedges = Vec::new();
    let df_c = phi1_decay_v16(0.05 * m_eff_t0);
    for h in &spec.cva_hedges {
        match h {
            DynamicCvaHedgeSpec::SingleNameCdsFixed {
                notional,
                maturity,
                reference_rw,
                ba_cva_hedge_correlation,
                ..
            } => {
                hedges.push(BaCvaSingleNameHedgeWithRw {
                    notional: *notional,
                    maturity: T::from_f64(*maturity),
                    hedge_correlation: *ba_cva_hedge_correlation,
                    reference_risk_weight: *reference_rw,
                    eligible: true,
                });
            }
            DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
                ratio,
                ba_cva_hedge_correlation,
            } => {
                // Equivalent single-name CDS notional producing the exact same H_term = ratio * SCVA.
                let eq_notional = if df_c > 0.0 && m_eff_t0 > 0.0 {
                    *ratio * (ead_t0 / T::from_f64(1.4))
                } else {
                    T::zero()
                };
                hedges.push(BaCvaSingleNameHedgeWithRw {
                    notional: eq_notional,
                    maturity: T::from_f64(m_eff_t0),
                    hedge_correlation: *ba_cva_hedge_correlation,
                    reference_risk_weight: spec.cva_ba_risk_weight,
                    eligible: true,
                });
            }
            _ => {}
        }
    }
    BaCvaPortfolioSpecWithHedgeRw {
        counterparties: vec![BaCvaCounterpartySpecWithHedgeRw {
            risk_weight: spec.cva_ba_risk_weight,
            effective_maturity: T::from_f64(m_eff_t0),
            ead: ead_t0,
            single_name_hedges: hedges,
        }],
        index_hedges: Vec::new(),
        hurdle_rate: spec.hurdle_rate,
        risk_free_rate,
    }
}

/// Basel CRE31/32 Vasicek ASRF IRB risk weight (`12.5 * K_IRB(pd, lgd, m_eff)`).
pub(crate) fn irb_vasicek_risk_weight<T: Real>(pd: T, lgd: T, m_eff: f64) -> T {
    let pd_c = pd
        .max_val(T::from_f64(1e-10))
        .min_val(T::from_f64(1.0 - 1e-10));
    let zpd = inv_norm_cdf(pd_c);
    let w_rho =
        (T::one() - (-pd_c * T::from_f64(50.0)).exp()) / T::from_f64(1.0 - (-50.0_f64).exp());
    let rho = T::from_f64(0.12) * w_rho + T::from_f64(0.24) * (T::one() - w_rho);
    let b_root = T::from_f64(0.11852) - pd_c.ln() * T::from_f64(0.05478);
    let b = b_root * b_root;
    let q_cdf_minus_pd = ((zpd + rho.sqrt() * T::from_f64(3.090232306))
        / (T::one() - rho).max_val(T::from_f64(1e-8)).sqrt())
    .norm_cdf()
        - pd_c;
    let mm = T::from_f64(m_eff.clamp(1.0, 5.0));
    let denom = (T::one() - b * T::from_f64(1.5)).max_val(T::from_f64(1e-8));
    let k_irb =
        lgd * q_cdf_minus_pd * (T::one() + (mm - T::from_f64(2.5)) * b) / denom * T::from_f64(1.06);
    k_irb * T::from_f64(12.5)
}

/// Precomputed deterministic state-to-factor IR tenor weights & LGM1F rate Jacobians, plus
/// MAR50 counterparty credit-spread hat-basis cumulative integrals $\Omega_{m, k, b}$.
pub(crate) struct FactorMappingSchedule {
    /// `[eval_step][ccy][tenor_slot]` summing to `1.0` per currency (index `0` = `t=0`, `m+1` = `times[m]`).
    pub(crate) ir_tenor_weights: Vec<Vec<Vec<f64>>>,
    /// `[eval_step][ccy]`: LGM1F Jacobian $J_{z_c \leftarrow r_c}(t)$.
    pub(crate) ir_state_to_rate_jac: Vec<Vec<f64>>,
    /// `[eval_step][k][5]`: $\Omega_{m, k, b}$ for MAR50 credit spread tenors `[0.5, 1, 3, 5, 10]`.
    pub(crate) cr_omega: Vec<Vec<[f64; 5]>>,
    /// Effective portfolio maturity per eval step (`0` = `t=0`, `m+1` = `times[m]`).
    pub(crate) m_eff: Vec<f64>,
}

fn integrate_hat_weight(a: f64, b: f64, knots: &[f64; 5], idx: usize) -> f64 {
    if b <= a {
        return 0.0;
    }
    // Exact 1-point midpoint quadrature on [a, b] split at every knot in (a, b) (exact for piecewise linear).
    let mut pts = Vec::with_capacity(7);
    pts.push(a);
    for &k in knots {
        if k > a && k < b {
            pts.push(k);
        }
    }
    pts.push(b);
    let eval_hat = |tau: f64| -> f64 {
        if tau <= knots[0] {
            if idx == 0 { 1.0 } else { 0.0 }
        } else if tau >= knots[4] {
            if idx == 4 { 1.0 } else { 0.0 }
        } else {
            let mut seg = 0;
            while seg + 1 < 5 && tau > knots[seg + 1] {
                seg += 1;
            }
            let w = (tau - knots[seg]) / (knots[seg + 1] - knots[seg]);
            if idx == seg {
                1.0 - w
            } else if idx == seg + 1 {
                w
            } else {
                0.0
            }
        }
    };
    let mut total = 0.0;
    for w in pts.windows(2) {
        let mid = 0.5 * (w[0] + w[1]);
        total += (w[1] - w[0]) * eval_hat(mid);
    }
    total
}

pub(crate) fn build_factor_mapping_schedule<T: Real, M: Real>(
    cam: &CrossAssetModel<M>,
    layout: &DynSaccrLayout<T>,
    sa_cva: &DynSaCvaLayout,
    trades: &[CgXvaTradeSpec],
    times: &[f64],
) -> FactorMappingSchedule {
    let nt = times.len();
    let n_eval = nt + 1; // 0 = t0, m+1 = times[m]
    let n_ccy = cam.num_currencies();
    let cr_knots = [0.5, 1.0, 3.0, 5.0, 10.0];
    let ir_knots = [1.0, 2.0, 5.0, 10.0, 30.0];

    let mut ir_tenor_weights = Vec::with_capacity(n_eval);
    let mut ir_state_to_rate_jac = Vec::with_capacity(n_eval);
    let mut cr_omega = Vec::with_capacity(n_eval);
    let mut m_eff = Vec::with_capacity(n_eval);

    for e in 0..n_eval {
        let t_now = if e == 0 { 0.0 } else { times[e - 1] };
        m_eff.push(effective_portfolio_maturity(layout, t_now));

        // 1. IR tenor weights & LGM1F state-to-rate Jacobian per currency.
        let mut tw_e = Vec::with_capacity(n_ccy);
        let mut jac_e = Vec::with_capacity(n_ccy);
        for c in 0..n_ccy {
            let n_ten = sa_cva.ir_factor_indices[c].len();
            let mut w = vec![0.0; n_ten];
            let (mut tau_num, mut tau_den) = (0.0, 0.0);
            let mut add_cf = |tau: f64, weight: f64| {
                if tau <= 0.0 || weight <= 0.0 {
                    return;
                }
                tau_num += weight * tau;
                tau_den += weight;
                if n_ten == 1 || tau <= ir_knots[0] {
                    w[0] += weight;
                } else if tau >= ir_knots[4] {
                    w[4] += weight;
                } else {
                    let mut s = 0;
                    while s + 1 < 5 && tau > ir_knots[s + 1] {
                        s += 1;
                    }
                    let frac = (tau - ir_knots[s]) / (ir_knots[s + 1] - ir_knots[s]);
                    w[s] += weight * (1.0 - frac);
                    w[s + 1] += weight * frac;
                }
            };
            for tr in trades {
                match tr {
                    CgXvaTradeSpec::VanillaSwap(s) if s.ccy_idx == c => {
                        for (&tp, &acc) in s.payment_times.iter().zip(&s.accruals) {
                            if tp > t_now + time_tol(tp) {
                                add_cf(tp - t_now, s.notional.abs() * acc * (tp - t_now));
                            }
                        }
                    }
                    CgXvaTradeSpec::BermudanSwaption(b) if b.ccy_idx == c => {
                        for (&tp, &acc) in b.payment_times.iter().zip(&b.accruals) {
                            if tp > t_now + time_tol(tp) {
                                add_cf(tp - t_now, b.notional.abs() * acc * (tp - t_now));
                            }
                        }
                    }
                    CgXvaTradeSpec::FxForward(f) if c == 0 || f.foreign_ccy_idx == c => {
                        if f.maturity > t_now + time_tol(f.maturity) {
                            let n = if c == 0 {
                                f.domestic_notional.abs()
                            } else {
                                f.foreign_notional.abs()
                            };
                            add_cf(f.maturity - t_now, n * (f.maturity - t_now));
                        }
                    }
                    CgXvaTradeSpec::FxOption(o) if c == 0 || o.foreign_ccy_idx == c => {
                        if o.expiry > t_now + time_tol(o.expiry) {
                            add_cf(
                                o.expiry - t_now,
                                o.foreign_notional.abs() * (o.expiry - t_now),
                            );
                        }
                    }
                    CgXvaTradeSpec::ConstNotionalXccy(x) if c == 0 || x.foreign_ccy_idx == c => {
                        let n = if c == 0 {
                            x.domestic_notional.abs()
                        } else {
                            x.foreign_notional.abs()
                        };
                        for (&tp, &acc) in x.payment_times.iter().zip(&x.accruals) {
                            if tp > t_now + time_tol(tp) {
                                add_cf(tp - t_now, n * acc * (tp - t_now));
                            }
                        }
                    }
                    CgXvaTradeSpec::MtmResetXccy(x) if c == 0 || x.foreign_ccy_idx == c => {
                        for (&tp, &acc) in x.payment_times.iter().zip(&x.accruals) {
                            if tp > t_now + time_tol(tp) {
                                add_cf(tp - t_now, x.foreign_notional.abs() * acc * (tp - t_now));
                            }
                        }
                    }
                    CgXvaTradeSpec::Zciis(z)
                        if cam.inf.get(z.inf_idx).map_or(0, |ic| ic.currency_idx()) == c =>
                    {
                        if z.maturity > t_now + time_tol(z.maturity) {
                            add_cf(z.maturity - t_now, z.notional.abs() * (z.maturity - t_now));
                        }
                    }
                    CgXvaTradeSpec::Cds(cds) if cds.ccy_idx == c => {
                        for (&tp, &acc) in cds.payment_times.iter().zip(&cds.accruals) {
                            if tp > t_now + time_tol(tp) {
                                add_cf(tp - t_now, cds.notional.abs() * acc * (tp - t_now));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if c == 0 {
                for tm in layout.trades.iter().skip(trades.len()) {
                    if tm.maturity > t_now + time_tol(tm.maturity) {
                        let rem = tm.maturity - t_now;
                        add_cf(rem, tm.base_notional.val() * rem);
                    }
                }
            }
            let w_sum: f64 = w.iter().sum();
            if w_sum > 0.0 {
                for wi in &mut w {
                    *wi /= w_sum;
                }
            } else {
                w[0] = 1.0;
            }
            let tau_eff = if tau_den > 0.0 {
                (tau_num / tau_den).max(1e-4)
            } else {
                1.0
            };
            let dh = (cam.ir[c].h(t_now + tau_eff) - cam.ir[c].h(t_now)).val();
            let jac = if dh.abs() > 1e-12 { tau_eff / dh } else { 1.0 };
            tw_e.push(w);
            jac_e.push(jac);
        }
        ir_tenor_weights.push(tw_e);
        ir_state_to_rate_jac.push(jac_e);

        // 2. Cumulative MAR50 counterparty credit spread hat integrals Omega_{e, k, b}.
        let mut om_e = vec![[0.0; 5]; nt];
        let mut running = [0.0; 5];
        let mut prev = t_now;
        for (k, &t_k) in times.iter().enumerate() {
            if t_k > prev + time_tol(t_k) {
                let a = (prev - t_now).max(0.0);
                let b = (t_k - t_now).max(a);
                for (bi, slot) in running.iter_mut().enumerate() {
                    *slot += integrate_hat_weight(a, b, &cr_knots, bi);
                }
                prev = t_k;
            }
            om_e[k] = running;
        }
        cr_omega.push(om_e);
    }

    FactorMappingSchedule {
        ir_tenor_weights,
        ir_state_to_rate_jac,
        cr_omega,
        m_eff,
    }
}

/// Maps pathwise Differential-Surrogate state gradients `g_state` and projected credit-spread
/// deltas `cs_deltas` into MAR50 `SA-CVA` CVA and hedge sensitivity vectors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn map_to_mar50_sensitivities<T: Real, M: Real>(
    cam: &CrossAssetModel<M>,
    sa_cva: &DynSaCvaLayout,
    fmap: &FactorMappingSchedule,
    spec: &DynamicCapitalKvaSpec<T>,
    eval_step: usize,
    t_now: f64,
    g_state: &[T],
    cs_deltas: &[T; 5],
    g_inf_jy: Option<T>,
    cva_out: &mut [T],
    hedge_out: &mut [T],
) {
    cva_out.fill(T::zero());
    hedge_out.fill(T::zero());
    let n_ccy = cam.num_currencies();

    // 1. Interest-rate delta sensitivities from LGM1F state gradients.
    for c in 0..n_ccy {
        let g_z = g_state[cam.ir_state_idx(c)];
        let par_ir = g_z * T::from_f64(fmap.ir_state_to_rate_jac[eval_step][c]);
        for (&fidx, &w) in sa_cva.ir_factor_indices[c]
            .iter()
            .zip(&fmap.ir_tenor_weights[eval_step][c])
        {
            cva_out[fidx] = par_ir * T::from_f64(w);
        }
        if let Some(inf_fidx) = sa_cva.inf_factor_indices[c] {
            let mut inf_s = T::zero();
            for (ii, inf_comp) in cam.inf.iter().enumerate() {
                if inf_comp.currency_idx() == c {
                    let (zi, _) = cam.inf_state_indices(ii);
                    inf_s += g_state[zi];
                }
            }
            if c == 0
                && let Some(gj) = g_inf_jy
            {
                inf_s += gj;
            }
            cva_out[inf_fidx] = inf_s;
        }
    }

    // 2. FX delta sensitivities: dCVA/dx_f = S_fx * dCVA/dS_fx (already CashPerRelativeMove!).
    for f in 0..n_ccy.saturating_sub(1) {
        if let Some(fidx) = sa_cva.fx_factor_indices[f] {
            cva_out[fidx] = g_state[cam.fx_state_idx(f)];
        }
    }

    // 3. Counterparty credit spread delta sensitivities across MAR50 tenors [M6, Y1, Y3, Y5, Y10].
    for b in 0..5 {
        cva_out[sa_cva.cr_factor_indices[b]] = cs_deltas[b];
    }

    // 4. Dynamic CVA hedges (CDS, IRS, FX).
    for h in &spec.cva_hedges {
        match h {
            DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio { ratio, .. } => {
                for &fidx in &sa_cva.cr_factor_indices {
                    hedge_out[fidx] += *ratio * cva_out[fidx];
                }
            }
            DynamicCvaHedgeSpec::SingleNameCdsFixed {
                notional,
                maturity,
                tenor,
                ..
            } => {
                let rem = maturity - t_now;
                if rem > time_tol(*maturity) {
                    let b = MAR50_CR_TENORS
                        .iter()
                        .position(|(tn, _)| tn == tenor)
                        .unwrap_or(2);
                    // Approximate risky PV01 of fixed-maturity CDS hedge: N * rem * DF(rem).
                    let rpv01 = *notional * T::from_f64(rem * phi1_decay_v16(0.05 * rem));
                    hedge_out[sa_cva.cr_factor_indices[b]] += rpv01;
                }
            }
            DynamicCvaHedgeSpec::InterestRateDeltaRatio { ccy_idx, ratio } => {
                for &fidx in &sa_cva.ir_factor_indices[*ccy_idx] {
                    hedge_out[fidx] += *ratio * cva_out[fidx];
                }
            }
            DynamicCvaHedgeSpec::FxDeltaRatio {
                foreign_ccy_idx,
                ratio,
            } => {
                if let Some(fidx) = sa_cva.fx_factor_indices[*foreign_ccy_idx - 1] {
                    hedge_out[fidx] += *ratio * cva_out[fidx];
                }
            }
        }
    }
}

/// Evaluates Basel Endgame 72.5% Output-Floor + `LEV30` Leverage Ratio binding capital requirement:
/// $K_{\mathrm{req}} = \operatorname{smax}_\varepsilon(\rho_{\mathrm{CET1+Buf}}\operatorname{smax}_\varepsilon(\mathrm{RWA}_{\mathrm{model}}, \phi_{\mathrm{floor}}\mathrm{RWA}_{\mathrm{SA}}), \rho_{\mathrm{LR}}\mathrm{EM}_{\mathrm{LR}})$.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CapitalFloorEval<T: Real> {
    pub(crate) rwa_sa: T,
    pub(crate) rwa_model: T,
    pub(crate) rwa_eff: T,
    pub(crate) k_rwa: T,
    pub(crate) k_lr: T,
    pub(crate) k_req: T,
    pub(crate) floor_binding: bool,
    pub(crate) lr_binding: bool,
    pub(crate) d_kreq_d_rwa_model: T,
    pub(crate) d_kreq_d_rwa_sa: T,
    pub(crate) d_kreq_d_em_lr: T,
    pub(crate) d_kreq_d_cet1: T,
    pub(crate) d_kreq_d_floor: T,
    pub(crate) d_kreq_d_lr_min: T,
}

#[inline]
pub(crate) fn eval_output_floor_and_leverage<T: Real>(
    spec: &DynamicCapitalKvaSpec<T>,
    ead: T,
    k_cva_cap: T,
    em_lr: T,
    m_eff: f64,
) -> CapitalFloorEval<T> {
    let rwa_cva = match spec.cva_capital_method {
        DynamicCvaCapitalMethod::SaCva | DynamicCvaCapitalMethod::BaCva => {
            k_cva_cap * T::from_f64(12.5)
        }
        DynamicCvaCapitalMethod::StaticRiskWeightOnEad => spec.cva_static_risk_weight * ead,
    };
    let rwa_ccr_sa = spec.ccr_sa_risk_weight * ead;
    let rwa_sa = rwa_ccr_sa + rwa_cva;

    let rwa_model = match spec.internal_model_rwa {
        DynamicInternalModelRwaSpec::StandardizedOnly => rwa_sa,
        DynamicInternalModelRwaSpec::ExplicitRiskWeight {
            ccr_rw_model,
            cva_rwa_scale,
        } => ccr_rw_model * ead + cva_rwa_scale * rwa_cva,
        DynamicInternalModelRwaSpec::IrbVasicek {
            pd,
            lgd,
            ead_imm_scale,
            include_cva_rwa,
        } => {
            let rw_irb = irb_vasicek_risk_weight(pd, lgd, m_eff);
            let cva_part = if include_cva_rwa { rwa_cva } else { T::zero() };
            rw_irb * (ead_imm_scale * ead) + cva_part
        }
    };

    let floored_sa = spec.output_floor_ratio * rwa_sa;
    let (rwa_eff, dr_dm, dr_dfsa) = smax_signed_mode(rwa_model, floored_sa, spec.smooth_mode);
    let floor_binding = floored_sa.val() > rwa_model.val();

    let k_rwa = spec.cet1_plus_buffers_ratio * rwa_eff;
    let k_lr = spec.leverage_ratio_min * em_lr;
    let (k_req, dk_dkrwa, dk_dklr) = smax_signed_mode(k_rwa, k_lr, spec.smooth_mode);
    let lr_binding = k_lr.val() > k_rwa.val();

    let dk_drwa_eff = dk_dkrwa * spec.cet1_plus_buffers_ratio;
    CapitalFloorEval {
        rwa_sa,
        rwa_model,
        rwa_eff,
        k_rwa,
        k_lr,
        k_req,
        floor_binding,
        lr_binding,
        d_kreq_d_rwa_model: dk_drwa_eff * dr_dm,
        d_kreq_d_rwa_sa: dk_drwa_eff * dr_dfsa * spec.output_floor_ratio,
        d_kreq_d_em_lr: dk_dklr * spec.leverage_ratio_min,
        d_kreq_d_cet1: dk_dkrwa * rwa_eff,
        d_kreq_d_floor: dk_drwa_eff * dr_dfsa * rwa_sa,
        d_kreq_d_lr_min: dk_dklr * em_lr,
    }
}
