//! 8-lane `TapeVar8` prefix-checkpointed SIMD AAD engines for CMS-spread options,
//! Bermudan swaptions, and Bermudan callable CMS steepeners under [`Qg2fSvModel`].

use super::adi_and_lsmc::{
    Qg2fSvBermudanSteepenerSpec, Qg2fSvBermudanSwaptionSpec, Qg2fSvCmsSpreadSpec, build_time_grid,
};
use super::simd_qe_mc::{
    LsmcPolicy2F, Qg2fSvMcConfig, Qg2fSvPillarAdjoint, Qg2fSvSimdAadReport, SimdModelPrefix,
    SimdState6, SimdSwapLegs, batch_antithetic_normals, build_primal_prefix_and_steps,
    build_simd_step_coeffs, pair_se, qe_step_6state_simd, sample_err, simd_g_scalar,
};
use super::{Qg2fSvError, Qg2fSvModel, checked_df};
use ql_ad::{F64x8, SimdReal, SimdTapeScope, TapeVar8};
use ql_curves::YieldTermStructure;
use ql_mc::{MonteCarloMoments, PhiloxRng};
use std::simd::num::SimdFloat;

// ---------------------------------------------------------------------------
// 4. 8-Lane `TapeVar8` Prefix-Checkpointed SIMD AAD Engines
// ---------------------------------------------------------------------------

struct SimdAadModelVars {
    kappa_1: TapeVar8,
    kappa_2: TapeVar8,
    theta_v: TapeVar8,
    epsilon_v: TapeVar8,
    rho_12: TapeVar8,
    rho_1v: TapeVar8,
    rho_2v: TapeVar8,
    v0: TapeVar8,
    pillars: Vec<(TapeVar8, TapeVar8, TapeVar8, TapeVar8, TapeVar8, TapeVar8)>,
}

impl SimdAadModelVars {
    fn register(model: &Qg2fSvModel<f64>) -> Self {
        let kappa_1 = SimdTapeScope::input_splat(model.kappa_1);
        let kappa_2 = SimdTapeScope::input_splat(model.kappa_2);
        let theta_v = SimdTapeScope::input_splat(model.theta_v);
        let epsilon_v = SimdTapeScope::input_splat(model.epsilon_v);
        let rho_12 = SimdTapeScope::input_splat(model.rho_12);
        let rho_1v = SimdTapeScope::input_splat(model.rho_1v);
        let rho_2v = SimdTapeScope::input_splat(model.rho_2v);
        let v0 = SimdTapeScope::input_splat(model.v0);
        let pillars = model
            .pillars
            .iter()
            .map(|p| {
                (
                    SimdTapeScope::input_splat(p.sigma_1),
                    SimdTapeScope::input_splat(p.sigma_2),
                    SimdTapeScope::input_splat(p.b_11),
                    SimdTapeScope::input_splat(p.b_12),
                    SimdTapeScope::input_splat(p.b_21),
                    SimdTapeScope::input_splat(p.b_22),
                )
            })
            .collect();
        Self {
            kappa_1,
            kappa_2,
            theta_v,
            epsilon_v,
            rho_12,
            rho_1v,
            rho_2v,
            v0,
            pillars,
        }
    }

    fn build_report(
        &self,
        price: f64,
        std_error: f64,
        notional_var: TapeVar8,
        strike_var: Option<TapeVar8>,
        prefix_tape_ops: usize,
        peak_tape_ops: usize,
    ) -> Qg2fSvSimdAadReport {
        SimdTapeScope::propagate_mark_to_start();
        let g = |v: TapeVar8| SimdTapeScope::reduce_lanes_to_f64(v.idx);
        Qg2fSvSimdAadReport {
            price,
            std_error,
            d_kappa_1: g(self.kappa_1),
            d_kappa_2: g(self.kappa_2),
            d_theta_v: g(self.theta_v),
            d_epsilon_v: g(self.epsilon_v),
            d_rho_12: g(self.rho_12),
            d_rho_1v: g(self.rho_1v),
            d_rho_2v: g(self.rho_2v),
            d_v0: g(self.v0),
            d_pillars: self
                .pillars
                .iter()
                .map(|&(s1, s2, b11, b12, b21, b22)| Qg2fSvPillarAdjoint {
                    d_sigma_1: g(s1),
                    d_sigma_2: g(s2),
                    d_b_11: g(b11),
                    d_b_12: g(b12),
                    d_b_21: g(b21),
                    d_b_22: g(b22),
                })
                .collect(),
            d_notional: g(notional_var),
            d_strike: strike_var.map(g).unwrap_or(0.0),
            prefix_tape_ops,
            peak_tape_ops,
        }
    }
}

/// Prices a CMS or CMS-spread caplet/floorlet with exact 8-lane `TapeVar8` prefix-checkpointed
/// pathwise SIMD AAD over all model and contract parameters.
///
/// Isolates its internal `ArenaTape<F64x8>` via [`SimdTapeScope::guard`] and
/// [`SimdTapeScope::rollback_on_err`], preserving any enclosing SIMD tape on both `Ok` and `Err`.
pub fn price_qg2f_sv_cms_spread_simd_aad<
    D: YieldTermStructure<f64> + ?Sized,
    F: YieldTermStructure<f64> + ?Sized,
>(
    model: &Qg2fSvModel<f64>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvCmsSpreadSpec<f64>,
    cfg: &Qg2fSvMcConfig,
) -> Result<Qg2fSvSimdAadReport, Qg2fSvError> {
    SimdTapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;

        let tf = spec.fixing_time;
        let tp = spec.payment_time;
        let p0_tf = checked_df(discount_curve, tf, "CMS AAD fixing df")?;
        let p0_tp = checked_df(discount_curve, tp, "CMS AAD payment df")?;
        let mut mandatory: Vec<f64> = model
            .pillars
            .iter()
            .map(|p| p.time)
            .filter(|&t| t < tf)
            .collect();
        mandatory.push(tf);
        let time_grid = build_time_grid(tf, &mandatory, cfg.steps_per_year, cfg.min_steps);
        let (_, n_eval, _, _) = cfg.validate(time_grid.len() - 1, 1)?;

        let _guard = SimdTapeScope::guard();
        SimdTapeScope::rollback_on_err(|| {
            let vars = SimdAadModelVars::register(model);
            let notional_v = SimdTapeScope::input_splat(spec.notional);
            let strike_v = SimdTapeScope::input_splat(spec.strike);
            let g1_v = TapeVar8::from_f64(spec.gearing_1);
            let g2_v = TapeVar8::from_f64(spec.gearing_2);
            let margin_v = TapeVar8::from_f64(spec.margin);

            let mp = SimdModelPrefix::new(
                vars.theta_v,
                vars.epsilon_v,
                vars.rho_12,
                vars.rho_1v,
                vars.rho_2v,
                vars.v0,
            );
            let p_times: Vec<f64> = model.pillars.iter().map(|p| p.time).collect();
            let steps = build_simd_step_coeffs(
                vars.kappa_1,
                vars.kappa_2,
                vars.theta_v,
                &p_times,
                &vars.pillars,
                &time_grid,
            );
            let swap1 = SimdSwapLegs::<TapeVar8>::build(
                vars.kappa_1,
                vars.kappa_2,
                discount_curve,
                forward_curve,
                tf,
                p0_tf,
                &spec.swap_times_1,
            )?;
            let swap2 = spec
                .swap_times_2
                .as_deref()
                .map(|st2| {
                    SimdSwapLegs::<TapeVar8>::build(
                        vars.kappa_1,
                        vars.kappa_2,
                        discount_curve,
                        forward_curve,
                        tf,
                        p0_tf,
                        st2,
                    )
                })
                .transpose()?;

            let gp1 = simd_g_scalar(vars.kappa_1, (tp - tf).max(0.0));
            let gp2 = simd_g_scalar(vars.kappa_2, (tp - tf).max(0.0));
            let gp1_sq_h = gp1 * gp1 * TapeVar8::from_f64(0.5);
            let gp12 = gp1 * gp2;
            let gp2_sq_h = gp2 * gp2 * TapeVar8::from_f64(0.5);

            SimdTapeScope::set_mark();
            let prefix_ops = SimdTapeScope::with_active(|t| t.mark());
            let mut peak_ops = prefix_ops;

            let rng = PhiloxRng::new(cfg.seed);
            let n_batches = n_eval / 8;
            let inv_n = 1.0 / n_eval as f64;
            let seed_vec = F64x8::splat(inv_n);
            let mut pv_sum = 0.0;
            let mut pv_pairs = MonteCarloMoments::default();

            for b in 0..n_batches {
                let mut st = SimdState6::initial(mp.v0);
                for (step, sc) in steps.iter().enumerate() {
                    let (zv, z1, z2) = batch_antithetic_normals(&rng, b, step as u32);
                    qe_step_6state_simd(
                        &mp,
                        sc,
                        TapeVar8::from_simd(zv),
                        TapeVar8::from_simd(z1),
                        TapeVar8::from_simd(z2),
                        &mut st,
                    );
                }
                let arg_pay = -(st.int_x
                    + gp1 * st.x1
                    + gp2 * st.x2
                    + gp1_sq_h * st.y11
                    + gp12 * st.y12
                    + gp2_sq_h * st.y22);
                let df_pay = TapeVar8::from_f64(p0_tp) * arg_pay.exp();
                let r1 = swap1.swap_rate(&st);
                let idx_rate = match swap2.as_ref() {
                    Some(sw2) => g1_v * r1 - g2_v * sw2.swap_rate(&st) + margin_v,
                    None => g1_v * r1 + margin_v,
                };
                let payoff = if spec.is_cap {
                    (idx_rate - strike_v).max_val(TapeVar8::zero())
                } else {
                    (strike_v - idx_rate).max_val(TapeVar8::zero())
                };
                let pv = notional_v * TapeVar8::from_f64(spec.accrual_factor) * df_pay * payoff;
                let pv_arr = pv.to_array();
                for &v in &pv_arr {
                    pv_sum += v;
                }
                for pair in 0..4 {
                    pv_pairs
                        .push(pv_arr[2 * pair].midpoint(pv_arr[2 * pair + 1]))
                        .map_err(sample_err)?;
                }
                peak_ops = peak_ops.max(SimdTapeScope::with_active(|t| t.len()));
                SimdTapeScope::propagate_to_mark_with_seed(pv, seed_vec);
                SimdTapeScope::rewind_to_mark();
            }

            let price = pv_sum * inv_n;
            let std_error = pair_se(&pv_pairs)?;
            Ok(vars.build_report(
                price,
                std_error,
                notional_v,
                Some(strike_v),
                prefix_ops,
                peak_ops,
            ))
        })
    })
}

/// Prices a 2F+SV Bermudan swaption with 2-pass LSMC + 8-lane `TapeVar8` prefix-checkpointed
/// pathwise SIMD AAD (frozen Pass-1 stopping policy via the optimal-stopping envelope theorem).
pub fn price_qg2f_sv_bermudan_swaption_simd_aad<
    D: YieldTermStructure<f64> + ?Sized,
    F: YieldTermStructure<f64> + ?Sized,
>(
    model: &Qg2fSvModel<f64>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvBermudanSwaptionSpec<f64>,
    cfg: &Qg2fSvMcConfig,
) -> Result<Qg2fSvSimdAadReport, Qg2fSvError> {
    SimdTapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;

        let n_ex = spec.exercises.len();
        let horizon = spec.exercises[n_ex - 1].exercise_time;
        let mut mandatory: Vec<f64> = spec.exercises.iter().map(|e| e.exercise_time).collect();
        for p in &model.pillars {
            if p.time < horizon {
                mandatory.push(p.time);
            }
        }
        let time_grid = build_time_grid(horizon, &mandatory, cfg.steps_per_year, cfg.min_steps);
        let (n_train, n_eval, _, _) = cfg.validate(time_grid.len() - 1, n_ex)?;

        let mut ex_at_step: Vec<Option<usize>> = vec![None; time_grid.len()];
        for (ei, ex) in spec.exercises.iter().enumerate() {
            let g = time_grid
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (*a - ex.exercise_time)
                        .abs()
                        .total_cmp(&(*b - ex.exercise_time).abs())
                })
                .map(|(idx, _)| idx)
                .unwrap();
            ex_at_step[g] = Some(ei);
        }

        let p0_ex: Vec<f64> = spec
            .exercises
            .iter()
            .map(|ex| checked_df(discount_curve, ex.exercise_time, "Bermudan AAD exercise df"))
            .collect::<Result<_, _>>()?;
        let omega = if spec.is_payer { 1.0 } else { -1.0 };

        // Pass 1 (primal F64x8): train LSMC exercise policies.
        let mut policies: Vec<Option<LsmcPolicy2F>> = vec![None; n_ex];
        if n_ex > 1 {
            let (mp_p, steps_p) = build_primal_prefix_and_steps(model, &time_grid);
            let legs_p: Vec<SimdSwapLegs<F64x8>> = spec
                .exercises
                .iter()
                .enumerate()
                .map(|(ei, ex)| {
                    SimdSwapLegs::<F64x8>::build(
                        F64x8::splat(model.kappa_1),
                        F64x8::splat(model.kappa_2),
                        discount_curve,
                        forward_curve,
                        ex.exercise_time,
                        p0_ex[ei],
                        &ex.swap_times,
                    )
                })
                .collect::<Result<_, _>>()?;
            let mut x1s = vec![vec![0.0; n_train]; n_ex];
            let mut x2s = vec![vec![0.0; n_train]; n_ex];
            let mut vs = vec![vec![0.0; n_train]; n_ex];
            let mut dfs = vec![vec![0.0; n_train]; n_ex];
            let mut pays = vec![vec![0.0; n_train]; n_ex];
            let rng_train = PhiloxRng::new(cfg.seed);
            for b in 0..(n_train / 8) {
                let mut st = SimdState6::initial(mp_p.v0);
                for (step, sc) in steps_p.iter().enumerate() {
                    let (zv, z1, z2) = batch_antithetic_normals(&rng_train, b, step as u32);
                    qe_step_6state_simd(&mp_p, sc, zv, z1, z2, &mut st);
                    if let Some(ei) = ex_at_step[step + 1] {
                        let df = F64x8::splat(p0_ex[ei]) * (-st.int_x).exp();
                        let (fl, ann) = legs_p[ei].floating_and_annuity(&st);
                        let imm = F64x8::splat(spec.notional)
                            * (F64x8::splat(omega)
                                * (fl - F64x8::splat(spec.exercises[ei].strike) * ann))
                                .simd_max(F64x8::splat(0.0));
                        for lane in 0..8 {
                            let p = 8 * b + lane;
                            x1s[ei][p] = st.x1.to_array()[lane];
                            x2s[ei][p] = st.x2.to_array()[lane];
                            vs[ei][p] = st.v.to_array()[lane];
                            dfs[ei][p] = df.to_array()[lane];
                            pays[ei][p] = imm.to_array()[lane];
                        }
                    }
                }
            }
            let mut cf_disc: Vec<f64> = (0..n_train)
                .map(|p| dfs[n_ex - 1][p] * pays[n_ex - 1][p])
                .collect();
            for ei in (0..n_ex - 1).rev() {
                let itm: Vec<usize> = (0..n_train).filter(|&p| pays[ei][p] > 0.0).collect();
                if !itm.is_empty() {
                    let targets: Vec<f64> = (0..n_train).map(|p| cf_disc[p] / dfs[ei][p]).collect();
                    let pol = LsmcPolicy2F::fit(&x1s[ei], &x2s[ei], &vs[ei], None, &targets, &itm)
                        .ok_or_else(|| {
                            Qg2fSvError::NumericalFailure("Bermudan AAD LSMC fit failed".into())
                        })?;
                    for &p in &itm {
                        if pays[ei][p] >= pol.eval(x1s[ei][p], x2s[ei][p], vs[ei][p], 0.0) {
                            cf_disc[p] = dfs[ei][p] * pays[ei][p];
                        }
                    }
                    policies[ei] = Some(pol);
                }
            }
        }

        // Pass 2 (prefix-checkpointed TapeVar8): out-of-sample pathwise AAD with frozen policy.
        let _guard = SimdTapeScope::guard();
        SimdTapeScope::rollback_on_err(|| {
            let vars = SimdAadModelVars::register(model);
            let notional_v = SimdTapeScope::input_splat(spec.notional);
            let strike_shift = SimdTapeScope::input_splat(0.0);

            let mp = SimdModelPrefix::new(
                vars.theta_v,
                vars.epsilon_v,
                vars.rho_12,
                vars.rho_1v,
                vars.rho_2v,
                vars.v0,
            );
            let p_times: Vec<f64> = model.pillars.iter().map(|p| p.time).collect();
            let steps = build_simd_step_coeffs(
                vars.kappa_1,
                vars.kappa_2,
                vars.theta_v,
                &p_times,
                &vars.pillars,
                &time_grid,
            );
            let legs_t: Vec<SimdSwapLegs<TapeVar8>> = spec
                .exercises
                .iter()
                .enumerate()
                .map(|(ei, ex)| {
                    SimdSwapLegs::<TapeVar8>::build(
                        vars.kappa_1,
                        vars.kappa_2,
                        discount_curve,
                        forward_curve,
                        ex.exercise_time,
                        p0_ex[ei],
                        &ex.swap_times,
                    )
                })
                .collect::<Result<_, _>>()?;

            SimdTapeScope::set_mark();
            let prefix_ops = SimdTapeScope::with_active(|t| t.mark());
            let mut peak_ops = prefix_ops;

            let rng_eval = PhiloxRng::new(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
            let n_batches = n_eval / 8;
            let inv_n = 1.0 / n_eval as f64;
            let seed_vec = F64x8::splat(inv_n);
            let mut pv_sum = 0.0;
            let mut pv_pairs = MonteCarloMoments::default();

            for b in 0..n_batches {
                let mut st = SimdState6::initial(mp.v0);
                let mut alive = [true; 8];
                let mut stopped_pv = TapeVar8::zero();

                for (step, sc) in steps.iter().enumerate() {
                    let (zv, z1, z2) = batch_antithetic_normals(&rng_eval, b, step as u32);
                    qe_step_6state_simd(
                        &mp,
                        sc,
                        TapeVar8::from_simd(zv),
                        TapeVar8::from_simd(z1),
                        TapeVar8::from_simd(z2),
                        &mut st,
                    );
                    if let Some(ei) = ex_at_step[step + 1] {
                        let df = TapeVar8::from_f64(p0_ex[ei]) * (-st.int_x).exp();
                        let (fl, ann) = legs_t[ei].floating_and_annuity(&st);
                        let strike_k = TapeVar8::from_f64(spec.exercises[ei].strike) + strike_shift;
                        let imm = notional_v
                            * (TapeVar8::from_f64(omega) * (fl - strike_k * ann))
                                .max_val(TapeVar8::zero());
                        let pv_ei = df * imm;

                        let x1_a = st.x1.to_array();
                        let x2_a = st.x2.to_array();
                        let v_a = st.v.to_array();
                        let im_a = imm.to_array();
                        let mut take_mask = [-1.0; 8];
                        for lane in 0..8 {
                            if alive[lane] {
                                let do_ex = if ei + 1 == n_ex {
                                    true
                                } else if im_a[lane] > 0.0 {
                                    policies[ei].as_ref().is_some_and(|pol| {
                                        im_a[lane]
                                            >= pol.eval(x1_a[lane], x2_a[lane], v_a[lane], 0.0)
                                    })
                                } else {
                                    false
                                };
                                if do_ex {
                                    alive[lane] = false;
                                    take_mask[lane] = 1.0;
                                }
                            }
                        }
                        let selector = TapeVar8::from_array(take_mask);
                        stopped_pv = selector.select_ge_zero(pv_ei, stopped_pv);
                    }
                }
                let pv_arr = stopped_pv.to_array();
                for &v in &pv_arr {
                    pv_sum += v;
                }
                for pair in 0..4 {
                    pv_pairs
                        .push(pv_arr[2 * pair].midpoint(pv_arr[2 * pair + 1]))
                        .map_err(sample_err)?;
                }
                peak_ops = peak_ops.max(SimdTapeScope::with_active(|t| t.len()));
                SimdTapeScope::propagate_to_mark_with_seed(stopped_pv, seed_vec);
                SimdTapeScope::rewind_to_mark();
            }

            let price = pv_sum * inv_n;
            let std_error = pair_se(&pv_pairs)?;
            Ok(vars.build_report(
                price,
                std_error,
                notional_v,
                Some(strike_shift),
                prefix_ops,
                peak_ops,
            ))
        })
    })
}

/// Prices the embedded Bermudan option of a Bermudan Callable CMS Steepener (with optional
/// memory/snowball feature) using 2-pass LSMC + 8-lane `TapeVar8` prefix-checkpointed pathwise
/// SIMD AAD under frozen Pass-1 stopping indicators.
pub fn price_qg2f_sv_bermudan_steepener_simd_aad<
    D: YieldTermStructure<f64> + ?Sized,
    F: YieldTermStructure<f64> + ?Sized,
>(
    model: &Qg2fSvModel<f64>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvBermudanSteepenerSpec<f64>,
    cfg: &Qg2fSvMcConfig,
) -> Result<Qg2fSvSimdAadReport, Qg2fSvError> {
    SimdTapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;

        let n_cpn = spec.coupons.len();
        let n_calls = spec.call_indices.len();
        let horizon = spec.coupons[n_cpn - 1].fixing_time;
        let mut mandatory: Vec<f64> = spec.coupons.iter().map(|c| c.fixing_time).collect();
        for p in &model.pillars {
            if p.time < horizon {
                mandatory.push(p.time);
            }
        }
        let time_grid = build_time_grid(horizon, &mandatory, cfg.steps_per_year, cfg.min_steps);
        let (n_train, n_eval, _, _) = cfg.validate(time_grid.len() - 1, n_calls)?;

        let mut cpn_at_step: Vec<Option<usize>> = vec![None; time_grid.len()];
        for (ci, c) in spec.coupons.iter().enumerate() {
            let g = time_grid
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (*a - c.fixing_time)
                        .abs()
                        .total_cmp(&(*b - c.fixing_time).abs())
                })
                .map(|(idx, _)| idx)
                .unwrap();
            cpn_at_step[g] = Some(ci);
        }
        let mut call_of_cpn: Vec<Option<usize>> = vec![None; n_cpn];
        for (l, &ci) in spec.call_indices.iter().enumerate() {
            call_of_cpn[ci] = Some(l);
        }
        let omega = if spec.is_receiver_of_steepener {
            1.0
        } else {
            -1.0
        };
        let has_mem = spec.memory_weight > 0.0;
        let p0_tf_all: Vec<f64> = spec
            .coupons
            .iter()
            .map(|c| checked_df(discount_curve, c.fixing_time, "steepener AAD fixing df"))
            .collect::<Result<_, _>>()?;
        let p0_tp_all: Vec<f64> = spec
            .coupons
            .iter()
            .map(|c| checked_df(discount_curve, c.payment_time, "steepener AAD payment df"))
            .collect::<Result<_, _>>()?;
        let p0_call: Vec<f64> = spec.call_indices.iter().map(|&ci| p0_tf_all[ci]).collect();

        // Pass 1 (primal F64x8): train LSMC immediate & continuation regressions.
        let (mp_p, steps_p) = build_primal_prefix_and_steps(model, &time_grid);
        let sw1_p: Vec<SimdSwapLegs<F64x8>> = spec
            .coupons
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                SimdSwapLegs::<F64x8>::build(
                    F64x8::splat(model.kappa_1),
                    F64x8::splat(model.kappa_2),
                    discount_curve,
                    forward_curve,
                    c.fixing_time,
                    p0_tf_all[ci],
                    &c.swap_times_1,
                )
            })
            .collect::<Result<_, _>>()?;
        let sw2_p: Vec<SimdSwapLegs<F64x8>> = spec
            .coupons
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                SimdSwapLegs::<F64x8>::build(
                    F64x8::splat(model.kappa_1),
                    F64x8::splat(model.kappa_2),
                    discount_curve,
                    forward_curve,
                    c.fixing_time,
                    p0_tf_all[ci],
                    &c.swap_times_2,
                )
            })
            .collect::<Result<_, _>>()?;

        let mut x1s = vec![vec![0.0; n_train]; n_calls];
        let mut x2s = vec![vec![0.0; n_train]; n_calls];
        let mut vs = vec![vec![0.0; n_train]; n_calls];
        let mut c_prevs = vec![vec![0.0; n_train]; n_calls];
        let mut call_dfs = vec![vec![0.0; n_train]; n_calls];
        let mut tail_z = vec![vec![0.0; n_train]; n_calls];

        let rng_train = PhiloxRng::new(cfg.seed);
        for b in 0..(n_train / 8) {
            let mut st = SimdState6::initial(mp_p.v0);
            let mut c_run = F64x8::splat(spec.initial_coupon_rate);
            let mut cf_per_cpn = vec![[0.0; 8]; n_cpn];
            for (step, sc) in steps_p.iter().enumerate() {
                let (zv, z1, z2) = batch_antithetic_normals(&rng_train, b, step as u32);
                qe_step_6state_simd(&mp_p, sc, zv, z1, z2, &mut st);
                if let Some(ci) = cpn_at_step[step + 1] {
                    if let Some(l) = call_of_cpn[ci] {
                        let df_c = (F64x8::splat(p0_call[l]) * (-st.int_x).exp()).to_array();
                        for (lane, &df_val) in df_c.iter().enumerate() {
                            let p = 8 * b + lane;
                            x1s[l][p] = st.x1.to_array()[lane];
                            x2s[l][p] = st.x2.to_array()[lane];
                            vs[l][p] = st.v.to_array()[lane];
                            c_prevs[l][p] = c_run.to_array()[lane];
                            call_dfs[l][p] = df_val;
                        }
                    }
                    let c = &spec.coupons[ci];
                    let [gp1, gp2] = model.g_factors(c.fixing_time, c.payment_time);
                    let arg_p = -(st.int_x
                        + F64x8::splat(gp1) * st.x1
                        + F64x8::splat(gp2) * st.x2
                        + F64x8::splat(0.5 * gp1 * gp1) * st.y11
                        + F64x8::splat(gp1 * gp2) * st.y12
                        + F64x8::splat(0.5 * gp2 * gp2) * st.y22);
                    let df_p = F64x8::splat(p0_tp_all[ci]) * arg_p.exp();
                    let raw = F64x8::splat(spec.memory_weight) * c_run
                        + F64x8::splat(c.gearing_1) * sw1_p[ci].swap_rate(&st)
                        - F64x8::splat(c.gearing_2) * sw2_p[ci].swap_rate(&st)
                        + F64x8::splat(c.margin);
                    let col = raw
                        .simd_max(F64x8::splat(c.floor))
                        .simd_min(F64x8::splat(c.cap));
                    c_run = col;
                    cf_per_cpn[ci] = (F64x8::splat(spec.notional * c.accrual_factor * omega)
                        * (col - F64x8::splat(c.fixed_rate))
                        * df_p)
                        .to_array();
                }
            }
            let mut suffix = [0.0; 8];
            for ci in (0..n_cpn).rev() {
                for lane in 0..8 {
                    suffix[lane] += cf_per_cpn[ci][lane];
                }
                if let Some(l) = call_of_cpn[ci] {
                    for lane in 0..8 {
                        tail_z[l][8 * b + lane] = suffix[lane];
                    }
                }
            }
        }

        let all_idx: Vec<usize> = (0..n_train).collect();
        let mut imm_policies = Vec::with_capacity(n_calls);
        for l in 0..n_calls {
            let targets: Vec<f64> = (0..n_train)
                .map(|p| tail_z[l][p] / call_dfs[l][p])
                .collect();
            let cs_opt = has_mem.then_some(c_prevs[l].as_slice());
            imm_policies.push(
                LsmcPolicy2F::fit(&x1s[l], &x2s[l], &vs[l], cs_opt, &targets, &all_idx)
                    .ok_or_else(|| {
                        Qg2fSvError::NumericalFailure("steepener AAD LSMC fit failed".into())
                    })?,
            );
        }
        let mut cont_policies: Vec<Option<LsmcPolicy2F>> = vec![None; n_calls];
        let last_l = n_calls - 1;
        let mut cf_stopped = vec![0.0; n_train];
        for p in 0..n_train {
            if imm_policies[last_l].eval(
                x1s[last_l][p],
                x2s[last_l][p],
                vs[last_l][p],
                c_prevs[last_l][p],
            ) > 0.0
            {
                cf_stopped[p] = tail_z[last_l][p];
            }
        }
        for l in (0..last_l).rev() {
            let targets: Vec<f64> = (0..n_train)
                .map(|p| cf_stopped[p] / call_dfs[l][p])
                .collect();
            let cs_opt = has_mem.then_some(c_prevs[l].as_slice());
            let pol = LsmcPolicy2F::fit(&x1s[l], &x2s[l], &vs[l], cs_opt, &targets, &all_idx)
                .ok_or_else(|| {
                    Qg2fSvError::NumericalFailure("steepener AAD continuation fit failed".into())
                })?;
            for p in 0..n_train {
                let h = imm_policies[l].eval(x1s[l][p], x2s[l][p], vs[l][p], c_prevs[l][p]);
                let c = pol.eval(x1s[l][p], x2s[l][p], vs[l][p], c_prevs[l][p]);
                if h > 0.0 && h >= c {
                    cf_stopped[p] = tail_z[l][p];
                }
            }
            cont_policies[l] = Some(pol);
        }

        // Pass 2 (prefix-checkpointed TapeVar8): pathwise SIMD AAD with frozen stopping indicators.
        let _guard = SimdTapeScope::guard();
        SimdTapeScope::rollback_on_err(|| {
            let vars = SimdAadModelVars::register(model);
            let notional_v = SimdTapeScope::input_splat(spec.notional);
            let fixed_shift = SimdTapeScope::input_splat(0.0);

            let mp = SimdModelPrefix::new(
                vars.theta_v,
                vars.epsilon_v,
                vars.rho_12,
                vars.rho_1v,
                vars.rho_2v,
                vars.v0,
            );
            let p_times: Vec<f64> = model.pillars.iter().map(|p| p.time).collect();
            let steps = build_simd_step_coeffs(
                vars.kappa_1,
                vars.kappa_2,
                vars.theta_v,
                &p_times,
                &vars.pillars,
                &time_grid,
            );
            let sw1_t: Vec<SimdSwapLegs<TapeVar8>> = spec
                .coupons
                .iter()
                .enumerate()
                .map(|(ci, c)| {
                    SimdSwapLegs::<TapeVar8>::build(
                        vars.kappa_1,
                        vars.kappa_2,
                        discount_curve,
                        forward_curve,
                        c.fixing_time,
                        p0_tf_all[ci],
                        &c.swap_times_1,
                    )
                })
                .collect::<Result<_, _>>()?;
            let sw2_t: Vec<SimdSwapLegs<TapeVar8>> = spec
                .coupons
                .iter()
                .enumerate()
                .map(|(ci, c)| {
                    SimdSwapLegs::<TapeVar8>::build(
                        vars.kappa_1,
                        vars.kappa_2,
                        discount_curve,
                        forward_curve,
                        c.fixing_time,
                        p0_tf_all[ci],
                        &c.swap_times_2,
                    )
                })
                .collect::<Result<_, _>>()?;
            let gp_t: Vec<(TapeVar8, TapeVar8, TapeVar8, TapeVar8, TapeVar8)> = spec
                .coupons
                .iter()
                .map(|c| {
                    let tau = (c.payment_time - c.fixing_time).max(0.0);
                    let g1 = simd_g_scalar(vars.kappa_1, tau);
                    let g2 = simd_g_scalar(vars.kappa_2, tau);
                    (
                        g1,
                        g2,
                        g1 * g1 * TapeVar8::from_f64(0.5),
                        g1 * g2,
                        g2 * g2 * TapeVar8::from_f64(0.5),
                    )
                })
                .collect();

            SimdTapeScope::set_mark();
            let prefix_ops = SimdTapeScope::with_active(|t| t.mark());
            let mut peak_ops = prefix_ops;

            let rng_eval = PhiloxRng::new(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
            let n_batches = n_eval / 8;
            let inv_n = 1.0 / n_eval as f64;
            let seed_vec = F64x8::splat(inv_n);
            let mut pv_sum = 0.0;
            let mut pv_pairs = MonteCarloMoments::default();

            for b in 0..n_batches {
                let mut st = SimdState6::initial(mp.v0);
                let mut c_run = TapeVar8::from_f64(spec.initial_coupon_rate);
                let mut active = [false; 8];
                let mut stopped_pv = TapeVar8::zero();

                for (step, sc) in steps.iter().enumerate() {
                    let (zv, z1, z2) = batch_antithetic_normals(&rng_eval, b, step as u32);
                    qe_step_6state_simd(
                        &mp,
                        sc,
                        TapeVar8::from_simd(zv),
                        TapeVar8::from_simd(z1),
                        TapeVar8::from_simd(z2),
                        &mut st,
                    );
                    if let Some(ci) = cpn_at_step[step + 1] {
                        if let Some(l) = call_of_cpn[ci] {
                            let x1_a = st.x1.to_array();
                            let x2_a = st.x2.to_array();
                            let v_a = st.v.to_array();
                            let cp_a = c_run.to_array();
                            for lane in 0..8 {
                                if !active[lane] {
                                    let h = imm_policies[l]
                                        .eval(x1_a[lane], x2_a[lane], v_a[lane], cp_a[lane]);
                                    let do_ex = if h <= 0.0 {
                                        false
                                    } else if l == last_l {
                                        true
                                    } else {
                                        cont_policies[l].as_ref().is_none_or(|cpol| {
                                            h >= cpol
                                                .eval(x1_a[lane], x2_a[lane], v_a[lane], cp_a[lane])
                                        })
                                    };
                                    if do_ex {
                                        active[lane] = true;
                                    }
                                }
                            }
                        }
                        let c = &spec.coupons[ci];
                        let (gp1, gp2, gp1_sq_h, gp12, gp2_sq_h) = gp_t[ci];
                        let arg_p = -(st.int_x
                            + gp1 * st.x1
                            + gp2 * st.x2
                            + gp1_sq_h * st.y11
                            + gp12 * st.y12
                            + gp2_sq_h * st.y22);
                        let df_p = TapeVar8::from_f64(p0_tp_all[ci]) * arg_p.exp();
                        let raw = TapeVar8::from_f64(spec.memory_weight) * c_run
                            + TapeVar8::from_f64(c.gearing_1) * sw1_t[ci].swap_rate(&st)
                            - TapeVar8::from_f64(c.gearing_2) * sw2_t[ci].swap_rate(&st)
                            + TapeVar8::from_f64(c.margin);
                        let col = raw
                            .max_val(TapeVar8::from_f64(c.floor))
                            .min_val(TapeVar8::from_f64(c.cap));
                        c_run = col;
                        let cf_pv = notional_v
                            * TapeVar8::from_f64(c.accrual_factor * omega)
                            * (col - (TapeVar8::from_f64(c.fixed_rate) + fixed_shift))
                            * df_p;
                        let mask = TapeVar8::from_array(std::array::from_fn(|l| {
                            if active[l] { 1.0 } else { -1.0 }
                        }));
                        stopped_pv += mask.select_ge_zero(cf_pv, TapeVar8::zero());
                    }
                }

                let pv_arr = stopped_pv.to_array();
                for &v in &pv_arr {
                    pv_sum += v;
                }
                for pair in 0..4 {
                    pv_pairs
                        .push(pv_arr[2 * pair].midpoint(pv_arr[2 * pair + 1]))
                        .map_err(sample_err)?;
                }
                peak_ops = peak_ops.max(SimdTapeScope::with_active(|t| t.len()));
                SimdTapeScope::propagate_to_mark_with_seed(stopped_pv, seed_vec);
                SimdTapeScope::rewind_to_mark();
            }

            let price = pv_sum * inv_n;
            let std_error = pair_se(&pv_pairs)?;
            Ok(vars.build_report(
                price,
                std_error,
                notional_v,
                Some(fixed_shift),
                prefix_ops,
                peak_ops,
            ))
        })
    })
}
