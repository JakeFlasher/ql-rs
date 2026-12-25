//! 8-lane `TapeVar8` prefix-checkpointed SIMD AAD engines for CMS-spread options,
//! Bermudan swaptions, and Bermudan callable CMS steepeners under [`Qg2fSvModel`].

use super::adi_and_lsmc::{
    Qg2fSvBermudanSteepenerSpec, Qg2fSvBermudanSwaptionSpec, Qg2fSvCmsSpreadSpec, build_time_grid,
    map_events_to_grid,
};
use super::simd_qe_mc::{
    Qg2fSvMcConfig, Qg2fSvPillarAdjoint, Qg2fSvSimdAadReport, SimdModelPrefix, SimdState6,
    SimdSteepenerCouponData, SimdSwapLegs, batch_antithetic_normals, build_primal_prefix_and_steps,
    build_simd_step_coeffs, check_simd_finite, pair_se, qe_step_6state_simd, sample_err,
    simd_g_scalar, train_bermudan_lsmc_policies, train_steepener_lsmc_policies,
};
use super::{Qg2fSvError, Qg2fSvModel, checked_df};
use ql_ad::{F64x8, SimdTapeScope, TapeVar8};
use ql_curves::YieldTermStructure;
use ql_mc::{MonteCarloMoments, PhiloxRng};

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
    ) -> Result<Qg2fSvSimdAadReport, Qg2fSvError> {
        SimdTapeScope::propagate_mark_to_start();
        let g = |v: TapeVar8| SimdTapeScope::reduce_lanes_to_f64(v.idx);
        let report = Qg2fSvSimdAadReport {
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
        };
        let scalars_finite = [
            report.price,
            report.std_error,
            report.d_kappa_1,
            report.d_kappa_2,
            report.d_theta_v,
            report.d_epsilon_v,
            report.d_rho_12,
            report.d_rho_1v,
            report.d_rho_2v,
            report.d_v0,
            report.d_notional,
            report.d_strike,
        ]
        .iter()
        .all(|x| x.is_finite());
        let pillars_finite = report.d_pillars.iter().all(|p| {
            [
                p.d_sigma_1,
                p.d_sigma_2,
                p.d_b_11,
                p.d_b_12,
                p.d_b_21,
                p.d_b_22,
            ]
            .iter()
            .all(|x| x.is_finite())
        });
        if !scalars_finite || !pillars_finite {
            return Err(Qg2fSvError::NumericalFailure(
                "non-finite value or adjoint in 2F-SV SIMD AAD report".into(),
            ));
        }
        Ok(report)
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
            let r2 = swap2.as_ref().map(|sw2| sw2.swap_rate(&st));
            check_simd_finite(df_pay, "CMS AAD payment df")?;
            check_simd_finite(r1, "CMS AAD swap rate 1")?;
            if let Some(v2) = r2 {
                check_simd_finite(v2, "CMS AAD swap rate 2")?;
            }
            let idx_rate = match r2 {
                Some(v2) => g1_v * r1 - g2_v * v2 + margin_v,
                None => g1_v * r1 + margin_v,
            };
            check_simd_finite(idx_rate, "CMS AAD index rate")?;
            let payoff = if spec.is_cap {
                (idx_rate - strike_v).max_val(TapeVar8::zero())
            } else {
                (strike_v - idx_rate).max_val(TapeVar8::zero())
            };
            let pv = notional_v * TapeVar8::from_f64(spec.accrual_factor) * df_pay * payoff;
            check_simd_finite(pv, "CMS AAD payoff PV")?;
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
        vars.build_report(
            price,
            std_error,
            notional_v,
            Some(strike_v),
            prefix_ops,
            peak_ops,
        )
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
        let ex_times: Vec<f64> = spec.exercises.iter().map(|e| e.exercise_time).collect();
        let mut mandatory = ex_times.clone();
        for p in &model.pillars {
            if p.time < horizon {
                mandatory.push(p.time);
            }
        }
        let time_grid = build_time_grid(horizon, &mandatory, cfg.steps_per_year, cfg.min_steps);
        let (n_train, n_eval, _, _) = cfg.validate(time_grid.len() - 1, n_ex)?;

        let (_, ex_at_step) = map_events_to_grid(
            &time_grid,
            &ex_times,
            "Bermudan exercise times collide or fall off the AAD time grid",
        )?;

        let p0_ex: Vec<f64> = spec
            .exercises
            .iter()
            .map(|ex| checked_df(discount_curve, ex.exercise_time, "Bermudan AAD exercise df"))
            .collect::<Result<_, _>>()?;
        let omega = if spec.is_payer { 1.0 } else { -1.0 };

        // Pass 1 (primal F64x8): train LSMC exercise policies.
        let policies = if n_ex > 1 {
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
            train_bermudan_lsmc_policies(
                spec,
                &mp_p,
                &steps_p,
                &ex_at_step,
                &p0_ex,
                &legs_p,
                n_train,
                cfg.seed,
            )?
        } else {
            vec![None; n_ex]
        };

        // Pass 2 (prefix-checkpointed TapeVar8): out-of-sample pathwise AAD with frozen policy.
        let _guard = SimdTapeScope::guard();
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
                    let raw_swap = TapeVar8::from_f64(omega) * (fl - strike_k * ann);
                    check_simd_finite(df, "Bermudan AAD df")?;
                    check_simd_finite(fl, "Bermudan AAD floating leg")?;
                    check_simd_finite(ann, "Bermudan AAD annuity")?;
                    check_simd_finite(raw_swap, "Bermudan AAD swap value")?;
                    let imm = notional_v * raw_swap.max_val(TapeVar8::zero());
                    let pv_ei = df * imm;
                    check_simd_finite(pv_ei, "Bermudan AAD exercise PV")?;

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
                                    im_a[lane] >= pol.eval(x1_a[lane], x2_a[lane], v_a[lane], 0.0)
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
        vars.build_report(
            price,
            std_error,
            notional_v,
            Some(strike_shift),
            prefix_ops,
            peak_ops,
        )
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
        let cpn_times: Vec<f64> = spec.coupons.iter().map(|c| c.fixing_time).collect();
        let mut mandatory = cpn_times.clone();
        for p in &model.pillars {
            if p.time < horizon {
                mandatory.push(p.time);
            }
        }
        let time_grid = build_time_grid(horizon, &mandatory, cfg.steps_per_year, cfg.min_steps);
        let (n_train, n_eval, _, _) = cfg.validate(time_grid.len() - 1, n_calls)?;

        let (_, cpn_at_step) = map_events_to_grid(
            &time_grid,
            &cpn_times,
            "steepener coupon fixing_times collide or fall off the AAD time grid",
        )?;
        let mut call_of_cpn: Vec<Option<usize>> = vec![None; n_cpn];
        for (l, &ci) in spec.call_indices.iter().enumerate() {
            call_of_cpn[ci] = Some(l);
        }
        let omega = if spec.is_receiver_of_steepener {
            1.0
        } else {
            -1.0
        };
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
        let cpn_data_p = SimdSteepenerCouponData::build_all(
            model,
            discount_curve,
            forward_curve,
            spec,
            &p0_tf_all,
            &p0_tp_all,
        )?;
        let (imm_policies, cont_policies) = train_steepener_lsmc_policies(
            spec,
            &mp_p,
            &steps_p,
            &cpn_at_step,
            &call_of_cpn,
            &p0_call,
            &cpn_data_p,
            n_train,
            cfg.seed,
        )?;
        let last_l = n_calls - 1;

        // Pass 2 (prefix-checkpointed TapeVar8): pathwise SIMD AAD with frozen stopping indicators.
        let _guard = SimdTapeScope::guard();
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
                    let r1 = sw1_t[ci].swap_rate(&st);
                    let r2 = sw2_t[ci].swap_rate(&st);
                    check_simd_finite(df_p, "steepener AAD payment df")?;
                    check_simd_finite(r1, "steepener AAD swap rate 1")?;
                    check_simd_finite(r2, "steepener AAD swap rate 2")?;
                    let raw = TapeVar8::from_f64(spec.memory_weight) * c_run
                        + TapeVar8::from_f64(c.gearing_1) * r1
                        - TapeVar8::from_f64(c.gearing_2) * r2
                        + TapeVar8::from_f64(c.margin);
                    check_simd_finite(raw, "steepener AAD raw coupon rate")?;
                    let col = raw
                        .max_val(TapeVar8::from_f64(c.floor))
                        .min_val(TapeVar8::from_f64(c.cap));
                    c_run = col;
                    let cf_pv = notional_v
                        * TapeVar8::from_f64(c.accrual_factor * omega)
                        * (col - (TapeVar8::from_f64(c.fixed_rate) + fixed_shift))
                        * df_p;
                    check_simd_finite(cf_pv, "steepener AAD coupon PV")?;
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
        vars.build_report(
            price,
            std_error,
            notional_v,
            Some(fixed_shift),
            prefix_ops,
            peak_ops,
        )
    })
}
