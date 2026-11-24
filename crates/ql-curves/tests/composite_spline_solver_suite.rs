use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::*;
use ql_time::{Date, DayCounter};

fn regular_schedule(maturity: f64, freq_per_year: usize) -> (Vec<f64>, Vec<f64>) {
    let dt = 1.0 / (freq_per_year as f64);
    let n = (maturity * (freq_per_year as f64)).round() as usize;
    let times: Vec<f64> = (1..=n).map(|i| (i as f64) * dt).collect();
    let accruals = vec![dt; n];
    (times, accruals)
}

#[test]
fn bspline_partition_of_unity_positivity_c2_smoothness_and_step_turn_recovery() {
    let ref_date = Date::from_ymd(2026, 1, 2).unwrap();
    let interior_knots = vec![0.5, 1.5, 3.0, 5.0, 7.0];
    let t_max = 10.0;
    // m_b = 5 + 3 = 8 free coefficients.
    let coeffs = vec![
        -0.004, -0.014, -0.042, -0.095, -0.165, -0.240, -0.315, -0.385,
    ];
    let spline = LogDfBSpline::try_new(t_max, &interior_knots, coeffs.clone()).unwrap();

    // 1. Partition of unity sum_{j=0}^{m_b} B_{j,4}(t) == 1 across [0, 1.5 * T_max].
    for k in 0..=300 {
        let t = 15.0 * (k as f64) / 300.0;
        let all_b = spline.basis_all(t);
        let sum_b: f64 = all_b.iter().sum();
        assert!(
            (sum_b - 1.0).abs() < 1e-14,
            "partition of unity violated at t={t}: sum={sum_b}"
        );
        if t <= t_max {
            for &bj in &all_b {
                assert!(bj >= -1e-15, "negative basis value {bj} at t={t}");
            }
        }
    }

    // 2. Marsden Greville identity: c_j = -r * t^*_j reproduces exact flat forward r everywhere on [0, inf).
    let flat_r = 0.0425;
    let greville_coeffs: Vec<f64> = spline
        .greville_abscissae()
        .into_iter()
        .map(|g| -flat_r * g)
        .collect();
    let flat_spline = LogDfBSpline::try_new(t_max, &interior_knots, greville_coeffs).unwrap();
    for &t in &[0.0, 0.12, 0.5, 1.5, 2.37, 5.0, 9.99, 10.0, 14.5, 25.0] {
        assert!((flat_spline.log_discount(t) - (-flat_r * t)).abs() < 1e-14);
        assert!((flat_spline.instantaneous_forward(t) - flat_r).abs() < 1e-13);
        if t < t_max {
            assert!(flat_spline.forward_derivative(t, 2).abs() < 1e-12);
        }
    }

    // 3. D(0) = 1, unconditional positivity D(t) > 0, and exact linear log-D extrapolation for t > T_max.
    let meeting_times = vec![0.12, 0.25, 0.38];
    let meeting_steps = vec![0.0025, -0.0025, -0.0050];
    let turn_windows = vec![
        TurnWindowSpec::new(0.24, 0.245),
        TurnWindowSpec::new(0.49, 0.495),
        TurnWindowSpec::new(0.74, 0.745),
        TurnWindowSpec::new(0.99, 1.000),
    ];
    let turn_spikes = vec![0.0035, 0.0045, 0.0030, 0.0085];

    let curve = CompositeDiscountCurve::try_new(
        ref_date,
        DayCounter::Act365Fixed,
        spline.clone(),
        meeting_times.clone(),
        meeting_steps.clone(),
        turn_windows.clone(),
        turn_spikes.clone(),
    )
    .unwrap();

    assert_eq!(curve.day_counter(), DayCounter::Act365Fixed);
    assert_eq!(curve.reference_date(), ref_date);
    assert!((curve.discount_factor(0.0) - 1.0).abs() < 1e-16);
    assert!((curve.zero_rate(0.0) - curve.instantaneous_forward(0.0)).abs() < 1e-15);

    let ln_d_tmax = curve.log_discount(t_max);
    let f_tmax_minus = curve.instantaneous_forward(t_max - 1e-12);
    for k in 0..=400 {
        let t = 30.0 * (k as f64) / 400.0;
        let df = curve.discount_factor(t);
        assert!(df.is_finite() && df > 0.0, "non-positive DF at t={t}: {df}");
        // Verify exact linear form ln D(t; x) == phi(t)^T x.
        let phi = curve.basis_row(t);
        let dot: f64 = phi.iter().zip(curve.parameters()).map(|(a, b)| a * b).sum();
        assert!(
            (curve.log_discount(t) - dot).abs() < 1e-14,
            "basis_row mismatch at t={t}"
        );
        if t > t_max {
            let expected_extrap = ln_d_tmax - (t - t_max) * f_tmax_minus;
            assert!(
                (curve.log_discount(t) - expected_extrap).abs() < 1e-11,
                "extrapolation mismatch at t={t}"
            );
        }
    }

    // 4. Continuity across simple interior knots (log D, instantaneous forward f, and forward slope f').
    let eps = 1e-9;
    for &xi in &interior_knots {
        let lnd_l = spline.log_discount(xi - eps);
        let lnd_r = spline.log_discount(xi + eps);
        let f_l = spline.instantaneous_forward(xi - eps);
        let f_r = spline.instantaneous_forward(xi + eps);
        let fp_l = spline.forward_derivative(xi - eps, 1);
        let fp_r = spline.forward_derivative(xi + eps, 1);
        assert!((lnd_r - lnd_l).abs() < 1e-9, "C0 jump at knot {xi}");
        assert!((f_r - f_l).abs() < 1e-8, "forward jump at knot {xi}");
        assert!(
            (fp_r - fp_l).abs() < 1e-7,
            "forward slope jump at knot {xi}"
        );
    }

    // 5. C^inf evaluation across f64, Dual<1>, Dual2<1>, and TapeVar<f64>.
    let params = curve.parameters().to_vec();
    let probe_t = 2.35;
    let probe_phi = curve.basis_row(probe_t);
    let h1 = 1e-6;
    let h2 = 1e-4;
    for p_idx in [0usize, 3, 8, 12] {
        let mut p_dual: Vec<Dual<1>> = params.iter().copied().map(Dual::from_value).collect();
        p_dual[p_idx].d[0] = 1.0;
        let c_dual = curve.to_ad_curve(&p_dual).unwrap();
        let df_dual = c_dual.discount_factor(probe_t);

        let mut p_dual2: Vec<Dual2<1>> = params.iter().copied().map(Dual2::from_value).collect();
        p_dual2[p_idx].d1[0] = 1.0;
        let c_dual2 = curve.to_ad_curve(&p_dual2).unwrap();
        let df_dual2 = c_dual2.discount_factor(probe_t);

        let guard = TapeScope::guard();
        let p_tape: Vec<TapeVar<f64>> = params
            .iter()
            .map(|&v| TapeScope::with_active(|t| t.input(v)))
            .collect();
        let c_tape = curve.to_ad_curve(&p_tape).unwrap();
        let df_tape = c_tape.discount_factor(probe_t);
        let tape_grad = TapeScope::gradient_from(df_tape).gradient(p_tape[p_idx]);
        let _ = guard.stop();

        let df_0 = curve.discount_factor(probe_t);
        let mut up1 = params.clone();
        let mut dn1 = params.clone();
        up1[p_idx] += h1;
        dn1[p_idx] -= h1;
        let fd1 = (curve.to_ad_curve(&up1).unwrap().discount_factor(probe_t)
            - curve.to_ad_curve(&dn1).unwrap().discount_factor(probe_t))
            / (2.0 * h1);

        let mut up2 = params.clone();
        let mut dn2 = params.clone();
        up2[p_idx] += h2;
        dn2[p_idx] -= h2;
        let fd2 = (curve.to_ad_curve(&up2).unwrap().discount_factor(probe_t) - 2.0 * df_0
            + curve.to_ad_curve(&dn2).unwrap().discount_factor(probe_t))
            / (h2 * h2);
        let exact_d2 = df_0 * probe_phi[p_idx] * probe_phi[p_idx];

        assert!((df_dual.val - df_0).abs() < 1e-15);
        assert!((df_dual2.val - df_0).abs() < 1e-15);
        assert!((df_tape.val - df_0).abs() < 1e-15);
        assert!((df_dual.d[0] - df_dual2.d1[0]).abs() < 1e-15);
        assert!((tape_grad - df_dual2.d1[0]).abs() < 1e-15);
        assert!((df_dual2.d2[0][0] - exact_d2).abs() < 1e-15);
        assert!((df_dual2.d1[0] - fd1).abs() < 1e-10);
        assert!((df_dual2.d2[0][0] - fd2).abs() < 1e-7);
    }

    // 6. Exact FOMC jump and quarter-end turn spike recovery via solver.
    let template = CompositeCurveTemplate::new(
        "USD_SOFR_TRUE",
        ref_date,
        DayCounter::Act365Fixed,
        t_max,
        interior_knots,
    )
    .with_meeting_times(meeting_times.clone())
    .with_turn_windows(turn_windows.clone());

    let true_curves = vec![curve.clone()];
    let mut instruments = Vec::new();
    // Pre-first-meeting deposit + 3 FOMC meeting FRAs + 4 quarter-end turn swaps + 7 OIS swaps = 15 instruments for 15 params.
    let dep = CompositeInstrumentSpec::Deposit {
        curve_idx: 0,
        start_t: 0.0,
        end_t: 0.08,
        accrual: 0.08,
        quote: 0.0,
    };
    instruments.push(dep.with_quote(dep.implied_quote(&true_curves)));

    for &(s_t, e_t) in &[(0.12, 0.22), (0.25, 0.35), (0.38, 0.48)] {
        let fra = CompositeInstrumentSpec::MeetingStepFra {
            curve_idx: 0,
            start_t: s_t,
            end_t: e_t,
            accrual: e_t - s_t,
            quote: 0.0,
        };
        instruments.push(fra.with_quote(fra.implied_quote(&true_curves)));
    }
    for w in &turn_windows {
        let tfs = CompositeInstrumentSpec::TurnForwardSwap {
            curve_idx: 0,
            start_t: w.start,
            end_t: w.end,
            accrual: w.end - w.start,
            quote: 0.0,
        };
        instruments.push(tfs.with_quote(tfs.implied_quote(&true_curves)));
    }
    for &mat in &[0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0] {
        let (times, accruals) = regular_schedule(mat, 2);
        let ois = CompositeInstrumentSpec::OisSwap {
            curve_idx: 0,
            payment_times: times,
            accruals,
            quote: 0.0,
        };
        instruments.push(ois.with_quote(ois.implied_quote(&true_curves)));
    }

    let stage = MultiCurveStageSpec::new(
        "USD_SOFR",
        vec![StageCurveEntry::new(0, template)],
        instruments.clone(),
    );
    let solved =
        solve_chained_multicurve_system(&[stage], &GlobalCurveSolverConfig::default()).unwrap();
    assert!(solved.max_optimality_inf_norm < 1e-13);
    assert!(solved.max_exact_stage_residual < 1e-13);

    let fit_curve = &solved.curves[0];
    for (got, want) in fit_curve.meeting_steps().iter().zip(&meeting_steps) {
        assert!((got - want).abs() < 1e-13, "FOMC step {got} != {want}");
    }
    for (got, want) in fit_curve.turn_spikes().iter().zip(&turn_spikes) {
        assert!((got - want).abs() < 1e-12, "turn spike {got} != {want}");
    }
    for inst in &instruments {
        let res = inst.residual_with_quote(&solved.curves, inst.quote());
        assert!(res.abs() < 1e-13, "repricing residual {res}");
    }
}

#[test]
fn chained_usd_sofr_eur_estr_fx_and_mtm_const_xccy_repricing() {
    let ref_date = Date::from_ymd(2026, 1, 2).unwrap();
    let dc = DayCounter::Act365Fixed;

    // Stage 0: USD SOFR (curve 0) with 3 FOMC meetings + 4 quarter-end turns + cubic B-spline (r=4 -> m_b=7; total 14 params).
    let usd_turns = vec![
        TurnWindowSpec::new(0.24, 0.245),
        TurnWindowSpec::new(0.49, 0.495),
        TurnWindowSpec::new(0.74, 0.745),
        TurnWindowSpec::new(0.99, 1.000),
    ];
    let usd_tmpl = CompositeCurveTemplate::new(
        "USD_SOFR",
        ref_date,
        dc.clone(),
        10.0,
        vec![1.5, 3.0, 5.0, 7.0],
    )
    .with_meeting_times(vec![0.12, 0.28, 0.42])
    .with_turn_windows(usd_turns.clone());

    let mut usd_insts = vec![
        CompositeInstrumentSpec::Deposit {
            curve_idx: 0,
            start_t: 0.0,
            end_t: 0.08,
            accrual: 0.08,
            quote: 0.0435,
        },
        CompositeInstrumentSpec::MeetingStepFra {
            curve_idx: 0,
            start_t: 0.12,
            end_t: 0.22,
            accrual: 0.10,
            quote: 0.0410,
        },
        CompositeInstrumentSpec::MeetingStepFra {
            curve_idx: 0,
            start_t: 0.28,
            end_t: 0.38,
            accrual: 0.10,
            quote: 0.0385,
        },
        CompositeInstrumentSpec::MeetingStepFra {
            curve_idx: 0,
            start_t: 0.42,
            end_t: 0.48,
            accrual: 0.06,
            quote: 0.0360,
        },
    ];
    for (w, &q) in usd_turns.iter().zip(&[0.0450, 0.0415, 0.0395, 0.0465]) {
        usd_insts.push(CompositeInstrumentSpec::TurnForwardSwap {
            curve_idx: 0,
            start_t: w.start,
            end_t: w.end,
            accrual: w.end - w.start,
            quote: q,
        });
    }
    for &(mat, q) in &[
        (1.0, 0.0380),
        (2.0, 0.0365),
        (3.0, 0.0360),
        (5.0, 0.0372),
        (7.0, 0.0384),
        (10.0, 0.0395),
    ] {
        let (times, accruals) = regular_schedule(mat, 2);
        usd_insts.push(CompositeInstrumentSpec::OisSwap {
            curve_idx: 0,
            payment_times: times,
            accruals,
            quote: q,
        });
    }
    assert_eq!(usd_insts.len(), usd_tmpl.num_params());

    // Stage 1: EUR ESTR (curve 1, 7 params) + EURIBOR 6M (curve 2, 5 params) + EUR:USD CSA (curve 3, 6 params).
    let eur_estr_tmpl =
        CompositeCurveTemplate::new("EUR_ESTR", ref_date, dc.clone(), 10.0, vec![2.0, 5.0])
            .with_meeting_times(vec![0.15, 0.32]);
    let eur_ibor_tmpl =
        CompositeCurveTemplate::new("EUR_IBOR_6M", ref_date, dc.clone(), 10.0, vec![2.0, 5.0]);
    let eur_csa_tmpl =
        CompositeCurveTemplate::new("EUR_USD_CSA", ref_date, dc, 10.0, vec![1.0, 3.0, 6.0]);

    let mut eur_insts = vec![
        CompositeInstrumentSpec::Deposit {
            curve_idx: 1,
            start_t: 0.0,
            end_t: 0.10,
            accrual: 0.10,
            quote: 0.0275,
        },
        CompositeInstrumentSpec::MeetingStepFra {
            curve_idx: 1,
            start_t: 0.15,
            end_t: 0.25,
            accrual: 0.10,
            quote: 0.0250,
        },
        CompositeInstrumentSpec::MeetingStepFra {
            curve_idx: 1,
            start_t: 0.32,
            end_t: 0.45,
            accrual: 0.13,
            quote: 0.0225,
        },
    ];
    for &(mat, q) in &[(1.0, 0.0235), (2.0, 0.0230), (5.0, 0.0245), (10.0, 0.0265)] {
        let (times, accruals) = regular_schedule(mat, 1);
        eur_insts.push(CompositeInstrumentSpec::OisSwap {
            curve_idx: 1,
            payment_times: times,
            accruals,
            quote: q,
        });
    }

    // EURIBOR 6M TenorIborSwaps discounted on EUR ESTR (curve 1).
    for &(mat, q) in &[
        (1.0, 0.0255),
        (2.0, 0.0252),
        (3.0, 0.0258),
        (5.0, 0.0270),
        (10.0, 0.0292),
    ] {
        let (fix_t, fix_a) = regular_schedule(mat, 1);
        let (flt_t, flt_a) = regular_schedule(mat, 2);
        eur_insts.push(CompositeInstrumentSpec::TenorIborSwap {
            disc_curve_idx: 1,
            proj_curve_idx: 2,
            fixed_times: fix_t,
            fixed_accruals: fix_a,
            float_times: flt_t,
            float_accruals: flt_a,
            quote: q,
        });
    }

    // Short-end EURUSD FX forward points + MtM-resetting and constant-notional XCCY basis swaps.
    let spot_eurusd = 1.0850;
    eur_insts.push(CompositeInstrumentSpec::FxForwardPoints {
        dom_disc_idx: 0,
        for_disc_idx: 3,
        spot_fx: spot_eurusd,
        maturity_t: 0.25,
        quote: 0.0046,
    });
    eur_insts.push(CompositeInstrumentSpec::FxForwardPoints {
        dom_disc_idx: 0,
        for_disc_idx: 3,
        spot_fx: spot_eurusd,
        maturity_t: 0.50,
        quote: 0.0091,
    });
    for &(mat, is_mtm, q) in &[
        (1.0, true, -0.0016),
        (2.0, true, -0.0019),
        (5.0, false, -0.0023),
        (10.0, false, -0.0026),
    ] {
        let (times, accruals) = regular_schedule(mat, 4);
        eur_insts.push(CompositeInstrumentSpec::XccyBasisSwap {
            dom_disc_idx: 0,
            dom_proj_idx: 0,
            for_disc_idx: 3,
            for_proj_idx: 1,
            payment_times: times,
            accruals,
            is_mtm_resetting: is_mtm,
            quote: q,
        });
    }

    let stage_usd = MultiCurveStageSpec::new(
        "USD_SOFR_STAGE",
        vec![StageCurveEntry::new(0, usd_tmpl)],
        usd_insts.clone(),
    );
    let stage_eur = MultiCurveStageSpec::new(
        "EUR_FX_XCCY_STAGE",
        vec![
            StageCurveEntry::new(1, eur_estr_tmpl),
            StageCurveEntry::new(2, eur_ibor_tmpl),
            StageCurveEntry::new(3, eur_csa_tmpl),
        ],
        eur_insts.clone(),
    );

    let cfg = GlobalCurveSolverConfig::default();
    let sys =
        solve_chained_multicurve_system(&[stage_usd.clone(), stage_eur.clone()], &cfg).unwrap();
    assert_eq!(sys.stage_execution_order, vec![0, 1]);
    assert!(
        sys.max_optimality_inf_norm < 1e-13,
        "max optimality norm = {:.3e}",
        sys.max_optimality_inf_norm
    );
    assert!(
        sys.max_exact_stage_residual < 1e-13,
        "max residual = {:.3e}",
        sys.max_exact_stage_residual
    );

    for inst in usd_insts.iter().chain(&eur_insts) {
        let err = inst.residual_with_quote(&sys.curves, inst.quote()).abs();
        assert!(err < 1e-13, "instrument repricing error {err:.3e} >= 1e-13");
    }

    // Verify 1-period MtM vs constant-notional equivalence and multi-period distinction under sloped basis.
    let (t_1p, a_1p) = regular_schedule(0.5, 2);
    let xccy_1p_const = CompositeInstrumentSpec::XccyBasisSwap {
        dom_disc_idx: 0,
        dom_proj_idx: 0,
        for_disc_idx: 3,
        for_proj_idx: 1,
        payment_times: t_1p.clone(),
        accruals: a_1p.clone(),
        is_mtm_resetting: false,
        quote: 0.0,
    };
    let xccy_1p_mtm = CompositeInstrumentSpec::XccyBasisSwap {
        dom_disc_idx: 0,
        dom_proj_idx: 0,
        for_disc_idx: 3,
        for_proj_idx: 1,
        payment_times: t_1p,
        accruals: a_1p,
        is_mtm_resetting: true,
        quote: 0.0,
    };
    assert!(
        (xccy_1p_const.implied_quote(&sys.curves) - xccy_1p_mtm.implied_quote(&sys.curves)).abs()
            < 1e-15
    );

    let (t_10y, a_10y) = regular_schedule(10.0, 4);
    let xccy_10y_const = CompositeInstrumentSpec::XccyBasisSwap {
        dom_disc_idx: 0,
        dom_proj_idx: 0,
        for_disc_idx: 3,
        for_proj_idx: 1,
        payment_times: t_10y.clone(),
        accruals: a_10y.clone(),
        is_mtm_resetting: false,
        quote: 0.0,
    };
    let xccy_10y_mtm = CompositeInstrumentSpec::XccyBasisSwap {
        dom_disc_idx: 0,
        dom_proj_idx: 0,
        for_disc_idx: 3,
        for_proj_idx: 1,
        payment_times: t_10y,
        accruals: a_10y,
        is_mtm_resetting: true,
        quote: 0.0,
    };
    assert!(
        (xccy_10y_const.implied_quote(&sys.curves) - xccy_10y_mtm.implied_quote(&sys.curves)).abs()
            > 1e-7,
        "10Y MtM vs constant-notional XCCY par basis should differ under non-flat FX/basis curves"
    );

    // Reverse stage slice order: automatic topological DAG inference must execute USD stage first.
    let sys_rev = solve_chained_multicurve_system(&[stage_eur, stage_usd], &cfg).unwrap();
    assert_eq!(sys_rev.stage_execution_order, vec![1, 0]);
    for c_idx in 0..4 {
        for &t in &[0.25, 1.0, 3.5, 8.0, 12.0] {
            assert!(
                (sys.curves[c_idx].discount_factor(t) - sys_rev.curves[c_idx].discount_factor(t))
                    .abs()
                    < 1e-14
            );
        }
    }
}

#[test]
fn overdetermined_roughness_penalized_fit_reduces_forward_curvature() {
    let ref_date = Date::from_ymd(2026, 1, 2).unwrap();
    let tmpl = CompositeCurveTemplate::new(
        "NOISY_USD_OIS",
        ref_date,
        DayCounter::Act365Fixed,
        10.0,
        vec![1.0, 2.0, 3.0, 5.0, 7.0], // m_b = 8 parameters
    );

    // 12 sawtooth-perturbed market swap quotes (overdetermined 12 > 8).
    let noisy_pillars = [
        (0.5, 0.0360),
        (1.0, 0.0388),
        (1.5, 0.0352),
        (2.0, 0.0395),
        (3.0, 0.0362),
        (4.0, 0.0402),
        (5.0, 0.0370),
        (6.0, 0.0408),
        (7.0, 0.0378),
        (8.0, 0.0412),
        (9.0, 0.0386),
        (10.0, 0.0415),
    ];
    let insts: Vec<CompositeInstrumentSpec> = noisy_pillars
        .iter()
        .map(|&(mat, q)| {
            let (times, accruals) = regular_schedule(mat, 2);
            CompositeInstrumentSpec::OisSwap {
                curve_idx: 0,
                payment_times: times,
                accruals,
                quote: q,
            }
        })
        .collect();

    let cfg = GlobalCurveSolverConfig::default();
    let mut prev_roughness = f64::INFINITY;
    for &lam in &[0.0, 1e-4, 1e-2, 1e-1] {
        let stage = MultiCurveStageSpec::new(
            "OVERDETERMINED_OIS",
            vec![StageCurveEntry::new(0, tmpl.clone())],
            insts.clone(),
        )
        .with_roughness_penalty(lam);
        let sys = solve_chained_multicurve_system(&[stage], &cfg).unwrap();
        assert!(
            sys.max_optimality_inf_norm < 1e-13,
            "lam={lam}: optimality norm {:.3e}",
            sys.max_optimality_inf_norm
        );
        let rough = sys.curves[0].forward_roughness_l2();
        assert!(
            rough < prev_roughness,
            "roughness did not decrease for lam={lam}: {rough} >= {prev_roughness}"
        );
        prev_roughness = rough;
    }

    // Verify large roughness reduction from unpenalized to lambda=0.1.
    let unpen = solve_chained_multicurve_system(
        &[MultiCurveStageSpec::new(
            "UNPEN",
            vec![StageCurveEntry::new(0, tmpl.clone())],
            insts.clone(),
        )],
        &cfg,
    )
    .unwrap()
    .curves[0]
        .forward_roughness_l2();
    assert!(prev_roughness < 0.05 * unpen);
}

fn build_cross_gamma_test_stages(
    quotes: &[f64],
    penalized_overdetermined: bool,
) -> Vec<MultiCurveStageSpec> {
    let ref_date = Date::from_ymd(2026, 1, 2).unwrap();
    let dc = DayCounter::Act365Fixed;

    // Curve 0: USD SOFR (interior knot 2.0 -> m_b=4, 1 FOMC step at 0.20, 1 turn [0.49, 0.50] -> 6 params).
    let usd_turn = TurnWindowSpec::new(0.49, 0.50);
    let usd_tmpl = CompositeCurveTemplate::new("USD_SOFR", ref_date, dc.clone(), 5.0, vec![2.0])
        .with_meeting_times(vec![0.20])
        .with_turn_windows(vec![usd_turn]);

    // Curve 1: EUR ESTR (m_b=3 params on [0, 5]).
    let eur_estr_tmpl = CompositeCurveTemplate::new("EUR_ESTR", ref_date, dc.clone(), 5.0, vec![]);
    // Curve 2: EURIBOR 6M (m_b=3 params on [0, 5]).
    let eur_ibor_tmpl = CompositeCurveTemplate::new("EUR_IBOR", ref_date, dc.clone(), 5.0, vec![]);
    // Curve 3: EUR:USD CSA (m_b=3 params on [0, 5]).
    let eur_csa_tmpl = CompositeCurveTemplate::new("EUR_CSA", ref_date, dc, 5.0, vec![]);

    let mut q_iter = quotes.iter().copied();
    let mut usd_insts = vec![
        CompositeInstrumentSpec::Deposit {
            curve_idx: 0,
            start_t: 0.0,
            end_t: 0.10,
            accrual: 0.10,
            quote: q_iter.next().unwrap(),
        },
        CompositeInstrumentSpec::MeetingStepFra {
            curve_idx: 0,
            start_t: 0.20,
            end_t: 0.35,
            accrual: 0.15,
            quote: q_iter.next().unwrap(),
        },
        CompositeInstrumentSpec::TurnForwardSwap {
            curve_idx: 0,
            start_t: usd_turn.start,
            end_t: usd_turn.end,
            accrual: usd_turn.end - usd_turn.start,
            quote: q_iter.next().unwrap(),
        },
    ];
    let usd_ois_mats: &[f64] = if penalized_overdetermined {
        &[1.0, 2.0, 3.5, 5.0]
    } else {
        &[1.0, 2.5, 5.0]
    };
    for &mat in usd_ois_mats {
        let (times, accruals) = regular_schedule(mat, 2);
        usd_insts.push(CompositeInstrumentSpec::OisSwap {
            curve_idx: 0,
            payment_times: times,
            accruals,
            quote: q_iter.next().unwrap(),
        });
    }

    let mut eur_insts = Vec::new();
    let estr_mats: &[f64] = if penalized_overdetermined {
        &[1.0, 2.0, 3.5, 5.0]
    } else {
        &[1.0, 2.5, 5.0]
    };
    for &mat in estr_mats {
        let (times, accruals) = regular_schedule(mat, 1);
        eur_insts.push(CompositeInstrumentSpec::OisSwap {
            curve_idx: 1,
            payment_times: times,
            accruals,
            quote: q_iter.next().unwrap(),
        });
    }
    for &mat in &[1.0, 2.5, 5.0] {
        let (fix_t, fix_a) = regular_schedule(mat, 1);
        let (flt_t, flt_a) = regular_schedule(mat, 2);
        eur_insts.push(CompositeInstrumentSpec::TenorIborSwap {
            disc_curve_idx: 1,
            proj_curve_idx: 2,
            fixed_times: fix_t,
            fixed_accruals: fix_a,
            float_times: flt_t,
            float_accruals: flt_a,
            quote: q_iter.next().unwrap(),
        });
    }
    eur_insts.push(CompositeInstrumentSpec::FxForwardPoints {
        dom_disc_idx: 0,
        for_disc_idx: 3,
        spot_fx: 1.0850,
        maturity_t: 0.5,
        quote: q_iter.next().unwrap(),
    });
    let (t_2y, a_2y) = regular_schedule(2.0, 2);
    eur_insts.push(CompositeInstrumentSpec::XccyBasisSwap {
        dom_disc_idx: 0,
        dom_proj_idx: 0,
        for_disc_idx: 3,
        for_proj_idx: 1,
        payment_times: t_2y,
        accruals: a_2y,
        is_mtm_resetting: true,
        quote: q_iter.next().unwrap(),
    });
    let (t_5y, a_5y) = regular_schedule(5.0, 2);
    eur_insts.push(CompositeInstrumentSpec::XccyBasisSwap {
        dom_disc_idx: 0,
        dom_proj_idx: 0,
        for_disc_idx: 3,
        for_proj_idx: 1,
        payment_times: t_5y,
        accruals: a_5y,
        is_mtm_resetting: false,
        quote: q_iter.next().unwrap(),
    });
    if penalized_overdetermined {
        let (t_3y, a_3y) = regular_schedule(3.0, 2);
        eur_insts.push(CompositeInstrumentSpec::XccyBasisSwap {
            dom_disc_idx: 0,
            dom_proj_idx: 0,
            for_disc_idx: 3,
            for_proj_idx: 1,
            payment_times: t_3y,
            accruals: a_3y,
            is_mtm_resetting: true,
            quote: q_iter.next().unwrap(),
        });
    }
    assert!(q_iter.next().is_none());

    let lam = if penalized_overdetermined { 2e-3 } else { 0.0 };
    vec![
        MultiCurveStageSpec::new(
            "USD_STAGE",
            vec![StageCurveEntry::new(0, usd_tmpl)],
            usd_insts,
        )
        .with_roughness_penalty(lam),
        MultiCurveStageSpec::new(
            "EUR_FX_XCCY_STAGE",
            vec![
                StageCurveEntry::new(1, eur_estr_tmpl),
                StageCurveEntry::new(2, eur_ibor_tmpl),
                StageCurveEntry::new(3, eur_csa_tmpl),
            ],
            eur_insts,
        )
        .with_roughness_penalty(lam),
    ]
}

fn nonlinear_multicurrency_portfolio<T: Real>(curves: &[CompositeDiscountCurve<T>]) -> T {
    let d_usd_2 = curves[0].discount_factor(2.0);
    let d_usd_5 = curves[0].discount_factor(4.5);
    let d_estr_3 = curves[1].discount_factor(3.0);
    let d_ibor_2 = curves[2].discount_factor(2.0);
    let d_ibor_4 = curves[2].discount_factor(4.0);
    let d_csa_2 = curves[3].discount_factor(2.0);
    let d_csa_5 = curves[3].discount_factor(4.5);

    // Sterbenz-centered deviations around reference discount levels combined with off-par linear
    // sensitivity (so adjoint lambda != 0 exercises 2nd-order constraint Hessians) and strong
    // intra-stage and cross-stage nonlinear curvature.
    let u_usd_2 = d_usd_2 - T::from_f64(0.928);
    let u_usd_5 = d_usd_5 - T::from_f64(0.843);
    let u_estr_3 = d_estr_3 - T::from_f64(0.928);
    let u_ibor = (d_ibor_2 - T::from_f64(0.948)) - (d_ibor_4 - T::from_f64(0.895));
    let u_csa_2 = d_csa_2 - T::from_f64(0.955);
    let u_csa_5 = d_csa_5 - T::from_f64(0.901);

    let off_par_linear = T::from_f64(0.004) * (u_usd_2 - u_estr_3 + u_ibor + u_csa_2 - u_csa_5);
    let cross_curvature = T::from_f64(0.12) * u_usd_5 * u_csa_5
        + T::from_f64(0.10) * u_usd_2 * (u_estr_3 + u_ibor)
        + T::from_f64(0.06) * (u_csa_2 * u_csa_2 + u_usd_2 * u_usd_2 * u_csa_5);
    off_par_linear + cross_curvature
}

fn assert_full_cross_gamma_against_central_fd(quotes: &[f64], penalized: bool) {
    let cfg = GlobalCurveSolverConfig::default();
    let base_stages = build_cross_gamma_test_stages(quotes, penalized);
    let base_sys = solve_chained_multicurve_system(&base_stages, &cfg).unwrap();
    assert!(base_sys.max_optimality_inf_norm < 1e-13);

    let (delta, gamma) = base_sys
        .portfolio_quote_delta_and_cross_gamma(nonlinear_multicurrency_portfolio)
        .unwrap();

    let eval_re_solved = |q_vec: &[f64]| -> f64 {
        let st = build_cross_gamma_test_stages(q_vec, penalized);
        let sys = solve_chained_multicurve_system(&st, &cfg).unwrap();
        nonlinear_multicurrency_portfolio(&sys.curves)
    };

    let m = quotes.len();
    assert_eq!(delta.len(), m);
    assert_eq!(gamma.len(), m);

    let p0 = eval_re_solved(quotes);
    let h = 1e-5;
    let mut p_plus = vec![0.0_f64; m];
    let mut p_minus = vec![0.0_f64; m];

    for a in 0..m {
        let mut q_up = quotes.to_vec();
        let mut q_dn = quotes.to_vec();
        q_up[a] += h;
        q_dn[a] -= h;
        p_plus[a] = eval_re_solved(&q_up);
        p_minus[a] = eval_re_solved(&q_dn);

        let fd_delta = (p_plus[a] - p_minus[a]) / (2.0 * h);
        let fd_gamma_aa = (p_plus[a] - 2.0 * p0 + p_minus[a]) / (h * h);

        assert!(
            (delta[a] - fd_delta).abs() < 1e-10,
            "penalized={penalized} delta[{a}]: ift={} fd={} diff={:.3e}",
            delta[a],
            fd_delta,
            (delta[a] - fd_delta).abs()
        );
        assert!(
            (gamma[a][a] - fd_gamma_aa).abs() < 1e-7,
            "penalized={penalized} gamma[{a}][{a}]: ift={} fd={} diff={:.3e}",
            gamma[a][a],
            fd_gamma_aa,
            (gamma[a][a] - fd_gamma_aa).abs()
        );
    }

    let mut max_cross_stage_gamma = 0.0_f64;
    let n_usd_quotes = base_stages[0].instruments.len();

    for a in 0..m {
        for b in (a + 1)..m {
            assert!((gamma[a][b] - gamma[b][a]).abs() < 1e-14);
            let mut q_pp = quotes.to_vec();
            let mut q_pm = quotes.to_vec();
            let mut q_mp = quotes.to_vec();
            let mut q_mm = quotes.to_vec();
            q_pp[a] += h;
            q_pp[b] += h;
            q_pm[a] += h;
            q_pm[b] -= h;
            q_mp[a] -= h;
            q_mp[b] += h;
            q_mm[a] -= h;
            q_mm[b] -= h;

            let fd_ab = (eval_re_solved(&q_pp) - eval_re_solved(&q_pm) - eval_re_solved(&q_mp)
                + eval_re_solved(&q_mm))
                / (4.0 * h * h);
            let diff = (gamma[a][b] - fd_ab).abs();
            assert!(
                diff < 1e-7,
                "penalized={penalized} gamma[{a}][{b}]: ift={} fd={} diff={diff:.3e}",
                gamma[a][b],
                fd_ab
            );
            if a < n_usd_quotes && b >= n_usd_quotes {
                max_cross_stage_gamma = max_cross_stage_gamma.max(gamma[a][b].abs());
            }
        }
    }

    assert!(
        max_cross_stage_gamma > 0.05,
        "expected non-trivial cross-stage USD OIS x EUR FX/XCCY Gamma, got {max_cross_stage_gamma:.3e}"
    );
}

#[test]
fn full_cross_gamma_oracle_matches_central_fd_unpenalized_and_penalized() {
    // (a) Exact-fit square 2-stage system (15 quotes: 6 USD + 9 EUR/FX/XCCY).
    let exact_quotes = vec![
        // USD SOFR: Deposit, FOMC FRA, Turn, OIS 1Y/2.5Y/5Y
        0.0430, 0.0405, 0.0455, 0.0385, 0.0370, 0.0380, // EUR ESTR OIS 1Y/2.5Y/5Y
        0.0250, 0.0240, 0.0255, // EURIBOR 6M IRS 1Y/2.5Y/5Y
        0.0270, 0.0265, 0.0280, // EURUSD 6M FX pts, 2Y MtM XCCY, 5Y Const XCCY
        0.0092, -0.0018, -0.0024,
    ];
    assert_full_cross_gamma_against_central_fd(&exact_quotes, false);

    // (b) Overdetermined roughness-penalized 2-stage system (lambda_pen > 0, 18 quotes > 15 params, r_k(z^*) != 0).
    let penalized_quotes = vec![
        // USD SOFR: Deposit, FOMC FRA, Turn, OIS 1Y/2Y/3.5Y/5Y (perturbed)
        0.0430, 0.0405, 0.0455, 0.0392, 0.0362, 0.0388, 0.0375,
        // EUR ESTR OIS 1Y/2Y/3.5Y/5Y (perturbed)
        0.0255, 0.0232, 0.0258, 0.0248, // EURIBOR 6M IRS 1Y/2.5Y/5Y
        0.0270, 0.0265, 0.0280,
        // EURUSD 6M FX pts, 2Y MtM XCCY, 5Y Const XCCY, 3Y MtM XCCY
        0.0092, -0.0017, -0.0025, -0.0020,
    ];
    assert_full_cross_gamma_against_central_fd(&penalized_quotes, true);
}

#[test]
fn failure_contracts_reject_unsorted_knots_invalid_turn_singular_and_cycle() {
    let ref_date = Date::from_ymd(2026, 1, 2).unwrap();
    let dc = DayCounter::Act365Fixed;
    let cfg = GlobalCurveSolverConfig::default();

    // 1. Unsorted, out-of-bounds, or duplicate B-spline knots.
    assert!(matches!(
        LogDfBSpline::try_new(10.0, &[3.0, 2.0], vec![0.0; 5]),
        Err(CompositeSolverError::InvalidKnots(_))
    ));
    assert!(matches!(
        LogDfBSpline::try_new(10.0, &[2.0, 2.0], vec![0.0; 5]),
        Err(CompositeSolverError::InvalidKnots(_))
    ));
    assert!(matches!(
        LogDfBSpline::try_new(10.0, &[0.0, 5.0], vec![0.0; 5]),
        Err(CompositeSolverError::InvalidKnots(_))
    ));
    assert!(matches!(
        LogDfBSpline::try_new(10.0, &[5.0, 10.0], vec![0.0; 5]),
        Err(CompositeSolverError::InvalidKnots(_))
    ));

    // 2. Invalid turn windows (end <= start, negative start, NaN).
    assert!(matches!(
        TurnWindowSpec::try_new(0.5, 0.5),
        Err(CompositeSolverError::InvalidTurnWindow { .. })
    ));
    assert!(matches!(
        TurnWindowSpec::try_new(0.6, 0.4),
        Err(CompositeSolverError::InvalidTurnWindow { .. })
    ));
    assert!(matches!(
        TurnWindowSpec::try_new(-0.1, 0.2),
        Err(CompositeSolverError::InvalidTurnWindow { .. })
    ));
    assert!(matches!(
        TurnWindowSpec::try_new(f64::NAN, 0.2),
        Err(CompositeSolverError::InvalidTurnWindow { .. })
    ));

    // 3. Singular stage (underdetermined without regularization, and duplicate instruments).
    let tmpl_3 = CompositeCurveTemplate::new("C0", ref_date, dc.clone(), 5.0, vec![]); // 3 params
    let (t1, a1) = regular_schedule(1.0, 1);
    let ois_1y = CompositeInstrumentSpec::OisSwap {
        curve_idx: 0,
        payment_times: t1,
        accruals: a1,
        quote: 0.03,
    };
    let underdetermined = MultiCurveStageSpec::new(
        "UNDERDETERMINED",
        vec![StageCurveEntry::new(0, tmpl_3.clone())],
        vec![ois_1y.clone(), ois_1y.clone()],
    );
    assert!(matches!(
        solve_chained_multicurve_system(&[underdetermined], &cfg),
        Err(CompositeSolverError::SingularSystem { .. })
    ));

    let (t2, a2) = regular_schedule(2.0, 1);
    let ois_2y = CompositeInstrumentSpec::OisSwap {
        curve_idx: 0,
        payment_times: t2,
        accruals: a2,
        quote: 0.032,
    };
    let duplicate_square = MultiCurveStageSpec::new(
        "DUPLICATE_SQUARE",
        vec![StageCurveEntry::new(0, tmpl_3.clone())],
        vec![ois_1y.clone(), ois_2y, ois_1y.clone()],
    );
    assert!(matches!(
        solve_chained_multicurve_system(&[duplicate_square], &cfg),
        Err(CompositeSolverError::SingularSystem { .. })
    ));

    // 4. Cyclic stage dependency (mutual cross-stage instrument reference + explicit depends_on_stages cycle).
    let tmpl_b = CompositeCurveTemplate::new("C1", ref_date, dc.clone(), 5.0, vec![]);
    let (t3, a3) = regular_schedule(3.0, 1);
    let (t5, a5) = regular_schedule(5.0, 1);
    let stage_a_cyclic = MultiCurveStageSpec::new(
        "STAGE_A",
        vec![StageCurveEntry::new(0, tmpl_3)],
        vec![
            ois_1y,
            CompositeInstrumentSpec::OisSwap {
                curve_idx: 0,
                payment_times: t3.clone(),
                accruals: a3.clone(),
                quote: 0.033,
            },
            CompositeInstrumentSpec::FxForwardPoints {
                dom_disc_idx: 0,
                for_disc_idx: 1, // references Stage B!
                spot_fx: 1.1,
                maturity_t: 1.0,
                quote: 0.005,
            },
        ],
    );
    let stage_b_cyclic = MultiCurveStageSpec::new(
        "STAGE_B",
        vec![StageCurveEntry::new(1, tmpl_b)],
        vec![
            CompositeInstrumentSpec::OisSwap {
                curve_idx: 1,
                payment_times: t3,
                accruals: a3,
                quote: 0.025,
            },
            CompositeInstrumentSpec::OisSwap {
                curve_idx: 1,
                payment_times: t5,
                accruals: a5,
                quote: 0.026,
            },
            CompositeInstrumentSpec::FxForwardPoints {
                dom_disc_idx: 0, // references Stage A!
                for_disc_idx: 1,
                spot_fx: 1.1,
                maturity_t: 2.0,
                quote: 0.010,
            },
        ],
    );
    assert!(matches!(
        solve_chained_multicurve_system(&[stage_a_cyclic, stage_b_cyclic], &cfg),
        Err(CompositeSolverError::CyclicStageDependency)
    ));

    // Explicit depends_on_stages cycle.
    let tmpl_x = CompositeCurveTemplate::new("X", ref_date, dc.clone(), 3.0, vec![]);
    let tmpl_y = CompositeCurveTemplate::new("Y", ref_date, dc, 3.0, vec![]);
    let make_three_ois = |c_idx: usize| -> Vec<CompositeInstrumentSpec> {
        [1.0, 2.0, 3.0]
            .into_iter()
            .map(|m| {
                let (ts, acs) = regular_schedule(m, 1);
                CompositeInstrumentSpec::OisSwap {
                    curve_idx: c_idx,
                    payment_times: ts,
                    accruals: acs,
                    quote: 0.03,
                }
            })
            .collect()
    };
    let s0 = MultiCurveStageSpec::new(
        "S0",
        vec![StageCurveEntry::new(0, tmpl_x)],
        make_three_ois(0),
    )
    .with_depends_on(vec![1]);
    let s1 = MultiCurveStageSpec::new(
        "S1",
        vec![StageCurveEntry::new(1, tmpl_y)],
        make_three_ois(1),
    )
    .with_depends_on(vec![0]);
    assert!(matches!(
        solve_chained_multicurve_system(&[s0, s1], &cfg),
        Err(CompositeSolverError::CyclicStageDependency)
    ));
}
