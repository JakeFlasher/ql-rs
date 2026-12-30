use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
use ql_scripting::*;

/// 4th-order central finite difference:
/// `(-f(x + 2h) + 8 f(x + h) - 8 f(x - h) + f(x - 2h)) / (12 h)`.
fn central_fd4(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

fn multi_ccy_test_program() -> ScriptDslProgram {
    let src = r#"
        var eur_acc = 0.02;
        var gbp_bonus = 1.5;

        event 0.5 {
            if (spot(0) >= 98.0 and (spot(1) >= 95.0 or not (spot(2) < 100.0))) {
                eur_acc = eur_acc + 0.002 * (spot(0) - 90.0) + 0.001 * spot(1);
                pay(12.0 + 0.15 * spot(0), 0.5);
                pay_ccy(18.0 + 0.10 * spot(1) + 10.0 * eur_acc, 1, 0.5);
            } else {
                eur_acc = eur_acc + 0.0005 * spot(1);
                pay_ccy(7.5 + 0.04 * spot(2), 1, 0.5);
            }
            pay_ccy(4.0 + 2.0 * barrier(spot(2), 101.0, 12.0), 2, 0.5);
            autocall(min(spot(0), spot(1)), 108.0, 20.0, 95.0 + 5.0 * eur_acc, 0.5);
        }

        event 1.0 {
            if (spot(1) >= 99.0) {
                pay(20.0 + 0.08 * (spot(0) + spot(1)), 1.0);
                pay_ccy(15.0 + 0.12 * smooth_step(spot(2), fixing(2, 0), 15.0) * spot(2), 2, 1.0);
            } else {
                pay_ccy(11.0 + 0.06 * max(spot(0), spot(1)), 1, 1.0);
                pay_ccy(gbp_bonus + 0.05 * spot(2), 2, 1.0);
            }
        }
    "#;
    parse_script_dsl(src).expect("multi-currency test script should parse")
}

#[test]
fn multi_currency_ssa_parity_vs_evaluate_compiled_dsl_path_and_sensitivities() {
    let prog = multi_ccy_test_program();
    let hw = 20.0;
    let rates = [0.045, 0.025, 0.038];
    let fx_spots = [1.0, 1.12, 1.27];

    // Existing single-currency API compatibility: lowering without MultiCurrencyLoweringEnv
    // must continue to reject currency_index != 0 with MultiCurrencyUnsupportedInSsa.
    assert_eq!(
        lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(hw, rates[0])),
        Err(ScriptDomainError::MultiCurrencyUnsupportedInSsa { currency_index: 1 })
    );

    let env_flat = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&rates, &fx_spots).unwrap();
    let compiled_flat =
        lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::new(hw, 0.0), &env_flat)
            .unwrap();
    let layout = compiled_flat
        .multi_currency
        .as_ref()
        .expect("multi-currency layout must be populated");
    assert_eq!(layout.num_currencies, 3);
    assert_eq!(layout.spot_slot_count, 6);
    assert!(layout.df_slots.len() >= 5);
    assert_eq!(layout.fx_slots.len(), 2);

    // Distinct log-linear discount-factor pillar curves matching the flat rates at t = 0.5, 1.0.
    let pillar_curves: Vec<CurrencyDiscountCurve> = rates
        .iter()
        .map(|&r| CurrencyDiscountCurve::LogLinearDfs {
            times: vec![0.25, 0.75, 1.5],
            dfs: vec![(-r * 0.25).exp(), (-r * 0.75).exp(), (-r * 1.5).exp()],
        })
        .collect();
    let env_curves =
        MultiCurrencyLoweringEnv::from_curves_and_static_fx(pillar_curves, &fx_spots).unwrap();
    let compiled_curves = lower_to_compiled_multi_asset(
        &prog,
        &ScriptLoweringConfig::new(hw, 0.0).with_multi_currency(env_curves),
    )
    .unwrap();

    let compiled_dsl = compile_dsl_fuzzy(&prog, hw, HistoricalFixings::default()).unwrap();

    // Test paths both strictly inside fuzzy transition bands and away from thresholds.
    let test_paths: [[f64; 6]; 4] = [
        [101.5, 97.2, 102.4, 104.1, 100.3, 99.6],
        [94.0, 92.5, 98.0, 96.2, 95.8, 105.0],
        [114.0, 111.5, 106.0, 109.0, 107.0, 103.5],
        [99.0, 99.0, 101.0, 101.0, 99.0, 101.0],
    ];

    for path in test_paths {
        let ref_f64 = evaluate_compiled_dsl_path(&compiled_dsl, &path, &rates, &fx_spots)
            .unwrap()
            .domestic_total;
        let ssa_flat_pv = compiled_flat.eval_multi_ccy_path(&path, None).unwrap();
        let ssa_curve_pv = compiled_curves.eval_multi_ccy_path(&path, None).unwrap();

        assert!(
            (ssa_flat_pv - ref_f64).abs() < 1e-13,
            "flat multi-ccy SSA mismatch: ssa={ssa_flat_pv} vs dsl={ref_f64}"
        );
        assert!(
            (ssa_curve_pv - ref_f64).abs() < 1e-13,
            "pillar-curve multi-ccy SSA mismatch: ssa={ssa_curve_pv} vs dsl={ref_f64}"
        );

        // Full 11-parameter Dual<11> reference wrt [6 spots, 3 discount rates, 2 foreign FX spots].
        let d_spots: [Dual<11>; 6] = std::array::from_fn(|i| Dual::variable(path[i], i));
        let d_rates: [Dual<11>; 3] = std::array::from_fn(|c| Dual::variable(rates[c], 6 + c));
        let d_fx = [
            Dual::from_value(1.0),
            Dual::variable(fx_spots[1], 9),
            Dual::variable(fx_spots[2], 10),
        ];
        let d_ref = evaluate_compiled_dsl_path(&compiled_dsl, &d_spots, &d_rates, &d_fx)
            .unwrap()
            .domestic_total;

        let aad = compiled_flat.eval_multi_ccy_path_aad(&path, None).unwrap();
        assert!((aad.pv - d_ref.val).abs() < 1e-13);
        for i in 0..6 {
            assert!(
                (aad.spot_grads[i] - d_ref.d[i]).abs() < 1e-13,
                "spot grad[{i}]: ssa={} vs dual={}",
                aad.spot_grads[i],
                d_ref.d[i]
            );
        }
        for c in 0..3 {
            assert!(
                (aad.zero_rate_grads[c] - d_ref.d[6 + c]).abs() < 1e-13,
                "zero_rate grad[{c}]: ssa={} vs dual={}",
                aad.zero_rate_grads[c],
                d_ref.d[6 + c]
            );
        }
        for c in 1..3 {
            assert!(
                (aad.fx_currency_grads[c] - d_ref.d[8 + c]).abs() < 1e-13,
                "fx grad[{c}]: ssa={} vs dual={}",
                aad.fx_currency_grads[c],
                d_ref.d[8 + c]
            );
        }

        // Verify direct DF slot sensitivities against 4th-order central FD without re-lowering.
        let base_inputs = compiled_flat.assemble_path_inputs(&path, None).unwrap();
        for (idx, df_slot) in layout.df_slots.iter().enumerate() {
            let fd = central_fd4(
                |v| {
                    let mut x = base_inputs.clone();
                    x[df_slot.slot] = v;
                    compiled_flat.eval_path(&x).unwrap()
                },
                base_inputs[df_slot.slot],
                1e-2,
            );
            assert!(
                (aad.df_grads[idx] - fd).abs() < 1e-11,
                "df_slot[{idx}] grad={} vs fd4={fd}",
                aad.df_grads[idx]
            );
        }
    }

    // Verify shifted curves/FX evaluation via assemble_path_inputs_with_env without re-lowering.
    let shifted_rates = [0.052, 0.019, 0.041];
    let shifted_fx = [1.0, 1.18, 1.31];
    let shifted_env =
        MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&shifted_rates, &shifted_fx).unwrap();
    let shifted_inputs = compiled_flat
        .assemble_path_inputs_with_env(&test_paths[0], &shifted_env, None)
        .unwrap();
    let shifted_ssa = compiled_flat.eval_path(&shifted_inputs).unwrap();
    let shifted_ref =
        evaluate_compiled_dsl_path(&compiled_dsl, &test_paths[0], &shifted_rates, &shifted_fx)
            .unwrap()
            .domestic_total;
    assert!((shifted_ssa - shifted_ref).abs() < 1e-13);

    // Verify pathwise FX with DomesticAtEventDate (both payment == event date and deferred payment).
    let deferred_src = r#"
        event 0.5 {
            pay_ccy(100.0 + 0.5 * spot(0), 1, 0.5);
            pay_ccy(50.0 + 0.25 * spot(0), 1, 1.0);
        }
        event 1.0 {
            pay(25.0 + 0.1 * spot(0), 1.0);
            pay_ccy(80.0 + 0.2 * spot(0), 1, 1.0);
        }
    "#;
    let deferred_prog = parse_script_dsl(deferred_src).unwrap();
    let pw_env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.04, 0.02], &[1.0, 1.10])
        .unwrap()
        .with_pathwise_fx(1)
        .unwrap()
        .with_pathwise_fx_discounting(PathwiseFxDiscounting::DomesticAtEventDate);
    let pw_compiled = lower_to_compiled_multi_currency(
        &deferred_prog,
        &ScriptLoweringConfig::new(5.0, 0.0),
        &pw_env,
    )
    .unwrap();

    let s = [102.0, 106.0];
    let fx_path = [1.14, 1.19]; // EUR/USD at t = 0.5 and t = 1.0
    let pw_aad = pw_compiled
        .eval_multi_ccy_path_aad(&s, Some(&fx_path))
        .unwrap();
    let df0_05 = (-0.04_f64 * 0.5).exp();
    let df0_10 = (-0.04_f64 * 1.0).exp();
    let df1_05 = (-0.02_f64 * 0.5).exp();
    let df1_10 = (-0.02_f64 * 1.0).exp();
    let expected_pw = (100.0 + 0.5 * s[0]) * fx_path[0] * df0_05
        + (50.0 + 0.25 * s[0]) * fx_path[0] * df0_05 * (df1_10 / df1_05)
        + (25.0 + 0.1 * s[1]) * df0_10
        + (80.0 + 0.2 * s[1]) * fx_path[1] * df0_10;
    assert!((pw_aad.pv - expected_pw).abs() < 1e-13);

    // Check zero-rate sensitivity of deferred foreign leg against 4th-order central FD.
    for ccy in 0..2 {
        let fd_r = central_fd4(
            |r_shift| {
                let mut r_vec = [0.04, 0.02];
                r_vec[ccy] = r_shift;
                let e = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&r_vec, &[1.0, 1.10])
                    .unwrap()
                    .with_pathwise_fx(1)
                    .unwrap();
                let inp = pw_compiled
                    .assemble_path_inputs_with_env(&s, &e, Some(&fx_path))
                    .unwrap();
                pw_compiled.eval_path(&inp).unwrap()
            },
            if ccy == 0 { 0.04 } else { 0.02 },
            1e-3,
        );
        assert!(
            (pw_aad.zero_rate_grads[ccy] - fd_r).abs() < 1e-10,
            "pathwise deferred zero_rate_grad[{ccy}]={} vs fd4={fd_r}",
            pw_aad.zero_rate_grads[ccy]
        );
    }

    // Verify ForeignCurveDirect pathwise FX convention and eval_multi_ccy_soa_aad unpacking.
    let fcd_env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.04, 0.02], &[1.0, 1.10])
        .unwrap()
        .with_pathwise_fx(1)
        .unwrap()
        .with_pathwise_fx_discounting(PathwiseFxDiscounting::ForeignCurveDirect);
    let fcd_compiled = lower_to_compiled_multi_currency(
        &deferred_prog,
        &ScriptLoweringConfig::new(5.0, 0.0),
        &fcd_env,
    )
    .unwrap();
    let fcd_pv = fcd_compiled
        .eval_multi_ccy_path(&s, Some(&fx_path))
        .unwrap();
    let expected_fcd = (100.0 + 0.5 * s[0]) * df1_05 * fx_path[0]
        + (50.0 + 0.25 * s[0]) * df1_10 * fx_path[0]
        + (25.0 + 0.1 * s[1]) * df0_10
        + (80.0 + 0.2 * s[1]) * df1_10 * fx_path[1];
    assert!((fcd_pv - expected_fcd).abs() < 1e-13);

    // Verify eval_multi_ccy_soa_aad unpacks zero_rate_grads and fx_currency_grads identically to eval_multi_ccy_path_aad.
    let soa_s0 = [101.5, 94.0, 114.0];
    let soa_s1 = [97.2, 92.5, 111.5];
    let soa_s2 = [102.4, 98.0, 106.0];
    let soa_s3 = [104.1, 96.2, 109.0];
    let soa_s4 = [100.3, 95.8, 107.0];
    let soa_s5 = [99.6, 105.0, 103.5];
    let soa_res = compiled_flat
        .eval_multi_ccy_soa_aad(
            &[&soa_s0, &soa_s1, &soa_s2, &soa_s3, &soa_s4, &soa_s5],
            None,
        )
        .unwrap();
    for (p, path) in test_paths[..3].iter().enumerate() {
        let single = compiled_flat.eval_multi_ccy_path_aad(path, None).unwrap();
        assert!((soa_res.pvs[p] - single.pv).abs() < 1e-13);
        for c in 0..3 {
            assert!((soa_res.zero_rate_grads[c][p] - single.zero_rate_grads[c]).abs() < 1e-13);
            assert!((soa_res.fx_currency_grads[c][p] - single.fx_currency_grads[c]).abs() < 1e-13);
        }
    }

    // Insufficient currency count in MultiCurrencyLoweringEnv must fail cleanly.
    let short_env =
        MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.04, 0.02], &[1.0, 1.12]).unwrap();
    assert!(matches!(
        lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::new(hw, 0.0), &short_env),
        Err(ScriptDomainError::InvalidEvaluationInput(_))
    ));
}

#[test]
fn repricing_requires_compatible_fx_bindings() {
    let prog = parse_script_dsl("event 1 { pay_ccy(100, 1, 1); }").unwrap();
    let spot = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.05, 0.01], &[1., 1.2]).unwrap();
    let pathwise = spot.clone().with_pathwise_fx(1).unwrap();
    let direct = pathwise
        .clone()
        .with_pathwise_fx_discounting(PathwiseFxDiscounting::ForeignCurveDirect);
    for (original, changed) in [(&spot, &pathwise), (&pathwise, &spot), (&pathwise, &direct)] {
        let script =
            lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::default(), original)
                .unwrap();
        assert!(
            script
                .assemble_path_inputs_with_env(&[100.], changed, None)
                .is_err()
        );
        assert!(
            script
                .assemble_soa_inputs_with_env(&[&[100.; 9]], changed, None)
                .is_err()
        );
    }
}

#[test]
fn omitted_unit_fx_requires_recompilation_if_the_binding_changes() {
    let prog = parse_script_dsl("event 1 { pay(100, 1); }").unwrap();
    let base = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.], &[1.]).unwrap();
    let changed = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.], &[1.5]).unwrap();
    let compile = |env| {
        lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::default(), env).unwrap()
    };
    let script = compile(&base);
    assert_eq!(script.eval_multi_ccy_path(&[100.], None).unwrap(), 100.);
    assert_eq!(
        compile(&changed)
            .eval_multi_ccy_path(&[100.], None)
            .unwrap(),
        150.
    );
    for env in [changed, base.with_pathwise_fx(0).unwrap()] {
        assert!(
            script
                .assemble_path_inputs_with_env(&[100.], &env, None)
                .is_err()
        );
        assert!(
            script
                .assemble_soa_inputs_with_env(&[&[100.; 9]], &env, None)
                .is_err()
        );
    }
}

#[test]
fn structured_aad_rejects_unrepresentable_rate_and_fx_totals() {
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0., 0.], &[1., 0.1])
        .unwrap()
        .with_pathwise_fx(1)
        .unwrap();
    for source in [
        "event 2 { pay(spot(0), 2); }",
        "event 1 { pay_ccy(spot(0), 1, 1); } event 2 { pay_ccy(spot(0), 1, 2); }",
    ] {
        let prog = parse_script_dsl(source).unwrap();
        let script =
            lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::default(), &env)
                .unwrap();
        let path = vec![1e308; script.num_spot_slots()];
        assert!(script.eval_multi_ccy_path(&path, None).unwrap().is_finite());
        assert!(script.eval_multi_ccy_path_aad(&path, None).is_err());
        let slices = vec![&[1e308; 9][..]; path.len()];
        assert!(script.eval_multi_ccy_soa_aad(&slices, None).is_err());
    }
}

#[test]
fn finite_path_and_gradient_means_survive_overflowing_sums() {
    let prog = parse_script_dsl("event 1 { pay(spot(0), 1); }").unwrap();
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.], &[1.]).unwrap();
    let script =
        lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::default(), &env).unwrap();
    for n in [2, 8, 17] {
        let spots = vec![1e308; n];
        let result = script.eval_multi_ccy_soa_aad(&[&spots], None).unwrap();
        assert_eq!(result.mean_pv, 1e308);
        let dfs = vec![1.; n];
        let raw = script.eval_f64x8_aad_mean(&[&spots, &dfs]).unwrap();
        assert_eq!(raw.mean_pv, 1e308);
        assert_eq!(raw.mean_slot_grads, [1., 1e308]);
    }
    let signed = [1e308, 1e308, -1e308, -1e308, 1e-200];
    let result = script.eval_multi_ccy_soa_aad(&[&signed], None).unwrap();
    assert_eq!(result.mean_pv, signed[4] / 5.);
}

#[test]
fn finite_rate_gradient_survives_an_overflowing_discount_derivative() {
    let prog = parse_script_dsl("event 2 { pay(spot(0), 2); }").unwrap();
    let env = MultiCurrencyLoweringEnv::from_curves_and_static_fx(
        vec![CurrencyDiscountCurve::LogLinearDfs {
            times: vec![2.],
            dfs: vec![1e308],
        }],
        &[1.],
    )
    .unwrap();
    let script =
        lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::default(), &env).unwrap();
    let path = script.eval_multi_ccy_path_aad(&[1e-308], None).unwrap();
    assert_eq!(path.zero_rate_grads[0], -2. * path.pv);
    let batch = script
        .eval_multi_ccy_soa_aad(&[&[1e-308; 9]], None)
        .unwrap();
    assert_eq!(batch.zero_rate_grads[0], [path.zero_rate_grads[0]; 9]);
}

#[test]
fn amc_means_and_adjoint_totals_must_be_finite() {
    let prog = parse_script_dsl("event 1 { pay(spot(0), 1); }").unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    let mode = AmcAadMode::FrozenPolicyDanskin;
    let large = [1e308; 2];
    let slots = [&[2.; 2][..]];
    let basis = [1.; 2];
    let totals =
        script.eval_amc_lsmc_aad_with_adjoints(&slots, &[0.; 2], &basis, 1, 1., &large, mode);
    assert!(matches!(totals, Err(ScriptingCompileError::NonFinite(_))));
    let step = script
        .eval_amc_lsmc_aad(&slots, &large, &basis, 1, 1., mode)
        .unwrap();
    assert_eq!(step.mean_value, large[0]);
    let first = [&large[..]];
    let dates = [&first, &slots].map(|slot_slices| BermudanExerciseSlice {
        script: &script,
        slot_slices,
        basis_phi: &basis,
        n_basis: 1,
    });
    let book = eval_bermudan_lsmc_aad(&dates, 1., 0., mode).unwrap();
    assert_eq!(book.mean_value, large[0]);
}

#[test]
fn malformed_currency_slots_return_errors_before_unpacking_adjoints() {
    let prog = parse_script_dsl("event 1 { pay_ccy(100, 1, 1); }").unwrap();
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.05, 0.01], &[1., 1.2]).unwrap();
    let script =
        lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::default(), &env).unwrap();
    for mutate in [
        |l: &mut MultiCurrencySlotLayout| l.df_slots[0].currency_index = 2,
        |l: &mut MultiCurrencySlotLayout| l.fx_slots[0].slot = 0,
        |l: &mut MultiCurrencySlotLayout| l.fx_slot_offset = usize::MAX,
        |l: &mut MultiCurrencySlotLayout| l.spot_slot_count = usize::MAX,
    ] {
        let mut bad = script.clone();
        mutate(bad.multi_currency.as_mut().unwrap());
        assert!(bad.eval_multi_ccy_path_aad(&[100.], None).is_err());
        assert!(bad.eval_multi_ccy_soa_aad(&[&[100.; 9]], None).is_err());
    }
}

#[test]
fn eval_f64x8_aad_matches_scalar_eval_soa_aad_across_all_tail_sizes() {
    let prog = multi_ccy_test_program();
    let hw = 20.0;
    let rates = [0.045, 0.025, 0.038];
    let fx_spots = [1.0, 1.12, 1.27];
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&rates, &fx_spots)
        .unwrap()
        .with_pathwise_fx(2)
        .unwrap();
    let compiled =
        lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::new(hw, 0.0), &env).unwrap();
    let layout = compiled.multi_currency.as_ref().unwrap();
    assert_eq!(layout.fx_slots.len(), 3); // 1 static EUR + 2 pathwise GBP events

    // Also include a single-currency guarded-division script to verify Div opcode SIMD AAD parity.
    let div_prog = parse_script_dsl(
        r#"
        event 1.0 {
            if (spot(0) >= 110.0) {
                pay(100.0 / (spot(0) - 95.0), 1.0);
            } else {
                pay(max(spot(0) - 90.0, 0.0), 1.0);
            }
        }
        "#,
    )
    .unwrap();
    let div_compiled =
        lower_to_compiled_multi_asset(&div_prog, &ScriptLoweringConfig::new(4.0, 0.03)).unwrap();

    for n_paths in [1usize, 7, 8, 9, 17, 64] {
        let mut spot_data = vec![vec![0.0; n_paths]; 6];
        for p in 0..n_paths {
            let t = p as f64;
            // Include tie-breaking case (spot(0) == spot(1)) on p % 7 == 0 and varied fuzzy bands.
            let s0 = 96.0 + 18.0 * ((t * 0.37).sin() * 0.5 + 0.5);
            let s1 = if p % 7 == 0 {
                s0
            } else {
                93.0 + 20.0 * ((t * 0.61 + 1.0).cos() * 0.5 + 0.5)
            };
            let s2 = 95.0 + 16.0 * ((t * 0.29 + 0.4).sin() * 0.5 + 0.5);
            spot_data[0][p] = s0;
            spot_data[1][p] = s1;
            spot_data[2][p] = s2;
            spot_data[3][p] = s0 * (0.94 + 0.14 * ((t * 0.43).cos() * 0.5 + 0.5));
            spot_data[4][p] = s1 * (0.92 + 0.16 * ((t * 0.53).sin() * 0.5 + 0.5));
            spot_data[5][p] = s2 * (0.95 + 0.12 * ((t * 0.71).cos() * 0.5 + 0.5));
        }
        let spot_refs: Vec<&[f64]> = spot_data.iter().map(Vec::as_slice).collect();

        // Pathwise FX slices matching layout.fx_slots order (EUR static, GBP event 0, GBP event 1).
        let fx_eur = vec![fx_spots[1]; n_paths];
        let fx_gbp_0: Vec<f64> = (0..n_paths)
            .map(|p| 1.22 + 0.12 * ((p as f64 * 0.31).sin() * 0.5 + 0.5))
            .collect();
        let fx_gbp_1: Vec<f64> = (0..n_paths)
            .map(|p| 1.20 + 0.15 * ((p as f64 * 0.47).cos() * 0.5 + 0.5))
            .collect();
        let fx_refs = [fx_eur.as_slice(), fx_gbp_0.as_slice(), fx_gbp_1.as_slice()];

        let full_inputs = compiled
            .assemble_soa_inputs(&spot_refs, Some(&fx_refs))
            .unwrap();
        let full_refs: Vec<&[f64]> = full_inputs.iter().map(Vec::as_slice).collect();

        let (scalar_pvs, scalar_grads) = compiled.eval_soa_aad(&full_refs).unwrap();
        let (simd_pvs, simd_grads) = compiled.eval_f64x8_aad(&full_refs).unwrap();
        let total_slots = compiled.num_slots();

        assert_eq!(simd_pvs.len(), n_paths);
        assert_eq!(simd_grads.len(), total_slots);
        for p in 0..n_paths {
            assert!(
                (simd_pvs[p] - scalar_pvs[p]).abs() < 1e-13,
                "n_paths={n_paths} path={p}: simd_pv={} vs scalar_pv={}",
                simd_pvs[p],
                scalar_pvs[p]
            );
            for s in 0..total_slots {
                assert!(
                    (simd_grads[s][p] - scalar_grads[s][p]).abs() < 1e-13,
                    "n_paths={n_paths} path={p} slot={s}: simd_g={} vs scalar_g={}",
                    simd_grads[s][p],
                    scalar_grads[s][p]
                );
            }
        }

        // Verify deterministic row-major SIMD mean reduction parity and repeatability.
        let summary_a = compiled.eval_f64x8_aad_mean(&full_refs).unwrap();
        let summary_b = compiled.eval_f64x8_aad_mean(&full_refs).unwrap();
        assert_eq!(summary_a, summary_b);
        let ref_mean_pv = scalar_pvs.iter().sum::<f64>() / (n_paths as f64);
        assert!((summary_a.mean_pv - ref_mean_pv).abs() < 1e-13);
        for s in 0..total_slots {
            let ref_mean_g = scalar_grads[s].iter().sum::<f64>() / (n_paths as f64);
            assert!(
                (summary_a.mean_slot_grads[s] - ref_mean_g).abs() < 1e-13,
                "n_paths={n_paths} slot={s}: mean_g={} vs ref={ref_mean_g}",
                summary_a.mean_slot_grads[s]
            );
        }

        // Verify weighted upstream adjoint SIMD sweep parity.
        let weights: Vec<f64> = (0..n_paths)
            .map(|p| 0.5 + ((p as f64) + 1.0) / (n_paths as f64))
            .collect();
        let (w_pvs, w_grads) = compiled
            .eval_f64x8_aad_with_adjoints(&full_refs, &weights)
            .unwrap();
        for p in 0..n_paths {
            assert!((w_pvs[p] - scalar_pvs[p]).abs() < 1e-13);
            for s in 0..total_slots {
                let expected = weights[p] * scalar_grads[s][p];
                assert!((w_grads[s][p] - expected).abs() < 1e-13);
            }
        }

        // Verify guarded-division script SIMD AAD parity across all n_paths including tail lanes.
        let div_spots: Vec<f64> = (0..n_paths)
            .map(|p| 95.0 + 25.0 * (p as f64) / (n_paths.max(2) as f64))
            .collect();
        let (d_sc_pvs, d_sc_grads) = div_compiled.eval_soa_aad(&[&div_spots]).unwrap();
        let (d_sm_pvs, d_sm_grads) = div_compiled.eval_f64x8_aad(&[&div_spots]).unwrap();
        for p in 0..n_paths {
            assert!((d_sm_pvs[p] - d_sc_pvs[p]).abs() < 1e-13);
            assert!((d_sm_grads[0][p] - d_sc_grads[0][p]).abs() < 1e-13);
        }
    }
}

/// Deterministic Box-Muller normal variates for reproducible Bermudan MC paths.
fn deterministic_normals(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut next_u01 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    };
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let u1 = next_u01().clamp(1e-12, 1.0 - 1e-12);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < count {
            out.push(r * theta.sin());
        }
    }
    out
}

/// Centered quadratic 2-asset polynomial basis
/// `phi(x0, x1) = [1, x0, x1, x0^2, x0*x1, x1^2]` with `x_a = (S_a - center) / scale`,
/// returning `(phi, d_phi_d_s0, d_phi_d_s1)`.
fn build_two_asset_quad_basis(
    s0: &[f64],
    s1: &[f64],
    center: f64,
    scale: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = s0.len();
    let k = 6usize;
    let inv = 1.0 / scale;
    let mut phi = Vec::with_capacity(n * k);
    let mut dphi_ds0 = Vec::with_capacity(n * k);
    let mut dphi_ds1 = Vec::with_capacity(n * k);
    for i in 0..n {
        let x0 = (s0[i] - center) * inv;
        let x1 = (s1[i] - center) * inv;
        phi.extend_from_slice(&[1.0, x0, x1, x0 * x0, x0 * x1, x1 * x1]);
        dphi_ds0.extend_from_slice(&[0.0, inv, 0.0, 2.0 * x0 * inv, x1 * inv, 0.0]);
        dphi_ds1.extend_from_slice(&[0.0, 0.0, inv, 0.0, x0 * inv, 2.0 * x1 * inv]);
    }
    (phi, dphi_ds0, dphi_ds1)
}

#[test]
fn eval_amc_lsmc_aad_full_regression_vjp_and_frozen_danskin_vs_4th_order_fd_bermudan_worst_of() {
    // Multi-currency 2-asset Bermudan worst-of put (EUR payoff converted to USD):
    // - Exercise at t1 = 0.5: pay_ccy(max(100 - min(spot(0), spot(1)), 0), 1, 0.5)
    // - Continuation at t2 = 1.0 (with path-dependent fixing(0, 0) from t1):
    //   pay_ccy(max(100 - min(spot(0), spot(1)), 0) + 0.05 * max(spot(0) - fixing(0, 0), 0), 1, 1.0)
    let ex_prog = parse_script_dsl(
        r#"
        event 0.5 {
            pay_ccy(max(100.0 - min(spot(0), spot(1)), 0.0), 1, 0.5);
        }
        "#,
    )
    .unwrap();
    let cont_prog = parse_script_dsl(
        r#"
        var dummy = 0.0;
        event 0.5 {
            dummy = spot(0) + spot(1);
        }
        event 1.0 {
            pay_ccy(max(100.0 - min(spot(0), spot(1)), 0.0) + 0.05 * max(spot(0) - fixing(0, 0), 0.0), 1, 1.0);
        }
        "#,
    )
    .unwrap();

    let hw = 4.5;
    let ridge = 1e-4;
    let rates = [0.04, 0.025];
    let fx_spots = [1.0, 1.15];
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&rates, &fx_spots).unwrap();

    let ex_script =
        lower_to_compiled_multi_currency(&ex_prog, &ScriptLoweringConfig::new(hw, 0.0), &env)
            .unwrap();
    let cont_script =
        lower_to_compiled_multi_currency(&cont_prog, &ScriptLoweringConfig::new(hw, 0.0), &env)
            .unwrap();

    // Non-multiple-of-8 path count (37 = 4 * 8 + 5) to exercise SIMD tail lanes inside LSMC too.
    let n_paths = 37usize;
    let normals = deterministic_normals(n_paths * 4, 0x5EED_B3A7_CAFE_1234);
    let rho = 0.45_f64;
    let sqrt_1m_rho2 = (1.0 - rho * rho).sqrt();
    let sig0 = 0.24_f64;
    let sig1 = 0.28_f64;
    let r_dom = rates[0];
    let dt1 = 0.5_f64;
    let dt2 = 0.5_f64;

    // Precompute GBM multiplicative path factors g_a(t) = S_a(t) / S_a(0) so bumps to S_a(0)
    // scale S_a(t1) and S_a(t2) smoothly without crossing kinks.
    let mut g0_t1 = Vec::with_capacity(n_paths);
    let mut g1_t1 = Vec::with_capacity(n_paths);
    let mut g0_t2 = Vec::with_capacity(n_paths);
    let mut g1_t2 = Vec::with_capacity(n_paths);
    for p in 0..n_paths {
        let z0_1 = normals[4 * p];
        let z1_1 = rho * z0_1 + sqrt_1m_rho2 * normals[4 * p + 1];
        let z0_2 = normals[4 * p + 2];
        let z1_2 = rho * z0_2 + sqrt_1m_rho2 * normals[4 * p + 3];
        let f0_1 = ((r_dom - 0.5 * sig0 * sig0) * dt1 + sig0 * dt1.sqrt() * z0_1).exp();
        let f1_1 = ((r_dom - 0.5 * sig1 * sig1) * dt1 + sig1 * dt1.sqrt() * z1_1).exp();
        let f0_2 = f0_1 * ((r_dom - 0.5 * sig0 * sig0) * dt2 + sig0 * dt2.sqrt() * z0_2).exp();
        let f1_2 = f1_1 * ((r_dom - 0.5 * sig1 * sig1) * dt2 + sig1 * dt2.sqrt() * z1_2).exp();
        g0_t1.push(f0_1);
        g1_t1.push(f1_1);
        g0_t2.push(f0_2);
        g1_t2.push(f1_2);
    }

    let s0_init = 96.0_f64;
    let s1_init = 98.5_f64;
    let df_t1_init = (-rates[1] * 0.5).exp();
    let df_t2_init = (-rates[1] * 1.0).exp();
    let fx_init = fx_spots[1];

    // Helper to build all slot buffers and basis matrix from market parameters
    // (s0_0, s1_0, df_t1, df_t2, fx_eur).
    let build_inputs = |s0_0: f64, s1_0: f64, df_t1: f64, df_t2: f64, fx: f64| {
        let s0_1: Vec<f64> = g0_t1.iter().map(|&g| s0_0 * g).collect();
        let s1_1: Vec<f64> = g1_t1.iter().map(|&g| s1_0 * g).collect();
        let s0_2: Vec<f64> = g0_t2.iter().map(|&g| s0_0 * g).collect();
        let s1_2: Vec<f64> = g1_t2.iter().map(|&g| s1_0 * g).collect();
        let (phi, dphi_ds0, dphi_ds1) = build_two_asset_quad_basis(&s0_1, &s1_1, 100.0, 25.0);
        // ex_script slots: [s0_t1, s1_t1, df(1, 0.5), fx(1)]
        let ex_slots = vec![
            s0_1.clone(),
            s1_1.clone(),
            vec![df_t1; n_paths],
            vec![fx; n_paths],
        ];
        // cont_script slots: [s0_t1, s1_t1, s0_t2, s1_t2, df(1, 1.0), fx(1)]
        let cont_slots = vec![
            s0_1,
            s1_1,
            s0_2,
            s1_2,
            vec![df_t2; n_paths],
            vec![fx; n_paths],
        ];
        (ex_slots, cont_slots, phi, dphi_ds0, dphi_ds1)
    };

    let (ex_slots, cont_slots, phi, dphi_ds0, dphi_ds1) =
        build_inputs(s0_init, s1_init, df_t1_init, df_t2_init, fx_init);
    let ex_refs: Vec<&[f64]> = ex_slots.iter().map(Vec::as_slice).collect();
    let cont_refs: Vec<&[f64]> = cont_slots.iter().map(Vec::as_slice).collect();
    let intrinsic = ex_script.eval_f64x8(&ex_refs).unwrap();

    // 1. Run eval_amc_lsmc_aad in BOTH FullRegressionVjp and FrozenPolicyDanskin modes.
    let res_full = cont_script
        .eval_amc_lsmc_aad(
            &cont_refs,
            &intrinsic,
            &phi,
            6,
            ridge,
            AmcAadMode::FullRegressionVjp,
        )
        .unwrap();
    let res_danskin = cont_script
        .eval_amc_lsmc_aad(
            &cont_refs,
            &intrinsic,
            &phi,
            6,
            ridge,
            AmcAadMode::FrozenPolicyDanskin,
        )
        .unwrap();

    assert!((res_full.mean_value - res_danskin.mean_value).abs() < 1e-15);
    assert!(
        res_full.d_basis_phi.iter().any(|&v| v.abs() > 1e-6),
        "FullRegressionVjp must exercise active fuzzy-boundary regression VJP"
    );
    assert!(
        res_danskin.d_basis_phi.iter().all(|&v| v == 0.0),
        "FrozenPolicyDanskin must hold regression policy fixed (zero basis adjoint)"
    );

    // Combine exercise-leg, continuation-leg, and basis adjoints into total market sensitivities.
    let total_market_grads = |res: &AmcLsmcAadResult| -> [f64; 5] {
        let (_, ex_d_slots) = ex_script
            .eval_f64x8_aad_with_adjoints(&ex_refs, &res.d_intrinsic)
            .unwrap();
        let mut d_s0 = 0.0;
        let mut d_s1 = 0.0;
        for p in 0..n_paths {
            let mut basis_ds0 = 0.0;
            let mut basis_ds1 = 0.0;
            for j in 0..6 {
                let bp = res.d_basis_phi[p * 6 + j];
                basis_ds0 += bp * dphi_ds0[p * 6 + j];
                basis_ds1 += bp * dphi_ds1[p * 6 + j];
            }
            d_s0 += (ex_d_slots[0][p] + res.d_slots[0][p] + basis_ds0) * g0_t1[p]
                + res.d_slots[2][p] * g0_t2[p];
            d_s1 += (ex_d_slots[1][p] + res.d_slots[1][p] + basis_ds1) * g1_t1[p]
                + res.d_slots[3][p] * g1_t2[p];
        }
        let d_df1 = simd_sum_f64(&ex_d_slots[2]);
        let d_df2 = res.d_slots_total[4];
        let d_fx = simd_sum_f64(&ex_d_slots[3]) + res.d_slots_total[5];
        [d_s0, d_s1, d_df1, d_df2, d_fx]
    };

    let aad_full = total_market_grads(&res_full);
    let aad_danskin = total_market_grads(&res_danskin);

    // Exact Dual<5> verification of FullRegressionVjp through generic SSA + generic LSMC step.
    let gen_f64_vals = eval_amc_lsmc_step_generic(
        &intrinsic,
        &res_full.continuation_realized,
        &phi,
        6,
        ridge,
        hw,
    )
    .unwrap();
    for p in 0..n_paths {
        assert!(
            (gen_f64_vals[p] - res_full.values[p]).abs() < 1e-13,
            "path {p}: gen_f64={} vs res_full={} (diff={:e})",
            gen_f64_vals[p],
            res_full.values[p],
            (gen_f64_vals[p] - res_full.values[p]).abs()
        );
    }
    let d_params: [Dual<5>; 5] = [
        Dual::variable(s0_init, 0),
        Dual::variable(s1_init, 1),
        Dual::variable(df_t1_init, 2),
        Dual::variable(df_t2_init, 3),
        Dual::variable(fx_init, 4),
    ];
    let mut d_h = Vec::with_capacity(n_paths);
    let mut d_y = Vec::with_capacity(n_paths);
    let mut d_phi = Vec::with_capacity(n_paths * 6);
    for p in 0..n_paths {
        let s0_1 = d_params[0] * g0_t1[p];
        let s1_1 = d_params[1] * g1_t1[p];
        let s0_2 = d_params[0] * g0_t2[p];
        let s1_2 = d_params[1] * g1_t2[p];
        d_h.push(
            ex_script
                .eval_path_generic(&[s0_1, s1_1, d_params[2], d_params[4]])
                .unwrap(),
        );
        d_y.push(
            cont_script
                .eval_path_generic(&[s0_1, s1_1, s0_2, s1_2, d_params[3], d_params[4]])
                .unwrap(),
        );
        let inv = 1.0 / 25.0;
        let x0 = (s0_1 - 100.0) * inv;
        let x1 = (s1_1 - 100.0) * inv;
        d_phi.extend_from_slice(&[Dual::one(), x0, x1, x0 * x0, x0 * x1, x1 * x1]);
    }
    let d_vals = eval_amc_lsmc_step_generic(&d_h, &d_y, &d_phi, 6, ridge, hw).unwrap();
    let d_mean = d_vals.into_iter().fold(Dual::zero(), |a, b| a + b) / (n_paths as f64);
    assert!(
        (d_mean.val - res_full.mean_value).abs() < 1e-13,
        "d_mean={} vs res_full={}",
        d_mean.val,
        res_full.mean_value
    );
    for idx in 0..5 {
        assert!(
            (aad_full[idx] - d_mean.d[idx]).abs() < 1e-13,
            "FullRegressionVjp vs Dual<5> param[{idx}]: aad={} vs dual={}",
            aad_full[idx],
            d_mean.d[idx]
        );
    }

    // Primal evaluator for FullRegressionVjp (re-fits regression and exercise weights on every bump).
    let eval_full_primal = |p: [f64; 5]| -> f64 {
        let (ex_s, cont_s, phi_p, _, _) = build_inputs(p[0], p[1], p[2], p[3], p[4]);
        let ex_r: Vec<&[f64]> = ex_s.iter().map(Vec::as_slice).collect();
        let cont_r: Vec<&[f64]> = cont_s.iter().map(Vec::as_slice).collect();
        let h_vec = ex_script.eval_f64x8(&ex_r).unwrap();
        let y_vec = cont_script.eval_f64x8(&cont_r).unwrap();
        let step = amc_lsmc_step_forward(&h_vec, &y_vec, &phi_p, 6, ridge, hw).unwrap();
        simd_sum_f64(&step.values) / (n_paths as f64)
    };

    // Primal evaluator for FrozenPolicyDanskin (holds base exercise weights fixed across bumps).
    let frozen_w = res_danskin.exercise_weights.clone();
    let eval_frozen_primal = |p: [f64; 5]| -> f64 {
        let (ex_s, cont_s, _, _, _) = build_inputs(p[0], p[1], p[2], p[3], p[4]);
        let ex_r: Vec<&[f64]> = ex_s.iter().map(Vec::as_slice).collect();
        let cont_r: Vec<&[f64]> = cont_s.iter().map(Vec::as_slice).collect();
        let h_vec = ex_script.eval_f64x8(&ex_r).unwrap();
        let y_vec = cont_script.eval_f64x8(&cont_r).unwrap();
        let vals: Vec<f64> = (0..n_paths)
            .map(|i| frozen_w[i] * h_vec[i] + (1.0 - frozen_w[i]) * y_vec[i])
            .collect();
        simd_sum_f64(&vals) / (n_paths as f64)
    };

    let base_params = [s0_init, s1_init, df_t1_init, df_t2_init, fx_init];
    let steps = [1e-3, 1e-3, 1e-4, 1e-4, 1e-3];
    for idx in 0..5 {
        let fd_full = central_fd4(
            |v| {
                let mut p = base_params;
                p[idx] = v;
                eval_full_primal(p)
            },
            base_params[idx],
            steps[idx],
        );
        let fd_frozen = central_fd4(
            |v| {
                let mut p = base_params;
                p[idx] = v;
                eval_frozen_primal(p)
            },
            base_params[idx],
            steps[idx],
        );
        assert!(
            (aad_full[idx] - fd_full).abs() < 1e-10,
            "FullRegressionVjp param[{idx}]: aad={} vs fd4={fd_full}",
            aad_full[idx]
        );
        assert!(
            (aad_danskin[idx] - fd_frozen).abs() < 1e-10,
            "FrozenPolicyDanskin param[{idx}]: aad={} vs fd4={fd_frozen}",
            aad_danskin[idx]
        );
    }

    // Verify per-path continuation spot sensitivity d_slots[2][p] in FullRegressionVjp against FD4
    // (validating cross-path regression_vjp feedback on individual paths!).
    for &probe_path in &[0usize, 7, 17, 36] {
        let fd_path = central_fd4(
            |v| {
                let mut cs = cont_slots.clone();
                cs[2][probe_path] = v;
                let cr: Vec<&[f64]> = cs.iter().map(Vec::as_slice).collect();
                let y = cont_script.eval_f64x8(&cr).unwrap();
                let step = amc_lsmc_step_forward(&intrinsic, &y, &phi, 6, ridge, hw).unwrap();
                simd_sum_f64(&step.values) / (n_paths as f64)
            },
            cont_slots[2][probe_path],
            1e-3,
        );
        assert!(
            (res_full.d_slots[2][probe_path] - fd_path).abs() < 1e-10,
            "path {probe_path} d_slots[2]: aad={} vs fd4={fd_path}",
            res_full.d_slots[2][probe_path]
        );
    }

    // 2. Crisp Bermudan (half_width = 0.0): FrozenPolicyDanskin matches UN-FROZEN 4th-order FD!
    let ex_crisp =
        lower_to_compiled_multi_currency(&ex_prog, &ScriptLoweringConfig::new(0.0, 0.0), &env)
            .unwrap();
    let cont_crisp =
        lower_to_compiled_multi_currency(&cont_prog, &ScriptLoweringConfig::new(0.0, 0.0), &env)
            .unwrap();
    let crisp_res = cont_crisp
        .eval_amc_lsmc_aad(
            &cont_refs,
            &intrinsic,
            &phi,
            6,
            ridge,
            AmcAadMode::FrozenPolicyDanskin,
        )
        .unwrap();
    let (_, crisp_ex_d) = ex_crisp
        .eval_f64x8_aad_with_adjoints(&ex_refs, &crisp_res.d_intrinsic)
        .unwrap();
    let crisp_d_s0: f64 = (0..n_paths)
        .map(|p| {
            (crisp_ex_d[0][p] + crisp_res.d_slots[0][p]) * g0_t1[p]
                + crisp_res.d_slots[2][p] * g0_t2[p]
        })
        .sum();
    let crisp_d_df2 = crisp_res.d_slots_total[4];
    let eval_crisp_unfrozen = |s0_val: f64, df2_val: f64| -> f64 {
        let (ex_s, cont_s, phi_p, _, _) =
            build_inputs(s0_val, s1_init, df_t1_init, df2_val, fx_init);
        let ex_r: Vec<&[f64]> = ex_s.iter().map(Vec::as_slice).collect();
        let cont_r: Vec<&[f64]> = cont_s.iter().map(Vec::as_slice).collect();
        let h_v = ex_crisp.eval_f64x8(&ex_r).unwrap();
        let y_v = cont_crisp.eval_f64x8(&cont_r).unwrap();
        let step = amc_lsmc_step_forward(&h_v, &y_v, &phi_p, 6, ridge, 0.0).unwrap();
        simd_sum_f64(&step.values) / (n_paths as f64)
    };
    let fd_crisp_s0 = central_fd4(|v| eval_crisp_unfrozen(v, df_t2_init), s0_init, 1e-3);
    let fd_crisp_df2 = central_fd4(|v| eval_crisp_unfrozen(s0_init, v), df_t2_init, 1e-3);
    assert!(
        (crisp_d_s0 - fd_crisp_s0).abs() < 1e-10,
        "crisp Danskin d_s0={crisp_d_s0} vs unfrozen fd4={fd_crisp_s0}"
    );
    assert!(
        (crisp_d_df2 - fd_crisp_df2).abs() < 1e-10,
        "crisp Danskin d_df2={crisp_d_df2} vs unfrozen fd4={fd_crisp_df2}"
    );

    // 3. Multi-date (3-date) Bermudan worst-of put via eval_bermudan_lsmc_aad vs 4th-order FD.
    let berm3_scripts: Vec<CompiledMultiAssetScript> = [0.33_f64, 0.67, 1.0]
        .iter()
        .map(|&t| {
            let p = parse_script_dsl(&format!(
                "event {t} {{ pay(max(100.0 - min(spot(0), spot(1)), 0.0), {t}); }}"
            ))
            .unwrap();
            let e = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.03], &[1.0]).unwrap();
            lower_to_compiled_multi_currency(&p, &ScriptLoweringConfig::new(hw, 0.0), &e).unwrap()
        })
        .collect();

    let n3 = 25usize;
    let z3 = deterministic_normals(n3 * 6, 0xABCD_1234_9876_5432);
    let dt3 = 1.0 / 3.0;
    let mut factors3 = vec![vec![vec![0.0; n3]; 2]; 3];
    for p in 0..n3 {
        let mut f0 = 1.0;
        let mut f1 = 1.0;
        for d in 0..3 {
            let z0 = z3[6 * p + 2 * d];
            let z1 = rho * z0 + sqrt_1m_rho2 * z3[6 * p + 2 * d + 1];
            f0 *= ((0.03 - 0.5 * sig0 * sig0) * dt3 + sig0 * dt3.sqrt() * z0).exp();
            f1 *= ((0.03 - 0.5 * sig1 * sig1) * dt3 + sig1 * dt3.sqrt() * z1).exp();
            factors3[d][0][p] = f0;
            factors3[d][1][p] = f1;
        }
    }
    let dfs3 = [
        (-0.03_f64 * 0.33).exp(),
        (-0.03_f64 * 0.67).exp(),
        (-0.03_f64 * 1.0).exp(),
    ];

    let run_berm3 = |s0_0: f64, s1_0: f64, dfs: [f64; 3], mode: AmcAadMode| {
        let mut slot_vecs: Vec<Vec<Vec<f64>>> = Vec::with_capacity(3);
        let mut phis = Vec::with_capacity(3);
        let mut dphis_0 = Vec::with_capacity(2);
        let mut dphis_1 = Vec::with_capacity(2);
        for d in 0..3 {
            let s0_d: Vec<f64> = factors3[d][0].iter().map(|&g| s0_0 * g).collect();
            let s1_d: Vec<f64> = factors3[d][1].iter().map(|&g| s1_0 * g).collect();
            if d < 2 {
                let (phi_d, dp0, dp1) = build_two_asset_quad_basis(&s0_d, &s1_d, 100.0, 25.0);
                phis.push(phi_d);
                dphis_0.push(dp0);
                dphis_1.push(dp1);
            } else {
                phis.push(Vec::new());
            }
            slot_vecs.push(vec![s0_d, s1_d, vec![dfs[d]; n3]]);
        }
        let slot_refs: Vec<Vec<&[f64]>> = slot_vecs
            .iter()
            .map(|v| v.iter().map(Vec::as_slice).collect())
            .collect();
        let slices: Vec<BermudanExerciseSlice<'_>> = (0..3)
            .map(|d| BermudanExerciseSlice {
                script: &berm3_scripts[d],
                slot_slices: &slot_refs[d],
                basis_phi: &phis[d],
                n_basis: if d < 2 { 6 } else { 0 },
            })
            .collect();
        let res = eval_bermudan_lsmc_aad(&slices, ridge, hw, mode).unwrap();
        let mut d_s0 = 0.0;
        let mut d_s1 = 0.0;
        for d in 0..3 {
            for p in 0..n3 {
                let mut b0 = 0.0;
                let mut b1 = 0.0;
                if d < 2 {
                    for j in 0..6 {
                        let bp = res.d_basis_phi_by_date[d][p * 6 + j];
                        b0 += bp * dphis_0[d][p * 6 + j];
                        b1 += bp * dphis_1[d][p * 6 + j];
                    }
                }
                d_s0 += (res.d_slots_by_date[d][0][p] + b0) * factors3[d][0][p];
                d_s1 += (res.d_slots_by_date[d][1][p] + b1) * factors3[d][1][p];
            }
        }
        (
            res.mean_value,
            d_s0,
            d_s1,
            [
                res.d_slots_total_by_date[0][2],
                res.d_slots_total_by_date[1][2],
                res.d_slots_total_by_date[2][2],
            ],
        )
    };

    let (_, b3_ds0, b3_ds1, b3_ddfs) = run_berm3(95.0, 97.0, dfs3, AmcAadMode::FullRegressionVjp);
    let fd_b3_s0 = central_fd4(
        |v| run_berm3(v, 97.0, dfs3, AmcAadMode::FullRegressionVjp).0,
        95.0,
        1e-3,
    );
    let fd_b3_s1 = central_fd4(
        |v| run_berm3(95.0, v, dfs3, AmcAadMode::FullRegressionVjp).0,
        97.0,
        1e-3,
    );
    assert!(
        (b3_ds0 - fd_b3_s0).abs() < 1e-10,
        "3-date Bermudan FullRegressionVjp d_s0={b3_ds0} vs fd4={fd_b3_s0}"
    );
    assert!(
        (b3_ds1 - fd_b3_s1).abs() < 1e-10,
        "3-date Bermudan FullRegressionVjp d_s1={b3_ds1} vs fd4={fd_b3_s1}"
    );
    for d in 0..3 {
        let fd_df = central_fd4(
            |v| {
                let mut df_mod = dfs3;
                df_mod[d] = v;
                run_berm3(95.0, 97.0, df_mod, AmcAadMode::FullRegressionVjp).0
            },
            dfs3[d],
            1e-4,
        );
        assert!(
            (b3_ddfs[d] - fd_df).abs() < 1e-10,
            "3-date Bermudan FullRegressionVjp d_df[{d}]={} vs fd4={fd_df}",
            b3_ddfs[d]
        );
    }

    // Also verify 3-date Bermudan FrozenPolicyDanskin vs 4th-order central FD (frozen weights).
    let (b3_val_d, b3_d_s0, b3_d_s1, b3_d_dfs) =
        run_berm3(95.0, 97.0, dfs3, AmcAadMode::FrozenPolicyDanskin);
    assert!(
        (b3_val_d - run_berm3(95.0, 97.0, dfs3, AmcAadMode::FullRegressionVjp).0).abs() < 1e-15
    );

    // Extract base exercise weights for the 3-date frozen-policy FD4 reference.
    let mut base_w3: Vec<Vec<f64>> = Vec::with_capacity(2);
    {
        let mut slot_vecs: Vec<Vec<Vec<f64>>> = Vec::with_capacity(3);
        let mut phis = Vec::with_capacity(3);
        for d in 0..3 {
            let s0_d: Vec<f64> = factors3[d][0].iter().map(|&g| 95.0 * g).collect();
            let s1_d: Vec<f64> = factors3[d][1].iter().map(|&g| 97.0 * g).collect();
            if d < 2 {
                phis.push(build_two_asset_quad_basis(&s0_d, &s1_d, 100.0, 25.0).0);
            } else {
                phis.push(Vec::new());
            }
            slot_vecs.push(vec![s0_d, s1_d, vec![dfs3[d]; n3]]);
        }
        let slot_refs: Vec<Vec<&[f64]>> = slot_vecs
            .iter()
            .map(|v| v.iter().map(Vec::as_slice).collect())
            .collect();
        let slices: Vec<BermudanExerciseSlice<'_>> = (0..3)
            .map(|d| BermudanExerciseSlice {
                script: &berm3_scripts[d],
                slot_slices: &slot_refs[d],
                basis_phi: &phis[d],
                n_basis: if d < 2 { 6 } else { 0 },
            })
            .collect();
        let base_res =
            eval_bermudan_lsmc_aad(&slices, ridge, hw, AmcAadMode::FrozenPolicyDanskin).unwrap();
        for step in base_res.steps {
            base_w3.push(step.exercise_weights);
        }
    }
    let eval_berm3_frozen = |s0_0: f64, s1_0: f64, dfs: [f64; 3]| -> f64 {
        let mut hs = Vec::with_capacity(3);
        for d in 0..3 {
            let s0_d: Vec<f64> = factors3[d][0].iter().map(|&g| s0_0 * g).collect();
            let s1_d: Vec<f64> = factors3[d][1].iter().map(|&g| s1_0 * g).collect();
            let df_d = vec![dfs[d]; n3];
            hs.push(berm3_scripts[d].eval_f64x8(&[&s0_d, &s1_d, &df_d]).unwrap());
        }
        let mut v = hs[2].clone();
        for d in (0..2).rev() {
            for p in 0..n3 {
                let w = base_w3[d][p];
                v[p] = w * hs[d][p] + (1.0 - w) * v[p];
            }
        }
        simd_sum_f64(&v) / (n3 as f64)
    };
    let fd_b3d_s0 = central_fd4(|v| eval_berm3_frozen(v, 97.0, dfs3), 95.0, 1e-3);
    let fd_b3d_s1 = central_fd4(|v| eval_berm3_frozen(95.0, v, dfs3), 97.0, 1e-3);
    assert!((b3_d_s0 - fd_b3d_s0).abs() < 1e-10);
    assert!((b3_d_s1 - fd_b3d_s1).abs() < 1e-10);
    for d in 0..3 {
        let fd_df = central_fd4(
            |v| {
                let mut df_mod = dfs3;
                df_mod[d] = v;
                eval_berm3_frozen(95.0, 97.0, df_mod)
            },
            dfs3[d],
            1e-3,
        );
        assert!((b3_d_dfs[d] - fd_df).abs() < 1e-10);
    }
}

#[test]
fn generic_real_bridges_match_vjp_and_rollback_tape_on_err() {
    // 1. Generic <T: Real> LSMC bridge matches FullRegressionVjp exactly and rolls back on singular matrix.
    let n = 10usize;
    let k = 3usize;
    let hw = 3.0;
    let ridge = 1e-3;
    let h: Vec<f64> = (0..n).map(|i| 2.0 + 0.7 * (i as f64)).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 5.5 - 0.3 * (i as f64) + 0.12 * ((i as f64) - 4.0).powi(2))
        .collect();
    let mut phi = Vec::with_capacity(n * k);
    for i in 0..n {
        let x = (i as f64) / 10.0;
        phi.extend_from_slice(&[1.0, x, x * x]);
    }

    let step = amc_lsmc_step_forward(&h, &y, &phi, k, ridge, hw).unwrap();
    let bar_v = vec![1.0 / (n as f64); n];
    let vjp = amc_lsmc_step_vjp(
        &h,
        &y,
        &phi,
        k,
        ridge,
        hw,
        &step,
        &bar_v,
        AmcAadMode::FullRegressionVjp,
    )
    .unwrap();

    let guard = TapeScope::guard();
    let (tv_h, tv_y, tv_phi) = TapeScope::with_active(|t| {
        let th: Vec<TapeVar<f64>> = h.iter().map(|&v| t.input(v)).collect();
        let ty: Vec<TapeVar<f64>> = y.iter().map(|&v| t.input(v)).collect();
        let tp: Vec<TapeVar<f64>> = phi.iter().map(|&v| t.input(v)).collect();
        (th, ty, tp)
    });
    let snap = TapeScope::with_active(|t| (t.ops.len(), t.mark));

    // Singular basis matrix (duplicate columns + ridge = 0.0) must fail and roll back active tape!
    let mut bad_phi = Vec::with_capacity(n * 2);
    for i in 0..n {
        bad_phi.push(tv_phi[i * k]);
        bad_phi.push(tv_phi[i * k]);
    }
    let err = eval_amc_lsmc_step_generic(&tv_h, &tv_y, &bad_phi, 2, 0.0, hw).unwrap_err();
    assert!(matches!(
        err,
        ScriptDomainError::CompileError(ScriptingCompileError::SingularRegression)
    ));
    assert_eq!(
        TapeScope::with_active(|t| (t.ops.len(), t.mark)),
        snap,
        "failed generic LSMC must roll back ArenaTape to pre-call snapshot"
    );

    // Valid call on the same tape must match FullRegressionVjp to < 1e-13.
    let tv_vals = eval_amc_lsmc_step_generic(&tv_h, &tv_y, &tv_phi, k, ridge, hw).unwrap();
    let mut mean_tv = TapeVar::zero();
    for v in tv_vals {
        mean_tv += v;
    }
    mean_tv = mean_tv / (n as f64);
    let adj = TapeScope::gradient_from(mean_tv);
    for i in 0..n {
        assert!((adj.gradient(tv_h[i]) - vjp.bar_intrinsic[i]).abs() < 1e-13);
        assert!((adj.gradient(tv_y[i]) - vjp.bar_continuation[i]).abs() < 1e-13);
        for j in 0..k {
            assert!((adj.gradient(tv_phi[i * k + j]) - vjp.bar_basis_phi[i * k + j]).abs() < 1e-13);
        }
    }
    let mut tape: ArenaTape<f64> = guard.stop().expect("active tape");
    tape.clear();

    // 2. CompiledMultiAssetScript::eval_path_generic rolls back ArenaTape on div-by-zero
    // and produces exact Dual2 second-order sensitivities on multi-currency scripts.
    let div_prog =
        parse_script_dsl("event 1.0 { pay_ccy(100.0 / (spot(0) - 100.0), 1, 1.0); }").unwrap();
    let env =
        MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.03, 0.02], &[1.0, 1.15]).unwrap();
    let compiled =
        lower_to_compiled_multi_currency(&div_prog, &ScriptLoweringConfig::new(2.0, 0.0), &env)
            .unwrap();

    let guard2 = TapeScope::guard_with_hessian();
    let (t_bad, t_ok, t_df, t_fx) = TapeScope::with_active(|t| {
        (
            t.input(100.0),
            t.input(105.0),
            t.input((-0.02_f64).exp()),
            t.input(1.15),
        )
    });
    let snap2 = TapeScope::with_active(|t| (t.ops.len(), t.mark));
    assert!(compiled.eval_path_generic(&[t_bad, t_df, t_fx]).is_err());
    assert_eq!(
        TapeScope::with_active(|t| (t.ops.len(), t.mark)),
        snap2,
        "failed eval_path_generic must roll back ArenaTape"
    );

    let ok_out = compiled.eval_path_generic(&[t_ok, t_df, t_fx]).unwrap();
    let mut tape2 = guard2.stop().expect("active tape");
    let (val, grad, hess) = tape2.value_grad_and_hessian(&ok_out, &[t_ok, t_df, t_fx]);
    tape2.clear();

    let d2 = [
        Dual2::<3>::variable(105.0, 0),
        Dual2::<3>::variable((-0.02_f64).exp(), 1),
        Dual2::<3>::variable(1.15, 2),
    ];
    let expected_d2 = compiled.eval_path_generic(&d2).unwrap();
    assert!((val - expected_d2.val).abs() < 1e-13);
    for i in 0..3 {
        assert!((grad[i] - expected_d2.d1[i]).abs() < 1e-13);
        for j in 0..3 {
            assert!((hess[i][j] - expected_d2.d2[i][j]).abs() < 1e-13);
        }
    }
}

#[test]
fn inactive_branch_divisions_match_dsl_reference_across_all_evaluators() {
    let hw = 2.0;

    // 1. Variable assigned inside a guarded branch (spot(0) = 0.0, -5.0, 10.0, 15.0).
    let var_prog = parse_script_dsl(
        r#"
        var d = 1.0;
        event 1.0 {
            if (spot(0) >= 10.0) {
                d = spot(0);
                pay(100.0 / d, 1.0);
            } else {
                pay(5.0, 1.0);
            }
        }
        "#,
    )
    .unwrap();
    let var_dsl = compile_dsl_fuzzy(&var_prog, hw, HistoricalFixings::default()).unwrap();
    let var_ssa =
        lower_to_compiled_multi_asset(&var_prog, &ScriptLoweringConfig::new(hw, 0.0)).unwrap();

    for &s0 in &[0.0_f64, -5.0, 8.0, 10.0, 15.0] {
        let d_ref = evaluate_compiled_dsl_path(
            &var_dsl,
            &[Dual::<1>::variable(s0, 0)],
            &[Dual::zero()],
            &[Dual::one()],
        )
        .unwrap()
        .domestic_total;
        let (pv_sc, g_sc) = var_ssa.eval_path_aad(&[s0]).unwrap();
        let pv_gen = var_ssa.eval_path_generic(&[s0]).unwrap();
        let d_gen = var_ssa
            .eval_path_generic(&[Dual::<1>::variable(s0, 0)])
            .unwrap();
        let d2_gen = var_ssa
            .eval_path_generic(&[Dual2::<1>::variable(s0, 0)])
            .unwrap();

        assert!((pv_sc - d_ref.val).abs() < 1e-13);
        assert!((g_sc[0] - d_ref.d[0]).abs() < 1e-13);
        assert!((pv_gen - d_ref.val).abs() < 1e-13);
        assert!((d_gen.val - d_ref.val).abs() < 1e-13);
        assert!((d_gen.d[0] - d_ref.d[0]).abs() < 1e-13);
        assert!((d2_gen.val - d_ref.val).abs() < 1e-13);
        assert!((d2_gen.d1[0] - d_ref.d[0]).abs() < 1e-13);
        assert!(d2_gen.d2[0][0].is_finite());
    }
    for n_paths in [1usize, 2, 7, 8, 9, 15, 16, 17] {
        let spots: Vec<f64> = (0..n_paths)
            .map(|p| match p % 4 {
                0 => 15.0,
                1 => 0.0,
                2 => 10.0,
                _ => -5.0,
            })
            .collect();
        let (pvs, grads) = var_ssa.eval_f64x8_aad(&[&spots]).unwrap();
        let fwd_pvs = var_ssa.eval_f64x8(&[&spots]).unwrap();
        for (p, &s0) in spots.iter().enumerate() {
            let (sc_pv, sc_g) = var_ssa.eval_path_aad(&[s0]).unwrap();
            assert!((pvs[p] - sc_pv).abs() < 1e-13);
            assert!((fwd_pvs[p] - sc_pv).abs() < 1e-13);
            assert!((grads[0][p] - sc_g[0]).abs() < 1e-13);
        }
    }

    // 2. Multi-asset `min` lower-bound guard and `max` upper-bound guard.
    let min_prog = parse_script_dsl(
        r#"
        event 1.0 {
            if (min(spot(0), spot(1)) >= 10.0) {
                pay(100.0 / spot(0), 1.0);
            } else {
                pay(5.0, 1.0);
            }
        }
        "#,
    )
    .unwrap();
    let min_env = ScriptDomainEnv::new(vec![
        AssetDomainSpec::from_range(-5.0, 50.0).unwrap(),
        AssetDomainSpec::from_range(-5.0, 50.0).unwrap(),
    ])
    .with_half_width(hw);
    analyze_script_domains(&min_prog, &min_env).unwrap();

    let min_dsl = compile_dsl_fuzzy(&min_prog, hw, HistoricalFixings::default()).unwrap();
    let min_ssa =
        lower_to_compiled_multi_asset(&min_prog, &ScriptLoweringConfig::new(hw, 0.0)).unwrap();
    let min_cases: [[f64; 2]; 5] = [
        [0.0, 20.0],
        [-5.0, 20.0],
        [20.0, 0.0],
        [10.0, 20.0],
        [20.0, 25.0],
    ];
    for path in min_cases {
        let d_ref = evaluate_compiled_dsl_path(
            &min_dsl,
            &[
                Dual::<2>::variable(path[0], 0),
                Dual::<2>::variable(path[1], 1),
            ],
            &[Dual::zero()],
            &[Dual::one()],
        )
        .unwrap()
        .domestic_total;
        let (pv_sc, g_sc) = min_ssa.eval_path_aad(&path).unwrap();
        let d_gen = min_ssa
            .eval_path_generic(&[
                Dual::<2>::variable(path[0], 0),
                Dual::<2>::variable(path[1], 1),
            ])
            .unwrap();
        assert!((pv_sc - d_ref.val).abs() < 1e-13);
        assert!((d_gen.val - d_ref.val).abs() < 1e-13);
        for a in 0..2 {
            assert!((g_sc[a] - d_ref.d[a]).abs() < 1e-13);
            assert!((d_gen.d[a] - d_ref.d[a]).abs() < 1e-13);
        }
    }
    let min_s0: Vec<f64> = min_cases.iter().map(|p| p[0]).collect();
    let min_s1: Vec<f64> = min_cases.iter().map(|p| p[1]).collect();
    let (min_pvs, min_grads) = min_ssa.eval_f64x8_aad(&[&min_s0, &min_s1]).unwrap();
    for (p, path) in min_cases.iter().enumerate() {
        let (sc_pv, sc_g) = min_ssa.eval_path_aad(path).unwrap();
        assert!((min_pvs[p] - sc_pv).abs() < 1e-13);
        assert!((min_grads[0][p] - sc_g[0]).abs() < 1e-13);
        assert!((min_grads[1][p] - sc_g[1]).abs() < 1e-13);
    }

    // Symmetric `max` upper-bound guard in negative domain (`max(spot(0), spot(1)) <= -10.0`).
    let max_prog = parse_script_dsl(
        r#"
        event 1.0 {
            if (max(spot(0), spot(1)) <= -10.0) {
                pay(100.0 / spot(0), 1.0);
            } else {
                pay(5.0, 1.0);
            }
        }
        "#,
    )
    .unwrap();
    let max_env = ScriptDomainEnv::new(vec![
        AssetDomainSpec::from_range(-50.0, 5.0).unwrap(),
        AssetDomainSpec::from_range(-50.0, 5.0).unwrap(),
    ])
    .with_half_width(hw);
    analyze_script_domains(&max_prog, &max_env).unwrap();
    let max_ssa =
        lower_to_compiled_multi_asset(&max_prog, &ScriptLoweringConfig::new(hw, 0.0)).unwrap();
    let (max_pv, max_g) = max_ssa.eval_path_aad(&[0.0, -20.0]).unwrap();
    assert!((max_pv - 5.0).abs() < 1e-13);
    assert_eq!(max_g, vec![0.0, 0.0]);

    // 3. Cross-asset guard (`spot(1) >= 10.0`) with `spot(0) = 0.0` in inactive branch.
    let cross_prog = parse_script_dsl(
        r#"
        event 1.0 {
            if (spot(1) >= 10.0) {
                pay(100.0 / spot(0), 1.0);
            } else {
                pay(5.0, 1.0);
            }
        }
        "#,
    )
    .unwrap();
    let cross_dsl = compile_dsl_fuzzy(&cross_prog, hw, HistoricalFixings::default()).unwrap();
    let cross_ssa =
        lower_to_compiled_multi_asset(&cross_prog, &ScriptLoweringConfig::new(hw, 0.0)).unwrap();

    let cross_cases: [[f64; 2]; 5] = [
        [0.0, 0.0],
        [0.0, 8.0],
        [4.0, 10.0],
        [20.0, 15.0],
        [-2.0, 10.5],
    ];
    for path in cross_cases {
        let d_ref = evaluate_compiled_dsl_path(
            &cross_dsl,
            &[
                Dual::<2>::variable(path[0], 0),
                Dual::<2>::variable(path[1], 1),
            ],
            &[Dual::zero()],
            &[Dual::one()],
        )
        .unwrap()
        .domestic_total;
        let (pv_sc, g_sc) = cross_ssa.eval_path_aad(&path).unwrap();
        let pv_gen = cross_ssa.eval_path_generic(&path).unwrap();
        let d_gen = cross_ssa
            .eval_path_generic(&[
                Dual::<2>::variable(path[0], 0),
                Dual::<2>::variable(path[1], 1),
            ])
            .unwrap();
        let d2_gen = cross_ssa
            .eval_path_generic(&[
                Dual2::<2>::variable(path[0], 0),
                Dual2::<2>::variable(path[1], 1),
            ])
            .unwrap();

        assert!((pv_sc - d_ref.val).abs() < 1e-13);
        assert!((pv_gen - d_ref.val).abs() < 1e-13);
        assert!((d_gen.val - d_ref.val).abs() < 1e-13);
        assert!((d2_gen.val - d_ref.val).abs() < 1e-13);
        for a in 0..2 {
            assert!((g_sc[a] - d_ref.d[a]).abs() < 1e-13);
            assert!((d_gen.d[a] - d_ref.d[a]).abs() < 1e-13);
            assert!((d2_gen.d1[a] - d_ref.d[a]).abs() < 1e-13);
            for &h in &d2_gen.d2[a] {
                assert!(h.is_finite());
            }
        }
    }
    for n_paths in [1usize, 7, 8, 9, 17] {
        let s0: Vec<f64> = (0..n_paths)
            .map(|p| cross_cases[p % cross_cases.len()][0])
            .collect();
        let s1: Vec<f64> = (0..n_paths)
            .map(|p| cross_cases[p % cross_cases.len()][1])
            .collect();
        let (pvs, grads) = cross_ssa.eval_f64x8_aad(&[&s0, &s1]).unwrap();
        let fwd_pvs = cross_ssa.eval_f64x8(&[&s0, &s1]).unwrap();
        for p in 0..n_paths {
            let (sc_pv, sc_g) = cross_ssa.eval_path_aad(&[s0[p], s1[p]]).unwrap();
            assert!((pvs[p] - sc_pv).abs() < 1e-13);
            assert!((fwd_pvs[p] - sc_pv).abs() < 1e-13);
            assert!((grads[0][p] - sc_g[0]).abs() < 1e-13);
            assert!((grads[1][p] - sc_g[1]).abs() < 1e-13);
        }
    }

    // Active division by zero (both full-weight and inside fuzzy band) must still fail cleanly.
    for bad_path in [[0.0_f64, 15.0], [0.0, 9.0]] {
        assert!(cross_ssa.eval_path_aad(&bad_path).is_err());
        assert!(
            cross_ssa
                .eval_f64x8_aad(&[&[bad_path[0]], &[bad_path[1]]])
                .is_err()
        );
        assert!(cross_ssa.eval_path_generic(&bad_path).is_err());
    }

    // Also verify inactive `else` branch cross-asset division (one_minus_w == 0.0).
    let else_prog = parse_script_dsl(
        r#"
        event 1.0 {
            if (spot(1) >= 10.0) {
                pay(5.0, 1.0);
            } else {
                pay(100.0 / spot(0), 1.0);
            }
        }
        "#,
    )
    .unwrap();
    let else_ssa =
        lower_to_compiled_multi_asset(&else_prog, &ScriptLoweringConfig::new(hw, 0.0)).unwrap();
    let (e_pv, e_g) = else_ssa.eval_path_aad(&[0.0, 15.0]).unwrap();
    assert!((e_pv - 5.0).abs() < 1e-13);
    assert_eq!(e_g, vec![0.0, 0.0]);
    assert!((else_ssa.eval_path_generic(&[0.0, 15.0]).unwrap() - 5.0).abs() < 1e-13);
    assert!(else_ssa.eval_path_aad(&[0.0, 0.0]).is_err());
}

#[test]
fn weighted_quotient_keeps_representable_adjoints_at_extreme_scales() {
    let compile = |source: &str| {
        lower_to_compiled_multi_asset(
            &parse_script_dsl(source).unwrap(),
            &ScriptLoweringConfig::default(),
        )
        .unwrap()
    };
    let ratio = compile("event 1 { pay(spot(0) / spot(1), 1); }");
    let scales = [
        1e-200, 1e-160, 1e-150, 1., 1e150, 1e160, 1e200, -1e-200, -1e200,
    ];
    let (_, weighted) = ratio
        .eval_f64x8_aad_with_adjoints(&[&[1.; 9], &scales], &scales)
        .unwrap();
    for (i, &b) in scales.iter().enumerate() {
        let script = compile(&format!(
            "event 1 {{ pay({b:e} * (spot(0) / spot(1)), 1); }}"
        ));
        let (_, scalar) = script.eval_path_aad(&[1., b]).unwrap();
        let (_, simd) = script.eval_f64x8_aad(&[&[1.; 9], &[b; 9]]).unwrap();
        for (num, den) in [
            (scalar[0], scalar[1]),
            (simd[0][i], simd[1][i]),
            (weighted[0][i], weighted[1][i]),
        ] {
            assert_eq!(num, 1.);
            assert!((den * b + 1.).abs() < 1e-14);
        }
    }
    // The denominator square overflows and the scaled numerator derivative underflows.
    let (_, gradients) = ratio
        .eval_f64x8_aad_with_adjoints(&[&[1e300], &[1e200]], &[1e-200])
        .unwrap();
    assert!((gradients[1][0] * 1e300 + 1.).abs() < 1e-14);
}

#[test]
fn shared_register_adjoint_cancels_before_accumulation() {
    // All three terms vanish identically. Their large, opposing derivatives
    // must not erase the existing unit delta of the first spot.
    for term in [
        "1e17 * (spot() - fixing(0, 0))",
        "1e15 * (spot() / fixing(0, 0) - 1)",
        "smooth_step(spot(), fixing(0, 0), 1e-20) - 0.5",
    ] {
        for guarded in [false, true] {
            let pay = format!("pay(spot() + ({term}), 1);");
            let body = if guarded {
                format!("if spot() > 0 {{ {pay} }} else {{ pay(7, 1); }}")
            } else {
                pay
            };
            let prog = parse_script_dsl(&format!("event 1 {{ {body} }}")).unwrap();
            let script =
                lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
            let mut xs = [0.1, 0.21, 1., 1e-18, 1e-310, 2., 3., 0.2, 1e-310];
            if guarded {
                xs[1] = 0.;
            }
            let (pv, grad) = script.eval_f64x8_aad(&[&xs]).unwrap();
            for (p, &x) in xs.iter().enumerate() {
                let (value, delta) = if x == 0. { (7., 0.) } else { (x, 1.) };
                let jet = script
                    .eval_path_generic(&[Dual2::<1>::variable(x, 0)])
                    .unwrap();
                assert_eq!(
                    (jet.val, jet.d1[0], jet.d2[0][0]),
                    (value, delta, 0.),
                    "{body}"
                );
                assert_eq!((pv[p], grad[0][p]), (value, delta), "{body}");
                assert_eq!(
                    script.eval_path_aad(&[x]).unwrap(),
                    (value, vec![delta]),
                    "{body}"
                );
            }
        }
    }
}

#[test]
fn shared_division_still_checks_zero_and_distinct_spots_keep_both_deltas() {
    let compile = |src| {
        let prog = parse_script_dsl(src).unwrap();
        lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap()
    };
    let same = compile("event 1 { pay(spot() / spot(), 1); }");
    let err = ScriptingCompileError::NonFinite("SSA register");
    assert_eq!(same.eval_path_aad(&[0.]), Err(err.clone()));
    assert_eq!(same.eval_f64x8_aad(&[&[0.]]), Err(err));

    let distinct = compile("event 1 { pay(spot(0) / spot(1), 1); }");
    assert_eq!(
        distinct.eval_path_aad(&[2., 2.]).unwrap(),
        (1., vec![0.5, -0.5])
    );
    let (_, grads) = distinct.eval_f64x8_aad(&[&[2.], &[2.]]).unwrap();
    assert_eq!(grads, [vec![0.5], vec![-0.5]]);
}

#[test]
fn opposing_payments_retain_small_cash_and_independent_risk() {
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0., 0.], &[1., 1.]).unwrap();
    // Offset legs span a single block, different currencies, and different observations.
    for source in [
        "event 1 { pay(1e16*spot(),1); pay_ccy(0.5*spot()*spot(),1,1); pay(-1e16*spot(),1); }",
        "event 1 { pay(1e16*spot(),1); pay_ccy(-1e16*spot(),1,1); pay_ccy(0.5*spot()*spot(),1,1); }",
        "event 1 { pay(1e16*spot(),1); } event 2 { pay(0.5*fixing(0,0)*fixing(0,0),2); }
         event 3 { pay(-1e16*fixing(0,0),3); }",
    ] {
        let p = parse_script_dsl(source).unwrap();
        let s =
            lower_to_compiled_multi_currency(&p, &ScriptLoweringConfig::default(), &env).unwrap();
        let inputs = s
            .assemble_path_inputs(&vec![1.; p.events.len()], None)
            .unwrap();
        let mut jets = vec![Dual2::<1>::one(); inputs.len()];
        jets[0] = Dual2::variable(1., 0);
        let direct = evaluate_dsl_generic(&p, 0., None, &jets, &[], &[Dual2::one(); 2]).unwrap();
        for result in [direct.domestic_total, s.eval_path_generic(&jets).unwrap()] {
            assert_eq!(result.into_parts(), (0.5, [1.], [[1.]]), "{source}");
        }
        let _scope = TapeScope::guard_with_hessian();
        let spot = TapeScope::with_active(|t| t.input(1.));
        let mut recorded = vec![TapeVar::one(); inputs.len()];
        recorded[0] = spot;
        let amount = s.eval_path_generic(&recorded).unwrap();
        assert_eq!(
            TapeScope::gradient_from(amount).gradient(spot),
            1.,
            "{source}"
        );
        assert_eq!(
            TapeScope::with_active(|t| t.value_grad_and_hessian(&amount, &[spot])),
            (0.5, vec![1.], vec![vec![1.]]),
            "{source}"
        );
        let (pv, grad) = s.eval_path_aad(&inputs).unwrap();
        assert_eq!((pv, grad[0]), (0.5, 1.), "{source}");
        let weights = [1., -1., 0., 2., -2., 0.5, -0.5, 1., 1.];
        let (pv, grad) = s
            .eval_f64x8_aad_with_adjoints(&vec![&[1.; 9][..]; inputs.len()], &weights)
            .unwrap();
        assert_eq!(pv, [0.5; 9]);
        assert_eq!(grad[0], weights);
    }
}

#[test]
fn zero_cash_offsets_retain_a_curvature_only_input() {
    let p = parse_script_dsl(
        "event 1 { pay(1e16*(spot()-1),1); pay(spot(),1); pay(-1e16*(spot()-1),1); }",
    )
    .unwrap();
    let s = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::default()).unwrap();
    let x = Dual2::<1> {
        val: 1.,
        d1: [0.],
        d2: [[1.]],
    };
    let direct = evaluate_dsl_generic(&p, 0., None, &[x], &[], &[]).unwrap();
    assert_eq!(direct.domestic_total.into_parts(), x.into_parts());
    assert_eq!(
        s.eval_path_generic(&[x]).unwrap().into_parts(),
        x.into_parts()
    );
    assert_eq!(s.eval_path_aad(&[1.]).unwrap(), (1., vec![1.]));
    let _scope = TapeScope::guard_with_hessian();
    let z = TapeScope::with_active(|t| t.input(0.));
    let amount = s.eval_path_generic(&[1. + 0.5 * z * z]).unwrap();
    assert_eq!(
        TapeScope::with_active(|t| t.value_grad_and_hessian(&amount, &[z])),
        (1., vec![0.], vec![vec![1.]])
    );
}

#[test]
fn exercise_does_not_discard_a_small_foreign_continuation() {
    let p = parse_script_dsl(
        "event 1 { pay_ccy(0.125,1,1); exercise(0.25,1 | 1); }
         event 2 { pay(1e16*spot(),2); pay_ccy(0.5*spot()*spot(),1,2); pay(-1e16*spot(),2); }",
    )
    .unwrap();
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0., 0.], &[1., 1.]).unwrap();
    let s = lower_to_compiled_multi_currency(&p, &ScriptLoweringConfig::default(), &env).unwrap();
    let paths = [&[1.; 9][..]; 2];
    let result = s
        .eval_multi_ccy_amc_cg_aad(
            &paths,
            None,
            &paths,
            None,
            0.,
            AmcAadMode::FullRegressionVjp,
        )
        .unwrap();
    assert_eq!(result.regression_betas[0], [0.5]);
    assert_eq!(result.eval_pvs, [0.625; 9]);
    assert!((result.d_eval_slots_total[1] - 1.).abs() < 1e-14);
}

#[test]
fn reporting_currency_conversion_waits_for_offsetting_foreign_amounts() {
    for positive in [
        "pay_ccy(1e308,1,1);",
        "if spot()>0 { pay_ccy(1e308,1,1); }",
        "if spot()>2 { pay_ccy(1e308,1,1); } else { pay_ccy(1e308,1,1); }",
    ] {
        let p = parse_script_dsl(&format!(
            "event 1 {{ {positive} pay(spot(),1); pay_ccy(-1e308,1,1); }}"
        ))
        .unwrap();
        let x = Dual2::<2>::variable(2., 0);
        let fx = [Dual2::one(), Dual2::variable(2., 1)];
        let r = evaluate_dsl_generic(&p, 1., None, &[x], &[], &fx).unwrap();
        assert_eq!(r.domestic_total.into_parts(), x.into_parts());
        assert_eq!(
            r.per_currency_pv[1].into_parts(),
            Dual2::<2>::zero().into_parts()
        );
    }
}

#[test]
fn payment_sums_respect_the_register_budget_and_checked_public_layout() {
    let mut p = parse_script_dsl("event 1 { pay(spot(),1); pay(spot(),1); }").unwrap();
    let cfg = ScriptLoweringConfig::default();
    let mut s = lower_to_compiled_multi_asset(&p, &cfg.clone().with_max_registers(4)).unwrap();
    // A caller can assign a valid destination beyond the last instruction.
    s.ssa.registers = 8;
    s.ssa.outputs[0] = 7;
    s.ssa.instructions[3] = SsaOpcode::Add { dst: 7, a: 2, b: 2 };
    assert_eq!(s.eval_path_aad(&[2.]).unwrap(), (4., vec![2.]));
    assert_eq!(
        s.eval_f64x8_aad(&[&[2.]]).unwrap(),
        (vec![4.], vec![vec![2.]])
    );
    s.ssa.instructions[3] = SsaOpcode::Add {
        dst: 7,
        a: 2,
        b: u16::MAX,
    };
    assert!(matches!(
        s.eval_path_aad(&[2.]),
        Err(ScriptingCompileError::InvalidInput(_))
    ));
    assert!(matches!(
        s.eval_f64x8_aad(&[&[2.]]),
        Err(ScriptingCompileError::InvalidInput(_))
    ));

    let row = &mut p.events[0].statements;
    row.resize(u16::MAX as usize - 2, row[0].clone());
    let full = lower_to_compiled_multi_asset(&p, &cfg).unwrap();
    assert_eq!(full.instruction_count(), u16::MAX as usize);
    let extra = p.events[0].statements[0].clone();
    p.events[0].statements.push(extra);
    assert!(matches!(
        lower_to_compiled_multi_asset(&p, &cfg),
        Err(ScriptDomainError::CompileError(
            ScriptingCompileError::RegisterOverflow { .. }
        ))
    ));
}

#[test]
fn reverse_sweep_masks_zero_adjoints_and_underflowing_divisors() {
    let prog = parse_script_dsl(
        r#"
        event 1.0 {
            pay(max(spot(0) - 100.0, 0.0) / spot(1), 1.0);
        }
        "#,
    )
    .unwrap();
    let compiled =
        lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(0.0, 0.0)).unwrap();

    // 1. Zero numerator with underflowing denominator square (spot(1)^2 == 0.0).
    let fwd = compiled.eval_f64x8(&[&[80.0], &[1e-200]]).unwrap();
    assert_eq!(fwd, vec![0.0]);

    let (sc_pv, sc_g) = compiled.eval_path_aad(&[80.0, 1e-200]).unwrap();
    assert_eq!(sc_pv, 0.0);
    assert_eq!(sc_g, vec![0.0, 0.0]);

    let (sm_pvs, sm_grads) = compiled.eval_f64x8_aad(&[&[80.0], &[1e-200]]).unwrap();
    assert_eq!(sm_pvs, vec![0.0]);
    assert_eq!(sm_grads[0], vec![0.0]);
    assert_eq!(sm_grads[1], vec![0.0]);

    // Mixed 9-path SIMD batch (full 8-lane chunk + tail lane) combining active and zero-numerator paths.
    let s0_mix = [120.0, 80.0, 110.0, 90.0, 105.0, 75.0, 130.0, 85.0, 80.0];
    let s1_mix = [2.0, 1e-200, 5.0, 1e-200, 4.0, 1e-200, 10.0, 1e-200, 1e-200];
    let (mix_pvs, mix_grads) = compiled.eval_f64x8_aad(&[&s0_mix, &s1_mix]).unwrap();
    for p in 0..s0_mix.len() {
        let (exp_pv, exp_g) = compiled.eval_path_aad(&[s0_mix[p], s1_mix[p]]).unwrap();
        assert!((mix_pvs[p] - exp_pv).abs() < 1e-13);
        assert!((mix_grads[0][p] - exp_g[0]).abs() < 1e-13);
        assert!((mix_grads[1][p] - exp_g[1]).abs() < 1e-13);
    }

    // 2. Zero upstream adjoint lane paired with active finite lane and underflowing rb^2.
    let (w_pvs, w_grads) = compiled
        .eval_f64x8_aad_with_adjoints(&[&[120.0, 120.0], &[1.0, 1e-200]], &[1.0, 0.0])
        .unwrap();
    assert!((w_pvs[0] - 20.0).abs() < 1e-13);
    assert!((w_pvs[1] - 2e201).abs() / 2e201 < 1e-13);
    assert!((w_grads[0][0] - 1.0).abs() < 1e-13);
    assert!((w_grads[1][0] + 20.0).abs() < 1e-13);
    assert_eq!(w_grads[0][1], 0.0);
    assert_eq!(w_grads[1][1], 0.0);

    // 9-path weighted batch including zero-weight underflowing lanes in both main chunk and tail.
    let s0_w = [120.0; 9];
    let s1_w = [1.0, 1e-200, 2.0, 1e-200, 4.0, 1e-200, 5.0, 1e-200, 1e-200];
    let weights = [1.0, 0.0, 0.5, 0.0, 2.0, 0.0, 0.25, 0.0, 0.0];
    let (w9_pvs, w9_grads) = compiled
        .eval_f64x8_aad_with_adjoints(&[&s0_w, &s1_w], &weights)
        .unwrap();
    for p in 0..9 {
        assert!((w9_pvs[p] - 20.0 / s1_w[p]).abs() / (20.0 / s1_w[p]) < 1e-13);
        if weights[p] == 0.0 {
            assert_eq!(w9_grads[0][p], 0.0);
            assert_eq!(w9_grads[1][p], 0.0);
        } else {
            let exp_g0 = weights[p] / s1_w[p];
            let exp_g1 = -weights[p] * 20.0 / (s1_w[p] * s1_w[p]);
            assert!((w9_grads[0][p] - exp_g0).abs() < 1e-13);
            assert!((w9_grads[1][p] - exp_g1).abs() < 1e-13);
        }
    }

    // 3. Finite-gradient underflowing and overflowing rb^2 in `spot(0) / spot(1)`.
    let ratio_prog = parse_script_dsl("event 1.0 { pay(spot(0) / spot(1), 1.0); }").unwrap();
    let ratio_ssa =
        lower_to_compiled_multi_asset(&ratio_prog, &ScriptLoweringConfig::new(0.0, 0.0)).unwrap();
    for scale in [1e-200_f64, 1e200_f64] {
        let inv = 1.0 / scale;
        let (pv_sc, g_sc) = ratio_ssa.eval_path_aad(&[scale, scale]).unwrap();
        let (pvs_sm, g_sm) = ratio_ssa.eval_f64x8_aad(&[&[scale], &[scale]]).unwrap();
        assert!((pv_sc - 1.0).abs() < 1e-13);
        assert!((pvs_sm[0] - 1.0).abs() < 1e-13);
        assert!((g_sc[0] - inv).abs() / inv < 1e-13);
        assert!((g_sc[1] + inv).abs() / inv < 1e-13);
        assert!((g_sm[0][0] - inv).abs() / inv < 1e-13);
        assert!((g_sm[1][0] + inv).abs() / inv < 1e-13);
    }
}

#[test]
fn eval_amc_lsmc_matches_eval_amc_lsmc_aad_on_two_path_counterexample() {
    // 2-path counterexample distinguishing Longstaff-Schwartz realized continuation blend
    // from Tsitsiklis-Van Roy fitted continuation blend:
    // phi = [[1.0], [1.0]], continuation = [0.0, 2.0], intrinsic = [0.0, 0.0],
    // ridge = 1.0, half_width = 0.01 => fitted = [2/3, 2/3], w = [0, 0],
    // Longstaff-Schwartz values = [0.0, 2.0] (mean 1.0), NOT [2/3, 2/3] (mean 2/3).
    let prog = parse_script_dsl("event 1.0 { pay(spot(0), 1.0); }").unwrap();
    let cfg = ScriptLoweringConfig::new(0.01, 0.0);
    let script = lower_to_compiled_multi_asset(&prog, &cfg).unwrap();

    let s0 = [0.0, 2.0];
    let slices: [&[f64]; 1] = [&s0];
    let intrinsic = [0.0, 0.0];
    let phi = [1.0, 1.0];
    let ridge = 1.0;

    let primal_vals = script
        .eval_amc_lsmc(&slices, &intrinsic, &phi, 1, ridge)
        .unwrap();
    let aad_full = script
        .eval_amc_lsmc_aad(
            &slices,
            &intrinsic,
            &phi,
            1,
            ridge,
            AmcAadMode::FullRegressionVjp,
        )
        .unwrap();
    let aad_danskin = script
        .eval_amc_lsmc_aad(
            &slices,
            &intrinsic,
            &phi,
            1,
            ridge,
            AmcAadMode::FrozenPolicyDanskin,
        )
        .unwrap();
    let generic_vals = eval_amc_lsmc_step_generic(&intrinsic, &s0, &phi, 1, ridge, 0.01).unwrap();

    assert_eq!(primal_vals, aad_full.values);
    assert_eq!(primal_vals, aad_danskin.values);
    for p in 0..2 {
        assert!((primal_vals[p] - s0[p]).abs() < 1e-14);
        assert!((primal_vals[p] - generic_vals[p]).abs() < 1e-14);
    }
    let mean = primal_vals.iter().sum::<f64>() / (primal_vals.len() as f64);
    assert!((mean - 1.0).abs() < 1e-14);

    // Also verify non-trivial smooth interior blend matches eval_amc_lsmc_aad bit-for-bit.
    let prog_blend = parse_script_dsl("event 1.0 { pay(spot(0), 1.0); }").unwrap();
    let script_blend =
        lower_to_compiled_multi_asset(&prog_blend, &ScriptLoweringConfig::new(0.5, 0.0)).unwrap();
    let s_mix = [0.4, 1.2, 1.8, 0.9, 2.5, 0.1];
    let intr_mix = [0.8, 1.1, 1.0, 1.3, 1.2, 0.9];
    let phi_mix: Vec<f64> = s_mix.iter().flat_map(|&x| [1.0, x]).collect();
    let v_primal = script_blend
        .eval_amc_lsmc(&[&s_mix], &intr_mix, &phi_mix, 2, 1e-4)
        .unwrap();
    let v_aad = script_blend
        .eval_amc_lsmc_aad(
            &[&s_mix],
            &intr_mix,
            &phi_mix,
            2,
            1e-4,
            AmcAadMode::FullRegressionVjp,
        )
        .unwrap();
    assert_eq!(v_primal, v_aad.values);
}

#[test]
fn pathwise_fx_currency_grads_match_proportional_spot_fx_bump_fd() {
    // Multi-currency script paying USD (ccy 0) and EUR (ccy 1) with stochastic pathwise FX
    // where realized FX_t = spot_fx_0 * g_fx(t) differs from default_fx = 1.10.
    // Spot-FX delta d(PV)/d(spot_fx_0) must scale pathwise FX adjoints by fx_t / default_fx!
    let src = r#"
        event 0.5 {
            pay(10.0 + 0.1 * spot(0), 0.5);
            pay_ccy(25.0 + 0.2 * spot(0), 1, 0.5);
        }
        event 1.0 {
            pay_ccy(15.0 + 0.3 * spot(0), 1, 1.0);
        }
    "#;
    let prog = parse_script_dsl(src).unwrap();
    let default_fx = 1.10_f64;
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.03, 0.02], &[1.0, default_fx])
        .unwrap()
        .with_pathwise_fx(1)
        .unwrap();
    let script =
        lower_to_compiled_multi_currency(&prog, &ScriptLoweringConfig::new(0.0, 0.0), &env)
            .unwrap();

    // 1. Single-path pathwise FX overrides via eval_multi_ccy_path_aad.
    let path_spots = [102.0, 108.0];
    let g_fx_path = [1.18, 0.87]; // FX_t = spot_fx_0 * g_fx_path[ev]
    let fx_at = |s_fx: f64| [s_fx * g_fx_path[0], s_fx * g_fx_path[1]];
    let res_path = script
        .eval_multi_ccy_path_aad(&path_spots, Some(&fx_at(default_fx)))
        .unwrap();
    let fd_path = central_fd4(
        |s_fx| {
            script
                .eval_multi_ccy_path_aad(&path_spots, Some(&fx_at(s_fx)))
                .unwrap()
                .pv
        },
        default_fx,
        1e-2,
    );
    assert!(
        (res_path.fx_currency_grads[1] - fd_path).abs() < 1e-11,
        "pathwise single-path fx_delta={} vs fd4={fd_path}",
        res_path.fx_currency_grads[1]
    );

    // 2. 11-path SIMD batch pathwise FX via eval_multi_ccy_soa_aad (covering 8 + 3 tail lanes).
    let n = 11usize;
    let s0: Vec<f64> = (0..n).map(|i| 95.0 + 2.5 * (i as f64)).collect();
    let s1: Vec<f64> = (0..n).map(|i| 98.0 + 3.0 * (i as f64)).collect();
    let g0: Vec<f64> = (0..n).map(|i| 0.82 + 0.05 * (i as f64)).collect();
    let g1: Vec<f64> = (0..n).map(|i| 1.25 - 0.04 * (i as f64)).collect();
    let eval_batch = |s_fx: f64| {
        let fx0: Vec<f64> = g0.iter().map(|&g| s_fx * g).collect();
        let fx1: Vec<f64> = g1.iter().map(|&g| s_fx * g).collect();
        script
            .eval_multi_ccy_soa_aad(&[&s0, &s1], Some(&[&fx0, &fx1]))
            .unwrap()
    };
    let res_batch = eval_batch(default_fx);
    let mean_fx_delta = res_batch.fx_currency_grads[1].iter().sum::<f64>() / (n as f64);
    let fd_batch = central_fd4(|s_fx| eval_batch(s_fx).mean_pv, default_fx, 1e-2);
    assert!(
        (mean_fx_delta - fd_batch).abs() < 1e-11,
        "pathwise batch fx_delta={mean_fx_delta} vs fd4={fd_batch}",
    );
}

#[test]
fn amc_cg_dsl_bermudan_put_cond_exp_and_multi_ccy_match_binomial_and_fd() {
    // Independent CRR binomial tree benchmark for a 4-date Bermudan put on GBM.
    fn bermudan_put_crr(
        s0: f64,
        k: f64,
        r: f64,
        sigma: f64,
        t: f64,
        ex_steps: &[usize],
        n_steps: usize,
    ) -> f64 {
        let dt = t / (n_steps as f64);
        let u = (sigma * dt.sqrt()).exp();
        let d = 1.0 / u;
        let p = ((r * dt).exp() - d) / (u - d);
        let df = (-r * dt).exp();
        let mut vals: Vec<f64> = (0..=n_steps)
            .map(|j| {
                let s = s0 * u.powi(j as i32) * d.powi((n_steps - j) as i32);
                (k - s).max(0.0)
            })
            .collect();
        for step in (0..n_steps).rev() {
            let can_ex = ex_steps.contains(&step);
            for j in 0..=step {
                let cont = df * (p * vals[j + 1] + (1.0 - p) * vals[j]);
                vals[j] = if can_ex {
                    let s = s0 * u.powi(j as i32) * d.powi((step - j) as i32);
                    cont.max((k - s).max(0.0))
                } else {
                    cont
                };
            }
        }
        vals[0]
    }

    let s0 = 100.0_f64;
    let k = 105.0_f64;
    let r = 0.05_f64;
    let sigma = 0.25_f64;
    let dates = [0.25_f64, 0.50, 0.75, 1.00];
    let berm_src = r#"
        event 0.25 {
            exercise(max(105.0 - spot(0), 0.0), 0.25, 0.0 | 1.0, spot(0) / 100.0, (spot(0) / 100.0) * (spot(0) / 100.0));
        }
        event 0.50 {
            exercise(max(105.0 - spot(0), 0.0), 0.50, 0.0 | 1.0, spot(0) / 100.0, (spot(0) / 100.0) * (spot(0) / 100.0));
        }
        event 0.75 {
            exercise(max(105.0 - spot(0), 0.0), 0.75, 0.0 | 1.0, spot(0) / 100.0, (spot(0) / 100.0) * (spot(0) / 100.0));
        }
        event 1.00 {
            pay(max(105.0 - spot(0), 0.0), 1.00);
        }
    "#;
    let prog = parse_script_dsl(berm_src).unwrap();
    let crisp_script =
        lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(0.0, r)).unwrap();
    assert!(crisp_script.has_amc_nodes());
    assert_eq!(crisp_script.amc_node_count(), 3);
    // Calling single-pass evaluators without fitted betas must fail loudly (no silent 0 stub!).
    assert!(crisp_script.eval_path(&[100.0; 4]).is_err());
    let dummy_slice: &[f64] = &[100.0_f64];
    assert!(crisp_script.eval_f64x8(&[dummy_slice; 4]).is_err());

    // Antithetic GBM path generator helper returning growth factors g[date][path].
    let gen_gbm_factors = |n_paths: usize, seed: u64| -> Vec<Vec<f64>> {
        let half = n_paths.div_ceil(2);
        let z = deterministic_normals(half * 4, seed);
        let mut factors = vec![vec![0.0; n_paths]; 4];
        for pair in 0..half {
            for (anti_idx, sgn) in [1.0_f64, -1.0].into_iter().enumerate() {
                let p = pair * 2 + anti_idx;
                if p >= n_paths {
                    break;
                }
                let mut g = 1.0;
                for d in 0..4 {
                    let dt = 0.25_f64;
                    let zi = z[pair * 4 + d] * sgn;
                    g *= ((r - 0.5 * sigma * sigma) * dt + sigma * dt.sqrt() * zi).exp();
                    factors[d][p] = g;
                }
            }
        }
        factors
    };

    // 1. Out-of-sample 4-date Bermudan pricing & crisp Danskin delta vs CRR binomial benchmark.
    let n_mc = 4096usize;
    let train_g = gen_gbm_factors(n_mc, 0x1111_2222_3333_4444);
    let eval_g = gen_gbm_factors(n_mc, 0x5555_6666_7777_8888);
    let train_s: Vec<Vec<f64>> = train_g
        .iter()
        .map(|v| v.iter().map(|&g| s0 * g).collect())
        .collect();
    let eval_s: Vec<Vec<f64>> = eval_g
        .iter()
        .map(|v| v.iter().map(|&g| s0 * g).collect())
        .collect();
    let train_r: Vec<&[f64]> = train_s.iter().map(Vec::as_slice).collect();
    let eval_r: Vec<&[f64]> = eval_s.iter().map(Vec::as_slice).collect();

    let mc_res = crisp_script
        .eval_amc_cg_aad(&train_r, &eval_r, 1e-6, AmcAadMode::FrozenPolicyDanskin)
        .unwrap();
    let crr_px = bermudan_put_crr(s0, k, r, sigma, 1.0, &[100, 200, 300], 400);
    let crr_delta = (bermudan_put_crr(s0 + 0.1, k, r, sigma, 1.0, &[100, 200, 300], 400)
        - bermudan_put_crr(s0 - 0.1, k, r, sigma, 1.0, &[100, 200, 300], 400))
        / 0.2;
    let euro_put = {
        let vt = sigma * 1.0_f64.sqrt();
        let d1 = ((s0 / k).ln() + (r + 0.5 * sigma * sigma)) / vt;
        let d2 = d1 - vt;
        k * (-r).exp() * (-d2).norm_cdf() - s0 * (-d1).norm_cdf()
    };
    let mc_delta: f64 = (0..4)
        .map(|d| {
            (0..n_mc)
                .map(|p| mc_res.d_eval_slots[d][p] * eval_g[d][p])
                .sum::<f64>()
        })
        .sum();
    assert!(
        mc_res.mean_pv > euro_put + 0.2,
        "Bermudan {} must exceed European put {}",
        mc_res.mean_pv,
        euro_put
    );
    assert!(
        (mc_res.mean_pv - crr_px).abs() < 0.25,
        "AmcCg Bermudan {} vs CRR {crr_px} (se={})",
        mc_res.mean_pv,
        mc_res.std_err
    );
    assert!(
        (mc_delta - crr_delta).abs() < 0.03,
        "AmcCg Danskin delta {mc_delta} vs CRR delta {crr_delta}"
    );
    // Also verify fit_amc_cg + eval_amc_cg_with_betas reproduces eval_amc_cg_aad bit-for-bit.
    let betas = crisp_script.fit_amc_cg(&train_r, 1e-6).unwrap();
    let pvs_sep = crisp_script
        .eval_amc_cg_with_betas(&eval_r, &betas)
        .unwrap();
    assert_eq!(pvs_sep, mc_res.eval_pvs);

    // 2. Exact FullRegressionVjp & FrozenPolicyDanskin AAD vs 4th-order central FD on arbitrary
    //    non-multiple-of-8 train/eval batch sizes (n_train = 35, n_eval = 29, smooth hw = 4.0).
    let smooth_script =
        lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(4.0, r)).unwrap();
    let n_tr = 35usize;
    let n_ev = 29usize;
    let z_tr = deterministic_normals(n_tr * 4, 0xAAAA_BBBB_CCCC_DDDD);
    let z_ev = deterministic_normals(n_ev * 4, 0x1234_5678_9ABC_DEF0);
    type PathSensTriple = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);
    let build_paths = |s_in: f64, vol_in: f64, zs: &[f64], n_p: usize| -> PathSensTriple {
        let mut spots = vec![vec![0.0; n_p]; 4];
        let mut ds = vec![vec![0.0; n_p]; 4];
        let mut dv = vec![vec![0.0; n_p]; 4];
        for p in 0..n_p {
            let mut log_g = 0.0;
            let mut dlog_dv = 0.0;
            for d in 0..4 {
                let dt = 0.25_f64;
                let zi = zs[p * 4 + d];
                log_g += (r - 0.5 * vol_in * vol_in) * dt + vol_in * dt.sqrt() * zi;
                dlog_dv += -vol_in * dt + dt.sqrt() * zi;
                let g = log_g.exp();
                spots[d][p] = s_in * g;
                ds[d][p] = g;
                dv[d][p] = s_in * g * dlog_dv;
            }
        }
        (spots, ds, dv)
    };
    let (tr_s, tr_ds, tr_dv) = build_paths(s0, sigma, &z_tr, n_tr);
    let (ev_s, ev_ds, ev_dv) = build_paths(s0, sigma, &z_ev, n_ev);
    let tr_r: Vec<&[f64]> = tr_s.iter().map(Vec::as_slice).collect();
    let ev_r: Vec<&[f64]> = ev_s.iter().map(Vec::as_slice).collect();
    let ridge = 1e-4;

    let res_full = smooth_script
        .eval_amc_cg_aad(&tr_r, &ev_r, ridge, AmcAadMode::FullRegressionVjp)
        .unwrap();
    let mut aad_full_delta = 0.0;
    let mut aad_full_vega = 0.0;
    for d in 0..4 {
        for p in 0..n_ev {
            aad_full_delta += res_full.d_eval_slots[d][p] * ev_ds[d][p];
            aad_full_vega += res_full.d_eval_slots[d][p] * ev_dv[d][p];
        }
        for p in 0..n_tr {
            aad_full_delta += res_full.d_train_slots[d][p] * tr_ds[d][p];
            aad_full_vega += res_full.d_train_slots[d][p] * tr_dv[d][p];
        }
    }
    let eval_full = |s_in: f64, vol_in: f64| -> f64 {
        let (ts, _, _) = build_paths(s_in, vol_in, &z_tr, n_tr);
        let (es, _, _) = build_paths(s_in, vol_in, &z_ev, n_ev);
        let tr: Vec<&[f64]> = ts.iter().map(Vec::as_slice).collect();
        let er: Vec<&[f64]> = es.iter().map(Vec::as_slice).collect();
        smooth_script
            .eval_amc_cg_aad(&tr, &er, ridge, AmcAadMode::FrozenPolicyDanskin)
            .unwrap()
            .mean_pv
    };
    let fd_full_delta = central_fd4(|x| eval_full(x, sigma), s0, 2e-3);
    let fd_full_vega = central_fd4(|v| eval_full(s0, v), sigma, 1e-4);
    assert!(
        (aad_full_delta - fd_full_delta).abs() < 1e-8 * fd_full_delta.abs().max(1.0),
        "AmcCg FullRegressionVjp delta={} vs fd4={fd_full_delta}",
        aad_full_delta
    );
    assert!(
        (aad_full_vega - fd_full_vega).abs() < 1e-8 * fd_full_vega.abs().max(1.0),
        "AmcCg FullRegressionVjp vega={} vs fd4={fd_full_vega}",
        aad_full_vega
    );

    // 3. First-class `DslExpr::CondExp` (`E(expr | b1, b2, ...)`) valuation & FullRegressionVjp AAD.
    let cond_src = r#"
        event 0.5 {
            pay(0.0, 0.5);
        }
        event 1.0 {
            pay(E(max(105.0 - spot(0), 0.0) | 1.0, fixing(0, 0) / 100.0, (fixing(0, 0) / 100.0) * (fixing(0, 0) / 100.0)), 1.0);
        }
    "#;
    let cond_prog = parse_script_dsl(cond_src).unwrap();
    let cond_script =
        lower_to_compiled_multi_asset(&cond_prog, &ScriptLoweringConfig::new(2.0, r)).unwrap();
    assert_eq!(cond_script.amc_node_count(), 1);
    let cond_tr_r: [&[f64]; 2] = [&tr_s[0], &tr_s[1]];
    let cond_ev_r: [&[f64]; 2] = [&ev_s[0], &ev_s[1]];
    let cond_res = cond_script
        .eval_amc_cg_aad(&cond_tr_r, &cond_ev_r, ridge, AmcAadMode::FullRegressionVjp)
        .unwrap();
    let mut cond_delta = 0.0;
    for d in 0..2 {
        for p in 0..n_ev {
            cond_delta += cond_res.d_eval_slots[d][p] * ev_ds[d][p];
        }
        for p in 0..n_tr {
            cond_delta += cond_res.d_train_slots[d][p] * tr_ds[d][p];
        }
    }
    let fd_cond_delta = central_fd4(
        |s_in| {
            let (ts, _, _) = build_paths(s_in, sigma, &z_tr, n_tr);
            let (es, _, _) = build_paths(s_in, sigma, &z_ev, n_ev);
            cond_script
                .eval_amc_cg_aad(
                    &[&ts[0], &ts[1]],
                    &[&es[0], &es[1]],
                    ridge,
                    AmcAadMode::FrozenPolicyDanskin,
                )
                .unwrap()
                .mean_pv
        },
        s0,
        1e-3,
    );
    assert!(
        (cond_delta - fd_cond_delta).abs() < 1e-8,
        "CondExp FullRegressionVjp delta={cond_delta} vs fd4={fd_cond_delta}"
    );

    // 4. Multi-currency Bermudan via `exercise_ccy` + `eval_multi_ccy_amc_cg_aad`.
    let mc_berm_src = r#"
        event 0.5 {
            exercise_ccy(max(105.0 - spot(0), 0.0), 1, 0.5, 0.0 | 1.0, spot(0) / 100.0);
        }
        event 1.0 {
            pay_ccy(max(105.0 - spot(0), 0.0), 1, 1.0);
        }
    "#;
    let mc_berm_prog = parse_script_dsl(mc_berm_src).unwrap();
    let mc_env =
        MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0.03, 0.04], &[1.0, 1.15]).unwrap();
    let mc_berm = lower_to_compiled_multi_currency(
        &mc_berm_prog,
        &ScriptLoweringConfig::new(3.0, 0.0),
        &mc_env,
    )
    .unwrap();
    let mc_berm_res = mc_berm
        .eval_multi_ccy_amc_cg_aad(
            &[&tr_s[0], &tr_s[1]],
            None,
            &[&ev_s[0], &ev_s[1]],
            None,
            ridge,
            AmcAadMode::FullRegressionVjp,
        )
        .unwrap();
    let mut mc_berm_delta = 0.0;
    for d in 0..2 {
        for p in 0..n_ev {
            mc_berm_delta += mc_berm_res.d_eval_slots[d][p] * ev_ds[d][p];
        }
        for p in 0..n_tr {
            mc_berm_delta += mc_berm_res.d_train_slots[d][p] * tr_ds[d][p];
        }
    }
    let fd_mc_berm_delta = central_fd4(
        |s_in| {
            let (ts, _, _) = build_paths(s_in, sigma, &z_tr, n_tr);
            let (es, _, _) = build_paths(s_in, sigma, &z_ev, n_ev);
            mc_berm
                .eval_multi_ccy_amc_cg_aad(
                    &[&ts[0], &ts[1]],
                    None,
                    &[&es[0], &es[1]],
                    None,
                    ridge,
                    AmcAadMode::FrozenPolicyDanskin,
                )
                .unwrap()
                .mean_pv
        },
        s0,
        1e-3,
    );
    assert!(
        (mc_berm_delta - fd_mc_berm_delta).abs() < 1e-8,
        "Multi-ccy Bermudan FullRegressionVjp delta={mc_berm_delta} vs fd4={fd_mc_berm_delta}"
    );
    let _ = dates;
}

#[test]
fn amc_fits_nested_expectations_before_evaluating_their_consumers() {
    let prog = parse_script_dsl("event 1 { pay(1 / E(ln(E(spot() | 1)) | 1), 1); }").unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    let train = [1., 2., 3., 4., 5., 6., 7., 8., 9.];
    let eval = [23.; 11];
    let fit = script.fit_amc_cg(&[&train], 0.).unwrap();
    let result = script
        .eval_amc_cg_aad(&[&train], &[&eval], 0., AmcAadMode::FullRegressionVjp)
        .unwrap();
    let log_mean = 5_f64.ln();
    assert_eq!(fit, result.regression_betas);
    assert_eq!(
        script.eval_amc_cg_with_betas(&[&eval], &fit).unwrap(),
        result.eval_pvs
    );
    assert!((result.mean_pv - 1. / log_mean).abs() < 1e-14);
    assert_eq!(result.d_eval_slots_total, [0.]);
    for &d in &result.d_train_slots[0] {
        assert!((d + 1. / (9. * 5. * log_mean * log_mean)).abs() < 1e-14);
    }
    // Reject a genuine invalid logarithm after the first fit.
    assert!(script.fit_amc_cg(&[&[-1.; 9]], 0.).is_err());
}

#[test]
fn cached_conditionals_preserve_basis_and_target_derivatives_across_units() {
    let prog = parse_script_dsl("event 1 { pay(E(spot(0) | spot(1)), 1); }").unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    for s in [1., 1e308, 1e-310] {
        let train = [s; 4];
        let eval = [s; 2];
        let result = script
            .eval_amc_cg_aad(
                &[&train, &train],
                &[&eval, &eval],
                0.,
                AmcAadMode::FullRegressionVjp,
            )
            .unwrap();
        assert_eq!(result.mean_pv, s);
        assert_eq!(result.regression_betas[0], [1.]);
        assert_eq!(result.d_eval_slots[1], [0.5; 2]);
        assert_eq!(result.d_train_slots[0], [0.25; 4]);
        assert_eq!(result.d_train_slots[1], [-0.25; 4]);
    }
}

#[test]
fn saturated_exercise_has_zero_boundary_derivative_in_both_aad_modes() {
    for (h, y, seed) in [(1e308, -1e308, 1.), (1., -1., 1e308)] {
        let step = amc_lsmc_step_forward(&[h], &[y], &[1.], 1, 0., 1.).unwrap();
        assert_eq!(step.values, [h]);
        for mode in [
            AmcAadMode::FullRegressionVjp,
            AmcAadMode::FrozenPolicyDanskin,
        ] {
            let g = amc_lsmc_step_vjp(&[h], &[y], &[1.], 1, 0., 1., &step, &[seed], mode).unwrap();
            assert_eq!(g.bar_intrinsic, [seed]);
            assert_eq!(g.bar_continuation, [0.]);
            assert_eq!(g.bar_basis_phi, [0.]);
        }
    }
}

#[test]
fn weighted_barriers_keep_representable_slopes_at_extreme_widths() {
    // 15/16 (1 - (x/width)^2)^2 evaluated before rounding x/width.
    for (width, slopes) in [
        (
            1e-310,
            [0.9375, 0.6615000000000248, 1.3499921662587267e-16, 0.],
        ),
        (1e308, [0.9375, 0.6615, 1.3500000457756003e-16, 0.]),
    ] {
        let src = format!("event 1 {{ pay({width:e} * barrier(spot(), 0, {width:e}), 1); }}");
        let script = lower_to_compiled_multi_asset(
            &parse_script_dsl(&src).unwrap(),
            &ScriptLoweringConfig::default(),
        )
        .unwrap();
        let xs = [0., 0.4 * width, 0.999999994 * width, width];
        let (_, batch) = script.eval_f64x8_aad(&[&xs]).unwrap();
        for ((&x, &simd), slope) in xs.iter().zip(&batch[0]).zip(slopes) {
            let (_, scalar) = script.eval_path_aad(&[x]).unwrap();
            assert_eq!(scalar[0], simd);
            assert!((simd - slope).abs() <= 2e-15 * slope);
        }
    }
}

#[test]
fn exercise_boundary_risk_uses_the_payoff_scale_before_rounding() {
    let w = f64::MIN_POSITIVE / 8.;
    let step = amc_lsmc_step_forward(&[w / 2.], &[0.], &[1.], 1, 0., w).unwrap();
    let g = amc_lsmc_step_vjp(
        &[w / 2.],
        &[0.],
        &[1.],
        1,
        0.,
        w,
        &step,
        &[1.],
        AmcAadMode::FullRegressionVjp,
    )
    .unwrap();
    // At u = 1/2, dw/du = 135 / 256, and the exercise and continuation
    // deltas sum to one.
    let delta = step.exercise_weights[0] + 135. / 512.;
    assert_eq!(g.bar_intrinsic, [delta]);
    assert_eq!(g.bar_continuation, [1. - delta]);

    let prog = parse_script_dsl("event 1 { pay(spot(0) + spot(1), 1); }").unwrap();
    let mut script =
        lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    script.ssa =
        compile_multi_asset(&[MultiAssetExpr::Asset(0) + MultiAssetExpr::Asset(1)]).unwrap();
    script.ssa.instructions[2] = SsaOpcode::Exercise {
        dst: 2,
        intrinsic: 0,
        continuation: 1,
        half_width: w,
    };
    let h = [w / 2., 1e308, -1e308, 0.];
    let y = [0., -1e308, 1e308, 0.];
    let (_, batch) = script.eval_f64x8_aad(&[&h, &y]).unwrap();
    for (i, dx) in [delta, 1., 0., 0.5].into_iter().enumerate() {
        let (_, scalar) = script.eval_path_aad(&[h[i], y[i]]).unwrap();
        assert_eq!(scalar, [dx, 1. - dx]);
        assert_eq!(scalar, [batch[0][i], batch[1][i]]);
    }
}

#[test]
fn flat_forward_extrapolation_is_invariant_to_time_units() {
    for t in [1., 1e-310] {
        let dc = CurrencyDiscountCurve::LogLinearDfs {
            times: vec![0., t],
            dfs: vec![1., 0.5],
        };
        assert!((dc.df(2. * t).unwrap() - 0.25).abs() < 1e-15);
        let flat = CurrencyDiscountCurve::LogLinearDfs {
            times: vec![t],
            dfs: vec![1.],
        };
        assert_eq!(flat.df(1.).unwrap(), 1.);
    }
}

#[test]
fn conditional_regression_uses_only_paths_entering_the_branch() {
    let train = [2., 4., 2., 4.];
    for expr in [
        "spot()",
        "spot()*2*0.5",
        "exp(ln(spot()))",
        "spot()+spot()-spot()",
    ] {
        let src = format!("event 1 {{ if spot() > 3 {{ pay(E({expr} | 1), 1); }} }}");
        let prog = parse_script_dsl(&src).unwrap();
        for width in [0., 0.5] {
            let script =
                lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(width, 0.))
                    .unwrap();
            let result = script
                .eval_amc_cg_aad(&[&train], &[&[4.; 3]], 0., AmcAadMode::FullRegressionVjp)
                .unwrap();
            assert!((result.mean_pv - 4.).abs() < 1e-14);
            for (&actual, expected) in result.d_train_slots[0].iter().zip([0., 0.5, 0., 0.5]) {
                assert!((actual - expected).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn conditional_regression_excludes_paths_already_autocalled() {
    let src = "event 1 { autocall(spot(), 100, 0, 100, 1); }
               event 2 { exercise(10, 2 | 1); }
               event 3 { pay(E(exp(ln(spot())) | 1), 3); }";
    let prog = parse_script_dsl(src).unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(0., 0.)).unwrap();
    for dead in [1., 0., 100.] {
        let paths: &[&[f64]] = &[
            &[120., 120., 120., 80., 80.],
            &[100.; 5],
            &[dead, dead, dead, 20., 20.],
        ];
        let result = script
            .eval_amc_cg_aad(paths, paths, 0., AmcAadMode::FullRegressionVjp)
            .unwrap();
        assert!((result.mean_pv - 68.).abs() < 1e-13);
        assert_eq!(result.d_train_slots[2][..3], [0.; 3]);
        assert!((result.d_train_slots[2][3] - 0.2).abs() < 1e-14);
    }
}

#[test]
fn exercise_fit_excludes_prior_cash_without_cancelling_future_payments() {
    let source =
        "event 1 { pay(spot(), 1); } event 2 { exercise(0.5, 2 | 1); } event 3 { pay(spot(), 3); }";
    let prog = parse_script_dsl(source).unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(1., 0.)).unwrap();
    let evaluate = |cash| {
        script
            .eval_amc_cg_aad(
                &[&[cash; 9], &[1.; 9], &[1.; 9]],
                &[&[0.; 3], &[1.; 3], &[1.; 3]],
                0.,
                AmcAadMode::FullRegressionVjp,
            )
            .unwrap()
    };
    let expected = evaluate(0.);
    assert!((expected.regression_betas[0][0] - 1.).abs() < 1e-14);
    assert_eq!(expected.d_train_slots[0], [0.; 9]);
    assert!(expected.d_train_slots[2][0] > 0.);
    let frozen = script
        .eval_amc_cg_aad(
            &[&[1e16; 9], &[1.; 9], &[1.; 9]],
            &[&[0.; 3], &[1.; 3], &[1.; 3]],
            0.,
            AmcAadMode::FrozenPolicyDanskin,
        )
        .unwrap();
    assert_eq!(frozen.d_eval_slots[0], [1. / 3.; 3]);
    for cash in [1e16, -1e20] {
        let shifted = evaluate(cash);
        assert_eq!(shifted.regression_betas, expected.regression_betas);
        assert_eq!(shifted.mean_pv, expected.mean_pv);
        assert_eq!(shifted.d_train_slots, expected.d_train_slots);
    }
}

#[test]
fn amc_rejects_malformed_node_references_before_training_or_evaluation() {
    let prog = parse_script_dsl("event 1 { exercise(E(spot() | 1), 1 | 1); }").unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    let inputs: &[&[f64]] = &[&[1., 2., 3.]];
    let fit = script.fit_amc_cg(inputs, 0.).unwrap();
    for case in 0..9 {
        let mut bad = script.clone();
        let node = &mut bad.amc_nodes[0];
        match case {
            0 => node.id = u16::MAX,
            1 => node.basis_regs[0] = u16::MAX,
            2 => node.target_kind = AmcTargetKind::DirectReg(node.dst_reg),
            3 => node.dst_reg = 0,
            4 => node.event_idx = bad.num_events,
            5 => node.half_width = f64::NAN,
            _ => {
                let AmcTargetKind::ExerciseFuture {
                    ref mut weight_reg,
                    ref mut exercise_payoff_reg,
                    ref mut pv_before_reg,
                    ..
                } = bad.amc_nodes[1].target_kind
                else {
                    unreachable!()
                };
                if case == 6 {
                    *weight_reg = u16::MAX;
                } else if case == 7 {
                    *exercise_payoff_reg = 0;
                } else {
                    *pv_before_reg = 0;
                }
            }
        }
        assert!(bad.fit_amc_cg(inputs, 0.).is_err());
        assert!(bad.eval_amc_cg_with_betas(inputs, &fit).is_err());
        assert!(
            bad.eval_amc_cg_aad(inputs, inputs, 0., AmcAadMode::FullRegressionVjp)
                .is_err()
        );
    }
}

#[test]
fn amc_standard_error_respects_cash_units_even_when_squares_do_not_fit() {
    let prog = parse_script_dsl("event 1 { pay(spot(), 1); }").unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    for unit in [1e-200, 1., 1e200, f64::MAX] {
        let result = script
            .eval_amc_cg_aad(
                &[&[1.]],
                &[&[-unit, unit]],
                0.,
                AmcAadMode::FrozenPolicyDanskin,
            )
            .unwrap();
        assert_eq!(result.mean_pv, 0.);
        assert_eq!(result.std_err, unit);
    }
}

#[test]
fn amc_cg_survival_weighting_prevents_dead_path_autocall_bias_and_rejects_if_nested_exercise() {
    // 1. 60% of paths autocall at t = 1.0 for 100.0; surviving 40% receive 20.0 at t = 3.0.
    //    True continuation at t = 2.0 on surviving paths is identically 20.0 > 10.0, so surviving
    //    paths must NOT exercise early for 10.0 (true PV = 0.6*100 + 0.4*20 = 68.0).
    let src = "\
        event 1.0 { autocall(spot(), 100.0, 0.0, 100.0, 1.0); } \
        event 2.0 { exercise(10.0, 2.0, 0.0 | 1.0); } \
        event 3.0 { pay(20.0, 3.0); }";
    let prog = parse_script_dsl(src).unwrap();
    let cfg = ScriptLoweringConfig {
        discount_rate: 0.0,
        half_width: 0.0,
        historical: HistoricalFixings::default(),
        ..Default::default()
    };
    let compiled = lower_to_compiled_multi_asset(&prog, &cfg).unwrap();
    let n = 100;
    let mut s_t1 = vec![0.0; n];
    for (i, v) in s_t1.iter_mut().enumerate() {
        *v = if i < 60 { 120.0 } else { 80.0 };
    }
    let s_t2 = vec![100.0; n];
    let s_t3 = vec![100.0; n];
    let slices: [&[f64]; 3] = [&s_t1, &s_t2, &s_t3];
    let res = compiled
        .eval_amc_cg_aad(&slices, &slices, 1e-8, AmcAadMode::FullRegressionVjp)
        .unwrap();
    assert!(
        (res.mean_pv - 68.0).abs() < 1e-6,
        "dead-path continuation bias: got PV={} expected 68.0",
        res.mean_pv
    );

    // 2. Exercise nested inside If must be rejected cleanly at lowering time.
    let nested = "\
        event 1.0 { if spot() > 90.0 { exercise(10.0, 1.0 | 1.0); } else { pay(0.0, 1.0); } } \
        event 2.0 { pay(20.0, 2.0); }";
    let nested_prog = parse_script_dsl(nested).unwrap();
    assert!(lower_to_compiled_multi_asset(&nested_prog, &cfg).is_err());
}

#[test]
fn folding_respects_the_range_of_fitted_conditional_predictions() {
    let env = ScriptDomainEnv::single_asset(1., 2.)
        .unwrap()
        .with_half_width(0.);
    let paths = &[&[1., 2.][..]];
    // No intercept. The fit has slope (1+2)/(1+4) = 0.6, so one prediction exceeds its target.
    let p = parse_script_dsl("var y; event 1 { y=E(1 | spot()); if y>1.1 { pay(1,1); } }").unwrap();
    let folded = fold_constant_conditions(&p, &env).unwrap();
    assert_eq!(folded.eliminated_branches, 0);
    for value in [0.6, 1.2] {
        assert!(folded.report.final_var_bounds[0].contains(value));
    }
    for script in [&p, &folded.program] {
        let ssa =
            lower_to_compiled_multi_asset(script, &ScriptLoweringConfig::new(0., 0.)).unwrap();
        assert_eq!(
            ssa.eval_amc_cg_aad(paths, paths, 0., AmcAadMode::FullRegressionVjp)
                .unwrap()
                .eval_pvs,
            [0., 1.]
        );
        assert!(
            ssa.eval_amc_cg_with_betas(paths, &[vec![f64::MAX]])
                .is_err()
        );
    }
}

#[test]
fn all_compiled_paths_require_positive_fx_and_df_slots() {
    let p = parse_script_dsl("event 1 { pay_ccy(1,1,1); }").unwrap();
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0., 0.], &[1., 2.]).unwrap();
    let s = lower_to_compiled_multi_currency(&p, &ScriptLoweringConfig::default(), &env).unwrap();
    for path in [[1., 1., -2.], [1., -1., 2.], [1., 0., 2.], [1., 1., 0.]] {
        assert!(s.eval_path_aad(&path).is_err());
        assert!(
            s.eval_path_generic(&path.map(|v| Dual::<1>::variable(v, 0)))
                .is_err()
        );
        let batch = path.map(|x| [x; 9]);
        let rows = batch.each_ref().map(|r| &r[..]);
        assert!(s.eval_f64x8_aad(&rows).is_err());
        assert!(
            s.eval_amc_cg_aad(&rows, &rows, 0., AmcAadMode::FrozenPolicyDanskin)
                .is_err()
        );
    }
}

#[test]
fn pathwise_fx_delta_combines_units_before_rounding_the_ratio() {
    let p = parse_script_dsl("event 1 { pay_ccy(1e-310,1,1); }").unwrap();
    let env = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0., 0.], &[1., 1e-310])
        .unwrap()
        .with_pathwise_fx(1)
        .unwrap();
    let s = lower_to_compiled_multi_currency(&p, &ScriptLoweringConfig::default(), &env).unwrap();
    let scalar = s.eval_multi_ccy_path_aad(&[1.], Some(&[1.])).unwrap();
    assert_eq!(scalar.fx_currency_grads[1], 1.);
    let batch = s
        .eval_multi_ccy_soa_aad(&[&[1.; 9]], Some(&[&[1.; 9]]))
        .unwrap();
    assert_eq!(batch.fx_currency_grads[1], [1.; 9]);
}

#[test]
fn fuzzy_exercise_keeps_the_survival_tail_in_both_aad_modes() {
    let p =
        parse_script_dsl("event 1 { exercise(spot(),1,1 | 1); } event 2 {pay(spot(),2);}").unwrap();
    let s = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::new(0., 0.)).unwrap();
    let y = -0.999999;
    let t = (1. + y) * 0.5;
    let survive = t * t * t * (10. + t * (-15. + 6. * t));
    let slope = 15. * t * t * (1. - t) * (1. - t);
    let st = amc_lsmc_step_forward(&[0.], &[y], &[1.], 1, 0., 1.).unwrap();
    assert_eq!(st.values, [survive * y]);
    let val = eval_amc_lsmc_step_generic(&[0.], &[y], &[1.], 1, 0., 1.).unwrap();
    assert_eq!(val, st.values);
    for mode in [
        AmcAadMode::FullRegressionVjp,
        AmcAadMode::FrozenPolicyDanskin,
    ] {
        let full = mode == AmcAadMode::FullRegressionVjp;
        let g = amc_lsmc_step_vjp(&[0.], &[y], &[1.], 1, 0., 1., &st, &[1.], mode).unwrap();
        let expected = survive + if full { y * slope } else { 0. };
        assert!((g.bar_continuation[0] - expected).abs() <= 5e-15 * expected.abs());
        let a = s
            .eval_amc_cg_aad(&[&[0.], &[y]], &[&[0.], &[1e18]], 0., mode)
            .unwrap();
        assert_eq!(a.mean_pv, survive * 1e18);
        assert_eq!(a.d_eval_slots[1][0], survive);
        let h = if full { slope * 1e18 } else { 0. };
        assert!((a.d_eval_slots[0][0] - (1. - h)).abs() <= 5e-15 * h);
        assert!((a.d_train_slots[1][0] - h).abs() <= 5e-15 * h);
        for (h, y, want) in [(1e308, -1e308, 1e308), (-1e308, 1e308, 1e308)] {
            let result = s
                .eval_amc_cg_aad(&[&[0.], &[y]], &[&[h], &[y]], 0., mode)
                .unwrap();
            assert_eq!(result.mean_pv, want);
        }
    }
}

#[test]
fn adjacent_df_pillars_keep_the_last_forward_on_replay() {
    let p = parse_script_dsl("event 1 { pay_ccy(1,1,2); }").unwrap();
    let cfg = ScriptLoweringConfig::default();
    let base = MultiCurrencyLoweringEnv::from_flat_rates_and_fx(&[0., 0.], &[1., 1.]).unwrap();
    let compiled = lower_to_compiled_multi_currency(&p, &cfg, &base).unwrap();
    // D(2) = D(t) [D(t)/D(1)]^((2−t)/(t−1)), evaluated at 100 digits.
    for (first, expected) in [(0.98_f64, 0.5883655803744363), (0.215, 0.12021029643513496)] {
        let mut env = base.clone();
        let t = 1_f64.next_up();
        env.discount_curves[1] = CurrencyDiscountCurve::LogLinearDfs {
            times: vec![1., t],
            dfs: vec![first, first.next_down()],
        };
        let inputs = compiled
            .assemble_path_inputs_with_env(&[1.], &env, None)
            .unwrap();
        let replay = compiled.eval_path(&inputs).unwrap();
        assert!((replay - expected).abs() < 5e-16, "{replay} vs {expected}");
        let fresh = lower_to_compiled_multi_currency(&p, &cfg, &env).unwrap();
        let risk = fresh.eval_multi_ccy_path_aad(&[1.], None).unwrap();
        assert_eq!(risk.pv, replay);
        assert_eq!(risk.zero_rate_grads[1], -2. * replay);
    }
}
