use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
use ql_scripting::*;

fn assert_round_trip(src: &str) -> ScriptDslProgram {
    let prog = parse_script_dsl(src).expect("DSL source should parse");
    let formatted = format_script_dsl(&prog);
    let reparsed = parse_script_dsl(&formatted).expect("formatted DSL should re-parse");
    assert_eq!(reparsed, prog, "AST mismatch after format -> parse");
    assert_eq!(
        format_script_dsl(&reparsed),
        formatted,
        "formatter must be idempotent"
    );
    prog
}

#[test]
fn script_dimensions_reject_index_product_and_buffer_overflow() {
    let max = usize::MAX;
    for source in [
        format!("event 1 {{ pay(spot({max}), 1); }}"),
        format!("event 1 {{ pay_ccy(1, {max}, 1); }}"),
    ] {
        assert!(matches!(
            parse_script_dsl(&source),
            Err(ScriptParseError::InvalidNumber { .. })
        ));
    }

    let cfg = ScriptLoweringConfig::default();
    let max_floats = isize::MAX as usize / size_of::<f64>();
    for asset in [usize::MAX / 2, max_floats] {
        let prog = parse_script_dsl(&format!(
            "event 1 {{ pay(spot({asset}), 1); }} event 2 {{ pay(1, 2); }}"
        ))
        .unwrap();
        assert!(lower_to_compiled_multi_asset(&prog, &cfg).is_err());
        assert!(compile_dsl_fuzzy(&prog, 0., HistoricalFixings::default()).is_err());
    }

    // Slot counts that fit f64 but overflow the SoA slice table or interval buffer.
    let max_intervals = isize::MAX as usize / size_of::<IntervalBounds>();
    let prog = parse_script_dsl(&format!("event 1 {{ pay(spot({max_intervals}), 1); }}")).unwrap();
    assert!(lower_to_compiled_multi_asset(&prog, &cfg).is_err());
    let prog = parse_script_dsl(&format!("event 1 {{ pay_ccy(1, {max_intervals}, 1); }}")).unwrap();
    let env = ScriptDomainEnv::single_asset(1., 2.).unwrap();
    assert!(analyze_script_domains(&prog, &env).is_err());
}

#[test]
fn fuzzy_union_preserves_a_true_operand_and_skips_the_dead_divisor() {
    let prog = parse_script_dsl(
        "event 1 {
            if (spot(0) >= 1 or spot(1) >= 1) { pay(3 * spot(0), 1); }
            else { pay(min(1 / spot(2), 1), 1); }
        }",
    )
    .unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(1., 0.)).unwrap();
    // Either operand may be fully true. One interior path needs both payoffs.
    let x = [2., 2., 0.01, 0.05, 2., 1., 2., 0.1, 2.];
    let y = [0.01, 0.05, 2., 2., 0.1, 1., 1., 2., 0.01];
    let z = [0., 0., 0., 0., 0., 2., 0., 0., 0.];
    let batch = &[&x[..], &y[..], &z[..]];
    let (pvs, grads) = script.eval_f64x8_aad(batch).unwrap();
    assert_eq!(script.eval_f64x8(batch).unwrap(), pvs);
    for i in 0..x.len() {
        let path = [x[i], y[i], z[i]];
        let duals = std::array::from_fn::<_, 3, _>(|j| Dual::<3>::variable(path[j], j));
        let reference = evaluate_dsl_generic(&prog, 1., None, &duals, &[], &[])
            .unwrap()
            .domestic_total;
        assert_eq!(
            script.eval_path_generic(&duals).unwrap().into_parts(),
            reference.into_parts()
        );
        assert_eq!(script.eval_path(&path).unwrap(), reference.val());
        let (pv, grad) = script.eval_path_aad(&path).unwrap();
        assert_eq!(pv, reference.val());
        assert_eq!(grad, reference.d);
        assert_eq!(pvs[i], pv);
        for (row, d) in grads.iter().zip(grad) {
            assert_eq!(row[i], d);
        }
    }
    // Both branches remain live inside the transition, even if the weight rounds to one.
    for x in [1., 1.999999] {
        assert!(script.eval_path(&[x, 0., 0.]).is_err());
        assert!(script.eval_path_generic(&[x, 0., 0.]).is_err());
        assert!(
            script
                .eval_f64x8_aad(&[&[x; 9], &[0.; 9], &[0.; 9]])
                .is_err()
        );
    }
}

#[test]
fn nested_arithmetic_masks_only_inactive_paths() {
    let prog = parse_script_dsl(
        "event 1 {
            if (spot(0) < 1) {
                if (spot(1) >= 1) { pay(min(1e308 * spot(1), 100), 1); }
            } else { pay(5, 1); }
        }",
    )
    .unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(1., 0.)).unwrap();
    let batch = &[&[2.; 9][..], &[2.; 9][..]];
    assert_eq!(script.eval_path_generic(&[2., 2.]).unwrap(), 5.);
    assert_eq!(script.eval_path_aad(&[2., 2.]).unwrap(), (5., vec![0.; 2]));
    assert_eq!(
        script.eval_f64x8_aad(batch).unwrap(),
        (vec![5.; 9], vec![vec![0.; 9]; 2])
    );
    for x in [0., 1., 1.999999] {
        assert!(script.eval_path(&[x, 2.]).is_err());
        assert!(script.eval_path_generic(&[x, 2.]).is_err());
        assert!(script.eval_f64x8(&[&[x; 9], &[2.; 9]]).is_err());
    }

    // The mask has zero derivative even when its incoming adjoint overflows.
    let prog = parse_script_dsl("event 1 { if (spot(0) >= 1) { pay((1e308 - spot(1)) * 2, 1); } }")
        .unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    assert_eq!(
        script.eval_path_aad(&[2., 1e308]).unwrap(),
        (0., vec![0., -2.])
    );
    let batch = &[&[2.; 9][..], &[1e308; 9][..]];
    assert_eq!(
        script.eval_f64x8_aad(batch).unwrap().1,
        [vec![0.; 9], vec![-2.; 9]]
    );
}

#[test]
fn compiled_ssa_rejects_nonfinite_intermediates_hidden_by_min() {
    let program = parse_script_dsl("event 1 { pay(min(spot(0) / spot(1), 1), 1); }").unwrap();
    let script =
        lower_to_compiled_multi_asset(&program, &ScriptLoweringConfig::new(0., 0.)).unwrap();
    let valid: [&[f64]; 2] = [&[1.; 11], &[2.; 11]];
    assert_eq!(script.eval_f64x8(&valid).unwrap(), [0.5; 11]);
    assert_eq!(script.eval_f64x8_aad(&valid).unwrap().0, [0.5; 11]);

    for (a, b) in [(1., 0.), (0., 0.), (f64::MAX, 0.5)] {
        assert!(script.eval_path_generic(&[a, b]).is_err());
        assert!(script.eval_path(&[a, b]).is_err());
        assert!(script.eval_path_aad(&[a, b]).is_err());
        for lane in [0, 7, 8, 10] {
            let mut numerators = [1.; 11];
            let mut denominators = [2.; 11];
            numerators[lane] = a;
            denominators[lane] = b;
            let batch: [&[f64]; 2] = [&numerators, &denominators];
            assert!(script.eval_f64x8(&batch).is_err());
            assert!(script.eval_soa_aad(&batch).is_err());
            assert!(script.eval_f64x8_aad(&batch).is_err());
            assert!(
                script
                    .eval_f64x8_aad_with_adjoints(&batch, &[0.; 11])
                    .is_err()
            );
        }
    }
}

#[test]
fn compiled_layout_mismatches_return_errors_across_evaluators() {
    let prog =
        parse_script_dsl("event 1 { pay(spot(1), 1); } event 2 { pay(spot(), 2); }").unwrap();
    let mut ssa = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    let mut fuzzy = compile_dsl_fuzzy(&prog, 0., HistoricalFixings::default()).unwrap();
    assert_eq!(prog.validate_fuzzy(0., &fuzzy.historical).unwrap(), (2, 1));
    let slices: [&[f64]; 2] = [&[1.; 8], &[2.; 8]];
    for assets in [1, usize::MAX] {
        ssa.num_assets = assets;
        fuzzy.num_assets = assets;
        assert!(ssa.eval_path(&[1., 2.]).is_err());
        assert!(ssa.eval_path_aad(&[1., 2.]).is_err());
        assert!(ssa.eval_path_generic(&[1., 2.]).is_err());
        assert!(ssa.eval_f64x8(&slices).is_err());
        assert!(ssa.eval_f64x8_aad(&slices).is_err());
        assert!(ssa.eval_soa_aad(&slices).is_err());
        assert!(evaluate_compiled_dsl_path(&fuzzy, &[1., 2.], &[], &[]).is_err());
    }
}

#[test]
fn interval_cash_and_folded_branches_keep_event_and_block_subtotals() {
    let env = ScriptDomainEnv::single_asset(1., 1.).unwrap();
    for (script, path) in [
        (
            "event 0.5 { pay(-1e20,1); } event 1 { pay(1e20,1); pay(1,1); }",
            &[1., 1.][..],
        ),
        (
            "event 1 { pay(-1e20,1); if spot()>0 { pay(1e20,1); pay(1,1); } }",
            &[1.][..],
        ),
        (
            "event 1 { pay(-1e20,1); if spot()<0 {} else { pay(1e20,1); pay(1,1); } }",
            &[1.][..],
        ),
        (
            "event 1 { if spot()>0 { pay(1e20,1); pay(1,1); } pay(-1e20,1); }",
            &[1.][..],
        ),
        (
            "event 1 { if spot()<0 {} else { pay(1e20,1); pay(1,1); } pay(-1e20,1); }",
            &[1.][..],
        ),
    ] {
        let p = parse_script_dsl(script).unwrap();
        let folded = fold_constant_conditions(&p, &env).unwrap();
        let evaluate = |p| {
            evaluate_dsl_generic(p, 0., None, path, &[], &[])
                .unwrap()
                .domestic_total
        };
        // The inner subtotal rounds to 1e20 before the offsetting payment.
        let value = evaluate(&p);
        assert_eq!(value, 0.);
        assert_eq!(evaluate(&folded.program), value);
        assert!(folded.report.undiscounted_payoff_bounds[0].contains(value));
    }
}

#[test]
fn compiled_evaluators_recheck_the_observation_schedule_before_pricing() {
    let p = parse_script_dsl("event 1 { pay(spot(),1); } event 2 { pay(spot(),2); }").unwrap();
    let mut fuzzy = compile_dsl_fuzzy(&p, 0., HistoricalFixings::default()).unwrap();
    let mut ssa = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::default()).unwrap();
    for bad in [0.5, 1., f64::NAN] {
        fuzzy.program.events[1].time = bad;
        ssa.event_times[1] = bad;
        let calls = std::cell::Cell::new(0);
        let quote = evaluate_compiled_dsl_path_with_df(&fuzzy, &[3., 4.], &[], |_, _| {
            calls.set(calls.get() + 1);
            Ok(1.)
        });
        assert!(quote.is_err() && calls.get() == 0);
        assert!(ssa.eval_path(&[3., 4.]).is_err());
        assert!(ssa.eval_f64x8_aad(&[&[3.; 8], &[4.; 8]]).is_err());
    }
    ssa.event_times.pop();
    assert!(ssa.eval_path(&[3., 4.]).is_err());
}

#[test]
fn cashflow_settlement_is_distinct_from_a_synthetic_discount_time() {
    let mut p = parse_script_dsl("event 1 { pay(spot(),0); }").unwrap();
    assert!(!p.requires_batch_regression());
    // Probes can expose state at an event with a unit discount factor.
    let compiled = compile_dsl_fuzzy(&p, 0., HistoricalFixings::default()).unwrap();
    evaluate_compiled_dsl_path_with_df(&compiled, &[1.], &[], |_, time| {
        assert_eq!(time, 0.);
        Ok(1.)
    })
    .unwrap();
    let event = &mut p.events[0];
    let cutoff = 1.0_f64 - 2e-12;
    for (time, valid) in [
        (0., false),
        (cutoff.next_down(), false),
        (cutoff, true),
        (1., true),
        (2., true),
        (f64::NAN, false),
    ] {
        let DslStmt::Pay { discount_time, .. } = &mut event.statements[0] else {
            unreachable!()
        };
        *discount_time = time;
        assert_eq!(event.validate_payment_times().is_ok(), valid);
    }
}

#[test]
fn domain_requirements_skip_seasoned_constants_and_report_first_live_asset() {
    let p = parse_script_dsl(
        "event 1 { if hist(8,-1,1)>0 {pay(2,1);} else { exercise(1,1 | spot(4),spot(6)); } }",
    )
    .unwrap();
    let env = ScriptDomainEnv::single_asset(0., 1.).unwrap();
    assert_eq!(
        analyze_script_domains(&p, &env).unwrap_err(),
        ScriptDomainError::MissingAssetDomain {
            asset: 4,
            available: 1
        }
    );
}

#[test]
fn single_path_evaluation_rejects_batch_operations_before_requesting_discounts() {
    for body in ["exercise(1, 1 | 1);", "pay(ln(E(spot() | 1)), 1);"] {
        let src = format!("event 1 {{ if spot() > 0 {{ pay(5, 1); }} else {{ {body} }} }}");
        let prog = parse_script_dsl(&src).unwrap();
        assert!(prog.requires_batch_regression());
        let compiled = compile_dsl_fuzzy(&prog, 0., HistoricalFixings::default()).unwrap();
        assert!(
            evaluate_compiled_dsl_path_with_df(&compiled, &[1.], &[], |_, _| panic!(
                "unreachable discount"
            ))
            .is_err()
        );
    }
}

#[test]
fn single_path_discounts_must_be_positive_and_finite_even_on_zero_cash() {
    for stmt in ["pay(0, 1);", "autocall(spot(), 4, 0, 5, 1);"] {
        let prog = parse_script_dsl(&format!("event 1 {{ {stmt} }}")).unwrap();
        let compiled = compile_dsl_fuzzy(&prog, 0., HistoricalFixings::default()).unwrap();
        for df in [0., -1., f64::NAN] {
            assert!(
                evaluate_compiled_dsl_path_with_df(&compiled, &[1.], &[], |_, _| Ok(df)).is_err()
            );
        }
    }
}

#[test]
fn round_trip_parser_and_formatter_across_exotic_families() {
    // 1. Seasoned + live arithmetic Asian call option (with // and # comments)
    let asian_src = r#"
        // Seasoned Asian call with one historical observation and two live dates
        var running_sum = 0.0;

        event 0.5 {
            # Add seasoned fixing t <= 0 and first live spot()
            running_sum = hist(0, -0.25, 98.0) + spot();
        }

        event 1.0 {
            running_sum = running_sum + spot(0);
            pay(100.0 * max(running_sum / 3.0 - 100.0, 0.0), 1.0);
        }
    "#;
    let asian_prog = assert_round_trip(asian_src);
    assert_eq!(asian_prog.num_assets(), 1);
    assert_eq!(asian_prog.num_currencies(), 1);

    // Compare purely live 2-step Asian call against ScriptedProduct::asian_call
    let live_asian_src = r#"
        var acc = 0.0;
        event 0.5 {
            acc = spot();
        }
        event 1.0 {
            acc = acc + spot(0);
            pay(10.0 * max(acc / 2.0 - 100.0, 0.0), 1.0);
        }
    "#;
    let live_asian = assert_round_trip(live_asian_src);
    let ref_asian =
        BytecodeProgram::compile(&ScriptedProduct::asian_call(vec![0.5, 1.0], 100.0, 10.0));
    let mut vm_vars = vec![0.0; ref_asian.num_vars];
    let mut vm_stack = Vec::new();
    let spots = [104.0, 112.0];
    let rate = 0.03;
    let ref_pv = ref_asian.eval_path(&spots, rate, &mut vm_vars, &mut vm_stack);
    let dsl_pv = evaluate_dsl_generic(&live_asian, 0.0, None, &spots, &[rate], &[])
        .unwrap()
        .domestic_total;
    assert!(
        (dsl_pv - ref_pv).abs() < 1e-12,
        "dsl={dsl_pv}, ref={ref_pv}"
    );

    // 2. Two-asset Worst-of Phoenix Autocallable with memory coupon & knock-in put
    let phoenix_src = r#"
        var memory_cpn = 0.0;

        event 0.5 {
            if (min(spot(0), spot(1)) >= 80.0) {
                pay(100.0 * (0.04 + memory_cpn), 0.5);
                memory_cpn = 0.0;
            } else {
                memory_cpn = memory_cpn + 0.04;
            }
            autocall(min(spot(0), spot(1)), 105.0, 2.0, 100.0, 0.5);
        }

        event 1.0 {
            if (spot(0) >= 80.0 && spot(1) >= 80.0) {
                pay(100.0 * (0.04 + memory_cpn), 1.0);
            } else {
                if (not (min(spot(0), spot(1)) >= 65.0)) {
                    pay(100.0 * (min(spot(0), spot(1)) / 100.0), 1.0);
                } else {
                    pay(100.0, 1.0);
                }
            }
        }
    "#;
    let phoenix_prog = assert_round_trip(phoenix_src);
    assert_eq!(phoenix_prog.num_assets(), 2);

    // 3. Target Redemption Note (TARN) matching ScriptedProduct::tarn
    let tarn_src = r#"
        var accrued = 0.0;
        var coupon = 0.0;

        event 0.5 {
            coupon = min(max(spot(0) - 100.0, 0.0), max(5.0 - accrued, 0.0));
            pay(1.0 * coupon, 0.5);
            accrued = accrued + coupon;
            autocall(accrued + 0.5, 5.0, 0.5, 1.0, 0.5);
        }

        event 1.0 {
            coupon = min(max(spot(0) - 100.0, 0.0), max(5.0 - accrued, 0.0));
            pay(1.0 * coupon, 1.0);
            accrued = accrued + coupon;
            autocall(accrued + 0.5, 5.0, 0.5, 1.0, 1.0);
        }

        event 1.5 {
            coupon = min(max(spot(0) - 100.0, 0.0), max(5.0 - accrued, 0.0));
            pay(1.0 * coupon, 1.5);
            accrued = accrued + coupon;
            autocall(accrued + 0.5, 5.0, 0.5, 1.0, 1.5);
        }
    "#;
    let tarn_prog = assert_round_trip(tarn_src);
    let tarn_compiled =
        lower_to_compiled_multi_asset(&tarn_prog, &ScriptLoweringConfig::new(0.5, 0.0)).unwrap();
    let tarn_pv = tarn_compiled.eval_path(&[110.0, 110.0, 110.0]).unwrap();
    assert!((tarn_pv - 6.0).abs() < 1e-12, "tarn_pv={tarn_pv}");

    // 4. Snowball structured note with barrier(), smooth_step(), fixing(), and unary negation
    let snowball_src = r#"
        var cpn_rate = 0.03;
        var floor_adj = -0.01;

        event 0.5 {
            if (spot(0) >= 85.0 and spot(0) <= 120.0) {
                cpn_rate = cpn_rate + 0.015 * barrier(spot(0), 90.0, 2.5);
            } else {
                cpn_rate = max(0.0, -floor_adj * smooth_step(spot(0), fixing(0, 0) * 0.9, 2.0));
            }
            pay(1000.0 * cpn_rate, 0.5);
        }

        event 1.0 {
            if (!(spot(0) < 85.0 || spot(0) > 125.0)) {
                cpn_rate = cpn_rate + 0.02 * smooth_step(spot(0), fixing(0, 0), 3.0);
            }
            pay(1000.0 * (1.0 + cpn_rate), 1.0);
        }
    "#;
    let _ = assert_round_trip(snowball_src);

    // 5. Multi-currency range accrual (USD = 0, EUR = 1, GBP = 2)
    let mccy_src = r#"
        var usd_days = 0.0;
        var eur_days = 0.0;

        event 0.5 {
            if (spot(0) > 95.0 and spot(0) < 110.0) {
                usd_days = usd_days + 0.5;
            }
            if (spot(1) >= 90.0 and spot(1) <= 115.0) {
                eur_days = eur_days + 0.5;
            }
            pay_ccy(50.0 * eur_days, 1, 0.5);
        }

        event 1.0 {
            pay(100.0 * usd_days, 1.0);
            pay_ccy(75.0 * eur_days, 1, 1.0);
            pay_ccy(25.0 * barrier(spot(2), 100.0, 2.0), 2, 1.0);
        }
    "#;
    let mccy_prog = assert_round_trip(mccy_src);
    assert_eq!(mccy_prog.num_assets(), 3);
    assert_eq!(mccy_prog.num_currencies(), 3);

    // Programmatic AST associativity & unary negation round-trip preservation
    let manual_prog = ScriptDslProgram {
        vars: vec![ScriptVarDecl {
            name: "x".into(),
            initial_value: -0.0,
        }],
        events: vec![DslEvent {
            time: 0.25,
            statements: vec![
                DslStmt::Assign {
                    var: 0,
                    expr: DslExpr::Sub(
                        Box::new(DslExpr::Add(
                            Box::new(DslExpr::Const(1.0)),
                            Box::new(DslExpr::Add(
                                Box::new(DslExpr::Const(2.0)),
                                Box::new(DslExpr::Const(3.0)),
                            )),
                        )),
                        Box::new(DslExpr::Neg(Box::new(DslExpr::Const(4.0)))),
                    ),
                },
                DslStmt::If {
                    cond: DslCond::And(
                        Box::new(DslCond::Or(
                            Box::new(DslCond::Compare {
                                lhs: DslExpr::Spot(0),
                                op: CmpOp::Gt,
                                rhs: DslExpr::Const(90.0),
                            }),
                            Box::new(DslCond::Compare {
                                lhs: DslExpr::Var(0),
                                op: CmpOp::Le,
                                rhs: DslExpr::Const(10.0),
                            }),
                        )),
                        Box::new(DslCond::And(
                            Box::new(DslCond::Compare {
                                lhs: DslExpr::Spot(0),
                                op: CmpOp::Ge,
                                rhs: DslExpr::Const(80.0),
                            }),
                            Box::new(DslCond::Compare {
                                lhs: DslExpr::Spot(0),
                                op: CmpOp::Lt,
                                rhs: DslExpr::Const(150.0),
                            }),
                        )),
                    ),
                    then_body: vec![DslStmt::Pay {
                        amount: DslExpr::Div(
                            Box::new(DslExpr::Var(0)),
                            Box::new(DslExpr::Mul(
                                Box::new(DslExpr::Const(2.0)),
                                Box::new(DslExpr::Const(5.0)),
                            )),
                        ),
                        currency_index: 0,
                        discount_time: 0.25,
                    }],
                    else_body: vec![],
                },
            ],
        }],
    };
    let manual_text = format_script_dsl(&manual_prog);
    assert_eq!(parse_script_dsl(&manual_text), Ok(manual_prog));
}

#[test]
fn structured_syntax_errors_report_variants_and_spans() {
    // 1. DuplicateVariable
    let err = parse_script_dsl("var acc = 0.0;\nvar acc = 1.0;\nevent 1.0 { pay(acc, 1.0); }")
        .unwrap_err();
    assert_eq!(
        err,
        ScriptParseError::DuplicateVariable {
            span: ScriptSpan { line: 2, column: 5 },
            name: "acc".into(),
        }
    );
    assert_eq!(err.span(), ScriptSpan { line: 2, column: 5 });

    // 2. InvalidEventOrder (equal, decreasing, and negative times)
    let err =
        parse_script_dsl("event 0.5 { pay(1.0, 0.5); }\nevent 0.5 { pay(1.0, 0.5); }").unwrap_err();
    assert!(matches!(
        err,
        ScriptParseError::InvalidEventOrder {
            span: ScriptSpan { line: 2, column: 7 },
            ..
        }
    ));

    let err = parse_script_dsl("event 1.0 { pay(1.0, 1.0); }\nevent 0.75 { pay(1.0, 0.75); }")
        .unwrap_err();
    assert!(matches!(err, ScriptParseError::InvalidEventOrder { .. }));

    let err = parse_script_dsl("event -0.25 { pay(1.0, 0.0); }").unwrap_err();
    assert!(matches!(err, ScriptParseError::InvalidEventOrder { .. }));

    // 3. UnknownIdentifier (variable in expr, assignment target, and unknown function)
    let err = parse_script_dsl("event 1.0 {\n    pay(missing_var + 1.0, 1.0);\n}").unwrap_err();
    assert_eq!(
        err,
        ScriptParseError::UnknownIdentifier {
            span: ScriptSpan { line: 2, column: 9 },
            name: "missing_var".into(),
        }
    );

    let err = parse_script_dsl("event 1.0 {\n    ghost = 1.0;\n}").unwrap_err();
    assert_eq!(
        err,
        ScriptParseError::UnknownIdentifier {
            span: ScriptSpan { line: 2, column: 5 },
            name: "ghost".into(),
        }
    );

    let err = parse_script_dsl("event 1.0 {\n    pay(foo(1.0), 1.0);\n}").unwrap_err();
    assert_eq!(
        err,
        ScriptParseError::UnknownIdentifier {
            span: ScriptSpan { line: 2, column: 9 },
            name: "foo".into(),
        }
    );

    // 4. UnterminatedBlock (`{` and `(`)
    let err = parse_script_dsl("event 1.0 {\n    pay(10.0, 1.0);\n").unwrap_err();
    assert_eq!(
        err,
        ScriptParseError::UnterminatedBlock {
            span: ScriptSpan {
                line: 1,
                column: 11
            },
            delimiter: '{',
        }
    );

    let err = parse_script_dsl("event 1.0 {\n    pay(10.0, 1.0\n").unwrap_err();
    assert_eq!(
        err,
        ScriptParseError::UnterminatedBlock {
            span: ScriptSpan { line: 2, column: 8 },
            delimiter: '(',
        }
    );

    // 5. InvalidNumber (malformed float, bad exponent, fractional index, negative half_width)
    let err = parse_script_dsl("event 1.0 { pay(12.34.56, 1.0); }").unwrap_err();
    assert!(matches!(err, ScriptParseError::InvalidNumber { .. }));

    let err = parse_script_dsl("event 1.0 { pay(1e+, 1.0); }").unwrap_err();
    assert!(matches!(err, ScriptParseError::InvalidNumber { .. }));

    let err = parse_script_dsl("event 1.0 { pay(spot(1.5), 1.0); }").unwrap_err();
    assert!(matches!(err, ScriptParseError::InvalidNumber { .. }));

    let err =
        parse_script_dsl("event 1.0 { pay(barrier(spot(0), 100.0, -1.0), 1.0); }").unwrap_err();
    assert!(matches!(err, ScriptParseError::InvalidNumber { .. }));

    // 6. ArityMismatch
    for (bad_src, expected_callee) in [
        ("event 1.0 { pay(spot(0, 1), 1.0); }", "spot"),
        ("event 1.0 { pay(min(1.0), 1.0); }", "min"),
        ("event 1.0 { pay(max(1.0, 2.0, 3.0), 1.0); }", "max"),
        ("event 1.0 { pay(10.0); }", "pay"),
        ("event 1.0 { pay_ccy(10.0, 1); }", "pay_ccy"),
        ("event 1.0 { autocall(spot(0), 100.0); }", "autocall"),
    ] {
        let err = parse_script_dsl(bad_src).unwrap_err();
        match err {
            ScriptParseError::ArityMismatch { callee, .. } => {
                assert_eq!(callee, expected_callee);
            }
            other => panic!("expected ArityMismatch for `{bad_src}`, got {other:?}"),
        }
    }

    // 7. UnexpectedToken (missing semicolon / missing comparator)
    let err = parse_script_dsl("event 1.0 {\n    pay(10.0, 1.0)\n}").unwrap_err();
    assert!(matches!(err, ScriptParseError::UnexpectedToken { .. }));

    let err = parse_script_dsl("event 1.0 {\n    if (spot(0)) { pay(1.0, 1.0); }\n}").unwrap_err();
    assert!(matches!(err, ScriptParseError::UnexpectedToken { .. }));
}

#[test]
fn domain_analysis_interval_propagation_and_division_guards() {
    // Unguarded division whose denominator straddles 0.0 must be rejected
    let unguarded = parse_script_dsl(
        r#"
        event 1.0 {
            pay(100.0 / (spot(0) - 100.0), 1.0);
        }
        "#,
    )
    .unwrap();
    let env = ScriptDomainEnv::single_asset(80.0, 120.0).unwrap();
    let err = analyze_script_domains(&unguarded, &env).unwrap_err();
    assert_eq!(
        err,
        ScriptDomainError::DivisionByZeroInterval {
            lo: -20.0,
            hi: 20.0,
        }
    );

    // Guarding via max(..., 0.5) keeps denominator in [0.5, 20.0] -> accepted
    let max_guarded = parse_script_dsl(
        r#"
        event 1.0 {
            pay(100.0 / max(spot(0) - 100.0, 0.5), 1.0);
        }
        "#,
    )
    .unwrap();
    let rep_max = analyze_script_domains(&max_guarded, &env).unwrap();
    assert!(rep_max.undiscounted_payoff_bounds[0].lo <= 5.0 + 1e-12);
    assert!(rep_max.undiscounted_payoff_bounds[0].hi >= 200.0 - 1e-12);

    // Guarding via conditional `if (spot(0) >= 110.0)` with half_width = 2.0:
    // active fuzzy branch has spot(0) >= 108.0 -> spot(0) - 100.0 in [8.0, 20.0] -> accepted!
    let branch_guarded = parse_script_dsl(
        r#"
        var ratio = 0.0;
        event 1.0 {
            if (spot(0) >= 110.0) {
                ratio = 100.0 / (spot(0) - 100.0);
            } else {
                ratio = -5.0;
            }
            pay(ratio, 1.0);
        }
        "#,
    )
    .unwrap();
    let env_hw2 = ScriptDomainEnv::single_asset(80.0, 120.0)
        .unwrap()
        .with_half_width(2.0);
    let rep_branch = analyze_script_domains(&branch_guarded, &env_hw2).unwrap();
    // Join of then=[5.0, 12.5] and else=[-5.0, -5.0] is [-5.0, 12.5]
    assert!((rep_branch.final_var_bounds[0].lo - (-5.0)).abs() < 1e-12);
    assert!((rep_branch.final_var_bounds[0].hi - 12.5).abs() < 1e-12);

    // Even at spot = 100.0 (where unguarded denominator would be 0), both evaluators stay finite!
    let compiled_ssa =
        lower_to_compiled_multi_asset(&branch_guarded, &ScriptLoweringConfig::new(2.0, 0.0))
            .unwrap();
    assert!((compiled_ssa.eval_path(&[100.0]).unwrap() - (-5.0)).abs() < 1e-12);
    let generic_at_100 =
        evaluate_dsl_generic(&branch_guarded, 2.0, None, &[100.0], &[], &[]).unwrap();
    assert!((generic_at_100.domestic_total - (-5.0)).abs() < 1e-12);

    // If half_width = 15.0, the fuzzy band of `spot(0) >= 110.0` extends down to 95.0,
    // so `spot(0) - 100.0` straddles 0.0 while w > 0 -> rejected!
    let env_hw15 = ScriptDomainEnv::single_asset(80.0, 120.0)
        .unwrap()
        .with_half_width(15.0);
    assert!(matches!(
        analyze_script_domains(&branch_guarded, &env_hw15),
        Err(ScriptDomainError::DivisionByZeroInterval { .. })
    ));

    // Lognormal k-sigma envelope soundness & MissingAssetDomain check
    let spec = AssetDomainSpec::lognormal_envelope(100.0, 0.03, 0.01, 0.25, 2.0, 4.0).unwrap();
    assert!(spec.bounds.lo > 0.0 && spec.bounds.lo < 100.0);
    assert!(spec.bounds.hi > 100.0);

    let two_asset_script = parse_script_dsl("event 1.0 { pay(spot(0) + spot(1), 1.0); }").unwrap();
    let one_asset_env = ScriptDomainEnv::new(vec![spec]);
    assert_eq!(
        analyze_script_domains(&two_asset_script, &one_asset_env),
        Err(ScriptDomainError::MissingAssetDomain {
            asset: 1,
            available: 1,
        })
    );
}

#[test]
fn dead_branch_folding_eliminates_unreachable_branches_and_shrinks_ssa() {
    let src = r#"
        var bonus = 0.0;

        event 0.5 {
            if (spot(0) > 100.0) {
                bonus = (spot(0) - 100.0) * 0.5;
            } else {
                bonus = (100.0 - spot(0)) * 2.0 + 999.0;
            }

            if (spot(0) <= 95.0) {
                pay(500.0, 0.5);
            } else {
                pay(10.0, 0.5);
            }
        }

        event 1.0 {
            if (spot(0) >= 160.0) {
                pay(bonus + 25.0, 1.0);
            } else {
                pay(bonus + 5.0, 1.0);
            }
        }
    "#;
    let prog = parse_script_dsl(src).unwrap();
    let half_width = 2.0;
    let env = ScriptDomainEnv::single_asset(120.0, 200.0)
        .unwrap()
        .with_half_width(half_width);

    let report = analyze_script_domains(&prog, &env).unwrap();
    assert_eq!(report.conditions.len(), 3);
    assert_eq!(report.conditions[0].status, ConditionStatus::AlwaysTrue);
    assert_eq!(report.conditions[1].status, ConditionStatus::AlwaysFalse);
    assert_eq!(
        report.conditions[2].status,
        ConditionStatus::FuzzyBoundary {
            margin_lo: -40.0,
            margin_hi: 40.0,
        }
    );

    let folded = fold_constant_conditions(&prog, &env).unwrap();
    assert_eq!(folded.eliminated_branches, 2);
    // Folded AST itself round-trips cleanly through formatter & parser
    let _ = assert_round_trip(&format_script_dsl(&folded.program));

    let cfg = ScriptLoweringConfig::new(half_width, 0.03);
    let unpruned_ssa = lower_to_compiled_multi_asset(&prog, &cfg).unwrap();
    let pruned_ssa = lower_to_compiled_multi_asset(&folded.program, &cfg).unwrap();
    assert!(
        pruned_ssa.instruction_count() < unpruned_ssa.instruction_count(),
        "expected SSA instruction count to decrease: pruned={} vs unpruned={}",
        pruned_ssa.instruction_count(),
        unpruned_ssa.instruction_count()
    );

    let compiled_unpruned =
        compile_dsl_fuzzy(&prog, half_width, HistoricalFixings::default()).unwrap();
    let compiled_pruned =
        compile_dsl_fuzzy(&folded.program, half_width, HistoricalFixings::default()).unwrap();

    for path in [
        [120.0, 125.0],
        [135.0, 159.2],
        [160.0, 160.5],
        [185.0, 200.0],
    ] {
        let (pv_u, grad_u) = unpruned_ssa.eval_path_aad(&path).unwrap();
        let (pv_p, grad_p) = pruned_ssa.eval_path_aad(&path).unwrap();
        assert!((pv_u - pv_p).abs() < 1e-13, "pv_u={pv_u}, pv_p={pv_p}");
        for j in 0..2 {
            assert!(
                (grad_u[j] - grad_p[j]).abs() < 1e-13,
                "grad mismatch at {j}: {} vs {}",
                grad_u[j],
                grad_p[j]
            );
        }

        let gen_u = evaluate_compiled_dsl_path(&compiled_unpruned, &path, &[0.03], &[])
            .unwrap()
            .domestic_total;
        let gen_p = evaluate_compiled_dsl_path(&compiled_pruned, &path, &[0.03], &[])
            .unwrap()
            .domestic_total;
        assert!((gen_u - pv_p).abs() < 1e-13);
        assert!((gen_p - pv_p).abs() < 1e-13);
    }
}

#[test]
fn fuzzy_if_conversion_converges_to_crisp_indicator_as_half_width_vanishes() {
    let src = r#"
        var mem = 0.0;

        event 0.5 {
            if (min(spot(0), spot(1)) >= 95.0) {
                pay(5.0 + mem, 0.5);
                mem = 0.0;
            } else {
                mem = mem + 5.0;
            }
            autocall(min(spot(0), spot(1)), 105.0, 0.0, 100.0, 0.5);
        }

        event 1.0 {
            if (min(spot(0), spot(1)) >= 95.0) {
                pay(105.0 + mem, 1.0);
            } else {
                pay(min(spot(0), spot(1)), 1.0);
            }
        }
    "#;
    let prog = parse_script_dsl(src).unwrap();
    let rate = 0.02;

    // Test paths strictly away from thresholds 95.0 and 105.0:
    // Path A: step 0 worst-of = 96.2 (pays coupon 5, no autocall), step 1 worst-of = 94.1 (pays 94.1)
    // Path B: step 0 worst-of = 93.8 (misses coupon, mem = 5), step 1 worst-of = 96.4 (pays 110)
    // Path C: step 0 worst-of = 106.5 (pays coupon 5 + autocall 100 = 105, terminates)
    let paths = [
        (
            [96.2, 102.0, 94.1, 99.0],
            5.0 * (-0.02_f64 * 0.5).exp() + 94.1 * (-0.02_f64).exp(),
        ),
        ([93.8, 101.0, 96.4, 98.0], 110.0 * (-0.02_f64).exp()),
        ([106.5, 110.0, 80.0, 80.0], 105.0 * (-0.02_f64 * 0.5).exp()),
    ];

    let widths = [8.0, 3.0, 1.0, 0.25, 1e-3, 0.0];
    for (path, crisp_expected) in paths {
        let mut prev_err = f64::INFINITY;
        for hw in widths {
            let ssa =
                lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(hw, rate)).unwrap();
            let ssa_pv = ssa.eval_path(&path).unwrap();
            let gen_pv = evaluate_dsl_generic(&prog, hw, None, &path, &[rate], &[])
                .unwrap()
                .domestic_total;
            assert!(
                (ssa_pv - gen_pv).abs() < 1e-13,
                "SSA vs generic mismatch at hw={hw}: {ssa_pv} vs {gen_pv}"
            );
            let err = (gen_pv - crisp_expected).abs();
            assert!(
                err <= prev_err + 1e-12,
                "non-monotone convergence at hw={hw}: err={err}, prev_err={prev_err}"
            );
            prev_err = err;
            if hw <= 1e-3 {
                // Once half_width < min distance to barrier (0.9), C2 Hermite indicator is exact!
                assert!(
                    err < 1e-13,
                    "expected exact convergence at hw={hw}, err={err}"
                );
            }
        }
    }
}

#[test]
fn pathwise_greeks_dual_dual2_tapevar_match_central_fd_and_simd_aad() {
    // Two-asset, two-event script exercising active fuzzy transitions, nested state muxing,
    // boolean combinators (and / or / not), and smooth autocall survival weighting.
    let src = r#"
        var state_acc = 0.02;

        event 0.5 {
            if (spot(0) >= 100.0 and (spot(1) >= 98.0 or not (spot(0) < 103.0))) {
                state_acc = state_acc + 0.002 * (spot(0) - 95.0) + 0.001 * spot(1);
                pay(0.1 * spot(0) + state_acc, 0.5);
            } else {
                state_acc = state_acc + 0.0005 * spot(1);
                pay(0.05 * spot(1), 0.5);
            }
            autocall(0.5 * (spot(0) + spot(1)), 102.0, 25.0, 1.5 + state_acc, 0.5);
        }

        event 1.0 {
            if (spot(1) >= 101.0) {
                pay(1.0 + state_acc + 0.01 * (spot(0) + spot(1)), 1.0);
            } else {
                pay(0.8 + 0.5 * state_acc + 0.008 * spot(0), 1.0);
            }
        }
    "#;
    let prog = parse_script_dsl(src).unwrap();
    let half_width = 25.0;
    let rate = 0.03;
    let compiled_dsl = compile_dsl_fuzzy(&prog, half_width, HistoricalFixings::default()).unwrap();
    let compiled_ssa =
        lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(half_width, rate)).unwrap();

    // Base point strictly inside all fuzzy transition bands so 1st and 2nd derivatives are non-trivial
    let base: [f64; 4] = [101.5, 99.2, 103.4, 100.7];

    // 1. Forward Dual<4>
    let dual_spots: [Dual<4>; 4] = std::array::from_fn(|i| Dual::variable(base[i], i));
    let dual_res =
        evaluate_compiled_dsl_path(&compiled_dsl, &dual_spots, &[Dual::from_value(rate)], &[])
            .unwrap()
            .domestic_total;

    // 2. Forward second-order Dual2<4>
    let dual2_spots: [Dual2<4>; 4] = std::array::from_fn(|i| Dual2::variable(base[i], i));
    let dual2_res =
        evaluate_compiled_dsl_path(&compiled_dsl, &dual2_spots, &[Dual2::from_value(rate)], &[])
            .unwrap()
            .domestic_total;

    // 3. Reverse TapeVar<f64> with Hessian enabled (and mandatory tape.clear()!)
    let guard = TapeScope::guard_with_hessian();
    let tape_spots: [TapeVar<f64>; 4] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.input(base[i])));
    let tape_out =
        evaluate_compiled_dsl_path(&compiled_dsl, &tape_spots, &[TapeVar::from_f64(rate)], &[])
            .unwrap()
            .domestic_total;
    let mut tape: ArenaTape<f64> = guard.stop().expect("active tape");
    let (tape_val, tape_grad, tape_hess) = tape.value_grad_and_hessian(&tape_out, &tape_spots);
    tape.clear();

    // 4. CompiledMultiAssetScript zero-tape SSA reverse AAD
    let (ssa_val, ssa_grad) = compiled_ssa.eval_path_aad(&base).unwrap();

    assert!((dual_res.val - ssa_val).abs() < 1e-13);
    assert!((dual2_res.val - ssa_val).abs() < 1e-13);
    assert!((tape_val - ssa_val).abs() < 1e-13);

    // 5. Central Finite Differences for 1st derivatives (h1 = 1e-4 at spot ~ 100 balances
    // binary64 ULP rounding ~3e-11 and O(h^2) truncation ~2e-12) and 2nd derivatives (h2 = 2e-3)
    let eval_f64 = |x: [f64; 4]| -> f64 {
        evaluate_compiled_dsl_path(&compiled_dsl, &x, &[rate], &[])
            .unwrap()
            .domestic_total
    };
    let h1 = 1e-4;
    for i in 0..4 {
        let mut xp = base;
        let mut xm = base;
        xp[i] += h1;
        xm[i] -= h1;
        let fd_grad = (eval_f64(xp) - eval_f64(xm)) / (2.0 * h1);

        assert!(
            (dual_res.d[i] - fd_grad).abs() < 1e-10,
            "Dual grad[{i}]={} vs FD={fd_grad}",
            dual_res.d[i]
        );
        assert!(
            (dual2_res.d1[i] - fd_grad).abs() < 1e-10,
            "Dual2 grad[{i}]={} vs FD={fd_grad}",
            dual2_res.d1[i]
        );
        assert!(
            (tape_grad[i] - fd_grad).abs() < 1e-10,
            "TapeVar grad[{i}]={} vs FD={fd_grad}",
            tape_grad[i]
        );
        assert!(
            (ssa_grad[i] - dual_res.d[i]).abs() < 1e-13,
            "SSA reverse AAD grad[{i}]={} vs Dual={}",
            ssa_grad[i],
            dual_res.d[i]
        );
    }

    // Second-derivative 4th-order central FD check (h2 = 1e-2 keeps both O(h^4) truncation
    // and binary64 cancellation error < 1e-11 << 1e-10 across full 4x4 Hessian!)
    let h2 = 1e-2;
    let f0 = eval_f64(base);
    for i in 0..4 {
        for j in 0..4 {
            let fd_hess = if i == j {
                let mut xp1 = base;
                let mut xm1 = base;
                let mut xp2 = base;
                let mut xm2 = base;
                xp1[i] += h2;
                xm1[i] -= h2;
                xp2[i] += 2.0 * h2;
                xm2[i] -= 2.0 * h2;
                (-eval_f64(xp2) + 16.0 * eval_f64(xp1) - 30.0 * f0 + 16.0 * eval_f64(xm1)
                    - eval_f64(xm2))
                    / (12.0 * h2 * h2)
            } else {
                let step = |si: f64, sj: f64| {
                    let mut x = base;
                    x[i] += si * h2;
                    x[j] += sj * h2;
                    eval_f64(x)
                };
                let d1 = (step(1.0, 1.0) - step(1.0, -1.0) - step(-1.0, 1.0) + step(-1.0, -1.0))
                    / (4.0 * h2 * h2);
                let d2 = (step(2.0, 2.0) - step(2.0, -2.0) - step(-2.0, 2.0) + step(-2.0, -2.0))
                    / (16.0 * h2 * h2);
                (4.0 * d1 - d2) / 3.0
            };
            assert!(
                (dual2_res.d2[i][j] - fd_hess).abs() < 1e-10,
                "Dual2 hess[{i}][{j}]={} vs FD={fd_hess}",
                dual2_res.d2[i][j]
            );
            assert!(
                (tape_hess[i][j] - fd_hess).abs() < 1e-10,
                "TapeVar hess[{i}][{j}]={} vs FD={fd_hess}",
                tape_hess[i][j]
            );
            assert!(
                (tape_hess[i][j] - dual2_res.d2[i][j]).abs() < 1e-13,
                "TapeVar vs Dual2 hess[{i}][{j}]: {} vs {}",
                tape_hess[i][j],
                dual2_res.d2[i][j]
            );
        }
    }

    // 6. Batch SIMD F64x8 + SoA reverse AAD across 19 paths (2x8 SIMD lanes + 3 tail lanes)
    let n_paths = 19usize;
    let mut soa_data = vec![vec![0.0; n_paths]; 4];
    for p in 0..n_paths {
        let shift = (p as f64 - 9.0) * 2.3;
        soa_data[0][p] = 100.0 + shift;
        soa_data[1][p] = 99.0 - 0.7 * shift;
        soa_data[2][p] = 102.0 + 1.1 * shift;
        soa_data[3][p] = 101.0 + 0.5 * shift;
    }
    let soa_refs: Vec<&[f64]> = soa_data.iter().map(Vec::as_slice).collect();

    let simd_pvs = compiled_ssa.eval_f64x8(&soa_refs).unwrap();
    let ssa_soa_pvs = compiled_ssa.ssa.eval_f64x8(&soa_refs, &[], None).unwrap();
    let (aad_pvs, aad_grads) = compiled_ssa.eval_soa_aad(&soa_refs).unwrap();

    assert_eq!(simd_pvs.len(), n_paths);
    for p in 0..n_paths {
        let path_dual: [Dual<4>; 4] = std::array::from_fn(|s| Dual::variable(soa_data[s][p], s));
        let ref_dual =
            evaluate_compiled_dsl_path(&compiled_dsl, &path_dual, &[Dual::from_value(rate)], &[])
                .unwrap()
                .domestic_total;

        assert!((simd_pvs[p] - ref_dual.val).abs() < 1e-13);
        assert!((ssa_soa_pvs[0][p] - ref_dual.val).abs() < 1e-13);
        assert!((aad_pvs[p] - ref_dual.val).abs() < 1e-13);
        for s in 0..4 {
            assert!(
                (aad_grads[s][p] - ref_dual.d[s]).abs() < 1e-13,
                "path {p} slot {s}: aad={} vs dual={}",
                aad_grads[s][p],
                ref_dual.d[s]
            );
        }
    }

    // 7. AMC LSMC continuation regression & fuzzy exercise blend on CompiledMultiAssetScript
    let mut phi = Vec::with_capacity(n_paths * 3);
    let mut intrinsic = Vec::with_capacity(n_paths);
    for &spot0 in &soa_data[0] {
        let s0 = spot0 / 100.0;
        phi.extend_from_slice(&[1.0, s0, s0 * s0]);
        intrinsic.push(1.8 + 0.01 * (spot0 - 100.0).max(0.0));
    }
    let amc_vals = compiled_ssa
        .eval_amc_lsmc(&soa_refs, &intrinsic, &phi, 3, 1e-6)
        .unwrap();
    assert_eq!(amc_vals.len(), n_paths);
    assert!(amc_vals.iter().all(|v| v.is_finite() && *v > 0.0));
}

#[test]
fn multi_currency_path_eval_and_fx_rate_sensitivities() {
    let src = r#"
        event 0.5 {
            if (spot(0) >= 100.0) {
                pay(10.0 + 0.2 * (spot(0) - 100.0), 0.5);
                pay_ccy(20.0 + 0.1 * spot(1), 1, 0.5);
            } else {
                pay_ccy(8.0, 1, 0.5);
            }
        }
    "#;
    let prog = parse_script_dsl(src).unwrap();
    let hw = 20.0;
    let compiled = compile_dsl_fuzzy(&prog, hw, HistoricalFixings::default()).unwrap();

    // Differentiate wrt [spot(0), spot(1), r_usd, r_eur, fx_eur_usd]
    let params = [102.5, 97.0, 0.03, 0.02, 1.12];

    let d_params: [Dual<5>; 5] = std::array::from_fn(|i| Dual::variable(params[i], i));
    let d_res = evaluate_compiled_dsl_path(
        &compiled,
        &[d_params[0], d_params[1]],
        &[d_params[2], d_params[3]],
        &[Dual::from_value(1.0), d_params[4]],
    )
    .unwrap();
    assert_eq!(d_res.per_currency_pv.len(), 2);

    let guard = TapeScope::guard();
    let t_params: [TapeVar<f64>; 5] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.input(params[i])));
    let t_res = evaluate_compiled_dsl_path(
        &compiled,
        &[t_params[0], t_params[1]],
        &[t_params[2], t_params[3]],
        &[TapeVar::from_f64(1.0), t_params[4]],
    )
    .unwrap();
    let adj = TapeScope::gradient_from(t_res.domestic_total);
    let t_grads: [f64; 5] = std::array::from_fn(|i| adj.gradient(t_params[i]));
    let mut tape = guard.stop().expect("active tape");
    tape.clear();

    let eval_primal = |p: [f64; 5]| -> f64 {
        evaluate_compiled_dsl_path(&compiled, &[p[0], p[1]], &[p[2], p[3]], &[1.0, p[4]])
            .unwrap()
            .domestic_total
    };
    for i in 0..5 {
        let h = if params[i].abs() > 10.0 { 1e-4 } else { 1e-5 };
        let mut up = params;
        let mut dn = params;
        up[i] += h;
        dn[i] -= h;
        let fd = (eval_primal(up) - eval_primal(dn)) / (2.0 * h);
        assert!(
            (d_res.domestic_total.d[i] - fd).abs() < 1e-10,
            "Dual mccy grad[{i}]={} vs FD={fd}",
            d_res.domestic_total.d[i]
        );
        assert!(
            (t_grads[i] - fd).abs() < 1e-10,
            "TapeVar mccy grad[{i}]={} vs FD={fd}",
            t_grads[i]
        );
    }

    // Multi-currency scripts cannot be lowered to single-currency CompiledMultiAssetScript
    assert_eq!(
        lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(hw, 0.03)),
        Err(ScriptDomainError::MultiCurrencyUnsupportedInSsa { currency_index: 1 })
    );
}

#[test]
fn tape_scope_rollback_on_err_restores_clean_arena_tape() {
    let src = r#"
        var tmp = 0.0;
        event 0.5 {
            // Records multiple operations onto the active ArenaTape before event 1 fails
            tmp = spot(0) * spot(0) + 3.0 * spot(0);
            pay(tmp, 0.5);
        }
        event 1.0 {
            pay(100.0 / (spot(0) - 100.0), 1.0);
        }
    "#;
    let prog = parse_script_dsl(src).unwrap();
    let compiled = compile_dsl_fuzzy(&prog, 2.0, HistoricalFixings::default()).unwrap();

    let guard = TapeScope::guard_with_hessian();
    let inputs = TapeScope::with_active(|t| {
        [
            t.input(105.0),
            t.input(100.0), // triggers division by zero in event 1!
            t.input(110.0), // valid second-step spot
            t.input(0.03),
        ]
    });
    let snapshot_before = TapeScope::with_active(|t| (t.ops.len(), t.mark));

    // 1. Mid-evaluation failure after event 0 has already recorded TapeVar ops
    let err_div = evaluate_compiled_dsl_path(
        &compiled,
        &[inputs[0], inputs[1]],
        &[inputs[3]],
        &[TapeVar::from_f64(1.0)],
    );
    assert!(err_div.is_err());
    assert_eq!(
        TapeScope::with_active(|t| (t.ops.len(), t.mark)),
        snapshot_before,
        "active tape must roll back all ops recorded during failed mid-script evaluation"
    );

    // 2. Invalid FX spot failure on evaluate_dsl_generic
    let err_fx = evaluate_dsl_generic(
        &prog,
        2.0,
        None,
        &[inputs[0], inputs[2]],
        &[inputs[3]],
        &[TapeVar::from_f64(-1.0)],
    );
    assert!(err_fx.is_err());
    assert_eq!(
        TapeScope::with_active(|t| (t.ops.len(), t.mark)),
        snapshot_before,
        "active tape must remain at exact snapshot after input validation error"
    );

    // 3. Subsequent valid evaluation on the same tape must produce exact derivatives
    let ok_tv = evaluate_compiled_dsl_path(
        &compiled,
        &[inputs[0], inputs[2]],
        &[inputs[3]],
        &[TapeVar::from_f64(1.0)],
    )
    .unwrap()
    .domestic_total;

    let mut tape: ArenaTape<f64> = guard.stop().expect("active tape");
    let (val, grad, hess) = tape.value_grad_and_hessian(&ok_tv, &[inputs[0], inputs[2], inputs[3]]);
    tape.clear();
    assert!(tape.ops.is_empty());

    let d2 = [
        Dual2::<3>::variable(105.0, 0),
        Dual2::<3>::variable(110.0, 1),
        Dual2::<3>::variable(0.03, 2),
    ];
    let expected = evaluate_compiled_dsl_path(
        &compiled,
        &[d2[0], d2[1]],
        &[d2[2]],
        &[Dual2::from_value(1.0)],
    )
    .unwrap()
    .domestic_total;

    assert!((val - expected.val).abs() < 1e-13);
    for i in 0..3 {
        assert!((grad[i] - expected.d1[i]).abs() < 1e-13);
        for j in 0..3 {
            assert!((hess[i][j] - expected.d2[i][j]).abs() < 1e-13);
        }
    }
}

#[test]
fn rounded_barrier_selects_the_same_cashflow_in_scalar_simd_and_tail_lanes() {
    // At 0.2804 the Hermite value rounds one ULP above the hard threshold.
    let prog = parse_script_dsl(
        "event 1 {
            if (barrier(spot(), 0, 1) > 0.7494211219150146) { pay(spot(), 1); }
            else { pay(10, 1); }
        }",
    )
    .unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    let x = 0.2804;
    let batch = &[&[x; 9][..]];
    assert_eq!(script.eval_path_generic(&[x]).unwrap(), x);
    assert_eq!(script.eval_path(&[x]).unwrap(), x);
    assert_eq!(script.eval_path_aad(&[x]).unwrap(), (x, vec![1.]));
    assert_eq!(script.eval_f64x8(batch).unwrap(), [x; 9]);
    let expected = (vec![x; 9], vec![vec![1.; 9]]);
    assert_eq!(script.eval_soa_aad(batch).unwrap(), expected);
    assert_eq!(script.eval_f64x8_aad(batch).unwrap(), expected);
}

#[test]
fn division_at_hard_thresholds_preserves_the_primal_branch_in_dual_evaluation() {
    for (condition, x, expected, slope) in [
        ("spot()/10 > 0.15", 1.5, 7., 0.),
        ("spot()/10 >= 0.15", 1.5, 1.5, 1.),
        (
            "barrier(spot(), 0, 0.055) > 0",
            -0.055_f64.next_down(),
            -0.055_f64.next_down(),
            1.,
        ),
    ] {
        let src =
            format!("event 1 {{ if {condition} {{ pay(spot(), 1); }} else {{ pay(7, 1); }} }}");
        let program = parse_script_dsl(&src).unwrap();
        let script =
            lower_to_compiled_multi_asset(&program, &ScriptLoweringConfig::default()).unwrap();
        assert_eq!(script.eval_path(&[x]).unwrap(), expected);
        assert_eq!(script.eval_f64x8(&[&[x; 9]]).unwrap(), [expected; 9]);
        let first = script
            .eval_path_generic(&[Dual::<1>::variable(x, 0)])
            .unwrap();
        let second = script
            .eval_path_generic(&[Dual2::<1>::variable(x, 0)])
            .unwrap();
        assert_eq!((first.val, first.d[0]), (expected, slope));
        assert_eq!((second.val, second.d1[0]), (expected, slope));
    }
}

#[test]
fn smooth_barrier_retains_tiny_positive_values_and_curvature_in_the_band() {
    let compile = |source| {
        lower_to_compiled_multi_asset(
            &parse_script_dsl(source).unwrap(),
            &ScriptLoweringConfig::default(),
        )
        .unwrap()
    };
    let gate = compile("event 1 { if barrier(spot(), 100, 1) > 0 { pay(1,1); } }");
    let xs = [99., 99.0000001, 99.000001, 99.00001];
    assert_eq!(gate.eval_f64x8(&[&xs]).unwrap(), [0., 1., 1., 1.]);
    for &x in &xs[1..] {
        assert_eq!(gate.eval_path(&[x]).unwrap(), 1.);
    }

    let smooth = compile("event 1 { pay(barrier(spot(), 100, 0.01), 1); }");
    // Evaluate the beta(3,3) integral and derivatives at 95 digits on
    // the binary inputs. Rounding u first loses digits of 1-|u|.
    for (x, expected, gamma) in [
        (99.99000001, 1.250000118923755e-18, 0.07499990862846063),
        (100.00999999, 1., -0.07499990862846063),
    ] {
        let jet = smooth
            .eval_path_generic(&[Dual2::<1>::variable(x, 0)])
            .unwrap();
        assert!((jet.val / expected - 1.).abs() < 1e-14);
        assert!((jet.d1[0] / 3.749998362846718e-10 - 1.).abs() < 1e-14);
        assert!((jet.d2[0][0] / gamma - 1.).abs() < 1e-14);
        assert_eq!(jet.val, smooth.eval_f64x8(&[&[x]]).unwrap()[0]);
    }
}

#[test]
fn smooth_step_bounds_and_barrier_clamping_near_unit_boundary() {
    let zero = IntervalBounds::point(0.0).unwrap();

    // 1. Regression cases near |u| = 1 that previously overshot [0, 1] or returned lo > hi:
    let cases = [
        (0.999999999999997_f64, 1.0_f64),
        (-1.0_f64, -0.9999999999999984_f64),
        (0.9999999999999991_f64, 1.0_f64),
    ];

    let barrier_prog =
        parse_script_dsl("event 1.0 { pay(barrier(spot(0), 0.0, 1.0), 1.0); }").unwrap();
    let ssa =
        lower_to_compiled_multi_asset(&barrier_prog, &ScriptLoweringConfig::new(1.0, 0.0)).unwrap();
    let generic = compile_dsl_fuzzy(&barrier_prog, 1.0, HistoricalFixings::default()).unwrap();
    let raw_ssa = compile_multi_asset(&[MultiAssetExpr::spot().barrier(0.0, 1.0)]).unwrap();

    for (lo_in, hi_in) in cases {
        let iv = IntervalBounds::new(lo_in, hi_in).unwrap();
        let b = iv.smooth_step_bounds(zero, 1.0).unwrap();
        assert!(
            b.lo >= 0.0 && b.lo <= b.hi && b.hi <= 1.0,
            "invalid smooth_step_bounds for [{lo_in}, {hi_in}]: {b:?}"
        );

        // Sweep IEEE-754 representable floats across [lo_in, hi_in]
        let mut samples = vec![lo_in, hi_in];
        let mut u = lo_in;
        for _ in 0..64 {
            u = u.next_up();
            if u < hi_in {
                samples.push(u);
            } else {
                break;
            }
        }
        // Pad to multiple of 8 for SIMD evaluation
        while samples.len() % 8 != 0 {
            samples.push(hi_in);
        }
        let simd_vals = ssa.eval_f64x8(&[samples.as_slice()]).unwrap();
        let raw_vals = raw_ssa.eval_soa(&[samples.as_slice()], &[], None).unwrap();

        for (idx, &x) in samples.iter().enumerate() {
            let v_path = ssa.eval_path(&[x]).unwrap();
            let v_simd = simd_vals[idx];
            let v_raw = raw_vals[0][idx];
            let v_gen = evaluate_compiled_dsl_path(&generic, &[x], &[], &[])
                .unwrap()
                .domestic_total;
            let v_d2 =
                evaluate_compiled_dsl_path(&generic, &[Dual2::<1>::variable(x, 0)], &[], &[])
                    .unwrap()
                    .domestic_total;

            for v in [v_path, v_simd, v_raw, v_gen, v_d2.val] {
                assert!(
                    (0.0..=1.0).contains(&v),
                    "barrier value out of [0, 1] at u={x:.17}: {v:.17}"
                );
                assert!(
                    b.contains(v),
                    "smooth_step_bounds {b:?} missed value {v:.17} at u={x:.17} in [{lo_in}, {hi_in}]"
                );
            }
            assert!(v_d2.d1[0].is_finite() && v_d2.d2[0][0].is_finite());
        }
    }

    // Explicitly check the interior point u = 0.9999999999999992 inside [0.9999999999999991, 1.0]:
    let b_near_one = IntervalBounds::new(0.9999999999999991, 1.0)
        .unwrap()
        .smooth_step_bounds(zero, 1.0)
        .unwrap();
    let v_mid = ssa.eval_path(&[0.9999999999999992]).unwrap();
    assert!(
        b_near_one.contains(v_mid),
        "b={b_near_one:?}, v={v_mid:.17}"
    );

    // 2. Autocall survival interval must always have survive.lo >= 0.0 (no negative alive bounds):
    let ac_prog = parse_script_dsl(
        r#"
        event 0.5 {
            autocall(spot(0), 0.0, 1.0, 0.0, 0.5);
        }
        event 1.0 {
            pay(1.0, 1.0);
        }
        "#,
    )
    .unwrap();
    let env_ac = ScriptDomainEnv::single_asset(0.999999999999997, 1.0).unwrap();
    let rep_ac = analyze_script_domains(&ac_prog, &env_ac).unwrap();
    assert!(
        rep_ac.undiscounted_payoff_bounds[0].lo >= 0.0
            && rep_ac.undiscounted_payoff_bounds[0].hi <= 1.0,
        "autocall survival payoff bounds must stay in [0, 1], got {:?}",
        rep_ac.undiscounted_payoff_bounds[0]
    );
}

#[test]
fn strict_comparisons_match_at_zero_half_width_across_ssa_generic_and_folding() {
    let specs = [
        (
            "spot(0) > 100.0",
            0.0,
            0.0,
            1.0,
            ConditionStatus::AlwaysFalse,
        ),
        (
            "spot(0) < 100.0",
            1.0,
            0.0,
            0.0,
            ConditionStatus::AlwaysFalse,
        ),
        (
            "spot(0) >= 100.0",
            0.0,
            1.0,
            1.0,
            ConditionStatus::AlwaysTrue,
        ),
        (
            "spot(0) <= 100.0",
            1.0,
            1.0,
            0.0,
            ConditionStatus::AlwaysTrue,
        ),
    ];

    let singleton_100 = ScriptDomainEnv::single_asset(100.0, 100.0)
        .unwrap()
        .with_half_width(0.0);

    for (cond_src, exp_99, exp_100, exp_101, expected_status_at_100) in specs {
        let src = format!(
            "event 1.0 {{ if ({cond_src}) {{ pay(1.0, 1.0); }} else {{ pay(0.0, 1.0); }} }}"
        );
        let prog = parse_script_dsl(&src).unwrap();

        let folded = fold_constant_conditions(&prog, &singleton_100).unwrap();
        assert_eq!(folded.report.conditions[0].status, expected_status_at_100);
        assert_eq!(folded.eliminated_branches, 1);

        let ssa =
            lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(0.0, 0.0)).unwrap();
        let ssa_folded =
            lower_to_compiled_multi_asset(&folded.program, &ScriptLoweringConfig::new(0.0, 0.0))
                .unwrap();
        let generic = compile_dsl_fuzzy(&prog, 0.0, HistoricalFixings::default()).unwrap();

        let test_spots = [99.0, 100.0, 101.0, 99.0, 100.0, 101.0, 100.0, 100.0];
        let expected_vals = [
            exp_99, exp_100, exp_101, exp_99, exp_100, exp_101, exp_100, exp_100,
        ];
        let simd_vals = ssa.eval_f64x8(&[&test_spots]).unwrap();

        for (idx, (&s, &expected)) in test_spots.iter().zip(expected_vals.iter()).enumerate() {
            let v_ssa = ssa.eval_path(&[s]).unwrap();
            let (v_aad, g_aad) = ssa.eval_path_aad(&[s]).unwrap();
            let v_gen = evaluate_compiled_dsl_path(&generic, &[s], &[], &[])
                .unwrap()
                .domestic_total;
            assert_eq!(
                v_ssa, expected,
                "SSA eval_path mismatch for `{cond_src}` at {s}"
            );
            assert_eq!(
                simd_vals[idx], expected,
                "SIMD mismatch for `{cond_src}` at {s}"
            );
            assert_eq!(v_aad, expected, "AAD mismatch for `{cond_src}` at {s}");
            assert_eq!(g_aad[0], 0.0);
            assert_eq!(v_gen, expected, "generic mismatch for `{cond_src}` at {s}");
        }
        assert_eq!(ssa_folded.eval_path(&[100.0]).unwrap(), exp_100);
    }
}

#[test]
fn affine_shifted_and_fixing_branch_guarded_divisions_and_missing_asset_index() {
    // 1. Affine-shifted condition guarding shifted divisor
    let shifted_prog = parse_script_dsl(
        r#"
        event 1.0 {
            if (spot(0) - 100.0 >= 10.0) {
                pay(100.0 / (spot(0) - 100.0), 1.0);
            }
        }
        "#,
    )
    .unwrap();
    let env_hw2 = ScriptDomainEnv::single_asset(80.0, 120.0)
        .unwrap()
        .with_half_width(2.0);
    let rep = analyze_script_domains(&shifted_prog, &env_hw2).unwrap();
    assert!((rep.undiscounted_payoff_bounds[0].lo - 0.0).abs() < 1e-12);
    assert!((rep.undiscounted_payoff_bounds[0].hi - 12.5).abs() < 1e-12);

    let ssa =
        lower_to_compiled_multi_asset(&shifted_prog, &ScriptLoweringConfig::new(2.0, 0.0)).unwrap();
    let generic = compile_dsl_fuzzy(&shifted_prog, 2.0, HistoricalFixings::default()).unwrap();

    // At spot(0) = 100.0 (unclamped divisor == 0.0), SSA, SIMD, AAD, and generic all return 0.0!
    assert_eq!(ssa.eval_path(&[100.0]).unwrap(), 0.0);
    assert_eq!(ssa.eval_path_aad(&[100.0]).unwrap(), (0.0, vec![0.0]));
    assert_eq!(
        evaluate_compiled_dsl_path(&generic, &[100.0], &[], &[])
            .unwrap()
            .domestic_total,
        0.0
    );

    let grid = [85.0, 100.0, 107.5, 108.0, 109.0, 110.0, 111.5, 115.0, 120.0];
    let simd = ssa.eval_f64x8(&[&grid]).unwrap();
    for (i, &s) in grid.iter().enumerate() {
        let p_ssa = ssa.eval_path(&[s]).unwrap();
        let p_gen = evaluate_compiled_dsl_path(&generic, &[s], &[], &[])
            .unwrap()
            .domestic_total;
        assert!(
            (p_ssa - p_gen).abs() < 1e-12,
            "spot={s}: ssa={p_ssa} vs gen={p_gen}"
        );
        assert!((simd[i] - p_gen).abs() < 1e-12);
    }

    // 2. Add, Neg, scaled affine, current-event Fixing, and else-branch negative divisor guards:
    let rich_prog = parse_script_dsl(
        r#"
        var shifted = 0.0;
        event 1.0 {
            shifted = fixing(0, 0) + (-100.0);
            if (-(100.0 - fixing(0, 0)) >= 10.0) {
                pay(100.0 / (fixing(0, 0) - 100.0), 1.0);
            } else {
                pay(50.0 / (spot(0) - 115.0), 1.0);
            }
            if (2.0 * shifted >= 20.0) {
                pay(10.0 / shifted, 1.0);
            }
        }
        "#,
    )
    .unwrap();
    let _rep_rich = analyze_script_domains(&rich_prog, &env_hw2).unwrap();
    let ssa_rich =
        lower_to_compiled_multi_asset(&rich_prog, &ScriptLoweringConfig::new(2.0, 0.0)).unwrap();
    let gen_rich = compile_dsl_fuzzy(&rich_prog, 2.0, HistoricalFixings::default()).unwrap();
    for s in [100.0, 109.2, 115.0, 119.0] {
        let p_ssa = ssa_rich.eval_path(&[s]).unwrap();
        let p_gen = evaluate_compiled_dsl_path(&gen_rich, &[s], &[], &[])
            .unwrap()
            .domestic_total;
        assert!(
            (p_ssa - p_gen).abs() < 1e-12,
            "rich affine guard at spot={s}: ssa={p_ssa} vs gen={p_gen}"
        );
    }

    // 3. MissingAssetDomain reports actual first out-of-range asset index
    let asset3_prog = parse_script_dsl("event 1.0 { pay(spot(3), 1.0); }").unwrap();
    let err = analyze_script_domains(&asset3_prog, &env_hw2).unwrap_err();
    assert_eq!(
        err,
        ScriptDomainError::MissingAssetDomain {
            asset: 3,
            available: 1,
        }
    );
}

#[test]
fn lognormal_envelope_is_outward_sound_across_10k_randomized_inputs() {
    // Double-double (106-bit) arithmetic helpers to evaluate the true log-shift accurately:
    #[inline]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        (s, e)
    }
    #[inline]
    fn two_prod(a: f64, b: f64) -> (f64, f64) {
        let p = a * b;
        let e = a.mul_add(b, -p);
        (p, e)
    }
    #[inline]
    fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let (s, e) = two_sum(a.0, b.0);
        let (s, e) = two_sum(s, e + a.1 + b.1);
        (s, e)
    }
    #[inline]
    fn dd_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        dd_add(a, (-b.0, -b.1))
    }
    #[inline]
    fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let (p, e) = two_prod(a.0, b.0);
        two_sum(p, e + a.0 * b.1 + a.1 * b.0)
    }
    #[inline]
    fn dd_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let q1 = a.0 / b.0;
        let r = dd_sub(a, dd_mul((q1, 0.0), b));
        let q2 = r.0 / b.0;
        two_sum(q1, q2)
    }
    #[inline]
    fn dd_sqrt(a: f64) -> (f64, f64) {
        if a == 0.0 {
            return (0.0, 0.0);
        }
        let x = a.sqrt();
        let (p, e) = two_prod(x, x);
        let rem = (a - p) - e;
        two_sum(x, rem / (2.0 * x))
    }
    #[inline]
    fn dd_to_exp_bounds(x: (f64, f64)) -> (f64, f64) {
        // exp(x.0 + x.1) = exp(x.0) * (1 + expm1(x.1))
        let base = x.0.exp();
        let corr = x.1.exp_m1();
        let val = base + base * corr;
        // Pad 1 ULP for libm exp rounding when checking exact reference
        (val.next_down().max(0.0), val.next_up())
    }

    // 1. Extreme lognormal envelope case checked against 80-digit Decimal ground truth:
    let spec_ce = AssetDomainSpec::lognormal_envelope(
        4321.123456789,
        0.0525504,
        0.1027256,
        0.5106826,
        20.003,
        5.34059,
    )
    .unwrap();
    // Exact 80-digit values: lo = 0.0005880369472552896227..., hi = 23143774.681882037496...
    assert!(spec_ce.bounds.lo <= 0.0005880369472552896_f64);
    assert!(spec_ce.bounds.hi >= 23143774.68188204_f64);

    // 2. 12,000 deterministic randomized inputs covering interior critical points & near-zero mu:
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u01 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    for idx in 0..12_000 {
        let spot = 10.0_f64.powf(-3.0 + 8.0 * next_u01());
        let vol = if idx % 50 == 0 { 0.0 } else { 1.5 * next_u01() };
        let div = -0.1 + 0.35 * next_u01();
        let rate = if idx >= 10_000 {
            // Near-zero mu regime where mu straddles 0.0
            div + 0.5 * vol * vol + (next_u01() - 0.5) * 1e-12
        } else {
            -0.15 + 0.40 * next_u01()
        };
        let horizon = if idx % 100 == 0 {
            0.0
        } else {
            30.0 * next_u01()
        };
        let k_sigma = 8.0 * next_u01();

        let spec =
            AssetDomainSpec::lognormal_envelope(spot, rate, div, vol, horizon, k_sigma).unwrap();

        let mu = dd_sub(two_sum(rate, -div), dd_mul((0.5, 0.0), two_prod(vol, vol)));
        let u_max = dd_sqrt(horizon);
        let ks = two_prod(k_sigma, vol);

        // Endpoint t = 0:
        assert!(spec.bounds.contains(spot));

        // Endpoint t = horizon:
        let shift_lo_end = dd_sub(dd_mul(mu, (horizon, 0.0)), dd_mul(ks, u_max));
        let shift_hi_end = dd_add(dd_mul(mu, (horizon, 0.0)), dd_mul(ks, u_max));

        let mut min_shift = if shift_lo_end.0 < 0.0 {
            shift_lo_end
        } else {
            (0.0, 0.0)
        };
        if mu.0 > 0.0 {
            let u_star = dd_div(ks, dd_mul((2.0, 0.0), mu));
            if u_star.0 > 0.0 && u_star.0 < u_max.0 {
                let crit = dd_sub(dd_mul(mu, dd_mul(u_star, u_star)), dd_mul(ks, u_star));
                if crit.0 < min_shift.0 {
                    min_shift = crit;
                }
            }
        }

        let mut max_shift = if shift_hi_end.0 > 0.0 {
            shift_hi_end
        } else {
            (0.0, 0.0)
        };
        if mu.0 < 0.0 {
            let u_star = dd_div((-ks.0, -ks.1), dd_mul((2.0, 0.0), mu));
            if u_star.0 > 0.0 && u_star.0 < u_max.0 {
                let crit = dd_add(dd_mul(mu, dd_mul(u_star, u_star)), dd_mul(ks, u_star));
                if crit.0 > max_shift.0 {
                    max_shift = crit;
                }
            }
        }

        // Exact lower bound check (using upper-rounded reference so no false pass)
        let (_, exp_lo_ref) = dd_to_exp_bounds(min_shift);
        let ref_lo_hi = spot * exp_lo_ref;
        assert!(
            spec.bounds.lo <= ref_lo_hi,
            "case {idx}: bounds.lo={} > ref_lo={ref_lo_hi} for spot={spot}, r={rate}, q={div}, vol={vol}, T={horizon}, k={k_sigma}",
            spec.bounds.lo
        );

        let (exp_hi_ref, _) = dd_to_exp_bounds(max_shift);
        let ref_hi_lo = spot * exp_hi_ref;
        assert!(
            spec.bounds.hi >= ref_hi_lo,
            "case {idx}: bounds.hi={} < ref_hi={ref_hi_lo} for spot={spot}, r={rate}, q={div}, vol={vol}, T={horizon}, k={k_sigma}",
            spec.bounds.hi
        );
    }
}

#[test]
fn subnormal_mul_div_outward_rounding_strict_zero_and_past_fixing_guards() {
    // Subnormal & underflow outward rounding in IntervalBounds::checked_mul.
    let tiny = IntervalBounds::point(1e-200).unwrap();
    let prod_pos = tiny.checked_mul(tiny).unwrap();
    assert_eq!(prod_pos.lo, 0.0);
    assert_eq!(prod_pos.hi, 0.0_f64.next_up());

    let neg_tiny = IntervalBounds::point(-1e-200).unwrap();
    let prod_neg = neg_tiny.checked_mul(tiny).unwrap();
    assert_eq!(prod_neg.lo, (-0.0_f64).next_down());
    assert_eq!(prod_neg.hi, 0.0);

    let a_min = IntervalBounds::point(f64::MIN_POSITIVE).unwrap();
    let b_eps = IntervalBounds::point(f64::EPSILON * (1.0 + f64::EPSILON)).unwrap();
    let prod_sub = a_min.checked_mul(b_eps).unwrap();
    assert!(
        prod_sub.hi > 0.0_f64.next_up(),
        "subnormal upper enclosure violated: hi = {:e}",
        prod_sub.hi
    );

    // Must not falsely fold `if spot(0) * spot(1) > 0.0` to AlwaysFalse on tiny positive spots.
    let tiny_prog = parse_script_dsl(
        "event 1.0 { if spot(0) * spot(1) > 0.0 { pay(1.0, 1.0); } else { pay(0.0, 1.0); } }",
    )
    .unwrap();
    let env_tiny = ScriptDomainEnv::new(vec![
        AssetDomainSpec { bounds: tiny },
        AssetDomainSpec { bounds: tiny },
    ]);
    let rep_tiny = analyze_script_domains(&tiny_prog, &env_tiny).unwrap();
    assert_ne!(rep_tiny.conditions[0].status, ConditionStatus::AlwaysFalse);

    // Subnormal & underflow outward rounding in IntervalBounds::checked_div.
    let sub_1 = IntervalBounds::point(f64::from_bits(1)).unwrap();
    let sub_3 = IntervalBounds::point(f64::from_bits(3)).unwrap();
    let div_1_3 = sub_1.checked_div(sub_3).unwrap();
    assert_eq!(div_1_3.lo, 1.0 / 3.0);
    assert_eq!(div_1_3.hi, (1.0_f64 / 3.0).next_up());

    let div_underflow_pos = IntervalBounds::point(1e-200)
        .unwrap()
        .checked_div(IntervalBounds::point(1e200).unwrap())
        .unwrap();
    assert_eq!(div_underflow_pos.lo, 0.0);
    assert_eq!(div_underflow_pos.hi, 0.0_f64.next_up());

    let div_underflow_neg = IntervalBounds::point(-1e-200)
        .unwrap()
        .checked_div(IntervalBounds::point(1e200).unwrap())
        .unwrap();
    assert_eq!(div_underflow_neg.lo, (-0.0_f64).next_down());
    assert_eq!(div_underflow_neg.hi, 0.0);

    let div_zero_num = IntervalBounds::point(0.0)
        .unwrap()
        .checked_div(sub_3)
        .unwrap();
    assert_eq!(div_zero_num.lo, 0.0);
    assert_eq!(div_zero_num.hi, 0.0);

    let a_small_q = f64::from_bits(0x0360_0000_0000_0001);
    let b_small_q = 3.0 * 2.0_f64.powi(-900);
    let q_small = a_small_q / b_small_q;
    let div_small_q = IntervalBounds::point(a_small_q)
        .unwrap()
        .checked_div(IntervalBounds::point(b_small_q).unwrap())
        .unwrap();
    assert!(
        div_small_q.lo < div_small_q.hi && div_small_q.lo <= q_small && q_small <= div_small_q.hi,
        "small-q outward division enclosure failed: {div_small_q:?} vs q={q_small:e}"
    );

    // Subnormal quotient in branch-guard inversion (`c = 0x0010_0000_0000_0003`, `k = 1.5`):
    // `q = c / k` satisfies `q * k > c`, so `spot(0) = q` enters the active branch and hits
    // `1.0 / (spot(0) - q) = 1.0 / 0.0`, which must be rejected rather than clamped away.
    let c_sub = f64::from_bits(0x0010_0000_0000_0003);
    let k_sub = 1.5_f64;
    let q_sub = c_sub / k_sub;
    assert!(q_sub * k_sub > c_sub);
    let div_c_k = IntervalBounds::point(c_sub)
        .unwrap()
        .checked_div(IntervalBounds::point(k_sub).unwrap())
        .unwrap();
    assert_eq!(div_c_k.lo, q_sub.next_down());
    assert_eq!(div_c_k.hi, q_sub);

    let sub_guard_src = format!(
        "event 1.0 {{ if spot(0) * {k_sub:?} > {c_sub:?} {{ pay(1.0 / (spot(0) - {q_sub:?}), 1.0); }} else {{ pay(0.0, 1.0); }} }}"
    );
    let sub_guard_prog = parse_script_dsl(&sub_guard_src).unwrap();
    let sub_guard_ssa =
        lower_to_compiled_multi_asset(&sub_guard_prog, &ScriptLoweringConfig::default()).unwrap();
    assert!(sub_guard_ssa.eval_path(&[q_sub]).is_err());
    assert!(sub_guard_ssa.eval_path_aad(&[q_sub]).is_err());
    let sub_guard_env = ScriptDomainEnv::single_asset(0.0, 1.0).unwrap();
    assert!(analyze_script_domains(&sub_guard_prog, &sub_guard_env).is_err());

    // Strict `> 0.0` and `< 0.0` guarded divisions at half_width == 0.0.
    let gt0_prog = parse_script_dsl(
        "event 1.0 { if spot(0) > 0.0 { pay(100.0 / spot(0), 1.0); } else { pay(5.0, 1.0); } }",
    )
    .unwrap();
    let gt0_ssa =
        lower_to_compiled_multi_asset(&gt0_prog, &ScriptLoweringConfig::default()).unwrap();
    assert_eq!(gt0_ssa.eval_path(&[0.0]).unwrap(), 5.0);
    assert_eq!(gt0_ssa.eval_path(&[-2.0]).unwrap(), 5.0);
    assert!((gt0_ssa.eval_path(&[25.0]).unwrap() - 4.0).abs() < 1e-12);
    assert_eq!(gt0_ssa.eval_path_aad(&[0.0]).unwrap(), (5.0, vec![0.0]));

    let lt0_prog = parse_script_dsl(
        "event 1.0 { if spot(0) < 0.0 { pay(100.0 / spot(0), 1.0); } else { pay(5.0, 1.0); } }",
    )
    .unwrap();
    let lt0_ssa =
        lower_to_compiled_multi_asset(&lt0_prog, &ScriptLoweringConfig::default()).unwrap();
    assert_eq!(lt0_ssa.eval_path(&[0.0]).unwrap(), 5.0);
    assert!((lt0_ssa.eval_path(&[-25.0]).unwrap() + 4.0).abs() < 1e-12);

    // Multi-event past-fixing guarded division `fixing(0, 0) > 10.0` at Event 1.
    let past_fix_prog = parse_script_dsl(
        r#"
        var x = 0.0;
        event 0.5 { x = spot(0); }
        event 1.0 {
            if fixing(0, 0) > 10.0 {
                pay(100.0 / fixing(0, 0), 1.0);
            } else {
                pay(5.0, 1.0);
            }
        }
        "#,
    )
    .unwrap();
    let past_fix_ssa =
        lower_to_compiled_multi_asset(&past_fix_prog, &ScriptLoweringConfig::default()).unwrap();
    assert_eq!(past_fix_ssa.eval_path(&[0.0, 100.0]).unwrap(), 5.0);
    assert!((past_fix_ssa.eval_path(&[20.0, 100.0]).unwrap() - 5.0).abs() < 1e-12);
    assert!((past_fix_ssa.eval_path(&[25.0, 100.0]).unwrap() - 4.0).abs() < 1e-12);

    // Consistent input finiteness validation across eval_f64x8 (n=8, n=9) and eval_path.
    let unused_slot_prog =
        parse_script_dsl("event 0.5 { pay(spot(0), 0.5); } event 1.0 { pay(1.0, 1.0); }").unwrap();
    let unused_ssa =
        lower_to_compiled_multi_asset(&unused_slot_prog, &ScriptLoweringConfig::default()).unwrap();
    let s0_8 = vec![10.0; 8];
    let s1_8 = vec![f64::NAN; 8];
    let s0_9 = vec![10.0; 9];
    let s1_9 = vec![f64::NAN; 9];
    assert!(matches!(
        unused_ssa.eval_path(&[10.0, f64::NAN]),
        Err(ScriptingCompileError::NonFinite("path spot input"))
    ));
    assert!(matches!(
        unused_ssa.eval_f64x8(&[&s0_8, &s1_8]),
        Err(ScriptingCompileError::NonFinite("path spot input"))
    ));
    assert!(matches!(
        unused_ssa.eval_f64x8(&[&s0_9, &s1_9]),
        Err(ScriptingCompileError::NonFinite("path spot input"))
    ));
}

#[test]
fn hist_positive_time_resolves_prior_fixing_and_rejects_future_or_unmatched_time() {
    // 1. hist(0, 0.5, 999.0) at event 1.0 must resolve event 0 (t=0.5) spot, NOT current spot
    //    at t=1.0 and NOT the fallback constant 999.0; hist(0, 0.0, 88.0) keeps constant 88.0.
    let src = r#"
        event 0.5 { pay(0.0, 0.5); }
        event 1.0 { pay(spot(0) - hist(0, 0.5, 999.0) + 0.1 * hist(0, 0.0, 88.0), 1.0); }
    "#;
    let prog = parse_script_dsl(src).unwrap();
    let env = ScriptDomainEnv::single_asset(10.0, 200.0).unwrap();
    let report = analyze_script_domains(&prog, &env).unwrap();
    assert!(report.undiscounted_payoff_bounds[0].lo.is_finite());

    let cfg = ScriptLoweringConfig::new(0.0, 0.0);
    let ssa = lower_to_compiled_multi_asset(&prog, &cfg).unwrap();
    let compiled = compile_dsl_fuzzy(&prog, 0.0, HistoricalFixings::default()).unwrap();

    // Path: spot(t=0.5) = 100.0, spot(t=1.0) = 125.0 => 125 - 100 + 8.8 = 33.8.
    let path = [100.0, 125.0];
    let expected = 33.8;
    assert!((ssa.eval_path(&path).unwrap() - expected).abs() < 1e-13);
    assert!((ssa.eval_path_generic(&path).unwrap() - expected).abs() < 1e-13);
    let (pv_aad, g_aad) = ssa.eval_path_aad(&path).unwrap();
    assert!((pv_aad - expected).abs() < 1e-13);
    // d/d(spot at t=0.5) == -1.0, d/d(spot at t=1.0) == +1.0!
    assert!((g_aad[0] + 1.0).abs() < 1e-13);
    assert!((g_aad[1] - 1.0).abs() < 1e-13);

    let dual_path = [Dual::<2>::variable(100.0, 0), Dual::variable(125.0, 1)];
    let d_res =
        evaluate_compiled_dsl_path(&compiled, &dual_path, &[Dual::from_value(0.0)], &[]).unwrap();
    assert!((d_res.domestic_total.val - expected).abs() < 1e-13);
    assert!((d_res.domestic_total.d[0] + 1.0).abs() < 1e-13);
    assert!((d_res.domestic_total.d[1] - 1.0).abs() < 1e-13);

    let s0 = [100.0; 11];
    let s1 = [125.0; 11];
    let (pvs, grads) = ssa.eval_f64x8_aad(&[&s0, &s1]).unwrap();
    for p in 0..11 {
        assert!((pvs[p] - expected).abs() < 1e-13);
        assert!((grads[0][p] + 1.0).abs() < 1e-13);
        assert!((grads[1][p] - 1.0).abs() < 1e-13);
    }

    // 2. Reject future lookahead hist(0, 1.0, ...) at event 0.5 and unmatched time hist(0, 0.75, ...).
    for bad_src in [
        "event 0.5 { pay(hist(0, 1.0, 100.0), 0.5); } event 1.0 { pay(spot(0), 1.0); }",
        "event 0.5 { pay(0.0, 0.5); } event 1.0 { pay(hist(0, 0.75, 100.0), 1.0); }",
    ] {
        let bad = parse_script_dsl(bad_src).unwrap();
        assert!(analyze_script_domains(&bad, &env).is_err());
        assert!(lower_to_compiled_multi_asset(&bad, &cfg).is_err());
        assert!(compile_dsl_fuzzy(&bad, 0.0, HistoricalFixings::default()).is_err());
    }
}

#[test]
fn target_refinement_propagates_to_past_fixings_without_leaking_out_of_branch() {
    // 1. Guarding a past fixing `fixing(0, 0) >= 10.0` at event 1.0 makes `100 / fixing(0, 0)`
    //    statically safe even though the global spot envelope includes 0.0, and folds dead nested branches.
    let safe_src = r#"
        event 0.5 { pay(0.0, 0.5); }
        event 1.0 {
            if (fixing(0, 0) >= 10.0) {
                pay(100.0 / fixing(0, 0), 1.0);
                if (fixing(0, 0) < 5.0) {
                    pay(1.0 / (fixing(0, 0) - fixing(0, 0)), 1.0);
                }
            } else {
                pay(5.0, 1.0);
            }
        }
    "#;
    let safe_prog = parse_script_dsl(safe_src).unwrap();
    let env = ScriptDomainEnv::single_asset(0.0, 200.0).unwrap();
    let rep = analyze_script_domains(&safe_prog, &env).unwrap();
    assert!(
        rep.conditions
            .iter()
            .any(|c| c.status == ConditionStatus::AlwaysFalse),
        "inner dead branch on fixing(0, 0) must fold"
    );

    // Same via `hist(0, 0.5, 100.0)` syntax.
    let hist_safe_src = r#"
        event 0.5 { pay(0.0, 0.5); }
        event 1.0 {
            if (hist(0, 0.5, 100.0) >= 10.0) {
                pay(100.0 / hist(0, 0.5, 100.0), 1.0);
            } else {
                pay(5.0, 1.0);
            }
        }
    "#;
    let hist_safe = parse_script_dsl(hist_safe_src).unwrap();
    assert!(analyze_script_domains(&hist_safe, &env).is_ok());

    // 2. Refinement must NOT leak out of the `if` branch to subsequent statements!
    let leaked_src = r#"
        event 0.5 { pay(0.0, 0.5); }
        event 1.0 {
            if (fixing(0, 0) >= 10.0) {
                pay(100.0 / fixing(0, 0), 1.0);
            } else {
                pay(5.0, 1.0);
            }
            pay(100.0 / fixing(0, 0), 1.0);
        }
    "#;
    let leaked_prog = parse_script_dsl(leaked_src).unwrap();
    assert!(matches!(
        analyze_script_domains(&leaked_prog, &env),
        Err(ScriptDomainError::DivisionByZeroInterval { .. })
    ));
}

#[test]
fn transcendentals_ln_exp_sqrt_abs_and_amc_syntax_roundtrip_domains_and_aad() {
    // 1. Parser & formatter round-trip for ln, exp, sqrt, abs, CondExp E(... | ...), exercise, exercise_ccy.
    let syntax_src = r#"
        var acc = 0.0;
        event 0.5 {
            acc = exp(0.5 * ln(spot(0))) + sqrt(abs(spot(0) - 90.0));
            exercise(max(100.0 - spot(0), 0.0), 0.5, 0.0 | 1.0, spot(0), spot(0) * spot(0));
            exercise_ccy(max(100.0 - spot(1), 0.0), 1, 0.5, 0.0 | 1.0, spot(1));
        }
        event 1.0 {
            pay(acc + E(max(100.0 - spot(0), 0.0) | 1.0, spot(0), ln(spot(0))), 1.0);
        }
    "#;
    let parsed = parse_script_dsl(syntax_src).unwrap();
    let formatted = format_script_dsl(&parsed);
    let reparsed = parse_script_dsl(&formatted).unwrap();
    assert_eq!(parsed, reparsed);

    // 2. Outward IEEE-754 interval domain analysis catches ln(<=0) and sqrt(<0),
    //    while accepting branch-guarded domains.
    let env_wide = ScriptDomainEnv::single_asset(0.0, 200.0).unwrap();
    let bad_ln = parse_script_dsl("event 1.0 { pay(ln(spot(0) - 50.0), 1.0); }").unwrap();
    assert!(matches!(
        analyze_script_domains(&bad_ln, &env_wide),
        Err(ScriptDomainError::DomainViolation { .. })
    ));
    let bad_sqrt = parse_script_dsl("event 1.0 { pay(sqrt(spot(0) - 50.0), 1.0); }").unwrap();
    assert!(matches!(
        analyze_script_domains(&bad_sqrt, &env_wide),
        Err(ScriptDomainError::DomainViolation { .. })
    ));

    let guarded_trans = parse_script_dsl(
        r#"
        event 1.0 {
            if (spot(0) > 60.0) {
                pay(ln(spot(0) - 50.0) + sqrt(spot(0) - 50.0), 1.0);
            } else {
                pay(0.0, 1.0);
            }
        }
        "#,
    )
    .unwrap();
    assert!(analyze_script_domains(&guarded_trans, &env_wide).is_ok());

    // 3. Primal + Dual + Dual2 + TapeVar + scalar SSA AAD + 8-lane SIMD F64x8 AAD parity
    //    across ln, exp, sqrt, abs on an 11-path batch (8 + 3 tail lanes, covering both sides of abs).
    let trans_src = r#"
        event 1.0 {
            pay(exp(0.1 * ln(spot(0))) + 2.0 * sqrt(spot(1)) + 0.5 * abs(spot(0) - spot(1)), 1.0);
        }
    "#;
    let prog = parse_script_dsl(trans_src).unwrap();
    let ssa = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::new(0.0, 0.03)).unwrap();
    let dsl = compile_dsl_fuzzy(&prog, 0.0, HistoricalFixings::default()).unwrap();

    let s0_batch: Vec<f64> = (0..11).map(|i| 85.0 + 3.5 * (i as f64)).collect();
    let s1_batch: Vec<f64> = (0..11).map(|i| 105.0 - 1.2 * (i as f64)).collect();
    let simd_pvs = ssa.eval_f64x8(&[&s0_batch, &s1_batch]).unwrap();
    let (simd_aad_pvs, simd_aad_g) = ssa.eval_f64x8_aad(&[&s0_batch, &s1_batch]).unwrap();

    for p in 0..11 {
        let a = s0_batch[p];
        let b = s1_batch[p];
        let (sc_pv, sc_g) = ssa.eval_path_aad(&[a, b]).unwrap();
        let d_ssa = ssa
            .eval_path_generic(&[Dual::<2>::variable(a, 0), Dual::variable(b, 1)])
            .unwrap();
        let d_dsl = evaluate_compiled_dsl_path(
            &dsl,
            &[Dual::<2>::variable(a, 0), Dual::variable(b, 1)],
            &[Dual::from_value(0.03)],
            &[],
        )
        .unwrap()
        .domestic_total;
        let d2_ssa = ssa
            .eval_path_generic(&[Dual2::<2>::variable(a, 0), Dual2::variable(b, 1)])
            .unwrap();

        assert!((simd_pvs[p] - d_dsl.val).abs() < 1e-13);
        assert!((simd_aad_pvs[p] - d_dsl.val).abs() < 1e-13);
        assert!((sc_pv - d_dsl.val).abs() < 1e-13);
        assert!((d_ssa.val - d_dsl.val).abs() < 1e-13);
        assert!((d2_ssa.val - d_dsl.val).abs() < 1e-13);
        for k in 0..2 {
            assert!((sc_g[k] - d_dsl.d[k]).abs() < 1e-12);
            assert!((simd_aad_g[k][p] - d_dsl.d[k]).abs() < 1e-12);
            assert!((d_ssa.d[k] - d_dsl.d[k]).abs() < 1e-12);
            assert!((d2_ssa.d1[k] - d_dsl.d[k]).abs() < 1e-12);
        }
    }

    // TapeVar reverse mode on eval_path_generic matches Dual.
    let guard = TapeScope::guard();
    let (a_tv, b_tv) = TapeScope::with_active(|t| (t.input(92.0), t.input(101.0)));
    let pv_tv = ssa.eval_path_generic(&[a_tv, b_tv]).unwrap();
    let tape = guard.stop().expect("active tape");
    let grad = tape.gradient_from(pv_tv);
    let (_, sc_g) = ssa.eval_path_aad(&[92.0, 101.0]).unwrap();
    assert!((grad.gradient(a_tv) - sc_g[0]).abs() < 1e-13);
    assert!((grad.gradient(b_tv) - sc_g[1]).abs() < 1e-13);

    // Outward IEEE-754 checked_sqrt enclosure on normal values near MIN_POSITIVE and subnormals.
    let tiny_normal = 2.0 * f64::MIN_POSITIVE;
    let iv_normal = IntervalBounds::point(tiny_normal)
        .unwrap()
        .checked_sqrt()
        .unwrap();
    assert!(iv_normal.lo < iv_normal.hi);
    // Scaling by 2^128 / 2^64 verifies exact enclosure lo^2 <= x <= hi^2 without FMA underflow.
    let sc_x = tiny_normal * 2.0_f64.powi(128);
    let sc_lo = iv_normal.lo * 2.0_f64.powi(64);
    let sc_hi = iv_normal.hi * 2.0_f64.powi(64);
    assert!(sc_lo.mul_add(sc_lo, -sc_x) <= 0.0);
    assert!(sc_hi.mul_add(sc_hi, -sc_x) >= 0.0);

    let subnormal = f64::from_bits(3);
    let iv_sub = IntervalBounds::point(subnormal)
        .unwrap()
        .checked_sqrt()
        .unwrap();
    let sc_sx = subnormal * 2.0_f64.powi(128);
    let sc_slo = iv_sub.lo * 2.0_f64.powi(64);
    let sc_shi = iv_sub.hi * 2.0_f64.powi(64);
    assert!(sc_slo.mul_add(sc_slo, -sc_sx) <= 0.0);
    assert!(sc_shi.mul_add(sc_shi, -sc_sx) >= 0.0);
}

#[test]
fn nearby_observations_do_not_alias_an_exact_historical_reference() {
    let event = "event 1 { pay(0,1); } event 1.000000000001 { pay(hist(0,1.000000000001,999),2); }";
    let p = assert_round_trip(event);
    let path = [Dual::<2>::variable(2., 0), Dual::variable(7., 1)];
    let v = evaluate_dsl_generic(&p, 0., None, &path, &[], &[])
        .unwrap()
        .domestic_total;
    assert_eq!((v.val, v.d), (7., [0., 1.]));
    let cfg = ScriptLoweringConfig::default();
    let ssa = lower_to_compiled_multi_asset(&p, &cfg).unwrap();
    assert_eq!(ssa.eval_path_aad(&[2., 7.]).unwrap(), (7., vec![0., 1.]));
    let bad = assert_round_trip(
        "event 1 { pay(hist(0,1.000000000001,999),1); } event 1.000000000001 { pay(0,2); }",
    );
    let env = ScriptDomainEnv::single_asset(1., 10.).unwrap();
    assert!(analyze_script_domains(&bad, &env).is_err());
    assert!(lower_to_compiled_multi_asset(&bad, &cfg).is_err());
    assert!(compile_dsl_fuzzy(&bad, 0., HistoricalFixings::default()).is_err());
}

#[test]
fn fuzzy_assignments_preserve_identical_values_and_independent_slopes_at_a_hard_decision() {
    for rhs in ["spot(1)", "spot(2)"] {
        let p = assert_round_trip(&format!(
            "var x=0; event 1 {{ if spot(0)>0 {{ x=spot(1); }} else {{ x={rhs}; }} pay(x+barrier(x,0.1,0)+0*spot(2),1); }}"
        ));
        let ssa = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::new(1., 0.)).unwrap();
        let xs = [-0.999, -0.98, -0.5, -0.25, 0., 0.25, 0.5, 0.99, 0.999];
        let (pvs, grads) = ssa.eval_f64x8_aad(&[&xs, &[0.1; 9], &[0.1; 9]]).unwrap();
        for (idx, &x) in xs.iter().enumerate() {
            let path = [x, 0.1, 0.1];
            let ds = std::array::from_fn::<_, 3, _>(|i| Dual::<3>::variable(path[i], i));
            let direct = evaluate_dsl_generic(&p, 1., None, &ds, &[], &[])
                .unwrap()
                .domestic_total;
            let (pv, grad) = ssa.eval_path_aad(&path).unwrap();
            assert_eq!(direct.val, 1.1);
            assert_eq!(pv, 1.1);
            assert_eq!(pvs[idx], pv);
            let t = (x + 1.) * 0.5;
            let w = if rhs == "spot(1)" {
                1.
            } else {
                t * t * t * (10. + t * (-15. + 6. * t))
            };
            for (j, expected) in [0., w, 1. - w].into_iter().enumerate() {
                assert!((direct.d[j] - expected).abs() < 2e-15);
                assert!((grad[j] - expected).abs() < 2e-15);
                assert!((grads[j][idx] - expected).abs() < 2e-15);
            }
        }
    }
}

#[test]
fn partial_autocall_survival_scales_cash_before_applying_the_discount_factor() {
    for cash in ["pay(1.5e308,1)", "autocall(2,1,0,1.5e308,1)"] {
        let p = assert_round_trip(&format!("event 1 {{ autocall(1,1,1,0,1); {cash}; }}"));
        let rate = -2_f64.ln();
        let direct = evaluate_dsl_generic(&p, 0., None, &[1.], &[rate], &[])
            .unwrap()
            .domestic_total;
        assert_eq!(direct, 1.5e308);
        let ssa = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::new(0., rate)).unwrap();
        assert_eq!(ssa.eval_path(&[1.]).unwrap(), direct);
        assert_eq!(ssa.eval_f64x8(&[&[1.; 9]]).unwrap(), [direct; 9]);
    }
}

#[test]
fn call_delimiters_and_eof_report_the_first_unexpected_token() {
    for call in ["pay({),1)", "exercise({),1)", "pay(E(1 | {),1)"] {
        let source = format!("event 1 {{ {call}; }}");
        let err = parse_script_dsl(&source).unwrap_err();
        assert_eq!(err.span().column, source.rfind('{').unwrap() + 1);
        assert!(matches!(err, ScriptParseError::UnexpectedToken { .. }));
    }
    for newline in ["\r", "\n", "\r\n"] {
        let err = parse_script_dsl(&format!("event{newline}# £")).unwrap_err();
        assert_eq!(err.span(), ScriptSpan { line: 2, column: 4 });
    }
    assert_round_trip("var x=2; event +1 { exercise(E(x | 1, spot()), 1 | x, E(1 | x)); }");
}

#[test]
fn domain_folding_checks_structure_even_in_unreachable_branches() {
    let env = ScriptDomainEnv::single_asset(1., 2.).unwrap();
    let cfg = ScriptLoweringConfig::default();
    for expr in ["fixing(0,1)", "hist(0,2,17)"] {
        let p = assert_round_trip(&format!(
            "event 1 {{ if spot()>0 {{ pay(1,1); }} else {{ pay({expr},1); }} }} event 2 {{}}"
        ));
        assert!(matches!(
            lower_to_compiled_multi_asset(&p, &cfg),
            Err(ScriptDomainError::InvalidFixingReference { .. })
        ));
        assert!(matches!(
            fold_constant_conditions(&p, &env),
            Err(ScriptDomainError::InvalidFixingReference { .. })
        ));
    }
    let mut p = assert_round_trip(
        "event 1 { if spot()>0 { pay(1,1); } else { pay(ln(-1),1); } } event 2 {}",
    );
    assert_eq!(
        fold_constant_conditions(&p, &env)
            .unwrap()
            .eliminated_branches,
        1
    );
    p.events[1].time = 1.;
    assert!(matches!(
        analyze_script_domains(&p, &env),
        Err(ScriptDomainError::InvalidEvaluationInput(_))
    ));
}

#[test]
fn fuzzy_survival_and_negation_preserve_the_cash_and_slope_on_both_edges() {
    for stmt in [
        "if spot()>0 {} else { pay(1e18,1); }",
        "if not (spot()>0 and spot()>-2) { pay(1e18,1); }",
        "if spot()>0 or spot()>2 {} else { pay(1e18,1); }",
        "if spot()<0 { pay(1e18,1); }",
        "autocall(spot(),0,1,0,1); pay(1e18,1);",
    ] {
        let p = assert_round_trip(&format!("event 1 {{ {stmt} }}"));
        let ssa = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::new(1., 0.)).unwrap();
        let xs = [
            0.999999, 0.99999, 0.95, 0.5, 0., -0.7, -0.99999, 1., 0.999999,
        ];
        let (pvs, grads) = ssa.eval_f64x8_aad(&[&xs]).unwrap();
        for (i, &x) in xs.iter().enumerate() {
            let t = (1. - x) * 0.5;
            let pv = 1e18 * t.powi(3) * (10. + t * (-15. + 6. * t));
            let grad = -15e18 * ((1. - x) * (1. + x) / 4.).powi(2);
            let d = [Dual::<1>::variable(x, 0)];
            let direct = evaluate_dsl_generic(&p, 1., None, &d, &[], &[])
                .unwrap()
                .domestic_total;
            let fwd = ssa.eval_path_generic(&d).unwrap();
            let (v, g) = ssa.eval_path_aad(&[x]).unwrap();
            for (value, delta) in [
                (direct.val, direct.d[0]),
                (fwd.val, fwd.d[0]),
                (v, g[0]),
                (pvs[i], grads[0][i]),
            ] {
                assert!(
                    (value - pv).abs() <= 4e-15 * pv,
                    "{stmt} {x} {value} vs {pv}"
                );
                assert!(
                    (delta - grad).abs() <= 4e-15 * grad.abs(),
                    "{stmt} {x} {delta} vs {grad}"
                );
            }
        }
    }
}

#[test]
fn absolute_value_uses_the_same_kink_derivative_in_all_evaluators() {
    let prog = parse_script_dsl("event 1 { pay(abs(spot()),1); }").unwrap();
    let script = lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    let x = [-1., 0., 1., -0., 1., -2., 1., 1., 0.];
    let (pv, grads) = script.eval_f64x8_aad(&[&x]).unwrap();
    for (i, &s) in x.iter().enumerate() {
        let d = if s < 0. { -1. } else { 1. };
        let fwd = script
            .eval_path_generic(&[Dual2::<1>::variable(s, 0)])
            .unwrap();
        let guard = TapeScope::guard();
        let arg = TapeScope::with_active(|t| t.input(s));
        let out = script.eval_path_generic(&[arg]).unwrap();
        let reverse = guard.stop().unwrap().gradient_from(out);
        assert_eq!(reverse.gradient(arg), d);
        assert_eq!(fwd.d1, [d]);
        assert_eq!(script.eval_path_aad(&[s]).unwrap(), (s.abs(), vec![d]));
        assert_eq!((pv[i], grads[0][i]), (s.abs(), d));
    }
}

#[test]
fn validation_rejects_nonfinite_historical_observations_only_if_referenced() {
    let p = parse_script_dsl("event 1 { pay(fixing(0,0),1); }").unwrap();
    for invalid in [f64::NAN, f64::INFINITY] {
        let h = HistoricalFixings::new(vec![vec![invalid]]);
        assert!(p.validate_fuzzy(0., &h).is_err());
        assert!(compile_dsl_fuzzy(&p, 0., h).is_err());
        let h = HistoricalFixings::new(vec![vec![4., invalid]]);
        assert_eq!(
            evaluate_dsl_generic(&p, 0., Some(&h), &[1.], &[], &[])
                .unwrap()
                .domestic_total,
            4.
        );
    }
}

#[test]
fn fuzzy_comparison_accepts_opposite_finite_values_without_masking_failed_arithmetic() {
    for hw in [1., f64::MAX] {
        let cfg = ScriptLoweringConfig::new(hw, 0.);
        let p = parse_script_dsl("event 1 { if spot(0)>spot(1) { pay(3,1); }}").unwrap();
        let s = lower_to_compiled_multi_asset(&p, &cfg).unwrap();
        for (x, y, want) in [(1e308, -1e308, 3.), (-1e308, 1e308, 0.)] {
            let path = [x, y];
            assert_eq!(s.eval_path_aad(&path).unwrap(), (want, vec![0.; 2]));
            assert_eq!(
                s.eval_f64x8_aad(&[&[x; 9], &[y; 9]]).unwrap(),
                (vec![want; 9], vec![vec![0.; 9]; 2])
            );
        }
        let p = parse_script_dsl("event 1 { if spot(0)-spot(1)>0 { pay(3,1); }}").unwrap();
        assert!(
            lower_to_compiled_multi_asset(&p, &cfg)
                .unwrap()
                .eval_path(&[1e308, -1e308])
                .is_err()
        );
    }
}

#[test]
fn reverse_square_root_matches_the_generic_zero_slope_at_zero() {
    let p = parse_script_dsl("event 1 { pay(sqrt(spot()),1); }").unwrap();
    let s = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::default()).unwrap();
    let xs = [-0., 0., 1., 4., 0., 0., 0., 1., 0.];
    let (pvs, grads) = s.eval_f64x8_aad(&[&xs]).unwrap();
    for (i, &x) in xs.iter().enumerate() {
        let v = s.eval_path_generic(&[Dual::<1>::variable(x, 0)]).unwrap();
        assert_eq!(s.eval_path_aad(&[x]).unwrap(), (v.val, v.d.to_vec()));
        assert_eq!((pvs[i], grads[0][i]), (v.val, v.d[0]));
    }
    assert!(s.eval_path_aad(&[-1.]).is_err());
    assert!(s.eval_f64x8_aad(&[&[-1.]]).is_err());
}

#[test]
fn fractional_barrier_edge_matches_in_generic_scalar_and_packed_risk() {
    let source = parse_script_dsl("event 1 { pay(barrier(spot(), 0, 0.1),1); }").unwrap();
    let script = lower_to_compiled_multi_asset(&source, &ScriptLoweringConfig::default()).unwrap();
    let width = 0.1_f64;
    let x = -width.next_down();
    let t = (width + x) / width * 0.5;
    let v = t * t * t * (10. + t * (-15. + 6. * t));
    let g = 15. * (t * (1. - t)).powi(2) / width;
    let dual = script
        .eval_path_generic(&[Dual2::<1>::variable(x, 0)])
        .unwrap();
    let (a, b) = script.eval_path_aad(&[x]).unwrap();
    let (pv, risks) = script.eval_f64x8_aad(&[&[x; 9]]).unwrap();
    for (got, ref_value) in [
        (dual.val, v),
        (dual.d1[0], g),
        (a, v),
        (b[0], g),
        (pv[0], v),
        (risks[0][0], g),
        (risks[0][8], g),
    ] {
        assert!(
            (got / ref_value - 1.).abs() < 1e-14,
            "{got:e} vs {ref_value:e}"
        );
    }
}

#[test]
fn branch_refinement_covers_rounded_preimages() {
    // At the predecessor of one, the rounded sum is two. A real-number
    // inverse would discard that spot and fold away the payment of 100.
    for (guard, bound, x, lo, hi) in [
        ("spot()+1 >= 2", ">= 1", 1_f64.next_down(), 0., 2.),
        ("1-spot() >= 1", "<= 0", 1e-18, -1., 1.),
        ("sqrt(spot()) <= 1", "<= 1", 1_f64.next_up(), 0., 2.),
        ("exp(spot()) >= 1", ">= -1e-18", -1e-17, -1., 1.),
        ("spot()*0.5 >= 0", ">= 0", -f64::from_bits(1), -1., 1.),
        ("spot()/(-2) >= 0", "<= 0", f64::from_bits(1), -1., 1.),
    ] {
        let p = assert_round_trip(&format!(
            "event 1 {{ if {guard} {{ if spot() {bound} {{ pay(1,1); }} else {{ pay(100,1); }} }} }}"
        ));
        let env = ScriptDomainEnv::single_asset(lo, hi).unwrap();
        let folded = fold_constant_conditions(&p, &env).unwrap();
        for program in [&p, &folded.program] {
            let path =
                lower_to_compiled_multi_asset(program, &ScriptLoweringConfig::default()).unwrap();
            assert_eq!(path.eval_path(&[x]).unwrap(), 100., "{guard} at {x}");
        }
        assert!(folded.report.undiscounted_payoff_bounds[0].contains(100.));
    }
}

#[test]
fn variable_scales_guard_divisions_and_keep_exact_branches_folded() {
    let env = ScriptDomainEnv::single_asset(-2., 2.).unwrap();
    for guard in ["spot()*v >= 2", "v*spot() >= 2", "spot()/(-v) <= -0.5"] {
        let p = assert_round_trip(&format!(
            "var v=2; event 1 {{ if {guard} {{ pay(1/spot(),1); if spot() < 1 {{ pay(100,1); }} }} }}"
        ));
        let folded = fold_constant_conditions(&p, &env).unwrap();
        assert_eq!(folded.eliminated_branches, 1, "{guard}");
        assert_eq!(
            folded.report.undiscounted_payoff_bounds[0],
            IntervalBounds::new(0., 1.).unwrap()
        );
    }
}

#[test]
fn supplied_fixings_require_no_live_domain_and_keep_event_stride() {
    let p = assert_round_trip("event 1 { pay(spot(),1); } event 2 { pay(spot()+fixing(2,0),2); }");
    let env = ScriptDomainEnv::single_asset(1., 2.).unwrap();
    assert!(matches!(
        analyze_script_domains(&p, &env),
        Err(ScriptDomainError::MissingAssetDomain { asset: 2, .. })
    ));
    let history = HistoricalFixings::new(vec![vec![], vec![], vec![7.]]);
    let report = analyze_script_domains(&p, &env.with_historical(history.clone())).unwrap();
    assert_eq!(
        report.undiscounted_payoff_bounds[0],
        IntervalBounds::new(9., 11.).unwrap()
    );
    let cfg = ScriptLoweringConfig::default().with_historical(history.clone());
    let ssa = lower_to_compiled_multi_asset(&p, &cfg).unwrap();
    let path = [1., 20., 30., 2., 40., 50.];
    assert_eq!(ssa.num_spot_slots(), path.len());
    assert_eq!(ssa.eval_path(&path).unwrap(), 10.);
    assert_eq!(
        evaluate_dsl_generic(&p, 0., Some(&history), &path, &[], &[])
            .unwrap()
            .domestic_total,
        10.
    );
}

#[test]
fn same_payment_on_autocall_and_survival_cancels_the_advance() {
    // At the same date the two equal dyadic cashflows have unit combined weight.
    let p = parse_script_dsl(
        "event 0 { pay(-9007199254740992,0); }
         event 1 { autocall(spot(),0,1,9007199254740992,1); pay(9007199254740992,1); }",
    )
    .unwrap();
    let script = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::default()).unwrap();
    let spots = [
        -0.493,
        -0.489,
        -0.048,
        0.,
        0.4,
        0.45,
        0.49,
        0.5,
        0.5_f64.next_up(),
    ];
    let (pvs, grads) = script.eval_f64x8_aad(&[&[0.; 9], &spots]).unwrap();
    for (i, &spot) in spots.iter().enumerate() {
        let path = [0., spot];
        assert_eq!(
            evaluate_dsl_generic(&p, 0., None, &path, &[], &[])
                .unwrap()
                .domestic_total,
            0.
        );
        assert_eq!(script.eval_path_aad(&path).unwrap(), (0., vec![0., 0.]));
        assert_eq!((pvs[i], grads[1][i]), (0., 0.));
    }
}

#[test]
fn nested_saturated_logic_keeps_the_following_cash_decision() {
    // At a zero margin, the live operand contributes exactly 1/2.
    for condition in [
        "(spot(0)>0 or spot(1)>0) and spot(2)>=0",
        "(spot(0)>0 and spot(1)<0) or spot(2)>=0",
    ] {
        let p = parse_script_dsl(&format!(
            "var a; event 1 {{ if {condition} {{ a=1; }} pay(100*barrier(a,0.5,0),1); }}"
        ))
        .unwrap();
        let s = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::new(1., 0.)).unwrap();
        let xs = [-0.493, -0.489, 0.042, 0.21, 0.33, 0., 0.4, -0.493, -0.492];
        let (values, grads) = s.eval_f64x8_aad(&[&xs, &[2.; 9], &[0.; 9]]).unwrap();
        for (i, &x) in xs.iter().enumerate() {
            let path = [x, 2., 0.];
            assert_eq!(
                evaluate_dsl_generic(&p, 1., None, &path, &[], &[])
                    .unwrap()
                    .domestic_total,
                100.
            );
            assert_eq!(s.eval_path(&path).unwrap(), 100.);
            assert_eq!(values[i], 100.);
            assert!(grads.iter().all(|row| row[i] == 0.));
        }
    }
}
