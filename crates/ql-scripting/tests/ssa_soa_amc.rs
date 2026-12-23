use ql_scripting::{
    HistoricalFixings, MultiAssetExpr, ScriptingCompileError, SsaCompiler, SsaOpcode, SsaProgram,
    eval_amc_lsmc_step_generic, regression_vjp, ridge_regression,
};

#[test]
fn hash_cons_and_soa_match_scalar() {
    let x = MultiAssetExpr::Asset(0);
    let expr = x.clone() * x.clone() + MultiAssetExpr::Const(1.0);
    let p = SsaCompiler::default()
        .compile(&[expr.clone(), expr])
        .unwrap();
    assert_eq!(p.outputs[0], p.outputs[1]);
    let a = [2.0, 3.0, 4.0];
    let out = p.eval_soa(&[&a], &[], None).unwrap();
    assert_eq!(out[0], vec![5.0, 10.0, 17.0]);
    assert_eq!(p.eval_path(&[2.0], &[]).unwrap()[0], 5.0);
}

#[test]
fn historical_fixings_specialize_to_constants() {
    let p = SsaCompiler::default()
        .with_historical(HistoricalFixings::new(vec![vec![7.0]]))
        .compile_one(&MultiAssetExpr::Fixing {
            asset: 0,
            fixing: 0,
        })
        .unwrap();
    let a = [1.0, 2.0];
    assert_eq!(p.eval_soa(&[&a], &[], None).unwrap()[0], vec![7.0, 7.0]);
}

#[test]
fn ridge_regression_and_vjp_reproduce_a_linear_fit() {
    let phi = [1.0, 0.0, 1.0, 1.0, 1.0, 2.0];
    let y = [1.0, 2.0, 3.0];
    let beta = ridge_regression(&phi, &y, 3, 2, 0.0).unwrap();
    assert!(beta.iter().all(|x| (x - 1.).abs() < 1e-14));
    let (bp, by) = regression_vjp(&phi, &y, &[1.; 3], 3, 2, 0.0).unwrap();
    assert!(bp.iter().all(|g| g.abs() < 1e-14));
    assert!(by.iter().all(|g| (g - 1.).abs() < 1e-14));

    // At unit ridge the normal matrix is [[4, 3], [3, 6]].
    let beta = ridge_regression(&phi, &y, 3, 2, 1.).unwrap();
    assert!((beta[0] - 0.8).abs() < 1e-14 && (beta[1] - 14. / 15.).abs() < 1e-14);
    let (bp, by) = regression_vjp(&phi, &y, &[1.; 3], 3, 2, 1.).unwrap();
    assert!(bp.iter().all(|g| g.is_finite()));
    assert!(
        by.iter()
            .zip([0.6, 0.8, 1.])
            .all(|(g, want)| (g - want).abs() < 1e-14)
    );
}

#[test]
fn ridge_rejects_dimension_overflow_and_nonfinite_ad_lanes() {
    use ql_ad::Dual2;
    let y = [1., 2.];
    assert!(ridge_regression(&[], &y, 2, usize::MAX, 0.).is_err());
    assert!(regression_vjp(&[], &y, &y, 2, usize::MAX, 0.).is_err());
    assert!(eval_amc_lsmc_step_generic(&y, &y, &[], usize::MAX, 0., 0.1).is_err());

    let y = y.map(Dual2::<2>::from_value);
    let mut basis = [Dual2::from_value(1.); 2];
    basis[1].d2[0][1] = f64::NAN;
    assert!(eval_amc_lsmc_step_generic(&y, &y, &basis, 1, 0., 0.1).is_err());
}

#[test]
fn ssa_rejects_invalid_slots_and_hidden_nonfinite_values() {
    use MultiAssetExpr::*;
    let compiler = SsaCompiler::default();
    for expr in [
        Asset(usize::MAX),
        Var(usize::MAX),
        Fixing {
            asset: 0,
            fixing: usize::MAX,
        },
        Const(2.).barrier(1., -0.1),
        Const(2.).barrier(f64::NAN, 0.),
        Historical {
            asset: 0,
            time: f64::NEG_INFINITY,
            value: 1.,
        },
    ] {
        assert!(compiler.compile_one(&expr).is_err());
    }
    let mut expr = compiler
        .compile_one(&(Spot / Const(0.)).min(Const(1.)))
        .unwrap();
    assert!(expr.eval_path(&[1.], &[]).is_err());
    expr.instructions[0] = SsaOpcode::Add { dst: 0, a: 1, b: 1 };
    assert!(expr.validate().is_err());
}

#[test]
fn continuation_writes_its_destination_across_evaluators() {
    use ql_scripting::{ScriptLoweringConfig, lower_to_compiled_multi_asset, parse_script_dsl};

    let prog = parse_script_dsl("event 1 { pay(spot(), 1); }").unwrap();
    let mut script =
        lower_to_compiled_multi_asset(&prog, &ScriptLoweringConfig::default()).unwrap();
    script.ssa = SsaProgram {
        instructions: vec![
            SsaOpcode::Asset(0),
            SsaOpcode::Const(2.),
            SsaOpcode::Add { dst: 3, a: 0, b: 1 },
            SsaOpcode::Continuation {
                dst: 2,
                continuation: 0,
            },
        ],
        outputs: vec![3],
        registers: 4,
        num_assets: 1,
        num_vars: 0,
        fixing_count: 0,
    };
    assert_eq!(script.ssa.eval_path(&[5.], &[]).unwrap(), [7.]);
    assert_eq!(script.eval_path(&[5.]).unwrap(), 7.);
    assert_eq!(script.eval_path_generic(&[5.]).unwrap(), 7.);
    assert_eq!(script.eval_path_aad(&[5.]).unwrap(), (7., vec![1.]));
    let batch = &[&[5.; 9][..]];
    assert_eq!(script.eval_f64x8(batch).unwrap(), [7.; 9]);
    assert_eq!(
        script.eval_f64x8_aad(batch).unwrap(),
        (vec![7.; 9], vec![vec![1.; 9]])
    );
}

#[test]
fn ssa_program_multi_asset_eval_path_validation_amc_and_fixings() {
    // 1. Multi-asset eval_path matches eval_soa.
    let expr = MultiAssetExpr::Asset(0) + MultiAssetExpr::Asset(1);
    let p = SsaCompiler::default().compile_one(&expr).unwrap();
    assert_eq!(
        p.eval_soa(&[&[10.0], &[20.0]], &[], None).unwrap(),
        vec![vec![30.0]]
    );
    assert_eq!(p.eval_path(&[10.0, 20.0], &[]).unwrap(), vec![30.0]);
    assert!(p.eval_soa(&[&[10.0], &[20.0, 21.0]], &[], None).is_err());

    // 2. validate() rejects instructions.len() > registers and out-of-range Exercise.intrinsic.
    let bad_len = SsaProgram {
        instructions: vec![SsaOpcode::Const(1.0), SsaOpcode::Const(2.0)],
        outputs: vec![0],
        registers: 1,
        num_assets: 0,
        num_vars: 0,
        fixing_count: 0,
    };
    assert!(matches!(
        bad_len.validate(),
        Err(ScriptingCompileError::InvalidInput(_))
    ));
    let bad_ex = SsaProgram {
        instructions: vec![
            SsaOpcode::Const(1.0),
            SsaOpcode::Exercise {
                dst: 1,
                intrinsic: 99,
                continuation: 0,
                half_width: 0.0,
            },
        ],
        outputs: vec![1],
        registers: 2,
        num_assets: 0,
        num_vars: 0,
        fixing_count: 0,
    };
    assert!(matches!(
        bad_ex.validate(),
        Err(ScriptingCompileError::InvalidInput(_))
    ));

    // 3. SsaOpcode::Fixing rejects missing HistoricalFixings instead of indexing MC path index.
    let fix_prog = SsaCompiler::default()
        .compile_one(&MultiAssetExpr::Fixing {
            asset: 0,
            fixing: 2,
        })
        .unwrap();
    assert!(matches!(
        fix_prog.eval_soa(&[&[100.0, 200.0, 300.0]], &[], None),
        Err(ScriptingCompileError::InvalidInput(_))
    ));
    let hist = HistoricalFixings::new(vec![vec![11.0, 22.0, 33.0]]);
    assert_eq!(
        fix_prog
            .eval_soa(&[&[100.0, 200.0, 300.0]], &[], Some(&hist))
            .unwrap(),
        vec![vec![33.0, 33.0, 33.0]]
    );

    // 4. eval_soa_with_amc does not clobber Var(0) with continuation values.
    let amc_prog = SsaProgram {
        instructions: vec![
            SsaOpcode::Asset(0),
            SsaOpcode::Var(0),
            SsaOpcode::Add { dst: 2, a: 0, b: 1 },
            SsaOpcode::Exercise {
                dst: 3,
                intrinsic: 2,
                continuation: 0,
                half_width: 0.0,
            },
        ],
        outputs: vec![3, 1],
        registers: 4,
        num_assets: 1,
        num_vars: 1,
        fixing_count: 0,
    };
    // Asset = [10.0, 2.0], Var(0) = 5.0 -> intrinsic = [15.0, 7.0], continuation[0] = 12.0.
    let amc_out = amc_prog
        .eval_soa_with_amc(&[&[10.0, 2.0]], &[5.0], &[12.0], None)
        .unwrap();
    assert_eq!(amc_out[0], vec![15.0, 12.0]);
    assert_eq!(amc_out[1], vec![5.0, 5.0]);

    // A continuation can come from the external AMC table without a local register.
    let mut external = amc_prog;
    if let SsaOpcode::Exercise { continuation, .. } = &mut external.instructions[3] {
        *continuation = 3;
    }
    assert!(external.validate().is_err());
    assert_eq!(
        external
            .eval_soa_with_amc(&[&[10.0, 2.0]], &[5.0], &[0., 0., 0., 12.], None)
            .unwrap(),
        amc_out
    );
}

#[test]
fn structural_cse_deduplicates_equivalent_expressions_with_deterministic_stream() {
    use MultiAssetExpr::*;

    // 1. Canonical equivalence across Spot/Asset(0), Const/Constant, -0.0/+0.0, and folded constants.
    let e_a = Spot + Const(2.0);
    let e_b = Asset(0) + (Constant(1.0) + Const(1.0));
    let e_zero_pos = Const(0.0);
    let e_zero_neg = Const(-0.0);
    let compiled = SsaCompiler::default()
        .compile(&[e_a, e_b, e_zero_pos, e_zero_neg])
        .unwrap();
    assert_eq!(compiled.outputs[0], compiled.outputs[1]);
    assert_eq!(compiled.outputs[2], compiled.outputs[3]);
    assert_eq!(
        compiled.instructions,
        vec![
            SsaOpcode::Asset(0),
            SsaOpcode::Const(2.0),
            SsaOpcode::Add { dst: 2, a: 0, b: 1 },
            SsaOpcode::Const(0.0),
        ]
    );

    // 2. Constant folding still succeeds inside a 1-register budget without emitting dead operands.
    let folded = SsaCompiler::new(1)
        .compile_one(&(Const(2.0) * Const(3.0) + Const(4.0)))
        .unwrap();
    assert_eq!(folded.instructions, vec![SsaOpcode::Const(10.0)]);
    assert_eq!(folded.outputs, vec![0]);

    // 3. Repeated complex subexpressions with Barrier and SmoothStep deduplicate deterministically.
    let core = (Asset(0) - Asset(1)).max(Const(0.0));
    let b1 = core.clone().barrier(5.0, 0.5);
    let b2 = (Spot - Asset(1)).max(Constant(-0.0)).barrier(5.0, 0.5);
    let s1 = SmoothStep {
        x: Box::new(core.clone()),
        threshold: Box::new(Asset(1)),
        half_width: 1.0,
    };
    let s2 = SmoothStep {
        x: Box::new(core),
        threshold: Box::new(Asset(1)),
        half_width: 1.0,
    };
    let expr = (b1 * s1) + (b2 * s2);
    let p1 = SsaCompiler::default().compile_one(&expr).unwrap();
    let p2 = SsaCompiler::default().compile_one(&expr).unwrap();
    assert_eq!(p1, p2, "compiled SSA stream must be deterministic");
    // Only one SmoothBarrier and one SmoothStep instruction should be emitted.
    assert_eq!(
        p1.instructions
            .iter()
            .filter(|op| matches!(op, SsaOpcode::SmoothBarrier { .. }))
            .count(),
        1
    );
    assert_eq!(
        p1.instructions
            .iter()
            .filter(|op| matches!(op, SsaOpcode::SmoothStep { .. }))
            .count(),
        1
    );
    let soa = p1
        .eval_soa(&[&[10.0, 12.0, 4.0], &[3.0, 8.0, 6.0]], &[], None)
        .unwrap();
    for i in 0..3 {
        let a0 = [10.0, 12.0, 4.0][i];
        let a1 = [3.0, 8.0, 6.0][i];
        let scalar = p1.eval_path(&[a0, a1], &[]).unwrap()[0];
        assert!((soa[0][i] - scalar).abs() < 1e-14);
    }
}
