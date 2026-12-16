use ql_scripting::{
    HistoricalFixings, MultiAssetExpr, ScriptingCompileError, SsaCompiler, SsaOpcode, SsaProgram,
    ridge_regression,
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
fn ridge_regression_and_vjp_are_finite() {
    let phi = [1.0, 0.0, 1.0, 1.0, 1.0, 2.0];
    let y = [1.0, 2.0, 3.0];
    let beta = ridge_regression(&phi, &y, 3, 2, 1e-8).unwrap();
    assert!(beta.iter().all(|x| x.is_finite()));
    let (bp, by) = ql_scripting::regression_vjp(&phi, &y, &[1.0, 1.0, 1.0], 3, 2, 1e-8).unwrap();
    assert!(bp.iter().chain(by.iter()).all(|x| x.is_finite()));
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
}
