use ql_scripting::{HistoricalFixings, MultiAssetExpr, SsaCompiler, ridge_regression};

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
