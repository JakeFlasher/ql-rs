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
fn amc_vjp_rejects_nonfinite_basis_and_impossible_exercise_weights() {
    use ql_scripting::{AmcAadMode, amc_lsmc_step_forward, amc_lsmc_step_vjp};
    let intrinsic = [1., 1.];
    let future = [0., 0.];
    let phi = [1., 1.];
    for mode in [
        AmcAadMode::FrozenPolicyDanskin,
        AmcAadMode::FullRegressionVjp,
    ] {
        let mut step = amc_lsmc_step_forward(&intrinsic, &future, &phi, 1, 0., 0.).unwrap();
        let vjp = |basis: &[f64], state: &_| {
            amc_lsmc_step_vjp(
                &intrinsic, &future, basis, 1, 0., 0., state, &[0.5; 2], mode,
            )
        };
        assert!(vjp(&[f64::NAN, 1.], &step).is_err());
        for weight in [-1., 2.] {
            step.exercise_weights[0] = weight;
            assert!(vjp(&phi, &step).is_err());
        }
    }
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

#[test]
fn ridge_and_vjp_distinguish_tiny_features_from_dependent_ones() {
    for s in [1., 1e-10, 1e10, 1e-160, 1e-200, 1e160, 1e200] {
        let phi = [1., -s, 1., 0., 1., s];
        let y = [1., 3., 5.];
        let beta = ridge_regression(&phi, &y, 3, 2, 0.).unwrap();
        assert!((beta[0] - 3.).abs() < 1e-14);
        assert!((s * beta[1] - 2.).abs() < 1e-14);
        let (bp, by) = regression_vjp(&phi, &y, &[1., 2., -1.], 3, 2, 0.).unwrap();
        for (row, expected) in bp
            .as_chunks::<2>()
            .0
            .iter()
            .zip([-4. / 3., 8. / 3., -4. / 3.])
        {
            assert!((row[1] * s - expected).abs() < 1e-14);
        }
        for (g, expected) in by.iter().zip([5. / 3., 2. / 3., -1. / 3.]) {
            assert!((g - expected).abs() < 1e-14);
        }
        let duplicate = [1., s, 1., s, 1., s];
        assert!(matches!(
            ridge_regression(&duplicate, &y, 3, 2, 0.),
            Err(ScriptingCompileError::SingularRegression)
        ));
    }
}

#[test]
fn unregularized_projection_preserves_interpolation_and_cash_units() {
    use ql_ad::{Dual2, TapeScope};
    use ql_scripting::{AmcDecision, amc_lsmc_step_forward};

    // At full rank a square unregularized fit is the identity on the response.
    let square = [0.1, 0.3, 0.4, -0.5];
    let (dx, dy) = regression_vjp(&square, &[3., 7.], &[0.2, -0.7], 2, 2, 0.).unwrap();
    assert_eq!(dx, [0.; 4]);
    assert_eq!(dy, [0.2, -0.7]);
    assert!(regression_vjp(&[1.; 4], &[3., 7.], &[0.2, -0.7], 2, 2, 0.).is_err());

    // With only an intercept, its units cannot change either the sample
    // mean or the exercise decision. Independent row moves still matter.
    for level in [1e-180, -1e-110, 1e-30, 0.1, 1e180] {
        let phi = [level; 3];
        let y = [5.; 3];
        let (dx, dy) = regression_vjp(&phi, &y, &[1.; 3], 3, 1, 0.).unwrap();
        assert_eq!(dx, [0.; 3]);
        assert_eq!(dy, [1.; 3]);
        let (dx, dy) = regression_vjp(&phi, &y, &[1., 0., -1.], 3, 1, 0.).unwrap();
        for (&d, target) in dx.iter().zip([5., 0., -5.]) {
            assert!((d * level - target).abs() < 1e-14);
        }
        assert_eq!(dy, [0.; 3]);
        let step = amc_lsmc_step_forward(&y, &y, &phi, 1, 0., 0.).unwrap();
        assert_eq!(step.fitted_continuation, y);
        assert_eq!(step.decisions, [AmcDecision::Exercise; 3]);

        let c = Dual2::<1>::from_value;
        let prices = eval_amc_lsmc_step_generic(
            &[c(5.2); 3],
            &y.map(c),
            &[Dual2::variable(level, 0); 3],
            1,
            0.,
            1.,
        )
        .unwrap();
        assert_eq!(prices[0].d1, [0.]);
        assert_eq!(prices[0].d2, [[0.]]);
        let guard = TapeScope::guard_with_hessian();
        let (x, h, v) =
            TapeScope::with_active(|t| (t.input(level), t.constant(5.2), t.constant(5.)));
        let prices = eval_amc_lsmc_step_generic(&[h; 3], &[v; 3], &[x; 3], 1, 0., 1.).unwrap();
        let tape = guard.stop().unwrap();
        let (_, g, gamma) = tape.value_grad_and_hessian(&prices[0], &[x]);
        assert_eq!(g, [0.]);
        assert_eq!(gamma, [[0.]]);
    }
}

#[test]
fn projection_preserves_cash_across_widely_separated_path_levels() {
    let phi = [1e200, 1e-200];
    let (dx, dy) = regression_vjp(&phi, &phi, &phi, 2, 1, 0.).unwrap();
    assert_eq!(dx, [0.; 2]);
    assert_eq!(dy, phi);
    let step = ql_scripting::amc_lsmc_step_forward(&phi, &phi, &phi, 1, 0., 0.).unwrap();
    assert_eq!(step.beta, [1.]);
    assert_eq!(step.fitted_continuation, phi);
}

#[test]
fn proportional_paths_resolve_one_tick_of_unexplained_cash() {
    // The fitted seed is the seed itself. Only the response residual
    // contributes to the basis gradient, multiplied by 1/s.
    for (s, u, b) in [
        (2_f64.powi(-100), 1., 1.),
        (1., 2_f64.powi(690), 2_f64.powi(-540)),
    ] {
        let phi = [s, 3. * s];
        let seed = [b, 3. * b];
        for delta in [0., f64::EPSILON] {
            let y = [(1. + delta) * u, 3. * u];
            let (dx, dy) = regression_vjp(&phi, &y, &seed, 2, 1, 0.).unwrap();
            assert_eq!(dy, seed);
            for (g, coeff) in dx.into_iter().zip([0.9, -0.3]) {
                let expected = coeff * delta * u * b / s;
                assert!(
                    (g - expected).abs() <= 2e-15 * expected.abs(),
                    "{g} vs {expected}"
                );
            }
        }
    }
    // Two pairs of opposite ticks leave the middle observation on the mean.
    let m = 100.0_f64;
    let y = [m.next_up(), m.next_up(), m.next_down(), m.next_down(), m];
    let level = std::f64::consts::PI * 9.;
    let (dx, _) = regression_vjp(&[level; 5], &y, &[2_f64.powi(200); 5], 5, 1, 0.).unwrap();
    assert_eq!(dx[4], 0.);
}

#[test]
fn ridge_fits_and_pullbacks_keep_independent_feature_cash_and_seed_units() {
    // The fitted value is the sample mean on a constant nonzero column.
    // With equal observations and equal seeds, its basis gradient vanishes.
    for (x, y, seed) in [
        (1e308, 1., 1.),
        (1., 1e308, 1.),
        (1e-310, 1e-310, 1.),
        (1e-200, 1e-200, 1e200),
        (1e200, 1e200, 1e200),
        (1e200, 1., 1e-200),
        (1., 1., 1e308),
    ] {
        let b = ridge_regression(&[x; 4], &[y; 4], 4, 1, 0.).unwrap();
        assert!((b[0] / (y / x) - 1.).abs() < 1e-14);
        let (bp, by) = regression_vjp(&[x; 4], &[y; 4], &[seed; 4], 4, 1, 0.).unwrap();
        assert_eq!(by, [seed; 4]);
        assert_eq!(bp, [0.; 4]);
    }

    // Nonconstant response and seed give nonzero derivatives for both inputs.
    // For X = [s;4], beta = mean(y) / s and v = mean(seed) / s.
    for (s, u, b) in [(1e200, 1e100, 1e200), (1e-200, 1e-100, 1e-200)] {
        let y = [u, 3. * u, 5. * u, 7. * u];
        let seed = [2. * b, 0., -b, 3. * b];
        let (bp, by) = regression_vjp(&[s; 4], &y, &seed, 4, 1, 0.).unwrap();
        for i in 0..4 {
            assert!((by[i] / b - 1.).abs() < 1e-14);
            assert!((bp[i] / u - [1., -5., -7., 11.][i]).abs() < 1e-13);
        }
    }
}

#[test]
fn ridge_preserves_exact_exercise_ties_in_cash_and_coupled_bases() {
    use ql_scripting::{
        AmcAadMode, AmcDecision, ScriptLoweringConfig, amc_lsmc_step_forward,
        lower_to_compiled_multi_asset, parse_script_dsl,
    };
    // A one-row fit has beta = 7 / (49+49), giving exactly 0.5 on replay.
    let p =
        parse_script_dsl("event 1 { exercise(0.5,1,0 | spot()); } event 2 { pay(1,2); }").unwrap();
    let script = lower_to_compiled_multi_asset(&p, &ScriptLoweringConfig::default()).unwrap();
    let paths: &[&[f64]] = &[&[7.], &[0.]];
    let replay = script
        .eval_amc_cg_aad(paths, paths, 49., AmcAadMode::FrozenPolicyDanskin)
        .unwrap();
    assert_eq!(replay.mean_pv, 0.5);

    // X = s [[1,1],[0,1]], y = s [3/2,1/2], λ=s² gives beta=[1/2,1/2].
    for s in [1., 3., 7., 13.] {
        let fit = amc_lsmc_step_forward(
            &[s, s / 2.],
            &[1.5 * s, s / 2.],
            &[s, s, 0., s],
            2,
            s * s,
            0.,
        )
        .unwrap();
        assert_eq!(fit.beta, [0.5, 0.5]);
        assert_eq!(fit.decisions, [AmcDecision::Exercise; 2]);
        assert_eq!(fit.values, [s, s / 2.]);
    }
}

#[test]
fn weighted_single_feature_exercise_has_unit_independent_fourth_derivative() {
    use ql_ad::{Dual2, Jet1, Real};
    type J = Jet1<Jet1<Dual2<1>>>;
    let x = J::variable(Jet1::variable(Dual2::variable(1., 0)));
    // With feature s*x and λ=s² the fitted value is x²/(1+x²). Differentiate
    // 1 − 0.5 H(0.5 − x²/(1+x²)) at one for the unit-width quintic H.
    for s in [2_f64.powi(-500), 1., 2_f64.powi(500)] {
        let y =
            eval_amc_lsmc_step_generic(&[J::from_f64(0.5)], &[J::one()], &[x * s], 1, s * s, 1.)
                .unwrap()[0];
        assert!((y.v.dv.d2[0][0] + 0.234375).abs() < 2e-14);
        assert!((y.dv.dv.d2[0][0] - 2.8125).abs() < 2e-14);
    }
}

#[test]
fn positive_roundoff_pivot_does_not_restore_rank() {
    let y = [1., 2., 3.];
    let duplicate = [0.355, 0.1].repeat(3);
    assert_eq!(
        ridge_regression(&duplicate, &y, 3, 2, 0.),
        Err(ScriptingCompileError::SingularRegression)
    );
    assert_eq!(ridge_regression(&[0.; 6], &y, 3, 2, 1.).unwrap(), [0.; 2]);

    // The fourth row is the sum of the first three. Small earlier pivots
    // can amplify roundoff enough to pass the final diagonal check.
    for d in [0.5, 2_f64.powi(-20)] {
        let rows = [
            [1., 1., 0., 0.],
            [0., d, 1., 0.],
            [0., 0., d, 1.],
            [1., 1. + d, 1. + d, 1.],
        ];
        for n in [3, 4] {
            let phi = rows[..n].as_flattened();
            let fit = |ridge| ridge_regression(phi, &[1., 2., 3., 4.][..n], n, 4, ridge);
            assert_eq!(fit(0.), Err(ScriptingCompileError::SingularRegression));
            assert!(fit(1.).is_ok());
        }
    }

    // A small positive pivot in an independent direction must still solve.
    let (b, c, d) = (2_f64.powi(-510), 2_f64.powi(500), 2_f64.powi(-24));
    let phi = [1., b, 0., 0., b * d, c, 0., 0., c];
    let beta = ridge_regression(&phi, &[2., 1. + d, 1.], 3, 3, 0.).unwrap();
    assert_eq!(beta, [1., 1. / b, 1. / c]);
}
