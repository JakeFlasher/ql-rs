use ql_ad::*;
use ql_scripting::*;
use ql_vol::black_scholes_price;
#[test]
fn asian_call_single_step_matches_black_scholes() {
    let p = ScriptedProduct::asian_call(vec![1.0], 100.0, 1.0);
    let b = BytecodeProgram::compile(&p);
    assert_eq!(b.times.len(), 1);
    let e = ScriptMcEngine {
        n_paths: 32_768,
        seed: 42,
    };
    let x = e.price_gbm::<f64>(&b, 100.0, 0.2, 0.03, 0.0);
    let reference = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.0, true);
    assert!((x - reference).abs() < 2e-2, "mc={x}, bs={reference}");
}
#[test]
fn autocallable_fuzzy_aad_matches_fd() {
    let p = BytecodeProgram::compile(&ScriptedProduct::autocallable(
        vec![0.5, 1.0],
        105.0,
        95.0,
        0.04,
        100.0,
        85.0,
        2.0,
    ));
    assert_eq!(p.times.len(), 2);
    let engine = ScriptMcEngine {
        n_paths: 2_048,
        seed: 7,
    };
    let price = engine.price_gbm(
        &p,
        Dual::<2>::variable(100.0, 0),
        Dual::<2>::variable(0.2, 1),
        Dual::from_value(0.03),
        Dual::from_value(0.0),
    );
    let h = 1e-4;
    let spot_up = engine.price_gbm(&p, 100.0 + h, 0.2, 0.03, 0.0);
    let spot_dn = engine.price_gbm(&p, 100.0 - h, 0.2, 0.03, 0.0);
    let vol_up = engine.price_gbm(&p, 100.0, 0.2 + h, 0.03, 0.0);
    let vol_dn = engine.price_gbm(&p, 100.0, 0.2 - h, 0.03, 0.0);
    assert!((price.d[0] - (spot_up - spot_dn) / (2.0 * h)).abs() < 1e-4);
    assert!((price.d[1] - (vol_up - vol_dn) / (2.0 * h)).abs() < 1e-4);
}
#[test]
fn tarn_monotone() {
    let e = ScriptMcEngine {
        n_paths: 256,
        seed: 4,
    };
    let a = e.price_gbm::<f64>(
        &BytecodeProgram::compile(&ScriptedProduct::tarn(vec![0.5, 1.], 100., 5., 1., 1.)),
        100.,
        0.2,
        0.03,
        0.,
    );
    let b = e.price_gbm::<f64>(
        &BytecodeProgram::compile(&ScriptedProduct::tarn(vec![0.5, 1.], 100., 15., 1., 1.)),
        100.,
        0.2,
        0.03,
        0.,
    );
    assert!(b >= a);
}

#[test]
fn tarn_target_knocks_out_at_the_cap() {
    let p = BytecodeProgram::compile(&ScriptedProduct::tarn(
        vec![0.5, 1.0, 1.5],
        100.0,
        5.0,
        1.0,
        0.5,
    ));
    let mut vars = vec![0.0; p.num_vars];
    let mut stack = Vec::new();
    let pv = p.eval_path(&[110.0, 110.0, 110.0], 0.0, &mut vars, &mut stack);
    assert!((pv - 6.0).abs() < 1e-12, "pv={pv}");
}

#[test]
fn checked_vm_rejects_invalid_intermediates_but_preserves_unchecked_nan_floor() {
    let program = BytecodeProgram {
        ops: vec![
            OpCode::LoadConst(0.0),
            OpCode::LoadConst(0.0),
            OpCode::Div,
            OpCode::LoadConst(1.0),
            OpCode::Max,
            OpCode::Pay { discount_time: 0.0 },
        ],
        times: vec![],
        num_vars: 0,
    };
    let mut stack = Vec::new();
    let mut vars = [];
    assert_eq!(
        program.eval_path::<f64>(&[], 0.0, &mut vars, &mut stack),
        1.0
    );
    assert!(
        program
            .try_eval_path::<f64>(&[], 0.0, &mut vars, &mut stack)
            .is_err()
    );
    let engine = ScriptMcEngine {
        n_paths: 3,
        seed: 7,
    };
    assert!(
        engine
            .try_price_gbm(&program, 100.0, 0.2, 0.03, 0.0)
            .is_err()
    );
    let p = BytecodeProgram {
        ops: vec![
            OpCode::BeginStep { step_idx: 0 },
            OpCode::LoadSpot,
            OpCode::Pay { discount_time: 0.0 },
        ],
        times: vec![1.0],
        num_vars: 0,
    };
    let poisoned = Dual2::<1> {
        val: 100.0,
        d1: [0.0],
        d2: [[f64::NAN]],
    };
    assert!(
        p.try_eval_path(
            &[poisoned],
            Dual2::from_value(0.0),
            &mut [],
            &mut Vec::new()
        )
        .is_err()
    );
    assert_eq!(
        program
            .try_eval_path::<f64>(&[], 0.0, &mut [], &mut Vec::new())
            .unwrap_err(),
        "non-finite arithmetic at pc 2"
    );
}

#[test]
fn checked_gbm_rejects_invalid_parameters() {
    let program = BytecodeProgram::compile(&ScriptedProduct::asian_call(vec![1.0], 100.0, 1.0));
    let engine = ScriptMcEngine {
        n_paths: 1,
        seed: 7,
    };
    let valid = [100.0, 0.2, 0.03, 0.0];
    for index in 0..valid.len() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut inputs = valid;
            inputs[index] = invalid;
            let [s, v, r, d] = inputs;
            assert!(engine.try_price_gbm(&program, s, v, r, d).is_err());

            let mut inputs = valid.map(Dual::<1>::from_value);
            inputs[index].d[0] = invalid;
            let [s, v, r, d] = inputs;
            assert!(engine.try_price_gbm(&program, s, v, r, d).is_err());

            let mut inputs = valid.map(Dual2::<1>::from_value);
            inputs[index].d2[0][0] = invalid;
            let [s, v, r, d] = inputs;
            assert!(engine.try_price_gbm(&program, s, v, r, d).is_err());
        }
    }
    for (spot, vol) in [(0.0, 0.2), (-1.0, 0.2), (100.0, -0.1)] {
        assert!(
            engine
                .try_price_gbm(&program, spot, vol, 0.03, 0.0)
                .is_err()
        );
    }
}

#[test]
fn unchecked_gbm_runs_linear_payoff_with_non_finite_parameters() {
    let program = BytecodeProgram {
        ops: vec![
            OpCode::BeginStep { step_idx: 0 },
            OpCode::LoadSpot,
            OpCode::Pay { discount_time: 1.0 },
        ],
        times: vec![1.0],
        num_vars: 0,
    };
    let engine = ScriptMcEngine {
        n_paths: 1,
        seed: 7,
    };
    let valid = [100.0, 0.2, 0.03, 0.0];
    for index in 0..valid.len() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut inputs = valid;
            inputs[index] = invalid;
            let [s, v, r, d] = inputs;
            let price = engine.price_gbm(&program, s, v, r, d);
            if invalid.is_nan() {
                assert!(price.is_nan());
            }

            let mut inputs = valid.map(Dual::<1>::from_value);
            inputs[index].d[0] = invalid;
            let [s, v, r, d] = inputs;
            let price = engine.price_gbm(&program, s, v, r, d);
            assert!(price.val.is_finite());
            assert!(!price.d[0].is_finite());

            let mut inputs = valid.map(Dual2::<1>::from_value);
            inputs[index].d2[0][0] = invalid;
            let [s, v, r, d] = inputs;
            let price = engine.price_gbm(&program, s, v, r, d);
            assert!(price.val.is_finite());
            assert!(!price.d2[0][0].is_finite());
        }
    }
}

#[test]
fn unchecked_gbm_preserves_asian_call_nan_floor() {
    let program =
        BytecodeProgram::compile(&ScriptedProduct::asian_call(vec![0.5, 1.0], 100.0, 1.0));
    let engine = ScriptMcEngine {
        n_paths: 1,
        seed: 7,
    };
    assert_eq!(engine.price_gbm(&program, 100.0, f64::NAN, 0.03, 0.0), 0.0);
}

#[test]
#[should_panic(expected = "ScriptMcEngine::price_gbm requires a validated program")]
fn invalid_bytecode_is_not_hidden_by_nan_parameters() {
    let program = BytecodeProgram {
        ops: vec![OpCode::Add],
        times: vec![1.0],
        num_vars: 0,
    };
    ScriptMcEngine {
        n_paths: 1,
        seed: 7,
    }
    .price_gbm(&program, f64::NAN, 0.2, 0.03, 0.0);
}
