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
fn checked_gbm_requires_an_observed_spot_and_valid_buffer_sizes() {
    let mut program = BytecodeProgram {
        ops: vec![OpCode::LoadSpot, OpCode::Pay { discount_time: 1.0 }],
        times: vec![1.0],
        num_vars: 0,
    };
    assert!(program.validate_typed().is_err());
    program.ops.insert(0, OpCode::BeginStep { step_idx: 0 });

    let mut engine = ScriptMcEngine {
        n_paths: 0,
        seed: 7,
    };
    assert!(engine.try_price_gbm(&program, 100., 0., 0., 0.).is_err());
    assert_eq!(engine.price_gbm(&program, 100., 0., 0., 0.), 100.);
    engine.n_paths = 1;
    assert_eq!(engine.try_price_gbm(&program, 100., 0., 0., 0.), Ok(100.));
    program.num_vars = usize::MAX;
    assert!(engine.try_price_gbm(&program, 100., 0., 0., 0.).is_err());
}

#[test]
fn gbm_antithetic_average_preserves_large_finite_cash_and_risk() {
    let program = BytecodeProgram {
        ops: vec![
            OpCode::BeginStep { step_idx: 0 },
            OpCode::LoadSpot,
            OpCode::Pay { discount_time: 0. },
        ],
        times: vec![0.],
        num_vars: 0,
    };
    let c = Dual2::<1>::from_value;
    for n_paths in [1, 9, 1024] {
        let engine = ScriptMcEngine { n_paths, seed: 7 };
        for cash in [1.0, 1e307, 1e308, f64::MAX] {
            let mut spot = c(cash);
            spot.d1[0] = 1e308;
            spot.d2[0][0] = -1e308;
            let value = engine
                .try_price_gbm(&program, spot, c(0.), c(0.), c(0.))
                .unwrap();
            for (v, w) in [
                (value.val, cash),
                (value.d1[0], 1e308),
                (value.d2[0][0], -1e308),
            ] {
                assert!((v / w - 1.).abs() < 3e-14, "{v} vs {w}");
            }
            assert!((engine.price_gbm(&program, cash, 0., 0., 0.) / cash - 1.).abs() < 3e-14);
        }
    }
    let guard = TapeScope::guard_with_hessian();
    let spot = TapeScope::with_active(|t| t.input(1e308));
    let zero = TapeVar::zero();
    let engine = ScriptMcEngine {
        n_paths: 9,
        seed: 7,
    };
    let value = engine
        .try_price_gbm(&program, spot, zero, zero, zero)
        .unwrap();
    let (price, gradient, hessian) = guard
        .stop()
        .unwrap()
        .value_grad_and_hessian(&value, &[spot]);
    assert!((price / 1e308 - 1.).abs() < 1e-14);
    assert!((gradient[0] - 1.).abs() < 1e-14);
    assert_eq!(hessian[0][0], 0.);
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

#[test]
fn ql_scripting_vm_rolls_back_tape_on_runtime_div_by_zero_and_rejects_negative_widths() {
    // 1. Negative SmoothStep and Autocall widths must be rejected by validate().
    let bad_smooth = BytecodeProgram {
        ops: vec![
            OpCode::BeginStep { step_idx: 0 },
            OpCode::LoadSpot,
            OpCode::LoadConst(100.0),
            OpCode::SmoothStep(-0.5),
            OpCode::Pay { discount_time: 1.0 },
        ],
        times: vec![1.0],
        num_vars: 0,
    };
    assert!(bad_smooth.validate().is_err());

    let bad_autocall = BytecodeProgram {
        ops: vec![
            OpCode::BeginStep { step_idx: 0 },
            OpCode::LoadSpot,
            OpCode::LoadConst(100.0),
            OpCode::Autocall {
                barrier: 105.0,
                half_width: -0.1,
                discount_time: 1.0,
            },
        ],
        times: vec![1.0],
        num_vars: 0,
    };
    assert!(bad_autocall.validate().is_err());

    // 2. Program that records ops then divides by zero -> try_eval_path & try_price_gbm roll back tape!
    let div_zero = BytecodeProgram {
        ops: vec![
            OpCode::BeginStep { step_idx: 0 },
            OpCode::LoadSpot,
            OpCode::LoadConst(5.0),
            OpCode::Add,
            OpCode::LoadConst(0.0),
            OpCode::Div,
            OpCode::Pay { discount_time: 1.0 },
        ],
        times: vec![1.0],
        num_vars: 0,
    };
    assert!(div_zero.validate().is_ok());

    let guard = TapeScope::guard_with_capacity(512);
    let spot = TapeScope::with_active(|t| t.input(100.0));
    let rate = TapeScope::with_active(|t| t.input(0.03));
    let vol = TapeScope::with_active(|t| t.input(0.20));
    let div = TapeScope::with_active(|t| t.input(0.01));
    let snap = TapeScope::with_active(|t| t.len());

    let mut vars = [];
    let mut stack = Vec::new();
    assert!(
        div_zero
            .try_eval_path(&[spot], rate, &mut vars, &mut stack)
            .is_err()
    );
    assert!(stack.is_empty());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // 3. Program that stores into vars[0] before dividing by zero must clear caller-owned
    // stack and reset vars to TapeVar::zero() so no dangling TapeVar indices remain.
    let store_then_div_zero = BytecodeProgram {
        ops: vec![
            OpCode::BeginStep { step_idx: 0 },
            OpCode::LoadSpot,
            OpCode::StoreVar(0),
            OpCode::LoadVar(0),
            OpCode::LoadConst(5.0),
            OpCode::Add,
            OpCode::StoreVar(0),
            OpCode::LoadVar(0),
            OpCode::LoadConst(0.0),
            OpCode::Div,
            OpCode::Pay { discount_time: 1.0 },
        ],
        times: vec![1.0],
        num_vars: 1,
    };
    assert!(store_then_div_zero.validate().is_ok());

    let mut stored_vars = [TapeVar::from_f64(42.0)];
    let mut stored_stack = Vec::new();
    assert!(
        store_then_div_zero
            .try_eval_path(&[spot], rate, &mut stored_vars, &mut stored_stack)
            .is_err()
    );
    assert!(stored_stack.is_empty());
    assert_eq!(stored_vars[0], TapeVar::zero());
    assert_eq!(stored_vars[0].idx, TapeVar::zero().idx);
    assert_eq!(stored_vars[0].tape_id, TapeVar::zero().tape_id);
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    let mc = ScriptMcEngine {
        n_paths: 8,
        seed: 7,
    };
    assert!(mc.try_price_gbm(&div_zero, spot, vol, rate, div).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn autocallable_principal_protected_put_zero_is_finite_and_ad_smooth() {
    for put in [0.0, -10.0] {
        let product =
            ScriptedProduct::autocallable(vec![0.5, 1.0], 105.0, 95.0, 0.04, 100.0, put, 2.0);
        let program =
            BytecodeProgram::try_compile(&product).expect("principal-protected autocallable valid");

        // Deterministic deep-OTM path: no coupons, no autocall, full principal returned at T=1.
        let det_engine = ScriptMcEngine {
            n_paths: 4,
            seed: 11,
        };
        let det_price = det_engine
            .try_price_gbm(&program, 50.0, 0.0, 0.03, 0.0)
            .expect("finite deterministic price");
        let expected_principal_pv = 100.0 * (-0.03_f64).exp();
        assert!(
            (det_price - expected_principal_pv).abs() < 1e-12,
            "put={put}: got {det_price}, expected {expected_principal_pv}"
        );

        // Stochastic MC with forward Dual and reverse TapeVar AD parity vs central FD.
        let engine = ScriptMcEngine {
            n_paths: 1_024,
            seed: 19,
        };
        let dual = engine
            .try_price_gbm(
                &program,
                Dual::<2>::variable(100.0, 0),
                Dual::<2>::variable(0.20, 1),
                Dual::from_value(0.03),
                Dual::from_value(0.0),
            )
            .expect("finite Dual price");
        assert!(dual.all_lanes_finite());

        let h = 1e-4;
        let spot_fd = (engine
            .try_price_gbm(&program, 100.0 + h, 0.20, 0.03, 0.0)
            .unwrap()
            - engine
                .try_price_gbm(&program, 100.0 - h, 0.20, 0.03, 0.0)
                .unwrap())
            / (2.0 * h);
        let vol_fd = (engine
            .try_price_gbm(&program, 100.0, 0.20 + h, 0.03, 0.0)
            .unwrap()
            - engine
                .try_price_gbm(&program, 100.0, 0.20 - h, 0.03, 0.0)
                .unwrap())
            / (2.0 * h);
        assert!(
            (dual.d[0] - spot_fd).abs() < 1e-4,
            "put={put}: spot dual={} vs fd={spot_fd}",
            dual.d[0]
        );
        assert!(
            (dual.d[1] - vol_fd).abs() < 1e-4,
            "put={put}: vol dual={} vs fd={vol_fd}",
            dual.d[1]
        );

        let guard = TapeScope::guard_with_capacity(262_144);
        let s_tv = TapeScope::with_active(|t| t.input(100.0));
        let v_tv = TapeScope::with_active(|t| t.input(0.20));
        let r_tv = TapeVar::from_f64(0.03);
        let q_tv = TapeVar::zero();
        let tv_price = engine
            .try_price_gbm(&program, s_tv, v_tv, r_tv, q_tv)
            .expect("finite TapeVar price");
        let tape = guard.stop().expect("active tape");
        let adj = tape.gradient_from(tv_price);
        let grad = [adj.gradient(s_tv), adj.gradient(v_tv)];
        assert!((tv_price.val() - dual.val).abs() < 1e-12);
        assert!((grad[0] - dual.d[0]).abs() < 1e-10);
        assert!((grad[1] - dual.d[1]).abs() < 1e-10);
    }
}
