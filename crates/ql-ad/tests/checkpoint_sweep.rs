use ql_ad::{ArenaTape, Dual2, Jet2Term, ScaledJetCoeff, TapeScope, TapeVar};

fn term(weight: f64, exponent: i64) -> Jet2Term<1> {
    Jet2Term {
        grad: [ScaledJetCoeff::from_f64(weight).scale_exp2(exponent)],
        hess: [[ScaledJetCoeff::ZERO]],
    }
}

// A prefix derivative of 2^±1200 is representable only as a product.
fn prefix(t: &mut ArenaTape, exponent: i32) -> [TapeVar; 3] {
    let x = t.input(0.);
    let y = t.input(0.);
    let scale = 2f64.powi(-exponent / 2);
    let pivot = t.record_unary(x, 0., scale);
    let v = t.record_unary(pivot, 0., scale);
    t.set_mark();
    [x, y, v]
}

fn sweep(t: &mut ArenaTape, out: TapeVar, sum: &mut [f64]) {
    let mut scratch = vec![0.; t.len()];
    scratch[out.idx as usize] = 1.;
    t.propagate_to_mark(&mut scratch);
    for (dst, x) in sum.iter_mut().zip(scratch) {
        *dst += x;
    }
    t.rewind_to_mark();
}

#[test]
fn mixed_suffixes_keep_the_unrelated_wide_lane_in_both_orders() {
    for second in [false, true] {
        for exponent in [-1200, 1200] {
            for order in ["wp", "pw", "ww", "wpw", "pwp", "pwpwp", "wwppww", "wppw"] {
                let mut t = ArenaTape::with_capacity(16);
                if second {
                    t.enable_hessian();
                }
                let [x, y, v] = prefix(&mut t, exponent);
                let mut sum = vec![0.; t.mark()];
                let mut expected = (0., 0.);
                for kind in order.chars() {
                    let out = if kind == 'w' {
                        expected.0 += 1.;
                        t.record_jet2_terms(&[v], 0., &[term(1., exponent.into())])
                    } else {
                        expected.1 += 2.;
                        t.record_unary(y, 0., 2.)
                    };
                    sweep(&mut t, out, &mut sum);
                }
                t.propagate_mark_to_start(&mut sum);
                assert_eq!(
                    (sum[x.idx as usize], sum[y.idx as usize]),
                    expected,
                    "{exponent} {order}"
                );
                t.clear();
            }
        }
    }
}

fn add_path(t: &mut ArenaTape, v: TapeVar, sum: &mut [f64], weight: f64, tail: f64) {
    let out = if tail == 0. {
        t.record_unary(v, 0., weight)
    } else {
        t.record_jet2_terms(&[v], 0., &[term(weight, 0), term(tail, -1200)])
    };
    sweep(t, out, sum);
}

#[test]
fn a_plain_and_a_scaled_path_cancel_to_a_representable_residual() {
    for second in [false, true] {
        for order in ["wp", "pw", "wwpp", "ppww", "wpwp", "pwpw"] {
            let mut t = ArenaTape::new();
            if second {
                t.enable_hessian();
            }
            let [x, _, v] = prefix(&mut t, -1200);
            let mut sum = vec![0.; t.mark()];
            for kind in order.chars() {
                let (a, b) = if kind == 'w' { (1., 1.) } else { (-1., 0.) };
                add_path(&mut t, v, &mut sum, a, b);
            }
            assert_eq!(sum[v.idx as usize], 0.);
            t.propagate_mark_to_start(&mut sum);
            assert_eq!(sum[x.idx as usize], order.len() as f64 / 2., "{order}");
            t.clear();
        }
    }
}

#[test]
fn concurrently_growing_clones_retain_separate_sums() {
    for second in [false, true] {
        let mut t = ArenaTape::with_capacity(8);
        if second {
            t.enable_hessian();
        }
        let [x, _, v] = prefix(&mut t, -1200);
        let mut sum = vec![0.; t.mark()];
        add_path(&mut t, v, &mut sum, -1., 0.);
        let other = t.clone();
        let other_sum = sum.clone();
        let worker = std::thread::spawn(move || {
            let mut t = other;
            let mut sum = other_sum;
            for _ in 0..64 {
                t.input(0.);
            }
            add_path(&mut t, v, &mut sum, 1., 7.);
            t.propagate_range(&mut sum, t.mark(), 0);
            t.clear();
            sum[x.idx as usize]
        });
        add_path(&mut t, v, &mut sum, 1., 3.);
        t.propagate_mark_to_start(&mut sum);
        assert_eq!(sum[x.idx as usize], 3.);
        assert_eq!(worker.join().unwrap(), 7.);
        t.clear();
    }
}

#[test]
fn a_replaced_mark_discards_an_obsolete_sum() {
    for second in [false, true] {
        for old_tail in [0., 3.] {
            let mut t = ArenaTape::with_capacity(8);
            if second {
                t.enable_hessian();
            }
            let [x, _, v] = prefix(&mut t, -1200);
            let mark = t.mark();
            let mut sum = vec![0.; mark];
            add_path(&mut t, v, &mut sum, -1., old_tail);
            let mut retained = t.clone();
            let mut retained_sum = sum.clone();
            t.truncate_to(mark, 0);
            t.truncate_to(mark, mark);
            sum.fill(0.);
            add_path(&mut t, v, &mut sum, 1., 7.);
            add_path(&mut t, v, &mut sum, -1., 0.);
            t.propagate_mark_to_start(&mut sum);
            assert_eq!(sum[x.idx as usize], 7.);
            add_path(&mut retained, v, &mut retained_sum, 1., 13.);
            retained.propagate_mark_to_start(&mut retained_sum);
            assert_eq!(retained_sum[x.idx as usize], 13. + old_tail);
            retained.clear();
            t.clear();
        }
    }
}

#[test]
fn changing_the_mark_preserves_an_independent_range_endpoint() {
    let mut t = ArenaTape::with_capacity(8);
    let [x, _, v] = prefix(&mut t, -1200);
    let w = t.record_unary(v, 0., 1.);
    let split = t.len();
    let out = t.record_jet2_terms(&[w], 0., &[term(1., -1200)]);
    let mut adjoints = vec![0.; t.len()];
    adjoints[out.idx as usize] = 1.;
    t.propagate_range(&mut adjoints, t.len(), split);
    assert_eq!(adjoints[w.idx as usize], 0.);
    t.truncate_to(split, 0);
    t.propagate_range(&mut adjoints, split, 0);
    assert_eq!(adjoints[x.idx as usize], 1.);
    t.clear();
}

#[test]
fn a_moved_prefix_with_one_live_owner_survives_direct_reserve() {
    for second in [false, true] {
        let mut t = ArenaTape::with_capacity(8);
        if second {
            t.enable_hessian();
        }
        let [x, _, v] = prefix(&mut t, -1200);
        let mut sum = vec![0.; t.mark()];
        add_path(&mut t, v, &mut sum, -1., 0.);
        let mut moved = t.clone();
        t.clear();
        let worker = std::thread::spawn(move || {
            moved.ops.reserve(1000);
            add_path(&mut moved, v, &mut sum, 1., 7.);
            moved.propagate_mark_to_start(&mut sum);
            moved.clear();
            sum[x.idx as usize]
        });
        assert_eq!(worker.join().unwrap(), 7.);
    }
}

#[test]
fn rejected_nested_and_panicking_trials_restore_both_prefix_representations() {
    for second in [false, true] {
        for plain_first in [true, false] {
            let guard = if second {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let [x, _, v] = TapeScope::with_active(|t| prefix(t, -1200));
            let mark = TapeScope::with_active(|t| t.mark());
            let mut sum = vec![0.; mark];
            let first = if plain_first { (-1., 0.) } else { (1., 3.) };
            TapeScope::with_active(|t| add_path(t, v, &mut sum, first.0, first.1));
            let trial = || {
                TapeScope::with_active(|t| {
                    t.ops.reserve(2048);
                    add_path(t, v, &mut vec![0.; mark], 5., 7.);
                    t.set_mark();
                });
                let nested = TapeScope::guard();
                let y = TapeScope::with_active(|t| t.input(2.));
                assert_eq!(TapeScope::gradient_from(y * y).gradient(y), 4.);
                drop(nested);
            };
            TapeScope::probe(|| {
                let failed = TapeScope::rollback_on_err(|| {
                    trial();
                    Err::<(), _>(7)
                });
                assert_eq!(failed, Err(7));
                trial();
            });
            assert!(
                std::panic::catch_unwind(|| TapeScope::probe(|| {
                    trial();
                    panic!("trial")
                }))
                .is_err()
            );
            assert_eq!(
                TapeScope::with_active(|t| (t.len(), t.mark())),
                (mark, mark)
            );
            let second_path = if plain_first { (1., 3.) } else { (-1., 0.) };
            TapeScope::rollback_on_err(|| {
                TapeScope::with_active(|t| add_path(t, v, &mut sum, second_path.0, second_path.1));
                Ok::<_, ()>(())
            })
            .unwrap();
            let mut t = guard.stop().unwrap();
            t.propagate_mark_to_start(&mut sum);
            assert_eq!(sum[x.idx as usize], 3.);
            t.clear();
        }
    }
}

#[test]
fn caller_overrides_and_new_marks_invalidate_a_mixed_sum() {
    for reset in [false, true] {
        let mut t = ArenaTape::new();
        let [x, y, v] = prefix(&mut t, -1200);
        let mut sum = vec![0.; t.mark()];
        add_path(&mut t, v, &mut sum, -1., 0.);
        add_path(&mut t, v, &mut sum, 1., 3.);
        if reset {
            t.set_mark();
        } else {
            sum[y.idx as usize] = 5.;
        }
        t.propagate_mark_to_start(&mut sum);
        assert_eq!(sum[x.idx as usize], 0.);
        assert_eq!(sum[y.idx as usize], if reset { 0. } else { 5. });
        t.clear();
    }
}

#[test]
fn sparse_tagged_curvature_matches_dense_dual_and_ordinary_tapes() {
    let xd = Dual2::<2>::variable(2., 0);
    let yd = Dual2::<2>::variable(-0.25, 1);
    let product = xd * yd + 0.5;
    let dx = xd - 2.;
    let expected = product * product + dx * dx + yd * yd;
    for tagged in [false, true] {
        let mut t = ArenaTape::new();
        t.enable_hessian();
        let x = t.input(2.);
        let y = t.input(-0.25);
        let mut dead = x;
        for _ in 0..512 {
            dead = t.record_unary_with_hessian(dead, 1., 1.001, 0.2);
        }
        let u = t.mul(x, y);
        // Both gradient edges vanish at this point, both carry curvature.
        let a = if tagged {
            t.record_jet2_terms(
                &[u],
                0.,
                &[Jet2Term {
                    grad: [ScaledJetCoeff::ZERO],
                    hess: [[ScaledJetCoeff::from_f64(2.)]],
                }],
            )
        } else {
            t.record_unary_with_hessian(u, 0., 0., 2.)
        };
        let b = t.record_unary_with_hessian(x, 0., 0., 2.);
        let c = t.mul(y, y);
        let ab = t.add(a, b);
        let out = t.add(ab, c);
        let suffix = t.mul(out, x);
        let vars = [x, t.constant(7.), dead, y, x, suffix];
        let coordinates = [Some(0), None, None, Some(1), Some(0), None];
        let (f, g, h) = t.value_grad_and_hessian(&out, &vars);
        assert_eq!(f, expected.val);
        for (i, &row) in coordinates.iter().enumerate() {
            assert_eq!(g[i], row.map_or(0., |k| expected.d1[k]));
            for (j, &col) in coordinates.iter().enumerate() {
                assert_eq!(h[i][j], row.zip(col).map_or(0., |(r, c)| expected.d2[r][c]));
            }
        }
        t.clear();
    }
}

#[test]
fn finite_plain_suffixes_can_have_an_overflowing_prefix_sum() {
    for hessian in [false, true] {
        for sign in [-1., 1.] {
            let mut t = ArenaTape::with_capacity(16);
            if hessian {
                t.enable_hessian();
            }
            let x = t.input(0.);
            let y = t.record_unary(x, 0., 0.25);
            t.set_mark();
            let mut sum = vec![0.; t.mark()];
            for w in [1e308, 1e308, -1e308] {
                add_path(&mut t, y, &mut sum, sign * w, 0.);
            }
            assert_eq!(sum[y.idx as usize], sign * f64::INFINITY);
            t.propagate_mark_to_start(&mut sum);
            assert_eq!(sum[x.idx as usize], sign * 2.5e307);
            t.clear();
        }
    }
}

#[test]
fn negative_underflow_survives_accumulation_into_positive_zero() {
    for count in [1, 2, 7] {
        let mut t = ArenaTape::with_capacity(8);
        let [x, _, v] = prefix(&mut t, -1200);
        let mut sum = vec![0.; t.mark()];
        for _ in 0..count {
            let out = t.record_jet2_terms(&[v], 0., &[term(-1., -1200)]);
            sweep(&mut t, out, &mut sum);
        }
        assert_eq!(sum[v.idx as usize].to_bits(), 0);
        t.propagate_mark_to_start(&mut sum);
        assert_eq!(sum[x.idx as usize], -(count as f64));
        t.clear();
    }
}

#[test]
fn savine_replay_has_finite_greeks_in_large_and_tiny_spot_units() {
    use ql_ad::{SavineRevolveCheckpointSpec, execute_savine_revolve_checkpointed_adjoint};
    let variable = Dual2::<3>::variable;
    let constant = Dual2::<3>::from_value;
    for spot in [1e-310, 1e-300, 1e308] {
        for (rate, vol) in [(0., 0.), (0.01, 0.12)] {
            for num_checkpoints in [1, 3, 8] {
                let p = execute_savine_revolve_checkpointed_adjoint(&SavineRevolveCheckpointSpec {
                    num_time_steps: 8,
                    num_checkpoints,
                    initial_spot: variable(spot, 0),
                    drift_rate: variable(rate, 1),
                    volatility: variable(vol, 2),
                    mean_reversion_kappa: constant(4.),
                    dt: constant(0.125),
                    strike: constant(0.5 * spot),
                });
                let price = p.terminal_option_payoff_value;
                if vol == 0. {
                    // With no stochastic or rate move the state is exactly S0.
                    // The tiny spot sits inside the fixed smoothing width.
                    let spread = 0.5 * spot;
                    let delta = 0.5 * (1. + spread / spread.hypot(1e-4));
                    assert_eq!(price.d1[0], delta);
                    assert_eq!(p.checkpointed_delta.val, delta);
                }
                assert_eq!(p.max_adjoint_discrepancy.val, 0.);
                for (i, d) in [
                    p.checkpointed_delta,
                    p.checkpointed_rho,
                    p.checkpointed_vega,
                ]
                .iter()
                .enumerate()
                {
                    let err = (d.val - price.d1[i]).abs();
                    assert!(err <= 1e-11 * d.val.abs() + f64::from_bits(64));
                    for j in 0..3 {
                        let scale = if i == 0 || j == 0 { 1. } else { spot.max(1.) };
                        assert!((d.d1[j] - price.d2[i][j]).abs() < 2e-10 * scale);
                    }
                }
            }
        }
    }
}

#[test]
fn closing_nested_recordings_restores_the_first_order_lift_budget() {
    use ql_ad::{Jet1, Real, try_ift_lift_1d_fallible};

    for second in [false, true] {
        let _outer = if second {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        let x = TapeScope::with_active(|t| t.input(4.));
        let order = 1 + usize::from(second);
        TapeScope::set_mark();
        for close in 0..5 {
            let inner = TapeScope::guard_with_hessian();
            match close {
                0 => drop(inner),
                1 => inner.stop().unwrap().clear(),
                2 => TapeScope::with_active(|_| drop(inner)),
                3 => {
                    let _tail = TapeScope::guard();
                    drop(inner);
                }
                _ => assert!(
                    std::panic::catch_unwind(|| {
                        let _inner = inner;
                        panic!("trial");
                    })
                    .is_err()
                ),
            }
            // Check before with_active has a chance to synchronize the tape.
            assert_eq!(Jet1::<TapeVar>::derivative_order(), order + 1);
            let mut passes = 0;
            let y = try_ift_lift_1d_fallible(
                2.,
                4.,
                |y| {
                    passes += 1;
                    if passes > order {
                        return Err("unrequested derivative order");
                    }
                    Ok(y * y - x)
                },
                |_| "lift failed",
            )
            .unwrap();
            assert_eq!(passes, order);
            assert_eq!(TapeScope::gradient_from(y).gradient(x), 0.25);
            if second {
                let (_, _, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&y, &[x]));
                assert_eq!(h[0][0], -1. / 32.);
            }
            TapeScope::rewind_to_mark();
        }
    }
}

#[test]
fn trial_only_hessian_recording_does_not_change_the_callers_mode() {
    use ql_ad::Real;

    let _scope = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(2.));
    TapeScope::set_mark();
    let mut sibling = TapeScope::with_active(|t| t.clone());
    sibling.enable_hessian();
    let sibling_out = sibling.mul(x, x);
    let promoted = || {
        TapeScope::with_active(ArenaTape::enable_hessian);
        assert!(TapeVar::needs_second_order());
        let y = x * x;
        let (_, _, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&y, &[x]));
        assert_eq!(h[0][0], 2.);
    };
    for _ in 0..3 {
        TapeScope::probe(|| {
            promoted();
            TapeScope::probe(promoted);
            assert!(TapeVar::needs_second_order());
        });
        assert!(!TapeVar::needs_second_order());
        assert_eq!(
            TapeScope::rollback_on_err(|| {
                promoted();
                Err::<(), _>("rejected")
            }),
            Err("rejected")
        );
        assert!(!TapeVar::needs_second_order());
        assert!(
            std::panic::catch_unwind(|| TapeScope::probe(|| {
                promoted();
                panic!("trial");
            }))
            .is_err()
        );
        assert!(!TapeVar::needs_second_order());
        assert_eq!(
            TapeScope::with_active(|t| (t.len(), t.mark(), t.hessian_enabled())),
            (1, 1, false)
        );
    }
    assert_eq!(
        sibling.value_grad_and_hessian(&sibling_out, &[x]).2[0][0],
        2.
    );
    sibling.clear();
    TapeScope::rollback_on_err(|| {
        promoted();
        Ok::<(), ()>(())
    })
    .unwrap();
    assert!(TapeVar::needs_second_order());
}

#[test]
fn savine_replay_retains_discounted_strike_risk_and_the_smoothing_tail() {
    use ql_ad::{SavineRevolveCheckpointSpec, execute_savine_revolve_checkpointed_adjoint as run};
    let spec = SavineRevolveCheckpointSpec {
        num_time_steps: 3,
        num_checkpoints: 1,
        initial_spot: 1e16,
        drift_rate: 0.,
        volatility: 0.,
        mean_reversion_kappa: 0.,
        dt: 1. / 3.,
        strike: 1.,
    };
    for n in [2, 3, 7, 30] {
        let v = run(&SavineRevolveCheckpointSpec {
            num_time_steps: n,
            dt: 1. / n as f64,
            ..spec
        });
        assert_eq!(v.checkpointed_rho, 1.);
        assert_eq!(v.max_adjoint_discrepancy, 0.);
    }
    // With κ Δt = 1, two steps give dS₂/dr = S₀/2. At K=S₀/2
    // only the smoothing correction survives discounting.
    let p = run(&SavineRevolveCheckpointSpec {
        num_time_steps: 2,
        dt: 0.5,
        mean_reversion_kappa: 2.,
        initial_spot: 1e12,
        strike: 5e11,
        ..spec
    });
    assert!((p.checkpointed_rho / -1e-20 - 1.).abs() < 1e-13);
    // Homogeneity still holds when local spot sensitivities alternate and grow.
    let p = run(&SavineRevolveCheckpointSpec {
        num_time_steps: 70,
        num_checkpoints: 4,
        dt: 1.,
        mean_reversion_kappa: 3.,
        initial_spot: 100.,
        ..spec
    });
    let slope = 0.5 * (1. + 99. / 99_f64.hypot(1e-4));
    assert!((p.checkpointed_delta - slope).abs() < 1e-14);
    assert_eq!(p.checkpointed_delta, p.full_tape_reference_delta);
    let p = run(&SavineRevolveCheckpointSpec {
        initial_spot: 1e308,
        strike: 1e308,
        drift_rate: 1.,
        ..spec
    });
    let df = (-1_f64).exp();
    assert!((p.terminal_option_payoff_value / 1e308 - (1. - df)).abs() < 1e-14);
    assert!((p.checkpointed_rho / 1e308 - df).abs() < 1e-14);
}

#[test]
fn savine_payout_and_replayed_risk_agree_on_tape_and_forward() {
    use ql_ad::{
        Real, SavineRevolveCheckpointSpec, execute_savine_revolve_checkpointed_adjoint as run,
    };
    let eval = |spot, rate| {
        run(&SavineRevolveCheckpointSpec {
            num_time_steps: 7,
            num_checkpoints: 2,
            initial_spot: spot,
            drift_rate: rate,
            volatility: Dual2::<2>::from_value(0.2),
            mean_reversion_kappa: Dual2::from_value(0.),
            dt: Dual2::from_value(1. / 7.),
            strike: Dual2::from_value(1.),
        })
    };
    let out = eval(Dual2::variable(1e16, 0), Dual2::variable(0., 1));
    let price = out.terminal_option_payoff_value;
    assert!((price.d1[1] - 1.).abs() < 1e-12);
    assert!((price.d2[1][1] + 1.).abs() < 1e-12);
    assert!((price.d1[1] - out.checkpointed_rho.val).abs() < 1e-12);
    assert!((price.d2[1][1] - out.checkpointed_rho.d1[1]).abs() < 1e-12);

    let _g = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1e-8));
    let c = TapeVar::from_f64;
    let out = run(&SavineRevolveCheckpointSpec {
        num_time_steps: 2,
        num_checkpoints: 1,
        initial_spot: x,
        drift_rate: c(0.),
        volatility: c(0.),
        mean_reversion_kappa: c(0.74),
        dt: c(0.5),
        strike: c(1e-7),
    });
    let (_, g, h) =
        TapeScope::with_active(|t| t.value_grad_and_hessian(&out.checkpointed_delta, &[x]));
    let gap = x.val - 1e-7;
    let radius = gap.hypot(1e-4);
    let gamma = 0.5e-8 / radius.powi(3);
    assert!((g[0] / gamma - 1.).abs() < 1e-12);
    assert!((h[0][0] / (-3. * gap * gamma / radius.powi(2)) - 1.).abs() < 1e-12);
}

#[test]
fn cloning_a_range_checkpoint_preserves_its_actual_split() {
    for hessian in [false, true] {
        let mut tape = ArenaTape::new();
        if hessian {
            tape.enable_hessian();
        }
        let [x, _, v] = prefix(&mut tape, -1200);
        let pivot = tape.record_unary(v, 0., 1.);
        let split = tape.len();
        let out = tape.record_jet2_terms(&[pivot], 0., &[term(1., -1200)]);
        let mut adjoints = vec![0.; tape.len()];
        adjoints[out.idx as usize] = 1.;
        tape.propagate_range(&mut adjoints, tape.len(), split);
        let mut branch = tape.clone();
        let mut copied = adjoints.clone();
        for _ in 0..128 {
            branch.input(0.);
        }
        tape.propagate_range(&mut adjoints, split, 0);
        tape.clear();
        branch.propagate_range(&mut copied, split, 0);
        branch.clear();
        assert_eq!(adjoints[x.idx as usize], 1.);
        assert_eq!(copied, adjoints);
    }
}

#[test]
fn an_unallocated_clone_can_choose_its_own_derivative_order() {
    for reserve in [false, true] {
        let mut second = ArenaTape::new();
        let mut first = second.clone();
        second.enable_hessian();
        let x = second.input(2.);
        if reserve {
            first.ops.reserve(100);
        }
        first.input(2.);
        assert!(!first.hessian_enabled());
        first.clear();
        let square = second.mul(x, x);
        assert_eq!(second.value_grad_and_hessian(&square, &[x]).2, [vec![2.]]);
        second.clear();
    }
}

#[test]
fn an_unallocated_clone_cannot_consume_a_siblings_seed() {
    for hessian in [false, true] {
        let mut first = ArenaTape::new();
        let mut other = first.clone();
        if hessian {
            other.enable_hessian();
        }
        let [x, _, v] = prefix(&mut first, -1200);
        prefix(&mut other, -1200);
        let mut adjoints = vec![0.; first.mark()];
        add_path(&mut first, v, &mut adjoints, 0., 1.);
        let mut unrelated = adjoints.clone();
        other.propagate_mark_to_start(&mut unrelated);
        first.propagate_mark_to_start(&mut adjoints);
        other.clear();
        first.clear();
        assert_eq!(
            (adjoints[x.idx as usize], unrelated[x.idx as usize]),
            (1., 0.)
        );
    }
}

#[test]
fn in_place_checkpoint_accumulation_requires_the_entire_rounded_prefix() {
    // Match the scalar path engines that retain a running prefix and resize
    // the same adjoint buffer for the next path. Only the y seed rounds normally.
    for hessian in [false, true] {
        for replace_y in [false, true] {
            let mut tape = ArenaTape::new();
            if hessian {
                tape.enable_hessian();
            }
            let [x, y, v] = prefix(&mut tape, -1200);
            let mut adjoints = vec![0.; tape.mark()];
            for i in 1..=7 {
                if replace_y && i == 3 {
                    adjoints[y.idx as usize] = 10.;
                }
                let u = tape.record_jet2_terms(&[v], 0., &[term(i as f64, -1200)]);
                let out = tape.add(u, y);
                adjoints.resize(tape.len(), 0.);
                adjoints[out.idx as usize] = 1.;
                tape.propagate_to_mark(&mut adjoints);
                adjoints.truncate(tape.mark());
                tape.rewind_to_mark();
            }
            tape.propagate_mark_to_start(&mut adjoints);
            tape.clear();
            let expected = if replace_y { (25., 15.) } else { (28., 7.) };
            assert_eq!(
                (adjoints[x.idx as usize], adjoints[y.idx as usize]),
                expected
            );
        }
    }
}

#[test]
fn a_probe_rewinding_its_only_jet_keeps_the_empty_siblings_mode_separate() {
    let guard = TapeScope::guard();
    let mut sibling = TapeScope::with_active(|t| t.clone());
    let x = TapeScope::with_active(|t| t.input(1.));
    TapeScope::probe(|| {
        TapeScope::with_active(|t| {
            t.record_jet2_terms(&[x], 1., &[term(1., -1200)]);
        });
    });
    sibling.enable_hessian();
    sibling.input(1.);
    assert!(!TapeScope::with_active(|t| t.hessian_enabled()));
    sibling.clear();
    drop(guard);
}

#[test]
fn a_running_negative_zero_seed_preserves_each_rewound_path() {
    let mut tape = ArenaTape::new();
    let [x, _, v] = prefix(&mut tape, -1200);
    let mut adjoints = vec![0.; tape.mark()];
    for weight in [1., -2., -3.] {
        let out = tape.record_jet2_terms(&[v], 0., &[term(weight, -1200)]);
        adjoints.resize(tape.len(), 0.);
        adjoints[out.idx as usize] = 1.;
        tape.propagate_to_mark(&mut adjoints);
        adjoints.truncate(tape.mark());
        tape.rewind_to_mark();
    }
    assert_eq!(adjoints[v.idx as usize].to_bits(), (-0_f64).to_bits());
    tape.propagate_mark_to_start(&mut adjoints);
    tape.clear();
    assert_eq!(adjoints[x.idx as usize], -4.);
}

#[test]
fn reserving_the_first_active_buffer_does_not_promote_a_shadowed_tape() {
    let guard = TapeScope::guard();
    let mut sibling = TapeScope::with_active(|t| t.clone());
    sibling.enable_hessian();
    TapeScope::with_active(|t| t.ops.reserve(100));
    assert!(!TapeScope::with_active(|t| t.hessian_enabled()));
    sibling.clear();
    drop(guard);
}
