use super::arena_core::{
    ACTIVE_FAST, DIRECTORY_LOCKS, allocate_tape_id, fresh_tape_id, optional_state_published,
};
use super::checkpoint::{
    CHECKPOINT_SLOTS, CP_QUARANTINE_CAP, CheckpointTable, CheckpointValue, LIMB_BLOCK_CAP,
    LimbSlab, MAX_LIMB_BLOCKS, TwoTierSlab, checkpoints,
};
use super::jet_hessian::{MAX_BRANCH_SLOTS, QUARANTINE_CAP, StaticMetadata, metadata};
use super::*;
use crate::Dual2;
use crate::scalar::{Jet2Term, RationalJet2Term, RationalJetCoeff, Real, ScaledJetCoeff, WideVal};
use std::ops::{Add, Div, Mul, Sub};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

fn rational_coeff(num: f64, exp2: i64, denom: u64) -> RationalJetCoeff {
    RationalJetCoeff::new(ScaledJetCoeff::from_f64(num).scale_exp2(exp2), denom)
}

#[test]
fn rational_recording_keeps_constant_zero_ops_and_active_single_op() {
    let even = |num, denom| RationalJetCoeff {
        num: ScaledJetCoeff::from_f64(num),
        denom,
    };
    let poison = even(0.0, 0);
    let term = RationalJet2Term {
        grad: [even(3.0, 6), even(3.0, 4), even(-1.0, 4), poison],
        hess: [[poison; 4]; 4],
    };
    let constants = [TapeVar::zero(); 4];
    let lifted = TapeVar::lift_jet2_rational(&constants, -0.0, &term);
    assert_eq!(
        (lifted.idx, lifted.tape_id, lifted.val.to_bits()),
        (CONST_IDX, 0, (-0.0f64).to_bits())
    );
    let mut tape = ArenaTape::new();
    let result = tape.record_jet2_rational_terms(&constants, 7.0, &[term]);
    assert_eq!((tape.len(), result.idx, result.tape_id), (0, CONST_IDX, 0));
    let x = tape.input(0.0);
    let y = tape.input(0.0);
    let before = tape.len();
    let out = tape.record_jet2_rational_terms(&[y, x, y, TapeVar::zero()], 0.0, &[term]);
    assert_eq!(tape.len(), before + 1);
    let nodes = metadata().jet_nodes(tape.tape_id, &tape.ops, true).unwrap();
    let node = &nodes.nodes[&tape.ops[out.idx as usize].jet_uid().unwrap()];
    assert_eq!(node.inputs, [y.idx, x.idx]);
    assert_eq!(
        node.grad
            .iter()
            .map(|c| c.value.to_f64())
            .collect::<Vec<_>>(),
        [0.25, 0.75]
    );
    assert!(node.hess.is_empty());
    assert_eq!((node.rows_head, node.rows_len), (0, 0));
    tape.clear();

    let guard = TapeScope::guard_with_hessian();
    let inputs = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0)]);
    let term = RationalJet2Term {
        grad: [even(0.0, 0), even(3.0, 6)],
        hess: [[even(0.0, 1), even(3.0, 6)], [even(3.0, 4), even(0.0, 1)]],
    };
    let out = TapeVar::lift_jet2_rational(&inputs, 3.0, &term);
    let mut tape = guard.stop().unwrap();
    assert_eq!(tape.len(), 3);
    let (_, gradient, _) = tape.value_grad_and_hessian(&out, &inputs);
    assert!(gradient[0].is_nan());
    assert_eq!(gradient[1], 0.5);
    // Use a finite gradient when checking curvature: NaN * zero is masked,
    // but other propagated active NaNs are deliberately retained.
    tape.clear();
    let mut tape = ArenaTape::new();
    tape.enable_hessian();
    let inputs = [tape.input(0.0), tape.input(0.0)];
    let mut finite = term;
    finite.grad[0] = RationalJetCoeff::ZERO;
    let out = tape.record_jet2_rational_terms(&inputs, 3.0, &[finite]);
    assert_eq!(
        tape.value_grad_and_hessian(&out, &inputs).2,
        [vec![0.0, 0.625], vec![0.625, 0.0]]
    );
    tape.clear();
}

#[test]
fn rational_subnormal_hessians_round_once_after_seed_and_adjoint_contraction() {
    for (num, bits) in [(1.0, 0), (3.0, 2), (5.0, 2), (15.0, 8)] {
        for sign in [-1.0, 1.0] {
            let mut tape = ArenaTape::new();
            tape.enable_hessian();
            let x = tape.input(0.0);
            let c = rational_coeff(sign * 3.0 * num, -1075, 3);
            let out = tape.record_jet2_rational_terms(
                &[x],
                0.0,
                &[RationalJet2Term {
                    grad: [c],
                    hess: [[c]],
                }],
            );
            let (_, grad, hess) = tape.value_grad_and_hessian(&out, &[x]);
            let expected = bits | if sign < 0.0 { 1 << 63 } else { 0 };
            assert_eq!(grad[0].to_bits(), expected);
            assert_eq!(hess[0][0].to_bits(), expected);
            tape.clear();
        }
    }
    let s = libm::scalbn(3.0, -538);
    for factor in [1.0, 1.5] {
        let mut tape = ArenaTape::new();
        tape.enable_hessian();
        let x = tape.input(0.0);
        let seeded = tape.record_unary(x, 0.0, s);
        let jet = tape.record_jet2_rational_terms(
            &[seeded],
            0.0,
            &[RationalJet2Term {
                grad: [RationalJetCoeff::ZERO],
                hess: [[rational_coeff(2.0, 0, 3)]],
            }],
        );
        let out = tape.record_unary(jet, 0.0, factor);
        assert_eq!(tape.value_grad_and_hessian(&out, &[x]).2[0][0].to_bits(), 2);
        tape.clear();
    }
}

#[test]
fn rational_big_checkpoint_survives_split_propagation_clone_and_clear() {
    for hessian in [false, true] {
        let mut tape = ArenaTape::new();
        if hessian {
            tape.enable_hessian();
        }
        let x = tape.input(0.0);
        let y = tape.record_unary(x, 0.0, libm::scalbn(1.0, 64));
        tape.set_mark();
        let mut terms = [RationalJet2Term::<2>::zero(); 4];
        for (term, denom) in terms.iter_mut().zip([u64::MAX, u64::MAX - 2, u64::MAX - 4]) {
            term.grad[0] = rational_coeff(1.0, 0, denom);
        }
        terms[3].grad[1] = rational_coeff(-3.0, 0, 1);
        let out = tape.record_jet2_rational_terms(&[y, x], 0.0, &terms);
        let expected = libm::scalbn(9.0, -64);
        assert_eq!(tape.gradient_from(out).gradient(x), expected);
        let mut adjoints = vec![0.0; tape.len()];
        adjoints[out.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut adjoints);
        assert_eq!(adjoints[y.idx as usize], libm::scalbn(3.0, -64));
        let mut copy = tape.clone();
        {
            let table = checkpoints();
            let values = table
                .id_chain(tape.tape_id)
                .map(|id| {
                    let slot = table.slots.get(id);
                    table.prefixes.get(slot.prefix_head)[y.idx as usize].last_wide
                })
                .collect::<Vec<_>>();
            assert_eq!(values.len(), 2);
            assert!(values.iter().all(|value| value.denom_len == 3));
            assert_ne!(values[0].head, values[1].head);
            let first = values[0].to_wide(&table.limbs);
            let second = values[1].to_wide(&table.limbs);
            assert_eq!(first.raw_parts(), second.raw_parts());
            assert_eq!(first.denom_parts(), second.denom_parts());
        }
        tape.clear();
        assert_eq!(copy.gradient_from(out).gradient(x), expected);
        copy.propagate_mark_to_start(&mut adjoints);
        assert_eq!(adjoints[x.idx as usize], expected);
        if hessian {
            assert_eq!(
                copy.value_grad_and_hessian(&out, &[x]),
                (0.0, vec![expected], vec![vec![0.0]])
            );
        }
        copy.clear();
        assert_eq!(checkpoints().id_chain(copy.tape_id).count(), 0);
        assert_eq!(metadata().id_chain(copy.tape_id).count(), 0);
    }
}

#[test]
fn rational_slab_snapshots_pack_copy_and_reclaim_big_denominators() {
    static STORAGE: Mutex<LimbSlab> = Mutex::new(LimbSlab::new());
    let mut storage = STORAGE.lock().unwrap();
    let ballast = (0..MAX_LIMB_BLOCKS)
        .map(|_| storage.allocate([(0.0, 0); LIMB_BLOCK_CAP]))
        .collect::<Vec<_>>();
    let mut base = WideVal::default();
    for d in [u64::MAX, u64::MAX - 2, u64::MAX - 4] {
        base.add_rational_coeff(rational_coeff(1.0, 0, d));
    }
    for separated in [1, 3, 6] {
        let mut wide = base.clone();
        for i in 1..separated {
            wide.add_assign(&base.mul_coeff(ScaledJetCoeff::from_f64(1.0).scale_exp2(-1000 * i)));
        }
        let value = CheckpointValue::from_wide(&wide, &mut storage);
        assert!(value.head as usize > MAX_LIMB_BLOCKS);
        assert_eq!(value.denom_len, 3);
        let copy = value.copy(&mut storage);
        assert_ne!(value.head, copy.head);
        storage.free_chain(value.head);
        let restored = copy.to_wide(&storage);
        assert_eq!(restored.raw_parts(), wide.raw_parts());
        assert_eq!(restored.denom_parts(), wide.denom_parts());
        storage.free_chain(copy.head);
        assert_eq!(storage.overflow_capacity(), 0);
    }
    for id in ballast {
        storage.free(id);
    }
    assert_eq!(storage.used_inline, 0);
}

#[test]
fn rational_symmetrization_precedes_infinite_tangents_and_adjoints() {
    for other in [-1.0, -0.5, -2.0] {
        let term = RationalJet2Term {
            grad: [RationalJetCoeff::ZERO; 2],
            hess: [
                [RationalJetCoeff::ZERO, rational_coeff(1.0, 0, 3)],
                [rational_coeff(other, 0, 3), RationalJetCoeff::ZERO],
            ],
        };
        let expected = if other == -1.0 {
            0.0
        } else {
            (1.0 + other).signum() * f64::INFINITY
        };
        let dd = Dual2::lift_jet2_rational(
            &[
                Dual2 {
                    val: 0.0,
                    d1: [f64::INFINITY, 0.0],
                    d2: [[0.0; 2]; 2],
                },
                Dual2::variable(0.0, 1),
            ],
            0.0,
            &term,
        );
        assert_eq!(dd.d2, [[0.0, expected], [expected, 0.0]]);
        for weight in [1.0, f64::INFINITY] {
            let mut tape = ArenaTape::new();
            tape.enable_hessian();
            let x = tape.input(0.0);
            let y = tape.input(0.0);
            let inf = tape.record_unary(x, 0.0, f64::INFINITY);
            let jet = tape.record_jet2_rational_terms(&[inf, y], 0.0, &[term]);
            let out = tape.record_unary(jet, 0.0, weight);
            let mut copy = tape.clone();
            tape.clear();
            assert_eq!(
                copy.value_grad_and_hessian(&out, &[x, y]).2,
                [vec![0.0, expected], vec![expected, 0.0]]
            );
            copy.clear();
        }
    }
}

#[test]
fn rational_exceptional_adjoints_preserve_term_and_row_signs() {
    for grouping in 0..3 {
        for weight in [0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut tape = ArenaTape::new();
            tape.enable_hessian();
            let x = tape.input(0.0);
            let c = rational_coeff(1.0, 0, 3);
            let mut terms = [RationalJet2Term::<2>::zero(); 2];
            terms[0].hess[0][0] = c;
            if grouping == 2 {
                terms[0].hess[1][1] = -c;
            } else {
                terms[0].hess[1][1] = c;
                let off = usize::from(grouping == 1);
                terms[off].hess[0][1] = -c;
                terms[off].hess[1][0] = -c;
            }
            let jet = tape.record_jet2_rational_terms(&[x, x], 0.0, &terms);
            let out = tape.record_unary(jet, 0.0, weight);
            let mut copy = tape.clone();
            tape.clear();
            let (_, grad, hess) = copy.value_grad_and_hessian(&out, &[x]);
            assert_eq!(grad, [0.0]);
            if grouping != 0 && !weight.is_finite() {
                assert!(hess[0][0].is_nan());
            } else {
                assert_eq!(hess, [vec![0.0]]);
            }
            copy.clear();
        }
    }
}

#[test]
fn plain_prefix_clones_keep_independent_late_derivatives() {
    let next = AtomicU32::new(u32::MAX - 1);
    assert_eq!(allocate_tape_id(&next), Ok(u32::MAX - 1));
    assert!(allocate_tape_id(&next).is_err());
    assert!(allocate_tape_id(&next).is_err());
    assert_eq!(next.load(Ordering::Relaxed), u32::MAX);
    if !optional_state_published() {
        let before = DIRECTORY_LOCKS.load(Ordering::Relaxed);
        let guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(2.0));
        let out = x * x;
        TapeScope::with_active(|t| {
            t.set_mark();
            t.rewind_to_mark();
        });
        let mut plain = guard.stop().unwrap();
        assert_eq!(plain.gradient_from(out).gradient(x), 4.0);
        plain.clear();
        assert_eq!(plain.ops.capacity(), 0);
        let after = DIRECTORY_LOCKS.load(Ordering::Acquire);
        if !optional_state_published() {
            assert_eq!(after, before);
        }
    }

    let empty = ArenaTape::<f64>::new();
    let copy = empty.clone();
    assert_eq!(copy.ops.capacity(), 0);
    assert_eq!(copy.tape_id, empty.tape_id);
    assert_eq!(metadata().id_chain(empty.tape_id).count(), 0);
    let mut allocated = ArenaTape::<f64>::with_capacity(1);
    let mut copy = allocated.clone();
    assert!(copy.ops.capacity() > 0);
    assert_eq!(metadata().id_chain(allocated.tape_id).count(), 2);
    allocated.clear();
    copy.clear();

    for hessian in [false, true] {
        for clone_records in [false, true] {
            for clear_before_stop in [false, true] {
                let guard = TapeScope::guard();
                let x = TapeScope::with_active(|tape| tape.input(2.0));
                let mut prefix = TapeScope::with_active(|tape| {
                    let copy = tape.clone();
                    assert_eq!(copy.tape_id, tape.tape_id);
                    let metadata = metadata();
                    let source = metadata.find(tape.ops.as_ptr() as usize).unwrap();
                    let cloned = metadata.find(copy.ops.as_ptr() as usize).unwrap();
                    assert_ne!(source, cloned);
                    assert!(metadata.slots.get(source).active_scope);
                    assert!(!metadata.slots.get(cloned).active_scope);
                    copy
                });
                let record = |tape: &mut ArenaTape| {
                    if hessian {
                        tape.enable_hessian(); // Same ops_len as the plain sibling.
                        tape.mul(x, x)
                    } else {
                        tape.record_jet2_terms(
                            &[x],
                            4.0,
                            &[Jet2Term {
                                grad: [ScaledJetCoeff::from_f64(4.0)],
                                hess: [[ScaledJetCoeff::from_f64(2.0)]],
                            }],
                        )
                    }
                };
                let out = if clone_records {
                    record(&mut prefix)
                } else {
                    TapeScope::with_active(record)
                };
                if clear_before_stop {
                    if clone_records {
                        TapeScope::with_active(|tape| tape.clear());
                    } else {
                        prefix.clear();
                    }
                }
                let mut orig = guard.stop().unwrap();
                let (owner, plain) = if clone_records {
                    (&mut prefix, &mut orig)
                } else {
                    (&mut orig, &mut prefix)
                };
                if !clear_before_stop {
                    plain.clear();
                }
                assert_eq!(owner.gradient_from(out).gradient(x), 4.0);
                if hessian {
                    assert_eq!(
                        owner.value_grad_and_hessian(&out, &[x]),
                        (4.0, vec![4.0], vec![vec![2.0]])
                    );
                }
                owner.clear();
            }
        }
    }
}

#[test]
fn rewound_plain_clone_retains_its_owner_without_a_checkpoint() {
    let mut orig = ArenaTape::new();
    let x = orig.input(0.0);
    orig.set_mark();
    let mut prefix = orig.clone();
    let terms = [Jet2Term {
        grad: [ScaledJetCoeff::from_f64(2.0)],
        hess: [[ScaledJetCoeff::ZERO]],
    }];
    prefix.record_jet2_terms(&[x], 0.0, &terms);
    let id = metadata().find(prefix.ops.as_ptr() as usize).unwrap();
    prefix.rewind_to_mark();
    {
        let metadata = metadata();
        assert_eq!(metadata.find(prefix.ops.as_ptr() as usize), Some(id));
        assert_eq!(metadata.slots.get(id).jet_head, 0);
        assert!(metadata.slots.get(id).checkpoint_absent);
    }
    let out = orig.record_jet2_terms(&[x], 0.0, &terms);
    prefix.clear();
    assert_eq!(orig.gradient_from(out).gradient(x), 2.0);
    orig.clear();
}

#[test]
fn hidden_move_recovers_checkpoint_before_synchronizing_a_reused_prefix() {
    let mut tape = ArenaTape::with_capacity(8);
    let x = tape.input(0.0);
    let v = tape.record_unary(x, 0.0, 2.0f64.powi(-1000));
    tape.set_mark();
    let terms = [Jet2Term {
        grad: [ScaledJetCoeff::from_f64(1.0).scale_exp2(1200)],
        hess: [[ScaledJetCoeff::ZERO]],
    }];
    let mut sum = vec![0.0; tape.mark()];
    let mut old_ops = Vec::new();
    for weight in [0.5, 1.5] {
        let jet = tape.record_jet2_terms(&[v], 0.0, &terms);
        let out = tape.record_unary(jet, 0.0, weight);
        let mut adj = vec![0.0; tape.len()];
        adj[out.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut adj);
        for (sum, adj) in sum.iter_mut().zip(adj) {
            *sum += adj;
        }
        if old_ops.is_empty() {
            // Keep both allocations live, then return to the stale longer slot.
            old_ops = std::mem::take(&mut tape.ops);
            tape.ops = old_ops.clone();
            tape.rewind_to_mark();
            old_ops.truncate(tape.mark());
            std::mem::swap(&mut tape.ops, &mut old_ops);
            let metadata = metadata();
            let id = metadata.find(tape.ops.as_ptr() as usize).unwrap();
            assert!(metadata.slots.get(id).ops_len as usize > tape.len());
            assert!(tape.len() < tape.ops.capacity());
        } else {
            tape.rewind_to_mark();
        }
    }
    tape.propagate_mark_to_start(&mut sum);
    assert_eq!(sum[x.idx as usize].to_bits(), 2.0f64.powi(201).to_bits());
    let mut foreign = ArenaTape::new();
    foreign.ops = old_ops;
    foreign.clear();
    tape.clear();
}

#[test]
fn moved_plain_clones_and_unregistered_prefixes_preserve_sibling_checkpoints() {
    for action in 0..5 {
        let mut orig = ArenaTape::new();
        let x = orig.input(0.0);
        let v = orig.record_unary(x, 0.0, 2.0f64.powi(-1000));
        orig.set_mark();
        let mut prefix = if action < 3 {
            let mut prefix = orig.clone();
            let address = prefix.ops.as_ptr();
            prefix.ops.reserve(256);
            if prefix.ops.as_ptr() == address {
                prefix.ops = prefix.ops.clone();
            }
            assert_ne!(prefix.ops.as_ptr(), address);
            prefix
        } else {
            ArenaTape {
                ops: orig.ops.clone(),
                mark: orig.mark,
                active: false,
                tape_id: orig.tape_id,
            }
        };
        let jet = orig.record_jet2_terms(
            &[v],
            0.0,
            &[Jet2Term {
                grad: [ScaledJetCoeff::from_f64(1.0).scale_exp2(1200)],
                hess: [[ScaledJetCoeff::ZERO]],
            }],
        );
        let out = orig.record_unary(jet, 0.0, 1.0);
        if action == 4 {
            // Same length and last key, but a plain op overwrites the Jet2 index.
            prefix.ops.extend([orig.ops[0], orig.ops[out.idx as usize]]);
        }
        let mut adj = vec![0.0; orig.len()];
        adj[out.idx as usize] = 1.0;
        orig.propagate_to_mark(&mut adj);
        assert_eq!(adj[v.idx as usize], f64::INFINITY);
        let address = orig.ops.as_ptr() as usize;
        let owner = metadata().find(address).unwrap();
        let checkpoint = checkpoints().find(address).unwrap();
        if action >= 3 {
            let metadata = metadata();
            assert_eq!(metadata.compatible(owner, &prefix.ops), action == 3);
            assert!(!metadata.displaced_clear_match(owner, &prefix.ops));
        }
        match action {
            1 => prefix.set_mark(),
            2 => prefix.rewind_to_mark(),
            _ => prefix.clear(),
        }
        assert_eq!(metadata().find(address), Some(owner));
        assert_eq!(checkpoints().find(address), Some(checkpoint));
        orig.propagate_mark_to_start(&mut adj);
        assert_eq!(adj[x.idx as usize].to_bits(), 2.0f64.powi(200).to_bits());
        prefix.clear();
        orig.clear();
    }
}

#[test]
fn checkpoint_quarantine_tickets_distinguish_recycled_same_id_clones() {
    static TABLE: Mutex<CheckpointTable> = Mutex::new(CheckpointTable::NEW);
    let mut table = TABLE.lock().unwrap();
    let ops = [OpRecord {
        lhs: CONST_IDX,
        rhs: CONST_IDX,
        w_lhs: 0.0,
        w_rhs: 0.0,
    }];
    let burn = |table: &mut CheckpointTable| {
        let owner = fresh_tape_id();
        table.save(owner, 2, &ops, false, &[WideVal::from_f64(1.0)], &[1.0]);
        let id = table.find(2).unwrap();
        table.detach_foreign(id);
        table.release(id);
    };
    for overflow in [false, true] {
        for noise in 60..=66 {
            let owner = fresh_tape_id();
            table.save(owner, 1, &ops, false, &[WideVal::from_f64(2.0)], &[2.0]);
            let base = table.find(1).unwrap();
            let fillers = (0..if overflow { CHECKPOINT_SLOTS - 1 } else { 0 })
                .map(|i| {
                    table.save(fresh_tape_id(), i + 1000, &[], false, &[], &[]);
                    table.find(i + 1000).unwrap()
                })
                .collect::<Vec<_>>();
            table.copy_slot(base, 2);
            let first = table.find(2).unwrap();
            assert_eq!(first as usize > CHECKPOINT_SLOTS, overflow);
            table.detach_foreign(first);
            let old_generation = table.slots.get(first).detach_gen;
            table.release(first);
            for _ in 0..noise {
                burn(&mut table);
            }
            table.copy_slot(base, 2);
            let second = table.find(2).unwrap();
            assert_eq!(second, first);
            assert_eq!(table.slots.get(second).detach_gen, 0);
            table.detach_foreign(second);
            assert_ne!(table.slots.get(second).detach_gen, old_generation);
            burn(&mut table);
            assert!(table.id_chain(owner).any(|id| id == second));
            table.copy_slot(second, 3);
            let copy = table.find(3).unwrap();
            assert_eq!(table.slots.get(copy).detach_gen, 0);
            let recovered = table.take(owner, 3, &ops, true, true, &[2.0]).unwrap();
            assert_eq!(recovered[0].to_f64().to_bits(), 2.0f64.to_bits());
            table.relocate_slot(second, 2);
            assert_eq!(table.slots.get(second).detach_gen, 0);
            table.detach_foreign(second);
            for i in 1..=CP_QUARANTINE_CAP {
                burn(&mut table);
                assert_eq!(
                    table.id_chain(owner).any(|id| id == second),
                    i < CP_QUARANTINE_CAP
                );
            }
            table.release(base);
            for id in fillers {
                table.release(id);
            }
            assert_eq!(table.slots.used_inline, 0);
            assert_eq!(table.slots.overflow_capacity(), 0);
        }
    }
}

#[test]
fn metadata_quarantine_tickets_distinguish_recycled_same_id_clones() {
    static TABLE: Mutex<StaticMetadata> = Mutex::new(StaticMetadata::NEW);
    let mut table = TABLE.lock().unwrap();
    let burn = |table: &mut StaticMetadata| {
        let id = table.create(fresh_tape_id(), 2, false);
        table.detach_foreign(id);
        table.release(id);
    };
    for overflow in [false, true] {
        for noise in 510..=514 {
            let owner = fresh_tape_id();
            let base = table.create(owner, 1, false);
            table.slots.get_mut(base).hessian_enabled = true;
            table.push_hessian(base, (0, 0, 0, 0), [2.0, 3.0, 4.0]);
            let fillers = (0..if overflow { MAX_BRANCH_SLOTS - 1 } else { 0 })
                .map(|i| table.create(fresh_tape_id(), i + 1000, false))
                .collect::<Vec<_>>();
            let first = table.copy_slot(base, 2, false);
            assert_eq!(first as usize > MAX_BRANCH_SLOTS, overflow);
            table.detach_foreign(first);
            let old_generation = table.slots.get(first).detach_gen;
            table.release(first);
            for _ in 0..noise {
                burn(&mut table);
            }
            let second = table.copy_slot(base, 2, false);
            assert_eq!(second, first);
            assert_eq!(table.slots.get(second).detach_gen, 0);
            table.detach_foreign(second);
            assert_ne!(table.slots.get(second).detach_gen, old_generation);
            burn(&mut table);
            assert!(table.id_chain(owner).any(|id| id == second));
            let copy = table.copy_slot(second, 3, false);
            assert_eq!(table.slots.get(copy).detach_gen, 0);
            assert_eq!(
                table.hessian_entries(copy).next().unwrap().1,
                [2.0, 3.0, 4.0]
            );
            table.release(copy);
            table.relocate(second, 2);
            assert_eq!(table.slots.get(second).detach_gen, 0);
            table.detach_foreign(second);
            for i in 1..=QUARANTINE_CAP {
                burn(&mut table);
                assert_eq!(
                    table.id_chain(owner).any(|id| id == second),
                    i < QUARANTINE_CAP
                );
            }
            table.release(base);
            for id in fillers {
                table.release(id);
            }
            assert_eq!(table.slots.used_inline, 0);
            assert_eq!(table.slots.overflow_capacity(), 0);
        }
    }
}

#[test]
fn active_fast_flushes_growth_queries_callbacks_and_nested_scopes() {
    let assert_flushed = || {
        ACTIVE_FAST.with(|fast| {
            assert_eq!(fast.borrow().staged_hess.capacity(), 0);
        })
    };
    let guard = TapeScope::guard_with_hessian_capacity(4);
    let x = TapeScope::with_active(|tape| tape.input(2.0));
    let y = x * x;
    ACTIVE_FAST.with(|fast| assert_eq!(fast.borrow().staged_hess.len(), 1));
    assert_eq!(TapeScope::gradient_from(y).gradient(x), 4.0);
    assert_flushed();
    let out = TapeScope::with_active(|tape| {
        for _ in 0..129 {
            tape.record_unary(x, x.val, 1.0);
        }
        let out = tape.mul(x, x);
        let mut copy = tape.clone();
        assert_eq!(
            copy.value_grad_and_hessian(&out, &[x]),
            (4.0, vec![4.0], vec![vec![2.0]])
        );
        copy.clear();
        tape.mul(x, x)
    });
    assert_flushed();
    let _pending = x * x;
    {
        let _nested = TapeScope::guard_with_hessian();
        assert_flushed();
        let z = TapeScope::with_active(|tape| tape.input(3.0));
        let _discarded = z * z;
    }
    assert_flushed();
    assert!(
        std::panic::catch_unwind(|| {
            TapeScope::with_active(|tape| {
                tape.mul(x, x);
                panic!("exercise callback unwinding");
            });
        })
        .is_err()
    );
    assert_flushed();
    let _pending = x * x;
    let mut tape = guard.stop().unwrap();
    assert_flushed();
    ACTIVE_FAST.with(|fast| assert_eq!(fast.borrow().tape_ptr, 0));
    {
        let metadata = metadata();
        let id = metadata.find(tape.ops.as_ptr() as usize).unwrap();
        assert!(!metadata.slots.get(id).active_scope);
        assert_eq!(metadata.slots.get(id).hess_len, tape.len());
    }
    assert_eq!(
        tape.value_grad_and_hessian(&out, &[x]),
        (4.0, vec![4.0], vec![vec![2.0]])
    );
    tape.clear();

    let _guard = TapeScope::guard_with_hessian_capacity(8);
    TapeScope::with_active(|tape| {
        let x = tape.input(2.0);
        let out = tape.mul(x, x);
        let mut moved = std::mem::take(tape);
        moved.ops.reserve(256);
        assert_eq!(
            moved.value_grad_and_hessian(&out, &[x]),
            (4.0, vec![4.0], vec![vec![2.0]])
        );
        moved.clear();
    });
    assert_flushed();
}

#[test]
fn recycling_an_address_clears_checkpoints_without_a_branch_slot() {
    let mut tape = ArenaTape::new();
    tape.input(0.0);
    let address = tape.ops.as_ptr() as usize;
    metadata().recycle_address(tape.tape_id, address);
    assert!(metadata().find(address).is_none());
    checkpoints().save(
        tape.tape_id,
        address,
        &tape.ops,
        true,
        &[WideVal::from_f64(1.0)],
        &[1.0],
    );
    assert!(checkpoints().find(address).is_some());
    metadata().recycle_address(tape.tape_id, address);
    assert!(checkpoints().find(address).is_none());
    tape.clear();
}

#[test]
fn reallocated_checkpoints_release_all_slots_on_continuation_clear_mark_and_guard_drop() {
    for hessian in [false, true] {
        for finish in 0..4 {
            let guard = if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let tape_id = TapeScope::with_active(|tape| {
                let x = tape.input(0.0);
                tape.set_mark();
                let terms = (0..65)
                    .map(|i| Jet2Term {
                        grad: [ScaledJetCoeff::from_f64(1.0).scale_exp2(-2000 - i * 1000)],
                        hess: [[ScaledJetCoeff::ZERO]],
                    })
                    .collect::<Vec<_>>();
                let out = tape.record_jet2_terms(&[x], 0.0, &terms);
                let mut adj = vec![0.0; tape.len()];
                adj[out.idx as usize] = 1.0;
                tape.propagate_to_mark(&mut adj);
                let tape_id = tape.tape_id;
                {
                    let checkpoints = checkpoints();
                    let id = checkpoints.id_chain(tape_id).next().unwrap();
                    let head = checkpoints.slots.get(id).prefix_head;
                    assert_eq!(checkpoints.prefixes.get(head)[0].last_wide.len, 65);
                }
                let old = tape.ops.as_ptr();
                tape.ops.reserve(256);
                if tape.ops.as_ptr() == old {
                    tape.ops = tape.ops.clone();
                }
                match finish {
                    0 => tape.propagate_mark_to_start(&mut adj),
                    1 => tape.clear(),
                    2 => tape.set_mark(),
                    _ => {}
                }
                if finish < 3 {
                    assert_eq!(checkpoints().id_chain(tape_id).count(), 0);
                }
                if finish == 1 {
                    assert_eq!(metadata().id_chain(tape_id).count(), 0);
                }
                tape_id
            });
            drop(guard);
            assert_eq!(checkpoints().id_chain(tape_id).count(), 0);
            if finish == 3 {
                assert_eq!(metadata().id_chain(tape_id).count(), 0);
            }
        }
    }
}

#[test]
fn reused_allocations_release_foreign_checkpoint_owners() {
    // Synthetic ring exhaustion must not evict other tests' hidden moves.
    static TABLE: Mutex<CheckpointTable> = Mutex::new(CheckpointTable::NEW);
    for operation in 0..4 {
        let mut live = ArenaTape::new();
        live.input(0.0);
        let live_id = live.tape_id;
        let address = live.ops.as_ptr() as usize;
        let mut checkpoints = TABLE.lock().unwrap();
        checkpoints.save(
            live_id,
            address,
            &live.ops,
            true,
            &[WideVal::from_f64(1.0)],
            &[1.0],
        );
        // Transfer the old allocation to make foreign reuse deterministic.
        let mut foreign = ArenaTape::new();
        foreign.ops = std::mem::take(&mut live.ops);
        live.ops = foreign.ops.clone();
        live.ops.reserve(256);
        assert_ne!(live.ops.as_ptr() as usize, address);
        match operation {
            0 => {
                checkpoints.take(foreign.tape_id, address, &foreign.ops, true, true, &[1.0]);
            }
            1 => checkpoints.rewind(foreign.tape_id, address, &foreign.ops, true, true, 1),
            2 => checkpoints.save(
                foreign.tape_id,
                address,
                &foreign.ops,
                true,
                &[WideVal::from_f64(1.0)],
                &[1.0],
            ),
            _ => checkpoints.clear(foreign.tape_id, address, true),
        }
        assert_eq!(checkpoints.id_chain(live_id).count(), 1);
        let id = checkpoints.id_chain(live_id).next().unwrap();
        assert_eq!(checkpoints.slots.get(id).address, 0);
        if operation % 2 == 0 {
            let recovered = checkpoints
                .take(
                    live_id,
                    live.ops.as_ptr() as usize,
                    &live.ops,
                    true,
                    true,
                    &[1.0],
                )
                .unwrap();
            assert_eq!(recovered[0].to_f64().to_bits(), 1.0f64.to_bits());
        } else {
            assert_eq!(checkpoints.lookup(live_id, &live.ops, true, true), Some(id));
            checkpoints.clear(live_id, live.ops.as_ptr() as usize, true);
        }
        assert_eq!(checkpoints.id_chain(live_id).count(), 0);
        checkpoints.clear(foreign.tape_id, address, true);

        let stale_id = fresh_tape_id();
        checkpoints.save(
            stale_id,
            address,
            &foreign.ops,
            true,
            &[WideVal::from_f64(1.0)],
            &[1.0],
        );
        let owners: [_; CP_QUARANTINE_CAP + 1] = std::array::from_fn(|_| fresh_tape_id());
        for (i, &owner) in owners.iter().enumerate() {
            checkpoints.save(
                owner,
                address,
                &foreign.ops,
                true,
                &[WideVal::from_f64(1.0)],
                &[1.0],
            );
            assert_eq!(
                checkpoints.id_chain(stale_id).count(),
                usize::from(i < CP_QUARANTINE_CAP)
            );
        }
        for owner in owners {
            checkpoints.clear_id(owner);
            assert_eq!(checkpoints.id_chain(owner).count(), 0);
        }
    }

    let mut checkpoints = TABLE.lock().unwrap();
    let owners: [_; CHECKPOINT_SLOTS + 1] = std::array::from_fn(|_| fresh_tape_id());
    for (i, &owner) in owners.iter().enumerate() {
        checkpoints.save(owner, i + 1, &[], false, &[], &[]);
    }
    assert_eq!(checkpoints.slots.used_overflow, 1);
    let id = checkpoints
        .id_chain(owners[CHECKPOINT_SLOTS])
        .next()
        .unwrap();
    checkpoints.detach_foreign(id);
    for owner in owners {
        checkpoints.clear_id(owner);
    }
    assert_eq!(checkpoints.slots.overflow_capacity(), 0);
    // Expire a ticket whose overflow slot no longer exists.
    for _ in 0..CP_QUARANTINE_CAP {
        let owner = fresh_tape_id();
        checkpoints.save(owner, 1, &[], false, &[], &[]);
        let id = checkpoints.id_chain(owner).next().unwrap();
        checkpoints.detach_foreign(id);
        checkpoints.release(id);
    }
    assert_eq!(checkpoints.slots.used_inline, 0);
}

#[test]
fn foreign_reuse_and_clear_release_detached_metadata_without_clearing_live_clones() {
    for clone in [false, true] {
        let mut tape = ArenaTape::with_capacity(4);
        tape.enable_hessian();
        let x = tape.input(0.0);
        tape.set_mark();
        let out = tape.record_jet2_terms(
            &[x],
            0.0,
            &[Jet2Term {
                grad: [ScaledJetCoeff::from_f64(1.0).scale_exp2(-1992)],
                hess: [[ScaledJetCoeff::from_f64(2.0)]],
            }],
        );
        let mut adj = vec![0.0; tape.len()];
        adj[out.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut adj);
        let tape_id = tape.tape_id;
        let mut foreign = ArenaTape::new();
        foreign.ops = std::mem::take(&mut tape.ops);
        tape.ops = foreign.ops.clone();
        tape.ops.reserve(256);
        foreign.ops.clear();
        foreign.enable_hessian();
        foreign.set_mark();
        {
            let metadata = metadata();
            let id = metadata.id_chain(tape_id).next().unwrap();
            assert_eq!(metadata.id_chain(tape_id).count(), 1);
            assert_eq!(metadata.slots.get(id).address, 0);
            let checkpoints = checkpoints();
            let id = checkpoints.id_chain(tape_id).next().unwrap();
            assert_eq!(checkpoints.id_chain(tape_id).count(), 1);
            assert_eq!(checkpoints.slots.get(id).address, 0);
        }
        let copy = clone.then(|| tape.clone());
        assert_eq!(
            checkpoints().id_chain(tape_id).count(),
            if clone { 2 } else { 1 }
        );
        tape.clear();
        if let Some(mut copy) = copy {
            assert_eq!(copy.value_grad_and_hessian(&out, &[x]).2, [vec![2.0]]);
            assert_eq!(checkpoints().id_chain(tape_id).count(), 1);
            copy.clear();
        }
        assert_eq!(metadata().id_chain(tape_id).count(), 0);
        assert_eq!(checkpoints().id_chain(tape_id).count(), 0);
        foreign.clear();
    }

    static TABLE: Mutex<StaticMetadata> = Mutex::new(StaticMetadata::NEW);
    let mut metadata = TABLE.lock().unwrap();
    let address = 1;
    let stale_id = fresh_tape_id();
    let stale_slot = metadata.create(stale_id, address, false);
    metadata.detach_foreign(stale_slot);
    for i in 0..QUARANTINE_CAP {
        let owner = fresh_tape_id();
        let id = metadata.create(owner, address, false);
        metadata.detach_foreign(id);
        metadata.release(id);
        assert_eq!(
            metadata.id_chain(stale_id).count(),
            usize::from(i + 1 < QUARANTINE_CAP)
        );
        assert_eq!(metadata.id_chain(owner).count(), 0);
    }
    let ids: [_; MAX_BRANCH_SLOTS + 1] =
        std::array::from_fn(|i| metadata.create(fresh_tape_id(), i + 1, false));
    assert_eq!(metadata.slots.used_overflow, 1);
    metadata.detach_foreign(ids[MAX_BRANCH_SLOTS]);
    for id in ids {
        metadata.release(id);
    }
    assert_eq!(metadata.slots.overflow_capacity(), 0);
    for _ in 0..QUARANTINE_CAP {
        let id = metadata.create(fresh_tape_id(), address, false);
        metadata.detach_foreign(id);
        metadata.release(id);
    }
    assert_eq!(metadata.slots.used_inline, 0);
}

#[test]
fn checkpoint_only_clones_own_independent_spilled_snapshots() {
    let mut tape = ArenaTape::new();
    tape.input(0.0);
    tape.set_mark();
    let limbs = (0..65).map(|i| (0.5, -2000 - i * 1000)).collect::<Vec<_>>();
    let bar = [WideVal::from_raw_parts(&limbs, 0.0)];
    checkpoints().save(
        tape.tape_id,
        tape.ops.as_ptr() as usize,
        &tape.ops,
        true,
        &bar,
        &[0.0],
    );
    let mut copy = tape.clone();
    {
        let checkpoints = checkpoints();
        let entries = checkpoints
            .id_chain(tape.tape_id)
            .map(|id| {
                let slot = checkpoints.slots.get(id);
                checkpoints.prefixes.get(slot.prefix_head)[0]
            })
            .collect::<Vec<_>>();
        assert_eq!(entries.len(), 2);
        assert_ne!(entries[0].last_wide.head, entries[1].last_wide.head);
        assert_ne!(entries[0].sum_wide.head, entries[1].sum_wide.head);
    }
    tape.clear();
    let recovered = checkpoints()
        .take(
            copy.tape_id,
            copy.ops.as_ptr() as usize,
            &copy.ops,
            true,
            true,
            &[0.0],
        )
        .unwrap();
    assert_eq!(recovered[0].raw_parts(), (&limbs[..], 0.0));
    assert_eq!(checkpoints().id_chain(copy.tape_id).count(), 0);
    copy.clear();
}

#[test]
fn first_order_jets_contract_in_first_seen_order_without_hessian_storage() {
    let mut tape = ArenaTape::new();
    let x = tape.input(0.0);
    let y = tape.input(0.0);
    let term = Jet2Term {
        grad: [2.0, 3.0, -1.0, f64::NAN].map(ScaledJetCoeff::from_f64),
        hess: [[ScaledJetCoeff::from_f64(f64::NAN); 4]; 4],
    };
    let out = tape.record_jet2_terms(&[y, x, y, TapeVar::zero()], 0.0, &[term]);
    let nodes = metadata().jet_nodes(tape.tape_id, &tape.ops, true).unwrap();
    let node = &nodes.nodes[&tape.ops[out.idx as usize].jet_uid().unwrap()];
    assert_eq!(node.inputs, [y.idx, x.idx]);
    assert_eq!(
        node.grad
            .iter()
            .map(|c| c.value.to_f64())
            .collect::<Vec<_>>(),
        [1.0, 3.0]
    );
    assert_eq!(
        node.grad.iter().map(|c| c.signs).collect::<Vec<_>>(),
        [3, 1]
    );
    assert!(node.hess.is_empty());
    assert_eq!((node.rows_head, node.rows_len), (0, 0));
    tape.clear();
}

#[test]
fn two_tier_slab_reuses_inline_and_releases_the_last_overflow_allocation() {
    let mut slab = TwoTierSlab::<u32, 2>::new();
    assert_eq!(slab.overflow_capacity(), 0);
    let ids = [
        slab.allocate(10),
        slab.allocate(20),
        slab.allocate(30),
        slab.allocate(40),
    ];
    assert_eq!(ids, [1, 2, 3, 4]);
    slab.free(ids[0]);
    slab.free(ids[2]);
    assert_eq!(slab.allocate(50), 1);
    assert_eq!(slab.allocate(60), 3);
    assert_eq!(*slab.get(4), 40);
    slab.link(3, 4);
    slab.free_chain(3);
    assert_eq!(
        (
            slab.used_overflow,
            slab.free_overflow,
            slab.overflow_capacity()
        ),
        (0, 0, 0)
    );
    slab.free(1);
    slab.free(2);
    assert_eq!(slab.used_inline, 0);

    // Refill in free-list order and recreate overflow after its last release.
    assert_eq!(
        [slab.allocate(70), slab.allocate(80), slab.allocate(90)],
        [2, 1, 3]
    );
    assert_eq!([*slab.get(1), *slab.get(2), *slab.get(3)], [80, 70, 90]);
    assert_eq!([slab.next(1), slab.next(2), slab.next(3)], [0; 3]);
}

fn assert_jet<const N: usize>(actual: (f64, Vec<f64>, Vec<Vec<f64>>), expected: Dual2<N>) {
    let (value, gradient, hessian) = actual;
    assert!((value - expected.val).abs() < 1e-13);
    assert_eq!(gradient.len(), N);
    assert_eq!(hessian.len(), N);
    for (i, (&g, row)) in gradient.iter().zip(&hessian).enumerate() {
        assert!((g - expected.d1[i]).abs() < 1e-13, "gradient[{i}]");
        assert_eq!(row.len(), N);
        for (j, &h) in row.iter().enumerate() {
            assert!(
                (h - expected.d2[i][j]).abs() < 1e-13,
                "hessian[{i}][{j}]: {h} != {}",
                expected.d2[i][j]
            );
        }
    }
}

#[test]
fn analytic_hessian_matches_dual2_for_all_real_operations() {
    fn cases<T: Real>(x: T, y: T) -> Vec<T>
    where
        f64: Add<T, Output = T> + Sub<T, Output = T> + Mul<T, Output = T> + Div<T, Output = T>,
    {
        let mut assigned = x;
        assigned += y;
        assigned *= x;
        assigned -= y;
        assigned /= y;
        vec![
            x + y,
            x - y,
            x * y,
            x / y,
            -x,
            x + 0.75,
            x - 0.75,
            x * 0.75,
            x / 0.75,
            0.75 + x,
            0.75 - x,
            0.75 * x,
            0.75 / x,
            assigned,
            x.abs(),
            (-x).abs(),
            x.sqrt(),
            x.exp(),
            x.exp_m1(),
            x.ln(),
            x.ln_1p(),
            x.sin(),
            x.cos(),
            x.tan(),
            x.atan(),
            x.sinh(),
            x.cosh(),
            x.tanh(),
            x.powf(0.0),
            x.powf(1.0),
            x.powf(2.0),
            x.powf(0.5),
            x.powf(-1.0),
            x.powf(1.7),
            x.pow(y),
            x.pow(T::from_f64(1.3)),
            x.mul_add(y, x * y),
            (x - y).erf(),
            (x - y).erfc(),
            (x - y).norm_cdf(),
            (x - y).norm_pdf(),
            x.min_val(y),
            x.max_val(y),
            x.select_ge_zero(y, x * y),
            (-x).select_ge_zero(y, x * y),
            x.smooth_heaviside(y, 1.0),
            x.smooth_heaviside_c2(y, 1.0),
            ((x * y).exp() + (x / y).ln()) * (x - y).norm_cdf(),
        ]
    }
    {
        let guard = TapeScope::guard();
        let [a, b] = TapeScope::with_active(|t| [t.input(1.2), t.input(0.8)]);
        let outputs = [a / b, a / b.val, a.val / b, a.ln(), a.ln_1p()];
        let weights = [
            [1.0 / b.val, -a.val / (b.val * b.val)],
            [1.0 / b.val, 0.0],
            [-a.val / (b.val * b.val), 0.0],
            [1.0 / a.val, 0.0],
            [1.0 / (1.0 + a.val), 0.0],
        ];
        TapeScope::with_active(|t| {
            t.div(a, b);
            t.ln(a);
            let ca = t.constant(1e-150);
            let cb = t.constant(1e150);
            let before = t.len();
            assert_eq!(t.div(ca, cb).idx as usize, before);
            assert_eq!(t.ln(ca).idx as usize, before + 1);
        });
        let ca = TapeVar::from_f64(1e-150);
        let cb = TapeVar::from_f64(1e150);
        for constant in [ca / cb, ca / 1e308, 1e150 / cb, ca.ln(), cb.ln_1p()] {
            assert_eq!(constant.idx, CONST_IDX);
        }
        // Invalid domains and IEEE-special operands retain their raw records.
        for value in [0.0, -1.0, -2.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let x = TapeScope::with_active(|t| t.input(value));
            let _ = [
                x / x,
                x / 0.0,
                x / f64::INFINITY,
                1.0 / x,
                x.ln(),
                x.ln_1p(),
            ];
            TapeScope::with_active(|t| {
                t.div(x, x);
                t.ln(x);
            });
        }
        let tiny = TapeScope::with_active(|t| t.input(1e-200));
        let zero_quotients = [
            0.0 / tiny,
            TapeVar::zero() / tiny,
            TapeScope::with_active(|t| t.div(TapeVar::zero(), tiny)),
        ];
        let mut tape = guard.stop().unwrap();
        assert!(tape.ops.iter().all(|op| op.jet_uid().is_none()));
        for out in zero_quotients {
            assert_eq!(tape.gradient_from(out).gradient(tiny), 0.0);
        }
        for (out, weights) in outputs.into_iter().zip(weights) {
            let op = tape.ops[out.idx as usize];
            assert_eq!(op.w_lhs.to_bits(), weights[0].to_bits());
            assert_eq!(op.w_rhs.to_bits(), weights[1].to_bits());
        }
        tape.clear();
    }
    for (x0, y0) in [(0.4, 0.7), (1.2, 0.8)] {
        let expected = cases(Dual2::<2>::variable(x0, 0), Dual2::variable(y0, 1));
        let guard = TapeScope::guard_with_hessian_capacity(128);
        let vars = TapeScope::with_active(|t| [t.input(x0), t.input(y0)]);
        let outputs = cases(vars[0], vars[1]);
        let mut tape = guard.stop().unwrap();
        for (out, expected) in outputs.iter().zip(expected) {
            assert_jet(tape.value_grad_and_hessian(out, &vars), expected);
        }
        tape.clear();
    }

    fn close(actual: f64, expected: f64) {
        if expected == 0.0 {
            assert_eq!(actual, expected);
        } else {
            assert!(
                ((actual - expected) / expected).abs() < 1e-13,
                "{actual:e} != {expected:e}"
            );
        }
    }
    fn check<const N: usize>(
        tape: &ArenaTape,
        out: TapeVar,
        vars: &[TapeVar; N],
        expected: Dual2<N>,
        hessian: bool,
    ) {
        close(out.val, expected.val);
        let adjoints = tape.gradient_from(out);
        for (var, d1) in vars.iter().zip(expected.d1) {
            close(adjoints.gradient(*var), d1);
        }
        if hessian {
            let (_, grad, hess) = tape.value_grad_and_hessian(&out, vars);
            for (actual, expected) in grad.into_iter().zip(expected.d1) {
                close(actual, expected);
            }
            for (actual, expected) in hess.iter().flatten().zip(expected.d2.iter().flatten()) {
                close(*actual, *expected);
            }
        }
    }
    let subnormal = f64::MIN_POSITIVE * 0.25;
    for hessian in [false, true] {
        let scope = || {
            if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            }
        };
        for b0 in [1e-120, 1e-200, subnormal, 1e200, 1e308] {
            let scale = b0;
            let ad = Dual2 {
                val: 0.0,
                d1: [scale, 0.0],
                d2: [[0.0; 2]; 2],
            };
            let bd = Dual2 {
                val: b0,
                d1: [0.0, scale],
                d2: [[0.0; 2]; 2],
            };
            let guard = scope();
            let (vars, a_zero, b) = TapeScope::with_active(|t| {
                let vars = [t.input(0.0), t.input(0.0)];
                (
                    vars,
                    t.record_unary_with_hessian(vars[0], 0.0, scale, 0.0),
                    t.record_unary_with_hessian(vars[1], b0, scale, 0.0),
                )
            });
            let zero_quotients = [
                0.0 / b,
                TapeVar::zero() / b,
                TapeScope::with_active(|t| t.div(TapeVar::zero(), b)),
            ];
            let active_quotients = [a_zero / b, TapeScope::with_active(|t| t.div(a_zero, b))];
            let mut tape = guard.stop().unwrap();
            for out in zero_quotients {
                assert!(tape.ops[out.idx as usize].jet_uid().is_none());
            }
            for (out, expected) in zero_quotients
                .map(|out| (out, 0.0 / bd))
                .into_iter()
                .chain(active_quotients.map(|out| (out, ad / bd)))
            {
                assert_eq!(out.val, expected.val);
                let adjoints = tape.gradient_from(out);
                assert_eq!(vars.map(|var| adjoints.gradient(var)), expected.d1);
                if hessian {
                    let (value, grad, hess) = tape.value_grad_and_hessian(&out, &vars);
                    assert_eq!(value, expected.val);
                    assert_eq!(grad, expected.d1);
                    assert_eq!(hess, expected.d2.map(Vec::from));
                }
            }
            tape.clear();
        }
        for (values, seeds) in [
            ([1e-150, 1e150, 1e-150], [1e-150, 1e150, 1e-150]),
            ([1e150, -1e-150, 1e150], [1e150, -1e-150, 1e150]),
            ([0.0, 1e200, 1.0], [1e200, 1e200, 1.0]),
            ([subnormal, subnormal, 1.0], [subnormal, subnormal, 1.0]),
        ] {
            let dual: [Dual2<3>; 3] = core::array::from_fn(|i| {
                let mut d = Dual2::from_value(values[i]);
                d.d1[i] = seeds[i];
                d
            });
            let expected = (dual[0] / dual[1]) / dual[2];
            let guard = scope();
            let (vars, [a, b, c]) = TapeScope::with_active(|t| {
                let vars = [t.input(0.0), t.input(0.0), t.input(0.0)];
                let inputs: [_; 3] = core::array::from_fn(|i| {
                    t.record_unary_with_hessian(vars[i], values[i], seeds[i], 0.0)
                });
                (vars, inputs)
            });
            let scoped = (a / b) / c;
            let explicit = TapeScope::with_active(|t| {
                let quotient = t.div(a, b);
                t.div(quotient, c)
            });
            let mut tape = guard.stop().unwrap();
            for out in [scoped, explicit] {
                check(&tape, out, &vars, expected, hessian);
            }
            tape.clear();
        }
        for (a0, b0) in [
            (1e150, 1e308),
            (1e308, 1e308),
            (1e-150, 1e150),
            (subnormal, subnormal),
        ] {
            let dual = |val| Dual2 {
                val,
                d1: [val],
                d2: [[val]],
            };
            let guard = scope();
            let (x, a, b) = TapeScope::with_active(|t| {
                let x = t.input(0.0);
                (
                    x,
                    t.record_unary_with_hessian(x, a0, a0, a0),
                    t.record_unary_with_hessian(x, b0, b0, b0),
                )
            });
            let outputs = [
                (a / b0, dual(a0) / b0),
                (a / TapeVar::from_f64(b0), dual(a0) / b0),
                (a0 / b, a0 / dual(b0)),
                (TapeVar::from_f64(a0) / b, a0 / dual(b0)),
            ];
            let mut tape = guard.stop().unwrap();
            for (out, expected) in outputs {
                check(&tape, out, &[x], expected, hessian);
            }
            tape.clear();
        }
        for value in [1e200, 1e-200, 1e308, subnormal] {
            let guard = scope();
            let (x, a) = TapeScope::with_active(|t| {
                let x = t.input(0.0);
                (x, t.record_unary_with_hessian(x, value, value, 0.0))
            });
            let expected = Dual2 {
                val: value.ln(),
                d1: [1.0],
                d2: [[-1.0]],
            };
            let scoped = a.ln();
            let log1p = a.ln_1p();
            let explicit = TapeScope::with_active(|t| t.ln(a));
            let mut tape = guard.stop().unwrap();
            for out in [scoped, explicit] {
                check(&tape, out, &[x], expected, hessian);
                if !hessian && (1.0 / value).is_normal() {
                    assert!(tape.ops[out.idx as usize].jet_uid().is_none());
                }
            }
            check(
                &tape,
                log1p,
                &[x],
                Dual2 {
                    val: value,
                    d1: [value],
                    d2: [[0.0]],
                }
                .ln_1p(),
                hessian,
            );
            tape.clear();
        }
    }
}

#[test]
fn analytic_hessian_preserves_zero_jets_and_ignores_dead_singular_operations() {
    let guard = TapeScope::guard_with_hessian();
    let [x, y] = TapeScope::with_active(|t| [t.input(0.0), t.input(0.7)]);
    let singular = x.powf(0.5);
    let _dead = (-y).ln();
    let zero = Dual2::<2>::variable(0.0, 0);
    let yd = Dual2::variable(0.7, 1);
    let mut cases = vec![
        (x * x, zero * zero),
        (x.sqrt(), zero.sqrt()),
        (x.exp_m1() + x.ln_1p(), zero.exp_m1() + zero.ln_1p()),
        (y * y, yd * yd),
        (TapeVar::from_f64(3.0), Dual2::from_value(3.0)),
    ];
    for p in [0.0, 1.0, 2.0, 3.0] {
        cases.push((x.powf(p), zero.powf(p)));
    }
    let mut tape = guard.stop().unwrap();
    for (out, expected) in cases {
        assert_jet(tape.value_grad_and_hessian(&out, &[x, y]), expected);
    }
    let (value, gradient, hessian) = tape.value_grad_and_hessian(&singular, &[x, y]);
    assert_eq!(value, 0.0);
    assert_eq!(gradient, [f64::INFINITY, 0.0]);
    assert_eq!(hessian, [vec![f64::NEG_INFINITY, 0.0], vec![0.0, 0.0]]);
    let constant = TapeVar::from_f64(2.0);
    assert_jet(
        tape.value_grad_and_hessian(&y, &[y, constant, x]),
        Dual2::<3>::variable(0.7, 0),
    );
    tape.clear();
}

#[test]
fn manual_hessian_recording_and_rewind_match_dual2() {
    let mut tape = ArenaTape::with_capacity(32);
    let [x, y] = [tape.input(0.4), tape.input(0.7)];
    assert!(!tape.hessian_enabled());
    tape.enable_hessian();
    tape.set_mark();
    let xd = Dual2::<2>::variable(x.val, 0);
    let yd = Dual2::variable(y.val, 1);
    for scale in [0.5, 1.25] {
        let xy = tape.mul(x, y);
        let sum = tape.add(xy, x);
        let sin = tape.sin(sum);
        let ln = tape.ln(y);
        let div = tape.div(sin, ln);
        let exp = tape.exp(div);
        let sub = tape.sub(exp, x);
        let scaled = tape.record_unary(sub, sub.val * scale, scale);
        let c = tape.constant(0.3);
        let out = tape.record_binary(scaled, c, scaled.val + c.val, 1.0, 1.0);
        tape.enable_hessian(); // Re-enabling must retain recorded curvature.
        let expected = (((xd * yd + xd).sin() / yd.ln()).exp() - xd) * scale + 0.3;
        assert_jet(tape.value_grad_and_hessian(&out, &[x, y]), expected);
        tape.rewind_to_mark();
        assert_eq!(
            {
                let metadata = metadata();
                metadata
                    .slots
                    .get(metadata.find(tape.ops.as_ptr() as usize).unwrap())
                    .hess_len
            },
            tape.len()
        );
        assert!(
            std::panic::catch_unwind(|| { tape.value_grad_and_hessian(&out, &[x, y]) }).is_err()
        );
    }
    tape.clear();
}

#[test]
fn hessian_queries_reject_missing_recording_and_foreign_variables() {
    let mut first_order = ArenaTape::new();
    let foreign = first_order.input(0.5);
    let out = first_order.exp(foreign);
    assert!(!first_order.hessian_enabled());
    assert!(
        std::panic::catch_unwind(|| { first_order.value_grad_and_hessian(&out, &[foreign]) })
            .is_err()
    );
    assert!(std::panic::catch_unwind(move || first_order.enable_hessian()).is_err());

    let mut tape = ArenaTape::new();
    tape.enable_hessian();
    let x = tape.input(0.7);
    assert!(std::panic::catch_unwind(|| { tape.value_grad_and_hessian(&foreign, &[x]) }).is_err());
    assert!(std::panic::catch_unwind(|| { tape.value_grad_and_hessian(&x, &[foreign]) }).is_err());
    tape.clear();
}

#[test]
fn jet_nodes_follow_scope_lifetimes_and_retain_320_detached_tapes() {
    let term = Jet2Term {
        grad: [ScaledJetCoeff::from_f64(2.0)],
        hess: [[ScaledJetCoeff::from_f64(3.0)]],
    };
    let present = |id| {
        let metadata = metadata();
        metadata
            .id_chain(id)
            .any(|id| metadata.slots.get(id).jet_head != 0)
    };
    let outer = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.0));
    let out = TapeVar::lift_jet2(&[x], 1.0, &term);
    let discarded = {
        let _inner = TapeScope::guard();
        let y = TapeScope::with_active(|t| t.input(0.0));
        TapeVar::lift_jet2(&[y], 1.0, &term);
        assert!(present(y.tape_id));
        y.tape_id
    };
    assert!(!present(discarded) && present(x.tape_id));
    let mut detached = Vec::new();
    for i in 0..320 {
        let guard = TapeScope::guard();
        let y = TapeScope::with_active(|t| t.input(0.0));
        let jet = TapeVar::lift_jet2(&[y], 1.0, &term);
        let tape = if i % 2 == 0 {
            guard.stop().unwrap()
        } else {
            let tape = TapeScope::stop_recording().unwrap();
            drop(guard);
            tape
        };
        detached.push((tape, y, jet));
    }
    assert_eq!(
        detached
            .iter()
            .filter(|(t, _, _)| present(t.tape_id))
            .count(),
        320
    );
    for (tape, y, jet) in &detached {
        assert_eq!(tape.gradient_from(*jet).gradient(*y), 2.0);
    }
    assert!(present(x.tape_id));
    assert_eq!(TapeScope::gradient_from(out).gradient(x), 2.0);
    let mut tape = outer.stop().unwrap();
    assert!(present(x.tape_id));
    tape.ops.truncate(1);
    assert_eq!(tape.gradient_from(x).gradient(x), 1.0);
    assert!(!present(x.tape_id));
    tape.record_jet2_terms(&[x], 1.0, &[term]);
    assert!(present(x.tape_id));
    tape.clear();
    assert!(!present(x.tape_id));
    for (tape, _, _) in &mut detached {
        tape.clear();
    }

    let _guard = TapeScope::guard();
    let y = TapeScope::with_active(|t| t.input(0.0));
    TapeVar::lift_jet2(&[y], 1.0, &term);
    TapeScope::start_recording_with_capacity(4);
    assert!(!present(y.tape_id));
}
