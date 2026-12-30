#[cfg(test)]
use super::arena_core::DIRECTORY_LOCKS;
use super::arena_core::{
    ActiveFastState, AdjointResult, ArenaTape, CONST_IDX, JET2_TAG_BITS, OPTIONAL_STATE_PUBLISHED,
    OpKey, OpRecord, SECOND_ORDER_DEMAND, SweepScalar, TapeVar, depends_on_jet, flush_active_fast,
    optional_state_published, prefix_last_key, reverse_block,
};
use super::checkpoint::{
    CheckpointValue, LimbSlab, QuarantineRing, TwoTierSlab, checkpoints, impl_indexed_slot,
};
use super::real_ops_and_revolve::{div_jet2, div_partials_normal, ln_jet2, ln_partials_normal};
use crate::scalar::{
    Jet2Term, RationalJet2Term, RationalJetCoeff, Real, ScaledJetCoeff, WideVal, sym_rational_hess,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

static NEXT_JET2_UID: AtomicU64 = AtomicU64::new(1);

impl ArenaTape<f64> {
    /// Enable analytic second-order recording before any non-input operations.
    pub fn enable_hessian(&mut self) {
        OPTIONAL_STATE_PUBLISHED.store(true, Ordering::Release);
        if self.is_active_scope() {
            SECOND_ORDER_DEMAND.with(|d| d.set(true));
        }
        flush_active_fast(self);
        let had_alloc = self.ops.capacity() > 0;
        if !had_alloc {
            self.ops.reserve(1);
        }
        let address = self.ops.as_ptr() as usize;
        let mut metadata = metadata();
        let slot = if had_alloc {
            metadata.lookup(self.tape_id, &self.ops, true, self.is_active_scope())
        } else {
            metadata.recycle_address(self.tape_id, address);
            Some(metadata.create_empty_owner(self.tape_id, address, self.is_active_scope()))
        };
        if slot.is_some_and(|id| metadata.slots.get(id).hessian_enabled) {
            return;
        }
        assert!(
            self.ops.iter().all(|op| {
                op.lhs == CONST_IDX && op.rhs == CONST_IDX && op.w_lhs.to_bits() != JET2_TAG_BITS
            }),
            "Hessian recording must be enabled before recording operations"
        );
        let id =
            slot.unwrap_or_else(|| metadata.create(self.tape_id, address, self.is_active_scope()));
        metadata.slots.get_mut(id).hessian_enabled = true;
        for op in &self.ops {
            metadata.push_hessian(id, op.key(), [0.0; 3]);
        }
        metadata.set_ops(id, &self.ops);
    }
    /// Record one local jet, exactly contracting terms over unique active inputs.
    pub fn record_jet2_terms<const M: usize>(
        &mut self,
        inputs: &[TapeVar<f64>; M],
        value: f64,
        terms: &[Jet2Term<M>],
    ) -> TapeVar<f64> {
        self.record_jet2_impl::<M, false>(inputs, value, terms.iter().copied().map(Into::into))
    }

    /// Record one rational local jet, symmetrizing its mixed partials exactly.
    pub fn record_jet2_rational_terms<const M: usize>(
        &mut self,
        inputs: &[TapeVar<f64>; M],
        value: f64,
        terms: &[RationalJet2Term<M>],
    ) -> TapeVar<f64> {
        self.record_jet2_impl::<M, true>(inputs, value, terms.iter().copied())
    }

    /// Record one variable-dimension jet, contracting duplicate active inputs
    /// before rounding and evaluating Hessian callbacks only when enabled.
    pub fn record_jet2_fn(
        &mut self,
        inputs: &[TapeVar<f64>],
        value: f64,
        grad: impl Fn(usize) -> ScaledJetCoeff,
        hess: impl Fn(usize, usize) -> ScaledJetCoeff,
    ) -> TapeVar<f64> {
        let contract = |jet: &mut TapeJet2Node,
                        positions: &[Option<usize>],
                        rows: &mut Vec<JetHessianEntry>,
                        hessian: bool| {
            let width = jet.inputs.len();
            for (a, &p) in positions.iter().enumerate() {
                let Some(p) = p else { continue };
                jet.grad[p].add(grad(a).into());
                if hessian {
                    let start = rows.len();
                    for (b, &q) in positions.iter().enumerate() {
                        let Some(q) = q else { continue };
                        let coeff = hess(a, b);
                        jet.hess[p * width + q].add(coeff.into());
                        if coeff.is_zero() {
                            continue;
                        }
                        if rows.len() == start {
                            rows.push(JetHessianEntry {
                                index: p as u32,
                                ..JetHessianEntry::ZERO
                            });
                        }
                        rows.push(JetHessianEntry {
                            index: q as u32,
                            coeff: coeff.into(),
                            ..JetHessianEntry::ZERO
                        });
                    }
                    if rows.len() != start {
                        rows[start].row_len =
                            u32::try_from(rows.len() - start - 1).expect("Jet2 row size overflow");
                    }
                }
            }
        };
        // The operation reserves its index before invoking the callbacks.
        // A failed callback must not leave a jet without derivative records.
        let len = self.len();
        let record = || self.record_jet2_node(inputs, value, contract);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(record)).unwrap_or_else(|panic| {
            if self.len() > len {
                self.truncate_to(len, self.mark);
            }
            std::panic::resume_unwind(panic)
        })
    }

    // One small node per active product. The connecting additions have unit
    // weights; reverse accumulation remains wide across the complete sum.
    pub(super) fn record_product_sum(
        &mut self,
        terms: &[(ScaledJetCoeff, impl AsRef<[TapeVar<f64>]>)],
        value: f64,
    ) -> TapeVar<f64> {
        // Check the whole sum before recording can reuse a discarded slot.
        for x in terms.iter().flat_map(|(_, xs)| xs.as_ref()) {
            self.check_parent(x);
        }
        let mut out = self.constant(value);
        for (c, xs) in terms
            .iter()
            .map(|(c, xs)| (c, xs.as_ref()))
            .filter(|(_, xs)| xs.iter().any(|x| x.idx != CONST_IDX))
        {
            let first = out.idx == CONST_IDX;
            let block = self.record_jet2_node(
                xs,
                if first { value } else { 0.0 },
                |jet, pos, rows, second| {
                    let width = jet.inputs.len();
                    for (i, &p) in pos.iter().enumerate() {
                        let Some(p) = p else { continue };
                        jet.grad[p].add_value(&crate::products::partial(*c, xs, i, xs.len()));
                        if !second {
                            continue;
                        }
                        let start = rows.len();
                        for (j, &q) in pos.iter().enumerate() {
                            let Some(q) = q else { continue };
                            if j == i {
                                continue;
                            }
                            let h = crate::products::partial(*c, xs, i, j);
                            if h.is_zero() {
                                continue;
                            }
                            jet.hess[p * width + q].add_value(&h);
                            if rows.len() == start {
                                rows.push(JetHessianEntry {
                                    index: p as u32,
                                    ..JetHessianEntry::ZERO
                                });
                            }
                            JetHessianEntry::append_wide(rows, q as u32, &h);
                        }
                        if rows.len() != start {
                            rows[start].row_len = u32::try_from(rows.len() - start - 1)
                                .expect("Jet2 row size overflow");
                        }
                    }
                },
            );
            out = if first {
                block
            } else {
                self.record_binary(out, block, value, 1.0, 1.0)
            };
        }
        out
    }

    fn record_jet2_impl<const M: usize, const SYMMETRIC: bool>(
        &mut self,
        inputs: &[TapeVar<f64>; M],
        value: f64,
        terms: impl Iterator<Item = RationalJet2Term<M>>,
    ) -> TapeVar<f64> {
        self.record_jet2_node(inputs, value, |jet, positions, rows, hessian| {
            let width = jet.inputs.len();
            for term in terms {
                for (a, &p) in positions.iter().enumerate() {
                    let Some(p) = p else {
                        continue;
                    };
                    jet.grad[p].add(term.grad[a]);
                    if hessian {
                        let start = rows.len();
                        for (b, &q) in positions.iter().enumerate() {
                            if let Some(q) = q {
                                let paired =
                                    SYMMETRIC && a != b && term.hess[a][b] != term.hess[b][a];
                                let coeff = if paired {
                                    let sym = sym_rational_hess(&term, a, b);
                                    if sym.is_zero() {
                                        continue;
                                    }
                                    jet.hess[p * width + q].add_value(&sym);
                                    term.hess[a][b].scale_exp2(-1)
                                } else {
                                    let coeff = term.hess[a][b];
                                    jet.hess[p * width + q].add(coeff);
                                    if coeff.is_zero() {
                                        continue;
                                    }
                                    coeff
                                };
                                if rows.len() == start {
                                    rows.push(JetHessianEntry {
                                        index: p as u32,
                                        ..JetHessianEntry::ZERO
                                    });
                                }
                                rows.push(JetHessianEntry {
                                    index: q as u32,
                                    row_len: if paired { 2 } else { 0 },
                                    coeff,
                                });
                                if paired {
                                    rows.push(JetHessianEntry {
                                        index: q as u32,
                                        coeff: term.hess[b][a].scale_exp2(-1),
                                        ..JetHessianEntry::ZERO
                                    });
                                }
                            }
                        }
                        if rows.len() != start {
                            rows[start].row_len = u32::try_from(rows.len() - start - 1)
                                .expect("Jet2 row size overflow");
                        }
                    }
                }
            }
        })
    }

    fn record_jet2_node(
        &mut self,
        inputs: &[TapeVar<f64>],
        value: f64,
        contract: impl FnOnce(&mut TapeJet2Node, &[Option<usize>], &mut Vec<JetHessianEntry>, bool),
    ) -> TapeVar<f64> {
        if inputs.iter().all(|x| x.idx == CONST_IDX) {
            return TapeVar::from_f64(value);
        }
        flush_active_fast(self);
        for x in inputs {
            self.check_parent(x);
        }
        // Keep both placeholder weights finite for reflexive derived equality.
        let uid = NEXT_JET2_UID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |uid| {
                (uid < f64::MAX.to_bits()).then_some(uid + 1)
            })
            .expect("Jet2 node identifiers exhausted");
        let (out, hessian) = self.push_op(
            OpRecord {
                lhs: CONST_IDX,
                rhs: CONST_IDX,
                w_lhs: f64::from_bits(JET2_TAG_BITS),
                w_rhs: f64::from_bits(uid),
            },
            value,
            [0.0; 3],
        );
        flush_active_fast(self);
        let address = self.ops.as_ptr() as usize;
        // push_op synchronized the prefix. Do the potentially wide contraction
        // outside the directory lock, and omit Hessians on first-order tapes.
        let mut unique = Vec::new();
        let positions: Vec<_> = (0..inputs.len())
            .map(|a| {
                let idx = inputs[a].idx;
                if idx == CONST_IDX {
                    return None;
                }
                Some(
                    unique
                        .iter()
                        .position(|&input| input == idx)
                        .unwrap_or_else(|| {
                            unique.push(idx);
                            unique.len() - 1
                        }),
                )
            })
            .collect();
        let width = unique.len();
        let mut jet = TapeJet2Node {
            inputs: unique,
            grad: (0..width).map(|_| JetCoeff::default()).collect(),
            hess: (0..if hessian {
                width
                    .checked_mul(width)
                    .expect("Jet2 Hessian size overflow")
            } else {
                0
            })
                .map(|_| JetCoeff::default())
                .collect(),
            rows_head: 0,
            rows_len: 0,
        };
        let mut rows = Vec::new();
        contract(&mut jet, &positions, &mut rows, hessian);
        for coeff in jet.grad.iter_mut().chain(&mut jet.hess) {
            coeff.finish();
        }
        let mut metadata = metadata();
        let id = metadata
            .find(address)
            .unwrap_or_else(|| metadata.create(self.tape_id, address, self.is_active_scope()));
        metadata.add_jet(id, uid, out.idx, &jet, &rows);
        metadata.set_ops(id, &self.ops);
        out
    }

    pub fn record_unary_with_hessian(
        &mut self,
        a: TapeVar<f64>,
        v: f64,
        w: f64,
        h_ll: f64,
    ) -> TapeVar<f64> {
        self.record_with_partials(a, self.constant(0.0), v, [w, 0.0], [h_ll, 0.0, 0.0])
    }
    /// Record local second partials in lhs-lhs, lhs-rhs, rhs-rhs order.
    pub fn record_binary_with_hessian(
        &mut self,
        a: TapeVar<f64>,
        b: TapeVar<f64>,
        v: f64,
        wa: f64,
        wb: f64,
        hessian: [f64; 3],
    ) -> TapeVar<f64> {
        self.record_with_partials(a, b, v, [wa, wb], hessian)
    }
    pub fn add(&mut self, a: TapeVar<f64>, b: TapeVar<f64>) -> TapeVar<f64> {
        self.record_binary(a, b, a.val + b.val, 1.0, 1.0)
    }
    pub fn sub(&mut self, a: TapeVar<f64>, b: TapeVar<f64>) -> TapeVar<f64> {
        self.record_binary(a, b, a.val - b.val, 1.0, -1.0)
    }
    pub fn mul(&mut self, a: TapeVar<f64>, b: TapeVar<f64>) -> TapeVar<f64> {
        self.record_binary_with_hessian(a, b, a.val * b.val, b.val, a.val, [0.0, 1.0, 0.0])
    }
    pub fn div(&mut self, a: TapeVar<f64>, b: TapeVar<f64>) -> TapeVar<f64> {
        self.record_division(a, b, self.hessian_enabled())
    }

    // For a/b with a = k*b + c (or the reverse), adjacent local
    // partials can cancel down to the spread c. Keep them on one scale.
    fn division_cancels(&self, a: TapeVar, b: TapeVar, second: bool) -> bool {
        if a.idx == CONST_IDX || b.idx == CONST_IDX {
            return false;
        }
        let (parent, child) = if a.idx < b.idx { (a, b) } else { (b, a) };
        let Some(op) = self.ops.get(child.idx as usize) else {
            return false;
        };
        let weight = match (op.lhs == parent.idx, op.rhs == parent.idx) {
            (true, false) => op.w_lhs,
            (false, true) => op.w_rhs,
            (true, true) => op.w_lhs + op.w_rhs,
            _ => return false,
        };
        let contribution = parent.val * weight;
        let tolerance = f64::EPSILON.sqrt() * child.val.abs();
        // The mixed terms also cancel at k*x = y in x/(k*x+y), and
        // at par in relative changes of the form (x*y-x)/x.
        (child.val - contribution).abs() <= tolerance
            || (second
                && if b.idx == child.idx {
                    (child.val - 2. * contribution).abs() <= tolerance
                } else {
                    child.val.abs() <= f64::EPSILON.sqrt() * contribution.abs()
                })
    }

    pub(super) fn record_division(
        &mut self,
        a: TapeVar<f64>,
        b: TapeVar<f64>,
        second: bool,
    ) -> TapeVar<f64> {
        if (a.idx != CONST_IDX || b.idx != CONST_IDX)
            && a.val.is_finite()
            && b.val.is_finite()
            && b.val != 0.0
        {
            if a.shares_recorded_node(&b) {
                return self.record_unary(a, 1., 0.);
            }
            if !div_partials_normal(a, b, second) || self.division_cancels(a, b, second) {
                return self.div_wide(a, b);
            }
            if a.val == 0.0 {
                let b2 = b.val * b.val;
                let b3 = b2 * b.val;
                if b2 == 0.0 || b3 == 0.0 {
                    return self.record_binary_with_hessian(
                        a,
                        b,
                        a.val / b.val,
                        1.0 / b.val,
                        0.0,
                        [0.0; 3],
                    );
                }
            }
        }
        let q = a.val / b.val;
        let b2 = b.val * b.val;
        let h_ab = -1.0 / b2;
        let (wb, h_bb) = if q.is_normal() {
            (-q / b.val, -2.0 * q * h_ab)
        } else {
            (-a.val / b2, 2.0 * a.val / (b2 * b.val))
        };
        self.record_binary_with_hessian(a, b, q, 1.0 / b.val, wb, [0.0, h_ab, h_bb])
    }
    #[cold]
    #[inline(never)]
    fn div_wide(&mut self, a: TapeVar<f64>, b: TapeVar<f64>) -> TapeVar<f64> {
        self.record_jet2_terms(&[a, b], a.val / b.val, &div_jet2(a.val, b.val))
    }
    pub fn exp(&mut self, a: TapeVar<f64>) -> TapeVar<f64> {
        let v = a.val.exp();
        self.record_exp(a, v, v)
    }
    pub(super) fn record_exp(&mut self, a: TapeVar, value: f64, slope: f64) -> TapeVar {
        if a.idx != CONST_IDX && !slope.is_normal() && a.val.abs() <= 4096. {
            let w = crate::dual::exp_coefficient(a.val);
            return self.record_jet2_terms(
                &[a],
                value,
                &[Jet2Term {
                    grad: [w],
                    hess: [[w]],
                }],
            );
        }
        self.record_unary_with_hessian(a, value, slope, slope)
    }
    pub fn ln(&mut self, a: TapeVar<f64>) -> TapeVar<f64> {
        if a.idx != CONST_IDX
            && a.val > 0.0
            && a.val.is_finite()
            && !ln_partials_normal(a.val, self.hessian_enabled())
        {
            return self.ln_wide(a);
        }
        self.record_unary_with_hessian(a, a.val.ln(), 1.0 / a.val, -1.0 / (a.val * a.val))
    }
    #[cold]
    #[inline(never)]
    fn ln_wide(&mut self, a: TapeVar<f64>) -> TapeVar<f64> {
        self.record_jet2_terms(&[a], a.val.ln(), &[ln_jet2(a.val)])
    }
    pub fn sin(&mut self, a: TapeVar<f64>) -> TapeVar<f64> {
        self.record_unary_with_hessian(a, a.val.sin(), a.val.cos(), -a.val.sin())
    }
    pub fn try_gradient_from(&self, output: TapeVar<f64>) -> Option<AdjointResult> {
        flush_active_fast(self);
        if !self.contains_var(&output) {
            return None;
        }
        let tagged = output.idx != CONST_IDX
            && depends_on_jet(&self.ops[..=output.idx as usize], 0, |i| {
                i == output.idx as usize
            });
        let nodes = if tagged || optional_state_published() {
            let mut metadata = metadata();
            let address = self.ops.as_ptr() as usize;
            checkpoints().lookup(
                self.tape_id,
                &self.ops[..self.mark.min(self.ops.len())],
                self.ops.capacity() > 0,
                metadata.checkpoint_recovery(self.tape_id, address, &self.ops),
            );
            if tagged {
                metadata.jet_nodes(self.tape_id, &self.ops, self.ops.capacity() > 0)
            } else {
                // Keep metadata synchronized after movement or truncation
                // without materializing a node view for a plain sweep.
                metadata.lookup(
                    self.tape_id,
                    &self.ops,
                    self.ops.capacity() > 0,
                    self.is_active_scope(),
                );
                None
            }
        } else {
            None
        };
        let adjoints = if let Some(nodes) = nodes {
            let mut seeds = vec![0.; self.len()];
            if output.idx != CONST_IDX {
                seeds[output.idx as usize] = 1.;
            }
            rounded_gradient(&self.ops, &nodes.nodes, &seeds)
        } else if let Some(a) = self.plain_gradient_adjoints::<f64>(output) {
            a
        } else {
            self.plain_gradient_adjoints::<ScaledJetCoeff>(output)
                .expect("scaled adjoints cannot lose range")
                .into_iter()
                .map(ScaledJetCoeff::to_f64)
                .collect()
        };
        Some(AdjointResult {
            adjoints,
            output: output.idx,
            tape_id: self.tape_id,
        })
    }

    fn plain_gradient_adjoints<S: SweepScalar>(&self, output: TapeVar<f64>) -> Option<Vec<S>> {
        let mut a = vec![S::default(); self.ops.len()];
        if output.idx != CONST_IDX {
            a[output.idx as usize] = S::seed(1.);
        }
        reverse_block(&self.ops, &mut a, self.ops.len(), 0, S::accumulate)
            .is_none()
            .then_some(a)
    }

    pub fn gradient_from(&self, output: TapeVar<f64>) -> AdjointResult {
        self.try_gradient_from(output)
            .expect("TapeVar output belongs to a different tape or out-of-bounds index")
    }

    /// Evaluate an output and its first- and second-order derivatives using
    /// the single recorded tape.  The second-order local partial buffer must
    /// have been enabled before recording (`enable_hessian` or
    /// `TapeScope::guard_with_hessian`).
    /// Records follow allocation identity across threads without capacity eviction.
    /// Hidden public-Vec moves use bounded foreign-address reuse quarantine.
    /// Inline slabs spill to heap storage when needed; `clear` releases ownership.
    /// Dropping a stopped tape does not notify the metadata directory. Jet Hessians
    /// retain termwise row grouping for IEEE-special outgoing adjoints.
    pub fn value_grad_and_hessian(
        &self,
        out: &TapeVar<f64>,
        vars: &[TapeVar<f64>],
    ) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        flush_active_fast(self);
        assert!(
            self.contains_var(out),
            "TapeVar output belongs to a different tape or out-of-bounds index"
        );
        for var in vars {
            assert!(
                self.contains_var(var),
                "TapeVar variable belongs to a different tape or out-of-bounds index"
            );
        }
        let (hessian_ops, nodes) = {
            let mut metadata = metadata();
            let id = metadata
                .lookup(
                    self.tape_id,
                    &self.ops,
                    self.ops.capacity() > 0,
                    self.is_active_scope(),
                )
                .filter(|&id| metadata.slots.get(id).hessian_enabled)
                .expect("Hessian recording is not enabled on this tape");
            let mut hessian_ops = Vec::with_capacity(self.ops.len());
            let mut chunk = metadata.slots.get(id).hess_head;
            for ops in self.ops.chunks(HESS_CHUNK_CAP) {
                for &(_, hessian) in &metadata.hess.get(chunk)[..ops.len()] {
                    hessian_ops.push(hessian);
                }
                chunk = metadata.hess.next(chunk);
            }
            let nodes = metadata.node_view(id);
            (hessian_ops, nodes)
        };
        if let Some(nodes) = nodes
            && out.idx != CONST_IDX
            && depends_on_jet(&self.ops[..=out.idx as usize], 0, |i| i == out.idx as usize)
        {
            return self.wide_value_grad_and_hessian(out, vars, &hessian_ops, &nodes.nodes);
        }
        self.plain_value_grad_and_hessian::<f64>(out, vars, &hessian_ops)
            .or_else(|| {
                self.plain_value_grad_and_hessian::<ScaledJetCoeff>(out, vars, &hessian_ops)
            })
            .expect("scaled adjoints cannot lose range")
    }

    fn plain_value_grad_and_hessian<S: SweepScalar>(
        &self,
        out: &TapeVar<f64>,
        vars: &[TapeVar<f64>],
        hessian_ops: &[[f64; 3]],
    ) -> Option<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        let len = self.ops.len();
        let bar = self.plain_gradient_adjoints::<S>(*out)?;
        let gradient = vars
            .iter()
            .map(|var| {
                if var.idx == CONST_IDX {
                    0.0
                } else {
                    bar[var.idx as usize].rounded()
                }
            })
            .collect::<Vec<_>>();
        let mut hessian = vec![vec![0.0; vars.len()]; vars.len()];
        let mut dot = vec![S::default(); len];
        let mut dbar = vec![S::default(); len];
        for (col, var) in vars.iter().enumerate() {
            if var.idx == CONST_IDX {
                continue;
            }
            dot.fill(S::default());
            dot[var.idx as usize] = S::seed(1.);
            for (k, op) in self.ops.iter().enumerate() {
                if op.lhs == CONST_IDX && op.rhs == CONST_IDX {
                    continue;
                }
                let dl = if op.lhs == CONST_IDX {
                    S::default()
                } else {
                    dot[op.lhs as usize]
                };
                let dr = if op.rhs == CONST_IDX {
                    S::default()
                } else {
                    dot[op.rhs as usize]
                };
                dot[k] = dot[k].plus(
                    dl.weighted(S::seed(op.w_lhs))?
                        .plus(dr.weighted(S::seed(op.w_rhs))?)?,
                )?;
            }
            dbar.fill(S::default());
            for (k, op) in self.ops.iter().enumerate().rev() {
                let b = bar[k];
                let db = dbar[k];
                if b == S::default() && db == S::default() {
                    continue;
                }
                let local = hessian_ops[k];
                let dl = if op.lhs == CONST_IDX {
                    S::default()
                } else {
                    dot[op.lhs as usize]
                };
                let dr = if op.rhs == CONST_IDX {
                    S::default()
                } else {
                    dot[op.rhs as usize]
                };
                let update = |sum: S, weight, h_l, h_r| {
                    let h_dot = dl
                        .weighted(S::seed(h_l))?
                        .plus(dr.weighted(S::seed(h_r))?)?;
                    sum.plus(db.weighted(S::seed(weight))?.plus(b.weighted(h_dot)?)?)
                };
                if op.lhs != CONST_IDX {
                    let lhs = &mut dbar[op.lhs as usize];
                    *lhs = update(*lhs, op.w_lhs, local[0], local[1])?;
                }
                if op.rhs != CONST_IDX {
                    let rhs = &mut dbar[op.rhs as usize];
                    *rhs = update(*rhs, op.w_rhs, local[1], local[2])?;
                }
            }
            for (row, row_var) in vars.iter().enumerate() {
                if row_var.idx != CONST_IDX {
                    hessian[row][col] = dbar[row_var.idx as usize].rounded();
                }
            }
        }
        Some((out.val, gradient, hessian))
    }
}

mod sweep;
pub(super) use sweep::{rounded_gradient, wide_propagate};

#[derive(Default)]
pub(super) struct JetCoeff {
    pub(super) value: WideVal,
    rational: WideVal,
    pub(super) signs: u8,
}

impl JetCoeff {
    fn add(&mut self, coeff: RationalJetCoeff) {
        if coeff.is_zero() {
            return;
        }
        if coeff.num.hi.is_finite() && coeff.num.lo.is_finite() {
            let value = coeff.num.hi + coeff.num.lo;
            self.signs |= u8::from(value > 0.0) | (u8::from(value < 0.0) << 1);
        }
        let dest = if coeff.denom == 1 {
            &mut self.value
        } else {
            &mut self.rational
        };
        dest.add_rational_coeff(coeff);
    }

    fn finish(&mut self) {
        if !self.rational.is_zero() {
            self.value.add_assign(&core::mem::take(&mut self.rational));
        }
    }

    fn add_value(&mut self, value: &WideVal) {
        let (limbs, special) = value.raw_parts();
        if special == 0.0
            && let Some(&(m, _)) = limbs.first()
        {
            self.signs |= u8::from(m > 0.0) | (u8::from(m < 0.0) << 1);
        }
        let dest = if value.is_dyadic() {
            &mut self.value
        } else {
            &mut self.rational
        };
        dest.add_assign(value);
    }

    fn mul(&self, incoming: &WideVal) -> WideVal {
        if incoming.is_zero() || (self.value.is_zero() && self.signs == 0) {
            return WideVal::default();
        }
        let special = incoming.raw_parts().1;
        if special != 0.0 {
            let coeff_special = self.value.raw_parts().1;
            let signs =
                self.signs | u8::from(coeff_special > 0.0) | (u8::from(coeff_special < 0.0) << 1);
            if special.is_nan() || signs == 0b11 {
                return WideVal::from_f64(f64::NAN);
            }
        }
        incoming.mul_wide(&self.value)
    }
}

pub(super) struct TapeJet2Node {
    pub(super) inputs: Vec<u32>,
    pub(super) grad: Vec<JetCoeff>,
    pub(super) hess: Vec<JetCoeff>,
    pub(super) rows_head: u32,
    pub(super) rows_len: usize,
}

// A header counts the entries in one occurrence row. A multi-part coefficient
// stores its part count on the first entry, retaining original operand order.
#[derive(Copy, Clone)]
struct JetHessianEntry {
    index: u32,
    row_len: u32,
    coeff: RationalJetCoeff,
}

impl JetHessianEntry {
    const ZERO: Self = Self {
        index: 0,
        row_len: 0,
        coeff: RationalJetCoeff::ZERO,
    };
    fn append_wide(row: &mut Vec<Self>, index: u32, h: &WideVal) {
        let (limbs, special) = h.raw_parts();
        let start = row.len();
        let mut push = |c: ScaledJetCoeff| {
            row.push(Self {
                index,
                coeff: c.into(),
                ..Self::ZERO
            })
        };
        if special != 0.0 {
            push(ScaledJetCoeff::from_f64(special));
        } else {
            for &(m, e) in limbs {
                push(ScaledJetCoeff::from_dd_exp2(m, 0.0, e));
            }
            if limbs.len() > 1 {
                row[start].row_len =
                    u32::try_from(limbs.len()).expect("Jet2 coefficient size overflow");
            }
        }
    }
}

pub(super) struct TapeJet2Nodes {
    pub(super) nodes: HashMap<u64, TapeJet2Node>,
}

pub(super) const MAX_BRANCH_SLOTS: usize = 8192;
pub(super) const QUARANTINE_CAP: usize = 512;
const MAX_HESS_CHUNKS: usize = 8192;
const HESS_CHUNK_CAP: usize = 64;
const MAX_JET_NODES: usize = 4096;
const MAX_COEFF_BLOCKS: usize = 16384;
const COEFF_BLOCK_CAP: usize = 32;
const MAX_INDEX_BLOCKS: usize = 256;
const INDEX_BLOCK_CAP: usize = 32;
const MAX_ROW_BLOCKS: usize = 8192;
const ROW_BLOCK_CAP: usize = 32;

#[derive(Copy, Clone)]
pub(super) struct BranchSlot {
    pub(super) address: usize,
    pub(super) detach_gen: u64,
    pub(super) tape_id: u32,
    pub(super) active_scope: bool,
    pub(super) hessian_enabled: bool,
    pub(super) checkpoint_absent: bool,
    addr_next: u32,
    id_next: u32,
    pub(super) ops_len: u32,
    pub(super) last_key: OpKey,
    hess_head: u32,
    hess_tail: u32,
    pub(super) hess_len: usize,
    pub(super) jet_head: u32,
}

impl BranchSlot {
    const EMPTY: Self = Self {
        address: 0,
        detach_gen: 0,
        tape_id: 0,
        active_scope: false,
        hessian_enabled: false,
        checkpoint_absent: false,
        addr_next: 0,
        id_next: 0,
        ops_len: 0,
        last_key: (0, 0, 0, 0),
        hess_head: 0,
        hess_tail: 0,
        hess_len: 0,
        jet_head: 0,
    };
}

impl_indexed_slot!(BranchSlot);

#[derive(Copy, Clone)]
struct JetNodeSlot {
    uid: u64,
    op_idx: u32,
    width: usize,
    hessian: bool,
    inputs_inline: [u32; 16],
    extra_inputs_head: u32,
    coeff_head: u32,
    rows_head: u32,
    rows_len: usize,
}

impl JetNodeSlot {
    const EMPTY: Self = Self {
        uid: 0,
        op_idx: 0,
        width: 0,
        hessian: false,
        inputs_inline: [0; 16],
        extra_inputs_head: 0,
        coeff_head: 0,
        rows_head: 0,
        rows_len: 0,
    };
}

#[derive(Copy, Clone)]
struct StoredCoeff {
    value: CheckpointValue,
    signs: u8,
}

impl StoredCoeff {
    const ZERO: Self = Self {
        value: CheckpointValue::ZERO,
        signs: 0,
    };
}

type HessChunk = [(OpKey, [f64; 3]); HESS_CHUNK_CAP];
const EMPTY_HESS_CHUNK: HessChunk = [((0, 0, 0, 0), [0.0; 3]); HESS_CHUNK_CAP];

pub(super) struct StaticMetadata {
    // Tape IDs increase monotonically. An older empty tape might have been
    // cloned before either branch had an allocation to register.
    pub(super) last_empty_clone: u32,
    pub(super) slots: TwoTierSlab<BranchSlot, MAX_BRANCH_SLOTS>,
    index: QuarantineRing<QUARANTINE_CAP>,
    hess: TwoTierSlab<HessChunk, MAX_HESS_CHUNKS>,
    jets: TwoTierSlab<JetNodeSlot, MAX_JET_NODES>,
    coeffs: TwoTierSlab<[StoredCoeff; COEFF_BLOCK_CAP], MAX_COEFF_BLOCKS>,
    indices: TwoTierSlab<[u32; INDEX_BLOCK_CAP], MAX_INDEX_BLOCKS>,
    rows: TwoTierSlab<[JetHessianEntry; ROW_BLOCK_CAP], MAX_ROW_BLOCKS>,
    limbs: LimbSlab,
}

impl StaticMetadata {
    pub(super) const NEW: Self = Self {
        last_empty_clone: 0,
        slots: TwoTierSlab::new(),
        index: QuarantineRing::NEW,
        hess: TwoTierSlab::new(),
        jets: TwoTierSlab::new(),
        coeffs: TwoTierSlab::new(),
        indices: TwoTierSlab::new(),
        rows: TwoTierSlab::new(),
        limbs: TwoTierSlab::new(),
    };

    pub(super) fn find(&self, address: usize) -> Option<u32> {
        self.index.find(&self.slots, address)
    }

    pub(super) fn relocate_active_buffer(
        &mut self,
        tape_id: u32,
        previous: usize,
        ops: &[OpRecord<f64>],
    ) {
        let address = ops.as_ptr() as usize;
        let occupant = self.find(address);
        if ops.is_empty()
            && previous == 0
            && tape_id <= self.last_empty_clone
            && occupant.is_none_or(|id| self.slots.get(id).tape_id != tape_id)
        {
            // The active branch reserved its first allocation inside with_active.
            self.recycle_address(tape_id, address);
            self.create_empty_owner(tape_id, address, true);
            return;
        }
        if let Some(source) = self.index.previous_owner(&self.slots, tape_id, previous)
            && self.slots.get(source).active_scope
            && occupant.is_none_or(|id| self.slots.get(id).tape_id != tape_id)
            && self.displaced_clear_match(source, ops)
        {
            // Restore the owner before detaching another slot can evict it.
            let seed = (!self.slots.get(source).checkpoint_absent).then_some(previous);
            self.relocate(source, address);
            if let Some(id) = occupant {
                self.detach_foreign(id);
            }
            checkpoints().relocate_active(tape_id, seed, address);
        }
    }

    pub(super) fn checkpoint_recovery(
        &self,
        tape_id: u32,
        address: usize,
        ops: &[OpRecord<f64>],
    ) -> bool {
        // A known clone without a checkpoint must not consume a sibling's seed.
        if let Some(id) = self.find(address)
            && self.slots.get(id).tape_id == tape_id
        {
            return !self.slots.get(id).checkpoint_absent;
        }
        let mut exact = self
            .id_chain(tape_id)
            .filter(|&id| self.displaced_clear_match(id, ops));
        if let Some(id) = exact.next() {
            return !self.slots.get(id).checkpoint_absent
                || exact.any(|id| !self.slots.get(id).checkpoint_absent);
        }
        let mut compatible = self
            .id_chain(tape_id)
            .filter(|&id| self.compatible(id, ops));
        if let Some(id) = compatible.next() {
            return !self.slots.get(id).checkpoint_absent
                || compatible.any(|id| !self.slots.get(id).checkpoint_absent);
        }
        self.id_chain(tape_id).next().is_none()
    }

    pub(super) fn id_chain(&self, tape_id: u32) -> impl Iterator<Item = u32> + '_ {
        self.index.id_chain(&self.slots, tape_id)
    }

    fn release_node(&mut self, id: u32) {
        let node = *self.jets.get(id);
        let mut block = node.coeff_head;
        while block != 0 {
            let next = self.coeffs.next(block);
            for coeff in *self.coeffs.get(block) {
                self.limbs.free_chain(coeff.value.head);
            }
            self.coeffs.free(block);
            block = next;
        }
        self.indices.free_chain(node.extra_inputs_head);
        self.rows.free_chain(node.rows_head);
        self.jets.free(id);
    }

    pub(super) fn release(&mut self, id: u32) {
        let slot = *self.slots.get(id);
        if slot.address != 0 {
            self.index.remove_address(&mut self.slots, id);
        }
        self.index.remove_id(&mut self.slots, id);
        self.hess.free_chain(slot.hess_head);
        let mut node = slot.jet_head;
        while node != 0 {
            let next = self.jets.next(node);
            self.release_node(node);
            node = next;
        }
        self.slots.free(id);
    }

    pub(super) fn detach_foreign(&mut self, id: u32) {
        if let Some(ev_id) = self.index.detach_foreign(&mut self.slots, id) {
            self.release(ev_id);
        }
    }

    pub(super) fn recycle_address(&mut self, owner_tape_id: u32, address: usize) {
        // A rewound first-order prefix can own a checkpoint without a branch slot.
        checkpoints().clear_address_for(owner_tape_id, address);
        if let Some(id) = self.find(address) {
            if self.slots.get(id).tape_id == owner_tape_id {
                self.release(id);
            } else {
                self.detach_foreign(id);
            }
        }
    }

    pub(super) fn create(&mut self, tape_id: u32, address: usize, active_scope: bool) -> u32 {
        let id = self.slots.allocate(BranchSlot {
            tape_id,
            address,
            active_scope,
            ..BranchSlot::EMPTY
        });
        self.index.insert_id(&mut self.slots, id);
        self.index.insert_address(&mut self.slots, id);
        id
    }

    pub(super) fn create_empty_owner(
        &mut self,
        tape_id: u32,
        address: usize,
        active_scope: bool,
    ) -> u32 {
        let id = self.create(tape_id, address, active_scope);
        self.slots.get_mut(id).checkpoint_absent = true;
        id
    }

    pub(super) fn set_ops(&mut self, id: u32, ops: &[OpRecord<f64>]) {
        let slot = self.slots.get_mut(id);
        slot.ops_len = ops.len() as u32;
        slot.last_key = ops.last().map_or((0, 0, 0, 0), OpRecord::key);
    }

    pub(super) fn copy_slot(&mut self, source: u32, address: usize, active_scope: bool) -> u32 {
        let slot = *self.slots.get(source);
        let id = self.create(slot.tape_id, address, active_scope);
        let (hess_head, hess_tail) = self.hess.copy_chain(slot.hess_head);
        let mut jet_head = 0;
        let mut tail = 0;
        let mut node_id = slot.jet_head;
        while node_id != 0 {
            let mut node = *self.jets.get(node_id);
            node.coeff_head = self.coeffs.copy_chain(node.coeff_head).0;
            let mut block = node.coeff_head;
            while block != 0 {
                for coeff in self.coeffs.get_mut(block) {
                    coeff.value = coeff.value.copy(&mut self.limbs);
                }
                block = self.coeffs.next(block);
            }
            node.extra_inputs_head = self.indices.copy_chain(node.extra_inputs_head).0;
            node.rows_head = self.rows.copy_chain(node.rows_head).0;
            let copy = self.jets.allocate(node);
            if tail == 0 {
                jet_head = copy;
            } else {
                self.jets.link(tail, copy);
            }
            tail = copy;
            node_id = self.jets.next(node_id);
        }
        let dest = self.slots.get_mut(id);
        dest.ops_len = slot.ops_len;
        dest.last_key = slot.last_key;
        dest.hessian_enabled = slot.hessian_enabled;
        dest.checkpoint_absent = slot.checkpoint_absent;
        dest.hess_len = slot.hess_len;
        dest.hess_head = hess_head;
        dest.hess_tail = hess_tail;
        dest.jet_head = jet_head;
        id
    }

    pub(super) fn hessian_entries(&self, id: u32) -> impl Iterator<Item = &(OpKey, [f64; 3])> {
        let slot = self.slots.get(id);
        self.hess
            .chain(slot.hess_head)
            .flat_map(|chunk| self.hess.get(chunk).iter())
            .take(slot.hess_len)
    }

    pub(super) fn compatible(&self, id: u32, ops: &[OpRecord<f64>]) -> bool {
        let slot = self.slots.get(id);
        if slot.hessian_enabled {
            if slot.hess_len < ops.len() {
                return false;
            }
            let mut chunk = slot.hess_head;
            for ops in ops.chunks(HESS_CHUNK_CAP) {
                let entries = self.hess.get(chunk);
                for (i, op) in ops.iter().enumerate() {
                    if entries[i].0 != op.key() {
                        return false;
                    }
                }
                chunk = self.hess.next(chunk);
            }
        }
        if slot.jet_head == 0 {
            return ops.iter().all(|op| {
                op.lhs != CONST_IDX || op.rhs != CONST_IDX || op.w_lhs.to_bits() != JET2_TAG_BITS
            });
        }
        let mut node = slot.jet_head;
        while node != 0 && self.jets.get(node).op_idx as usize >= ops.len() {
            node = self.jets.next(node);
        }
        for (i, op) in ops.iter().enumerate().rev() {
            let uid = if node != 0 && self.jets.get(node).op_idx as usize == i {
                let uid = self.jets.get(node).uid;
                node = self.jets.next(node);
                Some(uid)
            } else {
                None
            };
            if op.jet_uid() != uid {
                return false;
            }
        }
        node == 0
    }

    pub(super) fn displaced_clear_match(&self, id: u32, ops: &[OpRecord<f64>]) -> bool {
        let slot = self.slots.get(id);
        slot.ops_len as usize == ops.len()
            && slot.last_key == prefix_last_key(ops)
            && self.compatible(id, ops)
    }

    // Hessians can be enabled only on an input-only prefix.
    pub(super) fn undo_hessian_enable(&mut self, id: u32) {
        self.truncate_hessians(id, 0);
        self.slots.get_mut(id).hessian_enabled = false;
    }

    fn truncate_hessians(&mut self, id: u32, len: usize) {
        let slot = *self.slots.get(id);
        if len >= slot.hess_len {
            return;
        }
        let retained = len.div_ceil(HESS_CHUNK_CAP);
        let tail = self
            .hess
            .chain(slot.hess_head)
            .take(retained)
            .last()
            .unwrap_or(0);
        let removed = if tail == 0 {
            slot.hess_head
        } else {
            self.hess.next(tail)
        };
        self.hess.free_chain(removed);
        if tail != 0 {
            self.hess.link(tail, 0);
        }
        let slot = self.slots.get_mut(id);
        slot.hess_len = len;
        slot.hess_tail = tail;
        if tail == 0 {
            slot.hess_head = 0;
        }
    }

    fn sync_slot(&mut self, id: u32, ops: &[OpRecord<f64>]) -> Option<u32> {
        self.truncate_hessians(id, ops.len());
        let mut node = self.slots.get(id).jet_head;
        let had_jets = node != 0;
        let mut previous = 0;
        while node != 0 {
            let next = self.jets.next(node);
            let record = self.jets.get(node);
            if ops.get(record.op_idx as usize).and_then(OpRecord::jet_uid) != Some(record.uid) {
                if previous == 0 {
                    self.slots.get_mut(id).jet_head = next;
                } else {
                    self.jets.link(previous, next);
                }
                self.release_node(node);
            } else {
                previous = node;
            }
            node = next;
        }
        let slot = self.slots.get(id);
        if !slot.hessian_enabled && slot.jet_head == 0 && had_jets {
            let checkpoints = checkpoints();
            let pending = checkpoints
                .find(slot.address)
                .is_some_and(|id| checkpoints.slots.get(id).tape_id == slot.tape_id);
            if !pending
                && slot.tape_id > self.last_empty_clone
                && !self.id_chain(slot.tape_id).any(|other| other != id)
            {
                self.release(id);
                return None;
            }
            self.slots.get_mut(id).checkpoint_absent = !pending;
        }
        // Retain prefix ownership so clearing one clone cannot release another.
        self.set_ops(id, ops);
        Some(id)
    }

    // A new empty branch can reserve its public Vec before the first
    // append. Prefer empty owners over a sibling with additional nodes.
    pub(super) fn needs_empty_owner(&self, tape_id: u32) -> bool {
        tape_id <= self.last_empty_clone
            || self
                .id_chain(tape_id)
                .any(|id| self.slots.get(id).ops_len == 0)
    }

    pub(super) fn lookup(
        &mut self,
        tape_id: u32,
        ops: &[OpRecord<f64>],
        has_alloc: bool,
        active_scope: bool,
    ) -> Option<u32> {
        if !has_alloc {
            return None;
        }
        let address = ops.as_ptr() as usize;
        if let Some(id) = self.find(address) {
            if self.slots.get(id).tape_id == tape_id && self.compatible(id, ops) {
                self.slots.get_mut(id).active_scope |= active_scope;
                return self.sync_slot(id, ops);
            }
            if self.slots.get(id).tape_id != tape_id {
                self.detach_foreign(id);
            } else {
                self.release(id);
            }
        }
        // Public Vec reserve/replacement can hide the allocation transition.
        // Keep the source: it might belong to a still-live, independent clone.
        let mut source = None;
        let empty = ops.is_empty() && self.needs_empty_owner(tape_id);
        for id in self.id_chain(tape_id) {
            let slot = self.slots.get(id);
            if empty && slot.ops_len != 0 {
                continue;
            }
            if self.compatible(id, ops) {
                if let Some(other) = source {
                    assert!(
                        self.slots.get(other).hessian_enabled == slot.hessian_enabled
                            && self
                                .hessian_entries(other)
                                .zip(self.hessian_entries(id))
                                .take(ops.len())
                                .all(|((_, a), (_, b))| a.map(f64::to_bits) == b.map(f64::to_bits)),
                        "Ambiguous Hessian records after replacing public tape operations"
                    );
                } else {
                    source = Some(id);
                }
            }
        }
        let id = self.copy_slot(source?, address, active_scope);
        self.sync_slot(id, ops)
    }

    pub(super) fn relocate(&mut self, id: u32, address: usize) {
        self.slots.get_mut(id).detach_gen = 0;
        if self.slots.get(id).address != 0 {
            self.index.remove_address(&mut self.slots, id);
        }
        self.slots.get_mut(id).address = address;
        self.index.insert_address(&mut self.slots, id);
    }

    pub(super) fn push_hessian(&mut self, id: u32, key: OpKey, hessian: [f64; 3]) {
        self.push_hessian_slice(id, &[(key, hessian)]);
    }

    pub(super) fn push_hessian_slice(&mut self, id: u32, mut entries: &[(OpKey, [f64; 3])]) {
        while !entries.is_empty() {
            let offset = self.slots.get(id).hess_len % HESS_CHUNK_CAP;
            if offset == 0 {
                let chunk = self.hess.allocate(EMPTY_HESS_CHUNK);
                let slot = self.slots.get_mut(id);
                if slot.hess_tail == 0 {
                    slot.hess_head = chunk;
                } else {
                    self.hess.link(slot.hess_tail, chunk);
                }
                slot.hess_tail = chunk;
            }
            let count = entries.len().min(HESS_CHUNK_CAP - offset);
            let slot = self.slots.get_mut(id);
            self.hess.get_mut(slot.hess_tail)[offset..offset + count]
                .copy_from_slice(&entries[..count]);
            slot.hess_len += count;
            entries = &entries[count..];
        }
    }

    fn add_jet(
        &mut self,
        id: u32,
        uid: u64,
        op_idx: u32,
        jet: &TapeJet2Node,
        rows: &[JetHessianEntry],
    ) {
        let mut node = JetNodeSlot {
            uid,
            op_idx,
            width: jet.inputs.len(),
            hessian: !jet.hess.is_empty(),
            rows_len: rows.len(),
            ..JetNodeSlot::EMPTY
        };
        for (dest, &input) in node.inputs_inline.iter_mut().zip(&jet.inputs) {
            *dest = input;
        }
        let mut tail = 0;
        for chunk in jet
            .inputs
            .get(16..)
            .unwrap_or_default()
            .chunks(INDEX_BLOCK_CAP)
        {
            let mut block = [0; INDEX_BLOCK_CAP];
            block[..chunk.len()].copy_from_slice(chunk);
            let next = self.indices.allocate(block);
            if tail == 0 {
                node.extra_inputs_head = next;
            } else {
                self.indices.link(tail, next);
            }
            tail = next;
        }
        tail = 0;
        for (i, coeff) in jet.grad.iter().chain(&jet.hess).enumerate() {
            if i.is_multiple_of(COEFF_BLOCK_CAP) {
                let next = self.coeffs.allocate([StoredCoeff::ZERO; COEFF_BLOCK_CAP]);
                if tail == 0 {
                    node.coeff_head = next;
                } else {
                    self.coeffs.link(tail, next);
                }
                tail = next;
            }
            self.coeffs.get_mut(tail)[i % COEFF_BLOCK_CAP] = StoredCoeff {
                value: CheckpointValue::from_wide(&coeff.value, &mut self.limbs),
                signs: coeff.signs,
            };
        }
        tail = 0;
        for chunk in rows.chunks(ROW_BLOCK_CAP) {
            let mut block = [JetHessianEntry::ZERO; ROW_BLOCK_CAP];
            block[..chunk.len()].copy_from_slice(chunk);
            let next = self.rows.allocate(block);
            if tail == 0 {
                node.rows_head = next;
            } else {
                self.rows.link(tail, next);
            }
            tail = next;
        }
        let node = self.jets.allocate(node);
        self.jets.link(node, self.slots.get(id).jet_head);
        self.slots.get_mut(id).jet_head = node;
    }

    fn node_view(&self, id: u32) -> Option<TapeJet2Nodes> {
        let head = self.slots.get(id).jet_head;
        if head == 0 {
            return None;
        }
        let mut nodes = HashMap::new();
        for id in self.jets.chain(head) {
            let node = self.jets.get(id);
            let width = node.width;
            let mut inputs = node.inputs_inline[..width.min(16)].to_vec();
            inputs.extend(
                self.indices
                    .chain(node.extra_inputs_head)
                    .flat_map(|id| self.indices.get(id).iter().copied())
                    .take(width.saturating_sub(16)),
            );
            let mut coeffs = self
                .coeffs
                .chain(node.coeff_head)
                .flat_map(|id| self.coeffs.get(id).iter())
                .map(|coeff| JetCoeff {
                    value: coeff.value.to_wide(&self.limbs),
                    signs: coeff.signs,
                    ..JetCoeff::default()
                });
            let grad = coeffs.by_ref().take(width).collect();
            let hess = coeffs
                .take(if node.hessian { width * width } else { 0 })
                .collect();
            nodes.insert(
                node.uid,
                TapeJet2Node {
                    inputs,
                    grad,
                    hess,
                    rows_head: node.rows_head,
                    rows_len: node.rows_len,
                },
            );
        }
        Some(TapeJet2Nodes { nodes })
    }

    pub(super) fn jet_nodes(
        &mut self,
        tape_id: u32,
        ops: &[OpRecord<f64>],
        has_alloc: bool,
    ) -> Option<TapeJet2Nodes> {
        let slot = self.lookup(tape_id, ops, has_alloc, false);
        assert!(
            slot.is_some() || ops.iter().all(|op| op.jet_uid().is_none()),
            "Jet2 records are not available for tape operations"
        );
        self.node_view(slot?)
    }

    pub(super) fn finish(&mut self, tape: &ArenaTape) {
        let fast = ActiveFastState::take_for(tape).map(|mut state| {
            let matches = state.matches(tape);
            let id = state.flush(self);
            (matches, id)
        });
        let id = if let Some((true, id)) = fast {
            id
        } else {
            self.lookup(tape.tape_id, &tape.ops, tape.ops.capacity() > 0, false)
        };
        if let Some(id) = id {
            self.slots.get_mut(id).active_scope = false;
        }
    }
}

static METADATA: Mutex<StaticMetadata> = Mutex::new(StaticMetadata::NEW);

pub(super) fn metadata() -> MutexGuard<'static, StaticMetadata> {
    OPTIONAL_STATE_PUBLISHED.store(true, Ordering::Release);
    #[cfg(test)]
    DIRECTORY_LOCKS.fetch_add(1, Ordering::Release);
    // Expected validation panics must not disable unrelated tapes/threads.
    METADATA
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
