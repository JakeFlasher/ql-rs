use crate::scalar::{
    Jet2Term, RationalJet2Term, RationalJetCoeff, Real, ScaledJetCoeff, WideVal, sym_rational_hess,
};
use std::any::TypeId;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

pub const CONST_IDX: u32 = u32::MAX;
static NEXT_TAPE_ID: AtomicU32 = AtomicU32::new(1);
static NEXT_JET2_UID: AtomicU64 = AtomicU64::new(1);
// A finite normal tag keeps OpRecord/ArenaTape equality reflexive.
const JET2_TAG_BITS: u64 = 0x3ff0_4a45_5432_0000;

// Monotone: once an optional owner or clone can exist, every uncertain
// lifecycle uses the directories for the remainder of the process. Publication
// precedes locking/creating/copying state, so there is no transient-zero window.
static OPTIONAL_STATE_PUBLISHED: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static DIRECTORY_LOCKS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn optional_state_published() -> bool {
    OPTIONAL_STATE_PUBLISHED.load(Ordering::Acquire)
}

fn allocate_tape_id(next: &AtomicU32) -> Result<u32, &'static str> {
    next.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| "tape ID space exhausted")
}

fn fresh_tape_id() -> u32 {
    allocate_tape_id(&NEXT_TAPE_ID).expect("tape ID space exhausted")
}

// Erase only the lifetime bound on a zero-sized type probe, not on any T value.
// Unlike type_name or layout checks, TypeId distinguishes even same-layout types.
#[inline(always)]
fn scalar_is_f64<T>() -> bool {
    trait ScalarType {
        fn is_f64(&self) -> bool
        where
            Self: 'static;
    }
    impl<T> ScalarType for PhantomData<T> {
        fn is_f64(&self) -> bool
        where
            Self: 'static,
        {
            TypeId::of::<Self>() == TypeId::of::<PhantomData<f64>>()
        }
    }
    let marker = PhantomData::<T>;
    let probe: &dyn ScalarType = &marker;
    // SAFETY: the probe contains no borrowed data and the call only queries type
    // identity. Erasing lifetimes cannot turn any other type into primitive f64.
    let probe: &(dyn ScalarType + 'static) = unsafe { std::mem::transmute(probe) };
    probe.is_f64()
}

#[inline(always)]
fn f64_ops<T: Copy>(ops: &[OpRecord<T>]) -> Option<&[OpRecord<f64>]> {
    if !scalar_is_f64::<T>() {
        return None;
    }
    // SAFETY: T is exactly f64 (not merely layout-compatible). The shared slice
    // retains its allocation, element count, alignment and original lifetime.
    Some(unsafe { std::slice::from_raw_parts(ops.as_ptr().cast(), ops.len()) })
}

#[inline(always)]
fn f64_adjoints<T>(adjoints: &mut [T]) -> Option<&mut [f64]> {
    if !scalar_is_f64::<T>() {
        return None;
    }
    // SAFETY: T is exactly f64. The exclusive borrow and slice bounds are retained.
    Some(unsafe { std::slice::from_raw_parts_mut(adjoints.as_mut_ptr().cast(), adjoints.len()) })
}
#[derive(Copy, Clone, Debug, Default)]
pub struct TapeVar<T: Copy = f64> {
    pub val: T,
    pub idx: u32,
    pub tape_id: u32,
}
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OpRecord<T: Copy> {
    pub lhs: u32,
    pub rhs: u32,
    pub w_lhs: T,
    pub w_rhs: T,
}
impl OpRecord<f64> {
    #[inline(always)]
    fn jet_uid(&self) -> Option<u64> {
        (self.lhs == CONST_IDX && self.rhs == CONST_IDX && self.w_lhs.to_bits() == JET2_TAG_BITS)
            .then(|| self.w_rhs.to_bits())
    }

    #[inline(always)]
    fn key(&self) -> OpKey {
        (
            self.lhs,
            self.rhs,
            self.w_lhs.to_bits(),
            self.w_rhs.to_bits(),
        )
    }
}

/// Analytic second-order local partials for one recorded operation.  This is
/// kept in a separate, opt-in buffer so first-order tapes retain their exact
/// `OpRecord` layout and allocation footprint.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OpHessianRecord<T: Copy> {
    pub val_out: T,
    pub h_ll: T,
    pub h_lr: T,
    pub h_rr: T,
}
#[derive(Debug, Clone, PartialEq)]
pub struct AdjointResult {
    pub adjoints: Vec<f64>,
    pub output: u32,
    pub tape_id: u32,
}
impl AdjointResult {
    pub fn gradient(&self, var: TapeVar<f64>) -> f64 {
        assert!(
            var.idx == CONST_IDX || var.tape_id == self.tape_id,
            "cross-tape variable"
        );
        if var.idx == CONST_IDX {
            0.0
        } else {
            self.adjoints.get(var.idx as usize).copied().unwrap_or(0.0)
        }
    }
    pub fn try_gradient(&self, var: TapeVar<f64>) -> Result<f64, &'static str> {
        if var.idx != CONST_IDX && var.tape_id != self.tape_id {
            return Err("cross-tape variable");
        }
        Ok(if var.idx == CONST_IDX {
            0.0
        } else {
            self.adjoints.get(var.idx as usize).copied().unwrap_or(0.0)
        })
    }
    pub fn get(&self, i: usize) -> f64 {
        self.adjoints.get(i).copied().unwrap_or(0.0)
    }
}

#[derive(Debug, PartialEq)]
pub struct ArenaTape<T: Copy = f64> {
    pub ops: Vec<OpRecord<T>>,
    pub mark: usize,
    pub active: bool,
    pub tape_id: u32,
}
impl<T: Copy> ArenaTape<T> {
    fn is_active_scope(&self) -> bool {
        ACTIVE_TAPE.with(|address| address.get() == self as *const Self as usize)
    }
}
impl<T: Copy> Clone for ArenaTape<T> {
    fn clone(&self) -> Self {
        OPTIONAL_STATE_PUBLISHED.store(true, Ordering::Release);
        flush_active_fast(self);
        let mut ops = self.ops.clone();
        if let Some(source) = f64_ops(&self.ops) {
            let mut metadata = metadata();
            let source_addr = self.ops.as_ptr() as usize;
            let recover = metadata.checkpoint_recovery(self.tape_id, source_addr, source);
            let prefix = &source[..self.mark.min(source.len())];
            let checkpoint = {
                let mut checkpoints = checkpoints();
                // A clone allocation may reuse the source's pre-reserve address.
                // Recover that proven-dead occupant before recycling the destination.
                if recover
                    && self.ops.capacity() > 0
                    && ops.capacity() > 0
                    && checkpoints
                        .find_owned(self.tape_id, source.as_ptr() as usize, true)
                        .is_none()
                    && let Some(id) = checkpoints.find(ops.as_ptr() as usize)
                    && {
                        let slot = checkpoints.slots.get(id);
                        slot.tape_id == self.tape_id
                            && slot.boundary == prefix.len()
                            && slot.last_key == prefix_last_key(prefix)
                    }
                {
                    checkpoints.relocate_slot(id, source.as_ptr() as usize);
                }
                checkpoints.lookup(self.tape_id, prefix, self.ops.capacity() > 0, recover)
            };
            let branch = metadata.lookup(self.tape_id, source, self.ops.capacity() > 0, false);
            if self.ops.capacity() > 0 || branch.is_some() || checkpoint.is_some() {
                let source_branch = branch.or_else(|| {
                    (self.ops.capacity() > 0).then(|| {
                        // Plain prefixes also need distinct owners before either branch grows.
                        let id = metadata.create(self.tape_id, source_addr, self.is_active_scope());
                        metadata.slots.get_mut(id).checkpoint_absent = checkpoint.is_none();
                        metadata.set_ops(id, source);
                        id
                    })
                });
                if ops.capacity() == 0 {
                    ops.reserve(1);
                }
                let address = ops.as_ptr() as usize;
                metadata.recycle_address(self.tape_id, address);
                if let Some(id) = source_branch {
                    let copy = metadata.copy_slot(id, address, false);
                    metadata.slots.get_mut(copy).checkpoint_absent = checkpoint.is_none();
                }
                if let Some(id) = checkpoint {
                    checkpoints().copy_slot(id, address);
                }
            }
        }
        Self {
            ops,
            mark: self.mark,
            active: self.active,
            tape_id: self.tape_id,
        }
    }
}
impl<T> Default for ArenaTape<T>
where
    T: Copy + Default + PartialEq,
{
    fn default() -> Self {
        Self::new()
    }
}
impl<T> ArenaTape<T>
where
    T: Copy + Default + PartialEq,
{
    pub fn new() -> Self {
        Self::try_new().expect("tape ID space exhausted")
    }
    /// Allocate a tape without wrapping or reusing a previous identity.
    pub fn try_new() -> Result<Self, &'static str> {
        let tape_id = allocate_tape_id(&NEXT_TAPE_ID)?;
        Ok(Self {
            ops: Vec::new(),
            mark: 0,
            active: true,
            tape_id,
        })
    }
    pub fn with_capacity(n: usize) -> Self {
        let mut x = Self::new();
        x.ops.reserve(n);
        x
    }
    pub fn len(&self) -> usize {
        self.ops.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
    pub fn mark(&self) -> usize {
        self.mark
    }
    pub fn set_mark(&mut self) {
        flush_active_fast(self);
        if optional_state_published()
            && let Some(ops) = f64_ops(&self.ops)
        {
            let mut metadata = metadata();
            let address = self.ops.as_ptr() as usize;
            let mut checkpoints = checkpoints();
            checkpoints.lookup(
                self.tape_id,
                &ops[..self.mark.min(ops.len())],
                self.ops.capacity() > 0,
                metadata.checkpoint_recovery(self.tape_id, address, ops),
            );
            checkpoints.clear(self.tape_id, address, self.ops.capacity() > 0);
            if let Some(id) = metadata.find(address)
                && metadata.slots.get(id).tape_id == self.tape_id
            {
                metadata.slots.get_mut(id).checkpoint_absent = true;
            }
        }
        self.mark = self.ops.len();
    }
    pub fn rewind_to_mark(&mut self) {
        self.truncate_to(self.mark, self.mark);
    }
    /// Restore an operation checkpoint, including any second-order records.
    pub fn truncate_to(&mut self, len: usize, mark: usize) {
        flush_active_fast(self);
        self.ops.truncate(len);
        self.mark = mark;
        if optional_state_published()
            && let Some(ops) = f64_ops(&self.ops)
        {
            let mut metadata = metadata();
            let address = self.ops.as_ptr() as usize;
            checkpoints().rewind(
                self.tape_id,
                address,
                ops,
                self.ops.capacity() > 0,
                metadata.checkpoint_recovery(self.tape_id, address, ops),
                ops.len(),
            );
            metadata.lookup(
                self.tape_id,
                ops,
                self.ops.capacity() > 0,
                self.is_active_scope(),
            );
        }
    }
    /// Clear the tape and release its optional derivative buffers.
    pub fn clear(&mut self) {
        flush_active_fast(self);
        if self.is_active_scope() {
            SECOND_ORDER_DEMAND.with(|d| d.set(false));
        }
        if optional_state_published()
            && let Some(ops) = f64_ops(&self.ops)
        {
            let address = self.ops.as_ptr() as usize;
            let has_alloc = self.ops.capacity() > 0;
            let mut metadata = metadata();
            let mut checkpoints = checkpoints();
            let owned = metadata.find(address).filter(|&id| {
                if !has_alloc {
                    false
                } else if metadata.slots.get(id).tape_id == self.tape_id {
                    true
                } else {
                    metadata.detach_foreign(id);
                    false
                }
            });
            let displaced_id = if has_alloc && owned.is_none() {
                let mut matching = metadata
                    .id_chain(self.tape_id)
                    .filter(|&id| metadata.displaced_clear_match(id, ops));
                let first = matching.next();
                first.filter(|_| matching.next().is_none())
            } else {
                None
            };
            let recover = has_alloc
                && owned.or(displaced_id).map_or_else(
                    || metadata.id_chain(self.tape_id).next().is_none(),
                    |id| !metadata.slots.get(id).checkpoint_absent,
                );
            checkpoints.lookup(
                self.tape_id,
                &ops[..self.mark.min(ops.len())],
                has_alloc,
                recover,
            );
            if let Some(id) = owned.or(displaced_id) {
                metadata.release(id);
            }
            if metadata
                .id_chain(self.tape_id)
                .all(|id| metadata.slots.get(id).address == 0)
            {
                loop {
                    let id = metadata.id_chain(self.tape_id).next();
                    let Some(id) = id else { break };
                    metadata.release(id);
                }
            }
            checkpoints.clear(self.tape_id, address, has_alloc);
            if metadata.id_chain(self.tape_id).next().is_none() {
                checkpoints.clear_id(self.tape_id);
            } else {
                self.tape_id = fresh_tape_id();
            }
        }
        self.ops = Vec::new();
        self.mark = 0;
    }
    pub fn hessian_enabled(&self) -> bool {
        if !optional_state_published() {
            return false;
        }
        flush_active_fast(self);
        let Some(ops) = f64_ops(&self.ops) else {
            return false;
        };
        let mut metadata = metadata();
        metadata
            .lookup(
                self.tape_id,
                ops,
                self.ops.capacity() > 0,
                self.is_active_scope(),
            )
            .is_some_and(|id| metadata.slots.get(id).hessian_enabled)
    }
    pub fn variable(&mut self, v: T) -> TapeVar<T> {
        self.input(v)
    }
    pub fn input(&mut self, v: T) -> TapeVar<T> {
        self.push_op(
            OpRecord {
                lhs: CONST_IDX,
                rhs: CONST_IDX,
                w_lhs: T::default(),
                w_rhs: T::default(),
            },
            v,
            [0.0; 3],
        )
        .0
    }
    pub fn constant(&self, v: T) -> TapeVar<T> {
        TapeVar {
            val: v,
            idx: CONST_IDX,
            tape_id: self.tape_id,
        }
    }
    /// Record a local operation with zero second partial.
    pub fn record_unary(&mut self, a: TapeVar<T>, v: T, w: T) -> TapeVar<T> {
        self.record_with_partials(
            a,
            self.constant(T::default()),
            v,
            [w, T::default()],
            [0.0; 3],
        )
    }
    /// Record a local operation with zero second partials.
    pub fn record_binary(
        &mut self,
        a: TapeVar<T>,
        b: TapeVar<T>,
        v: T,
        wa: T,
        wb: T,
    ) -> TapeVar<T> {
        self.record_with_partials(a, b, v, [wa, wb], [0.0; 3])
    }
    fn record_with_partials(
        &mut self,
        a: TapeVar<T>,
        b: TapeVar<T>,
        v: T,
        weights: [T; 2],
        hessian: [f64; 3],
    ) -> TapeVar<T> {
        assert!(
            (a.idx == CONST_IDX || a.tape_id == self.tape_id)
                && (b.idx == CONST_IDX || b.tape_id == self.tape_id),
            "TapeVar belongs to a different tape"
        );
        self.push_op(
            OpRecord {
                lhs: a.idx,
                rhs: b.idx,
                w_lhs: weights[0],
                w_rhs: weights[1],
            },
            v,
            hessian,
        )
        .0
    }
    fn push_op(&mut self, op: OpRecord<T>, v: T, hessian: [f64; 3]) -> (TapeVar<T>, bool) {
        assert!(
            self.ops.len() < CONST_IDX as usize,
            "tape operation index space exhausted"
        );
        let idx = self.ops.len() as u32;
        let mut hessian_enabled = false;
        let had_alloc = self.ops.capacity() > 0;
        let old_address = if had_alloc {
            self.ops.as_ptr() as usize
        } else {
            0
        };
        if scalar_is_f64::<T>() && had_alloc && self.ops.len() < self.ops.capacity() {
            let fast = ACTIVE_FAST.with(|fast| {
                let mut state = fast.borrow_mut();
                if !state.matches(self) {
                    return None;
                }
                // Capacity was checked before pushing: allocation identity cannot change.
                self.ops.push(op);
                let key = f64_ops(&self.ops).unwrap()[idx as usize].key();
                if state.hessian_enabled {
                    state.staged_hess.push((key, hessian));
                }
                state.ops_len = self.ops.len();
                state.last_key = key;
                Some(state.hessian_enabled)
            });
            if let Some(hessian_enabled) = fast {
                return (
                    TapeVar {
                        val: v,
                        idx,
                        tape_id: self.tape_id,
                    },
                    hessian_enabled,
                );
            }
        }
        if !optional_state_published() {
            self.ops.push(op);
            if self.is_active_scope() {
                ACTIVE_FAST.with(|fast| {
                    *fast.borrow_mut() = ActiveFastState {
                        tape_ptr: self as *const Self as usize,
                        tape_id: self.tape_id,
                        ops_addr: self.ops.as_ptr() as usize,
                        ops_len: self.ops.len(),
                        last_key: f64_ops(&self.ops).map_or((0, 0, 0, 0), prefix_last_key),
                        ..ActiveFastState::EMPTY
                    }
                });
            }
            return (
                TapeVar {
                    val: v,
                    idx,
                    tape_id: self.tape_id,
                },
                false,
            );
        }
        flush_active_fast(self);
        if let Some(ops) = f64_ops(&self.ops) {
            let mut metadata = metadata();
            let owned = metadata.find(old_address).filter(|&id| {
                let slot = metadata.slots.get(id);
                slot.tape_id == self.tape_id
                    && slot.ops_len as usize == ops.len()
                    && ops.last().is_none_or(|op| slot.last_key == op.key())
            });
            if had_alloc && (ops.len() == self.ops.capacity() || owned.is_none()) {
                // Recover before growth or prefix synchronization can discard ownership.
                checkpoints().lookup(
                    self.tape_id,
                    &ops[..self.mark.min(ops.len())],
                    true,
                    metadata.checkpoint_recovery(self.tape_id, old_address, ops),
                );
            }
            let source = if !had_alloc {
                None
            } else if let Some(id) = owned {
                metadata.slots.get_mut(id).active_scope |= self.is_active_scope();
                Some(id)
            } else {
                metadata.lookup(self.tape_id, ops, true, self.is_active_scope())
            };
            self.ops.push(op);
            let address = self.ops.as_ptr() as usize;
            if !had_alloc || address != old_address {
                // A foreign occupant may still be live after a hidden Vec move.
                metadata.recycle_address(self.tape_id, address);
                if had_alloc {
                    checkpoints().relocate(self.tape_id, old_address, address);
                }
                if let Some(id) = source {
                    metadata.relocate(id, address);
                }
            }
            let key = f64_ops(&self.ops).unwrap()[idx as usize].key();
            if let Some(id) = source {
                hessian_enabled = metadata.slots.get(id).hessian_enabled;
                if hessian_enabled {
                    metadata.push_hessian(id, key, hessian);
                }
                let slot = metadata.slots.get_mut(id);
                slot.ops_len = idx + 1;
                slot.last_key = key;
            }
            if self.is_active_scope() {
                ACTIVE_FAST.with(|fast| {
                    *fast.borrow_mut() = ActiveFastState {
                        tape_ptr: self as *const Self as usize,
                        tape_id: self.tape_id,
                        ops_addr: address,
                        ops_len: self.ops.len(),
                        last_key: key,
                        hessian_enabled,
                        slot_id: source,
                        staged_hess: Vec::new(),
                    };
                });
            }
        } else {
            self.ops.push(op);
        }
        (
            TapeVar {
                val: v,
                idx,
                tape_id: self.tape_id,
            },
            hessian_enabled,
        )
    }
    /// Propagate one reverse block. Wide Jet2 continuations match unchanged
    /// rounded prefix seeds, including sums accumulated between rewinds.
    /// Exact snapshots have no fixed prefix, limb or pending-checkpoint limit.
    /// Clear the tape to release abandoned continuations and overflow storage.
    pub fn propagate_range(&self, adjoints: &mut [T], from: usize, to: usize)
    where
        T: AddAssign + Mul<Output = T>,
    {
        flush_active_fast(self);
        let end = from.min(self.ops.len()).min(adjoints.len());
        let start = to.min(end);
        if start == end {
            return;
        }
        if let Some(ops) = f64_ops(&self.ops)
            && (optional_state_published() || ops.iter().any(|op| op.jet_uid().is_some()))
            && let Some(adjoints) = f64_adjoints(adjoints)
        {
            let address = self.ops.as_ptr() as usize;
            // A rewind can remove every Jet2 node while its wide prefix seed
            // remains necessary. Recover that seed before checking for jets.
            let (incoming, nodes, recover) = {
                let mut metadata = metadata();
                let recover = metadata.checkpoint_recovery(self.tape_id, address, ops);
                let incoming = checkpoints().take(
                    self.tape_id,
                    address,
                    &ops[..end],
                    self.ops.capacity() > 0,
                    recover,
                    &adjoints[..end],
                );
                let nodes = metadata.jet_nodes(self.tape_id, ops, self.ops.capacity() > 0);
                if incoming.is_some()
                    && let Some(id) = metadata.find(address)
                {
                    metadata.slots.get_mut(id).checkpoint_absent = true;
                }
                (incoming, nodes, recover)
            };
            let has_local_jet = nodes.as_ref().is_some_and(|nodes| {
                ops[start..end].iter().any(|op| {
                    op.jet_uid()
                        .is_some_and(|uid| nodes.nodes.contains_key(&uid))
                })
            });
            if incoming.is_some() || has_local_jet {
                let mut bar = incoming.unwrap_or_else(|| {
                    adjoints[..end]
                        .iter()
                        .copied()
                        .map(WideVal::from_f64)
                        .collect()
                });
                let empty = HashMap::new();
                wide_propagate(
                    ops,
                    &mut bar,
                    end,
                    start,
                    nodes.as_ref().map_or(&empty, |nodes| &nodes.nodes),
                );
                for (adjoint, value) in adjoints[..end].iter_mut().zip(&bar) {
                    *adjoint = value.to_f64();
                }
                let mut metadata = metadata();
                let mut checkpoints = checkpoints();
                if start == 0 {
                    checkpoints.clear(self.tape_id, address, self.ops.capacity() > 0);
                } else {
                    checkpoints.save(
                        self.tape_id,
                        address,
                        &ops[..start],
                        recover,
                        &bar[..start],
                        &adjoints[..start],
                    );
                }
                if let Some(id) = metadata.find(address) {
                    metadata.slots.get_mut(id).checkpoint_absent = start == 0;
                }
                return;
            }
        }
        for (k, op) in self.ops[start..end].iter().enumerate().rev() {
            let i = start + k;
            let a = adjoints[i];
            if a == T::default() {
                continue;
            }
            if op.lhs != CONST_IDX {
                adjoints[op.lhs as usize] += a * op.w_lhs;
            }
            if op.rhs != CONST_IDX {
                adjoints[op.rhs as usize] += a * op.w_rhs;
            }
        }
    }
    pub fn propagate_to_mark(&self, adjoints: &mut [T])
    where
        T: AddAssign + Mul<Output = T>,
    {
        self.propagate_range(adjoints, self.ops.len(), self.mark)
    }
    pub fn propagate_mark_to_start(&self, adjoints: &mut [T])
    where
        T: AddAssign + Mul<Output = T>,
    {
        self.propagate_range(adjoints, self.mark, 0)
    }
}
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
        if !had_alloc {
            metadata.recycle_address(self.tape_id, address);
        }
        let slot = metadata.lookup(self.tape_id, &self.ops, true, self.is_active_scope());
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
        self.record_jet2_node(inputs, value, |jet, positions, rows, hessian| {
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
        })
    }

    // One small node per active product. The connecting additions have unit
    // weights; reverse accumulation remains wide across the complete sum.
    fn record_product_sum<const M: usize>(
        &mut self,
        terms: &[(ScaledJetCoeff, [TapeVar<f64>; M])],
        value: f64,
    ) -> TapeVar<f64> {
        assert!(
            terms
                .iter()
                .flat_map(|(_, xs)| xs)
                .all(|x| x.idx == CONST_IDX || x.tape_id == self.tape_id),
            "TapeVar belongs to a different tape"
        );
        let mut out = self.constant(value);
        for (c, xs) in terms
            .iter()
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
                        jet.grad[p].add_value(&crate::products::partial(*c, xs, i, M));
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
        assert!(
            inputs
                .iter()
                .all(|x| x.idx == CONST_IDX || x.tape_id == self.tape_id),
            "TapeVar belongs to a different tape"
        );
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
        if (a.idx != CONST_IDX || b.idx != CONST_IDX)
            && a.val.is_finite()
            && b.val.is_finite()
            && b.val != 0.0
        {
            if !div_partials_normal(a, b, self.hessian_enabled()) {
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
        self.record_binary_with_hessian(
            a,
            b,
            a.val / b.val,
            1.0 / b.val,
            -a.val / (b.val * b.val),
            [
                0.0,
                -1.0 / (b.val * b.val),
                2.0 * a.val / (b.val * b.val * b.val),
            ],
        )
    }
    #[cold]
    #[inline(never)]
    fn div_wide(&mut self, a: TapeVar<f64>, b: TapeVar<f64>) -> TapeVar<f64> {
        self.record_jet2_terms(&[a, b], a.val / b.val, &[div_jet2(a.val, b.val)])
    }
    pub fn exp(&mut self, a: TapeVar<f64>) -> TapeVar<f64> {
        let v = a.val.exp();
        self.record_unary_with_hessian(a, v, v, v)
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
        if output.idx != CONST_IDX
            && (output.tape_id != self.tape_id || (output.idx as usize) >= self.ops.len())
        {
            return None;
        }
        let tagged = self.ops.iter().any(|op| op.jet_uid().is_some());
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
                // Public truncation may have removed the last jet. Retire its
                // storage, without materializing a node view for a plain sweep.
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
        if let Some(nodes) = nodes {
            let adjoints = self
                .wide_gradient(output, &nodes.nodes)
                .iter()
                .map(WideVal::to_f64)
                .collect();
            return Some(AdjointResult {
                adjoints,
                output: output.idx,
                tape_id: self.tape_id,
            });
        }
        Some(AdjointResult {
            adjoints: self.plain_gradient_adjoints(output),
            output: output.idx,
            tape_id: self.tape_id,
        })
    }

    fn plain_gradient_adjoints(&self, output: TapeVar<f64>) -> Vec<f64> {
        let mut a = vec![0.0; self.ops.len()];
        if output.idx != CONST_IDX && (output.idx as usize) < a.len() {
            a[output.idx as usize] = 1.0;
        }
        for (i, op) in self.ops.iter().enumerate().rev() {
            let g = a[i];
            if g == 0.0 {
                continue;
            }
            if op.lhs != CONST_IDX && op.w_lhs != 0.0 {
                a[op.lhs as usize] += g * op.w_lhs;
            }
            if op.rhs != CONST_IDX && op.w_rhs != 0.0 {
                a[op.rhs as usize] += g * op.w_rhs;
            }
        }
        a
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
            out.idx == CONST_IDX
                || (out.tape_id == self.tape_id && (out.idx as usize) < self.ops.len()),
            "TapeVar output belongs to a different tape or out-of-bounds index"
        );
        for var in vars {
            assert!(
                var.idx == CONST_IDX
                    || (var.tape_id == self.tape_id && (var.idx as usize) < self.ops.len()),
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
        if let Some(nodes) = nodes {
            return self.wide_value_grad_and_hessian(out, vars, &hessian_ops, &nodes.nodes);
        }

        let len = self.ops.len();
        let bar = self.plain_gradient_adjoints(*out);
        // Inactive tangent/adjoint paths must not pick up singular local partials.
        let weighted = |weight: f64, tangent: f64| {
            if weight == 0.0 || tangent == 0.0 {
                0.0
            } else {
                weight * tangent
            }
        };
        let gradient = vars
            .iter()
            .map(|var| {
                if var.idx == CONST_IDX {
                    0.0
                } else {
                    bar[var.idx as usize]
                }
            })
            .collect::<Vec<_>>();
        let mut hessian = vec![vec![0.0; vars.len()]; vars.len()];
        let mut dot = vec![0.0; len];
        let mut dbar = vec![0.0; len];
        for (col, var) in vars.iter().enumerate() {
            if var.idx == CONST_IDX {
                continue;
            }
            dot.fill(0.0);
            dot[var.idx as usize] = 1.0;
            for (k, op) in self.ops.iter().enumerate() {
                if op.lhs == CONST_IDX && op.rhs == CONST_IDX {
                    continue;
                }
                let dl = if op.lhs == CONST_IDX {
                    0.0
                } else {
                    dot[op.lhs as usize]
                };
                let dr = if op.rhs == CONST_IDX {
                    0.0
                } else {
                    dot[op.rhs as usize]
                };
                dot[k] += weighted(op.w_lhs, dl) + weighted(op.w_rhs, dr);
            }
            dbar.fill(0.0);
            for (k, op) in self.ops.iter().enumerate().rev() {
                let b = bar[k];
                let db = dbar[k];
                if b == 0.0 && db == 0.0 {
                    continue;
                }
                let local = hessian_ops[k];
                let dl = if op.lhs == CONST_IDX {
                    0.0
                } else {
                    dot[op.lhs as usize]
                };
                let dr = if op.rhs == CONST_IDX {
                    0.0
                } else {
                    dot[op.rhs as usize]
                };
                if op.lhs != CONST_IDX {
                    dbar[op.lhs as usize] += weighted(db, op.w_lhs)
                        + weighted(b, weighted(local[0], dl) + weighted(local[1], dr));
                }
                if op.rhs != CONST_IDX {
                    dbar[op.rhs as usize] += weighted(db, op.w_rhs)
                        + weighted(b, weighted(local[1], dl) + weighted(local[2], dr));
                }
            }
            for (row, row_var) in vars.iter().enumerate() {
                if row_var.idx != CONST_IDX {
                    hessian[row][col] = dbar[row_var.idx as usize];
                }
            }
        }
        (out.val, gradient, hessian)
    }

    fn wide_gradient(&self, out: TapeVar<f64>, nodes: &HashMap<u64, TapeJet2Node>) -> Vec<WideVal> {
        let mut bar = vec![WideVal::default(); self.ops.len()];
        if out.idx != CONST_IDX {
            bar[out.idx as usize] = WideVal::from_f64(1.0);
        }
        wide_propagate(&self.ops, &mut bar, self.ops.len(), 0, nodes);
        bar
    }

    fn wide_value_grad_and_hessian(
        &self,
        out: &TapeVar<f64>,
        vars: &[TapeVar<f64>],
        hessian_ops: &[[f64; 3]],
        nodes: &HashMap<u64, TapeJet2Node>,
    ) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        let len = self.ops.len();
        let bar = self.wide_gradient(*out, nodes);
        let gradient = vars
            .iter()
            .map(|var| {
                if var.idx == CONST_IDX {
                    0.0
                } else {
                    bar[var.idx as usize].to_f64()
                }
            })
            .collect();
        let mut hessian = vec![vec![0.0; vars.len()]; vars.len()];
        let mut dot = vec![WideVal::default(); len];
        let mut dbar = vec![WideVal::default(); len];
        for (col, var) in vars.iter().enumerate() {
            if var.idx == CONST_IDX {
                continue;
            }
            dot.fill(WideVal::default());
            dot[var.idx as usize] = WideVal::from_f64(1.0);
            for (k, op) in self.ops.iter().enumerate() {
                if let Some(node) = op.jet_uid().and_then(|uid| nodes.get(&uid)) {
                    for (&idx, grad) in node.inputs.iter().zip(&node.grad) {
                        let contribution = grad.mul(&dot[idx as usize]);
                        dot[k].add_assign(&contribution);
                    }
                } else {
                    for (idx, weight) in [(op.lhs, op.w_lhs), (op.rhs, op.w_rhs)] {
                        if idx != CONST_IDX && weight != 0.0 {
                            let contribution = dot[idx as usize].mul_f64(weight);
                            dot[k].add_assign(&contribution);
                        }
                    }
                }
            }
            dbar.fill(WideVal::default());
            for (k, op) in self.ops.iter().enumerate().rev() {
                if bar[k].is_zero() && dbar[k].is_zero() {
                    continue;
                }
                if let Some(node) = op.jet_uid().and_then(|uid| nodes.get(&uid)) {
                    let width = node.inputs.len();
                    let finite_bar = bar[k].raw_parts().1 == 0.0;
                    for (a, &idx) in node.inputs.iter().enumerate() {
                        let contribution = node.grad[a].mul(&dbar[k]);
                        dbar[idx as usize].add_assign(&contribution);
                        if finite_bar && !bar[k].is_zero() {
                            let mut h_dot = WideVal::default();
                            for (b, &idx_b) in node.inputs.iter().enumerate() {
                                // Zero tangents must not touch even IEEE-special coefficients.
                                if !dot[idx_b as usize].is_zero() {
                                    h_dot.add_assign(
                                        &node.hess[a * width + b].mul(&dot[idx_b as usize]),
                                    );
                                }
                            }
                            let contribution = bar[k].mul_wide(&h_dot);
                            dbar[idx as usize].add_assign(&contribution);
                        }
                    }
                    if !finite_bar {
                        // Only exceptional adjoints need the original (term, a) rows.
                        let metadata = metadata();
                        let mut entries = metadata
                            .rows
                            .chain(node.rows_head)
                            .flat_map(|id| metadata.rows.get(id).iter())
                            .take(node.rows_len);
                        while let Some(row) = entries.next() {
                            let mut h_dot = WideVal::default();
                            let mut row_entries = entries.by_ref().take(row.row_len as usize);
                            while let Some(entry) = row_entries.next() {
                                let tangent = &dot[node.inputs[entry.index as usize] as usize];
                                if entry.row_len > 1 {
                                    // Symmetric rational halves or expansion limbs belong to
                                    // ONE coefficient, even if the tangent is infinite.
                                    let mut c = WideVal::default();
                                    c.add_rational_coeff(entry.coeff);
                                    for _ in 1..entry.row_len {
                                        c.add_rational_coeff(
                                            row_entries
                                                .next()
                                                .expect("missing Jet2 coefficient part")
                                                .coeff,
                                        );
                                    }
                                    if !tangent.is_zero() {
                                        h_dot.add_assign(&tangent.mul_wide(&c));
                                    }
                                } else if !tangent.is_zero() {
                                    h_dot.add_assign(&tangent.mul_rational_coeff(entry.coeff));
                                }
                            }
                            dbar[node.inputs[row.index as usize] as usize]
                                .add_assign(&bar[k].mul_wide(&h_dot));
                        }
                    }
                } else {
                    let [h_ll, h_lr, h_rr] = hessian_ops[k];
                    for (idx, weight, h_l, h_r) in [
                        (op.lhs, op.w_lhs, h_ll, h_lr),
                        (op.rhs, op.w_rhs, h_lr, h_rr),
                    ] {
                        if idx == CONST_IDX {
                            continue;
                        }
                        let mut contribution = dbar[k].mul_f64(weight);
                        if !bar[k].is_zero() {
                            let mut h_dot = WideVal::default();
                            for (input, h) in [(op.lhs, h_l), (op.rhs, h_r)] {
                                if input != CONST_IDX && h != 0.0 {
                                    h_dot.add_assign(&dot[input as usize].mul_f64(h));
                                }
                            }
                            contribution.add_assign(&bar[k].mul_wide(&h_dot));
                        }
                        dbar[idx as usize].add_assign(&contribution);
                    }
                }
            }
            for (row, var) in vars.iter().enumerate() {
                if var.idx != CONST_IDX {
                    hessian[row][col] = dbar[var.idx as usize].to_f64();
                }
            }
        }
        (out.val, gradient, hessian)
    }
}

fn wide_propagate(
    ops: &[OpRecord<f64>],
    bar: &mut [WideVal],
    end: usize,
    start: usize,
    nodes: &HashMap<u64, TapeJet2Node>,
) {
    for k in (start..end).rev() {
        if bar[k].is_zero() {
            continue;
        }
        let op = &ops[k];
        if let Some(node) = op.jet_uid().and_then(|uid| nodes.get(&uid)) {
            for (&idx, grad) in node.inputs.iter().zip(&node.grad) {
                let contribution = grad.mul(&bar[k]);
                bar[idx as usize].add_assign(&contribution);
            }
        } else {
            for (idx, weight) in [(op.lhs, op.w_lhs), (op.rhs, op.w_rhs)] {
                if idx != CONST_IDX && weight != 0.0 {
                    let contribution = bar[k].mul_f64(weight);
                    bar[idx as usize].add_assign(&contribution);
                }
            }
        }
    }
}

const CHECKPOINT_SLOTS: usize = 256;
const CP_QUARANTINE_CAP: usize = 64;
const MAX_PREFIX_BLOCKS: usize = 1024;
const PREFIX_BLOCK_CAP: usize = 16;
const MAX_LIMB_BLOCKS: usize = 8192;
const LIMB_BLOCK_CAP: usize = 16;
type LimbSlab = TwoTierSlab<[(f64, i64); LIMB_BLOCK_CAP], MAX_LIMB_BLOCKS>;

// Copyable snapshots own slab chains, never a heap allocation per value.
#[derive(Copy, Clone)]
struct CheckpointValue {
    first: (f64, i64),
    head: u32,
    len: usize,
    special: f64,
    denom_inline: u128,
    denom_len: u16,
}

impl CheckpointValue {
    const ZERO: Self = Self {
        first: (0.0, 0),
        head: 0,
        len: 0,
        special: 0.0,
        denom_inline: 1,
        denom_len: 0,
    };

    fn from_wide(value: &WideVal, storage: &mut LimbSlab) -> Self {
        let (limbs, special) = value.raw_parts();
        let (denom_inline, denom_words) = value.denom_parts();
        let mut result = Self {
            special,
            len: limbs.len(),
            denom_inline,
            denom_len: u16::try_from(denom_words.len()).expect("Jet2 denominator size overflow"),
            ..Self::ZERO
        };
        if let Some(&first) = limbs.first() {
            result.first = first;
        }
        let mut payload = limbs
            .iter()
            .copied()
            .skip(1)
            .chain(denom_words.iter().map(|&word| (0.0, word as i64)));
        let mut tail = 0;
        loop {
            let mut block = [(0.0, 0); LIMB_BLOCK_CAP];
            let mut count = 0;
            for dest in &mut block {
                let Some(item) = payload.next() else { break };
                *dest = item;
                count += 1;
            }
            if count == 0 {
                break;
            }
            let next = storage.allocate(block);
            if tail == 0 {
                result.head = next;
            } else {
                storage.link(tail, next);
            }
            tail = next;
        }
        result
    }

    fn to_wide(self, storage: &LimbSlab) -> WideVal {
        let mut payload = storage
            .chain(self.head)
            .flat_map(|id| storage.get(id).iter().copied());
        let limbs = std::iter::once(self.first)
            .take(self.len.min(1))
            .chain(payload.by_ref().take(self.len.saturating_sub(1)));
        let mut inline = [(0.0, 0); 8];
        let mut overflow = Vec::new();
        if self.len <= 8 {
            for (dest, limb) in inline.iter_mut().zip(limbs) {
                *dest = limb;
            }
        } else {
            overflow.extend(limbs);
        }
        let words = payload
            .take(usize::from(self.denom_len))
            .map(|(_, word)| word as u64)
            .collect();
        WideVal::from_raw_rational_parts(
            if self.len <= 8 {
                &inline[..self.len]
            } else {
                &overflow
            },
            self.special,
            self.denom_inline,
            words,
        )
    }

    fn copy(self, storage: &mut LimbSlab) -> Self {
        Self {
            head: storage.copy_chain(self.head).0,
            ..self
        }
    }
}

#[derive(Copy, Clone)]
struct CheckpointEntry {
    last_wide: CheckpointValue,
    sum_wide: CheckpointValue,
    last_bits: u64,
    sum_bits: u64,
}

impl CheckpointEntry {
    const ZERO: Self = Self {
        last_wide: CheckpointValue::ZERO,
        sum_wide: CheckpointValue::ZERO,
        last_bits: 0,
        sum_bits: 0,
    };
}

#[derive(Copy, Clone)]
struct CheckpointSlot {
    tape_id: u32,
    address: usize,
    detach_gen: u64,
    addr_next: u32,
    id_next: u32,
    boundary: usize,
    last_key: OpKey,
    prefix_head: u32,
    rewound: bool,
    has_accum: bool,
}

impl CheckpointSlot {
    const EMPTY: Self = Self {
        tape_id: 0,
        address: 0,
        detach_gen: 0,
        addr_next: 0,
        id_next: 0,
        boundary: 0,
        last_key: (0, 0, 0, 0),
        prefix_head: 0,
        rewound: false,
        has_accum: false,
    };
}

struct CheckpointTable {
    slots: TwoTierSlab<CheckpointSlot, CHECKPOINT_SLOTS>,
    index: QuarantineRing<CP_QUARANTINE_CAP>,
    prefixes: TwoTierSlab<[CheckpointEntry; PREFIX_BLOCK_CAP], MAX_PREFIX_BLOCKS>,
    limbs: LimbSlab,
}

impl CheckpointTable {
    const NEW: Self = Self {
        slots: TwoTierSlab::new(CheckpointSlot::EMPTY),
        index: QuarantineRing::NEW,
        prefixes: TwoTierSlab::new([CheckpointEntry::ZERO; PREFIX_BLOCK_CAP]),
        limbs: TwoTierSlab::new([(0.0, 0); LIMB_BLOCK_CAP]),
    };

    fn find(&self, address: usize) -> Option<u32> {
        self.index.find(&self.slots, address)
    }

    fn find_owned(&mut self, tape_id: u32, address: usize, has_alloc: bool) -> Option<u32> {
        if !has_alloc {
            return None;
        }
        let id = self.find(address)?;
        if self.slots.get(id).tape_id == tape_id {
            Some(id)
        } else {
            self.detach_foreign(id);
            None
        }
    }

    fn id_chain(&self, tape_id: u32) -> impl Iterator<Item = u32> + '_ {
        self.index.id_chain(&self.slots, tape_id)
    }

    fn lookup(
        &mut self,
        tape_id: u32,
        ops_prefix: &[OpRecord<f64>],
        has_alloc: bool,
        recover: bool,
    ) -> Option<u32> {
        let address = ops_prefix.as_ptr() as usize;
        let owned = self.find_owned(tape_id, address, has_alloc);
        let compatible = |id: &u32| {
            let slot = self.slots.get(*id);
            slot.boundary == ops_prefix.len() && slot.last_key == prefix_last_key(ops_prefix)
        };
        let id = if let Some(id) = owned {
            compatible(&id).then_some(id)
        } else if has_alloc && recover {
            // Prefer the original snapshot over later identical clone copies.
            self.id_chain(tape_id).filter(compatible).last()
        } else {
            None
        }?;
        self.relocate_slot(id, address);
        Some(id)
    }

    fn copy_slot(&mut self, source: u32, address: usize) {
        let mut slot = *self.slots.get(source);
        slot.address = address;
        slot.detach_gen = 0;
        slot.prefix_head = self.prefixes.copy_chain(slot.prefix_head).0;
        let mut block = slot.prefix_head;
        while block != 0 {
            for entry in self.prefixes.get_mut(block) {
                entry.last_wide = entry.last_wide.copy(&mut self.limbs);
                entry.sum_wide = entry.sum_wide.copy(&mut self.limbs);
            }
            block = self.prefixes.next(block);
        }
        let id = self.slots.allocate(slot);
        self.index.insert_address(&mut self.slots, id);
        self.index.insert_id(&mut self.slots, id);
    }

    fn release(&mut self, id: u32) {
        let slot = *self.slots.get(id);
        if slot.address != 0 {
            self.index.remove_address(&mut self.slots, id);
        }
        self.index.remove_id(&mut self.slots, id);
        let mut head = slot.prefix_head;
        while head != 0 {
            let next = self.prefixes.next(head);
            for entry in *self.prefixes.get(head) {
                self.limbs.free_chain(entry.last_wide.head);
                self.limbs.free_chain(entry.sum_wide.head);
            }
            self.prefixes.free(head);
            head = next;
        }
        self.slots.free(id);
    }

    fn detach_foreign(&mut self, id: u32) {
        if let Some(ev_id) = self.index.detach_foreign(&mut self.slots, id) {
            self.release(ev_id);
        }
    }

    fn clear_address_for(&mut self, owner_tape_id: u32, address: usize) {
        if let Some(id) = self.find(address) {
            if self.slots.get(id).tape_id == owner_tape_id {
                self.release(id);
            } else {
                self.detach_foreign(id);
            }
        }
    }

    fn clear(&mut self, tape_id: u32, address: usize, has_alloc: bool) {
        if let Some(id) = self.find_owned(tape_id, address, has_alloc) {
            self.release(id);
        }
    }

    fn clear_id(&mut self, tape_id: u32) {
        loop {
            let id = self.id_chain(tape_id).next();
            let Some(id) = id else { break };
            self.release(id);
        }
    }

    fn relocate_slot(&mut self, id: u32, address: usize) {
        self.slots.get_mut(id).detach_gen = 0;
        if self.slots.get(id).address != address {
            self.clear_address_for(self.slots.get(id).tape_id, address);
            if self.slots.get(id).address != 0 {
                self.index.remove_address(&mut self.slots, id);
            }
            self.slots.get_mut(id).address = address;
            self.index.insert_address(&mut self.slots, id);
        }
    }

    fn relocate(&mut self, tape_id: u32, old_address: usize, address: usize) {
        if let Some(id) = self.find_owned(tape_id, old_address, true) {
            self.relocate_slot(id, address);
        }
    }

    fn rewind(
        &mut self,
        tape_id: u32,
        address: usize,
        ops: &[OpRecord<f64>],
        has_alloc: bool,
        recover: bool,
        len: usize,
    ) {
        let owned = self.find_owned(tape_id, address, has_alloc);
        let id = owned.or_else(|| {
            (has_alloc && recover)
                .then(|| {
                    self.id_chain(tape_id).find(|&id| {
                        let slot = self.slots.get(id);
                        len < slot.boundary
                            || (len == slot.boundary
                                && slot.last_key == prefix_last_key(&ops[..len]))
                    })
                })
                .flatten()
        });
        if let Some(id) = id {
            self.relocate_slot(id, address);
            let slot = self.slots.get_mut(id);
            if len == slot.boundary && slot.last_key == prefix_last_key(&ops[..len]) {
                slot.rewound = true;
            } else if len <= slot.boundary {
                self.release(id);
            }
        }
    }

    fn entries(&self, head: u32) -> impl Iterator<Item = &CheckpointEntry> {
        self.prefixes
            .chain(head)
            .flat_map(|id| self.prefixes.get(id))
    }

    fn matching_seed(&self, id: u32, adjoints: &[f64]) -> Option<bool> {
        let slot = self.slots.get(id);
        let mut last = true;
        let mut sum = slot.has_accum;
        for (entry, &value) in self.entries(slot.prefix_head).zip(adjoints) {
            last &= entry.last_bits == value.to_bits();
            sum &= entry.sum_bits == value.to_bits();
        }
        // Rounded infinities can coincide: after rewinding prefer the path sum.
        let use_sum = sum && (slot.rewound || !last);
        (use_sum || last).then_some(use_sum)
    }

    fn take(
        &mut self,
        tape_id: u32,
        address: usize,
        ops_prefix: &[OpRecord<f64>],
        has_alloc: bool,
        recover: bool,
        adjoints: &[f64],
    ) -> Option<Vec<WideVal>> {
        let owned = self.find_owned(tape_id, address, has_alloc);
        let compatible = |id: &u32| {
            let slot = self.slots.get(*id);
            slot.boundary == adjoints.len() && slot.last_key == prefix_last_key(ops_prefix)
        };
        let id = if let Some(id) = owned {
            if self.slots.get(id).boundary != adjoints.len() {
                return None;
            }
            id
        } else if has_alloc && recover {
            self.id_chain(tape_id)
                .find(|id| compatible(id) && self.matching_seed(*id, adjoints).is_some())?
        } else {
            return None;
        };
        let slot = *self.slots.get(id);
        let result = compatible(&id)
            .then(|| self.matching_seed(id, adjoints))
            .flatten()
            .map(|use_sum| {
                self.entries(slot.prefix_head)
                    .take(slot.boundary)
                    .map(|entry| {
                        (if use_sum {
                            entry.sum_wide
                        } else {
                            entry.last_wide
                        })
                        .to_wide(&self.limbs)
                    })
                    .collect()
            });
        self.release(id);
        result
    }

    fn save(
        &mut self,
        tape_id: u32,
        address: usize,
        ops_prefix: &[OpRecord<f64>],
        recover: bool,
        bar: &[WideVal],
        adjoints: &[f64],
    ) {
        let owned = self.find_owned(tape_id, address, true);
        let last_key = prefix_last_key(ops_prefix);
        let compatible = |id: &u32| {
            let slot = self.slots.get(*id);
            slot.boundary == bar.len() && slot.last_key == last_key && slot.rewound
        };
        let existing = if owned.is_some() {
            owned.filter(compatible)
        } else if recover {
            self.id_chain(tape_id).find(compatible)
        } else {
            None
        };
        let accumulate = existing.is_some();
        let id = if let Some(id) = existing {
            self.relocate_slot(id, address);
            id
        } else {
            self.clear_address_for(tape_id, address);
            let mut head = 0;
            let mut tail = 0;
            for _ in 0..bar.len().div_ceil(PREFIX_BLOCK_CAP) {
                let next = self
                    .prefixes
                    .allocate([CheckpointEntry::ZERO; PREFIX_BLOCK_CAP]);
                if tail == 0 {
                    head = next;
                } else {
                    self.prefixes.link(tail, next);
                }
                tail = next;
            }
            let id = self.slots.allocate(CheckpointSlot {
                tape_id,
                address,
                boundary: bar.len(),
                last_key,
                prefix_head: head,
                ..CheckpointSlot::EMPTY
            });
            self.index.insert_address(&mut self.slots, id);
            self.index.insert_id(&mut self.slots, id);
            id
        };
        let mut block = self.slots.get(id).prefix_head;
        for (i, (value, &rounded)) in bar.iter().zip(adjoints).enumerate() {
            if i != 0 && i.is_multiple_of(PREFIX_BLOCK_CAP) {
                block = self.prefixes.next(block);
            }
            let entry = self
                .prefixes
                .get_mut(block)
                .get_mut(i % PREFIX_BLOCK_CAP)
                .unwrap();
            let sum = if accumulate {
                let mut sum = entry.sum_wide.to_wide(&self.limbs);
                sum.add_assign(value);
                Some(sum)
            } else {
                None
            };
            self.limbs.free_chain(entry.last_wide.head);
            self.limbs.free_chain(entry.sum_wide.head);
            entry.last_wide = CheckpointValue::from_wide(value, &mut self.limbs);
            entry.last_bits = rounded.to_bits();
            entry.sum_wide = if let Some(sum) = sum {
                CheckpointValue::from_wide(&sum, &mut self.limbs)
            } else {
                entry.last_wide.copy(&mut self.limbs)
            };
            entry.sum_bits = if accumulate {
                (f64::from_bits(entry.sum_bits) + rounded).to_bits()
            } else {
                rounded.to_bits()
            };
        }
        let slot = self.slots.get_mut(id);
        slot.rewound = false;
        slot.has_accum = accumulate;
    }
}

static CHECKPOINTS: Mutex<CheckpointTable> = Mutex::new(CheckpointTable::NEW);

fn checkpoints() -> MutexGuard<'static, CheckpointTable> {
    OPTIONAL_STATE_PUBLISHED.store(true, Ordering::Release);
    #[cfg(test)]
    DIRECTORY_LOCKS.fetch_add(1, Ordering::Release);
    CHECKPOINTS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Default)]
struct JetCoeff {
    value: WideVal,
    rational: WideVal,
    signs: u8,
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

struct TapeJet2Node {
    inputs: Vec<u32>,
    grad: Vec<JetCoeff>,
    hess: Vec<JetCoeff>,
    rows_head: u32,
    rows_len: usize,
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

struct TapeJet2Nodes {
    nodes: HashMap<u64, TapeJet2Node>,
}

type OpKey = (u32, u32, u64, u64);

fn prefix_last_key(ops: &[OpRecord<f64>]) -> OpKey {
    ops.last().map_or((0, 0, 0, 0), OpRecord::key)
}

const MAX_BRANCH_SLOTS: usize = 8192;
const QUARANTINE_CAP: usize = 512;
const ADDR_TABLE_CAP: usize = 16384;
const MAX_HESS_CHUNKS: usize = 8192;
const HESS_CHUNK_CAP: usize = 64;
const MAX_JET_NODES: usize = 4096;
const MAX_COEFF_BLOCKS: usize = 16384;
const COEFF_BLOCK_CAP: usize = 32;
const MAX_INDEX_BLOCKS: usize = 256;
const INDEX_BLOCK_CAP: usize = 32;
const MAX_ROW_BLOCKS: usize = 8192;
const ROW_BLOCK_CAP: usize = 32;

// One-based links leave every empty slab, freelist and directory bit zero.
// Addresses are allocation identities only; they are never dereferenced.
#[derive(Copy, Clone)]
struct SlabEntry<T: Copy> {
    value: T,
    next: u32,
}

struct TwoTierSlab<T: Copy, const N: usize> {
    inline: [SlabEntry<T>; N],
    bump_inline: u32,
    free_inline: u32,
    used_inline: usize,
    overflow: Vec<SlabEntry<T>>,
    free_overflow: u32,
    used_overflow: usize,
}

impl<T: Copy, const N: usize> TwoTierSlab<T, N> {
    const fn new(empty: T) -> Self {
        Self {
            inline: [SlabEntry {
                value: empty,
                next: 0,
            }; N],
            bump_inline: 0,
            free_inline: 0,
            used_inline: 0,
            overflow: Vec::new(),
            free_overflow: 0,
            used_overflow: 0,
        }
    }

    #[inline(always)]
    fn entry(&self, id: u32) -> &SlabEntry<T> {
        if id as usize <= N {
            &self.inline[id as usize - 1]
        } else {
            &self.overflow[id as usize - N - 1]
        }
    }

    #[inline(always)]
    fn entry_mut(&mut self, id: u32) -> &mut SlabEntry<T> {
        if id as usize <= N {
            &mut self.inline[id as usize - 1]
        } else {
            &mut self.overflow[id as usize - N - 1]
        }
    }

    #[inline(always)]
    fn get(&self, id: u32) -> &T {
        &self.entry(id).value
    }

    #[inline(always)]
    fn get_mut(&mut self, id: u32) -> &mut T {
        &mut self.entry_mut(id).value
    }

    #[inline(always)]
    fn next(&self, id: u32) -> u32 {
        self.entry(id).next
    }

    fn link(&mut self, id: u32, next: u32) {
        self.entry_mut(id).next = next;
    }

    fn allocate(&mut self, value: T) -> u32 {
        let id = if self.free_inline != 0 {
            let id = self.free_inline;
            self.free_inline = self.next(id);
            self.used_inline += 1;
            id
        } else if (self.bump_inline as usize) < N {
            self.bump_inline += 1;
            self.used_inline += 1;
            self.bump_inline
        } else {
            let id = if self.free_overflow != 0 {
                let id = self.free_overflow;
                self.free_overflow = self.next(id);
                id
            } else {
                let id =
                    u32::try_from(N + self.overflow.len() + 1).expect("Tape slab index overflow");
                self.overflow.push(SlabEntry { value, next: 0 });
                id
            };
            self.used_overflow += 1;
            id
        };
        *self.entry_mut(id) = SlabEntry { value, next: 0 };
        id
    }

    fn free(&mut self, id: u32) {
        if id as usize <= N {
            self.link(id, self.free_inline);
            self.free_inline = id;
            self.used_inline -= 1;
        } else {
            self.used_overflow -= 1;
            if self.used_overflow == 0 {
                self.overflow = Vec::new();
                self.free_overflow = 0;
            } else {
                self.link(id, self.free_overflow);
                self.free_overflow = id;
            }
        }
    }

    fn free_chain(&mut self, mut head: u32) {
        while head != 0 {
            let next = self.next(head);
            self.free(head);
            head = next;
        }
    }

    fn chain(&self, head: u32) -> impl Iterator<Item = u32> + '_ {
        std::iter::successors((head != 0).then_some(head), |&id| {
            let next = self.next(id);
            (next != 0).then_some(next)
        })
    }

    fn copy_chain(&mut self, mut source: u32) -> (u32, u32) {
        let mut head = 0;
        let mut tail = 0;
        while source != 0 {
            let copy = self.allocate(*self.get(source));
            if tail == 0 {
                head = copy;
            } else {
                self.link(tail, copy);
            }
            tail = copy;
            source = self.next(source);
        }
        (head, tail)
    }
}

trait IndexedSlot: Copy {
    fn tape_id(&self) -> u32;
    fn address(&self) -> usize;
    fn address_mut(&mut self) -> &mut usize;
    fn detach_gen(&self) -> u64;
    fn detach_gen_mut(&mut self) -> &mut u64;
    fn addr_next(&self) -> u32;
    fn addr_next_mut(&mut self) -> &mut u32;
    fn id_next(&self) -> u32;
    fn id_next_mut(&mut self) -> &mut u32;
}

macro_rules! impl_indexed_slot {
    ($slot:ty) => {
        impl IndexedSlot for $slot {
            fn tape_id(&self) -> u32 {
                self.tape_id
            }
            fn address(&self) -> usize {
                self.address
            }
            fn address_mut(&mut self) -> &mut usize {
                &mut self.address
            }
            fn detach_gen(&self) -> u64 {
                self.detach_gen
            }
            fn detach_gen_mut(&mut self) -> &mut u64 {
                &mut self.detach_gen
            }
            fn addr_next(&self) -> u32 {
                self.addr_next
            }
            fn addr_next_mut(&mut self) -> &mut u32 {
                &mut self.addr_next
            }
            fn id_next(&self) -> u32 {
                self.id_next
            }
            fn id_next_mut(&mut self) -> &mut u32 {
                &mut self.id_next
            }
        }
    };
}

struct QuarantineRing<const QCAP: usize> {
    addr_table: [u32; ADDR_TABLE_CAP],
    id_table: [u32; ADDR_TABLE_CAP],
    quarantine: [(u32, u32, u64); QCAP],
    next_gen: u64,
    quarantine_pos: usize,
}

impl<const QCAP: usize> QuarantineRing<QCAP> {
    const NEW: Self = Self {
        addr_table: [0; ADDR_TABLE_CAP],
        id_table: [0; ADDR_TABLE_CAP],
        quarantine: [(0, 0, 0); QCAP],
        next_gen: 0,
        quarantine_pos: 0,
    };

    fn address_hash(address: usize) -> usize {
        ((address >> 3).wrapping_mul(0x9e37_79b9) ^ (address >> 19)) & (ADDR_TABLE_CAP - 1)
    }

    fn id_bucket(tape_id: u32) -> usize {
        tape_id as usize & (ADDR_TABLE_CAP - 1)
    }

    fn find<S: IndexedSlot, const N: usize>(
        &self,
        slots: &TwoTierSlab<S, N>,
        address: usize,
    ) -> Option<u32> {
        let mut id = self.addr_table[Self::address_hash(address)];
        while id != 0 {
            let slot = slots.get(id);
            if slot.address() == address {
                return Some(id);
            }
            id = slot.addr_next();
        }
        None
    }

    fn id_chain<'a, S: IndexedSlot, const N: usize>(
        &self,
        slots: &'a TwoTierSlab<S, N>,
        tape_id: u32,
    ) -> impl Iterator<Item = u32> + 'a {
        let head = self.id_table[Self::id_bucket(tape_id)];
        std::iter::successors((head != 0).then_some(head), move |&id| {
            let next = slots.get(id).id_next();
            (next != 0).then_some(next)
        })
        .filter(move |&id| slots.get(id).tape_id() == tape_id)
    }

    fn insert_id<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) {
        let bucket = Self::id_bucket(slots.get(id).tape_id());
        *slots.get_mut(id).id_next_mut() = self.id_table[bucket];
        self.id_table[bucket] = id;
    }

    fn insert_address<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) {
        let bucket = Self::address_hash(slots.get(id).address());
        *slots.get_mut(id).addr_next_mut() = self.addr_table[bucket];
        self.addr_table[bucket] = id;
    }

    fn unlink<S: IndexedSlot, const N: usize>(
        head: &mut u32,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
        next_of: impl Fn(&S) -> u32,
        next_mut: impl Fn(&mut S) -> &mut u32,
    ) {
        let mut current = *head;
        let mut previous = 0;
        while current != 0 {
            let next = next_of(slots.get(current));
            if current == id {
                if previous == 0 {
                    *head = next;
                } else {
                    *next_mut(slots.get_mut(previous)) = next;
                }
                return;
            }
            previous = current;
            current = next;
        }
    }

    fn remove_id<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) {
        let bucket = Self::id_bucket(slots.get(id).tape_id());
        Self::unlink(
            &mut self.id_table[bucket],
            slots,
            id,
            S::id_next,
            S::id_next_mut,
        );
    }

    fn remove_address<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) {
        let bucket = Self::address_hash(slots.get(id).address());
        Self::unlink(
            &mut self.addr_table[bucket],
            slots,
            id,
            S::addr_next,
            S::addr_next_mut,
        );
    }

    fn detach_foreign<S: IndexedSlot, const N: usize>(
        &mut self,
        slots: &mut TwoTierSlab<S, N>,
        id: u32,
    ) -> Option<u32> {
        self.next_gen = self.next_gen.wrapping_add(1);
        if self.next_gen == 0 {
            self.next_gen = 1;
        }
        let generation = self.next_gen;
        if slots.get(id).address() != 0 {
            self.remove_address(slots, id);
        }
        let tape_id = {
            let slot = slots.get_mut(id);
            *slot.address_mut() = 0;
            *slot.detach_gen_mut() = generation;
            slot.tape_id()
        };
        let (ev_id, ev_tape_id, ev_gen) = self.quarantine[self.quarantine_pos];
        self.quarantine[self.quarantine_pos] = (id, tape_id, generation);
        self.quarantine_pos = (self.quarantine_pos + 1) % QCAP;
        // A ticket may outlive clear() and a same-tape-ID clone's recycled slot.
        (ev_id != 0
            && ev_gen != 0
            && self.id_chain(slots, ev_tape_id).any(|id| id == ev_id)
            && slots.get(ev_id).address() == 0
            && slots.get(ev_id).detach_gen() == ev_gen)
            .then_some(ev_id)
    }
}

impl_indexed_slot!(CheckpointSlot);

#[derive(Copy, Clone)]
struct BranchSlot {
    address: usize,
    detach_gen: u64,
    tape_id: u32,
    active_scope: bool,
    hessian_enabled: bool,
    checkpoint_absent: bool,
    addr_next: u32,
    id_next: u32,
    ops_len: u32,
    last_key: OpKey,
    hess_head: u32,
    hess_tail: u32,
    hess_len: usize,
    jet_head: u32,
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

struct StaticMetadata {
    slots: TwoTierSlab<BranchSlot, MAX_BRANCH_SLOTS>,
    index: QuarantineRing<QUARANTINE_CAP>,
    hess: TwoTierSlab<HessChunk, MAX_HESS_CHUNKS>,
    jets: TwoTierSlab<JetNodeSlot, MAX_JET_NODES>,
    coeffs: TwoTierSlab<[StoredCoeff; COEFF_BLOCK_CAP], MAX_COEFF_BLOCKS>,
    indices: TwoTierSlab<[u32; INDEX_BLOCK_CAP], MAX_INDEX_BLOCKS>,
    rows: TwoTierSlab<[JetHessianEntry; ROW_BLOCK_CAP], MAX_ROW_BLOCKS>,
    limbs: LimbSlab,
}

impl StaticMetadata {
    const NEW: Self = Self {
        slots: TwoTierSlab::new(BranchSlot::EMPTY),
        index: QuarantineRing::NEW,
        hess: TwoTierSlab::new(EMPTY_HESS_CHUNK),
        jets: TwoTierSlab::new(JetNodeSlot::EMPTY),
        coeffs: TwoTierSlab::new([StoredCoeff::ZERO; COEFF_BLOCK_CAP]),
        indices: TwoTierSlab::new([0; INDEX_BLOCK_CAP]),
        rows: TwoTierSlab::new([JetHessianEntry::ZERO; ROW_BLOCK_CAP]),
        limbs: TwoTierSlab::new([(0.0, 0); LIMB_BLOCK_CAP]),
    };

    fn find(&self, address: usize) -> Option<u32> {
        self.index.find(&self.slots, address)
    }

    fn checkpoint_recovery(&self, tape_id: u32, address: usize, ops: &[OpRecord<f64>]) -> bool {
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

    fn id_chain(&self, tape_id: u32) -> impl Iterator<Item = u32> + '_ {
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

    fn release(&mut self, id: u32) {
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

    fn detach_foreign(&mut self, id: u32) {
        if let Some(ev_id) = self.index.detach_foreign(&mut self.slots, id) {
            self.release(ev_id);
        }
    }

    fn recycle_address(&mut self, owner_tape_id: u32, address: usize) {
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

    fn create(&mut self, tape_id: u32, address: usize, active_scope: bool) -> u32 {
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

    fn set_ops(&mut self, id: u32, ops: &[OpRecord<f64>]) {
        let slot = self.slots.get_mut(id);
        slot.ops_len = ops.len() as u32;
        slot.last_key = ops.last().map_or((0, 0, 0, 0), OpRecord::key);
    }

    fn copy_slot(&mut self, source: u32, address: usize, active_scope: bool) -> u32 {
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

    fn hessian_entries(&self, id: u32) -> impl Iterator<Item = &(OpKey, [f64; 3])> {
        let slot = self.slots.get(id);
        self.hess
            .chain(slot.hess_head)
            .flat_map(|chunk| self.hess.get(chunk).iter())
            .take(slot.hess_len)
    }

    fn compatible(&self, id: u32, ops: &[OpRecord<f64>]) -> bool {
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

    fn displaced_clear_match(&self, id: u32, ops: &[OpRecord<f64>]) -> bool {
        let slot = self.slots.get(id);
        slot.ops_len as usize == ops.len()
            && slot.last_key == prefix_last_key(ops)
            && self.compatible(id, ops)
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
            if !pending && !self.id_chain(slot.tape_id).any(|other| other != id) {
                self.release(id);
                return None;
            }
            self.slots.get_mut(id).checkpoint_absent = !pending;
        }
        // Retain prefix ownership so clearing one clone cannot release another.
        self.set_ops(id, ops);
        Some(id)
    }

    fn lookup(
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
        for id in self.id_chain(tape_id) {
            let slot = self.slots.get(id);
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

    fn relocate(&mut self, id: u32, address: usize) {
        self.slots.get_mut(id).detach_gen = 0;
        if self.slots.get(id).address != 0 {
            self.index.remove_address(&mut self.slots, id);
        }
        self.slots.get_mut(id).address = address;
        self.index.insert_address(&mut self.slots, id);
    }

    fn push_hessian(&mut self, id: u32, key: OpKey, hessian: [f64; 3]) {
        self.push_hessian_slice(id, &[(key, hessian)]);
    }

    fn push_hessian_slice(&mut self, id: u32, mut entries: &[(OpKey, [f64; 3])]) {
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

    fn jet_nodes(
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

    fn finish(&mut self, tape: &ArenaTape) {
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

fn metadata() -> MutexGuard<'static, StaticMetadata> {
    OPTIONAL_STATE_PUBLISHED.store(true, Ordering::Release);
    #[cfg(test)]
    DIRECTORY_LOCKS.fetch_add(1, Ordering::Release);
    // Expected validation panics must not disable unrelated tapes/threads.
    METADATA
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct ActiveFastState {
    tape_ptr: usize,
    tape_id: u32,
    ops_addr: usize,
    ops_len: usize,
    last_key: OpKey,
    hessian_enabled: bool,
    // Retain the source identity even if public Vec movement detaches its address.
    slot_id: Option<u32>,
    staged_hess: Vec<(OpKey, [f64; 3])>,
}

impl ActiveFastState {
    const EMPTY: Self = Self {
        tape_ptr: 0,
        tape_id: 0,
        ops_addr: 0,
        ops_len: 0,
        last_key: (0, 0, 0, 0),
        hessian_enabled: false,
        slot_id: None,
        staged_hess: Vec::new(),
    };

    #[inline(always)]
    fn matches<T: Copy>(&self, tape: &ArenaTape<T>) -> bool {
        self.tape_ptr == tape as *const _ as usize
            && self.tape_id == tape.tape_id
            && self.ops_addr == tape.ops.as_ptr() as usize
            && self.ops_len == tape.ops.len()
            && f64_ops(&tape.ops).is_some_and(|ops| self.last_key == prefix_last_key(ops))
    }

    fn take_for<T: Copy>(tape: &ArenaTape<T>) -> Option<Self> {
        ACTIVE_FAST.with(|fast| {
            let mut state = fast.borrow_mut();
            // A callback may move the tape itself or reserve its public Vec.
            // Same-ID clones can also safely flush the active owner's pending batch.
            (state.tape_ptr != 0
                && (state.tape_ptr == tape as *const _ as usize || state.tape_id == tape.tape_id))
                .then(|| std::mem::replace(&mut *state, Self::EMPTY))
        })
    }

    fn flush(&mut self, metadata: &mut StaticMetadata) -> Option<u32> {
        let entries = std::mem::take(&mut self.staged_hess);
        let id = self.slot_id?;
        if metadata.find(self.ops_addr) != Some(id)
            && !metadata.id_chain(self.tape_id).any(|current| current == id)
        {
            return None;
        }
        let slot = metadata.slots.get(id);
        if slot.tape_id != self.tape_id {
            return None;
        }
        if self.hessian_enabled {
            assert_eq!(slot.hess_len + entries.len(), self.ops_len);
            metadata.push_hessian_slice(id, &entries);
        }
        let slot = metadata.slots.get_mut(id);
        slot.ops_len = self.ops_len as u32;
        slot.last_key = self.last_key;
        Some(id)
    }
}

fn flush_active_fast<T: Copy>(tape: &ArenaTape<T>) {
    if let Some(mut state) = ActiveFastState::take_for(tape)
        && state.slot_id.is_some()
    {
        state.flush(&mut metadata());
    }
}

// Flush on normal return and unwinding, while the active tape still has its identity.
struct ActiveFastBoundary<'a>(&'a mut ArenaTape);

impl Drop for ActiveFastBoundary<'_> {
    fn drop(&mut self) {
        let mut demand = optional_state_published();
        if let Some(mut state) = ActiveFastState::take_for(self.0) {
            if state.slot_id.is_some() {
                state.flush(&mut metadata());
            }
            if state.matches(self.0) {
                demand = state.hessian_enabled;
                ACTIVE_FAST.with(|fast| *fast.borrow_mut() = state);
            }
        }
        SECOND_ORDER_DEMAND.with(|d| d.set(demand));
    }
}

thread_local! {
    static SECOND_ORDER_DEMAND: Cell<bool> = const { Cell::new(true) };
    static ACTIVE: RefCell<Option<ArenaTape<f64>>> = const { RefCell::new(None) };
    // Address identity distinguishes clearing the active tape from clearing one
    // of its clones; this address is compared only, never dereferenced.
    static ACTIVE_TAPE: Cell<usize> = const { Cell::new(0) };
    static ACTIVE_FAST: RefCell<ActiveFastState> = const { RefCell::new(ActiveFastState::EMPTY) };
}

fn active_address(slot: &Option<ArenaTape<f64>>) {
    // Restored/publicly moved tapes are conservatively full order until an
    // authenticated recording batch establishes their mode. No lookup here:
    // checkpoint ownership must be recovered before prefix synchronization.
    SECOND_ORDER_DEMAND.with(|d| d.set(slot.is_none() || optional_state_published()));
    ACTIVE_TAPE.with(|address| {
        address.set(slot.as_ref().map_or(0, |tape| tape as *const _ as usize));
    });
}
pub struct TapeScope;
/// A scoped active tape.  Creating a guard replaces the current active tape;
/// dropping it restores the previous tape (or leaves recording inactive).
/// Restoration is performed during unwinding as well, so early returns and
/// panics cannot leak a tape into unrelated pricing work.
pub struct TapeGuard {
    previous: Option<ArenaTape<f64>>,
    active: bool,
}
impl TapeGuard {
    /// Finish this scope and return the tape recorded by the guard.  The
    /// previous tape, if any, is restored before returning.
    pub fn stop(mut self) -> Option<ArenaTape<f64>> {
        self.active = false;
        ACTIVE.with(|a| {
            let mut slot = a.borrow_mut();
            if let Some(tape) = slot.as_ref() {
                if optional_state_published() {
                    metadata().finish(tape);
                } else {
                    flush_active_fast(tape);
                }
            }
            let current = slot.take();
            *slot = self.previous.take();
            active_address(&slot);
            current
        })
    }
}
impl Drop for TapeGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        ACTIVE.with(|a| {
            let mut slot = a.borrow_mut();
            if let Some(tape) = slot.as_mut() {
                tape.clear();
            }
            *slot = self.previous.take();
            active_address(&slot);
        });
    }
}
impl TapeScope {
    pub fn start_recording() {
        Self::start_recording_with_capacity(0);
    }
    pub fn start_recording_with_capacity(capacity: usize) {
        let tape = ArenaTape::with_capacity(capacity);
        ACTIVE.with(|a| {
            let mut slot = a.borrow_mut();
            if let Some(previous) = slot.as_mut() {
                previous.clear();
            }
            *slot = Some(tape);
            active_address(&slot);
        });
    }
    pub fn stop_recording() -> Option<ArenaTape<f64>> {
        ACTIVE.with(|a| {
            let mut slot = a.borrow_mut();
            if let Some(tape) = slot.as_ref() {
                if optional_state_published() {
                    metadata().finish(tape);
                } else {
                    flush_active_fast(tape);
                }
            }
            let tape = slot.take();
            active_address(&slot);
            tape
        })
    }

    pub fn with_active<R, F: FnOnce(&mut ArenaTape<f64>) -> R>(f: F) -> R {
        Self::try_with_active(f)
            .expect("no active tape; call TapeScope::start_recording or create a TapeScope::guard")
    }
    pub fn try_with_active<R, F: FnOnce(&mut ArenaTape<f64>) -> R>(f: F) -> Option<R> {
        ACTIVE.with(|a| {
            let mut slot = a.borrow_mut();
            let tape = slot.as_mut()?;
            flush_active_fast(tape);
            SECOND_ORDER_DEMAND.with(|d| d.set(true));
            let boundary = ActiveFastBoundary(tape);
            Some(f(boundary.0))
        })
    }
    /// Snapshot the active tape length and mark, run `f`, and roll the active
    /// tape back to the snapshot if `f` returns `Err`.
    pub fn rollback_on_err<R, E, F: FnOnce() -> Result<R, E>>(f: F) -> Result<R, E> {
        let snapshot = Self::try_with_active(|t| (t.ops.len(), t.mark));
        let result = f();
        if result.is_err()
            && let Some((len, mark)) = snapshot
        {
            let _ = Self::try_with_active(|t| t.truncate_to(len, mark));
        }
        result
    }
    pub fn guard() -> TapeGuard {
        Self::guard_with_capacity(0)
    }
    pub fn guard_with_capacity(capacity: usize) -> TapeGuard {
        Self::guard_impl(capacity, false)
    }
    pub fn guard_with_hessian() -> TapeGuard {
        Self::guard_impl(0, true)
    }
    pub fn guard_with_hessian_capacity(capacity: usize) -> TapeGuard {
        Self::guard_impl(capacity, true)
    }
    fn guard_impl(capacity: usize, hessian: bool) -> TapeGuard {
        let previous = ACTIVE.with(|a| {
            let mut slot = a.borrow_mut();
            if let Some(tape) = slot.as_ref() {
                flush_active_fast(tape);
            }
            slot.take()
        });
        Self::start_recording_with_capacity(capacity);
        if hessian {
            Self::with_active(ArenaTape::enable_hessian);
        }
        TapeGuard {
            previous,
            active: true,
        }
    }
    pub fn start_recording_with_hessian() {
        Self::start_recording();
        Self::with_active(ArenaTape::enable_hessian);
    }
    pub fn set_mark() {
        ACTIVE.with(|a| {
            if let Some(t) = a.borrow_mut().as_mut() {
                t.set_mark()
            }
        })
    }
    pub fn rewind_to_mark() {
        ACTIVE.with(|a| {
            if let Some(t) = a.borrow_mut().as_mut() {
                t.rewind_to_mark()
            }
        })
    }
    pub fn gradient_from(output: TapeVar<f64>) -> AdjointResult {
        Self::try_gradient_from(output).expect("active tape")
    }

    /// Fallible gradient extraction for service boundaries that cannot assume
    /// a tape scope is active on the current thread.
    pub fn try_gradient_from(output: TapeVar<f64>) -> Option<AdjointResult> {
        ACTIVE.with(|a| {
            a.borrow()
                .as_ref()
                .and_then(|tape| tape.try_gradient_from(output))
        })
    }
}
pub fn start_recording() {
    TapeScope::start_recording()
}
pub fn stop_recording() -> Option<ArenaTape<f64>> {
    TapeScope::stop_recording()
}
pub fn start_recording_with_hessian() {
    TapeScope::start_recording_with_hessian()
}
pub fn set_mark() {
    TapeScope::set_mark()
}
pub fn rewind_to_mark() {
    TapeScope::rewind_to_mark()
}
pub fn gradient_from(output: TapeVar<f64>) -> AdjointResult {
    TapeScope::gradient_from(output)
}

/// Fallible top-level adapter for [`TapeScope::try_gradient_from`].
pub fn try_gradient_from(output: TapeVar<f64>) -> Option<AdjointResult> {
    TapeScope::try_gradient_from(output)
}

#[inline(always)]
fn active_binary(a: TapeVar<f64>, b: TapeVar<f64>, v: f64, wa: f64, wb: f64) -> TapeVar<f64> {
    active_binary_with_hessian(a, b, v, wa, wb, [0.0; 3])
}
#[inline(always)]
fn active_binary_with_hessian(
    a: TapeVar<f64>,
    b: TapeVar<f64>,
    v: f64,
    wa: f64,
    wb: f64,
    hessian: [f64; 3],
) -> TapeVar<f64> {
    if a.idx == CONST_IDX && b.idx == CONST_IDX {
        return TapeVar {
            val: v,
            idx: CONST_IDX,
            tape_id: 0,
        };
    }
    ACTIVE.with(|cell| {
        if let Some(t) = cell.borrow_mut().as_mut() {
            t.record_binary_with_hessian(a, b, v, wa, wb, hessian)
        } else if a.idx != CONST_IDX || b.idx != CONST_IDX {
            panic!("attempted to operate on TapeVar without an active tape")
        } else {
            TapeVar {
                val: v,
                idx: CONST_IDX,
                tape_id: 0,
            }
        }
    })
}
#[inline(always)]
fn active_unary(a: TapeVar<f64>, v: f64, w: f64) -> TapeVar<f64> {
    active_unary_with_hessian(a, v, w, 0.0)
}
#[inline(always)]
fn active_unary_with_hessian(a: TapeVar<f64>, v: f64, w: f64, h_ll: f64) -> TapeVar<f64> {
    if a.idx == CONST_IDX {
        return TapeVar {
            val: v,
            idx: CONST_IDX,
            tape_id: 0,
        };
    }
    ACTIVE.with(|cell| {
        if let Some(t) = cell.borrow_mut().as_mut() {
            t.record_unary_with_hessian(a, v, w, h_ll)
        } else {
            panic!("attempted to operate on TapeVar without an active tape")
        }
    })
}

#[inline]
fn div_partials_normal(a: TapeVar<f64>, b: TapeVar<f64>, hessian: bool) -> bool {
    let a_active = a.idx != CONST_IDX;
    let b_active = b.idx != CONST_IDX;
    let wa = 1.0 / b.val;
    let b2 = b.val * b.val;
    let wb = -a.val / b2;
    let h_ab = -1.0 / b2;
    let b3 = b2 * b.val;
    let h_bb = 2.0 * a.val / b3;
    // A zero-numerator repair must not discard an active mixed partial when b3 underflows.
    let a_ok = !a_active
        || (wa.is_normal()
            && (!(hessian && b_active) || (b2.is_normal() && h_ab.is_normal() && b3 != 0.0)));
    let b_ok = !b_active
        || a.val == 0.0
        || (b2.is_normal() && wb.is_normal() && (!hessian || (b3.is_normal() && h_bb.is_normal())));
    a_ok && b_ok
}

// Keep local partials wide until they contract with the incoming jets.
#[cold]
#[inline(never)]
fn div_jet2(a: f64, b: f64) -> Jet2Term<2> {
    let (mb, eb) = libm::frexp(b);
    let eb = i64::from(eb);
    let wa = ScaledJetCoeff::from_f64(1.0 / mb).scale_exp2(-eb);
    let h_ab = ScaledJetCoeff::from_f64(-1.0 / (mb * mb)).scale_exp2(-2 * eb);
    let (wb, h_bb) = if a == 0.0 {
        (ScaledJetCoeff::ZERO, ScaledJetCoeff::ZERO)
    } else {
        let (ma, ea) = libm::frexp(a);
        let ea = i64::from(ea);
        (
            ScaledJetCoeff::from_f64(-ma / (mb * mb)).scale_exp2(ea - 2 * eb),
            ScaledJetCoeff::from_f64((2.0 * ma) / (mb * mb * mb)).scale_exp2(ea - 3 * eb),
        )
    };
    Jet2Term {
        grad: [wa, wb],
        hess: [[ScaledJetCoeff::ZERO, h_ab], [h_ab, h_bb]],
    }
}

#[cold]
#[inline(never)]
fn tape_div_wide(a: TapeVar<f64>, b: TapeVar<f64>) -> TapeVar<f64> {
    TapeVar::lift_jet2(&[a, b], a.val / b.val, &div_jet2(a.val, b.val))
}

#[cold]
#[inline(never)]
fn tape_div_scalar_wide(a: TapeVar<f64>, b: f64) -> TapeVar<f64> {
    let (m, e) = libm::frexp(b);
    let term = Jet2Term {
        grad: [ScaledJetCoeff::from_f64(1.0 / m).scale_exp2(-i64::from(e))],
        hess: [[ScaledJetCoeff::ZERO]],
    };
    TapeVar::lift_jet2(&[a], a.val / b, &term)
}

#[cold]
#[inline(never)]
fn scalar_div_tape_wide(a: f64, b: TapeVar<f64>) -> TapeVar<f64> {
    let div = div_jet2(a, b.val);
    let term = Jet2Term {
        grad: [div.grad[1]],
        hess: [[div.hess[1][1]]],
    };
    TapeVar::lift_jet2(&[b], a / b.val, &term)
}

#[inline]
fn ln_partials_normal(u: f64, hessian: bool) -> bool {
    let w = 1.0 / u;
    let u2 = u * u;
    let h = -1.0 / u2;
    w.is_normal() && (!hessian || (u2.is_normal() && h.is_normal()))
}

#[cold]
#[inline(never)]
fn ln_jet2(u: f64) -> Jet2Term<1> {
    let (m, e) = libm::frexp(u);
    let e = i64::from(e);
    Jet2Term {
        grad: [ScaledJetCoeff::from_f64(1.0 / m).scale_exp2(-e)],
        hess: [[ScaledJetCoeff::from_f64(-1.0 / (m * m)).scale_exp2(-2 * e)]],
    }
}

#[cold]
#[inline(never)]
fn tape_ln_wide(a: TapeVar<f64>, value: f64, u: f64) -> TapeVar<f64> {
    TapeVar::lift_jet2(&[a], value, &ln_jet2(u))
}

impl fmt::Display for TapeVar<f64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.val)
    }
}
impl PartialEq for TapeVar<f64> {
    fn eq(&self, o: &Self) -> bool {
        self.val == o.val
    }
}
impl PartialOrd for TapeVar<f64> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        self.val.partial_cmp(&o.val)
    }
}
impl Add for TapeVar<f64> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        active_binary(self, o, self.val + o.val, 1.0, 1.0)
    }
}
impl Sub for TapeVar<f64> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        active_binary(self, o, self.val - o.val, 1.0, -1.0)
    }
}
impl Mul for TapeVar<f64> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        active_binary_with_hessian(self, o, self.val * o.val, o.val, self.val, [0.0, 1.0, 0.0])
    }
}
impl Div for TapeVar<f64> {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        if self.idx == CONST_IDX && o.idx == CONST_IDX {
            return Self::from_f64(self.val / o.val);
        }
        if self.val.is_finite() && o.val.is_finite() && o.val != 0.0 {
            if !div_partials_normal(self, o, Self::needs_second_order()) {
                return tape_div_wide(self, o);
            }
            if self.val == 0.0 {
                let b2 = o.val * o.val;
                let b3 = b2 * o.val;
                if b2 == 0.0 || b3 == 0.0 {
                    return active_binary_with_hessian(
                        self,
                        o,
                        self.val / o.val,
                        1.0 / o.val,
                        0.0,
                        [0.0; 3],
                    );
                }
            }
        }
        active_binary_with_hessian(
            self,
            o,
            self.val / o.val,
            1.0 / o.val,
            -self.val / (o.val * o.val),
            [
                0.0,
                -1.0 / (o.val * o.val),
                2.0 * self.val / (o.val * o.val * o.val),
            ],
        )
    }
}
impl Neg for TapeVar<f64> {
    type Output = Self;
    fn neg(self) -> Self {
        active_unary(self, -self.val, -1.0)
    }
}
impl Add<f64> for TapeVar<f64> {
    type Output = Self;
    fn add(self, o: f64) -> Self {
        active_unary(self, self.val + o, 1.0)
    }
}
impl Sub<f64> for TapeVar<f64> {
    type Output = Self;
    fn sub(self, o: f64) -> Self {
        active_unary(self, self.val - o, 1.0)
    }
}
impl Mul<f64> for TapeVar<f64> {
    type Output = Self;
    fn mul(self, o: f64) -> Self {
        active_unary(self, self.val * o, o)
    }
}
impl Div<f64> for TapeVar<f64> {
    type Output = Self;
    fn div(self, o: f64) -> Self {
        if self.idx != CONST_IDX
            && self.val.is_finite()
            && o.is_finite()
            && o != 0.0
            && !(1.0 / o).is_normal()
        {
            return tape_div_scalar_wide(self, o);
        }
        active_unary(self, self.val / o, 1.0 / o)
    }
}
impl AddAssign for TapeVar<f64> {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o
    }
}
impl SubAssign for TapeVar<f64> {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o
    }
}
impl MulAssign for TapeVar<f64> {
    fn mul_assign(&mut self, o: Self) {
        *self = *self * o
    }
}
impl DivAssign for TapeVar<f64> {
    fn div_assign(&mut self, o: Self) {
        *self = *self / o
    }
}
impl Add<TapeVar<f64>> for f64 {
    type Output = TapeVar<f64>;
    fn add(self, o: TapeVar<f64>) -> TapeVar<f64> {
        o + self
    }
}
impl Sub<TapeVar<f64>> for f64 {
    type Output = TapeVar<f64>;
    fn sub(self, o: TapeVar<f64>) -> TapeVar<f64> {
        active_unary(o, self - o.val, -1.0)
    }
}
impl Mul<TapeVar<f64>> for f64 {
    type Output = TapeVar<f64>;
    fn mul(self, o: TapeVar<f64>) -> TapeVar<f64> {
        o * self
    }
}
impl Div<TapeVar<f64>> for f64 {
    type Output = TapeVar<f64>;
    fn div(self, o: TapeVar<f64>) -> TapeVar<f64> {
        if o.idx != CONST_IDX && self.is_finite() && o.val.is_finite() && o.val != 0.0 {
            let b2 = o.val * o.val;
            let b3 = b2 * o.val;
            if self == 0.0 {
                if b2 == 0.0 || b3 == 0.0 {
                    return active_unary_with_hessian(o, self / o.val, 0.0, 0.0);
                }
            } else {
                let w = -self / b2;
                let h = 2.0 * self / b3;
                let hessian = TapeVar::<f64>::needs_second_order();
                if !(b2.is_normal()
                    && w.is_normal()
                    && (!hessian || (b3.is_normal() && h.is_normal())))
                {
                    return scalar_div_tape_wide(self, o);
                }
            }
        }
        active_unary_with_hessian(
            o,
            self / o.val,
            -self / (o.val * o.val),
            2.0 * self / (o.val * o.val * o.val),
        )
    }
}
impl Real for TapeVar<f64> {
    fn sum_products<const M: usize>(terms: &[(ScaledJetCoeff, [Self; M])]) -> Self {
        let value = crate::products::primal(terms);
        if terms
            .iter()
            .flat_map(|(_, x)| x)
            .all(|x| x.idx == CONST_IDX)
        {
            Self::from_f64(value)
        } else {
            TapeScope::with_active(|t| t.record_product_sum(terms, value))
        }
    }
    #[inline]
    fn needs_second_order() -> bool {
        SECOND_ORDER_DEMAND.with(Cell::get)
    }
    fn lift_jet2_fn(
        inputs: &[Self],
        value: f64,
        grad: impl Fn(usize) -> ScaledJetCoeff,
        hess: impl Fn(usize, usize) -> ScaledJetCoeff,
    ) -> Self {
        if inputs.iter().all(|x| x.idx == CONST_IDX) {
            return Self::from_f64(value);
        }
        ACTIVE.with(|cell| {
            cell.borrow_mut()
                .as_mut()
                .expect("attempted to operate on TapeVar without an active tape")
                .record_jet2_fn(inputs, value, grad, hess)
        })
    }

    fn lift_jet2_rational_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[RationalJet2Term<M>],
    ) -> Self {
        if inputs.iter().all(|x| x.idx == CONST_IDX) {
            return Self::from_f64(value);
        }
        ACTIVE.with(|cell| {
            cell.borrow_mut()
                .as_mut()
                .expect("attempted to operate on TapeVar without an active tape")
                .record_jet2_rational_terms(inputs, value, terms)
        })
    }

    fn lift_jet2_terms<const M: usize>(
        inputs: &[Self; M],
        value: f64,
        terms: &[Jet2Term<M>],
    ) -> Self {
        if inputs.iter().all(|x| x.idx == CONST_IDX) {
            return Self::from_f64(value);
        }
        ACTIVE.with(|cell| {
            cell.borrow_mut()
                .as_mut()
                .expect("attempted to operate on TapeVar without an active tape")
                .record_jet2_terms(inputs, value, terms)
        })
    }

    fn from_f64(v: f64) -> Self {
        TapeVar {
            val: v,
            idx: CONST_IDX,
            tape_id: 0,
        }
    }
    fn val(self) -> f64 {
        self.val
    }
    fn shares_recorded_node(&self, other: &Self) -> bool {
        self.idx != CONST_IDX
            && self.idx == other.idx
            && self.tape_id == other.tape_id
            && self.val.to_bits() == other.val.to_bits()
    }
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.idx != CONST_IDX
    }
    fn abs(self) -> Self {
        active_unary(
            self,
            self.val.abs(),
            if self.val >= 0.0 { 1.0 } else { -1.0 },
        )
    }
    fn sqrt(self) -> Self {
        let g = self.val.sqrt();
        let w = if g == 0.0 { 0.0 } else { 0.5 / g };
        let h = if g == 0.0 { 0.0 } else { -0.25 / (g * g * g) };
        active_unary_with_hessian(self, g, w, h)
    }
    fn exp(self) -> Self {
        let g = self.val.exp();
        active_unary_with_hessian(self, g, g, g)
    }
    fn exp_m1(self) -> Self {
        let g = self.val.exp();
        active_unary_with_hessian(self, self.val.exp_m1(), g, g)
    }
    fn ln(self) -> Self {
        if self.idx != CONST_IDX
            && self.val > 0.0
            && self.val.is_finite()
            && !ln_partials_normal(self.val, Self::needs_second_order())
        {
            return tape_ln_wide(self, self.val.ln(), self.val);
        }
        active_unary_with_hessian(
            self,
            self.val.ln(),
            1.0 / self.val,
            -1.0 / (self.val * self.val),
        )
    }
    fn ln_1p(self) -> Self {
        let x1 = 1.0 + self.val;
        if self.idx != CONST_IDX
            && x1 > 0.0
            && x1.is_finite()
            && !ln_partials_normal(x1, Self::needs_second_order())
        {
            return tape_ln_wide(self, self.val.ln_1p(), x1);
        }
        active_unary_with_hessian(self, self.val.ln_1p(), 1.0 / x1, -1.0 / (x1 * x1))
    }
    fn sin(self) -> Self {
        active_unary_with_hessian(self, self.val.sin(), self.val.cos(), -self.val.sin())
    }
    fn cos(self) -> Self {
        active_unary_with_hessian(self, self.val.cos(), -self.val.sin(), -self.val.cos())
    }
    fn tan(self) -> Self {
        let c = self.val.cos();
        let t = self.val.tan();
        let w = 1.0 / (c * c);
        active_unary_with_hessian(self, t, w, 2.0 * t * w)
    }
    fn atan(self) -> Self {
        let d = 1.0 + self.val * self.val;
        active_unary_with_hessian(self, self.val.atan(), 1.0 / d, -2.0 * self.val / (d * d))
    }
    fn sinh(self) -> Self {
        active_unary_with_hessian(self, self.val.sinh(), self.val.cosh(), self.val.sinh())
    }
    fn cosh(self) -> Self {
        active_unary_with_hessian(self, self.val.cosh(), self.val.sinh(), self.val.cosh())
    }
    fn tanh(self) -> Self {
        let g = self.val.tanh();
        let w = 1.0 - g * g;
        active_unary_with_hessian(self, g, w, -2.0 * g * w)
    }
    fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return TapeVar::from_f64(1.0);
        }
        if p == 1.0 {
            return self;
        }
        if p == 2.0 {
            return self * self;
        }
        if self.val == 0.0 {
            let g = self.val.powf(p);
            let w = if p > 1.0 {
                0.0
            } else {
                p * self.val.powf(p - 1.0)
            };
            let h = if p > 2.0 {
                0.0
            } else {
                p * (p - 1.0) * self.val.powf(p - 2.0)
            };
            return active_unary_with_hessian(self, g, w, h);
        }
        let g = self.val.powf(p);
        let x_qm1 = if self.val >= f64::MIN_POSITIVE
            && g.is_finite()
            && g >= f64::MIN_POSITIVE
            && p.is_finite()
        {
            g / self.val
        } else {
            self.val.powf(p - 1.0)
        };
        let w = p * x_qm1;
        let h = if self.val >= f64::MIN_POSITIVE && x_qm1.is_finite() && x_qm1 >= f64::MIN_POSITIVE
        {
            p * (p - 1.0) * (x_qm1 / self.val)
        } else {
            p * (p - 1.0) * self.val.powf(p - 2.0)
        };
        active_unary_with_hessian(self, g, w, h)
    }
    fn pow(self, p: Self) -> Self {
        if p.idx == CONST_IDX {
            return self.powf(p.val);
        }
        if self.val == 0.0 {
            return self.powf(p.val);
        }
        if self.val > 0.0 && self.val.is_finite() && p.val.is_finite() {
            let x = self.val;
            let q = p.val;
            let g = if q == 1.0 {
                x
            } else if q == 0.0 {
                1.0
            } else {
                x.powf(q)
            };
            let ln_x = x.ln();
            let fp = g * ln_x;
            if self.idx == CONST_IDX {
                let fpp = if Self::needs_second_order() {
                    fp * ln_x
                } else {
                    0.0
                };
                if g.is_finite()
                    && fp.is_finite()
                    && (!Self::needs_second_order() || fpp.is_finite())
                {
                    return active_unary_with_hessian(p, g, fp, fpp);
                }
                return (p * self.ln()).exp();
            }
            let x_qm1 = if q == 1.0 {
                1.0
            } else if x >= f64::MIN_POSITIVE && g.is_finite() && g >= f64::MIN_POSITIVE {
                g / x
            } else {
                x.powf(q - 1.0)
            };
            let fx = if q == 0.0 {
                0.0
            } else if q == 1.0 {
                1.0
            } else {
                q * x_qm1
            };
            let hessian = if Self::needs_second_order() {
                let fxx = if q == 0.0 || q == 1.0 {
                    0.0
                } else if q == 2.0 {
                    2.0
                } else if x >= f64::MIN_POSITIVE && x_qm1.is_finite() && x_qm1 >= f64::MIN_POSITIVE
                {
                    q * (q - 1.0) * (x_qm1 / x)
                } else {
                    q * (q - 1.0) * x.powf(q - 2.0)
                };
                let fxp = x_qm1 * q.mul_add(ln_x, 1.0);
                let fpp = fp * ln_x;
                [fxx, fxp, fpp]
            } else {
                [0.0; 3]
            };
            if g.is_finite()
                && fx.is_finite()
                && fp.is_finite()
                && (!Self::needs_second_order() || hessian.iter().all(|h| h.is_finite()))
            {
                return active_binary_with_hessian(self, p, g, fx, fp, hessian);
            }
        }
        (p * self.ln()).exp()
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
    fn erf(self) -> Self {
        let g = (2.0 / std::f64::consts::PI.sqrt()) * (-self.val * self.val).exp();
        active_unary_with_hessian(self, libm::erf(self.val), g, -2.0 * self.val * g)
    }
    fn erfc(self) -> Self {
        let g = (2.0 / std::f64::consts::PI.sqrt()) * (-self.val * self.val).exp();
        active_unary_with_hessian(self, libm::erfc(self.val), -g, 2.0 * self.val * g)
    }
    fn norm_cdf(self) -> Self {
        let phi = (-0.5 * self.val * self.val).exp() / (2.0 * std::f64::consts::PI).sqrt();
        active_unary_with_hessian(
            self,
            0.5 * libm::erfc(-self.val * std::f64::consts::FRAC_1_SQRT_2),
            phi,
            -self.val * phi,
        )
    }
    fn norm_pdf(self) -> Self {
        let p = (-0.5 * self.val * self.val).exp() / (2.0 * std::f64::consts::PI).sqrt();
        active_unary_with_hessian(self, p, -self.val * p, (self.val * self.val - 1.0) * p)
    }
    fn min_val(self, o: Self) -> Self {
        if self.val <= o.val { self } else { o }
    }
    fn max_val(self, o: Self) -> Self {
        if self.val >= o.val { self } else { o }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SavineRevolveCheckpointSpec<T: Real = f64> {
    pub num_time_steps: usize,
    pub num_checkpoints: usize,
    pub initial_spot: T,
    pub drift_rate: T,
    pub volatility: T,
    pub mean_reversion_kappa: T,
    pub dt: T,
    pub strike: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavineRevolveCheckpointReport<T: Real = f64> {
    pub terminal_option_payoff_value: T,
    pub checkpointed_delta: T,
    pub checkpointed_vega: T,
    pub checkpointed_rho: T,
    pub full_tape_reference_delta: T,
    pub full_tape_reference_vega: T,
    pub max_adjoint_discrepancy: T,
    pub revolve_repetition_tier_t: usize,
    pub first_revolve_checkpoint_step: usize,
    pub memory_compression_ratio: T,
}
pub fn execute_savine_revolve_checkpointed_adjoint<T: Real>(
    s: &SavineRevolveCheckpointSpec<T>,
) -> SavineRevolveCheckpointReport<T> {
    let n = s.num_time_steps.max(2);
    let c = s.num_checkpoints.clamp(1, n);
    // Griewank--Walther binomial Revolve schedule.  The repetition tier t is
    // the smallest integer with beta(c,t) >= n, beta(c,t)=C(c+t,t).
    fn beta(c: usize, t: usize) -> usize {
        let mut b = 1usize;
        for k in 1..=t {
            b = b.saturating_mul(c.saturating_add(k)) / k;
        }
        b
    }
    let mut tier = 0usize;
    while beta(c, tier) < n {
        tier += 1;
    }
    // First split is beta(c-1,t)=C(c-1+t,t), clamped to the interior.
    let first = beta(c.saturating_sub(1), tier).clamp(1, n - 1);
    let dt = s.dt;
    let sqrt_dt = dt.sqrt();
    let step = |sn: T, i: usize| -> (T, T, T, T, T) {
        let z = (0.73 * (i + 1) as f64).sin() + 0.5 * (1.19 * ((i + 1) * (i + 1)) as f64).cos();
        let e = ((s.drift_rate
            - s.mean_reversion_kappa * (sn - s.initial_spot) / s.initial_spot
            - T::from_f64(0.5) * s.volatility * s.volatility)
            * dt
            + s.volatility * sqrt_dt * z)
            .exp();
        let out = sn * e;
        let ds = e * (T::one() - s.mean_reversion_kappa * sn / s.initial_spot * dt);
        let dr = out * dt;
        let dv = out * (-s.volatility * dt + sqrt_dt * z);
        let d0 = out * s.mean_reversion_kappa * sn / (s.initial_spot * s.initial_spot) * dt;
        (out, ds, dr, dv, d0)
    };
    let mut states = Vec::with_capacity(n + 1);
    let mut x = s.initial_spot;
    states.push(x);
    for i in 0..n {
        x = step(x, i).0;
        states.push(x);
    }
    // Griewank--Walther binomial Revolve forward checkpoint recurrence.  The
    // cursor advances through the complete [0,n) interval; in particular the
    // final segment is no longer silently omitted when `n` is not itself a
    // checkpoint index.
    let mut checkpoint_indices = vec![0usize];
    let mut cur = 0usize;
    for rem_c in (1..c).rev() {
        if cur + 1 >= n {
            break;
        }
        let rem_steps = n - cur;
        let mut t_rem = 0usize;
        while beta(rem_c + 1, t_rem) < rem_steps {
            t_rem += 1;
        }
        let adv = if cur == 0 {
            first
        } else {
            beta(rem_c, t_rem).clamp(1, rem_steps - 1)
        };
        cur += adv;
        checkpoint_indices.push(cur);
    }
    let checkpoints: Vec<T> = checkpoint_indices.iter().map(|&i| states[i]).collect();
    let y = x - s.strike;
    let root = (y * y + T::from_f64(1e-8)).sqrt();
    let df = (-s.drift_rate * T::from_f64(n as f64) * dt).exp();
    let payoff = T::from_f64(0.5) * (y + root) * df;
    let terminal_adj = T::from_f64(0.5) * (T::one() + y / root) * df;
    let mut a_s = terminal_adj;
    let mut a0 = T::zero();
    let mut av = T::zero();
    let mut ar = -T::from_f64(n as f64) * dt * payoff;
    for i in (0..n).rev() {
        let sn = states[i];
        let (_, ds, dr, dv, d0) = step(sn, i);
        ar += a_s * dr;
        av += a_s * dv;
        a0 += a_s * d0;
        a_s *= ds;
    }
    let full_delta = a_s + a0;
    let mut cs = terminal_adj;
    let mut c0 = T::zero();
    let mut cv = T::zero();
    let mut cr = -T::from_f64(n as f64) * dt * payoff;
    // Re-simulate each exact Revolve segment and sweep its adjoint in reverse.
    let blk = n.div_ceil(checkpoint_indices.len().max(1));
    let mut local = vec![T::zero(); blk + 1];
    for seg in (0..checkpoint_indices.len()).rev() {
        let begin = checkpoint_indices[seg];
        let end = if seg + 1 < checkpoint_indices.len() {
            checkpoint_indices[seg + 1]
        } else {
            n
        };
        if local.len() < end - begin + 1 {
            local.resize(end - begin + 1, T::zero());
        }
        let mut z = checkpoints[seg];
        local[0] = z;
        for i in begin..end {
            z = step(z, i).0;
            local[i - begin + 1] = z;
        }
        for off in (0..end - begin).rev() {
            let i = begin + off;
            let (_, ds, dr, dv, d0) = step(local[off], i);
            cr += cs * dr;
            cv += cs * dv;
            c0 += cs * d0;
            cs *= ds;
        }
    }
    let cp_delta = cs + c0;
    let discrepancy = (cp_delta - full_delta)
        .abs()
        .max_val((cv - av).abs())
        .max_val((cr - ar).abs());
    SavineRevolveCheckpointReport {
        terminal_option_payoff_value: payoff,
        checkpointed_delta: cp_delta,
        checkpointed_vega: cv,
        checkpointed_rho: cr,
        full_tape_reference_delta: full_delta,
        full_tape_reference_vega: av,
        max_adjoint_discrepancy: discrepancy,
        revolve_repetition_tier_t: tier,
        first_revolve_checkpoint_step: first,
        memory_compression_ratio: T::from_f64(n as f64 / c as f64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dual2;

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
        static STORAGE: Mutex<LimbSlab> = Mutex::new(LimbSlab::new([(0.0, 0); LIMB_BLOCK_CAP]));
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
                wide.add_assign(
                    &base.mul_coeff(ScaledJetCoeff::from_f64(1.0).scale_exp2(-1000 * i)),
                );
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
            assert_eq!(storage.overflow.capacity(), 0);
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
                assert_eq!(table.slots.overflow.capacity(), 0);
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
                assert_eq!(table.slots.overflow.capacity(), 0);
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
        assert_eq!(checkpoints.slots.overflow.capacity(), 0);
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
        assert_eq!(metadata.slots.overflow.capacity(), 0);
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
        let mut slab = TwoTierSlab::<u32, 2>::new(0);
        assert_eq!(slab.overflow.capacity(), 0);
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
                slab.overflow.capacity()
            ),
            (0, 0, 0)
        );
        slab.free(1);
        slab.free(2);
        assert_eq!(slab.used_inline, 0);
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
            let tape = guard.stop().unwrap();
            for (out, expected) in outputs.iter().zip(expected) {
                assert_jet(tape.value_grad_and_hessian(out, &vars), expected);
            }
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
        let tape = guard.stop().unwrap();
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
                std::panic::catch_unwind(|| { tape.value_grad_and_hessian(&out, &[x, y]) })
                    .is_err()
            );
        }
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
        assert!(
            std::panic::catch_unwind(|| { tape.value_grad_and_hessian(&foreign, &[x]) }).is_err()
        );
        assert!(
            std::panic::catch_unwind(|| { tape.value_grad_and_hessian(&x, &[foreign]) }).is_err()
        );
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
}
