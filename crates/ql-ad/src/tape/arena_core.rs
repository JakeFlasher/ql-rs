use super::checkpoint::{checkpoint_storage, checkpoints, plain_prefixes};
use super::jet_hessian::{StaticMetadata, metadata, rounded_gradient, wide_propagate};
use crate::scalar::{ScaledJetCoeff, WideVal};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ops::{AddAssign, Mul};
#[cfg(test)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

pub const CONST_IDX: u32 = u32::MAX;
static NEXT_TAPE_ID: AtomicU32 = AtomicU32::new(1);
// A finite normal tag keeps OpRecord/ArenaTape equality reflexive.
pub(super) const JET2_TAG_BITS: u64 = 0x3ff0_4a45_5432_0000;

// Monotone: once an optional owner or clone can exist, every uncertain
// lifecycle uses the directories for the remainder of the process. Publication
// precedes locking/creating/copying state, so there is no transient-zero window.
pub(super) static OPTIONAL_STATE_PUBLISHED: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
pub(super) static DIRECTORY_LOCKS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn optional_state_published() -> bool {
    OPTIONAL_STATE_PUBLISHED.load(Ordering::Acquire)
}

pub(super) fn allocate_tape_id(next: &AtomicU32) -> Result<u32, &'static str> {
    next.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| "tape ID space exhausted")
}

pub(super) fn fresh_tape_id() -> u32 {
    allocate_tape_id(&NEXT_TAPE_ID).expect("tape ID space exhausted")
}

// Only f64 tapes have wide adjoints and Hessian records. Keep ordinary
// tapes generic over borrowed scalars and types with the same layout as f64.
trait F64TapeView: Copy {
    fn f64_ops(ops: &[OpRecord<Self>]) -> Option<&[OpRecord<f64>]>;
    fn f64_adjoints(values: &mut [Self]) -> Option<&mut [f64]>;
}

impl<T: Copy> F64TapeView for T {
    #[inline]
    default fn f64_ops(_: &[OpRecord<T>]) -> Option<&[OpRecord<f64>]> {
        None
    }

    #[inline]
    default fn f64_adjoints(_: &mut [T]) -> Option<&mut [f64]> {
        None
    }
}

impl F64TapeView for f64 {
    #[inline]
    fn f64_ops(ops: &[OpRecord<Self>]) -> Option<&[OpRecord<f64>]> {
        Some(ops)
    }

    #[inline]
    fn f64_adjoints(values: &mut [Self]) -> Option<&mut [f64]> {
        Some(values)
    }
}

// Dual equality compares only primals, so a zero-valued weight or seed can
// still carry derivatives through a forward-over-reverse sweep.
trait AdjointWeight {
    fn inactive(&self) -> bool;
    fn cancel_opposites(&mut self, rhs: &mut Self);
}

impl<T: Default + PartialEq> AdjointWeight for T {
    default fn inactive(&self) -> bool {
        *self == T::default()
    }
    default fn cancel_opposites(&mut self, _rhs: &mut Self) {}
}

impl AdjointWeight for f64 {
    #[inline]
    fn cancel_opposites(&mut self, rhs: &mut Self) {
        if self.is_sign_negative() != rhs.is_sign_negative() && self.is_finite() && rhs.is_finite()
        {
            (*self, *rhs) = crate::scalar::two_sum(*self, *rhs);
        }
    }
}

impl AdjointWeight for crate::F64x8 {
    #[inline]
    fn cancel_opposites(&mut self, rhs: &mut Self) {
        use core::simd::{Select, prelude::SimdFloat};
        let cancel =
            self.is_finite() & rhs.is_finite() & (self.is_sign_negative() ^ rhs.is_sign_negative());
        // Lane-wise TwoSum, retaining the low weight in the second edge.
        let hi = *self + *rhs;
        let b = hi - *self;
        let lo = (*self - (hi - b)) + (*rhs - b);
        *self = cancel.select(hi, *self);
        *rhs = cancel.select(lo, *rhs);
    }
}

impl<const N: usize> AdjointWeight for crate::Dual<N> {
    fn inactive(&self) -> bool {
        self.val == 0. && !crate::Real::has_nonzero_derivative_lanes(self)
    }
    fn cancel_opposites(&mut self, rhs: &mut Self) {
        self.val.cancel_opposites(&mut rhs.val);
        for i in 0..N {
            self.d[i].cancel_opposites(&mut rhs.d[i]);
        }
    }
}

impl<const N: usize> AdjointWeight for crate::Dual2<N> {
    fn inactive(&self) -> bool {
        self.val == 0. && !crate::Real::has_nonzero_derivative_lanes(self)
    }
    fn cancel_opposites(&mut self, rhs: &mut Self) {
        self.val.cancel_opposites(&mut rhs.val);
        for i in 0..N {
            self.d1[i].cancel_opposites(&mut rhs.d1[i]);
            for j in 0..N {
                self.d2[i][j].cancel_opposites(&mut rhs.d2[i][j]);
            }
        }
    }
}

impl AdjointWeight for TapeVar<f64> {
    fn inactive(&self) -> bool {
        self.val == 0. && self.idx == CONST_IDX
    }
    fn cancel_opposites(&mut self, rhs: &mut Self) {
        if self.idx == CONST_IDX && rhs.idx == CONST_IDX {
            self.val.cancel_opposites(&mut rhs.val);
        }
    }
}

impl<T: crate::Real, const SECOND: bool> AdjointWeight for crate::Jet1<T, SECOND> {
    fn inactive(&self) -> bool {
        self.v.val() == 0. && !crate::Real::has_nonzero_derivative_lanes(self)
    }
    fn cancel_opposites(&mut self, rhs: &mut Self) {
        self.v.cancel_opposites(&mut rhs.v);
        self.dv.cancel_opposites(&mut rhs.dv);
    }
}

// On the shared diagonal the partials are ll + 2lr + rr. Keep the
// original edges if the result cannot be represented by two finite
// weights. A later adjoint can still bring it back into range.
fn shared_curvature([mut ll, lr, mut rr]: [f64; 3]) -> [f64; 3] {
    ll.cancel_opposites(&mut rr);
    if (lr < 0. && (ll > 0. || rr > 0.)) || (lr > 0. && (ll < 0. || rr < 0.)) {
        let mut sum = WideVal::from_f64(ll);
        sum.add_f64(lr);
        sum.add_f64(lr);
        sum.add_f64(rr);
        let hi = sum.to_f64();
        if hi.is_finite() {
            sum.add_f64(-hi);
            let lo = sum.to_f64();
            sum.add_f64(-lo);
            if sum.is_zero() {
                return [hi, 0., lo];
            }
        }
    }
    [ll, lr, rr]
}

// If ordinary products leave range, replay with a separate binary exponent.
// A bounded mantissa keeps long untagged tapes linear in time and space.
// Tagged jets and their continuations still require exact WideVal contractions.
pub(super) trait SweepScalar: Copy + Default + PartialEq {
    fn seed(x: f64) -> Self;
    fn rounded(self) -> f64;
    fn plus(self, other: Self) -> Option<Self>;
    fn weighted(self, other: Self) -> Option<Self>;
    #[inline]
    fn accumulate(self, seed: Self, weight: f64) -> Option<Self> {
        self.plus(seed.weighted(Self::seed(weight))?)
    }
}

impl SweepScalar for f64 {
    #[inline]
    fn seed(x: f64) -> Self {
        x
    }
    #[inline]
    fn rounded(self) -> f64 {
        self
    }
    #[inline]
    fn plus(self, b: Self) -> Option<Self> {
        let sum = self + b;
        (sum.is_finite() || !self.is_finite() || !b.is_finite()).then_some(sum)
    }
    #[inline]
    fn weighted(self, b: Self) -> Option<Self> {
        if self == 0. || b == 0. {
            return Some(0.);
        }
        let p = self * b;
        (p.is_normal() || !self.is_finite() || !b.is_finite()).then_some(p)
    }
}

impl SweepScalar for ScaledJetCoeff {
    fn seed(x: f64) -> Self {
        Self::from_f64(x)
    }
    fn rounded(self) -> f64 {
        self.to_f64()
    }
    fn plus(self, b: Self) -> Option<Self> {
        Some(self + b)
    }
    fn weighted(self, b: Self) -> Option<Self> {
        Some(if self.is_zero() || b.is_zero() {
            Self::ZERO
        } else {
            self * b
        })
    }
}

pub(super) type OpKey = (u32, u32, u64, u64);

pub(super) fn prefix_last_key(ops: &[OpRecord<f64>]) -> OpKey {
    ops.last().map_or((0, 0, 0, 0), OpRecord::key)
}

#[derive(Copy, Clone, Debug)]
pub struct TapeVar<T: Copy = f64> {
    pub val: T,
    pub idx: u32,
    pub tape_id: u32,
}

impl<T: Copy + Default> Default for TapeVar<T> {
    #[inline]
    fn default() -> Self {
        Self {
            val: T::default(),
            idx: CONST_IDX,
            tape_id: 0,
        }
    }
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
    pub(super) fn jet_uid(&self) -> Option<u64> {
        (self.lhs == CONST_IDX && self.rhs == CONST_IDX && self.w_lhs.to_bits() == JET2_TAG_BITS)
            .then(|| self.w_rhs.to_bits())
    }

    #[inline(always)]
    pub(super) fn key(&self) -> OpKey {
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
        self.try_gradient(var)
            .unwrap_or_else(|error| panic!("{error}"))
    }
    pub fn try_gradient(&self, var: TapeVar<f64>) -> Result<f64, &'static str> {
        if var.idx != CONST_IDX && var.tape_id != self.tape_id {
            return Err("cross-tape variable");
        }
        Ok(if var.idx == CONST_IDX {
            0.0
        } else {
            self.get(var.idx as usize)
        })
    }
    pub fn get(&self, i: usize) -> f64 {
        self.adjoints.get(i).copied().unwrap_or(0.0)
    }
}

/// Clones share a tape ID and recorded prefix. Grow through the tape methods
/// when identical prefixes have different Hessian modes or pending adjoints.
/// Directly reallocating or replacing `ops` can make such branches
/// indistinguishable, including before the first input is recorded.
#[derive(Debug, PartialEq)]
pub struct ArenaTape<T: Copy = f64> {
    pub ops: Vec<OpRecord<T>>,
    pub mark: usize,
    pub active: bool,
    pub tape_id: u32,
}
impl<T: Copy> ArenaTape<T> {
    #[inline]
    pub(super) fn contains_var(&self, var: &TapeVar<T>) -> bool {
        var.idx == CONST_IDX || (var.tape_id == self.tape_id && (var.idx as usize) < self.ops.len())
    }

    #[inline]
    pub(super) fn check_parent(&self, var: &TapeVar<T>) {
        assert!(
            self.contains_var(var),
            "TapeVar belongs to a different tape or out-of-bounds index"
        );
    }

    fn addresses(&self) -> (usize, usize) {
        let buffer = if self.ops.capacity() == 0 {
            0
        } else {
            self.ops.as_ptr() as usize
        };
        (self as *const Self as usize, buffer)
    }

    pub(super) fn is_active_scope(&self) -> bool {
        ACTIVE_TAPE.get().0 == self as *const Self as usize
    }

    fn begin_active_batch(&self, last_key: OpKey, hessian_enabled: bool, slot_id: Option<u32>) {
        let (tape_ptr, ops_addr) = self.addresses();
        ACTIVE_TAPE.set((tape_ptr, ops_addr));
        ACTIVE_FAST.set(ActiveFastState {
            tape_ptr,
            tape_id: self.tape_id,
            ops_addr,
            ops_len: self.ops.len(),
            last_key,
            hessian_enabled,
            slot_id,
            staged_hess: Vec::new(),
        });
    }
}
impl<T: Copy> Clone for ArenaTape<T> {
    fn clone(&self) -> Self {
        OPTIONAL_STATE_PUBLISHED.store(true, Ordering::Release);
        flush_active_fast(self);
        let mut ops = self.ops.clone();
        if let Some(source) = T::f64_ops(&self.ops) {
            let mut metadata = metadata();
            let source_addr = self.ops.as_ptr() as usize;
            let recover = metadata.checkpoint_recovery(self.tape_id, source_addr, source);
            if self.ops.capacity() == 0 {
                metadata.last_empty_clone = metadata.last_empty_clone.max(self.tape_id);
            }
            let checkpoint = {
                let mut table = checkpoints();
                let id = table.saved_prefix(
                    self.tape_id,
                    source,
                    self.ops.capacity() > 0,
                    recover,
                    (ops.capacity() > 0).then_some(ops.as_ptr() as usize),
                );
                if let Some(id) = id {
                    table.relocate_slot(id, source_addr);
                }
                id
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
            && let Some(ops) = T::f64_ops(&self.ops)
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
        } else if self.mark > 0 && plain_prefixes() && T::f64_ops(&self.ops).is_some() {
            checkpoint_storage().clear_id(self.tape_id);
        }
        self.mark = self.ops.len();
    }
    /// Discard the suffix. Drop its variables before recording again, since
    /// an index reused on the same tape cannot distinguish an old variable.
    pub fn rewind_to_mark(&mut self) {
        self.truncate_to(self.mark, self.mark);
    }
    /// Restore an operation checkpoint, including any second-order records.
    /// Changing the mark discards its pending accumulator.
    pub fn truncate_to(&mut self, len: usize, mark: usize) {
        flush_active_fast(self);
        let previous_mark = self.mark;
        self.ops.truncate(len);
        self.mark = mark.min(self.ops.len());
        let retired_mark = if previous_mark == self.mark {
            0
        } else {
            previous_mark
        };
        if optional_state_published()
            && let Some(ops) = T::f64_ops(&self.ops)
        {
            let mut metadata = metadata();
            let address = self.ops.as_ptr() as usize;
            let pending = {
                let mut checkpoints = checkpoints();
                checkpoints.rewind(
                    self.tape_id,
                    address,
                    ops,
                    self.ops.capacity() > 0,
                    metadata.checkpoint_recovery(self.tape_id, address, ops),
                    retired_mark,
                );
                checkpoints
                    .find(address)
                    .is_some_and(|id| checkpoints.slots.get(id).tape_id == self.tape_id)
            };
            if let Some(id) = metadata.lookup(
                self.tape_id,
                ops,
                self.ops.capacity() > 0,
                self.is_active_scope(),
            ) {
                // A discarded mark cannot inherit a same-prefix clone's sum.
                metadata.slots.get_mut(id).checkpoint_absent = !pending;
            }
        } else if previous_mark > 0
            && plain_prefixes()
            && let Some(ops) = T::f64_ops(&self.ops)
        {
            checkpoint_storage().rewind(
                self.tape_id,
                ops.as_ptr() as usize,
                ops,
                self.ops.capacity() > 0,
                true,
                retired_mark,
            );
        }
    }
    /// Clear the tape and release its optional derivative buffers. The next
    /// recording has a new identity so old variables cannot alias new inputs.
    pub fn clear(&mut self) {
        let next = fresh_tape_id();
        self.release_recording();
        self.tape_id = next;
    }

    fn release_recording(&mut self) {
        flush_active_fast(self);
        if self.is_active_scope() {
            SECOND_ORDER_DEMAND.with(|d| d.set(false));
        }
        if optional_state_published()
            && let Some(ops) = T::f64_ops(&self.ops)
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
            }
        } else if self.mark > 0 && plain_prefixes() && T::f64_ops(&self.ops).is_some() {
            checkpoint_storage().clear_id(self.tape_id);
        }
        self.ops = Vec::new();
        self.mark = 0;
    }
    pub fn hessian_enabled(&self) -> bool {
        if !optional_state_published() {
            return false;
        }
        flush_active_fast(self);
        let Some(ops) = T::f64_ops(&self.ops) else {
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
    pub(super) fn hessian_enabled_readonly(&self) -> bool {
        if !optional_state_published()
            || self.ops.capacity() == 0
            || T::f64_ops(&self.ops).is_none()
        {
            return false;
        }
        let meta = metadata();
        let address = self.ops.as_ptr() as usize;
        if let Some(id) = meta.find(address)
            && meta.slots.get(id).tape_id == self.tape_id
        {
            return meta.slots.get(id).hessian_enabled;
        }
        let empty = self.ops.is_empty() && meta.needs_empty_owner(self.tape_id);
        meta.id_chain(self.tape_id).any(|id| {
            let slot = meta.slots.get(id);
            slot.hessian_enabled && (!empty || slot.ops_len == 0)
        })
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
    pub(super) fn record_with_partials(
        &mut self,
        a: TapeVar<T>,
        b: TapeVar<T>,
        v: T,
        weights: [T; 2],
        hessian: [f64; 3],
    ) -> TapeVar<T> {
        self.check_parent(&a);
        self.check_parent(&b);
        let [mut left, mut right] = weights;
        // Cancel opposing weights before they can erase a smaller adjoint.
        let hessian = if a.idx == b.idx && a.idx != CONST_IDX {
            left.cancel_opposites(&mut right);
            shared_curvature(hessian)
        } else {
            hessian
        };
        self.push_op(
            OpRecord {
                lhs: a.idx,
                rhs: b.idx,
                w_lhs: left,
                w_rhs: right,
            },
            v,
            hessian,
        )
        .0
    }
    pub(super) fn push_op(
        &mut self,
        op: OpRecord<T>,
        v: T,
        hessian: [f64; 3],
    ) -> (TapeVar<T>, bool) {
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
        if T::f64_ops(&self.ops).is_some() && had_alloc && self.ops.len() < self.ops.capacity() {
            let fast = ACTIVE_FAST.with(|fast| {
                let mut state = fast.borrow_mut();
                if !state.matches(self) {
                    return None;
                }
                // Capacity was checked before pushing: allocation identity cannot change.
                self.ops.push(op);
                let key = T::f64_ops(&self.ops).unwrap()[idx as usize].key();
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
                let last_key = T::f64_ops(&self.ops).map_or((0, 0, 0, 0), prefix_last_key);
                self.begin_active_batch(last_key, false, None);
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
        if let Some(ops) = T::f64_ops(&self.ops) {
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
            let mut source = if !had_alloc {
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
                    if let Some(id) = source {
                        metadata.relocate(id, address);
                    }
                }
            }
            if idx == 0 && source.is_none() && self.tape_id <= metadata.last_empty_clone {
                source = Some(metadata.create_empty_owner(
                    self.tape_id,
                    address,
                    self.is_active_scope(),
                ));
            }
            let key = T::f64_ops(&self.ops).unwrap()[idx as usize].key();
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
                self.begin_active_batch(key, hessian_enabled, source);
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
    /// Pass a zeroed scratch prefix on each path for a separate accumulator,
    /// or reuse the same rounded prefix in place after rewinding. Call
    /// `set_mark` to reset a running sum, including one rounded entirely to zero.
    /// Exact snapshots have no fixed prefix, limb or pending-checkpoint limit.
    /// Clear the tape to release abandoned continuations and overflow storage.
    /// Moves, clones and automatic growth during recording preserve snapshots.
    /// Avoid direct reallocation (such as `ops.reserve`) or replacement of the
    /// public `ops` buffer while same-prefix clones have pending sums. Different
    /// continuations can have identical rounded seeds and become indistinguishable.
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
        let Some(ops) = T::f64_ops(&self.ops) else {
            self.propagate_plain(adjoints, end, start);
            return;
        };
        let adjoints = T::f64_adjoints(adjoints).unwrap();
        let address = self.ops.as_ptr() as usize;
        let (incoming, nodes, recover) =
            if optional_state_published() || ops.iter().any(|op| op.jet_uid().is_some()) {
                // A rewind can remove every Jet2 node while its wide prefix seed
                // remains necessary. Recover that seed before checking for jets.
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
                let saving_mark = start > 0 && start == self.mark;
                if (incoming.is_some() || end == self.mark || saving_mark)
                    && let Some(id) = metadata.find(address)
                    && metadata.slots.get(id).tape_id == self.tape_id
                {
                    metadata.slots.get_mut(id).checkpoint_absent = !saving_mark;
                }
                (incoming, nodes, recover)
            } else {
                if end == self.mark && plain_prefixes() {
                    checkpoint_storage().clear_id(self.tape_id);
                }
                (None, None, true)
            };
        let incoming = incoming.or_else(|| {
            if start == 0
                || start != self.mark
                || !plain_prefixes()
                || adjoints[..start].iter().all(|&x| x.to_bits() == 0)
            {
                return None;
            }
            let mut prefix = checkpoint_storage().resume_mark(
                self.tape_id,
                &ops[..start],
                recover,
                &adjoints[..start],
            )?;
            prefix.extend(adjoints[start..end].iter().copied().map(WideVal::from_f64));
            Some(prefix)
        });
        let has_local_jet =
            nodes.is_some() && depends_on_jet(&ops[..end], start, |k| adjoints[k] != 0.);
        let bar = if incoming.is_none() && !has_local_jet {
            let Some(restart) = reverse_block(ops, adjoints, end, start, f64::accumulate) else {
                if start > 0 && start == self.mark {
                    checkpoint_storage().save_prefix(
                        self.tape_id,
                        address,
                        &ops[..start],
                        recover,
                        None,
                        &adjoints[..start],
                    );
                }
                return;
            };
            let mut bar: Vec<_> = adjoints[..restart]
                .iter()
                .copied()
                .map(ScaledJetCoeff::from_f64)
                .collect();
            reverse_block(ops, &mut bar, restart, start, ScaledJetCoeff::accumulate);
            for (dst, x) in adjoints.iter_mut().zip(&bar) {
                *dst = x.to_f64();
            }
            bar[..start]
                .iter()
                .map(|&x| {
                    let mut value = WideVal::default();
                    value.add_coeff(x);
                    value
                })
                .collect()
        } else if start == 0 && incoming.is_none() {
            let values = rounded_gradient(
                &ops[..end],
                &nodes.as_ref().unwrap().nodes,
                &adjoints[..end],
            );
            adjoints[..end].copy_from_slice(&values);
            Vec::new()
        } else {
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
                nodes.as_ref().map_or(&empty, |n| &n.nodes),
                adjoints,
            );
            bar
        };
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

// Only ancestors of a seeded output choose the sweep arithmetic. Trace
// both operands even for a zero first partial, which can carry curvature.
pub(super) fn depends_on_jet(
    ops: &[OpRecord<f64>],
    start: usize,
    seeded: impl Fn(usize) -> bool,
) -> bool {
    let Some(offset) = ops[start..].iter().position(|op| op.jet_uid().is_some()) else {
        return false;
    };
    let first = start + offset;
    let mut needed = vec![false; ops.len() - first];
    for k in (first..ops.len()).rev() {
        if !needed[k - first] && !seeded(k) {
            continue;
        }
        let op = &ops[k];
        if op.jet_uid().is_some() {
            return true;
        }
        for i in [op.lhs, op.rhs] {
            let i = i as usize;
            if (first..k).contains(&i) {
                needed[i - first] = true;
            }
        }
    }
    false
}

trait PlainSweep<T> {
    fn propagate_plain(&self, adjoints: &mut [T], end: usize, start: usize);
}

impl<T: Copy + Default + PartialEq + AddAssign + Mul<Output = T>> PlainSweep<T> for ArenaTape<T> {
    default fn propagate_plain(&self, adjoints: &mut [T], end: usize, start: usize) {
        reverse_block(&self.ops, adjoints, end, start, |mut old, seed, w| {
            old += seed * w;
            Some(old)
        });
    }
}
impl PlainSweep<crate::F64x8> for ArenaTape<crate::F64x8> {
    fn propagate_plain(&self, adjoints: &mut [crate::F64x8], end: usize, start: usize) {
        self.propagate_range_masked(adjoints, end, start);
    }
}

// On range loss return the exclusive end of the remaining prefix.
#[inline]
pub(super) fn reverse_block<T: Copy + Default + PartialEq, S: Copy + Default + PartialEq>(
    ops: &[OpRecord<T>],
    adjoints: &mut [S],
    end: usize,
    start: usize,
    accumulate: impl Fn(S, S, T) -> Option<S>,
) -> Option<usize> {
    for (k, op) in ops[start..end].iter().enumerate().rev() {
        let i = start + k;
        let a = adjoints[i];
        if a.inactive() {
            continue;
        }
        let previous = if op.lhs != CONST_IDX && !op.w_lhs.inactive() {
            let lhs = &mut adjoints[op.lhs as usize];
            let Some(next) = accumulate(*lhs, a, op.w_lhs) else {
                return Some(i + 1);
            };
            Some(std::mem::replace(lhs, next))
        } else {
            None
        };
        if op.rhs != CONST_IDX && !op.w_rhs.inactive() {
            let rhs = &mut adjoints[op.rhs as usize];
            let Some(next) = accumulate(*rhs, a, op.w_rhs) else {
                // Replay both contributions, even when the parents alias.
                if let Some(old) = previous {
                    adjoints[op.lhs as usize] = old;
                }
                return Some(i + 1);
            };
            *rhs = next;
        }
    }
    None
}
pub(super) struct ActiveFastState {
    pub(super) tape_ptr: usize,
    tape_id: u32,
    ops_addr: usize,
    ops_len: usize,
    last_key: OpKey,
    hessian_enabled: bool,
    // Retain the source identity even if public Vec movement detaches its address.
    slot_id: Option<u32>,
    pub(super) staged_hess: Vec<(OpKey, [f64; 3])>,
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
    pub(super) fn matches<T: Copy>(&self, tape: &ArenaTape<T>) -> bool {
        self.tape_ptr == tape as *const _ as usize
            && self.tape_id == tape.tape_id
            && self.ops_addr == tape.ops.as_ptr() as usize
            && self.ops_len == tape.ops.len()
            && T::f64_ops(&tape.ops).is_some_and(|ops| self.last_key == prefix_last_key(ops))
    }

    pub(super) fn take_for<T: Copy>(tape: &ArenaTape<T>) -> Option<Self> {
        ACTIVE_FAST
            .try_with(|fast| {
                let mut state = fast.borrow_mut();
                // A callback may move the tape itself or reserve its public Vec.
                // Same-ID clones can also safely flush the active owner's pending batch.
                (state.tape_ptr != 0
                    && (state.tape_ptr == tape as *const _ as usize
                        || state.tape_id == tape.tape_id))
                    .then(|| std::mem::replace(&mut *state, Self::EMPTY))
            })
            .ok()
            .flatten()
    }

    pub(super) fn flush(&mut self, metadata: &mut StaticMetadata) -> Option<u32> {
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

fn sync_active_fast<T: Copy>(tape: &ArenaTape<T>) -> Option<ActiveFastState> {
    let mut batch = ActiveFastState::take_for(tape);
    if let Some(state) = batch.as_mut()
        && state.slot_id.is_some()
    {
        state.flush(&mut metadata());
    }
    // A callback can reserve or replace the operation buffer before its next
    // tape operation. Carry its checkpoint across before a same-prefix clone
    // can supply a different seed. Normal recording growth tracks its own moves.
    let (owner, previous) = ACTIVE_TAPE.get();
    let (ptr, address) = tape.addresses();
    if owner == ptr && address != previous {
        ACTIVE_TAPE.set((owner, address));
        if optional_state_published()
            && tape.ops.capacity() > 0
            && let Some(ops) = T::f64_ops(&tape.ops)
        {
            metadata().relocate_active_buffer(tape.tape_id, previous, ops);
        }
    }
    batch
}

pub(super) fn flush_active_fast<T: Copy>(tape: &ArenaTape<T>) {
    sync_active_fast(tape);
}

// Flush on normal return and unwinding, while the active tape still has its identity.
struct ActiveFastBoundary<'a>(&'a mut Option<ArenaTape>);

impl Drop for ActiveFastBoundary<'_> {
    fn drop(&mut self) {
        if GUARDS.with_borrow_mut(|stack| {
            if !stack.close_after_borrow {
                return false;
            }
            stack.pop(self.0, ArenaTape::release_recording);
            resume_active(self.0);
            true
        }) {
            return;
        }
        let Some(tape) = self.0.as_ref() else {
            return;
        };
        let demand = if let Some(batch) = sync_active_fast(tape).filter(|state| state.matches(tape))
        {
            let enabled = batch.hessian_enabled;
            ACTIVE_FAST.set(batch);
            enabled
        } else {
            tape.hessian_enabled_readonly()
        };
        SECOND_ORDER_DEMAND.set(demand);
    }
}

struct CheckpointRollbackGuard(Option<u32>);

impl Drop for CheckpointRollbackGuard {
    fn drop(&mut self) {
        if let Some(id) = self.0.take() {
            checkpoint_storage().discard_snapshot(id);
        }
    }
}

thread_local! {
    pub(super) static SECOND_ORDER_DEMAND: Cell<bool> = const { Cell::new(true) };
    pub(super) static ACTIVE: RefCell<Option<ArenaTape<f64>>> = const { RefCell::new(None) };
    static GUARDS: RefCell<super::GuardStack<ArenaTape>> = const { RefCell::new(super::GuardStack::new()) };
    // Active tape and operation buffer addresses are compared only, never dereferenced.
    static ACTIVE_TAPE: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    pub(super) static ACTIVE_FAST: RefCell<ActiveFastState> = const { RefCell::new(ActiveFastState::EMPTY) };
}

fn set_active(slot: &Option<ArenaTape>, second_order: bool) {
    SECOND_ORDER_DEMAND.set(second_order);
    ACTIVE_TAPE.set(slot.as_ref().map_or((0, 0), ArenaTape::addresses));
}

fn resume_active(slot: &Option<ArenaTape>) {
    // Read the suspended mode without relocating its pending checkpoint.
    set_active(
        slot,
        slot.as_ref()
            .is_none_or(ArenaTape::hessian_enabled_readonly),
    );
}

fn finish_recording(tape: &mut ArenaTape) {
    if optional_state_published() {
        metadata().finish(tape);
    } else {
        flush_active_fast(tape);
    }
}

pub struct TapeScope;
/// A thread-local recording. Closing the innermost guard restores the previous
/// live scope, including during unwinding. Closing an outer guard leaves the
/// inner recording active.
/// Call [`stop`](Self::stop) on the recording thread before moving the tape.
///
/// ```compile_fail,E0277
/// let guard = ql_ad::TapeScope::guard();
/// std::thread::spawn(move || drop(guard));
/// ```
///
/// ```
/// let tape = ql_ad::TapeScope::guard().stop().unwrap();
/// std::thread::spawn(move || drop(tape)).join().unwrap();
/// ```
pub struct TapeGuard {
    id: Option<u32>,
    _thread_bound: PhantomData<std::rc::Rc<()>>,
}
impl TapeGuard {
    /// Return the tape recorded in this scope, if still present.
    /// Inside its own `with_active` callback this returns `None` and releases
    /// the borrowed tape when the callback exits.
    pub fn stop(mut self) -> Option<ArenaTape<f64>> {
        self.close(finish_recording)
    }

    fn close(&mut self, finish: fn(&mut ArenaTape)) -> Option<ArenaTape> {
        super::GuardStack::close(&GUARDS, &ACTIVE, self.id.take()?, finish, resume_active)
    }
}
impl Drop for TapeGuard {
    fn drop(&mut self) {
        self.close(ArenaTape::release_recording);
    }
}
impl TapeScope {
    /// Evaluate a scalar function once and return its value and gradient in
    /// input order. The recording is isolated from any surrounding tape.
    ///
    /// ```
    /// use ql_ad::TapeScope;
    /// let (pv, risk) = TapeScope::value_and_gradient(&[100., 0.95], |x| x[0] * x[1]);
    /// assert_eq!((pv, risk), (95., vec![0.95, 100.]));
    /// ```
    ///
    /// # Panics
    /// The callback must keep this recording active and return a constant or
    /// a variable from this recording.
    pub fn value_and_gradient(
        values: &[f64],
        evaluate: impl FnOnce(&[TapeVar]) -> TapeVar,
    ) -> (f64, Vec<f64>) {
        Self::try_value_and_gradient(values, |x| Ok::<_, std::convert::Infallible>(evaluate(x)))
            .unwrap_or_else(|never| match never {})
    }

    /// Record a fallible calculation in isolation. An error skips the reverse
    /// sweep and restores the surrounding scope before reaching the caller.
    ///
    /// # Panics
    /// On success the same recording and output requirements apply as for
    /// [`Self::value_and_gradient`].
    pub fn try_value_and_gradient<E>(
        values: &[f64],
        evaluate: impl FnOnce(&[TapeVar]) -> Result<TapeVar, E>,
    ) -> Result<(f64, Vec<f64>), E> {
        let _scope = Self::guard_with_capacity(values.len());
        let inputs: Vec<_> = Self::with_active(|t| values.iter().map(|&v| t.input(v)).collect());
        let output = evaluate(&inputs)?;
        let adjoints = Self::gradient_from(output);
        Ok((
            output.val,
            inputs.into_iter().map(|x| adjoints.gradient(x)).collect(),
        ))
    }

    /// Replace the active recording in the current scope with a fresh tape.
    ///
    /// Outer suspended [`TapeGuard`] scopes remain preserved on the guard stack
    /// and are restored when the enclosing guard closes. Panics if called while
    /// the active tape is borrowed inside [`Self::with_active`].
    pub fn start_recording() {
        Self::start_recording_with_capacity(0);
    }
    /// Replace the active recording in the current scope with a fresh tape of
    /// preallocated `capacity`.
    ///
    /// Outer suspended [`TapeGuard`] scopes remain preserved on the guard stack
    /// and are restored when the enclosing guard closes. Panics if called while
    /// the active tape is borrowed inside [`Self::with_active`].
    pub fn start_recording_with_capacity(capacity: usize) {
        let tape = ArenaTape::with_capacity(capacity);
        ACTIVE.with(|a| {
            let mut slot = a.try_borrow_mut().expect(
                "cannot call TapeScope::start_recording while the active tape is borrowed inside TapeScope::with_active",
            );
            if let Some(previous) = slot.as_mut() {
                previous.release_recording();
            }
            *slot = Some(tape);
            set_active(&slot, false);
        });
    }
    /// Stop and return the active recording in the current scope, if any.
    ///
    /// Panics if called while the active tape is borrowed inside [`Self::with_active`].
    pub fn stop_recording() -> Option<ArenaTape<f64>> {
        ACTIVE.with(|a| {
            let mut slot = a.try_borrow_mut().expect(
                "cannot call TapeScope::stop_recording while the active tape is borrowed inside TapeScope::with_active",
            );
            if let Some(tape) = slot.as_mut() {
                finish_recording(tape);
            }
            let tape = slot.take();
            set_active(&slot, true);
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
            let boundary = ActiveFastBoundary(&mut slot);
            Some(f(boundary.0.as_mut()?))
        })
    }
    /// Restore the derivative order, mark, adjoints and length on `Err` or unwinding
    /// if the callback kept the same tape and its recorded prefix.
    pub fn rollback_on_err<R, E, F: FnOnce() -> Result<R, E>>(f: F) -> Result<R, E> {
        Self::with_checkpoint(f, Result::is_err)
    }

    /// Discard trial operations on return or unwinding if the original tape
    /// and its prefix remain intact.
    /// Return detached values such as prices or slopes. Variables created in
    /// the trial are invalid after the recorded prefix is restored.
    pub fn probe<R>(f: impl FnOnce() -> R) -> R {
        Self::with_checkpoint(f, |_| true)
    }

    fn with_checkpoint<R>(f: impl FnOnce() -> R, rollback: impl FnOnce(&R) -> bool) -> R {
        let mut cp_guard = CheckpointRollbackGuard(None);
        let Some((tape_id, len, mark, second_order)) = ACTIVE.with(|a| {
            let slot = a.borrow();
            let t = slot.as_ref()?;
            let len = t.ops.len();
            let mark = t.mark;
            if (optional_state_published() || (mark > 0 && plain_prefixes()))
                && t.ops.capacity() > 0
            {
                let address = t.ops.as_ptr() as usize;
                let recover = !optional_state_published()
                    || metadata().checkpoint_recovery(t.tape_id, address, &t.ops);
                cp_guard.0 = checkpoint_storage().snapshot_for_rollback(t.tape_id, &t.ops, recover);
            }
            Some((t.tape_id, len, mark, SECOND_ORDER_DEMAND.get()))
        }) else {
            return f();
        };
        super::with_rollback(f, rollback, || {
            let _ = Self::try_with_active(|t| {
                if t.tape_id != tape_id || t.len() < len {
                    return;
                }
                t.truncate_to(len, mark);
                if optional_state_published() && t.ops.capacity() > 0 {
                    // A trial can seed a previously empty prefix accumulator.
                    let saved = cp_guard.0.take();
                    let address = t.ops.as_ptr() as usize;
                    let mut meta = metadata();
                    checkpoints().restore_snapshot(saved, t.tape_id, address);
                    if let Some(mid) = meta.find(address)
                        && meta.slots.get(mid).tape_id == t.tape_id
                    {
                        if !second_order && meta.slots.get(mid).hessian_enabled {
                            meta.undo_hessian_enable(mid);
                        }
                        meta.slots.get_mut(mid).checkpoint_absent = saved.is_none();
                    }
                } else if plain_prefixes() && t.ops.capacity() > 0 {
                    checkpoint_storage().restore_snapshot(
                        cp_guard.0.take(),
                        t.tape_id,
                        t.ops.as_ptr() as usize,
                    );
                }
            });
        })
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
        let next = ArenaTape::with_capacity(capacity);
        let id = next.tape_id;
        ACTIVE.with_borrow_mut(|slot| {
            if let Some(tape) = slot.as_ref() {
                flush_active_fast(tape);
            }
            GUARDS.with_borrow_mut(|stack| stack.enter(slot, id, next));
            set_active(slot, false);
        });
        let guard = TapeGuard {
            id: Some(id),
            _thread_bound: PhantomData,
        };
        if hessian {
            Self::with_active(ArenaTape::enable_hessian);
        }
        guard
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
