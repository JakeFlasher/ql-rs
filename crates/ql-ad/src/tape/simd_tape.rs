//! 8-lane portable-SIMD reverse-mode automatic differentiation over [`ArenaTape<F64x8>`].
//!
//! Reuses [`ArenaTape`] and [`TapeVar`] from [`super::arena_core`] with `T = F64x8` via
//! [`TapeVar8`], adding scoped recording ([`SimdTapeScope`], [`SimdTapeGuard`]),
//! branchless NaN-safe lane-masked reverse sweeps ([`ArenaTape::propagate_range_masked`]),
//! and constant-memory prefix checkpointing ([`SimdAdjointAccumulator`]).

use super::arena_core::{ArenaTape, CONST_IDX, TapeVar};
use crate::scalar::{F64x8, SimdReal, simd_erf_exact, simd_erfc_exact};
use core::simd::prelude::{SimdFloat, SimdInt, SimdOrd, SimdPartialEq, SimdPartialOrd, SimdUint};
use core::simd::{Mask, Select, Simd};
use std::cell::RefCell;
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Deref, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::simd::StdFloat;

const ZERO: F64x8 = Simd::splat(0.0);
const ONE: F64x8 = Simd::splat(1.0);
const NEG_ONE: F64x8 = Simd::splat(-1.0);

/// 8-lane portable-SIMD reverse-mode tape variable wrapping [`TapeVar<F64x8>`].
///
/// Wrapping `TapeVar<F64x8>` keeps 8-lane inherent methods distinct from scalar
/// [`TapeVar<f64>`] trait resolution while exposing `val`, `idx`, and `tape_id` via [`Deref`].
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default)]
pub struct TapeVar8(pub TapeVar<F64x8>);

impl Deref for TapeVar8 {
    type Target = TapeVar<F64x8>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl From<TapeVar<F64x8>> for TapeVar8 {
    fn from(raw: TapeVar<F64x8>) -> Self {
        Self(raw)
    }
}
impl From<TapeVar8> for TapeVar<F64x8> {
    fn from(var: TapeVar8) -> Self {
        var.0
    }
}
impl PartialEq for TapeVar8 {
    fn eq(&self, other: &Self) -> bool {
        self.0.val == other.0.val
    }
}
impl fmt::Display for TapeVar8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0.val.to_array())
    }
}

/// Deterministic left-to-right horizontal sum of an 8-lane [`F64x8`] vector.
pub fn sum_simd_lanes(v: F64x8) -> f64 {
    v.to_array().into_iter().fold(0.0, |acc, lane| acc + lane)
}

/// Result of an 8-lane SIMD reverse-mode adjoint sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct SimdAdjointResult {
    pub adjoints: Vec<F64x8>,
    pub output: u32,
    pub tape_id: u32,
}

impl SimdAdjointResult {
    /// Extract the 8-lane adjoint vector for `var`, asserting tape identity.
    pub fn gradient(&self, var: impl Into<TapeVar<F64x8>>) -> F64x8 {
        self.try_gradient(var).expect("cross-tape variable")
    }
    /// Fallible variant of [`Self::gradient`] returning an error on cross-tape variables.
    pub fn try_gradient(&self, var: impl Into<TapeVar<F64x8>>) -> Result<F64x8, &'static str> {
        let var = var.into();
        if var.idx != CONST_IDX && var.tape_id != self.tape_id {
            return Err("cross-tape variable");
        }
        Ok(if var.idx == CONST_IDX {
            ZERO
        } else {
            self.get(var.idx as usize)
        })
    }
    /// Lane-summed scalar adjoint for `var`, asserting tape identity.
    pub fn gradient_sum(&self, var: impl Into<TapeVar<F64x8>>) -> f64 {
        sum_simd_lanes(self.gradient(var))
    }
    /// Direct indexed access to node `i`'s 8-lane adjoint vector.
    pub fn get(&self, i: usize) -> F64x8 {
        self.adjoints.get(i).copied().unwrap_or(ZERO)
    }
    /// Deterministic horizontal lane sum of node `idx`'s 8-lane adjoint vector.
    pub fn reduce_lanes_to_f64(&self, idx: u32) -> f64 {
        if idx == CONST_IDX {
            0.0
        } else {
            sum_simd_lanes(self.get(idx as usize))
        }
    }
}

/// Reusable adjoint buffer for constant-memory prefix-checkpointed batch sweeps
/// over [`ArenaTape<F64x8>`]. Derefs to [`SimdAdjointResult`] for gradient access.
#[derive(Debug, Clone, PartialEq)]
pub struct SimdAdjointAccumulator {
    result: SimdAdjointResult,
    mark: usize,
}

impl Default for SimdAdjointAccumulator {
    fn default() -> Self {
        let result = SimdAdjointResult {
            adjoints: Vec::new(),
            output: CONST_IDX,
            tape_id: 0,
        };
        Self { result, mark: 0 }
    }
}

impl Deref for SimdAdjointAccumulator {
    type Target = SimdAdjointResult;
    fn deref(&self) -> &Self::Target {
        &self.result
    }
}

impl SimdAdjointAccumulator {
    /// Create an empty accumulator (auto-initializes on first use if unreset).
    pub fn new() -> Self {
        Self::default()
    }
    /// Clear all accumulated adjoints and detach from any tape.
    pub fn clear(&mut self) {
        self.result.adjoints.clear();
        self.result.tape_id = 0;
        self.mark = 0;
    }
    /// Reset prefix adjoints to zero for `tape`'s current mark, reusing buffer capacity.
    pub fn reset_for_mark(&mut self, tape: &ArenaTape<F64x8>) {
        self.mark = tape.mark();
        self.result.tape_id = tape.tape_id;
        self.result.adjoints.clear();
        self.result.adjoints.resize(self.mark, ZERO);
    }
    /// Propagate unit adjoints from `out` back to `tape.mark()`, accumulating into
    /// prefix nodes while clearing suffix adjoints.
    pub fn propagate_to_mark(&mut self, tape: &ArenaTape<F64x8>, out: impl Into<TapeVar<F64x8>>) {
        self.propagate_to_mark_with_seed(tape, out, ONE);
    }
    /// Propagate custom per-lane `seed` adjoints from `out` back to `tape.mark()`.
    pub fn propagate_to_mark_with_seed(
        &mut self,
        tape: &ArenaTape<F64x8>,
        out: impl Into<TapeVar<F64x8>>,
        seed: F64x8,
    ) {
        self.try_propagate_to_mark_with_seed(tape, out, seed)
            .expect("invalid output or tape mark for SIMD adjoint accumulation");
    }
    /// Fallible propagation from `out` with custom per-lane `seed` back to `tape.mark()`.
    /// Invalid outputs and marks leave the accumulator unchanged.
    pub fn try_propagate_to_mark_with_seed(
        &mut self,
        tape: &ArenaTape<F64x8>,
        out: impl Into<TapeVar<F64x8>>,
        seed: F64x8,
    ) -> Result<(), &'static str> {
        let out = out.into();
        if self.result.tape_id != 0 {
            if self.result.tape_id != tape.tape_id {
                return Err("SIMD adjoint accumulator belongs to a different tape");
            }
            if self.mark != tape.mark() {
                return Err("SIMD tape mark changed since accumulator reset");
            }
        }
        if tape.mark() > tape.len() {
            return Err("SIMD tape mark out of bounds");
        }
        if !tape.contains_var(&out) {
            return Err(if out.tape_id != tape.tape_id {
                "cross-tape variable"
            } else {
                "output variable index out of bounds for tape"
            });
        }
        if self.result.tape_id == 0 {
            self.reset_for_mark(tape);
        }
        if out.idx == CONST_IDX {
            return Ok(());
        }
        let idx = out.idx as usize;
        if idx < self.mark {
            let cur = self.result.adjoints[idx];
            self.result.adjoints[idx] = seed.simd_ne(ZERO).select(cur + seed, cur);
            return Ok(());
        }
        let end = idx + 1;
        debug_assert_eq!(self.result.adjoints.len(), self.mark);
        self.result.adjoints.resize(end, ZERO);
        self.result.adjoints[idx] = seed;
        tape.propagate_range_masked(&mut self.result.adjoints, end, self.mark);
        self.result.adjoints.truncate(self.mark);
        Ok(())
    }
    /// Finalize prefix checkpointing by sweeping accumulated adjoints from `mark` down to `0`.
    pub fn propagate_mark_to_start(&mut self, tape: &ArenaTape<F64x8>) {
        if self.result.tape_id == 0 {
            self.reset_for_mark(tape);
            return;
        }
        assert_eq!(self.result.tape_id, tape.tape_id, "cross-tape accumulator");
        assert_eq!(self.mark, tape.mark(), "tape mark changed");
        tape.propagate_range_masked(&mut self.result.adjoints, self.mark, 0);
    }
    /// Convert this accumulator into an owned [`SimdAdjointResult`].
    pub fn into_result(self) -> SimdAdjointResult {
        self.result
    }
}

impl ArenaTape<F64x8> {
    /// Register a scalar input broadcast across all 8 SIMD lanes.
    pub fn input_splat(&mut self, v: f64) -> TapeVar8 {
        TapeVar8(self.input(F64x8::splat(v)))
    }
    /// Register a lane-specific 8-wide input vector.
    pub fn input_lanes(&mut self, v: F64x8) -> TapeVar8 {
        TapeVar8(self.input(v))
    }
    /// Branchless lane-masked reverse sweep over `ops[to..from]`.
    ///
    /// Updates each lane only when both incoming adjoint `a` and local partial `w` are
    /// nonzero, preventing `0.0 * NaN` and `0.0 * Inf` bleed from inactive branches of
    /// `select_ge_zero`, `min_val`, and `max_val` while retaining genuine active `NaN`s.
    pub fn propagate_range_masked(&self, adjoints: &mut [F64x8], from: usize, to: usize) {
        let end = from.min(self.ops.len()).min(adjoints.len());
        let start = to.min(end);
        for (k, op) in self.ops[start..end].iter().enumerate().rev() {
            let a = adjoints[start + k];
            let a_nz = a.simd_ne(ZERO);
            if !a_nz.any() {
                continue;
            }
            if op.lhs != CONST_IDX {
                let active = a_nz & op.w_lhs.simd_ne(ZERO);
                let dst = &mut adjoints[op.lhs as usize];
                *dst = active.select(*dst + a * op.w_lhs, *dst);
            }
            if op.rhs != CONST_IDX {
                let active = a_nz & op.w_rhs.simd_ne(ZERO);
                let dst = &mut adjoints[op.rhs as usize];
                *dst = active.select(*dst + a * op.w_rhs, *dst);
            }
        }
    }
    /// Branchless lane-masked reverse sweep from the tape end down to `self.mark()`.
    pub fn propagate_to_mark_masked(&self, adjoints: &mut [F64x8]) {
        self.propagate_range_masked(adjoints, self.ops.len(), self.mark);
    }
    /// Branchless lane-masked reverse sweep from `self.mark()` down to `0`.
    pub fn propagate_mark_to_start_masked(&self, adjoints: &mut [F64x8]) {
        self.propagate_range_masked(adjoints, self.mark, 0);
    }
    /// Deterministic horizontal lane sum of `adjoints[idx]`.
    pub fn reduce_lanes_to_f64(adjoints: &[F64x8], idx: u32) -> f64 {
        if idx == CONST_IDX {
            0.0
        } else {
            adjoints
                .get(idx as usize)
                .copied()
                .map_or(0.0, sum_simd_lanes)
        }
    }
    /// Fallible full masked reverse sweep from `output` with unit per-lane seeds.
    pub fn try_gradient_from(
        &self,
        output: impl Into<TapeVar<F64x8>>,
    ) -> Option<SimdAdjointResult> {
        self.try_gradient_from_with_seed(output, ONE)
    }
    /// Fallible full masked reverse sweep from `output` with custom per-lane `seed`.
    pub fn try_gradient_from_with_seed(
        &self,
        output: impl Into<TapeVar<F64x8>>,
        seed: F64x8,
    ) -> Option<SimdAdjointResult> {
        let output = output.into();
        if !self.contains_var(&output) {
            return None;
        }
        let mut adjoints = vec![ZERO; self.ops.len()];
        if output.idx != CONST_IDX {
            adjoints[output.idx as usize] = seed;
            self.propagate_range_masked(&mut adjoints, output.idx as usize + 1, 0);
        }
        Some(SimdAdjointResult {
            adjoints,
            output: output.idx,
            tape_id: self.tape_id,
        })
    }
    /// Full masked reverse sweep from `output` with unit per-lane seeds.
    pub fn gradient_from(&self, output: impl Into<TapeVar<F64x8>>) -> SimdAdjointResult {
        self.try_gradient_from(output)
            .expect("output variable belongs to a different or truncated SIMD tape")
    }
}

struct ActiveSimdTape {
    tape: ArenaTape<F64x8>,
    acc: SimdAdjointAccumulator,
}

impl ActiveSimdTape {
    fn sync_mark(&mut self) {
        if self.tape.mark() > self.tape.len() {
            return;
        }
        if self.acc.result.tape_id != self.tape.tape_id || self.acc.mark != self.tape.mark() {
            self.acc.reset_for_mark(&self.tape);
        }
    }
}

thread_local! {
    static SIMD_ACTIVE: RefCell<Option<ActiveSimdTape>> = const { RefCell::new(None) };
    static GUARDS: RefCell<super::GuardStack<ActiveSimdTape>> = const { RefCell::new(super::GuardStack::new()) };
}

fn with_active_ref<R>(f: impl FnOnce(&ActiveSimdTape) -> R) -> Option<R> {
    SIMD_ACTIVE.with(|cell| cell.borrow().as_ref().map(f))
}
fn with_active_mut<R>(f: impl FnOnce(&mut ActiveSimdTape) -> R) -> Option<R> {
    SIMD_ACTIVE.with(|cell| cell.borrow_mut().as_mut().map(f))
}

struct SimdBorrow<'a>(&'a mut Option<ActiveSimdTape>);

impl Drop for SimdBorrow<'_> {
    fn drop(&mut self) {
        GUARDS.with_borrow_mut(|stack| {
            if stack.close_after_borrow {
                stack.pop(self.0, |_| {});
            } else if let Some(state) = self.0
                && state.acc.result.tape_id != 0
            {
                state.sync_mark();
            }
        });
    }
}

/// Thread-local scope controller for 8-lane SIMD reverse-mode tapes ([`ArenaTape<F64x8>`]).
pub struct SimdTapeScope;

/// A thread-local SIMD recording. Closing an outer guard leaves the inner tape active.
/// Call [`stop`](Self::stop) on the recording thread before moving the tape.
///
/// ```compile_fail,E0277
/// let guard = ql_ad::SimdTapeScope::guard();
/// std::thread::spawn(move || drop(guard));
/// ```
///
/// ```
/// let tape = ql_ad::SimdTapeScope::guard().stop().unwrap();
/// std::thread::spawn(move || drop(tape)).join().unwrap();
/// ```
pub struct SimdTapeGuard {
    id: Option<u32>,
    _thread_bound: PhantomData<std::rc::Rc<()>>,
}

impl SimdTapeGuard {
    /// Return the tape recorded in this scope, if still present.
    /// Inside its own `with_active` callback this returns `None` and releases
    /// the borrowed tape when the callback exits.
    pub fn stop(mut self) -> Option<ArenaTape<F64x8>> {
        self.close().map(|state| state.tape)
    }

    fn close(&mut self) -> Option<ActiveSimdTape> {
        super::GuardStack::close(&GUARDS, &SIMD_ACTIVE, self.id.take()?, |_| {}, |_| {})
    }
}

impl Drop for SimdTapeGuard {
    fn drop(&mut self) {
        self.close();
    }
}

impl SimdTapeScope {
    /// Replace the active 8-lane SIMD recording in the current scope with a fresh tape.
    ///
    /// Outer suspended [`SimdTapeGuard`] scopes remain preserved on the guard stack
    /// and are restored when the enclosing guard closes. Panics if called while the
    /// active SIMD tape is borrowed inside [`Self::with_active`].
    pub fn start_recording() {
        Self::start_recording_with_capacity(0);
    }
    /// Replace the active 8-lane SIMD recording in the current scope with a fresh tape
    /// of preallocated `capacity`.
    ///
    /// Outer suspended [`SimdTapeGuard`] scopes remain preserved on the guard stack
    /// and are restored when the enclosing guard closes. Panics if called while the
    /// active SIMD tape is borrowed inside [`Self::with_active`].
    pub fn start_recording_with_capacity(capacity: usize) {
        let next = ActiveSimdTape {
            tape: ArenaTape::with_capacity(capacity),
            acc: SimdAdjointAccumulator::new(),
        };
        SIMD_ACTIVE.with(|cell| {
            let mut slot = cell.try_borrow_mut().expect(
                "cannot call SimdTapeScope::start_recording while the active SIMD tape is borrowed inside SimdTapeScope::with_active",
            );
            *slot = Some(next);
        });
    }
    /// Stop and return the active 8-lane SIMD tape in the current scope, if any.
    ///
    /// Panics if called while the active SIMD tape is borrowed inside [`Self::with_active`].
    pub fn stop_recording() -> Option<ArenaTape<F64x8>> {
        SIMD_ACTIVE.with(|cell| {
            let mut slot = cell.try_borrow_mut().expect(
                "cannot call SimdTapeScope::stop_recording while the active SIMD tape is borrowed inside SimdTapeScope::with_active",
            );
            slot.take().map(|state| state.tape)
        })
    }
    /// Create a scoped RAII guard activating a fresh 8-lane SIMD tape.
    pub fn guard() -> SimdTapeGuard {
        Self::guard_with_capacity(0)
    }
    /// Create a scoped RAII guard activating a fresh 8-lane SIMD tape with preallocated capacity.
    pub fn guard_with_capacity(capacity: usize) -> SimdTapeGuard {
        let next = ActiveSimdTape {
            tape: ArenaTape::with_capacity(capacity),
            acc: SimdAdjointAccumulator::new(),
        };
        let id = next.tape.tape_id;
        SIMD_ACTIVE
            .with_borrow_mut(|slot| GUARDS.with_borrow_mut(|stack| stack.enter(slot, id, next)));
        SimdTapeGuard {
            id: Some(id),
            _thread_bound: PhantomData,
        }
    }
    /// Execute `f` with mutable access to the active [`ArenaTape<F64x8>`].
    pub fn with_active<R, F: FnOnce(&mut ArenaTape<F64x8>) -> R>(f: F) -> R {
        Self::try_with_active(f).expect(
            "no active SIMD tape; call SimdTapeScope::start_recording or SimdTapeScope::guard",
        )
    }
    /// Fallible variant of [`Self::with_active`] returning `None` if no SIMD tape is active.
    pub fn try_with_active<R, F: FnOnce(&mut ArenaTape<F64x8>) -> R>(f: F) -> Option<R> {
        SIMD_ACTIVE.with_borrow_mut(|slot| {
            let boundary = SimdBorrow(slot);
            Some(f(&mut boundary.0.as_mut()?.tape))
        })
    }
    /// Restore the mark, accumulator and recorded length on `Err` or unwinding
    /// if the callback kept the same tape and its recorded prefix.
    pub fn rollback_on_err<R, E, F: FnOnce() -> Result<R, E>>(f: F) -> Result<R, E> {
        let Some((tape_id, len, mark, acc_snapshot)) = with_active_ref(|state| {
            let acc = (!(state.acc.result.adjoints.is_empty() && state.acc.result.tape_id == 0))
                .then(|| state.acc.clone());
            (state.tape.tape_id, state.tape.len(), state.tape.mark(), acc)
        }) else {
            return f();
        };
        super::with_rollback(f, Result::is_err, || {
            let _ = with_active_mut(|state| {
                if state.tape.tape_id == tape_id && state.tape.len() >= len {
                    state.tape.truncate_to(len, mark);
                    if let Some(acc) = acc_snapshot {
                        state.acc = acc;
                    } else {
                        state.acc.clear();
                    }
                }
            });
        })
    }
    /// Register a scalar input broadcast across all 8 lanes on the active SIMD tape.
    pub fn input_splat(v: f64) -> TapeVar8 {
        Self::with_active(|t| t.input_splat(v))
    }
    /// Register a lane-specific 8-wide input vector on the active SIMD tape.
    pub fn input_lanes(v: F64x8) -> TapeVar8 {
        Self::with_active(|t| t.input_lanes(v))
    }
    /// Checkpoint the current prefix boundary and reset prefix adjoints to zero.
    pub fn set_mark() {
        let _ = with_active_mut(|state| {
            state.tape.set_mark();
            state.acc.reset_for_mark(&state.tape);
        });
    }
    /// Propagate unit per-lane adjoints from `out` back to the checkpoint mark.
    pub fn propagate_to_mark(out: impl Into<TapeVar<F64x8>>) {
        Self::propagate_to_mark_with_seed(out, ONE);
    }
    /// Propagate custom per-lane `seed` adjoints from `out` back to the checkpoint mark.
    pub fn propagate_to_mark_with_seed(out: impl Into<TapeVar<F64x8>>, seed: F64x8) {
        Self::try_propagate_to_mark_with_seed(out, seed)
            .expect("failed to propagate SIMD adjoints to mark");
    }
    /// Fallible propagation from `out` with custom per-lane `seed` back to the mark.
    pub fn try_propagate_to_mark_with_seed(
        out: impl Into<TapeVar<F64x8>>,
        seed: F64x8,
    ) -> Result<(), &'static str> {
        let out = out.into();
        with_active_mut(|state| {
            state
                .acc
                .try_propagate_to_mark_with_seed(&state.tape, out, seed)
        })
        .unwrap_or(Err("no active SIMD tape"))
    }
    /// Truncate the active SIMD tape back to its prefix mark, keeping capacities intact.
    pub fn rewind_to_mark() {
        let _ = with_active_mut(|state| {
            state.tape.rewind_to_mark();
            if state.acc.result.tape_id == state.tape.tape_id {
                state.acc.result.adjoints.truncate(state.tape.mark());
            }
        });
    }
    /// Finalize prefix checkpointing by sweeping accumulated prefix adjoints down to `0`.
    pub fn propagate_mark_to_start() {
        with_active_mut(|state| {
            state.sync_mark();
            state.acc.propagate_mark_to_start(&state.tape);
        })
        .expect("no active SIMD tape");
    }
    /// Deterministic horizontal lane sum of the active prefix accumulator at node `idx`.
    pub fn reduce_lanes_to_f64(idx: u32) -> f64 {
        with_active_ref(|s| s.acc.reduce_lanes_to_f64(idx)).unwrap_or(0.0)
    }
    /// Raw 8-lane adjoint vector at node `idx` in the active prefix accumulator.
    pub fn adjoint_lanes(idx: u32) -> F64x8 {
        with_active_ref(|s| {
            if idx == CONST_IDX {
                ZERO
            } else {
                s.acc.get(idx as usize)
            }
        })
        .unwrap_or(ZERO)
    }
    /// Full masked reverse sweep from `output` on the active SIMD tape.
    pub fn gradient_from(output: impl Into<TapeVar<F64x8>>) -> SimdAdjointResult {
        Self::try_gradient_from(output).expect("active SIMD tape with valid output")
    }
    /// Fallible full masked reverse sweep from `output` on the active SIMD tape.
    pub fn try_gradient_from(output: impl Into<TapeVar<F64x8>>) -> Option<SimdAdjointResult> {
        let output = output.into();
        with_active_ref(|s| s.tape.try_gradient_from(output)).flatten()
    }
    /// Full masked reverse sweep from `output` with custom per-lane `seed`.
    pub fn gradient_from_with_seed(
        output: impl Into<TapeVar<F64x8>>,
        seed: F64x8,
    ) -> SimdAdjointResult {
        let output = output.into();
        with_active_ref(|s| s.tape.try_gradient_from_with_seed(output, seed))
            .flatten()
            .expect("active SIMD tape with valid output")
    }
}

#[inline(always)]
fn active_unary(a: TapeVar8, v: F64x8, w: F64x8) -> TapeVar8 {
    if a.0.idx == CONST_IDX {
        return TapeVar8::from_simd(v);
    }
    with_active_mut(|s| TapeVar8(s.tape.record_unary(a.0, v, w)))
        .expect("attempted to operate on TapeVar8 without an active SIMD tape")
}

#[inline(always)]
fn active_binary(a: TapeVar8, b: TapeVar8, v: F64x8, wa: F64x8, wb: F64x8) -> TapeVar8 {
    if a.0.idx == CONST_IDX && b.0.idx == CONST_IDX {
        return TapeVar8::from_simd(v);
    }
    with_active_mut(|s| TapeVar8(s.tape.record_binary(a.0, b.0, v, wa, wb)))
        .expect("attempted to operate on TapeVar8 without an active SIMD tape")
}

#[inline(always)]
fn simd_horner(x: F64x8, coeffs: &[f64]) -> F64x8 {
    let mut y = F64x8::splat(*coeffs.last().unwrap_or(&0.0));
    for &c in coeffs[..coeffs.len().saturating_sub(1)].iter().rev() {
        y = y * x + F64x8::splat(c);
    }
    y
}

#[inline(always)]
fn simd_powu(mut base: F64x8, mut exp: u32) -> F64x8 {
    let mut acc = ONE;
    while exp > 0 {
        if exp & 1 == 1 {
            acc *= base;
        }
        exp >>= 1;
        if exp > 0 {
            base *= base;
        }
    }
    acc
}

#[inline(always)]
fn simd_two_sum(a: F64x8, b: F64x8) -> (F64x8, F64x8) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

#[inline(always)]
fn simd_quick_two_sum(a: F64x8, b: F64x8) -> (F64x8, F64x8) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

#[inline(always)]
fn simd_veltkamp_split(a: F64x8) -> (F64x8, F64x8) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let c = F64x8::splat(SPLIT) * a;
    let hi = c - (c - a);
    let lo = a - hi;
    (hi, lo)
}

#[inline(always)]
fn simd_two_prod(a: F64x8, b: F64x8) -> (F64x8, F64x8) {
    let p = a * b;
    let (ah, al) = simd_veltkamp_split(a);
    let (bh, bl) = simd_veltkamp_split(b);
    let err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, err)
}

/// Pure-SIMD `(exp_m1(x), exp(x))` (`<= 2 ULP`, cancellation-free near zero).
#[inline(always)]
fn simd_expm1_with_exp(x: F64x8) -> (F64x8, F64x8) {
    const C: [f64; 14] = [
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5_040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
        1.0 / 3_628_800.0,
        1.0 / 39_916_800.0,
        1.0 / 479_001_600.0,
        1.0 / 6_227_020_800.0,
        1.0 / 87_178_291_200.0,
        1.0 / 1_307_674_368_000.0,
    ];
    let e = <F64x8 as SimdReal>::exp(x);
    let small = x.abs().simd_le(F64x8::splat(0.5));
    let xs = small.select(x, ZERO);
    let poly = xs + (xs * xs) * simd_horner(xs, &C);
    let val = x.simd_eq(ZERO).select(x, small.select(poly, e - ONE));
    (val, e)
}

/// Pure-SIMD `ln_1p(x)` (`<= 2 ULP`, cancellation-free near zero via `u = x / (2 + x)`).
#[inline(always)]
fn simd_ln1p(x: F64x8) -> F64x8 {
    const C: [f64; 10] = [
        1.0 / 3.0,
        1.0 / 5.0,
        1.0 / 7.0,
        1.0 / 9.0,
        1.0 / 11.0,
        1.0 / 13.0,
        1.0 / 15.0,
        1.0 / 17.0,
        1.0 / 19.0,
        1.0 / 21.0,
    ];
    let small = x.abs().simd_le(F64x8::splat(0.25));
    let xs = small.select(x, ZERO);
    let u = xs / (F64x8::splat(2.0) + xs);
    let z = u * u;
    let poly = xs + u * (-xs + (F64x8::splat(2.0) * z) * simd_horner(z, &C));
    let general = <F64x8 as SimdReal>::ln(ONE + x);
    x.simd_eq(ZERO).select(x, small.select(poly, general))
}

/// Pure-SIMD double-double `exp(t_hi + t_lo)` for full-precision `pow`.
#[inline(always)]
fn simd_exp_dd(t_hi: F64x8, t_lo: F64x8) -> F64x8 {
    const LOG2_E: f64 = std::f64::consts::LOG2_E;
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 3 * 2^51
    let hi_clamped = t_hi.simd_clamp(F64x8::splat(-746.0), F64x8::splat(710.0));
    let u = hi_clamped * F64x8::splat(LOG2_E) + F64x8::splat(MAGIC);
    let k = u - F64x8::splat(MAGIC);
    let r = (hi_clamped - k * F64x8::splat(0.693_147_180_369_123_8))
        + (t_lo - k * F64x8::splat(1.908_214_929_270_587_7e-10));

    let r2 = r * r;
    let r4 = r2 * r2;
    let p23 = F64x8::splat(0.5) + r * F64x8::splat(1.0 / 6.0);
    let p45 = F64x8::splat(1.0 / 24.0) + r * F64x8::splat(1.0 / 120.0);
    let p67 = F64x8::splat(1.0 / 720.0) + r * F64x8::splat(1.0 / 5_040.0);
    let p89 = F64x8::splat(1.0 / 40_320.0) + r * F64x8::splat(1.0 / 362_880.0);
    let p10_11 = F64x8::splat(1.0 / 3_628_800.0) + r * F64x8::splat(1.0 / 39_916_800.0);
    let p12_13 = F64x8::splat(1.0 / 479_001_600.0) + r * F64x8::splat(1.0 / 6_227_020_800.0);
    let p47 = p45 + r2 * p67;
    let p8_11 = p89 + r2 * p10_11;
    let p = ONE + (r + r2 * (p23 + r2 * (p47 + r4 * (p8_11 + r4 * p12_13))));

    let k_i: Simd<i64, 8> = k.cast();
    let k1 = k_i.simd_clamp(Simd::splat(-512), Simd::splat(512));
    let k2 = (k_i - k1).simd_clamp(Simd::splat(-512), Simd::splat(512));
    let k3 = k_i - k1 - k2;
    let pow2 = |e: Simd<i64, 8>| F64x8::from_bits((e + Simd::splat(1023)).cast::<u64>() << 52);
    let scaled = ((p * pow2(k3)) * pow2(k1)) * pow2(k2);
    t_hi.simd_lt(F64x8::splat(-745.1332191019412)).select(
        ZERO,
        t_hi.simd_gt(F64x8::splat(f64::MAX.ln()))
            .select(F64x8::splat(f64::INFINITY), scaled),
    )
}

/// Pure-SIMD double-double `ln(x)` for positive finite `x`.
#[inline(always)]
fn simd_ln_dd_pos(ax: F64x8) -> (F64x8, F64x8) {
    const LN2_HI: f64 = std::f64::consts::LN_2;
    const LN2_LO: f64 = 2.319_046_813_846_299_6e-17;
    const TWO_THIRDS_HI: f64 = 0.666_666_666_666_666_6;
    const TWO_THIRDS_LO: f64 = 3.700_743_415_417_188e-17;
    const TAIL_C: [f64; 7] = [
        2.0 / 5.0,
        2.0 / 7.0,
        2.0 / 9.0,
        2.0 / 11.0,
        2.0 / 13.0,
        2.0 / 15.0,
        2.0 / 17.0,
    ];
    let sub = ax.simd_lt(F64x8::splat(f64::MIN_POSITIVE));
    let ax_norm = sub.select(ax * F64x8::splat(18_014_398_509_481_984.0), ax);
    let sub_bias = sub.select(Simd::splat(-54_i64), Simd::splat(0_i64));

    let bits = ax_norm.to_bits();
    let exp_raw = ((bits >> 52) & Simd::splat(0x7ff)).cast::<i64>() - Simd::splat(1023) + sub_bias;
    let mant_bits =
        (bits & Simd::splat(0x000f_ffff_ffff_ffff)) | Simd::splat(0x3ff0_0000_0000_0000);
    let m0 = F64x8::from_bits(mant_bits);
    let hi_m = m0.simd_ge(F64x8::splat(std::f64::consts::SQRT_2));
    let m = hi_m.select(m0 * F64x8::splat(0.5), m0);
    let e_i = hi_m.select(exp_raw + Simd::splat(1), exp_raw);
    let e: F64x8 = e_i.cast();

    let num = m - ONE;
    let (den_hi, den_lo) = simd_two_sum(ONE, m);
    let u_hi = num / den_hi;
    let (p_hi, p_lo) = simd_two_prod(u_hi, den_hi);
    let u_lo = (((num - p_hi) - p_lo) - u_hi * den_lo) / den_hi;
    let (u_hi, u_lo) = simd_quick_two_sum(u_hi, u_lo);

    let (z_hi, z_lo_p) = simd_two_prod(u_hi, u_hi);
    let z_lo = z_lo_p + F64x8::splat(2.0) * u_hi * u_lo;
    let (u3_hi, u3_lo_p) = simd_two_prod(u_hi, z_hi);
    let u3_lo = u3_lo_p + u_hi * z_lo + u_lo * z_hi;
    let (t3_hi, t3_lo_p) = simd_two_prod(u3_hi, F64x8::splat(TWO_THIRDS_HI));
    let t3_lo = t3_lo_p + u3_hi * F64x8::splat(TWO_THIRDS_LO) + u3_lo * F64x8::splat(TWO_THIRDS_HI);

    let rem = (u3_hi * z_hi) * simd_horner(z_hi, &TAIL_C);
    let (lm_hi, lm_lo_a) = simd_two_sum(F64x8::splat(2.0) * u_hi, t3_hi);
    let (lm_hi, lm_lo) =
        simd_quick_two_sum(lm_hi, lm_lo_a + F64x8::splat(2.0) * u_lo + t3_lo + rem);

    let (el_hi, el_lo_p) = simd_two_prod(e, F64x8::splat(LN2_HI));
    let el_lo = el_lo_p + e * F64x8::splat(LN2_LO);
    let (s_hi, s_lo_a) = simd_two_sum(el_hi, lm_hi);
    simd_quick_two_sum(s_hi, s_lo_a + el_lo + lm_lo)
}

/// Pure-SIMD IEEE-754 `pow(x, y)` (`<= 2 ULP` across normal, subnormal, negative-base
/// integer-exponent, zero, infinite, and `NaN` lanes).
#[inline(always)]
fn simd_pow(x: F64x8, y: F64x8) -> F64x8 {
    let inf = F64x8::splat(f64::INFINITY);
    let nan = F64x8::splat(f64::NAN);

    let y_is_zero = y.simd_eq(ZERO);
    let x_is_one = x.simd_eq(ONE);
    let ax = x.abs();
    let x_is_zero = ax.simd_eq(ZERO);
    let x_is_neg = x.simd_lt(ZERO);
    let x_is_inf = ax.simd_eq(inf);
    let y_is_inf = y.abs().simd_eq(inf);
    let either_nan = x.is_nan() | y.is_nan();

    // Integer / odd-integer detection for finite y (for negative bases and signed zero).
    let y_fin = y.is_finite();
    let y_trunc = StdFloat::trunc(y_fin.select(y, ZERO));
    let y_is_int = y_fin & y.simd_eq(y_trunc);
    let half_y = y_trunc * F64x8::splat(0.5);
    let y_is_odd = y_is_int & (StdFloat::trunc(half_y) * F64x8::splat(2.0)).simd_ne(y_trunc);

    // Core positive-base evaluation via double-double ln(ax) and double-double exp.
    let valid_pos = ax.simd_gt(ZERO) & ax.is_finite();
    let ax_safe = valid_pos.select(ax, ONE);
    let (ln_hi, ln_lo) = simd_ln_dd_pos(ax_safe);
    let y_safe = y.simd_clamp(F64x8::splat(-1e25), F64x8::splat(1e25));
    let (p_hi, p_lo) = simd_two_prod(y_safe, ln_hi);
    let (t_hi, t_lo) = simd_two_sum(p_hi, p_lo + y_safe * ln_lo);
    let mag = simd_exp_dd(t_hi, t_lo);

    let neg_finite = y_is_int.select(y_is_odd.select(-mag, mag), nan);
    let mut res = x_is_neg.select(neg_finite, mag);

    // Infinite y cases (when x != 1 and neither is NaN).
    let ax_gt_1 = ax.simd_gt(ONE);
    let ax_eq_1 = ax.simd_eq(ONE);
    let y_pos = y.simd_gt(ZERO);
    let inf_y_res = ax_eq_1.select(ONE, (ax_gt_1 ^ y_pos).select(ZERO, inf));
    res = y_is_inf.select(inf_y_res, res);

    // Infinite x cases.
    let neg_inf_x_val = y_pos.select(y_is_odd.select(-inf, inf), ZERO);
    let inf_x_res = x_is_neg.select(neg_inf_x_val, y_pos.select(inf, ZERO));
    res = x_is_inf.select(inf_x_res, res);

    // Zero x cases (preserve IEEE-754 signed zero / signed infinity for odd integer exponents).
    let zero_mag = y_pos.select(ZERO, inf);
    let zero_x_res = (x.is_sign_negative() & y_is_odd).select(-zero_mag, zero_mag);
    res = x_is_zero.select(zero_x_res, res);

    // NaN propagation, overridden by IEEE-754 pow(x, 0) = 1 and pow(1, y) = 1.
    res = either_nan.select(nan, res);
    res = (y_is_zero | x_is_one).select(ONE, res);
    res
}

// Apply q before the final product when x^(q−1) is subnormal. Recover
// parity from x^q and x since q−1 may round back to q.
#[inline]
fn simd_power_slope(x: F64x8, q: F64x8, g: F64x8, x_qm1: F64x8) -> F64x8 {
    let slope = q * x_qm1;
    let tiny = x_qm1.abs().simd_lt(F64x8::splat(f64::MIN_POSITIVE))
        & x.simd_ne(ZERO)
        & x.is_finite()
        & q.is_finite()
        & g.is_finite();
    if !tiny.any() {
        return slope;
    }
    let half = simd_pow(x.abs(), (q - ONE) * F64x8::splat(0.5));
    let scaled = (q * half) * half;
    let negative = g.is_sign_negative() ^ x.is_sign_negative();
    tiny.select(negative.select(-scaled, scaled), slope)
}

/// Pure-SIMD `atan(x)` (`<= 2 ULP`) using exact 4-interval reduction onto `|z| <= 2 - sqrt(3)`.
#[inline(always)]
fn simd_atan(x: F64x8) -> F64x8 {
    const TAN_PI_12: f64 = 0.267_949_192_431_122_7; // 2 - sqrt(3)
    const TAN_5PI_12: f64 = 3.732_050_807_568_877; // 2 + sqrt(3)
    const SQRT3: f64 = 1.732_050_807_568_877_2;
    const C: [f64; 14] = [
        -1.0 / 3.0,
        1.0 / 5.0,
        -1.0 / 7.0,
        1.0 / 9.0,
        -1.0 / 11.0,
        1.0 / 13.0,
        -1.0 / 15.0,
        1.0 / 17.0,
        -1.0 / 19.0,
        1.0 / 21.0,
        -1.0 / 23.0,
        1.0 / 25.0,
        -1.0 / 27.0,
        1.0 / 29.0,
    ];
    let nan = x.is_nan();
    let ax = x.abs();
    let r0 = ax.simd_le(F64x8::splat(TAN_PI_12));
    let r1 = !r0 & ax.simd_le(ONE);
    let r2 = !r0 & !r1 & ax.simd_le(F64x8::splat(TAN_5PI_12));

    let ax_mid = ax.simd_min(F64x8::splat(4.0));
    let sqrt3 = F64x8::splat(SQRT3);
    let z1 = (ax_mid * sqrt3 - ONE) / (ax_mid + sqrt3);
    let z2 = (ax_mid - sqrt3) / (ONE + ax_mid * sqrt3);
    let z3 = NEG_ONE / ax;
    let z = r0.select(ax, r1.select(z1, r2.select(z2, z3)));

    let offset = r0.select(
        ZERO,
        r1.select(
            F64x8::splat(std::f64::consts::FRAC_PI_6),
            r2.select(
                F64x8::splat(std::f64::consts::FRAC_PI_3),
                F64x8::splat(std::f64::consts::FRAC_PI_2),
            ),
        ),
    );
    let z2_pow = z * z;
    let poly = z + (z * z2_pow) * simd_horner(z2_pow, &C);
    let mag = offset + poly;
    let signed = x.is_sign_negative().select(-mag, mag);
    nan.select(F64x8::splat(f64::NAN), signed)
}

/// Pure-SIMD `atan2(y, x)` matching IEEE-754 quadrants, axes, infinities, and signed zeros.
#[inline(always)]
fn simd_atan2(y: F64x8, x: F64x8) -> F64x8 {
    let inf = F64x8::splat(f64::INFINITY);
    let pi = F64x8::splat(std::f64::consts::PI);
    let half_pi = F64x8::splat(std::f64::consts::FRAC_PI_2);
    let quarter_pi = F64x8::splat(std::f64::consts::FRAC_PI_4);

    let nan = y.is_nan() | x.is_nan();
    let ay = y.abs();
    let ax = x.abs();
    let both_zero = ay.simd_eq(ZERO) & ax.simd_eq(ZERO);
    let both_inf = ay.simd_eq(inf) & ax.simd_eq(inf);
    let x_dom = ax.simd_ge(ay);

    let denom_x = (x_dom & !both_zero & !both_inf).select(ax, ONE);
    let denom_y = (!x_dom & !both_zero & !both_inf).select(ay, ONE);
    let base_x = simd_atan(ay / denom_x);
    let base_y = half_pi - simd_atan(ax / denom_y);
    let ratio_base = x_dom.select(base_x, base_y);
    let base = both_zero.select(ZERO, both_inf.select(quarter_pi, ratio_base));

    let unsigned = x.is_sign_negative().select(pi - base, base);
    let signed = y.is_sign_negative().select(-unsigned, unsigned);
    nan.select(F64x8::splat(f64::NAN), signed)
}

/// Pure-SIMD `(sinh(x), cosh(x))` (`<= 2 ULP`, cancellation-free near 0 and overflow-safe
/// across `|x| in (709.78, 710.47]`).
#[inline(always)]
fn simd_sinh_cosh(x: F64x8) -> (F64x8, F64x8) {
    let nan = x.is_nan();
    let ax = x.abs();
    let mid = ax.simd_le(F64x8::splat(22.0));
    let huge = ax.simd_gt(F64x8::splat(709.0));

    let ax_mid = mid.select(ax, ZERO);
    let (t, e_mid) = simd_expm1_with_exp(ax_mid);
    let sh_mid = F64x8::splat(0.5) * (t + t / (ONE + t));
    let ch_mid = F64x8::splat(0.5) * (e_mid + ONE / e_mid);

    let ax_large = (!mid & !huge).select(ax, ZERO);
    let half_e_large = F64x8::splat(0.5) * <F64x8 as SimdReal>::exp(ax_large);

    let h_huge = <F64x8 as SimdReal>::exp(F64x8::splat(0.5) * ax);
    let tail = (F64x8::splat(0.5) * h_huge) * h_huge;

    let sh_mag = mid.select(sh_mid, huge.select(tail, half_e_large));
    let ch_mag = mid.select(ch_mid, huge.select(tail, half_e_large));
    let sh = nan.select(
        F64x8::splat(f64::NAN),
        x.is_sign_negative().select(-sh_mag, sh_mag),
    );
    let ch = nan.select(F64x8::splat(f64::NAN), ch_mag);
    (sh, ch)
}

/// Pure-SIMD `inv_norm_cdf(p)`: Acklam rational approximation followed by 1 SIMD Halley polish.
#[inline(always)]
fn simd_inv_norm_cdf(p: F64x8) -> F64x8 {
    const A: [f64; 6] = [
        2.506628277459239,
        -3.066479806614716e1,
        1.38357751867269e2,
        -2.759285104469687e2,
        2.209460984245205e2,
        -3.969683028665376e1,
    ];
    const B: [f64; 6] = [
        1.0,
        -1.328068155288572e1,
        6.680131188771972e1,
        -1.556989798598866e2,
        1.615858368580409e2,
        -5.447609879822406e1,
    ];
    const C: [f64; 6] = [
        2.938163982698783,
        4.374664141464968,
        -2.549732539343734,
        -2.400758277161838,
        -3.223964580411365e-1,
        -7.784894002430293e-3,
    ];
    const D: [f64; 5] = [
        1.0,
        3.754408661907416,
        2.445134137142996,
        3.224671290700398e-1,
        7.784695709041462e-3,
    ];
    const PL: f64 = 0.02425;
    const PH: f64 = 1.0 - PL;

    let valid = p.simd_gt(ZERO) & p.simd_lt(ONE);
    let p_safe = valid.select(p, F64x8::splat(0.5));

    let in_lo = p_safe.simd_lt(F64x8::splat(PL));
    let in_hi = p_safe.simd_gt(F64x8::splat(PH));
    let in_tail = in_lo | in_hi;

    let p_tail = in_lo.select(p_safe, ONE - p_safe);
    let q_tail = StdFloat::sqrt(-F64x8::splat(2.0) * <F64x8 as SimdReal>::ln(p_tail));
    let x_tail = in_lo.select(ONE, NEG_ONE) * (simd_horner(q_tail, &C) / simd_horner(q_tail, &D));

    let q_mid = p_safe - F64x8::splat(0.5);
    let r_mid = q_mid * q_mid;
    let x_mid = q_mid * simd_horner(r_mid, &A) / simd_horner(r_mid, &B);
    let x0 = in_tail.select(x_tail, x_mid);

    let inv_sqrt2 = F64x8::splat(std::f64::consts::FRAC_1_SQRT_2);
    let half = F64x8::splat(0.5);
    let e_mid = half * simd_erf_exact(x0 * inv_sqrt2) - (p_safe - half);
    let e_hi = (ONE - p_safe) - half * simd_erfc_exact(x0 * inv_sqrt2);
    let e_lo = half * simd_erfc_exact(-x0 * inv_sqrt2) - p_safe;
    let near_med = x0.abs().simd_lt(F64x8::splat(0.25));
    let err = near_med.select(e_mid, x0.simd_gt(ZERO).select(e_hi, e_lo));
    let pdf = norm_pdf_simd(x0);
    let u = pdf.simd_gt(ZERO).select(err / pdf, ZERO);
    let x = x0 - u / (ONE + half * x0 * u);

    let is_zero = p.simd_eq(ZERO);
    let is_one = p.simd_eq(ONE);
    valid.select(
        x,
        is_zero.select(
            F64x8::splat(f64::NEG_INFINITY),
            is_one.select(F64x8::splat(f64::INFINITY), F64x8::splat(f64::NAN)),
        ),
    )
}

/// Pure-SIMD `tanh` (`<= 2 ULP`): odd `[9/8]` Padé approximant for `|x| <= 0.6`,
/// `(1 - exp(-2|x|)) / (1 + exp(-2|x|))` on `(0.6, 20)`, saturating to `+-1.0` beyond `20`.
#[inline(always)]
fn simd_tanh(x: F64x8) -> (F64x8, F64x8) {
    #[rustfmt::skip]
    const P: [f64; 5] = [1.0, 7.0 / 51.0, 1.0 / 255.0, 2.0 / 69_615.0, 1.0 / 34_459_425.0];
    #[rustfmt::skip]
    const Q: [f64; 5] = [1.0, 8.0 / 17.0, 7.0 / 255.0, 4.0 / 9_945.0, 1.0 / 765_765.0];
    let nan = x.simd_ne(x);
    let ax = x.abs();
    let z = ax * ax;
    let small = x * simd_horner(z, &P) / simd_horner(z, &Q);
    let e = <F64x8 as SimdReal>::exp(F64x8::splat(-2.0) * ax);
    let mag = ax
        .simd_ge(F64x8::splat(20.0))
        .select(ONE, (ONE - e) / (ONE + e));
    let finite = ax
        .simd_le(F64x8::splat(0.6))
        .select(small, x.is_sign_negative().select(-mag, mag));
    let value = nan.select(F64x8::splat(f64::NAN), finite);
    // Reuse the exponential until squaring it first would lose subnormal slopes.
    let mut slope = F64x8::splat(4.0) * e / ((ONE + e) * (ONE + e));
    let tail = ax.simd_gt(F64x8::splat(350.0));
    if tail.any() {
        let sech = F64x8::splat(2.0) * <F64x8 as SimdReal>::exp(-ax);
        slope = tail.select(sech * sech, slope);
    }
    (value, slope)
}

#[inline(always)]
fn select_binary(mask: Mask<i64, 8>, a: TapeVar8, b: TapeVar8) -> TapeVar8 {
    active_binary(
        a,
        b,
        mask.select(a.0.val, b.0.val),
        mask.select(ONE, ZERO),
        mask.select(ZERO, ONE),
    )
}

#[inline(always)]
fn norm_pdf_simd(x: F64x8) -> F64x8 {
    <F64x8 as SimdReal>::exp(F64x8::splat(-0.5) * x * x)
        / F64x8::splat((2.0 * std::f64::consts::PI).sqrt())
}

#[inline(always)]
fn div_wb(num: F64x8, den: F64x8) -> F64x8 {
    // Reuse the quotient so an exact rescaling of the denominator
    // has the same reciprocal factor in both partials.
    let q = num / den;
    let partial = q.is_normal().select(-q / den, -num / (den * den));
    let safe_zero = num.simd_eq(ZERO) & den.simd_ne(ZERO) & den.is_finite();
    safe_zero.select(ZERO, partial)
}

fn record_simd_div(a: TapeVar8, b: TapeVar8, v: F64x8, wa: F64x8, wb: F64x8) -> TapeVar8 {
    if a.idx == b.idx && a.tape_id == b.tape_id {
        let equal = a.val.simd_eq(b.val) & b.val.simd_ne(ZERO) & b.val.is_finite();
        return active_binary(a, b, v, equal.select(ZERO, wa), equal.select(ZERO, wb));
    }
    active_binary(a, b, v, wa, wb)
}

impl TapeVar8 {
    /// Broadcast a scalar constant across all 8 lanes without recording a node.
    pub fn from_f64(v: f64) -> Self {
        Self::from_simd(F64x8::splat(v))
    }
    /// Construct an 8-lane constant without recording a node.
    pub fn from_simd(val: F64x8) -> Self {
        Self(TapeVar {
            val,
            idx: CONST_IDX,
            tape_id: 0,
        })
    }
    /// Construct an 8-lane constant from `[f64; 8]` without recording a node.
    pub fn from_array(lanes: [f64; 8]) -> Self {
        Self::from_simd(F64x8::from_array(lanes))
    }
    /// Constant zero across all 8 lanes.
    pub fn zero() -> Self {
        Self::from_simd(ZERO)
    }
    /// Constant one across all 8 lanes.
    pub fn one() -> Self {
        Self::from_simd(ONE)
    }
    /// Unwrap the underlying [`TapeVar<F64x8>`].
    pub fn raw(self) -> TapeVar<F64x8> {
        self.0
    }
    /// Return the 8-lane primal vector.
    pub fn val(self) -> F64x8 {
        self.0.val
    }
    /// Return the 8 primal lane values as an array.
    pub fn to_array(self) -> [f64; 8] {
        self.0.val.to_array()
    }
    /// Return `true` iff every primal lane is finite.
    pub fn all_lanes_finite(self) -> bool {
        self.0.val.is_finite().all()
    }
    /// Lane-wise `self * a + b` with a single rounding of the primal.
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        if b.idx != CONST_IDX {
            with_active_ref(|s| s.tape.check_parent(&b.0))
                .expect("attempted to operate on TapeVar8 without an active SIMD tape");
        }
        let value = StdFloat::mul_add(self.0.val, a.0.val, b.0.val);
        active_binary(self * a, b, value, ONE, ONE)
    }
    /// Lane-wise exponential `exp(x)`.
    pub fn exp(self) -> Self {
        let g = <F64x8 as SimdReal>::exp(self.0.val);
        active_unary(self, g, g)
    }
    /// Lane-wise `exp(x) - 1`, cancellation-free near zero.
    pub fn exp_m1(self) -> Self {
        let (v, e) = simd_expm1_with_exp(self.0.val);
        active_unary(self, v, e)
    }
    /// Lane-wise natural logarithm `ln(x)`.
    pub fn ln(self) -> Self {
        active_unary(self, <F64x8 as SimdReal>::ln(self.0.val), ONE / self.0.val)
    }
    /// Lane-wise `ln(1 + x)`, cancellation-free near zero.
    pub fn ln_1p(self) -> Self {
        let v = simd_ln1p(self.0.val);
        active_unary(self, v, ONE / (ONE + self.0.val))
    }
    /// Lane-wise square root `sqrt(x)`.
    pub fn sqrt(self) -> Self {
        let g = <F64x8 as SimdReal>::sqrt(self.0.val);
        active_unary(self, g, g.simd_eq(ZERO).select(ZERO, F64x8::splat(0.5) / g))
    }
    /// Lane-wise absolute value `|x|` with right-continuous derivative `1` at `x == 0`.
    pub fn abs(self) -> Self {
        let w = self.0.val.simd_ge(ZERO).select(ONE, NEG_ONE);
        active_unary(self, self.0.val.abs(), w)
    }
    /// Lane-wise integer power `x^n` using `O(log |n|)` SIMD squarings and one tape node.
    pub fn powi(self, n: i32) -> Self {
        let x = self.0.val;
        let nf = F64x8::splat(f64::from(n));
        match n {
            0 => Self::one(),
            1 => self,
            -1 => 1.0 / self,
            n if n > 0 => {
                let x_nm1 = simd_powu(x, (n - 1) as u32);
                let mut w = nf * x_nm1;
                let tiny = x_nm1.abs().simd_lt(F64x8::splat(f64::MIN_POSITIVE)) & x.simd_ne(ZERO);
                if n > 2 && tiny.any() {
                    // Apply n before the final product can underflow.
                    let half = simd_powu(x, (n - 1) as u32 / 2);
                    let rest = if n % 2 == 0 { half * x } else { half };
                    w = tiny.select((nf * half) * rest, w);
                }
                active_unary(self, x_nm1 * x, w)
            }
            n => {
                let p = simd_powu(x, n.unsigned_abs());
                let mut v = ONE / p;
                let px = p * x;
                let mut w = px.is_finite().select(nf / px, (nf * v) / x);
                let overflow = p.is_infinite() & x.is_finite();
                if overflow.any() {
                    // The reciprocal and its derivative can still be representable.
                    let half = ONE / simd_powu(x, n.unsigned_abs() / 2);
                    let rest = if n % 2 == 0 { half } else { half / x };
                    v = overflow.select(half * rest, v);
                    w = overflow.select((nf * rest) * (half / x), w);
                }
                active_unary(self, v, w)
            }
        }
    }
    /// Lane-wise floating-point power `x^p` with pure-SIMD primal and reverse-mode adjoint.
    pub fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::one();
        }
        if p == 1.0 {
            return self;
        }
        if p == 2.0 {
            return self * self;
        }
        if p == -1.0 {
            return 1.0 / self;
        }
        let x = self.0.val;
        let pv = F64x8::splat(p);
        let g = simd_pow(x, pv);
        let min_pos = F64x8::splat(f64::MIN_POSITIVE);
        let safe_div = x.abs().simd_ge(min_pos) & g.is_finite() & g.abs().simd_ge(min_pos);
        let x_pm1 = if safe_div.all() && p.is_finite() {
            g / x
        } else {
            safe_div.select(g / x, simd_pow(x, F64x8::splat(p - 1.0)))
        };
        let zero_smooth = x.simd_eq(ZERO) & Mask::splat(p > 1.0);
        let w = zero_smooth.select(ZERO, simd_power_slope(x, pv, g, x_pm1));
        active_unary(self, g, w)
    }
    /// Lane-wise variable power `self^p` with pure-SIMD primal and reverse-mode adjoints.
    pub fn pow(self, p: Self) -> Self {
        let x = self.0.val;
        let q = p.0.val;
        let g = simd_pow(x, q);
        let min_pos = F64x8::splat(f64::MIN_POSITIVE);

        let safe_div =
            x.abs().simd_ge(min_pos) & g.is_finite() & g.abs().simd_ge(min_pos) & q.is_finite();
        let x_qm1 = if safe_div.all() {
            g / x
        } else {
            safe_div.select(g / x, simd_pow(x, q - ONE))
        };
        let q_eq_0 = q.simd_eq(ZERO);
        let q_eq_1 = q.simd_eq(ONE);
        let x_eq_0 = x.simd_eq(ZERO);
        let wx_raw = (x_eq_0 & q.simd_gt(ONE)).select(ZERO, simd_power_slope(x, q, g, x_qm1));
        let wx = q_eq_0.select(ZERO, q_eq_1.select(ONE, wx_raw));

        let x_pos = x.simd_gt(ZERO);
        let ln_x = <F64x8 as SimdReal>::ln(x_pos.select(x, ONE));
        let mut wp_pos = g.simd_eq(ZERO).select(ZERO, g * ln_x);
        let tiny = x_pos & x.is_finite() & q.is_finite() & g.abs().simd_lt(min_pos);
        if tiny.any() {
            let half = simd_pow(x, q * F64x8::splat(0.5));
            wp_pos = tiny.select((ln_x * half) * half, wp_pos);
        }
        let wp_zero = (q.simd_gt(ZERO) & q.is_finite()).select(
            ZERO,
            q_eq_0.select(
                F64x8::splat(f64::NEG_INFINITY),
                g * F64x8::splat(f64::NEG_INFINITY),
            ),
        );
        let wp = x_pos.select(wp_pos, x_eq_0.select(wp_zero, F64x8::splat(f64::NAN)));
        active_binary(self, p, g, wx, wp)
    }
    /// Lane-wise sine `sin(x)`.
    pub fn sin(self) -> Self {
        active_unary(self, StdFloat::sin(self.0.val), StdFloat::cos(self.0.val))
    }
    /// Lane-wise cosine `cos(x)`.
    pub fn cos(self) -> Self {
        active_unary(self, StdFloat::cos(self.0.val), -StdFloat::sin(self.0.val))
    }
    /// Lane-wise tangent `tan(x)`.
    pub fn tan(self) -> Self {
        let s = StdFloat::sin(self.0.val);
        let c = StdFloat::cos(self.0.val);
        active_unary(self, s / c, ONE / (c * c))
    }
    /// Lane-wise inverse tangent `atan(x)`.
    pub fn atan(self) -> Self {
        let x = self.0.val;
        let v = simd_atan(x);
        let large = x.abs().simd_gt(F64x8::splat(1e150));
        let w = if large.any() {
            let inv = ONE / x;
            large.select(inv * inv, ONE / (ONE + x * x))
        } else {
            ONE / (ONE + x * x)
        };
        active_unary(self, v, w)
    }
    /// Lane-wise four-quadrant inverse tangent `atan2(self, other)` (`atan2(y, x)`).
    pub fn atan2(self, other: Self) -> Self {
        let y = self.0.val;
        let x = other.0.val;
        let v = simd_atan2(y, x);
        let m = x.abs().simd_max(y.abs());
        let xs = x / m;
        let ys = y / m;
        let denom = xs * xs + ys * ys;
        let one_inf = (x.is_finite() ^ y.is_finite()) & !x.is_nan() & !y.is_nan();
        let wy = one_inf.select(ZERO, (xs / denom) / m);
        let wx = one_inf.select(ZERO, (-ys / denom) / m);
        active_binary(self, other, v, wy, wx)
    }
    /// Lane-wise hyperbolic sine `sinh(x)`.
    pub fn sinh(self) -> Self {
        let (sh, ch) = simd_sinh_cosh(self.0.val);
        active_unary(self, sh, ch)
    }
    /// Lane-wise hyperbolic cosine `cosh(x)`.
    pub fn cosh(self) -> Self {
        let (sh, ch) = simd_sinh_cosh(self.0.val);
        active_unary(self, ch, sh)
    }
    /// Lane-wise hyperbolic tangent `tanh(x)`.
    pub fn tanh(self) -> Self {
        let (g, slope) = simd_tanh(self.0.val);
        active_unary(self, g, slope)
    }
    /// Lane-wise error function `erf(x)`.
    pub fn erf(self) -> Self {
        let v = simd_erf_exact(self.0.val);
        let w = F64x8::splat(2.0 / std::f64::consts::PI.sqrt())
            * <F64x8 as SimdReal>::exp(-(self.0.val * self.0.val));
        active_unary(self, v, w)
    }
    /// Lane-wise complementary error function `erfc(x)`.
    pub fn erfc(self) -> Self {
        let v = simd_erfc_exact(self.0.val);
        let w = F64x8::splat(-2.0 / std::f64::consts::PI.sqrt())
            * <F64x8 as SimdReal>::exp(-(self.0.val * self.0.val));
        active_unary(self, v, w)
    }
    /// Lane-wise standard normal CDF `Phi(x)`.
    pub fn norm_cdf(self) -> Self {
        let v = F64x8::splat(0.5)
            * simd_erfc_exact(-self.0.val * F64x8::splat(std::f64::consts::FRAC_1_SQRT_2));
        active_unary(self, v, norm_pdf_simd(self.0.val))
    }
    /// Lane-wise standard normal PDF `phi(x)`.
    pub fn norm_pdf(self) -> Self {
        let p = norm_pdf_simd(self.0.val);
        active_unary(self, p, -self.0.val * p)
    }
    /// Lane-wise inverse standard normal CDF `Phi^{-1}(p)` using Acklam's rational
    /// approximation and one SIMD Halley polish step.
    pub fn inv_norm_cdf(self) -> Self {
        let x = simd_inv_norm_cdf(self.0.val);
        let w = F64x8::splat((2.0 * std::f64::consts::PI).sqrt())
            * <F64x8 as SimdReal>::exp(F64x8::splat(0.5) * x * x);
        active_unary(self, x, w)
    }
    /// Lane-wise C2 quintic smooth Heaviside step centered at `threshold` with half-width
    /// `half_width`, matching [`crate::Real::smooth_heaviside_c2`].
    #[inline]
    pub fn smooth_heaviside_c2(self, threshold: Self, half_width: f64) -> Self {
        let diff = self.0.val - threshold.0.val;
        if half_width <= 0.0 {
            return Self::from_simd(diff.simd_ge(ZERO).select(ONE, ZERO));
        }
        let (v, g) = crate::smooth_c2_simd(diff, half_width);
        let w = g / F64x8::splat(half_width);
        active_binary(self, threshold, v, w, -w)
    }
    /// Branchless lane-wise minimum matching IEEE-754 `f64::min` (`minNum`) semantics.
    pub fn min_val(self, other: Self) -> Self {
        select_binary(
            other.0.val.is_nan() | self.0.val.simd_le(other.0.val),
            self,
            other,
        )
    }
    /// Branchless lane-wise maximum matching IEEE-754 `f64::max` (`maxNum`) semantics.
    pub fn max_val(self, other: Self) -> Self {
        select_binary(
            other.0.val.is_nan() | self.0.val.simd_ge(other.0.val),
            self,
            other,
        )
    }
    /// Branchless lane-wise selection: `if self >= 0 { pos_branch } else { neg_branch }`.
    ///
    /// Combined with [`ArenaTape::propagate_range_masked`], inactive lanes are masked to
    /// zero during reverse sweeps so singular inactive branches never bleed `NaN`/`Inf`.
    pub fn select_ge_zero(self, pos_branch: Self, neg_branch: Self) -> Self {
        select_binary(self.0.val.simd_ge(ZERO), pos_branch, neg_branch)
    }
}

impl SimdReal for TapeVar8 {
    fn exp(self) -> Self {
        TapeVar8::exp(self)
    }
    fn ln(self) -> Self {
        TapeVar8::ln(self)
    }
    fn sqrt(self) -> Self {
        TapeVar8::sqrt(self)
    }
    fn norm_cdf(self) -> Self {
        TapeVar8::norm_cdf(self)
    }
    fn erfc(self) -> Self {
        TapeVar8::erfc(self)
    }
    fn norm_pdf(self) -> Self {
        TapeVar8::norm_pdf(self)
    }
    fn select_ge_zero(self, t: Self, f: Self) -> Self {
        TapeVar8::select_ge_zero(self, t, f)
    }
}

impl Neg for TapeVar8 {
    type Output = Self;
    fn neg(self) -> Self {
        active_unary(self, -self.0.val, NEG_ONE)
    }
}

macro_rules! impl_binary_ops {
    ($($trait:ident::$method:ident, $assign:ident::$amethod:ident => ($record:ident, $v:expr, $wa:expr, $wb:expr));+ $(;)?) => {
        $(
            impl $trait for TapeVar8 {
                type Output = Self;
                fn $method(self, o: Self) -> Self {
                    let (a, b) = (self.0.val, o.0.val);
                    $record(self, o, ($v)(a, b), ($wa)(a, b), ($wb)(a, b))
                }
            }
            impl $trait<F64x8> for TapeVar8 {
                type Output = Self;
                fn $method(self, o: F64x8) -> Self {
                    active_unary(self, ($v)(self.0.val, o), ($wa)(self.0.val, o))
                }
            }
            impl $trait<TapeVar8> for F64x8 {
                type Output = TapeVar8;
                fn $method(self, o: TapeVar8) -> TapeVar8 {
                    active_unary(o, ($v)(self, o.0.val), ($wb)(self, o.0.val))
                }
            }
            impl $trait<f64> for TapeVar8 {
                type Output = Self;
                fn $method(self, o: f64) -> Self { $trait::$method(self, F64x8::splat(o)) }
            }
            impl $trait<TapeVar8> for f64 {
                type Output = TapeVar8;
                fn $method(self, o: TapeVar8) -> TapeVar8 { $trait::$method(F64x8::splat(self), o) }
            }
            impl $assign<TapeVar8> for TapeVar8 {
                fn $amethod(&mut self, o: TapeVar8) { *self = $trait::$method(*self, o); }
            }
            impl $assign<F64x8> for TapeVar8 {
                fn $amethod(&mut self, o: F64x8) { *self = $trait::$method(*self, o); }
            }
            impl $assign<f64> for TapeVar8 {
                fn $amethod(&mut self, o: f64) { *self = $trait::$method(*self, o); }
            }
        )+
    };
}

impl_binary_ops!(
    Add::add, AddAssign::add_assign => (active_binary, |a, b| a + b, |_, _| ONE,     |_, _| ONE);
    Sub::sub, SubAssign::sub_assign => (active_binary, |a, b| a - b, |_, _| ONE,     |_, _| NEG_ONE);
    Mul::mul, MulAssign::mul_assign => (active_binary, |a, b| a * b, |_, b| b,       |a, _| a);
    Div::div, DivAssign::div_assign => (record_simd_div, |a, b| a / b, |_, b| ONE / b, div_wb);
);
