//! 8-lane portable-SIMD reverse-mode automatic differentiation over [`ArenaTape<F64x8>`].
//!
//! Reuses [`ArenaTape`] and [`TapeVar`] from [`super::arena_core`] with `T = F64x8` via
//! [`TapeVar8`], adding scoped recording ([`SimdTapeScope`], [`SimdTapeGuard`]),
//! branchless NaN-safe lane-masked reverse sweeps ([`ArenaTape::propagate_range_masked`]),
//! and constant-memory prefix checkpointing ([`SimdAdjointAccumulator`]).

use super::arena_core::{ArenaTape, CONST_IDX, TapeVar};
use crate::scalar::{F64x8, SimdReal};
use core::simd::prelude::{SimdFloat, SimdPartialEq, SimdPartialOrd};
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
    pub fn try_propagate_to_mark_with_seed(
        &mut self,
        tape: &ArenaTape<F64x8>,
        out: impl Into<TapeVar<F64x8>>,
        seed: F64x8,
    ) -> Result<(), &'static str> {
        let out = out.into();
        if self.result.tape_id == 0 {
            self.reset_for_mark(tape);
        } else if self.result.tape_id != tape.tape_id {
            return Err("SIMD adjoint accumulator belongs to a different tape");
        } else if self.mark != tape.mark() {
            return Err("SIMD tape mark changed since accumulator reset");
        }
        if out.idx == CONST_IDX {
            return Ok(());
        }
        if out.tape_id != tape.tape_id {
            return Err("cross-tape variable");
        }
        let idx = out.idx as usize;
        if idx >= tape.len() {
            return Err("output variable index out of bounds for tape");
        }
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
    /// Start recording on a fresh active 8-lane SIMD tape.
    pub fn start_recording() {
        Self::start_recording_with_capacity(0);
    }
    /// Start recording on a fresh active 8-lane SIMD tape with preallocated op capacity.
    pub fn start_recording_with_capacity(capacity: usize) {
        let next = ActiveSimdTape {
            tape: ArenaTape::with_capacity(capacity),
            acc: SimdAdjointAccumulator::new(),
        };
        SIMD_ACTIVE.set(Some(next));
    }
    /// Stop recording and return the active 8-lane SIMD tape, if any.
    pub fn stop_recording() -> Option<ArenaTape<F64x8>> {
        SIMD_ACTIVE.with(|cell| cell.borrow_mut().take().map(|state| state.tape))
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
            state.sync_mark();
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

/// Pure-SIMD FDLIBM rational `erfc` (`<= 2 ULP` across normal binary64 inputs).
#[inline(always)]
fn simd_erfc_exact(x: F64x8) -> F64x8 {
    const ERX: f64 = 0.8450629115104675;
    #[rustfmt::skip]
    const PP: [f64; 5] = [0.12837916709551256, -0.3250421072470015, -0.02848174957559851, -0.005770270296489442, -2.3763016656650163e-5];
    #[rustfmt::skip]
    const QQ: [f64; 6] = [1.0, 0.39791722395915535, 0.0650222499887673, 0.005081306281875766, 0.00013249473800432164, -3.960228278775368e-6];
    #[rustfmt::skip]
    const PA: [f64; 7] = [-0.0023621185607526594, 0.41485611868374833, -0.3722078760357013, 0.31834661990116175, -0.11089469428239668, 0.035478304325618236, -0.002166375594868791];
    #[rustfmt::skip]
    const QA: [f64; 7] = [1.0, 0.10642088040084423, 0.540397917702171, 0.07182865441419627, 0.12617121980876164, 0.01363708391202905, 0.011984499846799107];
    #[rustfmt::skip]
    const RA: [f64; 8] = [-0.009864944034847148, -0.6938585727071818, -10.558626225323291, -62.375332450326006, -162.39666946257347, -184.60509290671104, -81.2874355063066, -9.814329344169145];
    #[rustfmt::skip]
    const SA: [f64; 9] = [1.0, 19.651271667439257, 137.65775414351904, 434.56587747522923, 645.3872717332679, 429.00814002756783, 108.63500554177944, 6.570249770319282, -0.0604244152148581];
    #[rustfmt::skip]
    const RB: [f64; 7] = [-0.0098649429247001, -0.799283237680523, -17.757954917754752, -160.63638485582192, -637.5664433683896, -1025.0951316110772, -483.5191916086514];
    #[rustfmt::skip]
    const SB: [f64; 8] = [1.0, 30.33806074348246, 325.7925129965739, 1536.729586084437, 3199.8582195085955, 2553.0504064331644, 474.52854120695537, -22.44095244658582];

    let nan = x.simd_ne(x);
    let pos_inf = x.simd_eq(F64x8::splat(f64::INFINITY));
    let neg_inf = x.simd_eq(F64x8::splat(f64::NEG_INFINITY));
    let ax = x.abs();
    let z2 = ax * ax;

    let small = ONE - (x + x * simd_horner(z2, &PP) / simd_horner(z2, &QQ));
    let s = ax - ONE;
    let bridge = (ONE - F64x8::splat(ERX)) - simd_horner(s, &PA) / simd_horner(s, &QA);

    let tail_ax = ax.simd_clamp(F64x8::splat(1.25), F64x8::splat(28.0));
    let inv = ONE / (tail_ax * tail_ax);
    let ratio = inv.simd_lt(F64x8::splat(0.1225)).select(
        simd_horner(inv, &RB) / simd_horner(inv, &SB),
        simd_horner(inv, &RA) / simd_horner(inv, &SA),
    );
    let z = F64x8::from_bits(tail_ax.to_bits() & Simd::<u64, 8>::splat(0xffff_ffff_0000_0000));
    let exp_hi = <F64x8 as SimdReal>::exp(-z * z - F64x8::splat(0.5625));
    let exp_lo = <F64x8 as SimdReal>::exp((z - tail_ax) * (z + tail_ax) + ratio);
    let tail = ax
        .simd_ge(F64x8::splat(28.0))
        .select(ZERO, (exp_hi * exp_lo) / tail_ax);

    let outer_pos = ax.simd_lt(F64x8::splat(1.25)).select(bridge, tail);
    let outer = x
        .simd_ge(ZERO)
        .select(outer_pos, F64x8::splat(2.0) - outer_pos);
    let finite = ax.simd_lt(F64x8::splat(0.84375)).select(small, outer);
    let special = pos_inf.select(ZERO, neg_inf.select(F64x8::splat(2.0), finite));
    nan.select(F64x8::splat(f64::NAN), special)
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
    let square = den * den;
    let normal = square.is_normal();
    let direct = -num / square;
    // The partial can be representable even when the square overflows or underflows.
    let partial = if normal.all() {
        direct
    } else {
        normal.select(direct, -(num / den) / den)
    };
    let safe_zero = num.simd_eq(ZERO) & den.simd_ne(ZERO) & den.is_finite();
    safe_zero.select(ZERO, partial)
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
    /// Lane-wise `self * a + b`.
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        if b.idx != CONST_IDX {
            with_active_ref(|s| s.tape.check_parent(&b.0))
                .expect("attempted to operate on TapeVar8 without an active SIMD tape");
        }
        self * a + b
    }
    /// Lane-wise exponential `exp(x)`.
    pub fn exp(self) -> Self {
        let g = <F64x8 as SimdReal>::exp(self.0.val);
        active_unary(self, g, g)
    }
    /// Lane-wise natural logarithm `ln(x)`.
    pub fn ln(self) -> Self {
        active_unary(self, <F64x8 as SimdReal>::ln(self.0.val), ONE / self.0.val)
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
        match n {
            0 => Self::one(),
            1 => self,
            -1 => 1.0 / self,
            n if n > 0 => {
                let x_nm1 = simd_powu(self.0.val, (n - 1) as u32);
                active_unary(self, x_nm1 * self.0.val, F64x8::splat(f64::from(n)) * x_nm1)
            }
            n => {
                let p = simd_powu(self.0.val, n.unsigned_abs());
                let v = ONE / p;
                let px = p * self.0.val;
                let nf = F64x8::splat(f64::from(n));
                active_unary(
                    self,
                    v,
                    px.is_finite().select(nf / px, nf * (v / self.0.val)),
                )
            }
        }
    }
    /// Lane-wise sine `sin(x)`.
    pub fn sin(self) -> Self {
        active_unary(self, StdFloat::sin(self.0.val), StdFloat::cos(self.0.val))
    }
    /// Lane-wise cosine `cos(x)`.
    pub fn cos(self) -> Self {
        active_unary(self, StdFloat::cos(self.0.val), -StdFloat::sin(self.0.val))
    }
    /// Lane-wise hyperbolic tangent `tanh(x)`.
    pub fn tanh(self) -> Self {
        let (g, slope) = simd_tanh(self.0.val);
        active_unary(self, g, slope)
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
    /// Branchless lane-wise minimum matching scalar `if a <= b { a } else { b }`.
    pub fn min_val(self, other: Self) -> Self {
        select_binary(self.0.val.simd_le(other.0.val), self, other)
    }
    /// Branchless lane-wise maximum matching scalar `if a >= b { a } else { b }`.
    pub fn max_val(self, other: Self) -> Self {
        select_binary(self.0.val.simd_ge(other.0.val), self, other)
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
    ($($trait:ident::$method:ident, $assign:ident::$amethod:ident => ($v:expr, $wa:expr, $wb:expr));+ $(;)?) => {
        $(
            impl $trait for TapeVar8 {
                type Output = Self;
                fn $method(self, o: Self) -> Self {
                    let (a, b) = (self.0.val, o.0.val);
                    active_binary(self, o, ($v)(a, b), ($wa)(a, b), ($wb)(a, b))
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
    Add::add, AddAssign::add_assign => (|a, b| a + b, |_, _| ONE,     |_, _| ONE);
    Sub::sub, SubAssign::sub_assign => (|a, b| a - b, |_, _| ONE,     |_, _| NEG_ONE);
    Mul::mul, MulAssign::mul_assign => (|a, b| a * b, |_, b| b,       |a, _| a);
    Div::div, DivAssign::div_assign => (|a, b| a / b, |_, b| ONE / b, div_wb);
);
