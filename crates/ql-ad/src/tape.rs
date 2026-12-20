mod arena_core;
mod checkpoint;
mod jet_hessian;
mod real_ops_and_revolve;
mod simd_tape;
#[cfg(test)]
mod tests;

use std::{cell::RefCell, thread::LocalKey};

pub use arena_core::{
    AdjointResult, ArenaTape, CONST_IDX, OpHessianRecord, OpRecord, TapeGuard, TapeScope, TapeVar,
    gradient_from, rewind_to_mark, set_mark, start_recording, start_recording_with_hessian,
    stop_recording, try_gradient_from,
};
pub use real_ops_and_revolve::{
    SavineRevolveCheckpointReport, SavineRevolveCheckpointSpec,
    execute_savine_revolve_checkpointed_adjoint,
};
pub use simd_tape::{
    SimdAdjointAccumulator, SimdAdjointResult, SimdTapeGuard, SimdTapeScope, TapeVar8,
    sum_simd_lanes,
};

// Only commit after a successful return. A caught panic must leave the
// enclosing calculation with its original mark and accumulated derivatives.
fn with_rollback<R>(
    f: impl FnOnce() -> R,
    rollback: impl FnOnce(&R) -> bool,
    restore: impl FnOnce(),
) -> R {
    struct Restore<F: FnOnce()>(Option<F>);
    impl<F: FnOnce()> Drop for Restore<F> {
        fn drop(&mut self) {
            if let Some(restore) = self.0.take() {
                restore();
            }
        }
    }

    let mut guard = Restore(Some(restore));
    let result = f();
    if !rollback(&result) {
        guard.0 = None;
    }
    result
}

// Keep suspended recordings on their owning thread. The guard keeps its
// original ID even if a callback stops or replaces the recording in its scope.
struct GuardStack<T> {
    owner: Option<u32>,
    close_after_borrow: bool,
    suspended: Vec<(Option<u32>, Option<T>)>,
}

impl<T> GuardStack<T> {
    const fn new() -> Self {
        Self {
            owner: None,
            close_after_borrow: false,
            suspended: Vec::new(),
        }
    }

    fn enter(&mut self, slot: &mut Option<T>, id: u32, next: T) {
        if self.owner.is_some() || slot.is_some() {
            self.suspended.push((self.owner, slot.take()));
        }
        self.owner = Some(id);
        *slot = Some(next);
    }

    fn close(
        guards: &'static LocalKey<RefCell<Self>>,
        active: &'static LocalKey<RefCell<Option<T>>>,
        id: u32,
        finish: fn(&mut T),
        restored: fn(&Option<T>),
    ) -> Option<T> {
        // A guard in user thread-local storage can outlive either slot at shutdown.
        guards
            .try_with(|guards| {
                let mut stack = guards.borrow_mut();
                if stack.owner != Some(id) {
                    let i = stack
                        .suspended
                        .iter()
                        .rposition(|(key, _)| *key == Some(id))?;
                    let (_, mut tape) = stack.suspended.remove(i);
                    if let Some(t) = tape.as_mut() {
                        finish(t);
                    }
                    return tape;
                }
                active
                    .try_with(|cell| {
                        let Ok(mut slot) = cell.try_borrow_mut() else {
                            // The callback still owns a mutable reference to this tape.
                            stack.close_after_borrow = true;
                            return None;
                        };
                        let tape = stack.pop(&mut slot, finish);
                        restored(&slot);
                        tape
                    })
                    .ok()?
            })
            .ok()?
    }

    fn pop(&mut self, slot: &mut Option<T>, finish: fn(&mut T)) -> Option<T> {
        self.close_after_borrow = false;
        if let Some(t) = slot.as_mut() {
            finish(t);
        }
        let (owner, previous) = self.suspended.pop().unwrap_or_default();
        self.owner = owner;
        std::mem::replace(slot, previous)
    }
}
