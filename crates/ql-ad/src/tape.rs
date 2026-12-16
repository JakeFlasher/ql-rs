mod arena_core;
mod checkpoint;
mod jet_hessian;
mod real_ops_and_revolve;
mod simd_tape;
#[cfg(test)]
mod tests;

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
