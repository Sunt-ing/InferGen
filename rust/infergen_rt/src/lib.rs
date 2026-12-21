//! Rust single-table Host Scheduler, single-H2D packed control slab, thin CUDA Runtime FFI,
//! and on-GPU heterogeneous prefix snapshot pool metadata for InferGen NativeBatchEngine.

pub mod admission;
pub mod block_table;
pub mod cuda_ffi;
pub mod packed_ctl;
pub mod prefix_pool;
pub mod scheduler;

#[cfg(test)]
mod scheduler_tests;

#[cfg(feature = "extension-module")]
mod py_bindings;
