# infergen/runtime/ (Layer 3 — Native & Paged State Execution)

## Layer Contract
- **Rank**: `3`.
- **Allowed `infergen` imports**: `ir`, `state`, `kernels` (rank 0), `compiler` (rank 1), `acceleration` (rank 2), and sibling modules in `runtime/`.
- **Forbidden imports**: `parallel/`, `backends/`, `planning/`.
- **File & function size**: Every file `<= 800` lines (`checks/file_size.py`); every non-Triton function `<= 150` lines (`checks/func_size.py`).

## Module Map
- `batch/`: Continuous-batching native runtime (`helpers.py`, `eligibility.py`, `step_codegen.py`, `prefill_codegen.py`, `suffix_prefill.py`, `paged_pool.py`, `packed_control.py`, `rust_runtime.py`, `prefix_pool.py`, `gpu_stepper.py`, `varlen_helpers.py`, `engine.py` with `NativeBatchEngine`).
- `../../rust/infergen_rt/`: Rust PyO3 single-table Host scheduler, single-H2D packed control slab, thin runtime-resolved CUDA Runtime FFI, and radix/COW prefix pool (`_native_rt` optional extension; build via `maturin develop --release --manifest-path rust/infergen_rt/Cargo.toml`).
- `paged/`: `BlockAllocator` and transactions (`allocator.py`), `PagedRows` and block tables (`rows.py`), and paged SDPA (`sdpa_triton.py`, `sdpa.py`).
- `cache_strategy.py`, `sequences.py`, `replay.py`: Cache allocation strategies, sequence lifecycle, and prefix replay/recovery.

## Verification
```bash
python3 checks/run_checks.py
python3 tests/regression.py --only sequence_runtime.py
python3 tests/regression.py --only prefix_fork_cow.py
```
