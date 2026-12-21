# infergen/kernels/ (Layer 0 — Leaf Compute Kernels)

## Layer Contract
- **Rank**: `0` (strict leaf).
- **Allowed `infergen` imports**: **NONE** (`checks/layer_deps.py` forbids importing any other `infergen.*` subpackage). Only `torch`, `triton`, and Python stdlib are permitted.
- **File & function size**: Every file `<= 800` lines (`checks/file_size.py`); every function `<= 150` lines (`checks/func_size.py`).

## Module Map
- `device.py`: `_HAS_TRITON`, `_HAS_TRITON_PDL`, single canonical `device_props()` cache, `device_pdl()`, `contig_1d()`, `eager_fast_ok()`, `num_stages_for_smem()`.
- `kv_decode.py`: Unified Split-K FlashDecoding (`_kv_decode_gqa_kernel`, `_kv_decode_head_kernel`, `_kv_decode_reduce_kernel`) and 2D causal/multi-Q/varlen FlashAttention (`_causal_sdpa_2d_kernel`) covering static, batched, ring, paged, and chunked SDPA ops.
- `kv_write.py`: Unified KV write kernel (`_kv_write_kernel`), `_view_kv_3d`, and all static/batched/ring/pair/paged KV write custom ops.
- `varlen_prefill.py`: Variable-length packed SDPA op, KV deposit, causal conv1d, trailing ring deposit, and causal shift kernels.
- `recurrence.py`: Unified register-resident gated-delta, lightning, and block-scan SSM recurrence/slot-step kernels and custom ops.
- `chunk_gated_delta.py`: Chunkwise parallel Tensor Core WY gated-delta prefill & fused slot-step decode kernels.
- `chunk_ssm.py`: Chunkwise parallel Tensor Core block-scan SSM prefill & fused slot-step decode kernels.
- `fused_norms.py`: Unified RMSNorm, gated RMSNorm, and SwiGLU/GeGLU Triton kernels & custom ops.
- `fused_ops.py`: ReLU^2, half-split RoPE, slot-indexed depthwise conv1d, and GPU decode stepper kernels & custom ops.
- `moe_gemm.py`: Zero-gather, zero-scatter grouped MoE Triton kernels (`native_grouped_moe_mlp`, `native_grouped_moe_swiglu`).
- `affine_scan.py`: Associative affine-scan Triton kernels (`affine_elementwise`, `affine_reduction`, `try_affine_scan`) and `_affine_reduction` FX recognizer.
- `custom_ops.py`: Thin registration shim importing all modules defining `@torch.library.custom_op('infergen::native_*')` ops.

## Verification
```bash
python3 checks/run_checks.py
python3 tests/regression.py --only running_scan_repro.py
```
