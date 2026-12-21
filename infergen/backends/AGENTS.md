# infergen/backends/ (Layer 5 — Serving Engine Adapters)

## Layer Contract
- **Rank**: `5`.
- **Allowed `infergen` imports**: Layers `0..4` (`ir`, `state`, `kernels`, `compiler`, `acceleration`, `runtime`, `parallel`) and neutral shared helpers (`_token_stream.py`, `_fx_lower.py`).
- **Sibling isolation** (enforced by `checks/layer_deps.py`): `vllm/`, `sglang/`, and `transformers/` must NEVER import each other.
- **Forbidden imports**: `planning/`.
- **Terminology**: Use exact backend names (`vLLM backend`, `SGLang backend`, `Transformers backend`, `native backend`). Never emit architecture-name string dispatch literals.
- **File size**: Every file `<= 800` lines (`checks/file_size.py`); every new function `<= 150` lines (`checks/func_size.py`).

## Module Map
- `_fx_lower.py`: Neutral shared FX lowering helpers (attribute resolution, module alias collection, device/dtype normalization, gated short-conv core matcher, linear position proof, output-head & MLP activation builders, TF32/RoPE helpers).
- `_token_stream.py`: Neutral shared token-stream scan/attention adapter used by both `transformers/` and `sglang/`.
- `vllm/`:
  - `plugin.py`: Standalone vLLM general-plugin emitter and runtime fallback loader (`emit()`, `_load_engine_model()`).
  - `history_ops.py`, `short_conv_ops.py`: Paged history projections and gated short-conv custom ops.
  - `triton_attn.py`, `attention_ops.py`: Unified vLLM Triton block-sparse & history-paged attention kernels (reusing Layer-0 `kv_decode`/`moe_gemm`) and `BlockAttention`.
  - `builders.py`, `emission_prep.py`, `emission_passes.py`, `emission.py`, `pipeline.py`, `model.py`: Declarative `BuilderRegistry`, lowering/rewriting passes, `emit()`, pipeline-parallel lowering, and `KernelModel`.
  - `regions/`: Rotary ops, MoE/MLP regions (`core_regions.py`), and attention/MLA/sparse/mixer regions (`attention_sparse.py`).
- `sglang/`: SGLang backend modules (`modules.py`), graph emission (`emit_graph.py`), and token-stream emission (`emit_token.py`).
- `transformers/`: Hidden-stream (`hidden_stream.py`) and `install()` (`install.py`), re-exporting shared token-stream helpers from `_token_stream.py`.

## Verification
```bash
python3 checks/run_checks.py
python3 tests/regression.py --only vllm_e2e_specs.py
python3 tests/regression.py --only vllm_e2e_paged.py
```
