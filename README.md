# InferGen

**InferGen** automatically derives incremental autoregressive decode state, cache lifetimes, and backend execution plans directly from plain full-sequence PyTorch `forward()` code — without per-model handwritten KV/recurrent caches or model-name dispatch.

> **Paper:** *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference* ([arXiv:2612.18018](https://arxiv.org/abs/2612.18018))

## Overview

Modern LLM inference engines require manual per-architecture implementations for every new attention variant, sliding window, state-space mixer, or hybrid layer. InferGen treats incremental decoding as a compiler problem:

- **Plain PyTorch input**: Captures a standard full-sequence `torch.nn.Module` via symbolic `torch.export`, without requiring cache plumbing or custom serving hooks in the model definition.
- **Zero model-name dispatch**: State derivation, cache retention, and primitive lowering depend strictly on the captured IR, tensor shapes, dtypes, and parameter structure (statically checked by `tests/no_arch_dispatch.py` and verified by anonymous-rename tests).
- **Certified, fail-closed acceleration**: Structured mathematical primitives (attention, sliding windows, causal convolutions, gated linear recurrences, block-scan SSMs, MoE routing) are matched structurally and certified against reference semantics before lowering, falling back safely on any mismatch.
- **Four execution backends**:
  - **native backend** (`infergen/runtime/`): Built-in incremental executor, continuous-batching `NativeBatchEngine`, paged KV pools, prefix sharing, and an optional Rust PyO3 host scheduler (`rust/infergen_rt/`).
  - **vLLM backend** (`infergen/backends/vllm/`): Emits vLLM model plugins with paged KV / hybrid state interfaces.
  - **SGLang backend** (`infergen/backends/sglang/`): Injects derived execution plans via `sglang.srt.plugins` / external model packages.
  - **Transformers backend** (`infergen/backends/transformers/`): Attaches derived incremental plans to `transformers` `generate()`.

## Installation

Requires Python 3.10+ and PyTorch 2.10–2.16 (tested with PyTorch 2.14 / 2.16 and Transformers 5.22 / 5.27).

```bash
git clone https://github.com/Sunt-ing/InferGen.git
cd InferGen
pip install -e .
```

Optional extras (HuggingFace Transformers fixtures, serving engines, Rust build toolchain, and `timm` for `Gemma3n`):

```bash
pip install -e ".[test]"
# Optional serving / model extras:
# pip install -e ".[vllm]"     # vLLM backend runtime
# pip install -e ".[sglang]"   # SGLang backend runtime
# pip install -e ".[gemma3n]"  # timm dependency for Gemma3n checkpoints
```

### Optional Rust Runtime Extension

`NativeBatchEngine` supports an optional zero-allocation Rust host scheduler, packed pinned H2D control slab, and heterogeneous prefix snapshot pool (installed as `_native_rt` and exposed as `infergen.runtime._native_rt`). This extension is built from source only (not published as a standalone prebuilt PyPI wheel); when absent, `scheduler="auto"` falls back cleanly to the pure Python scheduler.

```bash
pip install "maturin>=1.16,<2.0"
maturin develop --release --manifest-path rust/infergen_rt/Cargo.toml
```

### SGLang Plugin & Exported Artifacts

The `infergen` package registers a lightweight `sglang.srt.plugins` entry point that is **disabled by default**: when `INFERGEN_SGLANG_ENABLE` is unset, plugin discovery does not import PyTorch or InferGen implementation submodules and registers no hooks, so installing `infergen` never interferes with regular SGLang servers in the same environment:

- **Enable**: set `INFERGEN_SGLANG_ENABLE=1` (and optionally `SGLANG_PLUGINS=infergen`). When enabled, `prepare()` triggers only for unquantized checkpoints with `pp_size == 1`, `revision is None`, `model_impl in ("auto", "sglang")`, no `json_model_override_args`, and no pre-set `SGLANG_EXTERNAL_MODEL_PACKAGE`.
- **Model loading, cache & fallback**: when triggered, `prepare()` spawns a subprocess that loads the checkpoint on CPU in FP32 via `AutoModelForCausalLM.from_pretrained()` (which may download weights from HuggingFace Hub if not cached locally) and writes emitted code and `capture.log` under `${XDG_CACHE_HOME:-~/.cache}/infergen/sglang/`. Unsupported configurations or capture errors fail closed by default; set `INFERGEN_SGLANG_ALLOW_FALLBACK=1` to fall back to native SGLang instead of raising.
- **Disable**: leave `INFERGEN_SGLANG_ENABLE` unset (default) or restrict `SGLANG_PLUGINS`.
- **Exported `.pt2` & emitted code**: `emit_region()` saves `.pt2` archives (which bundle weights and example inputs; ignored by `.gitignore` via `*.pt2`), and `infergen.backends.vllm.plugin.emit()` writes caller-supplied configs into the generated module. Emit to a directory outside the repository and share only synthetic inputs and public configs.

## Quickstart

Given a plain full-sequence PyTorch model with no KV-cache code, `synthesize_forward` derives an incremental decode plan automatically:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from infergen.planning import synthesize_forward


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 32, heads: int = 4):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.embed = nn.Embedding(vocab, dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        t = tokens.shape[0]
        x = self.embed(tokens)
        q, k, v = self.qkv(x).view(t, 3, self.heads, self.head_dim).unbind(1)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.proj(attn.transpose(0, 1).reshape(t, -1))
        return self.lm_head(x + out)


torch.manual_seed(0)
model = TinyCausalLM().eval()
tokens = torch.tensor([3, 14, 15, 9, 26, 5, 35], dtype=torch.long)

plan = synthesize_forward(model, tokens[:4], max_length=64, derived_only=True)
prefill_out = plan.append(tokens[:6], allow_unverified_numerics=True)
decode_out = plan.append(tokens[6:7], allow_unverified_numerics=True)

with torch.no_grad():
    ref_out = model(tokens)

max_err = (torch.cat([prefill_out, decode_out], dim=0) - ref_out).abs().max().item()
ret = plan.retention()
print(f"max_abs_err={max_err:.2e}")
print(
    "position:", plan.position,
    "retained_bytes:", ret["retained_bytes"],
    "recoverability:", ret["recoverability"],
)
```

## Using HuggingFace Models & Backends

All four execution backends consume plain full-sequence models (with `use_cache=False` during capture). When capturing HuggingFace `transformers` models with `synthesize_forward`, pass `external_libraries=("transformers",)` to declare the external namespace contract, and pass `allow_unverified_numerics=True` to opt in to floating-point regrouping during incremental execution:

```python
import tempfile
import torch
from transformers import AutoModelForCausalLM
from infergen.planning import synthesize_forward
from infergen.runtime.batch import NativeBatchEngine
from infergen.backends import sglang as sglang_backend
from infergen.backends import transformers as hf_backend
from infergen.backends import vllm as vllm_backend

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B", dtype=torch.float32, attn_implementation="eager"
).eval()
example = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)

# 1. Native backend (single-sequence derived plan + continuous batching)
#    Call plan.to("cuda", dtype=torch.bfloat16) to move a CPU-captured plan to GPU.
class Trunk(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.inner.model(tokens.unsqueeze(0), use_cache=False).last_hidden_state.squeeze(0)

plan = synthesize_forward(Trunk(model).eval(), example, max_length=256, external_libraries=("transformers",))
engine = NativeBatchEngine(
    plan, model.get_output_embeddings(), max_batch_size=8, max_seq_len=256,
    use_cudagraph=False, gpu_memory_utilization=None,
)
tokens_out = engine.generate([[1, 2, 3, 4], [1, 2, 5, 6]], max_new_tokens=16, allow_unverified_numerics=True)

# 2. vLLM backend (emits a vLLM-compatible model module and kernel-plan.json;
#    compile_model defaults to automatic torch.compile when all lowered ops support it)
with tempfile.TemporaryDirectory() as out_dir:
    emitted = vllm_backend.emit(out_dir, model, example, architecture="InferGenQwen3", max_length=256)
    # To serve with vLLM (including spawned vLLM V1 workers), either set
    #   INFERGEN_VLLM_MODEL_DIR=/path/to/out_dir  (auto-registered via vllm.general_plugins)
    # or register manually via vllm.model_executor.models.ModelRegistry:
    #   ModelRegistry.register_model("InferGenQwen3", "infergen_vllm_model:InferGenQwen3")
    #   llm = LLM(model="Qwen/Qwen3-0.6B", hf_overrides={"architectures": ["InferGenQwen3"]})

# 3. SGLang backend (emits a standalone SGLang external model package)
with tempfile.TemporaryDirectory() as out_dir:
    sglang_backend.emit_graph(out_dir, model, example, name="InferGenQwen3", max_length=256)

# 4. Transformers backend (attaches a derived execution plan to model.generate()
#    and restores SDPA attention automatically when supported)
hf_backend.install(model, max_length=256)
generated = model.generate(example[:4].unsqueeze(0), max_new_tokens=16, do_sample=False)
```

### Reproducing Paper Mechanics (`arXiv:2612.18018`)

Three self-contained CPU scripts under `examples/` reproduce the core compiler, state-retention, and multi-backend mechanics without requiring checkpoint downloads or GPUs (full GPU throughput harnesses, multi-GPU TP=4 scripts, and recorded receipts for Section 8 live on the [`arxiv_repro`](https://github.com/Sunt-ing/InferGen/tree/arxiv_repro/paper-repro) branch):

```bash
# Section 4.2 Figure 2 Running Example (shared KV, sliding window, cumsum, recoverability, truncate vs snapshot)
python3 examples/running_example.py

# Tiny config-instantiated HuggingFace models across all four backends + cold compile timing
python3 examples/hf_all_backends.py

# Section 8 CPU mechanics: Sequences.fork COW, NativeBatchEngine prefix cache, shared KV pages, O(w) window, looped layers
python3 examples/paper_ablations_cpu.py
```

## Repository Layout

The `infergen/` Python package enforces a mechanical 7-layer forward-only DAG (`checks/layer_deps.py`):

- `infergen/` — Core library:
  - **Layer 0 (leaf):** `ir.py`, `state.py`, `kernels/` — Cross-layer typed boundary contracts, state utilities, and pure Triton/PyTorch kernels.
  - **Layer 1 (analysis):** `compiler/` — Symbolic capture (`capture/`), FX decomposition (`decomp/`), stream/algebraic analysis (`analysis/`), region evaluation (`region/`), causal history contraction (`history/`), and program synthesis (`program/`).
  - **Layer 2 (rewrites):** `acceleration/` — Reference math specs (`specs/`), structural primitive matchers & fail-closed certifiers (`primitives/`), recurrence lowering (`recurrence/`), emission verification (`structured_region.py`, `emission.py`), and lowering driver (`lowering/`).
  - **Layer 3 (engine):** `runtime/` — Native continuous-batching engine (`batch/`), paged block allocator & paged SDPA (`paged/`), cache strategies, sequence lifecycle, and prefix replay (`cache_strategy.py`, `sequences.py`, `replay.py`).
  - **Layer 4 (sharding):** `parallel/` — Tensor- and pipeline-parallel sharding planners (`shard_map.py`).
  - **Layer 5 (adapters):** `backends/` — Mutually isolated adapters for the vLLM backend (`vllm/`), SGLang backend (`sglang/`), and Transformers backend (`transformers/`), plus neutral shared helpers (`_token_stream.py`, `_fx_lower.py`).
  - **Layer 6 (facade):** `planning/`, `__init__.py` — High-level synthesis entry points (`synthesize_forward`, `synthesize_math_plan`, `synthesize_native`).
- `rust/infergen_rt/` — Optional Rust PyO3 runtime extension (`_native_rt`) with zero-dependency unit tests.
- `checks/` — Mechanical architectural guardrails (7-layer & intra-package DAGs, `<= 800`-line file cap, `<= 150`-line function cap, nesting/branch bounds, undefined globals, typed boundary contracts).
- `tests/` — Functional regression suites (`tests/regression.py`), CPU unit tests (`tests/unit/`), architecture coverage matrix (`tests/hf-matrix.json`), and static model-name dispatch checker (`tests/no_arch_dispatch.py`).
- `examples/` — Self-contained CPU scripts demonstrating the paper running example (`running_example.py`), all four backends on HuggingFace models (`hf_all_backends.py`), and small-scale Section 8 mechanism reproductions (`paper_ablations_cpu.py`).
- `docs/` — Semantics, theory, and verification documentation:
  - [`docs/CONTRACT.md`](docs/CONTRACT.md) — Incremental semantics contract, recoverability, and numerical bounds.
  - [`docs/COMPOSITION-THEORY.md`](docs/COMPOSITION-THEORY.md) — Compositional state and cache-invariance theory.
  - [`docs/STATE-PLAN.md`](docs/STATE-PLAN.md) — Auto-generated runtime state retention tables (`tests/state_table.py`).
  - [`docs/LOCAL-GATE.md`](docs/LOCAL-GATE.md) — Local verification gates and Rust build instructions.
- [`AGENTS.md`](AGENTS.md) — Architectural invariants and contribution guidelines.

## Verification & Tests

```bash
# Structural checks, static no-arch-dispatch, Rust core tests, and CPU unit tests
python3 checks/run_checks.py

# Partial structural run if the optional Rust extension is not built yet
python3 checks/run_checks.py --allow-skip-rust

# Static check verifying zero model-name dispatch in Python and Rust
python3 tests/no_arch_dispatch.py

# Fast CPU regression slice
CUDA_VISIBLE_DEVICES="" python3 tests/regression.py --cheap 30 --jobs 8

# Full functional regression suite
python3 tests/regression.py --jobs 8

# Pure Rust core unit tests (no external crates required)
rustc --edition 2021 --test rust/infergen_rt/src/lib.rs -o /tmp/infergen_rt_tests && /tmp/infergen_rt_tests
```

## Citation

If you use InferGen in your research, please cite:

```bibtex
@article{sun2026infergen,
  title   = {No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference},
  author  = {Ting Sun and Yixuan Qiu and Yanru Li and Quzhe Huang and Miaolei Zhang and Guangrong He and Xupeng Miao and ChonLam Lao},
  journal = {arXiv preprint arXiv:2612.18018},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.18018}
}
```

## License

InferGen is licensed under the [Apache License, Version 2.0](LICENSE) (Copyright 2026 WizardQuant). Third-party adaptations retain their original copyright and license notices in their respective source headers.
