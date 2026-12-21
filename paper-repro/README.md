# Paper Reproduction Suite (`arXiv:2612.18018v1`)

This directory is a **self-contained reproduction artifact** for the paper
*No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference* (`arXiv:2612.18018v1`),
maintained on the `arxiv_repro` branch so `main` stays focused on the core library.

It is intentionally isolated from the core `infergen/` package, `tests/`, `checks/`, and `pyproject.toml`
with zero cross-coupling.

## Contents

- [`REPRO-REPORT.md`](REPRO-REPORT.md) — Complete side-by-side comparison of reproduced measurements against every figure and table in `arXiv:2612.18018v1`.
- `scripts/` — Portable reproduction scripts for every experiment plus result aggregation:
  - `prepare_datasets.py` — Downloads and formats ShareGPT, HumanEval, and GovReport into `paper-repro/datasets/`.
  - `vllm_helper.py` — Shared prompt loading and vLLM V1 subprocess registration helper.
  - `bench_table1_fig8.py` — Table 1, Figure 8(a–d), and Figure 10(c).
  - `bench_fig6_vllm.py` — Figure 6 (vLLM backend vs native vLLM across 6 mature models) and Figure 11(a–b) cross-GPU comparisons.
  - `bench_fig7_unsupported.py` & `nanogpt_models.py` — Figure 7 (`Modded-NanoGPT #41` and `#85`).
  - `bench_fig7_ouro.py` & `bench_ouro_native.py` — Figure 7 (`ByteDance/Ouro-2.6B` and `ByteDance/Ouro-1.4B`).
  - `bench_fig9_cow.py` — Figure 9 (native backend Rust scheduler prefix recovery and COW).
  - `bench_fig10ab_gemma3n.py` — Figure 10(a–b) (`Gemma3n-E2B` Shared KV vs Independent KV).
  - `bench_fig11cd_engines.py` — Figure 11(c–d) (SGLang backend vs native SGLang and Transformers backend vs native Transformers).
  - `bench_table5_compile.py` — Table 5 (cold compilation latency).
  - `audit_sec74_sample.py` — Section 7.4 sample audit against `tests/hf-matrix.json`.
  - `aggregate_results.py` — Aggregates all JSON receipts under `results/` into a single verified summary.
- `results/` — Sanitized JSON measurement receipts backing every number in [`REPRO-REPORT.md`](REPRO-REPORT.md).

## Environment Setup

Because SGLang requires a different `transformers` minor version than vLLM (`transformers==5.19.0` vs `transformers>=5.20.0`), reproduction uses two isolated virtual environments:

1. **Main / vLLM / Transformers / Native environment**:
   - Python 3.12, `torch==2.14.0+cu130`, `transformers==5.22.2`, `vllm==0.34.0`, `sympy>=1.12`
   - `timm` (required by `Gemma3nForConditionalGeneration`)
   - Optional Rust extension `infergen.runtime._native_rt` built with `maturin develop --release -m rust/infergen_rt/Cargo.toml` (required for Figure 9 prefix caching).
2. **SGLang environment** (for Figure 11(c–d) SGLang comparisons only):
   - Python 3.12, `torch==2.14.1+cu130`, `transformers==5.19.0`, `sglang==0.5.23`.

Install `InferGen` editable from the repository root (`pip install --no-deps -e .`) in each environment.

## Quickstart

```bash
# 1. Prepare public prompt datasets (writes paper-repro/datasets/{sharegpt,humaneval,govreport}.json)
python3 paper-repro/scripts/prepare_datasets.py

# 2. Verify all recorded receipts and print aggregated summary
python3 paper-repro/scripts/aggregate_results.py

# 3. Example: reproduce Table 1 & Figure 8(a-c) for Qwen3-8B on a single RTX 5090
python3 paper-repro/scripts/bench_table1_fig8.py \
  --model-label Qwen3-8B --ckpt Qwen/Qwen3-8B \
  --out-json paper-repro/results/table1_fig8/Qwen3-8B-local.json

# 4. Example: reproduce Figure 6 for Qwen3-8B (vLLM backend vs native vLLM)
python3 paper-repro/scripts/bench_fig6_vllm.py \
  --model-label Qwen3-8B --ckpt Qwen/Qwen3-8B \
  --tp 1 --workloads sharegpt,humaneval,govreport --rounds 3 \
  --out-json paper-repro/results/fig6/Qwen3-8B-local.json

# 5. Example: reproduce Figure 10(a-b) for Gemma3n-E2B (Shared KV vs Independent KV)
python3 paper-repro/scripts/bench_fig10ab_gemma3n.py \
  --ckpt unsloth/gemma-3n-E2B-it --rounds 3 \
  --out-json paper-repro/results/fig10/Gemma3n-E2B-local.json

# 6. Example: reproduce Table 5 cold compile time on CPU
python3 paper-repro/scripts/bench_table5_compile.py \
  --model Qwen3-8B --ckpt Qwen/Qwen3-8B --target both --rounds 3 --threads 8 \
  --out-json paper-repro/results/table5/Qwen3-8B-local.json
```

Downloaded datasets (`paper-repro/datasets/`), local outputs (`paper-repro/local-results/`, `paper-repro/results/**/*-local.json`), and logs (`paper-repro/logs/`, `paper-repro/**/*.log`) are git-ignored so local caches, raw logs, and rerun artifacts stay out of the repository. `audit_sec74_sample.py` writes to `paper-repro/local-results/sec74_sample_audit.json` by default instead of overwriting tracked receipts.
Override the dataset directory with `INFERGEN_DATASETS_DIR=/path/to/datasets` if stored outside `paper-repro/datasets/`.
For `Modded-NanoGPT` tokenization without passing a local path, set `INFERGEN_NANOGPT_TOKENIZER` (defaults to `Qwen/Qwen3-0.6B`).
