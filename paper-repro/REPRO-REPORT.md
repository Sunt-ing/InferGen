# Full Paper Reproduction Report (`arXiv:2612.18018v1`)

- **Paper**: *No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference* (`arXiv:2612.18018v1`)
- **Codebase**: `InferGen` `v0.1.0` (`main` release)
- **Software environment**:
  - Main environment (vLLM backend / Transformers backend / native backend): Python 3.12.12, `torch 2.14.0+cu130`, `transformers 5.22.2`, `vllm 0.34.0`, `timm 1.0.32`, source-built `infergen.runtime._native_rt`
  - Isolated SGLang environment (Figure 11(c–d) SGLang comparisons): Python 3.12.12, `torch 2.14.1+cu130`, `transformers 5.19.0`, `sglang 0.5.23`
- **Hardware**: NVIDIA RTX 5090 (32 GiB) and NVIDIA H200 (141 GiB); no A100 80 GB host was available, so A100 cells in Figure 11 are explicitly marked `unmeasured`.
- **Receipt verification**: Every number below can be recomputed directly from the machine-readable JSON receipts in `results/` via `python3 paper-repro/scripts/aggregate_results.py`.

---

## 1. Running Example & State Semantics Table (Figs 2–4, Tables 2–3)

Verified item-by-item via `examples/running_example.py` and `tests/state_table.py --check` (`"check": true`): producer-level KV sharing, sliding-window retention, value `cumsum`, recoverability classification (`truncatable` vs `length_bound`), and backward truncation vs snapshot restoration match the paper.

---

## 2. Table 1 & Figure 8(a–b): Full-Prefix Recomputation vs Incremental Execution (RTX 5090, BF16, batch=1, 8 GovReport x 128 out)

Receipts: `results/table1_fig8/{Qwen3-8B,LFM2-2.6B}-{recompute,inc-and-fig8*}.json`

| Model | Prompt Length | Paper Recompute Latency / Throughput | Measured Recompute Latency / Throughput | Paper Incremental Latency | Measured Incremental Latency | Paper Speedup | Measured Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-8B` | 512 | 50.9 s / 20.11 tok/s | **49.12 s / 20.85 tok/s** | 10.8 s | **10.46 s** | 4.7x | **4.69x** |
| `Qwen3-8B` | 2,048 | 194.0 s / 5.28 tok/s | **191.16 s / 5.36 tok/s** | 11.9 s | **11.63 s** | 16.3x | **16.44x** |
| `Qwen3-8B` | 8,192 | 1,136.9 s / 0.90 tok/s | **1,105.60 s / 0.93 tok/s** | 17.4 s | **17.39 s** | 65.5x | **63.58x** |
| `LFM2-2.6B` | 512 | 18.3 s / 55.88 tok/s | **18.08 s / 56.63 tok/s** | 4.2 s | **4.05 s** | 4.4x | **4.46x** |
| `LFM2-2.6B` | 2,048 | 62.5 s / 16.39 tok/s | **62.24 s / 16.45 tok/s** | 4.5 s | **4.40 s** | 13.7x | **14.14x** |
| `LFM2-2.6B` | 8,192 | 274.8 s / 3.73 tok/s | **272.38 s / 3.76 tok/s** | 6.1 s | **6.15 s** | 44.8x | **44.31x** |

Summary: **Fully reproduced.** All 6 cells fall within 0.4%–3.5% of the reported paper latencies and closely match the speedup curve.

---

## 3. Figure 8(c–d): Engine Kernel Lowering Ablation (16x2048 GovReport, 128 out, eager, no prefix cache)

Receipts: `results/table1_fig8/{Qwen3-8B-fig8c,LFM2-2.6B-fig8d}.json`

| Model | Batch | Paper Off -> On (Speedup) | Measured HF DynamicCache Off -> vLLM backend On (Speedup) | Notes |
| --- | ---: | ---: | ---: | --- |
| `Qwen3-8B` | 1 | 33.7 s -> 25.2 s (1.34x) | **33.67 s -> 25.13 s (1.34x)** | Matches the paper to two decimal places |
| `Qwen3-8B` | 16 | 31.8 s -> 4.2 s (7.52x) | **5.95 s -> 4.29 s (1.39x)** | On-latency matches closely (4.29 s vs 4.2 s); the public release has no vLLM "kernel mapping Off" toggle, so the Off measurement uses static aligned batch=16 in native Transformers rather than the paper's unmapped vLLM loop (31.8 s) |
| `LFM2-2.6B` | 1 | 15.3 s -> 11.4 s (1.35x) | **14.15 s -> 10.20 s (1.39x)** | Serial `batch=1` requests; matches paper speedup |
| `LFM2-2.6B` | 16 | 14.1 s -> 1.5 s (9.17x) | **2.08 s -> 1.55 s (1.34x)** | On-latency matches closely (1.55 s vs 1.5 s); Off-path difference same as above |

---

## 4. Figure 6: Mature Models — vLLM Backend vs Native vLLM (RTX 5090, BF16, median of 3 rounds)

Receipts: `results/fig6/*.json`

| Model | Config / Notes | ShareGPT (native vLLM / vLLM backend / ratio [paper]) | HumanEval (native vLLM / vLLM backend / ratio [paper]) | GovReport (native vLLM / vLLM backend / ratio [paper]) | First-Token Greedy Agreement (SH/HU/GO) |
| --- | --- | --- | --- | --- | --- |
| `Qwen3-8B` | TP=1, `compile_model=True` (default) | 3376.1 / 3364.4 / **0.9965x** [0.99x] | 4754.2 / 4745.6 / **0.9982x** [1.00x] | 177.8 / 177.8 / **0.9999x** [1.01x] | 252/256, 164/164, 63/64 |
| `Qwen3-8B` *(compile off ablation)* | TP=1, `compile_model=False` | 3376.1 / **2977.0** / **0.8818x (-11.8%)** | — | 177.8 / **158.2** / **0.8898x (-11.0%)** | — |
| `Qwen3-30B-A3B` | TP=4 MoE | 5386.4 / 5388.7 / **1.0004x** [1.05x] | 4627.8 / 4625.6 / **0.9995x** [1.00x] | 497.1 / 496.8 / **0.9993x** [1.00x] | 256/256, 164/164, 60/64 |
| `Qwen3.5-4B` | TP=1, text-only emission | 5452.9 / **6660.3** / **1.2214x** [1.03x] | 5012.0 / **5984.6** / **1.1940x** [0.97x] | 432.1 / **441.1** / **1.0210x** [0.98x] | **256/256, 164/164, 64/64** |
| `Zamba2-2.7B` | TP=1, `max_model_len=4096` | 3660.9 / 3651.0 / **0.9973x** [1.04x] | 5083.4 / 5227.1 / **1.0283x** [1.00x] | 650.9 / 659.1 / **1.0126x** [0.97x] | 253/256, 157/164, 62/64 |
| `LFM2-2.6B` | TP=1 | 14145.2 / 14337.6 / **1.0136x** [0.97x] | 13384.4 / 13609.9 / **1.0169x** [0.99x] | 582.5 / 595.4 / **1.0222x** [0.98x] | 250/256, 164/164, 64/64 |
| `Gemma3n-E2B` | TP=1, requires `timm` | 8287.4 / 8403.6 / **1.0140x** [1.03x] | 4692.8 / 4657.5 / **0.9925x** [0.98x] | 168.8 / 177.5 / **1.0512x** [1.03x] | 254/256, 164/164, 61/64 |

Summary: **All 6 models (18 pairs) completed.** Geometric mean of the vLLM backend relative to native vLLM is **1.0303x** (`Qwen3.5-4B` runs 19%–22% faster with 484/484 first-token agreement because native vLLM 0.34 loads the multimodal `Qwen3_5ForConditionalGeneration` vision tower and MRoPE path by default, whereas the text-only emitted vLLM backend drops 312 `model.visual.*`/`mtp.*` weights and MRoPE overhead; across the other 5 models / 15 pairs, geometric mean is **1.0094x**, range **0.9925x–1.0512x**).

---

## 5. Figure 7: Unsupported Architectures (RTX 5090, BF16, tok/s)

Receipts: `results/fig7/*.json`

| Model | Workload | Recompute (`torch.compile`) | Handwritten Serial Decoder | native backend (`NativeBatchEngine`) | vLLM backend |
| --- | --- | ---: | ---: | ---: | ---: |
| `NanoGPT #41` *(extracted standalone forward, random weights)* | ShareGPT | 804.23 | 428.88 | **31,992.81** (39.8x / 74.6x) | **32,745.83** (40.7x / 76.4x) |
| `NanoGPT #41` | HumanEval | 797.73 | 429.89 | **30,846.78** (38.7x / 71.8x) | **27,172.84** (34.1x / 63.2x) |
| `NanoGPT #41` | GovReport | 14.14 | 422.68 | **4,862.88** (343.9x / 11.5x) | **25,061.93** (1,772.4x / 59.3x) |
| `NanoGPT #85` *(extracted standalone forward, random weights)* | ShareGPT | 1,127.41 | 372.42 | **48,186.75** (42.7x / 129.4x) | **29,310.62** (26.0x / 78.7x) |
| `NanoGPT #85` | HumanEval | 1,059.43 | 373.43 | **39,421.11** (37.2x / 105.6x) | **24,306.55** (22.9x / 65.1x) |
| `NanoGPT #85` | GovReport | 14.16 | 365.96 | **4,951.63** (349.7x / 13.5x) | **22,167.64** (1,565.5x / 60.6x) |
| `Ouro-2.6B` (48L x 4 = 192 sites) | ShareGPT / HumanEval / GovReport | 26.79 / 26.79 / 0.23 | 18.50 / 18.38 / 11.48 | 32 GiB VRAM-bound (192-site 1.5 MiB/tok KV falls back to `max_slots=1` dense) | **445.23 / 1,150.36 / 16.48** (`max_model_len=12288`) |
| `Ouro-1.4B` (24L x 4 = 96 sites, reference) | ShareGPT / HumanEval / GovReport | 57.81 / 48.41 / 0.49 | 34.95 / 34.92 / 25.25 | **530.83 / 633.94** / OOM *(default CUDA graph, `max_slots=9`)* | **1,377.92 / 2,972.16 / 47.92** (`max_model_len=16384`) |

Notes:
- On `Ouro-2.6B` and `Ouro-1.4B`, the vLLM backend achieves **24.1x–62.6x** (`Ouro-2.6B`) and **39.4x–85.1x** (`Ouro-1.4B`) over the handwritten serial decoder, and **71.7x–97.8x** over recomputation on GovReport; on `Ouro-1.4B`, the default CUDA-graphed native backend (`max_slots=9`) reaches **530.83 tok/s** on ShareGPT and **633.94 tok/s** on HumanEval (**15.2x–18.2x** over handwritten serial).
- On `NanoGPT #41/#85`, the native backend reaches **343.9x–349.7x** over recomputation (GovReport) and **71.8x–129.4x** over the handwritten serial decoder (ShareGPT/HumanEval), while the vLLM backend (BF16, FULL CUDA graphs, `--no-prefix-caching`) reaches **22,168–32,746 tok/s** across all three workloads — up to **1,772.4x** over recomputation and **59.3x–78.7x** over the handwritten serial decoder.

---

## 6. Figure 9: Native Backend Prefix Recovery & COW (Rust Scheduler, RTX 5090)

Receipts: `results/fig9/{Qwen3-8B,LFM2-2.6B}.json`

| Model (Recoverability) | Workload | Exact Hits | No-Cache Paged Time | No-Cache Dense Time | Auto COW Paged Time (E2E Speedup) | Hit Requests / Token Hit Rate | COW Restores / Evictions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-8B` (`truncatable`, 0 length-bound) | `sharegpt_3turn` | 0/96 | 12.36 s | 11.75 s | **11.71 s (1.06x)** | 53/96 (55.2%) / 49.9% | 0 / 0 |
| `Qwen3-8B` | `overlap_50` | 0/64 | 17.55 s | 17.61 s | **13.29 s (1.32x)** | 60/64 (93.8%) / 46.9% | 0 / 0 |
| `Qwen3-8B` | `overlap_75` | 0/64 | 17.70 s | 17.65 s | **10.53 s (1.68x)** | 60/64 (93.8%) / 70.3% | 0 / 0 |
| `LFM2-2.6B` (`length_bound`, 22 conv states) | `sharegpt_3turn` | 0/96 | 8.35 s | 7.78 s | **9.56 s (0.87x)** | 23/96 (24.0%) / 16.7% | 23 / 67 |
| `LFM2-2.6B` | `overlap_50` | 0/64 | 8.45 s | 8.45 s | **7.43 s (1.14x)** | 60/64 (93.8%) / 46.9% | 60 / 96 |
| `LFM2-2.6B` | `overlap_75` | 0/64 | 8.45 s | 8.42 s | **6.37 s (1.33x)** | 60/64 (93.8%) / 70.3% | 60 / 36 |

Summary: Core mechanisms are verified — `Qwen3-8B` uses zero-copy backward truncation (`cow_restores=0`, **1.68x** end-to-end speedup at 75% overlap), while `LFM2-2.6B` classifies all 22 short-convolution states as `length_bound` and recovers via COW snapshots (**1.33x** end-to-end speedup at 75% overlap; under low-hit multi-turn traffic, snapshot eviction slightly outweighs reuse at 0.87x). Note that paper Figure 9(a) plots prefill recomputation time alone, whereas the table above reports full end-to-end wall time including decode.

---

## 7. Figure 10: State Sharing & $O(w)$ Bounded Retention

### 7.1 Figure 10(a–b): `Gemma3n-E2B` Shared KV vs Independent KV (32x2048 GovReport, 128 out, BF16, RTX 5090)

Receipt: `results/fig10/Gemma3n-E2B-shared-kv.json`. `vllm_backend.emit` identifies all 10 `shared_kv_from` sharing edges across 30 attention layers, compressing physical KV banks from 30 to 20 (exact **1.50x** memory reduction). Independent KV uses the identical weights and graph with `kv_sharing_target_layer_name` disabled in `checked_attention`; three-way first-token greedy agreement is **32/32** across all budgets:

| KV Budget | Mode | Physical KV Blocks | KV Capacity (tokens) | Peak Concurrency (2560 tok/req) | Measured Throughput (tok/s, median of 3) | vs Independent KV | First-Token Agreement |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 256 MiB | Independent KV (sharing off) | 341 | 4,279 | 1.67x | 357.21 | 1.00x | — |
| 256 MiB | **Shared KV (vLLM backend)** | **512** (**1.50x**) | **6,425** (**1.50x**) | **2.51x** (**1.50x**) | **566.99** | **1.587x (+58.7%)** | **32/32** vs Indep |
| 256 MiB | native vLLM (built-in shared KV) | 512 | 6,425 | 2.51x | 562.95 | 1.576x (vLLM backend = 1.007x native vLLM) | **32/32** vs native vLLM |
| 1,024 MiB | Independent KV (sharing off) | 1,365 | 17,129 | 6.69x | 1,208.77 | 1.00x | — |
| 1,024 MiB | **Shared KV (vLLM backend)** | **2,048** (**1.50x**) | **25,700** (**1.50x**) | **10.04x** (**1.50x**) | **1,173.03** | **0.970x** *(compute-bound)* | **32/32** vs Indep |
| 1,024 MiB | native vLLM (built-in shared KV) | 2,048 | 25,700 | 10.04x | 1,164.34 | 0.963x (vLLM backend = 1.007x native vLLM) | **32/32** vs native vLLM |

### 7.2 Figure 10(c): `LFM2-2.6B` Derived $O(w)$ Conv Retention vs Full History

Receipts: `results/table1_fig8/LFM2-2.6B-inc-and-fig8d.json` (BF16) and `results/table1_fig8/LFM2-2.6B-fig10c-fp32.json` (FP32).

| Precision | Prefix Length $T$ | Conv State Auto $O(w)$ | Attention KV | Total Cache (Auto) | Full-History Total Cache | Reduction | Paper Fig 10(c) Reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| BF16 (CUDA) | 512 | 0.258 MiB (const) | 8.031 MiB | **8.289 MiB** | 52.031 MiB | **6.28x** | — |
| BF16 (CUDA) | 2,048 | 0.258 MiB (const) | 32.031 MiB | **32.289 MiB** | 208.031 MiB | **6.44x** | — |
| BF16 (CUDA) | 8,192 | 0.258 MiB (const) | 128.031 MiB | **128.289 MiB** | 832.031 MiB | **6.49x** | — |
| FP32 (CPU) | 512 | 0.516 MiB (const, 3 rows) | 16.062 MiB | **16.578 MiB** | 104.062 MiB | **6.28x** | 16.3 vs 104 MiB (6.4x) |
| FP32 (CPU) | 2,048 | 0.516 MiB (const, 3 rows) | 64.062 MiB | **64.578 MiB** | 416.062 MiB | **6.44x** | 64.3 vs 416 MiB (6.5x) |
| FP32 (CPU) | 8,192 | 0.516 MiB (const, 3 rows) | 256.062 MiB | **256.578 MiB** | 1,664.062 MiB | **6.49x** | 256.3 vs 1,664 MiB (6.5x) |

---

## 8. Figure 11: Cross-GPU & Cross-Engine Portability

Receipts: `results/fig11/*.json`

### 8.1 Figure 11(a–b): Cross-GPU (64 GovReport, TP=1, 8 GiB KV budget, vLLM backend vs native vLLM)

| Model | GPU | native vLLM (tok/s) | vLLM backend (tok/s) | Measured Ratio | Paper Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| `Qwen3-8B` | RTX 5090 | 163.27 | **163.55** | **1.0017x** | 1.01x |
| `Qwen3-8B` | A100 80 GB | `unmeasured` | `unmeasured` | `unmeasured` | 1.00x |
| `Qwen3-8B` | H200 | 412.48 | **412.96** | **1.0012x** (64/64 exact match) | 1.00x |
| `LFM2-2.6B` | RTX 5090 | 572.67 | **582.24** | **1.0167x** | 0.98x |
| `LFM2-2.6B` | A100 80 GB | `unmeasured` | `unmeasured` | `unmeasured` | 1.04x |
| `LFM2-2.6B` | H200 | 1,607.98 | **1,699.69** | **1.0570x** | 1.01x |

### 8.2 Figure 11(c–d): Cross-Engine (RTX 5090, BF16, each backend vs its native engine)

| Model | Engine Pair | ShareGPT (native / backend / ratio [paper]) | GovReport (native / backend / ratio [paper]) | Notes |
| --- | --- | --- | --- | --- |
| `Qwen3-8B` | vLLM backend vs native vLLM | 3376.1 / 3364.4 / **0.9965x** [0.99x] | 177.8 / 177.8 / **0.9999x** [1.01x] | — |
| `Qwen3-8B` | SGLang backend vs native SGLang | 3702.0 / 3697.5 / **0.9988x** [1.01x] | 179.8 / 179.7 / **0.9998x** [1.00x] | Isolated `sglang 0.5.23` environment |
| `Qwen3-8B` | Transformers backend vs native Transformers | 66.03 / **65.91** / **0.9982x** [0.99x] | 47.30 / **47.31** / **1.0002x** [1.01x] | With `sdpa` restored after install (default) |
| `LFM2-2.6B` | vLLM backend vs native vLLM | 14145.2 / 14337.6 / **1.0136x** [0.97x] | 582.5 / 595.4 / **1.0222x** [0.98x] | — |
| `LFM2-2.6B` | SGLang backend vs native SGLang | 11452.0 / 11460.6 / **1.0008x** [1.18x] | 563.6 / 561.8 / **0.9967x** [1.09x] | Newer native SGLang closed the gap; parity at 1.00x |
| `LFM2-2.6B` | Transformers backend vs native Transformers | 153.31 / **142.22** / **0.9277x** [0.93x] | 120.27 / **117.61** / **0.9779x** [0.97x] | Matches paper 0.93x / 0.97x closely |

---

## 9. Table 5: Cold Compilation Time (median of 3 runs, empty cache, B=1, L=16, excludes model loading)

Receipts: `results/table5/*.json`

| Model | Paper Native | Measured Native | Paper vLLM backend | Measured vLLM backend |
| --- | ---: | --- | ---: | --- |
| `Qwen3-8B` | 6.7 s | **7.65 s** (`derived`) | 7.5 s | **11.67 s** (lower 6.15 s, emit 6.01 s) |
| `Qwen3-30B-A3B` | 40.8 s‡ | **45.74 s** (`replay`, matches paper ‡) | 15.1 s | **21.36 s** (lower 5.70 s, emit 15.36 s) |
| `Qwen3.5-4B` | 12.7 s | **85.11 s** (`derived`, CPU reference op without `flash-linear-attention`) | 14.4 s | **18.98 s** |
| `Zamba2-2.7B` | 6.3 s | **6.29 s** (`derived`) | 12.9 s | **25.32 s** (lower 16.14 s, emit 9.18 s) |
| `LFM2-2.6B` | 4.6 s | **4.90 s** (`derived`) | 5.4 s | **7.77 s** (lower 4.67 s, emit 3.03 s) |
| `Gemma3n-E2B` | 13.7 s | **25.93 s** (`derived`, requires `timm`) | 10.6 s | **30.13 s** (plan/lower 16.79 s, emit 13.34 s) |
| `Ouro-2.6B` (48L x 4 = 192 sites) | 21.4 s | **23.97 s** (`derived`) | 26.2 s | **12.30 s** (192 sites) |
| `Ouro-1.4B` (24L x 4 = 96 sites, ref) | — | **12.55 s** (`derived`) | — | **9.00 s** (96 sites) |
| `NanoGPT #41` (extracted forward) | 3.0 s | **3.70 s** (`derived`) | 3.8 s | **5.95 s** (GPU host) / **33.28 s** (8-thread CPU) |
| `NanoGPT #85` (extracted forward) | 4.8 s | **4.84 s** (`derived`) | 4.5 s | **1.61 s** (GPU host) / **37.16 s** (8-thread CPU) |

---

## 10. Section 7.4: Sample Audit Against the 186-Family HF Matrix

Receipt: `results/sec74_sample_audit.json` (run `python3 paper-repro/scripts/audit_sec74_sample.py`). Re-measuring 12 representative families under `torch 2.14.0` + `transformers 5.22.2` against the `torch 2.10.0`-era `tests/hf-matrix.json` snapshot surfaced status drift on 8/12 families; per-family modes and errors are recorded in `results/sec74_sample_audit.json`.
