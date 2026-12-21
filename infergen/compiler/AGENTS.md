# infergen/compiler/ (Layer 1 — Capture, Algebraic Analysis & Stream Synthesis)

## Layer Contract
- **Rank**: `1`.
- **Allowed `infergen` imports**: `ir`, `state`, `kernels` (rank 0), and forward-only sibling stages in `compiler/`.
- **Intra-package DAG** (enforced by `checks/layer_deps.py`): `analysis [0] -> capture [1] -> decomp [2] -> region [3] -> history [4] -> program [5]`.
- **Forbidden imports**: `acceleration/`, `runtime/`, `parallel/`, `backends/`, `planning/`.
- **File size**: Every file `<= 800` lines (`checks/file_size.py`); every new function `<= 150` lines (`checks/func_size.py`).

## Module Map
- `analysis/` (Stage 0 leaf): Shared op classification tables, `StreamRuleRegistry` & `Unsupported` (`ops.py`), logical index domains (`index_domains.py`), declarative stream operator rules (`stream_rules.py`), cache retention planning (`cache_plan.py`), sparse demand (`sparse_demand.py`), and algebraic support (`support.py`).
- `capture/` (Stage 1): Capture contract & purity (`contract.py`), forward normalization & affine causal-mask proofs (`normalize.py`), pure-FX local functionalization (`functionalize.py`), scan-loop capture (`loops.py`), separable causal-sum algebra (`algebra_core.py`), and guard/feature helpers (`feature_bridge.py`).
- `decomp/` (Stage 2): FX decomposition rewrites (`rewrites.py`) and graph normalization (`normalize.py`).
- `region/` (Stage 3): Forward capture (`capture.py`), `RegionEvaluator` composition (`program_eval.py`), and `RegionProgram` / `_FeatureAnalysis` (`program.py`).
- `history/` (Stage 4): Attention/summary/history region classification (`state_regions.py`), uniformity/future-exclusion proofs (`analysis.py`), frontier folding (`frontier.py`), synthesis (`synthesize.py`), composed history kernel codegen (`DerivedKVMatcher`, `SDPAEmitter`, `WindowKernelBuilder`), and `HistoryProgram` (`program.py`).
- `program/` (Stage 5): Step rules (`context.py`), lazy/static banks (`banks.py`), peephole/linear fusions (`fusions.py`, `peephole_extra.py`), shared `CodeBuilder` (`code_builder.py`) + fast/CUDA/step/prefill codegen, composed `Program` delegates (`ProgramStateManager`, `ProgramDepositManager`, `ProgramCudaDecoder`, `ProgramAppendExecutor`), prelude checks (`prelude.py`), and `synthesize_stream` (`synthesize.py`).

## Verification
```bash
python3 checks/run_checks.py
python3 tests/regression.py --only block_stepping.py
python3 tests/regression.py --only sliding_window.py
```
