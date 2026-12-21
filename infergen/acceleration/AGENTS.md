# infergen/acceleration/ (Layer 2 — Certified Mathematical Primitive Rewrites)

## Layer Contract
- **Rank**: `2`.
- **Allowed `infergen` imports**: `ir`, `state`, `kernels` (rank 0), `compiler` (rank 1), and forward-only sibling stages in `acceleration/`.
- **Intra-package DAG** (enforced by `checks/layer_deps.py`): `structured_region [0] -> specs [1] -> primitives [2] -> recurrence [3] -> emission [4] -> lowering [5]`.
- **Forbidden imports**: `runtime/`, `parallel/`, `backends/`, `planning/`.
- **Constitution**: Every rewrite must be primitive-grained, matched strictly by IR/parameter structure (never class/model names, 0 hits in `tests/no_arch_dispatch.py`), and fail-closed on semantic certification mismatch.
- **File & function size**: Every file `<= 800` lines (`checks/file_size.py`); every non-Triton function `<= 150` lines (`checks/func_size.py`).

## Module Map
- `primitives/`:
  - `registry.py`: Declarative `PrimitiveSpec` and `REGISTRY` (`match_module`, `certify_module`).
  - `gated_delta_core.py`, `key_decay.py`, `lightning_attention.py`: Vertical-slice structural matchers, fail-closed certifiers, and step modules.
  - `engine_delta.py`, `engine_decay.py`, `engine_plan.py`: Generic engine layer builders, cache protocols, boundary planner, and `LocalMoE`.
- `specs/`: Reference math specifications for attention, MoE, MLA, and recurrent mixers (`core_specs.py`, `attention_specs.py`, `moe_mla_specs.py`, `mixer_specs.py`).
- `lowering/`: History SDPA pass, RoPE/coordinate analysis, invocation collection, op lowering, modular outlining, declarative `OpLoweringRegistry` (`driver_dispatch.py`), and `lower()` driver (`driver.py`).
- `recurrence/`: Short-conv and ring/window SDPA Triton kernels, scan/delay/conv/summary lowering, and `engine_scan`.
- `structured_region.py`, `emission.py`: Structural certification cache keys and emission agreement verification.

## Verification
```bash
python3 checks/run_checks.py
python3 tests/unit/test_primitives_registry.py
python3 tests/no_arch_dispatch.py
```
