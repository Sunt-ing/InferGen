#!/usr/bin/env python3
"""Mechanical typed-boundary guardrail for cross-layer APIs and TypedDict contracts."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_CONTRACTS = (
    "StateContract",
    "CombinedStateContract",
    "ChangeSet",
    "KVPoolPlan",
    "BucketRunnerSpec",
    "LoweredKernelSpec",
    "RetentionEntry",
    "CompileContext",
)

TYPED_ENTRYPOINTS: list[tuple[str, str]] = [
    ("infergen/ir.py", "state_rule"),
    ("infergen/ir.py", "recoverability_from_truncations"),
    ("infergen/ir.py", "validate_state_contract"),
    ("infergen/ir.py", "combine_state_contracts"),
    ("infergen/ir.py", "lowered_state_contract"),
    ("infergen/ir.py", "describe_state"),
    ("infergen/state.py", "copy_tensor_state"),
    ("infergen/state.py", "gather"),
    ("infergen/state.py", "bank_view"),
    ("infergen/state.py", "bank_shape"),
    ("infergen/kernels/device.py", "device_props"),
    ("infergen/kernels/device.py", "device_sm_count"),
    ("infergen/kernels/device.py", "device_smem_optin"),
    ("infergen/kernels/device.py", "num_stages_for_smem"),
    ("infergen/acceleration/lowering/driver.py", "lower"),
    ("infergen/runtime/batch/paged_pool.py", "plan_kv_pools"),
    ("infergen/runtime/batch/engine.py", "NativeBatchEngine.warmup"),
    ("infergen/runtime/batch/engine.py", "NativeBatchEngine.generate"),
    ("infergen/backends/vllm/emission.py", "emit"),
    ("infergen/backends/vllm/plugin.py", "emit"),
    ("infergen/backends/vllm/builders.py", "emit_engine_region"),
    ("infergen/backends/sglang/emit_graph.py", "emit_from_lowered"),
    ("infergen/backends/sglang/emit_graph.py", "emit_graph"),
    ("infergen/backends/sglang/emit_graph.py", "emit"),
    ("infergen/backends/sglang/emit_token.py", "emit_token_stream"),
    ("infergen/backends/_token_stream.py", "adapt_token_stream"),
    ("infergen/backends/transformers/install.py", "install"),
    ("infergen/planning/math_plan.py", "synthesize_math_plan"),
    ("infergen/planning/math_plan.py", "synthesize_forward"),
    ("infergen/planning/sparse.py", "synthesize_native"),
]


def _find_func(tree: ast.Module, qualname: str) -> ast.FunctionDef | None:
    parts = qualname.split(".")
    scope = tree.body
    for idx, part in enumerate(parts):
        found = None
        for node in scope:
            if idx < len(parts) - 1 and isinstance(node, ast.ClassDef) and node.name == part:
                found = node
                scope = node.body
                break
            if idx == len(parts) - 1 and isinstance(node, ast.FunctionDef) and node.name == part:
                return node
        if found is None:
            return None
    return None


def main() -> int:
    violations: list[str] = []

    ir_tree = ast.parse((REPO_ROOT / "infergen" / "ir.py").read_text(encoding="utf-8"))
    ir_classes = {n.name: n for n in ir_tree.body if isinstance(n, ast.ClassDef)}
    for name in REQUIRED_CONTRACTS:
        if name not in ir_classes:
            violations.append(f"infergen/ir.py: missing required boundary contract class '{name}'")
            continue
        cls = ir_classes[name]
        if name == "CompileContext":
            schema = any(isinstance(d, ast.Call) and ast.unparse(d.func) == "dataclass" for d in cls.decorator_list)
        else:
            schema = any(ast.unparse(base) == "TypedDict" for base in cls.bases)
        if not schema or not any(isinstance(field, ast.AnnAssign) for field in cls.body):
            violations.append(f"infergen/ir.py: missing typed schema for {name}")

    trees: dict[str, ast.Module] = {}
    for rel, qualname in TYPED_ENTRYPOINTS:
        if rel not in trees:
            trees[rel] = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        fn = _find_func(trees[rel], qualname)
        if fn is None:
            violations.append(f"{rel}: entry point '{qualname}' not found")
            continue
        if fn.returns is None:
            violations.append(f"{rel}::{qualname}: missing return type annotation")
        args = fn.args
        is_method = "." in qualname
        is_classmethod = any(isinstance(d, ast.Name) and d.id == "classmethod" for d in fn.decorator_list)
        skip_first = {"cls"} if is_classmethod else ({"self"} if is_method else set())
        all_params = [a for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a]
        params = [a for i, a in enumerate(all_params) if not (i == 0 and a.arg in skip_first)]
        untyped = [a.arg for a in params if a.annotation is None]
        if untyped:
            violations.append(f"{rel}::{qualname}: untyped parameter(s): {', '.join(untyped)}")
        if fn.returns is not None:
            ret_str = ast.unparse(fn.returns)
            direct_returns = []
            def _collect_rets(stmts):
                for st in stmts:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if isinstance(st, ast.Return) and st.value is not None:
                        direct_returns.append(st.value)
                    for child in ast.iter_child_nodes(st):
                        if isinstance(child, ast.stmt):
                            _collect_rets([child])
            _collect_rets(fn.body)
            if direct_returns and all(isinstance(r, ast.Tuple) for r in direct_returns) and "tuple" not in ret_str.lower() and "Any" not in ret_str:
                violations.append(f"{rel}::{qualname}: returns tuple literal(s) but annotated as '{ret_str}'")

    for rel, function, contract in (
        ("infergen/ir.py", "validate_state_contract", "StateContract"),
        ("infergen/ir.py", "combine_state_contracts", "CombinedStateContract"),
        ("infergen/ir.py", "lowered_state_contract", "LoweredKernelSpec"),
        ("infergen/runtime/batch/paged_pool.py", "plan_kv_pools", "KVPoolPlan"),
        ("infergen/runtime/batch/engine.py", "NativeBatchEngine._get_bucket_runner", "BucketRunnerSpec"),
        ("infergen/compiler/program/program_core.py", "Program.change_set", "ChangeSet"),
        ("infergen/compiler/program/program_deposit.py", "ProgramDepositManager.growing_frontiers", "RetentionEntry"),
        ("infergen/planning/math_plan.py", "_compile_stream", "CompileContext"),
    ):
        if rel not in trees:
            trees[rel] = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        fn = _find_func(trees[rel], function)
        if fn is None:
            violations.append(f"{rel}::{function}: contract target function not found")
            continue
        all_args = [a for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg) if a]
        types = [fn.returns, *(a.annotation for a in all_args)]
        if not any(isinstance(n, ast.Name) and n.id == contract for t in types if t for n in ast.walk(t)):
            violations.append(f"{rel}::{function}: missing {contract} boundary")

    if violations:
        print(f"[FAIL] typed_boundaries: {len(violations)} violation(s):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print(
        f"[OK] typed_boundaries: {len(REQUIRED_CONTRACTS)} boundary contracts + "
        f"{len(TYPED_ENTRYPOINTS)} public entry points verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
