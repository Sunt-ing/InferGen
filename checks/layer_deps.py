#!/usr/bin/env python3
"""Mechanical forward-only layer and intra-package dependency check for infergen/.

Enforces the strict 7-layer DAG:
  Layer 0 (leaf):     ir, state, kernels
  Layer 1 (analysis): compiler
  Layer 2 (rewrites): acceleration
  Layer 3 (engine):   runtime
  Layer 4 (sharding): parallel
  Layer 5 (adapters): backends
  Layer 6 (facade):   planning, __init__

And strict intra-package DAGs / isolation:
  - infergen/compiler/:     analysis [0] -> capture [1] -> decomp [2] -> region [3] -> history [4] -> program [5]
  - infergen/acceleration/: structured_region [0] -> specs [1] -> primitives [2] -> recurrence [3] -> emission [4] -> lowering [5]
  - infergen/backends/:     vllm, sglang, transformers are strictly mutually isolated (shared code lives in _token_stream.py)
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

_TPL_IMPORT_RE = re.compile(r"\b(?:from|import)\s+(infergen(?:\.[A-Za-z_][A-Za-z0-9_]*)*)")

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "infergen"

LAYER_RANK = {
    "ir": 0,
    "state": 0,
    "kernels": 0,
    "compiler": 1,
    "acceleration": 2,
    "runtime": 3,
    "parallel": 4,
    "backends": 5,
    "planning": 6,
    "__init__": 6,
}

SUBPKG_RANKS: dict[str, dict[str, int]] = {
    "compiler": {
        "analysis": 0,
        "capture": 1,
        "decomp": 2,
        "region": 3,
        "history": 4,
        "program": 5,
    },
    "acceleration": {
        "structured_region": 0,
        "specs": 1,
        "primitives": 2,
        "recurrence": 3,
        "emission": 4,
        "lowering": 5,
    },
}

ISOLATED_SIBLINGS: dict[str, set[str]] = {
    "backends": {"vllm", "sglang", "transformers"},
}


def layer_of(rel: Path) -> str:
    if len(rel.parts) == 1:
        return rel.stem
    return rel.parts[0]


def subpkg_of(rel: Path) -> str | None:
    if len(rel.parts) < 2:
        return None
    if len(rel.parts) == 2:
        stem = rel.stem
        return None if stem == "__init__" else stem
    return rel.parts[1]


def _collect_import_targets(node: ast.AST, rel: Path) -> list[tuple[int, str]]:
    targets: list[tuple[int, str]] = []
    if isinstance(node, ast.ImportFrom):
        if node.level > 0:
            base_parts = list(rel.parts[:-1])
            up = node.level - 1
            if up > len(base_parts):
                return targets
            prefix = base_parts[: len(base_parts) - up]
            mod_parts = node.module.split(".") if node.module else []
            full_parts = prefix + mod_parts
            if full_parts:
                base = "infergen." + ".".join(full_parts)
                targets.append((node.lineno, base))
                if len(full_parts) == 1:
                    targets.extend((node.lineno, f"{base}.{alias.name}") for alias in node.names)
            else:
                targets.extend((node.lineno, f"infergen.{alias.name}") for alias in node.names)
        elif node.module == "infergen":
            targets.extend((node.lineno, f"infergen.{alias.name}") for alias in node.names)
        elif node.module and node.module.startswith("infergen."):
            targets.append((node.lineno, node.module))
            if len(node.module.split(".")) == 2:
                targets.extend((node.lineno, f"{node.module}.{alias.name}") for alias in node.names)
    elif isinstance(node, ast.Import):
        targets.extend(
            (node.lineno, alias.name)
            for alias in node.names
            if alias.name.startswith("infergen")
        )
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "import_module"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and node.args[0].value.startswith("infergen")
    ):
        targets.append((node.lineno, node.args[0].value))
    elif (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "\n" in node.value
        and ("def " in node.value or "class " in node.value)
    ):
        for m in _TPL_IMPORT_RE.finditer(node.value):
            targets.append((node.lineno, m.group(1)))
    return targets


def _check_import_target(
    rel: Path,
    src: str,
    src_rank: int,
    src_sub: str | None,
    lineno: int,
    mod_name: str,
    edges: dict[str, set[str]],
    violations: list[dict],
) -> None:
    parts = mod_name.split(".")
    if len(parts) < 2:
        return
    dst = parts[1]
    if dst not in LAYER_RANK:
        return
    if dst != src:
        edges[src].add(dst)
        dst_rank = LAYER_RANK[dst]
        if src == "kernels":
            violations.append({
                "kind": "leaf_violation", "src": src, "dst": dst,
                "file": f"infergen/{rel}", "line": lineno, "target": mod_name,
                "message": (
                    f"Leaf layer 'kernels' ({rel}:{lineno}) must not import '{mod_name}'. "
                    "Keep kernels pure (torch/triton/stdlib only)."
                ),
            })
        elif src == "ir" and dst in ("state", "kernels"):
            violations.append({
                "kind": "leaf_cycle_violation", "src": src, "dst": dst,
                "file": f"infergen/{rel}", "line": lineno, "target": mod_name,
                "message": f"Leaf layer 'ir' ({rel}:{lineno}) must not import '{mod_name}'.",
            })
        elif src_rank < dst_rank:
            violations.append({
                "kind": "reverse_dependency", "src": src, "dst": dst,
                "file": f"infergen/{rel}", "line": lineno, "target": mod_name,
                "message": (
                    f"Reverse layer import: '{src}' (rank {src_rank}) -> '{dst}' (rank {dst_rank}) "
                    f"at infergen/{rel}:{lineno} ({mod_name}). "
                    f"Move shared pure logic down to layer <= {src_rank} or invert control."
                ),
            })
        return
    if src_sub is None or len(parts) < 3:
        return
    dst_sub = parts[2]
    if dst_sub == src_sub:
        return
    if src in SUBPKG_RANKS:
        ranks = SUBPKG_RANKS[src]
        if src_sub in ranks and dst_sub in ranks and ranks[src_sub] < ranks[dst_sub]:
            violations.append({
                "kind": "reverse_subpkg_dependency",
                "src": f"{src}.{src_sub}", "dst": f"{src}.{dst_sub}",
                "file": f"infergen/{rel}", "line": lineno, "target": mod_name,
                "message": (
                    f"Reverse intra-package import in '{src}': "
                    f"'{src_sub}' (stage {ranks[src_sub]}) -> '{dst_sub}' (stage {ranks[dst_sub]}) "
                    f"at infergen/{rel}:{lineno} ({mod_name})."
                ),
            })
    if src in ISOLATED_SIBLINGS:
        iso = ISOLATED_SIBLINGS[src]
        if (src_sub in iso and dst_sub in iso) or (src_sub not in iso and dst_sub in iso):
            violations.append({
                "kind": "isolated_sibling_violation",
                "src": f"{src}.{src_sub}", "dst": f"{src}.{dst_sub}",
                "file": f"infergen/{rel}", "line": lineno, "target": mod_name,
                "message": (
                    f"Cross-backend sibling import: '{src}.{src_sub}' -> '{src}.{dst_sub}' "
                    f"at infergen/{rel}:{lineno} ({mod_name}). "
                    "Extract shared helpers into a private neutral module."
                ),
            })


def check_layer_deps() -> tuple[list[dict], dict[str, list[str]]]:
    violations: list[dict] = []
    edges: dict[str, set[str]] = defaultdict(set)
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PKG_ROOT)
        src = layer_of(rel)
        if src not in LAYER_RANK:
            violations.append({
                "kind": "unknown_layer", "file": f"infergen/{rel}", "line": 1,
                "message": (
                    f"Top-level module '{src}' is not registered in checks/layer_deps.py LAYER_RANK. "
                    "Assign it an explicit layer rank before adding it."
                ),
            })
            continue
        src_rank = LAYER_RANK[src]
        src_sub = subpkg_of(rel)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            for lineno, mod_name in _collect_import_targets(node, rel):
                _check_import_target(rel, src, src_rank, src_sub, lineno, mod_name, edges, violations)
    return violations, {k: sorted(v) for k, v in sorted(edges.items())}


def main() -> int:
    as_json = "--json" in sys.argv[1:]
    violations, edges = check_layer_deps()
    payload = {
        "ok": len(violations) == 0,
        "violation_count": len(violations),
        "edges": edges,
        "violations": violations,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        if violations:
            print(f"[FAIL] layer_deps: {len(violations)} layer violation(s):", file=sys.stderr)
            for v in violations:
                print(f"  - {v['message']}", file=sys.stderr)
        else:
            print(f"[OK] layer_deps: 0 violations (7-layer + intra-package DAGs); DAG edges = {edges}")
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
