#!/usr/bin/env python3
"""Mechanical Clean Code guardrail for infergen/, checks/, and tests/.

Enforces:
  - 0 bare `except:` handlers across all scanned Python files.
  - 0 semicolon-packed multi-statement lines across all scanned Python files.
  - True control-flow nesting depth <= MAX_NESTING (5) for non-Triton functions in infergen/.
  - Branch complexity <= MAX_BRANCHES (44) for non-Triton functions in infergen/.
"""
from __future__ import annotations

import ast
import io
import sys
import tokenize
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INFERGEN_ROOT = REPO_ROOT / "infergen"
SCAN_ROOTS = (
    REPO_ROOT / "infergen",
    REPO_ROOT / "checks",
    REPO_ROOT / "tests",
)
SKIP_DIR_NAMES = frozenset({"__pycache__", "emitted", "mutation_entries"})
MAX_NESTING = 5
MAX_BRANCHES = 44


def _is_triton_kernel(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        text = ast.unparse(dec)
        if "jit" in text or "autotune" in text:
            return True
    return False


def _true_nesting_depth(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    best = 0

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal best
        if isinstance(node, ast.If):
            nxt = depth + 1
            if nxt > best:
                best = nxt
            for child in node.body:
                if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    walk(child, nxt)
            if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                walk(node.orelse[0], depth)
            else:
                for child in node.orelse:
                    if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        walk(child, nxt)
            return
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)):
            depth += 1
            if depth > best:
                best = depth
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk(child, depth)

    for stmt in fn.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            walk(stmt, 0)
    return best


def _branch_count(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    count = 0

    def walk(node: ast.AST) -> None:
        nonlocal count
        if isinstance(
            node,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.Try,
                ast.With,
                ast.AsyncWith,
                ast.IfExp,
                ast.BoolOp,
                ast.comprehension,
            ),
        ):
            count += 1
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk(child)

    for stmt in fn.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            walk(stmt)
    return count


def _iter_python_files() -> list[Path]:
    found: list[Path] = []
    for root in SCAN_ROOTS:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if any(part in SKIP_DIR_NAMES for part in path.parts):
                continue
            found.append(path)
    return found


def _scan_file(path: Path, check_complexity: bool) -> tuple[int, list[str]]:
    rel = str(path.relative_to(REPO_ROOT))
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=rel)
    violations: list[str] = []
    func_count = 0

    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.OP and tok.string == ";":
            violations.append(f"{rel}:{tok.start[0]}: semicolon-packed multi-statement line")

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            violations.append(f"{rel}:{node.lineno}: bare `except:` handler")
        elif check_complexity and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_triton_kernel(node):
                continue
            func_count += 1
            depth = _true_nesting_depth(node)
            if depth > MAX_NESTING:
                violations.append(
                    f"{rel}:{node.lineno} ({node.name}): nesting depth {depth} > {MAX_NESTING}"
                )
            branches = _branch_count(node)
            if branches > MAX_BRANCHES:
                violations.append(
                    f"{rel}:{node.lineno} ({node.name}): branch count {branches} > {MAX_BRANCHES}"
                )
    return func_count, violations


def main() -> int:
    files = _iter_python_files()
    all_violations: list[str] = []
    checked_funcs = 0
    for path in files:
        in_pkg = INFERGEN_ROOT in path.parents
        n_funcs, v = _scan_file(path, check_complexity=in_pkg)
        checked_funcs += n_funcs
        all_violations.extend(v)

    if all_violations:
        print(f"[FAIL] clean_code: {len(all_violations)} violation(s):", file=sys.stderr)
        for item in all_violations[:60]:
            print(f"  - {item}", file=sys.stderr)
        if len(all_violations) > 60:
            print(f"  ... and {len(all_violations) - 60} more", file=sys.stderr)
        return 1

    print(
        f"[OK] clean_code: {len(files)} files, {checked_funcs} infergen functions checked, "
        f"0 violations (max_nesting={MAX_NESTING}, max_branches={MAX_BRANCHES}, semicolons=0, bare_except=0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
