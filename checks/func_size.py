#!/usr/bin/env python3
"""Mechanical single-function size guardrail with ratchet caps for infergen/.

Policy:
  - Any new function or method under infergen/ must be <= MAX_FUNC_LINES (150 lines).
  - Pre-existing oversized functions listed in checks/func_size_caps.json are
    allowed up to their recorded line cap (strict ratchet: they may shrink,
    never grow). Run with --update-caps only after decomposing functions.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOTS = (
    REPO_ROOT / "infergen",
    REPO_ROOT / "checks",
    REPO_ROOT / "tests",
)
SKIP_DIRS = frozenset({"__pycache__", "emitted", "mutation_entries"})
RUST_SRC_ROOT = REPO_ROOT / "rust" / "infergen_rt" / "src"
CAPS_PATH = Path(__file__).resolve().parent / "func_size_caps.json"
MAX_FUNC_LINES = 150
_RUST_FN_RE = re.compile(
    r'^\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+(?:"[^"]*"\s+)?)?fn\s+([A-Za-z_][A-Za-z0-9_]*)'
)


def _strip_rust_comments_and_strings(
    line: str, in_block_comment: bool, in_str: bool = False, raw_hashes: int | None = None
) -> tuple[str, bool, bool, int | None]:
    out: list[str] = []
    i, n = 0, len(line)
    while i < n:
        if in_block_comment:
            if line[i:i + 2] == "*/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue
        if raw_hashes is not None:
            if line[i] == '"' and line[i + 1:i + 1 + raw_hashes] == "#" * raw_hashes:
                i += 1 + raw_hashes
                raw_hashes = None
            else:
                i += 1
            continue
        ch = line[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if line[i:i + 2] == "//":
            break
        if line[i:i + 2] == "/*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("r", "b") and (ch == "r" or (i + 1 < n and line[i + 1] == "r")):
            j = i + (2 if ch == "b" else 1)
            k = j
            while k < n and line[k] == "#":
                k += 1
            if k < n and line[k] == '"' and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_")):
                raw_hashes = k - j
                i = k + 1
                continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "'" and i + 2 < n:
            if line[i + 1] == "\\" and i + 3 < n and line[i + 3] == "'":
                i += 4
                continue
            if line[i + 1] != "'" and line[i + 2] == "'":
                i += 3
                continue
        out.append(ch)
        i += 1
    return "".join(out), in_block_comment, in_str, raw_hashes


def _collect_rust_functions(text: str, rel: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    clean: list[str] = []
    in_bc, in_str, raw_h = False, False, None
    for ln in text.splitlines():
        stripped, in_bc, in_str, raw_h = _strip_rust_comments_and_strings(ln, in_bc, in_str, raw_h)
        clean.append(stripped)
    i = 0
    while i < len(clean):
        m = _RUST_FN_RE.match(clean[i])
        if not m:
            i += 1
            continue
        fname = m.group(1)
        depth, paren_depth, seen_open, j = 0, 0, False, i
        while j < len(clean):
            ended_decl = False
            for ch in clean[j]:
                if ch in "([":
                    paren_depth += 1
                elif ch in ")]" and paren_depth > 0:
                    paren_depth -= 1
                elif ch == "{":
                    depth += 1
                    seen_open = True
                elif ch == "}":
                    depth -= 1
                elif ch == ";" and not seen_open and paren_depth == 0:
                    ended_decl = True
                    break
            if ended_decl or (seen_open and depth <= 0):
                break
            j += 1
        span = j - i + 1
        key = f"{rel}::{fname}"
        if span > counts.get(key, 0):
            counts[key] = span
        i = j + 1
    return counts


def _collect_functions(tree: ast.AST, rel: str) -> dict[str, int]:
    counts: dict[str, int] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                span = (child.end_lineno or child.lineno) - child.lineno + 1
                key = f"{rel}::{prefix}{child.name}"
                # Keep max if overloaded/conditional def with same qualified name
                if span > counts.get(key, 0):
                    counts[key] = span
                visit(child, f"{prefix}{child.name}.")
            else:
                visit(child, prefix)

    visit(tree, "")
    return counts


def scan_functions() -> dict[str, int]:
    all_counts: dict[str, int] = {}
    for root in PY_ROOTS:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            rel = str(path.relative_to(REPO_ROOT))
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            all_counts.update(_collect_functions(tree, rel))
    if RUST_SRC_ROOT.is_dir():
        for path in sorted(RUST_SRC_ROOT.rglob("*.rs")):
            rel = str(path.relative_to(REPO_ROOT))
            all_counts.update(_collect_rust_functions(path.read_text(encoding="utf-8"), rel))
    return all_counts


def update_caps() -> int:
    counts = scan_functions()
    oversized = {k: v for k, v in sorted(counts.items()) if v > MAX_FUNC_LINES}
    CAPS_PATH.write_text(
        json.dumps({"max_func_lines": MAX_FUNC_LINES, "ratchet_caps": oversized}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[OK] updated {CAPS_PATH.relative_to(REPO_ROOT)}: "
        f"{len(oversized)} grandfathered functions > {MAX_FUNC_LINES} lines"
    )
    return 0


def main() -> int:
    if "--update-caps" in sys.argv[1:]:
        return update_caps()
    if not CAPS_PATH.is_file():
        print(f"[FAIL] missing {CAPS_PATH}; run with --update-caps first", file=sys.stderr)
        return 1
    cfg = json.loads(CAPS_PATH.read_text(encoding="utf-8"))
    limit = min(int(cfg.get("max_func_lines", MAX_FUNC_LINES)), MAX_FUNC_LINES)
    caps: dict[str, int] = cfg.get("ratchet_caps", {})
    counts = scan_functions()

    violations = []
    shrinkable = []
    for key, lines in counts.items():
        cap = min(int(caps.get(key, limit)), limit)
        if lines > cap:
            violations.append(
                f"{key}: {lines} lines exceeds cap {cap} "
                f"(decompose into focused <={limit}-line helpers/passes)"
            )
        elif key in caps and lines <= limit:
            shrinkable.append(f"{key} ({lines} <= {limit})")

    if violations:
        print(f"[FAIL] func_size: {len(violations)} violation(s):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    extra = f"; {len(shrinkable)} function(s) now <= {limit} (can tighten caps)" if shrinkable else ""
    print(
        f"[OK] func_size: {len(counts)} functions checked, 0 violations "
        f"(limit={limit}, grandfathered={len(caps)}{extra})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
