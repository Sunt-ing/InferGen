#!/usr/bin/env python3
"""Mechanical file-size guardrail with ratchet caps for infergen/.

Policy:
  - Any new Python file under infergen/ must be <= MAX_LINES (800 lines).
  - Pre-existing oversized files listed in checks/file_size_caps.json are
    allowed up to their recorded line cap (strict ratchet: they may shrink,
    never grow). Run with --update-caps only after shrinking/splitting.
"""
from __future__ import annotations

import json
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
CAPS_PATH = Path(__file__).resolve().parent / "file_size_caps.json"
MAX_LINES = 800


def scan_files() -> dict[str, int]:
    counts: dict[str, int] = {}
    for root in PY_ROOTS:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            rel = str(path.relative_to(REPO_ROOT))
            counts[rel] = len(path.read_text(encoding="utf-8").splitlines())
    if RUST_SRC_ROOT.is_dir():
        for path in sorted(RUST_SRC_ROOT.rglob("*.rs")):
            rel = str(path.relative_to(REPO_ROOT))
            counts[rel] = len(path.read_text(encoding="utf-8").splitlines())
    return counts


def update_caps() -> int:
    counts = scan_files()
    oversized = {k: v for k, v in sorted(counts.items()) if v > MAX_LINES}
    CAPS_PATH.write_text(
        json.dumps({"max_lines": MAX_LINES, "ratchet_caps": oversized}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] updated {CAPS_PATH.relative_to(REPO_ROOT)}: {len(oversized)} grandfathered files > {MAX_LINES} lines")
    return 0


def main() -> int:
    if "--update-caps" in sys.argv[1:]:
        return update_caps()
    if not CAPS_PATH.is_file():
        print(f"[FAIL] missing {CAPS_PATH}; run with --update-caps first", file=sys.stderr)
        return 1
    cfg = json.loads(CAPS_PATH.read_text(encoding="utf-8"))
    limit = min(int(cfg.get("max_lines", MAX_LINES)), MAX_LINES)
    caps: dict[str, int] = cfg.get("ratchet_caps", {})
    counts = scan_files()

    violations = []
    shrinkable = []
    for rel, lines in counts.items():
        cap = min(caps.get(rel, limit), limit)
        if lines > cap:
            violations.append(
                f"{rel}: {lines} lines exceeds cap {cap} "
                f"(split into focused <={limit}-line submodules instead of growing monoliths)"
            )
        elif rel in caps and lines <= limit:
            shrinkable.append(f"{rel} ({lines} <= {limit})")

    if violations:
        print(f"[FAIL] file_size: {len(violations)} violation(s):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    extra = f"; {len(shrinkable)} file(s) now <= {limit} (can tighten caps)" if shrinkable else ""
    print(
        f"[OK] file_size: {len(counts)} files checked, 0 violations "
        f"(limit={limit}, grandfathered={len(caps)}{extra})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
