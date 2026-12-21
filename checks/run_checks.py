#!/usr/bin/env python3
"""Unified structural & architectural guardrail runner.

Runs:
  1. checks/layer_deps.py      (strict forward-only DAG, 0 reverse imports)
  2. checks/file_size.py       (<=800-line cap across infergen/, rust/, checks/, tests/)
  3. checks/func_size.py       (<=150-line cap across infergen/, rust/, checks/, tests/)
  4. checks/clean_code.py      (nesting<=5, branches<=44, 0 semicolons, 0 bare except)
  5. checks/undefined_names.py (0 undefined global references across infergen/)
  6. checks/typed_boundaries.py (typed cross-layer boundary contracts)
  7. tests/no_arch_dispatch.py (family literals and dispatch heuristics)
  8. tests/package.py          (infergen/__init__.py __all__ & import hygiene)
  9. rust/infergen_rt         (zero-dep rustc --test when rustc is available)
 10. tests/unit/test_*.py      (CPU unit tests)
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CHECKS = [
    ("layer_deps", [sys.executable, str(REPO_ROOT / "checks" / "layer_deps.py")]),
    ("file_size", [sys.executable, str(REPO_ROOT / "checks" / "file_size.py")]),
    ("func_size", [sys.executable, str(REPO_ROOT / "checks" / "func_size.py")]),
    ("clean_code", [sys.executable, str(REPO_ROOT / "checks" / "clean_code.py")]),
    ("undefined_names", [sys.executable, str(REPO_ROOT / "checks" / "undefined_names.py")]),
    ("typed_boundaries", [sys.executable, str(REPO_ROOT / "checks" / "typed_boundaries.py")]),
    ("no_arch_dispatch", [sys.executable, str(REPO_ROOT / "tests" / "no_arch_dispatch.py")]),
    ("package", [sys.executable, str(REPO_ROOT / "tests" / "package.py")]),
]


def _find_rustc() -> tuple[str, dict[str, str]] | None:
    env = os.environ.copy()
    if (found := shutil.which("rustc")) is not None:
        return found, env
    candidates: list[tuple[Path, Path | None]] = []
    if (rh := env.get("RUSTUP_HOME")):
        for c in sorted((Path(rh) / "toolchains").glob("*/bin/rustc"), key=lambda p: ("nightly" in p.parts[-3], p.parts[-3])):
            candidates.append((c, Path(rh)))
    home = Path.home()
    candidates.append((home / ".cargo" / "bin" / "rustc", home / ".rustup"))
    for c in sorted((home / ".rustup" / "toolchains").glob("*/bin/rustc"), key=lambda p: ("nightly" in p.parts[-3], p.parts[-3])):
        candidates.append((c, home / ".rustup"))
    for cand, rustup_dir in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            env["PATH"] = f"{cand.parent}:{env.get('PATH', '')}"
            if rustup_dir is not None and rustup_dir.is_dir():
                env["RUSTUP_HOME"] = str(rustup_dir)
            return str(cand), env
    return None


def _run_rust_tests(*, allow_skip: bool = False) -> tuple[bool, bool]:
    lib_rs = REPO_ROOT / "rust" / "infergen_rt" / "src" / "lib.rs"
    if not lib_rs.is_file():
        print(f"[FAIL] Missing Rust test source: {lib_rs}", file=sys.stderr)
        return False, False
    found = _find_rustc()
    if found is None:
        if allow_skip:
            print("[SKIP] rustc not found on PATH (--allow-skip-rust)", file=sys.stderr)
            return True, True
        print("[FAIL] rustc not found on PATH; pass --allow-skip-rust for a partial CPU-only run", file=sys.stderr)
        return False, False
    rustc, env = found
    with tempfile.TemporaryDirectory(prefix="infergen_rt_test_") as td:
        bin_path = str(Path(td) / "infergen_rt_tests")
        build = subprocess.run(
            [rustc, "--edition", "2021", "--test", str(lib_rs), "-o", bin_path],
            cwd=str(REPO_ROOT), env=env,
        )
        if build.returncode != 0:
            return False, False
        run = subprocess.run([bin_path, "-q"], cwd=str(REPO_ROOT), env=env, text=True, stdout=subprocess.PIPE)
        print(run.stdout)
        return (run.returncode == 0 and "test result: ok." in run.stdout and "ok. 0 passed" not in run.stdout), False


def run_unit_tests(namespace) -> int:
    if not __debug__:
        raise SystemExit("Unit checks require Python assertions")
    label = Path(namespace["__file__"]).stem
    tests = [fn for name, fn in namespace.items() if name.startswith("test_") and inspect.isfunction(fn)
             and fn.__module__ == namespace["__name__"]]
    source = ast.parse(Path(namespace["__file__"]).read_text())
    declarations = [n for n in source.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name.startswith("test_")]
    if not tests or sorted(fn.__name__ for fn in tests) != sorted(n.name for n in declarations):
        raise RuntimeError(f"Missing or shadowed unit checks in {label}")
    filename = str(Path(namespace["__file__"]).resolve())
    check_lines = set()
    compound_lines = {n.lineno for n in ast.walk(source)
                      if isinstance(n, (ast.If, ast.For, ast.While, ast.IfExp, ast.Try))}
    for node in ast.walk(source):
        if isinstance(node, ast.Assert) and any(isinstance(n, (ast.Name, ast.Call))
                                                for n in ast.walk(node.test)):
            check_lines.add(node.lineno)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.startswith("assert"):
            check_lines.add(node.lineno)
        elif isinstance(node, ast.Try) and any(isinstance(n, ast.Raise) for n in ast.walk(node)):
            check_lines.update(h.lineno for h in node.handlers if h.type is not None)

    check_lines.difference_update(compound_lines)

    def execute(fn):
        checked = False
        previous = sys.gettrace()

        def trace(frame, event, arg):
            nonlocal checked
            if frame.f_code.co_filename != filename:
                return None
            if event == "line" and frame.f_lineno in check_lines:
                checked = True
                sys.settrace(previous)
                return None
            return trace

        try:
            sys.settrace(trace)
            if inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn) or fn() is not None:
                raise RuntimeError(f"{label}.{fn.__name__} must execute synchronously and return None")
        finally:
            sys.settrace(previous)
        if not checked:
            raise RuntimeError(f"No assertion executed in {label}.{fn.__name__}")

    fallback = namespace.get("RUST_FALLBACK")
    if fallback is not None:
        from infergen.runtime.batch.packed_control import load_rust_runtime, rust_runtime_error
        tests.remove(fallback)
        if load_rust_runtime() is None:
            if (importlib.util.find_spec("infergen.runtime._native_rt") is not None
                    or importlib.util.find_spec("_native_rt") is not None):
                raise RuntimeError(f"Installed Rust extension failed to load: {rust_runtime_error()}")
            if os.environ.get("INFERGEN_ALLOW_SKIP_RUST") != "1":
                raise RuntimeError(
                    f"Rust extension infergen.runtime._native_rt is missing ({rust_runtime_error()}); "
                    "build it or pass --allow-skip-rust for a partial run"
                )
            execute(fallback)
            print(f"[SKIP] unit/{label}: {len(tests)} Rust checks unmeasured (--allow-skip-rust), Python fallback passed")
            return 2
    if not tests:
        raise RuntimeError(f"No unit checks found in {label}")
    for fn in tests:
        execute(fn)
    print(f"[OK] unit/{label}: {len(tests)}/{len(tests)} passed")
    return 0


def _unit_checks() -> list[tuple[str, list[str]]]:
    paths = sorted((REPO_ROOT / "tests" / "unit").glob("test_*.py"))
    if not paths:
        raise RuntimeError("No unit suites found")
    return [(p.stem, [sys.executable, __file__, "--unit", str(p)]) for p in paths]


def _run_unit(path: Path) -> int:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    try:
        spec.loader.exec_module(module)
        return run_unit_tests(vars(module))
    except SystemExit as error:
        raise RuntimeError(f"Unit suite exited before completion: {path}") from error


def main() -> int:
    if not __debug__:
        raise SystemExit("Checks require Python assertions")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    argv = sys.argv[1:]
    if len(argv) == 2 and argv[0] == "--unit":
        return _run_unit(Path(argv[1]))
    allow_skip_rust = "--allow-skip-rust" in argv
    env = os.environ.copy()
    if allow_skip_rust:
        env["INFERGEN_ALLOW_SKIP_RUST"] = "1"
    failed, partial = [], False
    for name, cmd in CHECKS:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
        if proc.returncode != 0:
            failed.append(name)
    rust_ok, rust_skipped = _run_rust_tests(allow_skip=allow_skip_rust)
    if not rust_ok:
        failed.append("rust_unit_tests")
    partial = partial or rust_skipped
    for name, cmd in _unit_checks():
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
        if proc.returncode == 2 and allow_skip_rust:
            partial = True
        elif proc.returncode != 0:
            failed.append(name)
    if failed:
        print(f"\n[FAIL] structural checks failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    if partial:
        print("\n[PARTIAL] structural checks passed with Rust checks skipped (--allow-skip-rust)")
        return 0
    print("\n[OK] all structural checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
