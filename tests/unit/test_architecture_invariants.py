#!/usr/bin/env python3
"""CPU unit tests enforcing architectural invariants."""
from __future__ import annotations

import ast
from dataclasses import is_dataclass
from typing import is_typeddict
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / 'infergen'
sys.path.insert(0, str(REPO_ROOT))

from checks.layer_deps import check_layer_deps


_ALLOWED_EXTERNAL_BASES = frozenset({'MambaBase', 'AttentionLayerBase', 'GenerationMixin'})


def test_zero_mixin_classes() -> None:
    mixins = []
    multi = []
    for path in sorted(PKG_ROOT.rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if 'Mixin' in node.name:
                mixins.append(f'{path.relative_to(REPO_ROOT)}:{node.lineno}:{node.name}')
            if len(node.bases) > 1:
                extras = [
                    (b.attr if isinstance(b, ast.Attribute) else b.id if isinstance(b, ast.Name) else ast.unparse(b))
                    for b in node.bases[1:]
                ]
                if any(base not in _ALLOWED_EXTERNAL_BASES for base in extras):
                    multi.append(f'{path.relative_to(REPO_ROOT)}:{node.lineno}:{node.name}({extras})')
    assert not mixins, f'found forbidden Mixin classes: {mixins}'
    assert not multi, f'found internal multiple inheritance / mixin composition: {multi}'


def test_dag_and_backend_isolation() -> None:
    violations, _edges = check_layer_deps()
    assert not violations, f'layer/DAG violations: {violations}'


def test_single_device_props_cache() -> None:
    queries = []
    for path in sorted(PKG_ROOT.rglob('*.py')):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and node.attr == 'get_device_properties'
                    or isinstance(node, ast.ImportFrom) and node.module == 'torch.cuda'
                    and any(alias.name == 'get_device_properties' for alias in node.names)):
                queries.append(path.relative_to(PKG_ROOT).as_posix())
    assert queries == ['kernels/device.py'], queries


def test_explicit_all_on_all_subpackages() -> None:
    packages = sorted(PKG_ROOT.rglob('__init__.py'))
    assert len(packages) > 1
    for path in packages:
        if path.parent == PKG_ROOT:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        declarations = [node.value for node in tree.body
                        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__all__' for t in node.targets)
                        or isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == '__all__']
        assert len(declarations) == 1, path
        exports = ast.literal_eval(declarations[0])
        assert isinstance(exports, (list, tuple)) and len(set(exports)) == len(exports), path
        bindings = {alias.asname or alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names}
        bindings.update(node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)))
        if '__getattr__' in bindings:
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_EXPORTS' for t in node.targets):
                    lazy = ast.literal_eval(node.value)
                    if isinstance(lazy, dict):
                        bindings.update(lazy.keys())
        assert set(exports) <= bindings, (path, set(exports) - bindings)


def test_ir_typed_boundary_contracts() -> None:
    import infergen.ir as ir
    expected = (
        'StateContract', 'CombinedStateContract', 'ChangeSet', 'KVPoolPlan',
        'BucketRunnerSpec', 'LoweredKernelSpec', 'RetentionEntry', 'CompileContext',
    )
    missing = [name for name in expected
               if not (is_dataclass if name == 'CompileContext' else is_typeddict)(getattr(ir, name, None))]
    assert not missing, f'missing Layer 0 ir boundary contracts: {missing}'


def test_only_triton_kernels_exceed_func_cap() -> None:
    from checks.func_size import MAX_FUNC_LINES, scan_functions

    counts = scan_functions()
    assert counts, 'no functions scanned'
    non_triton = []
    for key, lines in counts.items():
        if lines <= MAX_FUNC_LINES:
            continue
        rel_file, qual = key.split('::', 1)
        if rel_file.endswith('.rs'):
            non_triton.append(key)
            continue
        tree = ast.parse((REPO_ROOT / rel_file).read_text(encoding='utf-8'))
        oversized = [node for node in ast.walk(tree)
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and node.name == qual.split('.')[-1] and node.end_lineno - node.lineno + 1 > MAX_FUNC_LINES]
        if not oversized or not all(any(ast.unparse(d.func if isinstance(d, ast.Call) else d) == 'triton.jit'
                                        for d in node.decorator_list) for node in oversized):
            non_triton.append(key)
    assert not non_triton, f'non-Triton functions exceed 150-line cap: {non_triton}'


def main() -> int:
    from checks.run_checks import run_unit_tests
    return run_unit_tests(globals())


if __name__ == '__main__':
    raise SystemExit(main())
