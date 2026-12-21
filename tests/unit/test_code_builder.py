#!/usr/bin/env python3
"""CPU unit tests for shared CodeBuilder and SSA liveness dead-var pruning."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import torch
from infergen.compiler.program.code_builder import CodeBuilder, prune_dead_vars


def test_prune_single_and_multi_lhs() -> None:
    lines = [
        '    v0 = x + 1',
        '    v1, v2 = v0.chunk(2, dim=-1)',
        '    v3 = v1 + v2',
        '    v4 = v3 * 2',
    ]
    pruned = prune_dead_vars(lines, ['v4'])
    assert '    del v0' in pruned
    assert any(l.startswith('    del ') and 'v1' in l and 'v2' in l for l in pruned)
    assert '    del v3' in pruned
    assert not any('v4' in l and l.startswith('    del ') for l in pruned)


def test_prune_respects_if_else_blocks() -> None:
    lines = [
        '    v0 = x + 1',
        '    if flag:',
        '        v1 = v0 * 2',
        '    else:',
        '        v1 = v0 * 3',
        '    v2 = v1 + 1',
    ]
    pruned = prune_dead_vars(lines, ['v2'])
    # del v0 must come AFTER the entire if/else block, never between if and else!
    else_idx = pruned.index('    else:')
    del_v0_idx = next(i for i, l in enumerate(pruned) if l.startswith('    del ') and 'v0' in l)
    assert del_v0_idx > else_idx, f'del v0 placed inside if/else: {pruned}'


def test_code_builder_compile_and_execute() -> None:
    cb = CodeBuilder(region=None, program=None, dim_expr=4)
    scale_c = cb.add_const(3.0)
    v0 = cb.emit(f'x * {scale_c}')
    v1 = cb.emit(f'{v0} + 1.0')
    fn = cb.compile_fn('_test_fn', ['x'], v1, filename='<test_code_builder>')
    out = fn(torch.tensor([1.0, 2.0]))
    assert torch.allclose(out, torch.tensor([4.0, 7.0]))
    assert hasattr(fn, '_fused_counts')


def main() -> int:
    from checks.run_checks import run_unit_tests
    return run_unit_tests(globals())


if __name__ == '__main__':
    raise SystemExit(main())
