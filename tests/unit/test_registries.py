#!/usr/bin/env python3
"""CPU unit tests for declarative Open-Closed registries."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from infergen.acceleration.lowering.driver_dispatch import OP_LOWERING_REGISTRY, OpLoweringRegistry
from infergen.acceleration.primitives import REGISTRY as PRIMITIVE_REGISTRY
from infergen.backends.vllm.builders import BUILDER_REGISTRY, KERNEL_BUILDERS, BuilderRegistry
from infergen.compiler.analysis.stream_rules import STREAM_RULE_REGISTRY, StreamRuleRegistry


def test_builder_registry() -> None:
    kinds = set(BUILDER_REGISTRY.kinds())
    assert {'attention', 'mlp', 'moe', 'norm', 'recurrence', 'gated_delta', 'dense_mla'} <= kinds
    assert KERNEL_BUILDERS['attention'] is BUILDER_REGISTRY.get('attention')
    reg = BuilderRegistry()

    @reg.register('alpha', 'beta')
    def _build(_owner, item, _cfg, _kp, _p):
        return item['kind'], {'w': ('w', None)}

    assert reg.build(None, {'kind': 'alpha'}, None, '', '') == ('alpha', {'w': ('w', None)})
    assert reg.build(None, {'kind': 'beta'}, None, '', '') == ('beta', {'w': ('w', None)})
    try:
        reg.register('alpha')(lambda *a: None)
        raise AssertionError('expected duplicate builder error')
    except ValueError:
        pass
    try:
        reg.build(None, {'kind': 'missing'}, None, '', '')
        raise AssertionError('expected unsupported kind error')
    except ValueError:
        pass


def test_op_lowering_registry() -> None:
    names = OP_LOWERING_REGISTRY.names()
    assert len(names) >= 20
    assert names[-1] == 'norm'
    assert OP_LOWERING_REGISTRY.get('dense_mla') is not None
    reg = OpLoweringRegistry()
    seen = []

    @reg.register('first', lambda _c, i: i == 'a')
    def _first(_c, i):
        seen.append(('first', i))

    @reg.register('fallback', lambda _c, _i: True)
    def _fb(_c, i):
        seen.append(('fallback', i))

    reg.dispatch(None, 'a')
    reg.dispatch(None, 'b')
    assert seen == [('first', 'a'), ('fallback', 'b')]
    try:
        reg.register('first', lambda _c, _i: True)(lambda _c, _i: None)
        raise AssertionError('expected duplicate op lowering rule error')
    except ValueError:
        pass


def test_stream_rule_registry() -> None:
    names = STREAM_RULE_REGISTRY.names()
    assert {'pointwise', 'matrix', 'reshape', 'join', 'single_source'} <= set(names)
    assert names[-1] == 'single_source'
    assert STREAM_RULE_REGISTRY.get('pointwise') is not None
    reg = StreamRuleRegistry()

    @reg.register('two_tuple', lambda c: c['tag'] == 'two')
    def _two(_c):
        return 'law-two', (0, 1, 1)

    @reg.register('three_tuple', lambda c: c['tag'] == 'three')
    def _three(_c):
        return 'law-three', (1, 1, 1), ['override']

    assert reg.dispatch({'tag': 'two', 'live': ['orig']}) == ('law-two', (0, 1, 1), ['orig'])
    assert reg.dispatch({'tag': 'three', 'live': ['orig']}) == ('law-three', (1, 1, 1), ['override'])
    assert reg.dispatch({'tag': 'none', 'live': ['orig']}) == (None, None, ['orig'])
    try:
        reg.register('two_tuple', lambda _c: True)(lambda _c: None)
        raise AssertionError('expected duplicate stream rule error')
    except ValueError:
        pass


def test_primitive_registry_consistent() -> None:
    names = set(PRIMITIVE_REGISTRY.registered_names())
    assert {'gated_delta', 'key_decay', 'lightning_attention'} <= names


def main() -> int:
    from checks.run_checks import run_unit_tests
    return run_unit_tests(globals())


if __name__ == '__main__':
    raise SystemExit(main())
