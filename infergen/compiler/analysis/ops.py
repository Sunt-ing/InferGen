"""Stage-0 leaf operator classification tables, AST/tree helpers, and shared errors."""
from __future__ import annotations

import operator

import torch
from torch.fx import Node

from infergen.compiler.analysis.index_domains import (
    CONSTANT_FACTORIES,
    GELU,
    LOG_SOFTMAX_OPERATORS,
    SOFTMAX_OPERATORS,
    schema_args,
)

OP = torch.ops.aten


class Unsupported(ValueError):
    """Raised when an operator or subgraph cannot be incrementally lowered."""


def _req(cond, msg, exc=Unsupported):
    if not cond:
        raise exc(msg)


POINTWISE = set(
    'aten.add.Tensor aten.add.Scalar aten.sub.Tensor aten.sub.Scalar aten.mul.Tensor aten.mul.Scalar aten.div.Tensor aten.div.Scalar '
    'aten.div.Tensor_mode aten.multiply.Tensor aten.divide.Tensor aten.subtract.Tensor aten.true_divide.Tensor aten.neg.default '
    'aten.tanh.default aten.sigmoid.default aten.relu.default aten.sin.default aten.cos.default aten.exp.default aten.erf.default '
    'aten.sqrt.default aten.rsqrt.default aten.log.default aten.abs.default aten.square.default aten.pow.Tensor_Scalar aten.ge.Tensor '
    'aten.ge.Scalar aten.gt.Tensor aten.gt.Scalar aten.le.Tensor aten.le.Scalar aten.lt.Tensor aten.lt.Scalar aten.eq.Tensor aten.eq.Scalar '
    'aten.ne.Tensor aten.ne.Scalar aten.logical_and.default aten.logical_or.default aten.logical_not.default aten.bitwise_and.Tensor '
    'aten.__and__.Tensor aten.where.self aten.where.ScalarOther aten.where.ScalarSelf aten.where.Scalar aten.maximum.default '
    'aten.minimum.default aten.max.other aten.min.other aten.clamp.default aten.clamp_min.default aten.clone.default aten.alias.default '
    'aten.detach.default aten._to_copy.default aten.to.dtype aten.masked_fill.Scalar aten.rsub.Scalar'.split()
) | {GELU}
MATRIX = {'aten.matmul.default', 'aten.mm.default', 'aten.bmm.default'}
REDUCE = set('aten.sum.dim_IntList aten.mean.dim aten.sum.default aten.mean.default aten.linalg_vector_norm.default'.split())
SOFTMAX, AXIS_SOFTMAX = SOFTMAX_OPERATORS, SOFTMAX_OPERATORS | LOG_SOFTMAX_OPERATORS
PAD = {'aten.pad.default', 'aten.constant_pad_nd.default'}
PERMUTE = set('aten.movedim.int aten.movedim.intlist aten.permute.default aten.transpose.int aten.t.default aten.numpy_T.default'.split())
FUSED_MATRIX = frozenset(('aten.addmm.default', 'aten.baddbmm.default'))
FACTORY = CONSTANT_FACTORIES
OTHER = set(
    'aten.linear.default aten.slice.Tensor aten.unsqueeze.default aten.cat.default aten.stack.default '
    'aten.expand.default aten.embedding.default aten.outer.default aten.select.int aten.type_as.default aten.scalar_tensor.default'.split()
)
RANGE = {'aten.arange.default', 'aten.arange.start', 'aten.arange.start_step'}
PARTITION = {'aten.split.Tensor', 'aten.split_with_sizes.default', 'aten.unbind.int', 'aten.chunk.default'}
PROJECTION = {'aten.topk.default', 'aten.sort.default', 'aten.sort.stable', 'aten.max.dim', 'aten.min.dim'}
COUNTED_PROJECTION, REDUCED_PROJECTION = {'aten.topk.default'}, {'aten.max.dim', 'aten.min.dim'}
SCALARS = {
    operator.add, operator.sub, operator.mul, operator.floordiv, operator.mod, operator.neg,
    operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge,
}
SYMBOLIC_SCALARS = frozenset((torch.sym_max, torch.sym_min, torch.sym_ite, torch.sym_not))
LAYOUT_SCALARS = {'aten.sym_stride.int', 'aten.sym_storage_offset.default', 'aten.sym_numel.default'}


def is_tensor_node(value) -> bool:
    return isinstance(value, Node) and isinstance(value.meta.get('val'), torch.Tensor)


def static_integer(value) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, torch.SymInt) and not value.node.expr.free_symbols:
        return int(value)
    return None


def range_arguments(node: Node) -> tuple:
    opts = schema_args(node)
    return opts.get('start', 0), opts.get('end'), opts.get('step', 1)


def partition_arguments(group: Node, exc_cls: type[Exception] = Unsupported) -> tuple:
    if (name := str(group.target)) not in PARTITION:
        raise exc_cls('Tuple selection has no region rule')
    opts = schema_args(group)
    return name, opts['self'], opts, static_integer(opts.get('dim', 0))


def projection_arguments(group: Node, exc_cls: type[Exception] = Unsupported) -> tuple:
    if (name := str(group.target)) not in PROJECTION:
        raise exc_cls('Tuple projection has no region rule')
    return name, schema_args(group)


def projection_selection(node: Node) -> tuple[Node, int] | None:
    if node.target is not operator.getitem or len(node.args) != 2 or node.kwargs:
        return None
    group, index = node.args
    if not isinstance(group, Node) or type(index) is not int or str(group.target) not in PROJECTION:
        return None
    parts = group.meta.get('val')
    if (not isinstance(parts, (tuple, list)) or not parts
            or any(not isinstance(p, torch.Tensor) for p in parts)
            or not -len(parts) <= index < len(parts)):
        return None
    return group, index % len(parts)


def map_tree(value, fn):
    t = type(value)
    if t is Node:
        return fn(value)
    if t is tuple:
        return tuple(fn(v) if type(v) is Node else map_tree(v, fn) for v in value)
    if t is list:
        return [fn(v) if type(v) is Node else map_tree(v, fn) for v in value]
    if t is dict:
        return {k: (fn(v) if type(v) is Node else map_tree(v, fn)) for k, v in value.items()}
    if isinstance(value, Node):
        return fn(value)
    if isinstance(value, (tuple, list)):
        return t(map_tree(v, fn) for v in value)
    if isinstance(value, dict):
        return {k: map_tree(v, fn) for k, v in value.items()}
    return value


def _norm_dim(axis: int, rank: int, exc_cls: type[Exception] = ValueError) -> int:
    if not (isinstance(axis, int) and -rank <= axis < rank):
        raise exc_cls('Axis index must be a static in-range integer')
    return axis % rank


def permutation(node: Node, exc_cls: type[Exception] = ValueError) -> tuple[int, ...]:
    """Compute the canonical output-to-input axis permutation of a permute/transpose/movedim FX node."""
    rank, name, args = len(node.meta['val'].shape), str(node.target), node.args
    if name.startswith('aten.movedim.'):
        src = [_norm_dim(a, rank, exc_cls) for a in ((args[1],) if isinstance(args[1], int) else args[1])]
        dst = [_norm_dim(a, rank, exc_cls) for a in ((args[2],) if isinstance(args[2], int) else args[2])]
        if not (len(src) == len(dst) == len(set(src)) == len(set(dst))):
            raise exc_cls('movedim requires unique source and destination axes')
        order = [i for i in range(rank) if i not in src]
        for dest, origin in sorted(zip(dst, src)):
            order.insert(dest, origin)
        return tuple(order)
    if name == 'aten.permute.default':
        return tuple(_norm_dim(a, rank, exc_cls) for a in args[1])
    if name == 'aten.numpy_T.default':
        return tuple(reversed(range(rank)))
    perm = list(range(rank))
    a, b = (0, 1) if name == 'aten.t.default' else (_norm_dim(args[1], rank, exc_cls), _norm_dim(args[2], rank, exc_cls))
    perm[a], perm[b] = perm[b], perm[a]
    return tuple(perm)


class StreamRuleRegistry:
    """Ordered Open-Closed registry for local stream-law inference rules."""

    def __init__(self) -> None:
        self._rules, self._by_name = [], {}

    def register(self, name: str, predicate):
        if name in self._by_name:
            raise ValueError(f'duplicate stream rule: {name}')

        def decorator(fn):
            entry = (name, predicate, fn)
            self._rules.append(entry)
            self._by_name[name] = entry
            return fn

        return decorator

    def names(self) -> tuple[str, ...]:
        return tuple(n for n, _, _ in self._rules)

    def get(self, name: str):
        entry = self._by_name.get(name)
        return entry[2] if entry is not None else None

    def dispatch(self, ctx: dict):
        for _name, pred, fn in self._rules:
            if pred(ctx):
                res = fn(ctx)
                if res is None:
                    return None, None, ctx['live']
                return res if len(res) == 3 else (res[0], res[1], ctx['live'])
        return None, None, ctx['live']
