"""Coordinate-origin and non-negative coordinate proofs for history subgraphs."""
import operator

import torch
from torch.fx import Node

from infergen.compiler.analysis.index_domains import (
    LIKE_FACTORIES,
    factory_fill,
    pure_pointwise,
    template_error_obligation,
)
from infergen.compiler.capture.normalize import affine_index
from infergen.compiler.region import FACTORY, PERMUTE, POINTWISE

_COPY_ALIAS = ('aten.alias.default', 'aten.contiguous.default', 'aten.clone.default')
_DTYPE_CAST = ('aten._to_copy.default', 'aten.to.dtype', 'aten.to.dtype_layout')
EXCLUSION_TRANSCRIPTION = {'aten.detach.default', *_COPY_ALIAS, *_DTYPE_CAST}
COORDINATE_TRANSCRIPTION = EXCLUSION_TRANSCRIPTION | {'aten.type_as.default'}
DTYPE_SOURCE_ATTRIBUTE = {'aten.type_as.default'}
_DATA_INDEX_PASSTHROUGH = frozenset({
    'aten.view.default', 'aten.reshape.default', 'aten.unsqueeze.default',
    'aten.squeeze.default', 'aten.expand.default', 'aten.transpose.int',
    'aten.permute.default', 'aten.alias.default', 'aten.contiguous.default',
    'aten.select.int', 'aten.slice.Tensor', 'aten._to_copy.default',
    'aten.to.dtype', 'aten.repeat.default',
})


def transcription_operand(op, args):
    return args[0] if op in DTYPE_SOURCE_ATTRIBUTE or not any(isinstance(a, Node) for a in args[1:]) else None


_COORD_RECURSIVE_OPS = frozenset(
    COORDINATE_TRANSCRIPTION
    | PERMUTE
    | POINTWISE
    | {
        'aten.unsqueeze.default', 'aten.expand.default', 'aten.broadcast_to.default',
        'aten.cumsum.default', 'aten.diff.default', 'aten.cat.default', 'aten.stack.default',
        'aten.repeat.default', 'aten.slice.Tensor', 'aten.index.Tensor',
        'aten.gather.default', 'aten.tril.default', 'aten.triu.default',
    }
)


def _coordinate_operand(operand, time, memo):
    if type(operand) in (int, float, bool):
        return True
    if not isinstance(operand, Node):
        return False
    if operand in memo:
        return memo[operand]
    stack = [(operand, False)]
    in_stack = set()
    while stack:
        cur, expanded = stack.pop()
        if cur in memo:
            continue
        if expanded:
            in_stack.discard(cur)
            memo[cur] = False
            memo[cur] = _coordinate_node(cur, time, memo)
            continue
        if cur in in_stack:
            continue
        val = cur.meta.get('val')
        if (cur.op != 'call_function' or not isinstance(val, torch.Tensor)
                or val.is_complex() or affine_index(cur, time) is not None):
            memo[cur] = False
            memo[cur] = _coordinate_node(cur, time, memo)
            continue
        op = str(cur.target)
        if op not in _COORD_RECURSIVE_OPS and not pure_pointwise(cur):
            memo[cur] = False
            memo[cur] = _coordinate_node(cur, time, memo)
            continue
        in_stack.add(cur)
        stack.append((cur, True))
        for inp in reversed(cur.all_input_nodes):
            if inp not in memo and inp not in in_stack:
                stack.append((inp, False))
    return memo[operand]


def _coordinate_node(node, time, memo):
    try:
        return _coordinate_rule(node, time, memo)
    except (IndexError, KeyError, TypeError, AttributeError):
        return False


def _coordinate_join_or_repeat(node, op, args, value, time, memo):
    if op in ('aten.cat.default', 'aten.stack.default'):
        axis = args[1] if len(args) > 1 else node.kwargs.get('dim', 0)
        operands = args[0]
        if type(axis) is not int or not operands:
            return False
        axis %= value.ndim
        if op == 'aten.cat.default' and any(type(o.meta['val'].shape[axis]) is not int for o in operands[:-1]):
            return False
        return all(_coordinate_operand(o, time, memo) for o in operands)
    src = args[0]
    reps = args[1] if len(args) > 1 else node.kwargs.get('repeats')
    if not isinstance(src, Node) or not isinstance(reps, (list, tuple)) or any(type(f) is not int or f < 1 for f in reps) or len(reps) < src.meta['val'].ndim:
        return False
    off = len(reps) - src.meta['val'].ndim
    has_tiled_time = any(
        isinstance(sz, torch.SymInt) and isinstance(time, torch.SymInt) and sz.node.expr == time.node.expr and reps[ax + off] != 1
        for ax, sz in enumerate(src.meta['val'].shape)
    )
    return not has_tiled_time and _coordinate_operand(src, time, memo)


def _coordinate_index_or_slice(node, op, args, time, memo):
    if op == 'aten.slice.Tensor':
        start = args[2] if len(args) > 2 else None
        step = args[4] if len(args) > 4 else None
        return (len(args) >= 3 and type(args[1]) is int and type(start) is int and start >= 0
                and (step is None or (type(step) is int and step >= 1)) and _coordinate_operand(args[0], time, memo))
    if op in ('aten.index.Tensor', 'aten.gather.default'):
        indices = (args[2],) if op == 'aten.gather.default' else tuple(i for i in args[1] if i is not None)
        if op == 'aten.gather.default' and type(args[1]) is not int:
            return False
        return _coordinate_operand(args[0], time, memo) and all(_nonnegative_coordinates(i, time, memo) for i in indices)
    diag = args[1] if len(args) > 1 else node.kwargs.get('diagonal', 0)
    return type(diag) is int and _coordinate_operand(args[0], time, memo)


def _coordinate_rule(node, time, memo):
    value = node.meta.get('val')
    if not isinstance(value, torch.Tensor) or value.is_complex() or node.op != 'call_function':
        return False
    if affine_index(node, time) is not None:
        return True
    op = str(node.target)
    args = node.args
    if op in COORDINATE_TRANSCRIPTION:
        operand = transcription_operand(op, args)
        return operand is not None and _coordinate_operand(operand, time, memo)
    if op in PERMUTE:
        return _coordinate_operand(args[0], time, memo) and not any(isinstance(a, Node) for a in args[1:])
    if op == 'aten.unsqueeze.default':
        return len(args) > 1 and type(args[1]) is int and _coordinate_operand(args[0], time, memo)
    if op in ('aten.expand.default', 'aten.broadcast_to.default'):
        return _coordinate_operand(args[0], time, memo)
    if op == 'aten.cumsum.default':
        return type(args[1]) is int and _coordinate_operand(args[0], time, memo)
    if op == 'aten.diff.default':
        return all(_coordinate_operand(a, time, memo) for a in node.all_input_nodes)
    if op in ('aten.cat.default', 'aten.stack.default', 'aten.repeat.default'):
        return _coordinate_join_or_repeat(node, op, args, value, time, memo)
    if op in ('aten.slice.Tensor', 'aten.index.Tensor', 'aten.gather.default', 'aten.tril.default', 'aten.triu.default'):
        return _coordinate_index_or_slice(node, op, args, time, memo)
    if op in POINTWISE or pure_pointwise(node):
        return all(_coordinate_operand(a, time, memo) for a in node.all_input_nodes)
    if op in FACTORY:
        return not isinstance(factory_fill(node), Node) and (op not in LIKE_FACTORIES or template_error_obligation(args[0]) is None)
    return False


def _nonnegative_coordinates(node, time, memo):
    if not _coordinate_operand(node, time, memo) or not isinstance(node, Node):
        return False
    if (index := affine_index(node, time)) is not None:
        return index.offset >= 0 and all(c >= 0 for c in index.coefficients)
    op = str(node.target)
    if op in FACTORY:
        return type(fill := factory_fill(node)) is int and fill >= 0
    if op in ('aten.expand.default', 'aten.broadcast_to.default'):
        return _nonnegative_coordinates(node.args[0], time, memo)
    if op in ('aten.clamp.default', 'aten.clamp_min.default'):
        lower = node.args[1] if len(node.args) > 1 else node.kwargs.get('min')
        return type(lower) is int and lower >= 0 and _coordinate_operand(node.args[0], time, memo)
    if op == 'aten.repeat.default':
        reps = node.args[1] if len(node.args) > 1 else node.kwargs.get('repeats')
        return isinstance(reps, (list, tuple)) and bool(reps) and all(type(f) is int and f >= 1 for f in reps) and _nonnegative_coordinates(node.args[0], time, memo)
    return False


def _data_index_origin(node, time, memo, depth=0):
    if depth > 4 or not isinstance(node, Node):
        return ()
    name = str(node.target)
    if node.target is operator.getitem or name in _DATA_INDEX_PASSTHROUGH:
        for arg in node.args:
            if (found := _data_index_origin(arg, time, memo, depth + 1)):
                return found
        return ()
    if node in memo:
        return ()
    memo[node] = True
    return () if _coordinate_operand(node, time, {}) else (name,)


def coordinate_value(node, time):
    return _coordinate_operand(node, time, {})
