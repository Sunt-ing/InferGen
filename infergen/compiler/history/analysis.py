"""Uniformity, future-exclusion, mask-comparison, and coordinate proofs."""
import math
import operator
import weakref
import torch
from torch.fx import Node

from infergen.compiler.capture.algebra_core import Unsupported
from infergen.compiler.analysis.index_domains import (
    LIKE_FACTORIES,
    factory_fill,
    pure_pointwise,
    template_error_obligation,
)
from infergen.compiler.capture.normalize import affine_index, comparison_proof
from infergen.compiler.history.coordinates import (
    COORDINATE_TRANSCRIPTION,
    DTYPE_SOURCE_ATTRIBUTE,
    EXCLUSION_TRANSCRIPTION,
    _COPY_ALIAS,
    _DATA_INDEX_PASSTHROUGH,
    _DTYPE_CAST,
    _coordinate_node,
    _coordinate_operand,
    _coordinate_rule,
    _data_index_origin,
    _nonnegative_coordinates,
    coordinate_value,
    transcription_operand,
)
from infergen.compiler.region import FACTORY, MATRIX, PERMUTE, POINTWISE, RANGE, SOFTMAX, range_arguments


_CAST_ALIAS = (*_DTYPE_CAST, 'aten.alias.default', 'aten.contiguous.default')
_LIFTS = ('aten.detach.default', *_COPY_ALIAS, 'aten._to_copy.default', 'aten.to.dtype',
          'aten.lift_fresh_copy.default')
_SHAPES = ('aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default',
           'aten.expand.default', 'aten.permute.default', 'aten.transpose.int',
           'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.dims',
           'aten.t.default', 'aten.slice.Tensor', 'aten.select.int')
_NOT_OPS = ('aten.logical_not.default', 'aten.bitwise_not.default')
_AND_2 = ('aten.bitwise_and.Tensor', 'aten.logical_and.default')
_OR_2 = ('aten.bitwise_or.Tensor', 'aten.logical_or.default')
_AND = (*_AND_2, 'aten.__and__.Tensor')
_OR = (*_OR_2, 'aten.__or__.Tensor')
_NEGATE_CMP = {'lt': 'ge', 'le': 'gt', 'gt': 'le', 'ge': 'lt'}
_FLIP_CMP = {'lt': 'gt', 'le': 'ge', 'gt': 'lt', 'ge': 'le'}
_ORDER_CMP_OPS = frozenset(
    f'aten.{op}.{k}' for op in ('lt', 'le', 'gt', 'ge') for k in ('Tensor', 'Scalar'))
_ALL_CMP_OPS = _ORDER_CMP_OPS | frozenset(
    f'aten.{op}.{k}' for op in ('eq', 'ne') for k in ('Tensor', 'Scalar'))
_UNARY_OPS = {
    'aten.logical_not.default': lambda v: not bool(v),
    'aten.bitwise_not.default': lambda v: ~int(v),
    'aten.neg.default': operator.neg,
}
_CMP_FNS = {'eq': operator.eq, 'ne': operator.ne, 'ge': operator.ge,
            'gt': operator.gt, 'le': operator.le, 'lt': operator.lt}
_COMPARE_OPS = {f'aten.{k}.Scalar': fn for k, fn in _CMP_FNS.items()}
_BOOL_AND = lambda a, b: bool(a) and bool(b)
_BOOL_OR = lambda a, b: bool(a) or bool(b)
_BINARY_OPS = {
    **{f'aten.{k}.Tensor': fn for k, fn in _CMP_FNS.items()},
    **{op: _BOOL_AND for op in _AND},
    **{op: _BOOL_OR for op in _OR},
    'aten.add.Tensor': operator.add, 'aten.add.Scalar': operator.add,
    'aten.sub.Tensor': operator.sub, 'aten.sub.Scalar': operator.sub,
    'aten.mul.Tensor': operator.mul, 'aten.mul.Scalar': operator.mul,
    'aten.div.Tensor': operator.truediv, 'aten.div.Scalar': operator.truediv,
    'aten.maximum.default': max, 'aten.minimum.default': min,
}
EXCLUSION_RESHAPE = {'aten.view.default', 'aten._unsafe_view.default', 'aten.reshape.default'}
_LAYOUT_UNWRAP = frozenset({
    *EXCLUSION_RESHAPE, *_COPY_ALIAS, 'aten.expand.default', 'aten.permute.default',
    'aten.transpose.int', 'aten.t.default', 'aten.unsqueeze.default', 'aten.squeeze.dim',
    'aten.squeeze.default', 'aten._to_copy.default', 'aten.to.dtype',
})
_TRANSLATION_PASSTHROUGH = (
    POINTWISE | MATRIX | SOFTMAX | PERMUTE | set(_AND_2) | set(_OR_2) | set(_NOT_OPS)
    | set(_COPY_ALIAS) | {'aten.where.self', 'aten.where.ScalarOther', 'aten.where.ScalarSelf',
                          'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.default'}
)
_EVAL_ALLOWED = (
    'aten.arange', 'aten.sub', 'aten.add', 'aten.mul', 'aten.div', 'aten.le', 'aten.lt',
    'aten.ge', 'aten.gt', 'aten.eq', 'aten.ne', 'aten.view', 'aten.reshape', 'aten.unsqueeze',
    'aten.squeeze', 'aten.permute', 'aten.transpose', 'aten.bitwise_and', 'aten.bitwise_or',
    'aten.logical_and', 'aten.logical_or', 'aten.logical_not', 'aten._to_copy', 'aten.to.',
    'aten.remainder', 'aten.fmod', 'aten.full', 'aten.zeros', 'aten.ones',
    'aten.scalar_tensor', 'aten.slice.Tensor',
)
_EVAL_BENIGN = (
    'aten.sym_size', 'aten.sym_numel', 'aten.sym_stride', '<built-in function add>',
    '<built-in function sub>', '<built-in function mul>', '<built-in function floordiv>', 'operator.',
)
_BLOCK_EXCLUSION_BAR = -746.0
DISCRETE_BOUND = 0.0
_UNSET = object()

def _need(cond, message):
    if not cond:
        raise Unsupported(message)

def _tval(node):
    return val if isinstance(node, Node) and isinstance(val := node.meta.get('val'), torch.Tensor) else None

def _preserves_last2(node, operand):
    val, op_val = _tval(node), _tval(operand)
    return val is not None and op_val is not None and val.ndim >= 2 and op_val.ndim >= 2 and tuple(val.shape[-2:]) == tuple(op_val.shape[-2:])

def _all_square_slices(tensor):
    if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
        return None
    rows = tensor.shape[-1]
    if rows <= 0 or tensor.shape[-2] != rows:
        return None
    return tensor.reshape(-1, rows, rows)

def _is_const_factory(node):
    if not isinstance(node, Node):
        return False
    name = str(node.target)
    return name in ('aten.zeros.default', 'aten.ones.default') or (
        name == 'aten.full.default' and len(node.args) >= 2 and isinstance(node.args[1], (int, float, bool)))

def _scalar_fill(value):
    if isinstance(value, Node):
        return factory_fill(value) if str(value.target) in FACTORY else None
    return value

def _is_zero_val(value):
    fill = _scalar_fill(value)
    return type(fill) in (int, float) and fill == 0

def _is_nonzero_val(value):
    fill = _scalar_fill(value)
    return type(fill) in (int, float) and fill != 0

def _axis_linear_step(node, axis):
    if not isinstance(node, Node):
        return None
    val = _tval(node)
    if val is None or val.dtype == torch.bool or val.is_floating_point() or val.is_complex():
        return None
    name, args = str(node.target), node.args
    if name in RANGE and val.ndim == 1 and axis == 0:
        _, _, step = range_arguments(node)
        return step if type(step) is int else None
    if name in _LIFTS:
        return _axis_linear_step(args[0], axis)
    if name == 'aten.unsqueeze.default' and type(args[1]) is int:
        ax = args[1] % val.ndim
        return None if ax == axis else _axis_linear_step(args[0], axis - int(axis > ax))
    if name == 'aten.expand.default' and isinstance(args[0], Node):
        src_val = _tval(args[0])
        if src_val is None:
            return None
        off = val.ndim - src_val.ndim
        return _axis_linear_step(args[0], axis - off) if axis >= off and src_val.shape[axis - off] == val.shape[axis] else None
    if name in ('aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default') and isinstance(args[0], Node):
        src_val = _tval(args[0])
        if src_val is None:
            return None
        src_nz = [(i, s) for i, s in enumerate(src_val.shape) if not (type(s) is int and s == 1)]
        dst_nz = [(i, s) for i, s in enumerate(val.shape) if not (type(s) is int and s == 1)]
        if len(src_nz) == len(dst_nz) and all(str(a) == str(b) for (_, a), (_, b) in zip(src_nz, dst_nz)):
            for (si, _), (di, _) in zip(src_nz, dst_nz):
                if di == axis:
                    return _axis_linear_step(args[0], si)
        return None
    if name == 'aten.select.int' and len(args) >= 3 and isinstance(args[0], Node) and type(args[1]) is int:
        src_val = _tval(args[0])
        if src_val is None:
            return None
        ax = args[1] % src_val.ndim
        return _axis_linear_step(args[0], axis + int(axis >= ax))
    if name in ('aten.add.Tensor', 'aten.add.Scalar', 'aten.sub.Tensor', 'aten.sub.Scalar'):
        if type(args[1]) is int or (_uniform(args[1], _UNIFORM_MEMO) is not None):
            return _axis_linear_step(args[0], axis)
        if name.startswith('aten.add.') and (type(args[0]) is int or (_uniform(args[0], _UNIFORM_MEMO) is not None)):
            return _axis_linear_step(args[1], axis)
    return None


def _uniform_diff(node, memo):
    args = node.args
    n = args[1] if len(args) > 1 else node.kwargs.get('n', 1)
    dim = args[2] if len(args) > 2 else node.kwargs.get('dim', -1)
    prepend = args[3] if len(args) > 3 else node.kwargs.get('prepend')
    append = args[4] if len(args) > 4 else node.kwargs.get('append')
    src = args[0]
    src_val = _tval(src)
    if n != 1 or append is not None or type(dim) is not int or src_val is None or src_val.ndim == 0:
        return None
    axis = dim % src_val.ndim
    step = _axis_linear_step(src, axis)
    if step is None:
        return None
    if prepend is None:
        return step
    if not isinstance(prepend, Node):
        return None
    pname = str(prepend.target)
    if pname in ('aten.sub.Tensor', 'aten.sub.Scalar', 'aten.add.Tensor', 'aten.add.Scalar') and len(prepend.args) >= 2:
        delta = prepend.args[1] if type(prepend.args[1]) is int else _uniform(prepend.args[1], memo)
        expected = step if pname.startswith('aten.sub.') else -step
        first = prepend.args[0]
        if (delta == expected and isinstance(first, Node) and str(first.target) == 'aten.slice.Tensor'
                and len(first.args) >= 4 and first.args[0] is src
                and type(first.args[1]) is int and first.args[1] % src_val.ndim == axis
                and first.args[2] == 0 and first.args[3] == 1 and (len(first.args) < 5 or first.args[4] == 1)):
            return step
    return None


def _uniform(node, memo):
    if type(node) in (bool, int, float):
        return node
    if not isinstance(node, Node):
        return None
    if node in memo:
        return memo[node]
    memo[node] = None
    value = _tval(node)
    if value is None or value.is_complex() or value.layout != torch.strided:
        return None
    name, result = str(node.target), None
    if name in ('aten.full.default', 'aten.zeros.default', 'aten.ones.default',
                'aten.full_like.default', 'aten.zeros_like.default', 'aten.ones_like.default'):
        fill = node.args[1] if 'full' in name else (0 if 'zeros' in name else 1)
        result = fill if type(fill) in (bool, int, float) else None
    elif name in _LIFTS or name in _SHAPES or (name in ('aten.index.Tensor', 'aten.gather.default') and node.args):
        result = _uniform(node.args[0], memo)
    elif name in _UNARY_OPS:
        result = None if (inside := _uniform(node.args[0], memo)) is None else _UNARY_OPS[name](inside)
    elif name in _COMPARE_OPS:
        if (inside := _uniform(node.args[0], memo)) is not None and type(node.args[1]) in (int, float):
            result = _COMPARE_OPS[name](inside, node.args[1])
    elif name in _BINARY_OPS:
        left, right = _uniform(node.args[0], memo), _uniform(node.args[1], memo)
        if left is not None and right is not None:
            try:
                result = _BINARY_OPS[name](left, right)
            except (TypeError, ZeroDivisionError):
                result = None
    elif name == 'aten.cumsum.default':
        result = 0 if _uniform(node.args[0], memo) == 0 else None
    elif name == 'aten.diff.default':
        result = _uniform_diff(node, memo)
    elif name.startswith('aten.where.') and len(node.args) == 3:
        if (cond := _uniform(node.args[0], memo)) is not None:
            result = _uniform(node.args[1] if cond else node.args[2], memo)
    elif name in ('aten.cat.default', 'aten.stack.default'):
        values = {_uniform(op, memo) for op in node.args[0]}
        result = values.pop() if len(values) == 1 else None
    memo[node] = None if isinstance(result, complex) else result
    return memo[node]

_UNIFORM_MEMO = weakref.WeakKeyDictionary()

def uniform(node):
    return _uniform(node, _UNIFORM_MEMO)

def _block_table(node, depth=0):
    if not isinstance(node, Node) or depth > 6:
        return None
    name = str(node.target)
    if name == 'aten.index.Tensor':
        return node.args[0] if node.args and isinstance(node.args[0], Node) else None
    if name in ('aten.unsqueeze.default', 'aten.expand.default', 'aten.view.default',
                'aten.reshape.default', 'aten.slice.Tensor', 'aten.select.int'):
        return _block_table(node.args[0], depth + 1)
    value = node.meta.get('val')
    return node if isinstance(value, torch.Tensor) and value.ndim == 1 and value.dtype in (torch.int64, torch.int32) else None

def _match_block_overlay(node):
    if isinstance(node, Node) and str(node.target) == 'aten.eq.Tensor':
        left, right = node.args[:2]
        if (all(isinstance(side, Node) and str(side.target) == 'aten.unsqueeze.default' for side in (left, right))
                and {left.args[1], right.args[1]} == {0, 1} and left.args[0] is right.args[0]
                and block_size(left.args[0]) is not None):
            return left.args[0], node
    if not isinstance(node, Node) or str(node.target) not in _AND:
        return None
    left, right = node.args[:2]
    for ident, valid in ((left, right), (right, left)):
        if not (isinstance(ident, Node) and isinstance(valid, Node)):
            continue
        name = str(valid.target)
        if name not in _COMPARE_OPS or not name.startswith('aten.ge') or valid.args[1] != 0:
            continue
        table = _block_table(valid.args[0])
        if table is None or str(ident.target) != 'aten.eq.Tensor':
            continue
        first, second = _block_table(ident.args[0]), _block_table(ident.args[1])
        if first is table and second is table:
            return table, valid
    return None

def _overlay_kind(node):
    matched = _match_block_overlay(node)
    if matched is None:
        return None
    if uniform(matched[1]) in (0, False):
        return 'empty'
    return None if uniform(node) is True else 'blockwise'

def block_overlay(node, depth=0):
    kind = _overlay_kind(node)
    if kind == 'blockwise' or not isinstance(node, Node) or depth > 8:
        return kind
    for parent in node.all_input_nodes:
        found = block_overlay(parent, depth + 1)
        if found == 'blockwise':
            return 'blockwise'
        kind = kind or found
    return kind

def block_size(ids, depth=0):
    if not isinstance(ids, Node) or depth > 6:
        return None
    name = str(ids.target)
    if name in (*_LIFTS, 'aten.unsqueeze.default', 'aten.view.default', 'aten.reshape.default',
                'aten._unsafe_view.default', 'aten.slice.Tensor', 'aten.select.int',
                'aten.expand.default', 'aten.floor.default'):
        return block_size(ids.args[0], depth + 1)
    if name == 'aten.div.Tensor_mode':
        if (ids.args[2] if len(ids.args) > 2 else ids.kwargs.get('rounding_mode')) != 'floor':
            return None
    elif name != 'aten.floor_divide.default':
        return None
    numerator, divisor = ids.args[:2]
    if type(divisor) is not int or divisor < 1 or not isinstance(numerator, Node) or str(numerator.target) not in RANGE:
        return None
    start, _, step = range_arguments(numerator)
    return divisor if start == 0 and step == 1 else None

def block_ids(node, depth=0):
    if not isinstance(node, Node) or depth > 8:
        return None
    if (matched := _match_block_overlay(node)) is not None:
        return matched[0]
    for parent in node.all_input_nodes:
        if (found := block_ids(parent, depth + 1)) is not None:
            return found
    return None

def _combine_proofs(proofs, require_all):
    if require_all:
        return min(proofs) if proofs and all(p is not None for p in proofs) else None
    valid = [p for p in proofs if p is not None]
    return max(valid) if valid else None

def _leading_unsqueeze_operand(node):
    if str(node.target) != 'aten.unsqueeze.default' or len(node.args) < 2:
        return None
    operand, dim = node.args[0], node.args[1]
    if type(dim) is not int or not _preserves_last2(node, operand):
        return None
    rank = node.meta['val'].ndim
    return operand if -rank <= dim < rank and (dim % rank) < rank - 2 else None

def _slice_preserves_future(node, args):
    if len(args) < 4 or not isinstance(args[0], Node):
        return None
    op_node = args[0]
    step = args[4] if len(args) > 4 else None
    if step not in (None, 1):
        return None
    if tuple(node.meta['val'].shape) == tuple(op_node.meta['val'].shape):
        return op_node
    dim = args[1]
    start = args[2]
    rank = op_node.meta['val'].ndim
    if type(dim) is int and rank >= 2 and (dim % rank) >= rank - 2 and start in (None, 0):
        return op_node
    return None


def _future_value_bool_op(name, args, expected, time):
    if name in _AND_2 and len(args) == 2 and not expected:
        proofs = [p for p in (_future_value_proof(a, False, time) for a in args[:2]) if p is not None]
        return min(proofs) if proofs else None
    if name in ('aten.eq.Scalar', 'aten.ne.Scalar') and len(args) == 2:
        source, lit = args[0], args[1]
        if type(lit) not in (int, float) or lit not in (0, 1) or not isinstance(source, Node) or source.meta['val'].dtype != torch.bool:
            return None
        comp = (name == 'aten.eq.Scalar' and lit == 0) or (name == 'aten.ne.Scalar' and lit == 1)
        return _future_value_proof(source, not expected if comp else expected, time)
    if name in _NOT_OPS:
        return _future_value_proof(args[0], not expected, time)
    return _combine_proofs([_future_value_proof(a, expected, time) for a in args], expected == (name in _AND))


def _future_value_tri(node, name, args, expected, time):
    diag = args[1] if len(args) > 1 else node.kwargs.get('diagonal', 0)
    shape = tuple(node.meta['val'].shape)
    if len(shape) < 2 or shape[-2:] != (time, time) or any(type(s) is not int or s < 1 for s in shape[:-2]) or type(diag) is not int:
        return None
    if name == 'aten.tril.default' and diag <= 0:
        return math.inf if not expected else None
    return _future_value_proof(args[0], expected, time) if name == 'aten.triu.default' and diag <= 1 else None


def _future_value_proof(node, expected, time):
    if not isinstance(node, Node) or node.meta['val'].dtype != torch.bool:
        return None
    if (constant := uniform(node)) is not None:
        return math.inf if bool(constant) == expected else None
    name = str(node.target)
    args = node.args
    if name == 'aten.ne.Scalar' and expected and len(args) == 2 and type(args[1]) in (int, float) and args[1] == 0:
        proof = _future_exclusion_proof(args[0], time)
        return None if proof is None else proof[0]
    if name in FACTORY:
        value = factory_fill(node)
        return math.inf if type(value) in (int, float, bool) and bool(value) == expected else None
    if name in _CAST_ALIAS:
        source = args[0]
        if isinstance(source, Node) and source.meta['val'].dtype != torch.bool:
            return _future_nonzero_proof(source, time) if expected else None
        return _future_value_proof(source, expected, time)
    if (name in _AND_2 and len(args) == 2 and not expected) or name in ('aten.eq.Scalar', 'aten.ne.Scalar') or name in _NOT_OPS or name in _AND or name in _OR:
        return _future_value_bool_op(name, args, expected, time)
    if name in EXCLUSION_RESHAPE or name == 'aten.expand.default':
        return _future_value_proof(args[0], expected, time) if _preserves_last2(node, args[0]) else None
    if (unsqueezed := _leading_unsqueeze_operand(node)) is not None:
        return _future_value_proof(unsqueezed, expected, time)
    if name == 'aten.slice.Tensor':
        op_node = _slice_preserves_future(node, args)
        return _future_value_proof(op_node, expected, time) if op_node is not None else None
    if name in ('aten.tril.default', 'aten.triu.default'):
        return _future_value_tri(node, name, args, expected, time)
    return comparison_proof(node, expected, time)

def negative_infinity_literal(value):
    if isinstance(value, Node):
        meta = value.meta.get('val')
        if (value.target != torch.ops.aten.scalar_tensor.default or len(value.args) != 1
                or not isinstance(meta, torch.Tensor) or meta.ndim != 0 or not meta.is_floating_point()):
            return False
        value = value.args[0]
    return type(value) in (int, float) and value == -math.inf

def exclusion_threshold(value, dtype):
    if isinstance(value, Node):
        meta = value.meta.get('val')
        if (not isinstance(meta, torch.Tensor) or meta.ndim != 0 or not meta.is_floating_point()
                or (value.target != torch.ops.aten.scalar_tensor.default and str(value.target) not in FACTORY)):
            return None
        fill = value.args[0] if str(value.target) == 'aten.scalar_tensor.default' else factory_fill(value)
        if not isinstance(fill, (int, float)):
            return None
        value, dtype = fill, meta.dtype
    if type(value) not in (int, float):
        return None
    if value == -math.inf:
        return -math.inf
    return float(value) if dtype is not None and math.isfinite(value) and value == torch.finfo(dtype).min else None

def _zero_one_proof(node, time):
    if not isinstance(node, Node):
        return None
    if node.meta['val'].dtype == torch.bool:
        return _future_value_proof(node, True, time)
    return _zero_one_proof(node.args[0], time) if str(node.target) in _CAST_ALIAS else None

def _future_nonzero_proof(node, time):
    if not isinstance(node, Node):
        return None
    if node.meta['val'].dtype == torch.bool:
        return _future_value_proof(node, True, time)
    name, args = str(node.target), node.args
    if name in _CAST_ALIAS:
        return _future_nonzero_proof(args[0], time)
    if (found := _mask_comparison(node, time)) is not None:
        comp, kept = found
        if not kept:
            return None
        if (cap := _comparison_excludes(comp, time)) is not None:
            return cap
    if name.startswith('aten.where.') and len(args) == 3 and _is_zero_val(args[1]) and _is_nonzero_val(args[2]):
        return _future_value_proof(args[0], False, time)
    return None

def _mask_comparison(node, time):
    kept, cursor = True, node
    for _ in range(12):
        if not isinstance(cursor, Node):
            return None
        shape, name, args = tuple(getattr(cursor.meta.get('val'), 'shape', ())), str(cursor.target), cursor.args
        if name in _ALL_CMP_OPS and len(shape) >= 2 and shape[-2:] == (time, time):
            return cursor, kept
        if name in ('aten.eq.Scalar', 'aten.ne.Scalar', 'aten.eq.Tensor', 'aten.ne.Tensor'):
            lit, other = (args[1], args[0]) if not isinstance(args[1], Node) else (args[0], args[1])
            if not isinstance(lit, (int, float)) or not isinstance(other, Node) or lit not in (0, 1):
                return None
            if (name == 'aten.eq.Scalar' and lit == 0) or (name == 'aten.ne.Scalar' and lit == 1):
                kept = not kept
            cursor = other
        elif name in EXCLUSION_TRANSCRIPTION:
            if not isinstance(args[0], Node):
                return None
            cursor = args[0]
        elif name in EXCLUSION_RESHAPE or name == 'aten.expand.default':
            op_sh = tuple(getattr(args[0].meta.get('val'), 'shape', ())) if isinstance(args[0], Node) else ()
            if not isinstance(args[0], Node) or ((name == 'aten.expand.default' or len(shape) >= 2)
                                                 and (len(op_sh) < 2 or len(shape) < 2 or op_sh[-2:] != shape[-2:])):
                return None
            cursor = args[0]
        elif (unsqueezed := _leading_unsqueeze_operand(cursor)) is not None:
            cursor = unsqueezed
        else:
            return None
    return None

def _comparison_excludes(node, time):
    if not isinstance(node, Node):
        return None
    future, past = comparison_proof(node, True, time), comparison_proof(node, False, time, future=False)
    return None if future is None or past is None else min(future, past)

def _differs_beyond(left, right, bound=DISCRETE_BOUND):
    if tuple(left.shape) != tuple(right.shape):
        return True
    return bool(left.numel() and float((left.double() - right.to(device=left.device, dtype=left.dtype).double()).abs().max()) > bound)

def _future_exclusion_mul(node, args, time, vdtype):
    for masked_side, const_side in ((args[0], args[1]), (args[1], args[0])):
        fill = _scalar_fill(const_side)
        if (isinstance(masked_side, Node) and not isinstance(fill, Node)
                and (floor := exclusion_threshold(fill, vdtype)) is not None
                and (flags := _zero_one_proof(masked_side, time)) is not None):
            return flags, node, floor
    return None


def _future_exclusion_where(node, args, time, vdtype):
    if _is_zero_val(args[2]):
        threshold = None if isinstance(args[1], Node) else exclusion_threshold(args[1], vdtype)
        cap = _future_value_proof(args[0], True, time) if threshold is not None else None
        return None if cap is None else (cap, node, threshold)
    options = [
        (min(cap, bp[0]), node, bp[2])
        for exp, br in ((True, args[1]), (False, args[2]))
        if (bp := _future_exclusion_proof(br, time, vdtype)) is not None
        and (cap := _future_value_proof(args[0], exp, time)) is not None
    ]
    return max(options, key=lambda o: o[0]) if options else None


def _future_exclusion_transcription(node, name, args, time, vdtype):
    operand = args[0]
    if (name in _DTYPE_CAST and isinstance(operand, Node) and str(operand.target).startswith('aten.where.')
            and len(operand.args) == 3 and node.meta['val'].is_floating_point()):
        for exp, br in ((True, operand.args[1]), (False, operand.args[2])):
            lit = uniform(br) if isinstance(br, Node) else br
            if type(lit) in (int, float):
                conv = torch.tensor(lit, dtype=operand.meta['val'].dtype).to(vdtype).item()
                if (floor := exclusion_threshold(conv, vdtype)) is not None and (cap := _future_value_proof(operand.args[0], exp, time)) is not None:
                    return cap, node, floor
    return _future_exclusion_proof(operand, time, vdtype)


def _future_exclusion_proof(node, time, dtype=None):
    if (threshold := exclusion_threshold(node, dtype)) is not None:
        return math.inf, node, threshold
    if not isinstance(node, Node):
        return None
    name = str(node.target)
    args = node.args
    vdtype = node.meta['val'].dtype
    if name in FACTORY:
        fill = factory_fill(node)
        threshold = None if isinstance(fill, Node) else exclusion_threshold(fill, vdtype)
        return (math.inf, node, threshold) if threshold is not None and node.meta['val'].is_floating_point() else None
    if name == 'aten.masked_fill.Scalar':
        threshold = exclusion_threshold(args[2], vdtype)
        cap = None if threshold is None else _future_nonzero_proof(args[1], time)
        return None if cap is None else (cap, node, threshold)
    if name in ('aten.add.Tensor', 'aten.add.Scalar'):
        alpha = node.kwargs.get('alpha', 1)
        addends = [p for p in (_future_exclusion_proof(a, time, vdtype) for a in args[:2]) if p is not None] if type(alpha) in (int, float) and alpha > 0 else []
        return max(addends, key=lambda p: p[0]) if addends else None
    if name.startswith('aten.where.') and len(args) == 3 and _is_zero_val(args[2]):
        return _future_exclusion_where(node, args, time, vdtype)
    from infergen.compiler.history.frontier import _triu_causal_addend
    if (triu := _triu_causal_addend(node, vdtype)) is not None:
        return math.inf, node, triu
    if name == 'aten.mul.Tensor':
        return _future_exclusion_mul(node, args, time, vdtype)
    if name in ('aten.mul.Scalar', 'aten.div.Tensor', 'aten.div.Scalar'):
        factor = args[1] if len(args) > 1 else node.kwargs.get('other')
        return _future_exclusion_proof(args[0], time, vdtype) if type(factor) in (int, float) and factor > 0 else None
    if name.startswith('aten.where.') and len(args) == 3:
        return _future_exclusion_where(node, args, time, vdtype)
    if name in EXCLUSION_TRANSCRIPTION:
        return _future_exclusion_transcription(node, name, args, time, vdtype)
    if name in ('aten.maximum.default', 'aten.max.other', 'aten.minimum.default', 'aten.min.other'):
        excluded = _future_exclusion_proof(args[0], time, vdtype)
        return None if excluded is None or exclusion_threshold(args[1], vdtype) is None else excluded
    if name == 'aten.slice.Tensor':
        op_node = _slice_preserves_future(node, args)
        return _future_exclusion_proof(op_node, time, vdtype) if op_node is not None else None
    if name in EXCLUSION_RESHAPE or name == 'aten.expand.default':
        return _future_exclusion_proof(args[0], time, vdtype) if _preserves_last2(node, args[0]) else None
    return _future_exclusion_proof(u, time, vdtype) if (u := _leading_unsqueeze_operand(node)) is not None else None


def symbolic_shape(value):
    return tuple(d.node.expr if isinstance(d, torch.SymInt) else d for d in value.meta['val'].shape)

def _mask_input(node):
    while isinstance(node, Node) and str(node.target) in (
            'aten.slice.Tensor', 'aten.expand.default', 'aten.unsqueeze.default', *_CAST_ALIAS):
        node = node.args[0]
    return node.name if isinstance(node, Node) and node.op == 'placeholder' and node.name.startswith('b_') else None

def _lifted_mask_input(masked):
    if not isinstance(masked, Node) or str(masked.target) != 'aten.add.Tensor':
        return None
    for addend in masked.args[:2]:
        if not isinstance(addend, Node) or str(addend.target) not in ('aten.mul.Tensor', 'aten.mul.Scalar'):
            continue
        args = addend.args
        factor, operand = (args[0], args[1]) if not isinstance(args[0], Node) else (args[1], args[0])
        if isinstance(factor, Node) or type(factor) not in (int, float) or factor >= 0 or not isinstance(operand, Node):
            continue
        comp = str(operand.target)
        src = (operand.args[0] if comp == 'aten.rsub.Scalar' else operand.args[1]) if (
            comp in ('aten.rsub.Scalar', 'aten.sub.Scalar') and len(operand.args) == 2) else None
        if src is not None and (lifted := _mask_input(src)) is not None:
            return lifted
    return None

class _block_refusal(Unsupported):
    def __init__(self, masked):
        self.ids = block_ids(masked)
        self.block = block_size(self.ids) if self.ids is not None else None
        super().__init__(
            'Block-granularity contraction needs the block length: the mask ORs a causal term with a '
            'blockwise overlay, so a row is final only at its block end'
            + (f' (static blocks of {self.block} tokens)' if self.block else
               ' (and its block ids are not a partition of the shape, so the boundary is data)'))

def _declared_causal_buffer(region, name, masked):
    premises = getattr(region, 'causal_mask_premises', ())
    if name not in premises and 'buffers' not in premises:
        return None
    value = region.parameters.get(name) if hasattr(region, 'parameters') else None
    if not isinstance(value, torch.Tensor) or value.ndim < 2:
        return None
    square = value.reshape(value.shape[-2:])
    return None if _differs_beyond(square, torch.tril(torch.ones_like(square))) else (math.inf, masked, _BLOCK_EXCLUSION_BAR)

def exclusion_of(region, masked, certificate=None, message='Softmax mask is not proved to exclude every future key', *, time=None):
    exclusion = _future_exclusion_proof(masked, region.input_meta.shape[0] if time is None else time)
    if exclusion is None:
        from infergen.compiler.history.frontier import _constant_masked_fill
        exclusion = _constant_masked_fill(region, masked)
    if exclusion is None and (lifted := _lifted_mask_input(masked)) is not None:
        exclusion = _declared_causal_buffer(region, lifted, masked)
        if exclusion is None:
            raise Unsupported(
                f'{message}: the mask is built from the lifted buffer `{lifted}`, '
                f'which an exported program takes as an input rather than a '
                f'constant, so proving it would need a declared input constraint '
                f'(a lower-triangular 0/1 mask) that the capture contract does '
                f'not carry')
    if exclusion is None:
        if block_overlay(masked) == 'blockwise':
            raise _block_refusal(masked)
        raise Unsupported(message)
    cap, witness, threshold = exclusion
    if certificate is not None:
        certificate.append(cap)
    return masked, (witness, threshold)

def _sinkless_scores(masked, retained):
    if retained is None or str(masked.target) != 'aten.cat.default' or not masked.args:
        return masked
    ops = masked.args[0]
    if isinstance(ops, (list, tuple)) and len(ops) >= 2 and isinstance(ops[0], Node):
        if tuple(ops[0].meta['val'].shape[-2:]) == tuple(retained):
            return ops[0]
    return masked

def softmax_mask(region, kernel, certificate=None, retained=None, *, time=None):
    return exclusion_of(region, _sinkless_scores(kernel.args[0], retained), certificate, time=time)

def _fixed_constant(node):
    return type(node) in (int, float, bool) or (
        isinstance(node, Node) and str(node.target) in FACTORY and not isinstance(factory_fill(node), Node))

def _mentions(root, target):
    seen, stack = set(), [root]
    while stack:
        node = stack.pop()
        if not isinstance(node, Node) or node in seen:
            continue
        if node is target:
            return True
        seen.add(node)
        stack.extend(node.all_input_nodes)
    return False

def _row_maximum(value, shift):
    name = str(shift.target)
    if name in ('aten.squeeze.dim', 'aten.squeeze.dims'):
        return _row_maximum(value, shift.args[0])
    if name in ('aten.amax.default', 'aten.max.dim'):
        dims = shift.args[1] if len(shift.args) > 1 else shift.kwargs.get('dim')
        dims = (dims,) if isinstance(dims, int) else tuple(dims or ())
        rank = value.meta['val'].ndim
        return shift.args[0] is value and len(dims) == 1 and dims[0] % rank == rank - 1
    if name == 'aten.masked_fill.Scalar':
        guarded, cond, const = shift.args[:3]
        return isinstance(guarded, Node) and _fixed_constant(const) and _row_maximum(value, guarded) and _mentions(cond, guarded)
    if name.startswith('aten.where.'):
        cond, yes, no = shift.args[:3]
        return any(isinstance(b, Node) and _fixed_constant(c) and _row_maximum(value, b) and _mentions(cond, b)
                   for b, c in ((yes, no), (no, yes)))
    return False

def logsumexp_source(output):
    if str(output.target) != 'aten.sum.dim_IntList' or len(output.args) != 2:
        return None
    exp = output.args[0]
    if not isinstance(exp, Node) or str(exp.target) != 'aten.exp.default':
        return None
    shifted = exp.args[0]
    if not isinstance(shifted, Node) or str(shifted.target) not in ('aten.sub.Tensor', 'aten.sub.Scalar'):
        return None
    value, shift = shifted.args[:2]
    if not (isinstance(value, Node) and isinstance(shift, Node) and _row_maximum(value, shift)):
        return None
    rank = value.meta['val'].ndim
    dims = output.args[1] if isinstance(output.args[1], (list, tuple)) else (output.args[1],)
    return value if len(dims) == 1 and type(dims[0]) is int and dims[0] % rank == rank - 1 else None

def _kernel_under(kernel):
    seen, retained, axes = set(), None, None
    while isinstance(kernel, Node) and kernel.name not in seen:
        seen.add(kernel.name)
        if axes is None:
            rank = kernel.meta['val'].ndim
            if rank < 2:
                return None, None
            axes = (rank - 2, rank - 1)
        name = str(kernel.target)
        if name in SOFTMAX or name == 'aten.tril.default':
            return kernel, retained
        if name == 'aten.slice.Tensor':
            dim = kernel.args[1] if len(kernel.args) > 1 else kernel.kwargs.get('dim')
            start = kernel.args[2] if len(kernel.args) > 2 else kernel.kwargs.get('start', 0)
            end = kernel.args[3] if len(kernel.args) > 3 else kernel.kwargs.get('end')
            rank = kernel.meta['val'].ndim
            if type(dim) is not int or dim % rank != rank - 1 or start != 0 or type(end) is not int or end >= 0:
                return None, None
            retained, kernel = tuple(kernel.meta['val'].shape[-2:]), kernel.args[0]
            continue
        operand = kernel.args[0]
        from infergen.compiler.history.frontier import layout_axes
        if not isinstance(operand, Node) or (axes := layout_axes(kernel, axes)) is None:
            return None, None
        kernel = operand
    return None, None

