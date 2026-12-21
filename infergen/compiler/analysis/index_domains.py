"""Shared logical index rules for append and rectangular-region execution."""

import contextlib
from functools import lru_cache, wraps
import math
import operator
from unittest.mock import patch

import sympy
import torch
from torch.fx import Node
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._pytree import tree_flatten
from torch.utils._sympy.functions import FloorDiv, Min, Mod, PythonMod
from torch.utils._sympy.value_ranges import bound_sympy

GELU = 'aten.gelu.default'
FLOATS = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
LIKE_FACTORIES = {'aten.full_like.default', 'aten.ones_like.default', 'aten.zeros_like.default'}
CONSTANT_FACTORIES = {'aten.full.default', 'aten.ones.default', 'aten.zeros.default'} | LIKE_FACTORIES
SOFTMAX_OPERATORS = frozenset(('aten.softmax.int', 'aten._softmax.default', 'aten._safe_softmax.default'))
LOG_SOFTMAX_OPERATORS = frozenset(('aten.log_softmax.int', 'aten._log_softmax.default'))
RESHAPE_OPERATORS = frozenset(('aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default'))
NORMALIZATION_OPERATORS = frozenset(('aten.rms_norm.default', 'aten.layer_norm.default'))

_BOUNDED_OPS = (sympy.Min, Min, sympy.Mod, Mod, PythonMod)
_TEMPLATE_FLOATING = (
    frozenset(f'aten.{op}.{s}' for op in ('add', 'sub', 'mul', 'div') for s in ('Tensor', 'Scalar'))
    | frozenset(f'aten.{op}.default' for op in (
        'neg abs relu sin cos tanh sigmoid exp log sqrt rsqrt erf gelu softplus square maximum minimum clamp clamp_min'
    ).split()) | frozenset(('aten.pow.Tensor_Scalar',))
)
_TEMPLATE_METADATA_TOTAL = (
    SOFTMAX_OPERATORS | RESHAPE_OPERATORS
    | frozenset(f'aten.{op}.{s}' for op in ('ge', 'gt', 'le', 'lt', 'eq', 'ne') for s in ('Tensor', 'Scalar'))
    | frozenset(f'aten.{op}.default' for op in (
        'matmul mm bmm linear sum mean cumsum prod logical_and logical_or logical_not permute t numpy_T '
        'unsqueeze expand clone alias detach _to_copy type_as cat stack tril triu sym_storage_offset sym_numel'
    ).split())
    | frozenset(f'aten.{op}' for op in (
        'sum.dim_IntList mean.dim prod.dim_int where.self where.ScalarSelf where.ScalarOther where.Scalar '
        'bitwise_and.Tensor bitwise_or.Tensor transpose.int squeeze.dim squeeze.dims to.dtype sym_size.int sym_stride.int'
    ).split())
)

_CACHE_MISS = object()

def _safe_op_cache(limit=2048):
    def decorator(fn):
        cache = {}
        @wraps(fn)
        def wrapped(op):
            try:
                cached = cache.get(op, _CACHE_MISS)
            except TypeError:
                return fn(op)
            if cached is not _CACHE_MISS:
                return cached
            res = fn(op)
            if len(cache) < limit:
                try:
                    cache[op] = res
                except TypeError:
                    pass
            return res
        return wrapped
    return decorator

def schema_args(node):
    return dict(zip((a.name for a in node.target._schema.arguments), node.args)) | dict(node.kwargs)

def _check_single_det(op, schema):
    return (schema is not None and len(schema.returns) == 1 and str(schema.returns[0].type) == 'Tensor'
            and not any('nondeterministic' in str(tag) for tag in op.tags))

@_safe_op_cache()
def _single_det_cached(op):
    return _check_single_det(op, getattr(op, '_schema', None))

def _single_det_tensor_op(op, schema=None):
    if schema is None or schema is getattr(op, '_schema', None):
        return _single_det_cached(op)
    return _check_single_det(op, schema)

def _has_alias(items, write_only=False):
    return any(a.alias_info is not None and (not write_only or a.alias_info.is_write) for a in items)

@_safe_op_cache()
def _is_pure_pointwise_op(op):
    schema = getattr(op, '_schema', None)
    return (_single_det_tensor_op(op, schema) and torch.Tag.pointwise in op.tags
            and torch.Tag.maybe_aliasing_or_mutating not in op.tags
            and not _has_alias((*schema.arguments, *schema.returns)))

@_safe_op_cache()
def _admissible_op_info(op):
    schema = getattr(op, '_schema', None)
    if (not _single_det_tensor_op(op, schema) or not schema.name.startswith('aten::')
            or _has_alias((*schema.arguments, *schema.returns), write_only=True)):
        return False, False, ()
    is_core = torch.Tag.core in op.tags
    returned = schema.returns[0].alias_info
    if returned is not None and not returned.is_write:
        rset = returned.before_set | returned.after_set
        alias_args = tuple(
            arg.name for arg in schema.arguments
            if arg.alias_info is not None and rset.intersection(arg.alias_info.before_set | arg.alias_info.after_set))
    else:
        alias_args = ()
    return True, is_core, alias_args

def _has_symbolic_scalar(value):
    if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return True
    if isinstance(value, Node):
        return isinstance(value.meta.get('val'), (torch.SymInt, torch.SymFloat, torch.SymBool))
    if isinstance(value, (list, tuple)):
        return any(_has_symbolic_scalar(item) for item in value)
    return isinstance(value, dict) and any(_has_symbolic_scalar(item) for item in value.values())

def _tensor_inputs(node):
    return [p.meta.get('val') for p in node.all_input_nodes if isinstance(p.meta.get('val'), torch.Tensor)]

def _strided_same_device(tensors, output):
    return all(v.layout == torch.strided and v.device.type in ('cpu', 'cuda') and v.device == output.device for v in (*tensors, output))

def _int_interval(iv):
    return iv is not None and iv.lower.is_Integer and iv.upper.is_Integer

def factory_fill(node):
    name = str(node.target)
    return schema_args(node)['fill_value'] if name in ('aten.full.default', 'aten.full_like.default') else int(name in ('aten.ones.default', 'aten.ones_like.default'))

def template_error_obligation(node, provided=()):
    memo = {}
    def visit(value):
        if not isinstance(value, Node) or value in provided or value.op == 'placeholder':
            return None
        if value in memo:
            return memo[value]
        name, args = str(value.target), value.args
        total = (not isinstance(factory_fill(value), Node) if name in CONSTANT_FACTORIES
                 else type(step := args[4] if len(args) > 4 else 1) is int and step > 0 if name == 'aten.slice.Tensor'
                 else type(args[2]) is int if name == 'aten.select.int'
                 else type(args[1]) is int and args[1] != 0 if value.target in (operator.floordiv, operator.mod)
                 else value.op == 'call_function' and (
                     name in _TEMPLATE_METADATA_TOTAL or (name in _TEMPLATE_FLOATING and floating_pointwise(value))
                     or value.target in (operator.add, operator.sub, operator.mul, operator.neg)))
        memo[value] = next((o for p in value.all_input_nodes if (o := visit(p)) is not None), None) if total else name
        return memo[value]
    return visit(node)

def validate_value_contract(node):
    if str(node.target) != GELU:
        return None
    op, schema = node.target, node.target._schema
    if not _single_det_tensor_op(op, schema) or _has_alias(schema.arguments, write_only=True):
        raise ValueError('Value-local admission excludes mutation, RNG and non-tensor returns')
    source, output = node.args[0].meta['val'], node.meta['val']
    if source.dtype not in FLOATS or output.dtype not in FLOATS or not _strided_same_device((source,), output):
        raise ValueError('This value contract requires floating strided tensors on one CPU/CUDA device')
    approximate = schema_args(node).get('approximate', 'none')
    if (torch.Tag.pointwise not in op.tags or _has_alias((*schema.arguments, *schema.returns))
            or source.dtype != output.dtype or type(approximate) is not str or approximate not in ('none', 'tanh')):
        raise ValueError('GELU requires a pure pointwise schema and static none/tanh approximation')
    return dict(node=node.name, rule='floating_pure_gelu', approximate=approximate,
                numerical_domain='existing finite inference checks and configured floating tolerance')

def admissible(node):
    if node.op == 'call_function' and str(node.target) == 'infergen.segmented_mm.default':
        return True
    ok, is_core, alias_args = _admissible_op_info(node.target)
    if not ok:
        return False
    if is_core:
        return bool(_tensor_inputs(node))
    if alias_args:
        actual = schema_args(node)
        if any(isinstance(actual.get(name), Node) and isinstance(actual[name].meta.get('val'), torch.Tensor)
               for name in alias_args):
            return bool(_tensor_inputs(node))
    return floating_pointwise(node)

def pure_pointwise(node):
    if not _is_pure_pointwise_op(node.target):
        return False
    inputs, output = _tensor_inputs(node), node.meta.get('val')
    return bool(inputs) and isinstance(output, torch.Tensor) and _strided_same_device(inputs, output)

def floating_pointwise(node):
    if not _is_pure_pointwise_op(node.target):
        return False
    inputs, output = _tensor_inputs(node), node.meta.get('val')
    return (bool(inputs) and isinstance(output, torch.Tensor) and output.dtype in FLOATS
            and _strided_same_device(inputs, output) and all(v.dtype in FLOATS for v in inputs))

def full_value(program, node):
    if node in program.native_values:
        return program.native_values[node]
    if node.op == 'placeholder':
        value = program.inputs if node.name == program.input_name else program.parameters[node.name]
    elif node.op == 'call_function':
        from infergen.compiler.analysis.ops import MATRIX, map_tree
        args = map_tree(node.args, lambda n: full_value(program, n))
        kwargs = map_tree(node.kwargs, lambda n: full_value(program, n))
        value, stats = node.target(*args, **kwargs), program.stats
        stats['native_full_operator_calls'] += 1
        stats['native_full_input_elements'] += sum(x.numel() for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor))
        stats['native_full_output_elements'] += sum(x.numel() for x in tree_flatten(value)[0] if isinstance(x, torch.Tensor))
        if (name := str(node.target)) == 'aten.linear.default':
            rows = math.prod(value.shape[:-1])
            stats['native_full_projection_rows'] += rows
            stats['projection_rows'] += rows
            stats['projection_multiply_adds'] += rows * args[1].numel()
        elif name in MATRIX:
            stats['matmul_multiply_adds'] += value.numel() * args[0].shape[-1]
    else:
        raise ValueError(f'Native fallback cannot execute {node.op}')
    program.native_values[node] = value
    return value

def simplify_bounded_extents(expr, ranges):
    def simplify(term):
        try:
            if isinstance(term, (sympy.Min, Min)):
                ivs = [bound_sympy(arg, ranges) for arg in term.args]
                return next((a for i, (a, iv) in enumerate(zip(term.args, ivs))
                             if all(iv.upper <= o.lower for j, o in enumerate(ivs) if i != j)), term)
            dividend, modulus = term.args
            if modulus.is_Integer is not True or modulus <= 0:
                return term
            iv = bound_sympy(dividend, ranges)
            if not _int_interval(iv) or (isinstance(term, Mod) and iv.lower < 0):
                return term
            q = iv.lower // modulus
            return dividend - q * modulus if q == iv.upper // modulus else term
        except (KeyError, NotImplementedError, TypeError, ValueError):
            return term
    return expr.replace(lambda term: isinstance(term, _BOUNDED_OPS), simplify)

@contextlib.contextmanager
def bounded_shape_proofs():
    original = ShapeEnv._maybe_evaluate_static
    has_cache, simp_cache = {}, {}
    def evaluate(env, expr, *args, **kwargs):
        answer = original(env, expr, *args, **kwargs)
        if (answer is not None or not isinstance(expr, sympy.Basic) or expr.is_Symbol or expr.is_Number
                or kwargs.get('unbacked_only') or kwargs.get('compute_hint')):
            return answer
        has_b = has_cache.get(expr)
        if has_b is None:
            has_b = expr.has(*_BOUNDED_OPS)
            if len(has_cache) < 8192:
                has_cache[expr] = has_b
        if not has_b:
            return answer
        ranges = env.var_to_range if (declared := kwargs.get('var_to_range')) is None else dict(declared)
        free, vts = expr.free_symbols, env.var_to_sources
        if len(free) == 1:
            s = next(iter(free))
            iv = ranges.get(s)
            if s not in vts or not _int_interval(iv):
                return answer
            rkey = (s, iv.lower, iv.upper)
        else:
            items = []
            for s in free:
                iv = ranges.get(s)
                if s not in vts or not _int_interval(iv):
                    return answer
                items.append((s.name, s, iv.lower, iv.upper))
            items.sort()
            rkey = tuple(items)
        ckey = (expr, rkey)
        simplified = simp_cache.get(ckey)
        if simplified is None:
            simplified = simplify_bounded_extents(expr, ranges)
            if len(simp_cache) < 8192:
                simp_cache[ckey] = simplified
        return original(env, simplified, *args, **kwargs) if simplified != expr else answer
    def _clear():
        has_cache.clear()
        simp_cache.clear()
        original.cache_clear()
    evaluate.cache_clear = _clear
    with patch.object(ShapeEnv, '_maybe_evaluate_static', evaluate):
        yield

def extent_expression(size):
    return size.node.expr if hasattr(size, 'node') else size

@lru_cache(maxsize=2048)
def _exact_division_cached(term):
    if term.args[1].is_positive is not True:
        return None
    quotient = sympy.cancel(term.args[0] / term.args[1])
    return quotient if sympy.fraction(quotient)[1] == 1 else None

def _exact_division(term):
    return _exact_division_cached(term) if isinstance(term, FloorDiv) else None

def proved_extent(expr, target):
    return expr == target or ((q := _exact_division(expr)) is not None and sympy.expand(q) == target)

def cancel_exact_divisions(expr):
    if not isinstance(expr, sympy.Basic) or expr.is_Symbol or expr.is_Number:
        return expr
    if not expr.has(FloorDiv):
        return expr
    return expr.replace(lambda t: isinstance(t, FloorDiv), lambda t: t if (q := _exact_division(t)) is None else q)

def same_extent(left, right):
    expr, target = extent_expression(left), extent_expression(right)
    return expr == target or proved_extent(expr, target) or proved_extent(target, expr)

def _normalization_extent(value):
    val = value.meta.get('val') if isinstance(value, torch.fx.Node) else value
    if isinstance(val, torch.SymInt):
        return val.node.expr
    if type(val) is int:
        return val
    raise ValueError('Normalization dimension is not a symbolic or integer extent')

def normalization_dimensions(shape, normalized_shape):
    if not isinstance(normalized_shape, (list, tuple)):
        raise ValueError('Normalization dimensions must be a fixed sequence')
    count = len(normalized_shape)
    if not 0 < count <= len(shape) or any(
            ea != eb and sympy.simplify(ea - eb) != 0
            for a, b in zip(shape[-count:], normalized_shape)
            for ea, eb in ((_normalization_extent(a), _normalization_extent(b)),)):
        raise ValueError('Normalization dimensions differ from the original input shape')
    return tuple(range(len(shape) - count, len(shape)))

@lru_cache(maxsize=2048)
def _simplify_extent_product(prod):
    if isinstance(prod, sympy.Basic):
        if prod.is_Symbol or prod.is_Integer:
            return prod
        if isinstance(prod, sympy.Mul) and all(a.is_Integer or a.is_Symbol for a in prod.args):
            return prod
    return sympy.simplify(cancel_exact_divisions(prod))

def _extent_product(shape):
    if all(type(d) is int for d in shape):
        return math.prod(shape)
    prod = math.prod(map(extent_expression, shape))
    return prod if type(prod) is int else _simplify_extent_product(prod)

def _split_axis_mapping(source, target):
    src = [(i, s) for i, s in enumerate(source) if _extent_product((s,)) != 1]
    tgt = [(i, s) for i, s in enumerate(target) if _extent_product((s,)) != 1]
    if len(tgt) != len(src) + 1:
        return None
    for pos, (_, lit) in enumerate(tgt):
        if getattr(lit, 'free_symbols', set()) or int(lit) != lit:
            continue
        reduced = tgt[:pos] + tgt[pos + 1:]
        if not any(sympy.simplify(old - new) != 0 and sympy.simplify(old - lit * new) != 0 for (_, old), (_, new) in zip(src, reduced)):
            return tuple((oi, ni) for (oi, _), (ni, _) in zip(src, reduced))
    return None

@lru_cache(maxsize=2048)
def _reshape_mapping_cached(source, target, source_axes, target_axes):
    if _extent_product(source) - _extent_product(target) != 0:
        return False, 'reshape changes element count'
    if len(source_axes) == len(target_axes) == 1:
        i, j = source_axes[0], target_axes[0]
        if _extent_product(source[:i]) - _extent_product(target[:j]) != 0 or _extent_product(source[i:]) - _extent_product(target[j:]) != 0:
            return False, 'reshape moves old cells when the prefix grows'
    elif len(source_axes) == len(target_axes) == 2:
        if (split := _split_axis_mapping(source, target)) is not None:
            return True, split
        if any(not same_extent(source[i], target[j]) or _extent_product(source[:i]) - _extent_product(target[:j]) != 0
               or _extent_product(source[i + 1:]) - _extent_product(target[j + 1:]) != 0 for i, j in zip(source_axes, target_axes)):
            return False, 'reshape changes the surrounding order of two growth coordinates'
    elif source_axes or target_axes:
        return False, 'reshape growth coordinates have no preserved rectangular mapping'
    return True, tuple(zip(source_axes, target_axes))

def reshape_mapping(source, target, source_axes, target_axes):
    src = tuple(map(extent_expression, source))
    tgt = tuple(map(extent_expression, target))
    ok, payload = _reshape_mapping_cached(src, tgt, tuple(source_axes), tuple(target_axes))
    if not ok:
        raise ValueError(payload)
    return dict(payload)

def strides(shape):
    return tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))

def reshape_source_box(source, target, box):
    if math.prod(source) != math.prod(target) or len(box) != len(target):
        raise ValueError('reshape domain mismatch')
    if any(not 0 <= lo <= hi <= size for (lo, hi), size in zip(box, target)):
        raise ValueError('reshape request is outside its output domain')
    if any(lo == hi for lo, hi in box):
        return None
    if source == target:
        return tuple(box)
    s_axes, t_axes = [i for i, sz in enumerate(source) if sz != 1], [i for i, sz in enumerate(target) if sz != 1]
    if [source[i] for i in s_axes] == [target[i] for i in t_axes]:
        result = [(0, 1)] * len(source)
        for i, j in zip(s_axes, t_axes):
            result[i] = box[j]
        return tuple(result)
    low = sum(lo * s for (lo, _), s in zip(box, strides(target)))
    high = sum((hi - 1) * s for (_, hi), s in zip(box, strides(target)))
    return tuple(((f % sz, l % sz + 1) if f // sz == l // sz else (0, sz))
                 for sz, s in zip(source, strides(source)) for f, l in ((low // s, high // s),))

def reshape_values(values, source, target, box, source_box):
    shape = tuple(hi - lo for lo, hi in box)
    if source_box is None:
        return values.new_empty(shape)
    if source == target:
        return values.reshape(shape)
    if math.prod(source) > torch.iinfo(torch.int64).max:
        raise ValueError('reshape indices exceed int64')
    if math.prod(hi - lo for lo, hi in source_box) == math.prod(shape):
        return values.reshape(shape)
    flat = torch.zeros((), dtype=torch.int64, device=values.device)
    for axis, ((lo, hi), s) in enumerate(zip(box, strides(target))):
        axis_shape = [1] * len(box)
        axis_shape[axis] = hi - lo
        flat = flat + torch.arange(lo, hi, device=values.device).reshape(axis_shape) * s
    if not source:
        return values.expand(shape)
    return values[tuple(torch.div(flat, s, rounding_mode='floor').remainder(sz) - lo
                        for sz, s, (lo, _) in zip(source, strides(source), source_box))]
