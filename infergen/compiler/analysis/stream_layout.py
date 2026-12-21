from functools import lru_cache as _lru_cache
import math

import sympy
import torch
from torch.fx import Node

from infergen.compiler.analysis.index_domains import (
    CONSTANT_FACTORIES, LIKE_FACTORIES, NORMALIZATION_OPERATORS, RESHAPE_OPERATORS,
    _has_symbolic_scalar, extent_expression as expression,
)
from infergen.compiler.analysis.ops import PAD

AFFINE_COEFFICIENTS = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
_BLOCK_SIZES = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
_FILL_FACTORIES = frozenset(CONSTANT_FACTORIES - LIKE_FACTORIES)
_BUFFER_FACTORIES = frozenset(CONSTANT_FACTORIES) | frozenset(('aten.clone.default',))
_CONST_FILL_OPS = _FILL_FACTORIES | frozenset(('aten.zeros_like.default', 'aten.ones_like.default', 'aten.new_zeros.default'))
_SLICE_OPS = frozenset(('aten.slice.Tensor', 'aten.narrow'))
_SQUEEZE_OPS = frozenset(('aten.squeeze.dim', 'aten.squeeze.dims'))
_AXIS_SHIFT_OPS = _SQUEEZE_OPS | frozenset(('aten.unsqueeze.default',))
_UNIT_AXIS_MOVES = RESHAPE_OPERATORS | _AXIS_SHIFT_OPS
_SCATTER_OPS = frozenset(('aten.scatter.value', 'aten.scatter.src', 'aten.scatter.Tensor', 'aten.scatter_.value', 'aten.scatter_.src'))
_INDEX_GATHER_OPS = frozenset(('aten.index.Tensor', 'aten.gather.default', 'aten.index_select.default'))
_VALUE_PRESERVING_OPS = _AXIS_SHIFT_OPS | frozenset(('aten.select.int', 'aten.slice.Tensor'))
STEP_SCALAR_OPS = frozenset(('aten._to_copy.default', 'aten.unsqueeze.default', 'aten.squeeze.default',
                             'aten.squeeze.dim', 'aten.view.default', 'aten.reshape.default'))
_NON_STREAM_DIM_OPS = {
    'aten.cumsum.default': ('fixed-feature-prefix', 'one'), 'aten.select.int': ('fixed-feature-selection', 'one'),
    'aten.squeeze.dim': ('feature-axis-removal', 'seq'), 'aten.squeeze.dims': ('feature-axis-removal', 'seq'),
    'aten.flip.default': ('fixed-feature-flip', 'int_seq'),
}
_IDENTITY_SLICE = ((0, 9223372036854775807), (0, 9223372036854775807, 1))


def _slot(region, attr, factory=dict):
    if (store := getattr(region, attr, None)) is None:
        store = factory()
        setattr(region, attr, store)
    return store


def _linear_coeff(expr, sym):
    try:
        expanded = sympy.expand(expr)
        if expanded.is_polynomial(sym) and (poly := sympy.Poly(expanded, sym)).degree() == 1:
            c0, c1 = poly.all_coeffs()
            if c0.is_Integer and c1.is_Integer:
                return int(c0), int(c1)
    except Exception:
        pass
    return None


def _affine_extent(extent, sym):
    if extent == sym:
        return 1, 0
    if not isinstance(extent, sympy.Expr):
        return None, 0
    if isinstance(extent, (sympy.Add, sympy.Mul)) and len(extent.args) == 2:
        a, b = extent.args
        other = b if a == sym else a if b == sym else None
        if other is not None and other.is_Integer:
            val = int(other)
            if isinstance(extent, sympy.Add):
                return 1, val
            if val > 0:
                return val, 0
    if (lin := _linear_coeff(extent, sym)) is not None:
        c_v, d_v = lin
        if c_v > 0 and (d_v == 0 or c_v in AFFINE_COEFFICIENTS):
            return c_v, d_v
    if (ratio := sympy.simplify(extent / sym)).is_Integer is True and ratio > 0:
        return int(ratio), 0
    for cand in AFFINE_COEFFICIENTS:
        if (delta := sympy.simplify(extent - cand * sym)).is_Integer is True:
            return cand, int(delta)
    return None, 0


def _stream_shape(region, node):
    cache = _slot(region, '_stream_shape_cache')
    if node in cache:
        return cache[node]
    value = node.meta.get('val')
    result = None
    if isinstance(value, torch.Tensor) and value.layout == torch.strided and len(axes := region.axes(node)) == 1:
        axis = axes[0]
        coeff, offset = _affine_extent(expression(value.shape[axis]), region.symbol)
        if coeff is not None and coeff > 0 and all(isinstance(s, int) and s >= 0 for i, s in enumerate(value.shape) if i != axis):
            result = (axis, coeff, offset, _head(region, node))
    cache[node] = result
    return result


def _head(region, node):
    args = node.args
    if str(node.target) not in _SLICE_OPS or len(args) < 3 or not isinstance(args[0], Node) or type(args[2]) is not int or args[2] <= 0:
        return 0
    source = args[0]
    parent = _stream_shape(region, source)
    if parent is None or parent[1] != 1 or not parent[2]:
        return 0
    sname = str(source.target)
    sargs = source.args
    if sname == 'aten.cat.default' and sargs and isinstance(sargs[0], (list, tuple)):
        parts = [p for p in sargs[0] if isinstance(p, Node)]
        trail = len(parts) == 2 and parts[1].meta.get('val') is not None and str(parts[1].target) in _CONST_FILL_OPS
    elif sname in PAD:
        pads = tuple(region.pad_pairs(source))
        trail = bool(pads) and pads[-1][0] == 0 and pads[-1][1] > 0
    else:
        trail = False
    return parent[3] + args[2] if trail else 0


def stream_layout(region, node):
    if (known := getattr(region, 'stream_layouts', {}).get(node)) is not None:
        return known
    shape = _stream_shape(region, node)
    return (shape[0], 1, 1) if shape is not None and shape[1] == 1 and shape[2] == 0 else None


def _unit_layout(region, node):
    layout = stream_layout(region, node)
    return layout if layout is not None and layout[1:] == (1, 1) else None


def row_frontier_layout(region, node):
    shape = _stream_shape(region, node)
    return (shape[0], shape[1], shape[2]) if shape is not None and shape[1] == 1 else None


def shifted_layout(region, node):
    if (known := getattr(region, 'shifted_layouts', {}).get(node)) is not None:
        return known
    shape = _stream_shape(region, node)
    return shape if shape is not None and shape[2] else None


def stream_axis(region, node):
    return layout[0] if (layout := _unit_layout(region, node)) is not None else None


def _axis_uniform(region, node):
    return node in getattr(region, 'stream_uniform_axes', ())


def _value_uniform(region, node):
    if node in getattr(region, 'stream_uniform_values', ()):
        return True
    val = node.meta.get('val')
    return region.source_bound(node) and isinstance(val, torch.Tensor) and math.prod(val.shape) == 1


def _reshape_layout(region, source, target, source_layout, target_shape):
    s_axis, prefix, suffix = source_layout
    t_axis, coeff, t_offset, t_head = target_shape
    if t_offset or t_head:
        return None
    old = source.meta['val'].shape
    new = target.meta['val'].shape
    if _value_uniform(region, source) and sympy.simplify(math.prod(map(expression, old)) - math.prod(map(expression, new))) == 0:
        return t_axis, 1, coeff
    t_before = math.prod(new[:t_axis])
    t_after = math.prod(new[t_axis + 1:])
    factors = [(prefix, suffix)]
    if _axis_uniform(region, source):
        count = prefix * suffix
        factors += [(int(d), count // int(d)) for d in sympy.divisors(count) if d != prefix]
    for sp, ss in factors:
        before = sp * math.prod(old[:s_axis])
        after = ss * math.prod(old[s_axis + 1:])
        if t_before == 0 or t_after == 0:
            if coeff == 1 and before == t_before and after == t_after:
                return t_axis, 1, 1
        elif before % t_before == 0 and after % t_after == 0:
            p = before // t_before
            s = after // t_after
            if p > 0 and s > 0 and p * s == coeff:
                return t_axis, p, s
    return None


def _same_extent(declared, actual):
    if type(declared) is int or type(actual) is int:
        return declared == actual
    try:
        expr = expression(declared.meta.get('val') if isinstance(declared, Node) else declared)
        return expr == actual or sympy.simplify(expr - actual) == 0
    except Exception:
        return False


def _shape_argument(region, node):
    val = node.meta.get('val')
    return isinstance(val, torch.SymInt) and val.node.expr.free_symbols <= {region.symbol}


def _law(region, node, law, axis, layout, live, uniform=False, whole=False,
         shape_arguments_only=False, extra=None, store=None):
    if store:
        _slot(region, 'shifted_layouts' if store == 'shifted' else 'stream_layouts')[node] = layout
    axes_set = _slot(region, 'stream_uniform_axes', set)
    vals_set = _slot(region, 'stream_uniform_values', set)
    if uniform:
        axes_set.add(node)
    if whole:
        vals_set.add(node)
    _slot(region, 'placed_law')[node] = (law, layout)
    axes = {p.name: stream_layout(region, p) for p in live}
    return {'law': law, 'output_axis': axis, 'output_layout': layout,
            'output_axis_uniform': uniform, 'output_value_uniform': whole,
            'uniform_live_axes': [p.name for p in live if _axis_uniform(region, p)],
            'live_axes': {k: (v[0] if v is not None else None) for k, v in axes.items()}, 'live_layouts': axes,
            'quantifier': 'every legal prefix and token coordinate under ideal operator semantics',
            **(extra or {}), 'shape_arguments_only': shape_arguments_only}


def _plain_floors(declared):
    if not hasattr(declared, 'atoms'):
        return declared
    return declared.replace(lambda t: isinstance(t, sympy.Function),
                            lambda t: sympy.floor(t.args[0] / t.args[1]) if len(t.args) == 2 else sympy.floor(t.args[0]))


@_lru_cache(maxsize=4096)
def _block_frame_cached(declared, symbol):
    for block in _BLOCK_SIZES:
        residual = sympy.simplify(declared - block * sympy.floor((symbol + block - 1) / block))
        if residual.is_Integer is True:
            extra, leftover = divmod(int(residual), block)
            if leftover == 0 and extra >= 0:
                return block, extra
    return None


def block_frame(extent, symbol):
    declared = _plain_floors(expression(extent))
    if isinstance(declared, (int, float, sympy.Symbol)) or not declared.has(sympy.floor, sympy.ceiling, sympy.Mod):
        return None
    return _block_frame_cached(declared, next(iter(getattr(declared, 'free_symbols', ()) or ()), symbol))


def block_extent(extent, symbol):
    frame = block_frame(extent, symbol)
    return frame[0] if frame is not None and frame[1] == 0 else None


def _block_split(region, src, tgt, axis):
    if not isinstance(src, torch.Tensor) or not isinstance(tgt, torch.Tensor):
        return None
    padded = _plain_floors(expression(src.shape[axis]))
    for idx in range(tgt.ndim - 1):
        size = tgt.shape[idx + 1]
        block = int(size) if isinstance(size, int) else block_extent(size, region.symbol)
        if block and sympy.simplify(_plain_floors(expression(tgt.shape[idx])) * block - padded) == 0:
            if idx <= axis or all(expression(src.shape[i]) == expression(tgt.shape[i]) for i in range(axis)):
                return axis, block
    return None


def _at_capture(region, size):
    declared = expression(size)
    if isinstance(declared, int) or declared.is_Integer is True:
        return int(declared)
    if (length := getattr(region, 'max_length', None)):
        resolved = sympy.simplify(declared.subs(region.symbol, int(length)))
        if resolved.is_Integer is True and resolved >= 0:
            return int(resolved)
    if declared.has(sympy.Min) or 'Min(' in str(declared):
        return 'bounded'
    return None


def _cat_head_kept_by_window(region, node, args, available, axis):
    parent = args[0]
    if str(parent.target) != 'aten.cat.default' or not isinstance(parent.args[0], (list, tuple)):
        return None
    parts = [p for p in parent.args[0] if isinstance(p, Node)]
    val = node.meta.get('val')
    if (len(parts) < 2 or parts[0] not in available or not isinstance(val, torch.Tensor)
            or (layout := _unit_layout(region, parts[0])) is None or layout[0] != axis
            or sympy.simplify(expression(val.shape[axis]) - expression(parts[0].meta['val'].shape[axis])) != 0):
        return None
    return parts[0] if all(isinstance(b := p.meta.get('val'), torch.Tensor)
                           and _at_capture(region, b.shape[max(region.axes(p) or (0,))]) is not None for p in parts[1:]) else None


def _static_row(region, node, available):
    val = node.meta.get('val')
    if (not isinstance(val, torch.Tensor) or not val.shape or region.axes(node)
            or any(type(s) is not int for s in val.shape)
            or _has_symbolic_scalar(node.args) or _has_symbolic_scalar(node.kwargs)):
        return None
    for p in node.all_input_nodes:
        pv = p.meta.get('val')
        if isinstance(pv, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return None
        if not isinstance(pv, torch.Tensor):
            if not region.source_bound(p):
                return None
        elif (region.axes(p) or any(type(s) is not int for s in pv.shape)
              or not (region.source_bound(p) or p in getattr(region, 'constant_values', ())
                      or (getattr(region, 'placed_law', {}).get(p) or ('',))[0] in ('static-row', 'first-row-constant', 'settled-window'))):
            return None
    return _law(region, node, 'static-row', 0, (0, 0, 1), [p for p in node.all_input_nodes if p in available], True, True)
