import math
import operator

import sympy
import torch
from torch.fx import Node

from infergen.compiler.analysis.index_domains import (
    CONSTANT_FACTORIES, LIKE_FACTORIES, NORMALIZATION_OPERATORS, RESHAPE_OPERATORS,
    extent_expression as expression,
    normalization_dimensions, pure_pointwise, validate_value_contract,
)
from infergen.compiler.analysis.ops import (
    AXIS_SOFTMAX, FUSED_MATRIX, MATRIX, PAD, PARTITION, PERMUTE, POINTWISE,
    PROJECTION, REDUCE, StreamRuleRegistry, map_tree, projection_arguments, projection_selection, schema_args,
)
from infergen.compiler.analysis.stream_layout import (
    AFFINE_COEFFICIENTS, STEP_SCALAR_OPS, _AXIS_SHIFT_OPS, _BLOCK_SIZES, _BUFFER_FACTORIES,
    _CONST_FILL_OPS, _FILL_FACTORIES, _IDENTITY_SLICE, _INDEX_GATHER_OPS, _NON_STREAM_DIM_OPS,
    _SCATTER_OPS, _SLICE_OPS, _SQUEEZE_OPS, _UNIT_AXIS_MOVES, _VALUE_PRESERVING_OPS,
    _affine_extent, _at_capture, _axis_uniform, _block_frame_cached, _block_split,
    _cat_head_kept_by_window, _head, _law, _linear_coeff, _plain_floors, _reshape_layout,
    _same_extent, _shape_argument, _slot, _static_row, _stream_shape, _unit_layout,
    _value_uniform, block_extent, block_frame, row_frontier_layout, shifted_layout,
    stream_axis, stream_layout,
)

def _getitem_rule(region, node, available, axis, coefficient):
    is_proj = projection_selection(node) is not None
    if is_proj:
        source, selected, count = region.tuple_projection(node)
        squeeze = False
    else:
        if not node.args or not isinstance(node.args[0], Node) or str(node.args[0].target) not in PARTITION:
            return None
        source, selected, start, end, squeeze = region.partition(node)
    if (source not in available and not region.source_bound(source)) or (s_layout := stream_layout(region, source)) is None:
        return None
    s_axis, prefix, suffix = s_layout
    if selected == s_axis or prefix != 1 or suffix != coefficient or s_axis - int(squeeze and selected < s_axis) != axis:
        return None
    if is_proj:
        opts = projection_arguments(node.args[0])[1]
        law_name = 'static-feature-tuple-projection'
        extra = {'source': source.name, 'projected_axis': selected, 'width': count,
                 'largest': opts.get('largest', True), 'sorted': opts.get('sorted', True), 'stacked_rows': coefficient}
    else:
        law_name = 'fixed-feature-partition-squeeze' if squeeze else 'fixed-feature-partition'
        extra = {'source': source.name, 'source_axis': selected, 'start': start, 'end': end, 'stacked_rows': coefficient}
    return _law(region, node, law_name, axis, (axis, 1, coefficient), [source] if source in available else [],
                _axis_uniform(region, source), _value_uniform(region, source), extra=extra, store='stream')

def _shifted_producer(region, node, available, axis, coefficient, offset):
    name, args = str(node.target), node.args
    if name == 'aten.cat.default' and args and isinstance(args[0], (list, tuple)):
        parts = [p for p in args[0] if isinstance(p, Node)]
        if len(parts) == 2 and region.dim(args[1] if len(args) > 1 else 0, node.meta['val'].ndim) == axis:
            for block, stream in ((parts[0], parts[1]), (parts[1], parts[0])):
                val = block.meta.get('val')
                if (_unit_layout(region, stream) is not None and stream in available and isinstance(val, torch.Tensor)
                        and all(isinstance(e, int) for e in val.shape) and val.shape[axis] == offset
                        and (region.source_bound(block) or str(block.target) in _CONST_FILL_OPS)):
                    return 'shifted-append'
    elif name in _SLICE_OPS and len(args) >= 3 and isinstance(args[0], Node) and args[0] in available:
        parent = shifted_layout(region, args[0])
        if parent is not None and type(args[2]) is int and args[2] > 0 and parent[1:] == (coefficient, offset):
            _slot(region, 'shifted_layouts')[node] = (axis, coefficient, offset, parent[3] + args[2])
            return 'shifted-head-cut'
    elif name in PAD and args and isinstance(args[0], Node) and args[0] in available and _unit_layout(region, args[0]) is not None:
        before, after = tuple(region.pad_pairs(node))[axis]
        if before + after == offset and region.source_bound((args[1:], node.kwargs)):
            return 'shifted-pad'
    return None

def _shifted_rule(region, node, available, axis, coefficient, offset):
    name, args = str(node.target), node.args
    src = args[0] if args and isinstance(args[0], Node) and args[0] in available else None
    parent = shifted_layout(region, src) if src is not None else None
    if parent is not None and parent[1:3] == (coefficient, offset):
        if name in PERMUTE:
            try:
                order = region.permutation(node)
            except Exception:
                order = ()
            if parent[0] < len(order) and (moved := order[parent[0]]) != parent[0]:
                return _law(region, node, 'shifted-permute', moved, (moved, coefficient, offset), [src], store='shifted')
        if name in _UNIT_AXIS_MOVES and parent[0] < len(old_shape := tuple(expression(e) for e in src.meta['val'].shape)):
            grown = old_shape[parent[0]]
            lands = [i for i, e in enumerate(expression(x) for x in node.meta['val'].shape) if sympy.simplify(e - grown) == 0]
            if len(lands) == 1:
                return _law(region, node, 'shifted-unit-move', lands[0], (lands[0], coefficient, offset), [src], store='shifted')
    if (produced := _shifted_producer(region, node, available, axis, coefficient, offset)) is not None:
        return _law(region, node, produced, axis, (axis, coefficient, offset), [p for p in node.all_input_nodes if p in available], store='shifted')
    if name in _FILL_FACTORIES and region.source_bound((args[1:], node.kwargs)):
        return _law(region, node, 'fixed-fill-over-shifted-domain', axis, (axis, coefficient, offset), [], shape_arguments_only=True, store='shifted')
    carriers, plain = [], []
    for p in node.all_input_nodes:
        if not isinstance(p, Node) or p in getattr(region, 'stream_uniform_axes', ()):
            continue
        if (shape := _stream_shape(region, p)) is None:
            val = p.meta.get('val')
            if (isinstance(val, torch.Tensor) and all(isinstance(e, int) for e in val.shape)) or region.source_bound(p):
                continue
            return None
        (carriers if shape[1:3] == (coefficient, offset) else plain if shape[2] == 0 else []).append(p)
    if not carriers or plain:
        return None
    layouts = _slot(region, 'stream_layouts')
    saved = {p: layouts.get(p) for p in carriers}
    for p in carriers:
        layouts[p] = (axis, 1, coefficient)
    try:
        region._shifted_plain = True
        law = local_rule(region, node, available)
    finally:
        region._shifted_plain = False
        for p, prev in saved.items():
            layouts.pop(p, None) if prev is None else layouts.__setitem__(p, prev)
    if law is not None:
        _slot(region, 'shifted_layouts')[node] = (axis, coefficient, offset)
    return law

def step_scalar_rule(region, node, available):
    if str(node.target) not in STEP_SCALAR_OPS:
        return None
    shape, parents = node.meta['val'].shape, list(node.all_input_nodes)
    if (not all(isinstance(s, int) for s in shape) or math.prod(int(s) for s in shape) > 1
            or not parents or any(p not in available for p in parents)
            or any(stream_axis(region, p) is not None or bool(region.axes(p))
                   or any(type(s) is not int for s in p.meta['val'].shape)
                   for p in parents if isinstance(p.meta.get('val'), torch.Tensor))):
        return None
    return {'shape': tuple(int(s) for s in shape), 'target': str(node.target)}

def _emit_block_law(region, node, src, law_name, ax, extra=None, live=None, uniform=False):
    return 'law', _law(
        region, node, law_name, ax, (ax, 1, 1),
        [src] if live is None else live, uniform, False, extra=extra, store='stream',
    )


def _block_first_row_rule(region, node, src, unit, args):
    if (len(args) < 4 or type(args[1]) is not int or type(args[2]) is not int
            or type(args[3]) is not int or args[2] != 0 or args[3] != 1
            or not _value_uniform(region, src)):
        return None
    prank = src.meta['val'].ndim
    if -prank <= args[1] < prank and args[1] % prank == unit[0]:
        return 'law', _law(region, node, 'first-row-constant', unit[0], (unit[0], 0, 1), [src], True, True)
    return None


def _block_reshape_rule(region, node, src, unit):
    val = node.meta.get('val')
    if (split := _block_split(region, src.meta.get('val'), val, unit[0])) is not None:
        return _emit_block_law(region, node, src, 'block-split', split[0], {'block': split[1]})
    if isinstance(val, torch.Tensor):
        merged = next((i for i, s in enumerate(val.shape) if not isinstance(s, int) and block_extent(s, region.symbol)), None)
        if merged is not None:
            return _emit_block_law(region, node, src, 'block-merge', merged)
    return None


def _block_permute_rule(region, node, src, unit):
    try:
        order = region.permutation(node)
    except Exception:
        order = ()
    if unit[0] in order:
        return _emit_block_law(region, node, src, 'block-permute', order.index(unit[0]))
    return None


def _block_pointwise_rule(region, node, src, available):
    carriers = []
    others = []
    for p in node.all_input_nodes:
        if not isinstance(p, Node):
            continue
        if p not in available and not (region.source_bound(p) or _value_uniform(region, p)):
            return None
        layout = stream_layout(region, p) if p in available else None
        (carriers if layout is not None else others).append((p, layout))
    if not carriers:
        return None
    shared = carriers[0][1]
    if shared[1:] != (1, 1) or not all(l == shared for _, l in carriers):
        return None
    is_block_carrier = (
        block_extent(node.meta['val'].shape[shared[0]], region.symbol) is not None
        or any(str(region.placed_law.get(p, ('',))[0]).startswith('block-') for p, _ in carriers)
    )
    if not is_block_carrier:
        return None
    c_axis = shared[0]
    ref = expression(carriers[0][0].meta['val'].shape[c_axis])
    out_ndim = node.meta['val'].ndim
    if not all(isinstance(v := p.meta.get('val'), torch.Tensor) and v.ndim == out_ndim and expression(v.shape[c_axis]) in (1, ref) for p, _ in others):
        return None
    live = [p for p in node.all_input_nodes if isinstance(p, Node) and p in available]
    return _emit_block_law(region, node, src, 'block-pointwise', c_axis, live=live, uniform=_axis_uniform(region, node))


def _block_reduce_rule(region, node, src, unit, args):
    reduced = args[1] if len(args) > 1 else []
    items = reduced if isinstance(reduced, (list, tuple)) else [reduced]
    dims = [region.dim(item, src.meta['val'].ndim) for item in items if isinstance(item, int)]
    if dims and unit[0] not in dims and block_extent(node.meta['val'].shape[unit[0]], region.symbol):
        return _emit_block_law(region, node, src, 'block-reduce', unit[0])
    return None


def _block_axis_shift_rule(region, node, src, unit, name, args):
    dims = list(args[1]) if isinstance(args[1], (list, tuple)) else [args[1]]
    if not all(isinstance(d, int) for d in dims):
        return None
    rank = node.meta['val'].ndim
    if name == 'aten.unsqueeze.default':
        shift_dim = dims[0] if dims[0] >= 0 else dims[0] + rank
        moved = unit[0] + int(shift_dim <= unit[0])
    else:
        src_ndim = src.meta['val'].ndim
        dropped = [d if d >= 0 else d + src_ndim for d in dims]
        moved = None if unit[0] in dropped else unit[0] - sum(1 for d in dropped if d < unit[0])
    if moved is not None and moved < rank and block_extent(node.meta['val'].shape[moved], region.symbol):
        return _emit_block_law(region, node, src, 'block-axis-shift', moved)
    return None


def _block_or_static_rule(region, node, available):
    name = str(node.target)
    args = node.args
    src = args[0] if args and isinstance(args[0], Node) and args[0] in available else None
    unit = _unit_layout(region, src) if src is not None else None
    result = None
    if unit is not None:
        if name in _SLICE_OPS:
            result = _block_first_row_rule(region, node, src, unit, args)
        elif name in RESHAPE_OPERATORS:
            result = _block_reshape_rule(region, node, src, unit)
        elif name in PERMUTE:
            result = _block_permute_rule(region, node, src, unit)
        elif name in REDUCE:
            result = _block_reduce_rule(region, node, src, unit, args)
        elif name in _AXIS_SHIFT_OPS and len(args) >= 2:
            result = _block_axis_shift_rule(region, node, src, unit, name, args)
        elif name in PAD:
            found = next(((b, i) for i, s in enumerate(node.meta.get('val').shape) if (b := block_extent(s, region.symbol))), None)
            if found is not None and unit[0] == found[1]:
                result = _emit_block_law(region, node, src, 'block-tail-pad', found[1], {'block': found[0]})
    if result is not None:
        return result
    if (name in POINTWISE or pure_pointwise(node)) and args:
        if (pw := _block_pointwise_rule(region, node, src, available)) is not None:
            return pw
    if (static_row := _static_row(region, node, available)) is not None:
        return 'law', static_row
    return ('pad_shape', (unit[0], 1, 0, 0)) if name in PAD and unit is not None else ('none', None)

def _slice_pre_rule(region, node, available, output_shape, axis, coefficient, head):
    args = node.args
    if len(args) < 3 or not isinstance(args[0], Node):
        return False, None
    source, start = args[0], args[2]
    end, step, in_avail = (args[3] if len(args) > 3 else None), (args[4] if len(args) > 4 else None), source in available
    if in_avail:
        if type(start) is int and step in (None, 1):
            same_end = end is None or (type(step) is not int and start == 0 and _same_extent(end, expression(source.meta['val'].shape[axis])))
            if start == 0 and same_end and (layout := stream_layout(region, source)) is not None:
                return True, _law(region, node, 'full-window', axis, layout, [source])
            cut, result = shifted_layout(region, source), _stream_shape(region, node)
            if cut is not None and cut[2] > 0 and start == cut[2] and result is not None and result[2] == 0 and result[1] == cut[1]:
                return True, _law(region, node, 'shifted-cut-to-plain', result[0], (result[0], 1, cut[1]), [source], store='stream')
        if head and (parent := shifted_layout(region, source)) is not None and parent[1] == coefficient and start <= parent[2]:
            return True, _law(region, node, 'head-cut-window', axis, (axis, 1, 1), [source])
    if type(start) is int and start == 0:
        if len(args) >= 4:
            if (kept := _cat_head_kept_by_window(region, node, args, available, axis)) is not None:
                return True, _law(region, node, 'window-keeps-the-stream', axis, (axis, 1, 1), [kept])
            if in_avail and stream_layout(region, source) is None and getattr(region, 'placed_law', {}).get(source) is not None:
                clamped = any(getattr(a, 'is_Integer', False) is True for s in getattr(source.meta.get('val'), 'shape', ())
                              for t in getattr(expression(s), 'atoms', lambda *_: ())(sympy.Min) for a in t.args)
                return True, (_law(region, node, 'settled-window', axis, (axis, 0, 1), [source], True, True)
                              if region.placed_law[source][0] == 'static-row' and not clamped else None)
        if output_shape[1:3] == (1, 0) and (layout := _unit_layout(region, source)) is not None and layout[0] == axis:
            if (frame := block_frame(source.meta['val'].shape[axis], region.symbol)) is not None and frame[0]:
                region.block_prefixes = {**getattr(region, 'block_prefixes', {}), node: frame[0]}
                return True, _law(region, node, 'block-prefix', axis, layout, [source], extra={'block': frame[0]}, store='stream')
    return False, None

def _uniformity(region, node, name, args, available, live, axis, rank):
    if name in CONSTANT_FACTORIES:
        return True, True
    if name == 'aten.expand.default':
        src, whole = args[0], _value_uniform(region, args[0])
        if src in available:
            return _axis_uniform(region, src), whole
        s_axis = axis - rank + src.meta['val'].ndim
        return (s_axis < 0 or src.meta['val'].shape[s_axis] == 1), whole
    if name in RESHAPE_OPERATORS:
        src = args[0]
        whole, old_axis, old, new = _value_uniform(region, src), stream_layout(region, src)[0], src.meta['val'].shape, node.meta['val'].shape
        return (whole or (_axis_uniform(region, src) and math.prod(old[:old_axis]) == math.prod(new[:axis]) and math.prod(old[old_axis + 1:]) == math.prod(new[axis + 1:]))), whole
    if name == 'aten.type_as.default':
        return _axis_uniform(region, args[0]), _value_uniform(region, args[0])
    if name in PAD:
        return _axis_uniform(region, args[0]), (all(p == (0, 0) for p in region.pad_pairs(node)) and _value_uniform(region, args[0]))
    if name in _SCATTER_OPS:
        return False, False
    uniform = all(_axis_uniform(region, p) for p in live)
    if name in POINTWISE or pure_pointwise(node):
        return uniform, all(_value_uniform(region, p) for p in node.all_input_nodes if isinstance(p.meta.get('val'), torch.Tensor))
    return uniform, (_value_uniform(region, args[0]) if name in PERMUTE or name in _VALUE_PRESERVING_OPS else False)

STREAM_RULE_REGISTRY = StreamRuleRegistry()

@STREAM_RULE_REGISTRY.register('index_gather', lambda c: c['name'] in _INDEX_GATHER_OPS)
def _index_gather_rule(c):
    region, node, name, args, available, axis = c['region'], c['node'], c['name'], c['args'], c['available'], c['axis']
    if name == 'aten.index.Tensor':
        table, named = args[0], [item for item in args[1] if item is not None]
        complete = len(named) == len(args[1])
    else:
        table, named, complete = args[0], [args[2]], type(args[1]) is int
    idx_layout = stream_layout(region, named[0]) if named else None
    same_idx = (bool(named) and complete and all(item in available for item in named)
                and idx_layout is not None and idx_layout[0] == axis and all(stream_layout(region, item) == idx_layout for item in named))
    t_axis = stream_axis(region, table)
    if same_idx and t_axis is None and not region.axes(table) and all(type(s) is int for s in table.meta['val'].shape) and region.source_bound(table):
        return 'static-table-row-gather', idx_layout
    if same_idx and table in available and t_axis is not None:
        gathered = (dim if type(dim := args[1] if len(args) > 1 else node.kwargs.get('dim', 0)) is int else None
                    if name in ('aten.gather.default', 'aten.index_select.default')
                    else args[1].index(named[0]) if len(named) == 1 == len(args[1]) else None)
        if gathered is not None and (gdim := region.dim(gathered, table.meta['val'].ndim)) != t_axis and gdim not in region.axes(table) and type(table.meta['val'].shape[gdim]) is int:
            return 'row-local-static-axis-gather', idx_layout
    if name == 'aten.index.Tensor' and len(named) == 1 and region.source_bound(named[0]) and all(s == 1 for s in named[0].meta['val'].shape) and t_axis is not None:
        if (slot := args[1].index(named[0])) != t_axis and slot not in region.axes(table) and type(table.meta['val'].shape[slot]) is int:
            return 'fixed-feature-slot-select', c['inherited'](table)
    return None, None

@STREAM_RULE_REGISTRY.register('pointwise', lambda c: c['name'] in POINTWISE or pure_pointwise(c['node']))
def _sr_pointwise(c):
    validate_value_contract(c['node'])
    return ('pointwise-broadcast', layout) if (layout := c['broadcast_layout']()) is not None else None

@STREAM_RULE_REGISTRY.register('fill_factory', lambda c: c['name'] in _FILL_FACTORIES)
def _sr_fill_factory(c):
    if c['region'].source_bound((c['args'][1:], c['node'].kwargs)):
        return 'fixed-fill-over-token-domain', (c['axis'], 1, c['coefficient'])

@STREAM_RULE_REGISTRY.register('embedding', lambda c: c['name'] == 'aten.embedding.default')
def _sr_embedding(c):
    args = c['args']
    if args[1] in c['available'] and c['region'].source_bound(args[0]) and c['axis'] == stream_layout(c['region'], args[1])[0]:
        return 'immutable-index-lookup', c['inherited'](args[1])

@STREAM_RULE_REGISTRY.register('matrix', lambda c: c['name'] in MATRIX or c['name'] in FUSED_MATRIX)
def _matrix_rule(c):
    region, name, args, available, static, rank = c['region'], c['name'], c['args'], c['available'], c['static'], c['rank']
    aligned_layout = c['aligned_layout']
    left, right = args[1:3] if name in FUSED_MATRIX else args[:2]
    layout = None
    if name not in FUSED_MATRIX or left.meta['val'].ndim == right.meta['val'].ndim == (2 if name == 'aten.addmm.default' else 3):
        l_rank, r_rank = left.meta['val'].ndim, right.meta['val'].ndim
        if r_rank == 1 and region.source_bound(right) and left in available and left not in static:
            layout = c['inherited'](left) if stream_layout(region, left)[0] != l_rank - 1 else None
        elif l_rank == 1 and region.source_bound(left) and right in available and right not in static:
            layout = c['inherited'](right) if stream_layout(region, right)[0] != r_rank - 2 else None
        elif l_rank >= 2 and r_rank >= 2:
            mapped, uniform = [], []
            for side, p in enumerate((left, right)):
                if p not in available or p in static:
                    continue
                s_axis, prefix, suffix = stream_layout(region, p)
                s_rank = p.meta['val'].ndim
                uniform.append(_axis_uniform(region, p))
                mapped.append(None if s_axis == s_rank - (1 if side == 0 else 2)
                              else (rank - (2 if side == 0 else 1), prefix, suffix) if s_axis >= s_rank - 2
                              else (s_axis + rank - s_rank, prefix, suffix))
            layout = aligned_layout(mapped, uniform) if mapped else None
    if layout is not None and name in FUSED_MATRIX and not c['ignored_bias'] and args[0] in available and (bs := stream_layout(region, args[0])) is not None:
        mat_u = all(_axis_uniform(region, p) for p in (left, right) if p in available)
        layout = aligned_layout([layout, (bs[0] + rank - args[0].meta['val'].ndim, *bs[1:])], [mat_u, _axis_uniform(region, args[0])])
    return (('fixed-feature-fused-contraction' if name in FUSED_MATRIX else 'fixed-feature-contraction'), layout) if layout is not None else (None, None)

@STREAM_RULE_REGISTRY.register('reshape', lambda c: c['name'] in RESHAPE_OPERATORS)
def _sr_reshape(c):
    src = c['args'][0]
    if src in c['available'] and (layout := _reshape_layout(c['region'], src, c['node'], stream_layout(c['region'], src), c['output_shape'])) is not None:
        return 'coordinate-preserving-reshape', layout

@STREAM_RULE_REGISTRY.register('expand', lambda c: c['name'] == 'aten.expand.default')
def _sr_expand(c):
    if (c['args'][0] in c['available'] or c['region'].source_bound(c['args'][0])) and (layout := c['broadcast_layout']()) is not None:
        return 'feature-broadcast', layout

@STREAM_RULE_REGISTRY.register('repeat', lambda c: c['name'] == 'aten.repeat.default')
def _sr_repeat(c):
    args, node, region = c['args'], c['node'], c['region']
    repeats, s_rank = (args[1] if len(args) > 1 else node.kwargs.get('repeats')), args[0].meta['val'].ndim
    if args[0] in c['available'] and isinstance(repeats, (list, tuple)) and len(repeats) >= s_rank and all(type(f) is int and f >= 0 for f in repeats):
        s_layout = stream_layout(region, args[0])
        factor = repeats[s_layout[0] + len(repeats) - s_rank]
        if factor == 1:
            return 'fixed-feature-repeat', c['inherited'](args[0])
        if s_layout[1:] == (1, 1) and factor > 1:
            return 'stream-lane-repeat', (c['axis'], factor, 1)

@STREAM_RULE_REGISTRY.register('copy', lambda c: c['name'] == 'aten.copy.default')
def _sr_copy(c):
    if c['args'][1] in c['available'] and c['node'].meta['val'].shape == c['args'][1].meta['val'].shape:
        return 'metadata-directed-copy-of-source-row', c['inherited'](c['args'][1])

@STREAM_RULE_REGISTRY.register('join', lambda c: c['name'] in ('aten.cat.default', 'aten.stack.default'))
def _join_rule(c):
    region, name, args, available, axis, rank = c['region'], c['name'], c['args'], c['available'], c['axis'], c['rank']
    selected = region.dim(args[1] if len(args) > 1 else 0, rank)
    empty_still = all(region.source_bound(p) and selected < len(p.meta['val'].shape)
                      and type(p.meta['val'].shape[selected]) is int and p.meta['val'].shape[selected] == 0
                      for p in args[0] if p not in available)
    live = [p for p in args[0] if p in available]
    if not (live and empty_still) or any(stream_layout(region, p) is None for p in live):
        return None, None, live
    old_axes = [stream_layout(region, p)[0] for p in live]
    law = ('fixed-feature-concatenation' if name == 'aten.cat.default' and all(o == axis != selected for o in old_axes)
           else 'stream-append-onto-empty' if name == 'aten.cat.default' and len(live) == 1 and old_axes[0] == axis == selected
           else 'fixed-feature-stack' if name == 'aten.stack.default' and all(axis == o + int(selected <= o) for o in old_axes) else None)
    return law, c['aligned_layout']([(axis, *stream_layout(region, p)[1:]) for p in live], [_axis_uniform(region, p) for p in live]), live

def _single_source_write_law(region, node, src, name, args, available, s_layout, s_axis, s_rank):
    if name == 'aten.index_put.default':
        indices = args[1] if len(args) > 1 else ()
        values = args[2] if len(args) > 2 else None
        cond = indices[0] if isinstance(indices, (list, tuple)) and len(indices) == 1 else None
        if (isinstance(cond, Node) and cond.meta['val'].dtype == torch.bool and cond in available
                and stream_layout(region, cond) == s_layout and not node.kwargs.get('accumulate', False)
                and isinstance(values, Node) and region.source_bound(values) and values.meta['val'].ndim == 0):
            return 'masked-constant-fill'
        return None
    dim = args[1] if len(args) > 1 else node.kwargs.get('dim', 0)
    index = args[2] if len(args) > 2 else None
    sname = str(src.target) if src.op == 'call_function' else ''
    fresh = sname in _BUFFER_FACTORIES and (sname != 'aten.clone.default' or src.args[0] in available or region.source_bound(src.args[0]))
    if fresh and isinstance(index, Node) and index in available and stream_layout(region, index) == s_layout and type(dim) is int and region.dim(dim, s_rank) != s_axis:
        return 'row-local-fresh-buffer-write'
    return None


def _single_source_feature_law(region, node, src, name, args, s_axis, s_rank):
    if name in LIKE_FACTORIES:
        return 'fixed-fill-over-like-domain' if region.source_bound((args[1:], node.kwargs)) else None
    if name == 'aten.linear.default':
        return 'fixed-feature-contraction' if region.source_bound(args[1:]) and s_axis != s_rank - 1 else None
    if name in NORMALIZATION_OPERATORS:
        norm_dims = normalization_dimensions(tuple(map(expression, src.meta['val'].shape)), args[1])
        return 'fixed-feature-normalization' if region.source_bound(args[1:]) and s_axis not in norm_dims else None
    if name in REDUCE or name in AXIS_SOFTMAX or torch.Tag.reduction in node.target.tags:
        raw_dims = schema_args(node).get('dim')
        dim_seq = (raw_dims,) if isinstance(raw_dims, int) else (raw_dims or range(s_rank))
        dims = tuple(region.dim(d, s_rank) for d in dim_seq)
        return 'fixed-feature-reduction' if s_axis not in dims else None
    if name in _NON_STREAM_DIM_OPS:
        law_name, mode = _NON_STREAM_DIM_OPS[name]
        if mode == 'one':
            ok = region.dim(args[1], s_rank) != s_axis
        elif mode == 'seq':
            dim_seq = (args[1],) if isinstance(args[1], int) else args[1]
            ok = all(region.dim(d, s_rank) != s_axis for d in dim_seq)
        else:
            ok = isinstance(args[1], (tuple, list)) and all(type(d) is int and region.dim(d, s_rank) != s_axis for d in args[1])
        return law_name if ok else None
    return None


def _single_source_structural_law(region, node, name, args, available, s_layout, s_axis, s_rank, axis, rank):
    if name in PERMUTE:
        return 'coordinate-permutation' if region.permutation(node)[axis] == s_axis else None
    if name == 'aten.slice_scatter.default':
        return 'same-coordinate-slice-write' if args[1] in available and stream_layout(region, args[1]) == s_layout else None
    if name == 'aten.unsqueeze.default':
        return 'feature-axis-insertion' if axis == s_axis + int(region.dim(args[1], rank) <= s_axis) else None
    if name == 'aten.slice.Tensor':
        return 'fixed-feature-or-identity-slice' if region.dim(args[1], s_rank) != s_axis or tuple(args[2:]) in _IDENTITY_SLICE else None
    if name in PAD:
        return 'fixed-feature-padding' if s_axis == axis and region.source_bound((args[2:], node.kwargs)) and region.pad_pairs(node)[axis] == (0, 0) else None
    return None


@STREAM_RULE_REGISTRY.register('single_source', lambda _c: True)
def _single_source_law(c):
    region = c['region']
    node = c['node']
    name = c['name']
    args = c['args']
    available = c['available']
    axis = c['axis']
    rank = c['rank']
    if not args or not isinstance(args[0], Node) or args[0] not in available or (s_layout := stream_layout(region, args[0])) is None:
        return None
    src = args[0]
    s_axis = s_layout[0]
    s_rank = src.meta['val'].ndim
    if name == 'aten.type_as.default':
        law = 'metadata-directed-cast-of-current-row'
    elif name == 'aten.index_put.default' or name in _SCATTER_OPS:
        law = _single_source_write_law(region, node, src, name, args, available, s_layout, s_axis, s_rank)
    else:
        law = _single_source_feature_law(region, node, src, name, args, s_axis, s_rank)
        if law is None:
            law = _single_source_structural_law(region, node, name, args, available, s_layout, s_axis, s_rank, axis, rank)
    return (law, c['inherited'](src)) if law is not None else None


def local_rule(region, node, available):
    output_shape, name, args = _stream_shape(region, node), str(node.target), node.args
    if output_shape is None:
        kind, payload = _block_or_static_rule(region, node, available)
        if kind != 'pad_shape':
            return payload if kind == 'law' else None
        output_shape = payload
    axis, coefficient, offset, head = output_shape
    if offset:
        if not getattr(region, '_shifted_plain', False):
            return _shifted_rule(region, node, available, axis, coefficient, offset)
        offset = 0
    if name in _SLICE_OPS:
        matched, record = _slice_pre_rule(region, node, available, output_shape, axis, coefficient, head)
        if matched:
            return record
    if node.target is operator.getitem:
        return _getitem_rule(region, node, available, axis, coefficient)
    shape_operator = name in RESHAPE_OPERATORS or name == 'aten.expand.default' or name in _FILL_FACTORIES
    shape_nodes = set()
    map_tree(args[0] if name in _FILL_FACTORIES else args[1:] if shape_operator else (), lambda item: shape_nodes.add(item) or item)
    for p in node.all_input_nodes:
        if (p not in available and not region.source_bound(p) and not (p in shape_nodes and _shape_argument(region, p))
                and not (isinstance(pv := p.meta.get('val'), (tuple, list)) and bool(pv)
                         and (str(p.target) in PARTITION or str(p.target) in PROJECTION)
                         and all(i in available or region.source_bound(i) for i in p.all_input_nodes))):
            return None
    live = [p for p in node.all_input_nodes if p in available]
    static = [p for p in live if isinstance(p.meta.get('val'), torch.Tensor) and all(isinstance(e, int) for e in p.meta['val'].shape)]
    if ((not live and name not in _FILL_FACTORIES and name != 'aten.expand.default')
            or any(stream_layout(region, p) is None for p in live if p not in static)):
        return None
    rank, ignored_bias = node.meta['val'].ndim, False
    if name in FUSED_MATRIX:
        beta = node.kwargs.get('beta', 1)
        ignored_bias = isinstance(beta, (int, float, complex)) and beta == 0
        if ignored_bias and args[0] not in args[1:]:
            live = [p for p in live if p is not args[0]]

    def aligned_layout(mapped, uniform=None):
        if not mapped:
            return axis, 1, coefficient
        uniform = [False] * len(mapped) if uniform is None else uniform
        first = next((c for c, f in zip(mapped, uniform) if not f), mapped[0])
        return first if first is not None and all(c is not None and c[0] == axis and c[1] * c[2] == coefficient and (f or c == first) for c, f in zip(mapped, uniform)) else None

    inherited = lambda parent: aligned_layout([(axis, *stream_layout(region, parent)[1:])])
    def broadcast_layout():
        carriers = [p for p in live if p not in static]
        return aligned_layout([(stream_layout(region, p)[0] + rank - p.meta['val'].ndim, *stream_layout(region, p)[1:]) for p in carriers],
                              [_axis_uniform(region, p) for p in carriers])

    law, layout, live = STREAM_RULE_REGISTRY.dispatch(dict(
        region=region, node=node, name=name, args=args, available=available, live=live, static=static,
        axis=axis, coefficient=coefficient, rank=rank, output_shape=output_shape, ignored_bias=ignored_bias,
        aligned_layout=aligned_layout, inherited=inherited, broadcast_layout=broadcast_layout,
    ))
    if law is None or layout is None:
        return None
    uniform, whole = _uniformity(region, node, name, args, available, live, axis, rank)
    return _law(region, node, law, axis, layout, live, uniform, whole, shape_operator,
                {'ignored_bias_value': ignored_bias} if name in FUSED_MATRIX else None, store='stream')

def compile_shape_arg(region, node):
    cache = _slot(region, '_compiled_shape_args')
    if node in cache:
        return cache[node]
    if not _shape_argument(region, node):
        cache[node] = None
        return None
    expr = node.meta['val'].node.expr
    if (shifted := _stream_shape(region, node)) is not None and shifted[2]:
        expr = sympy.simplify(expr - shifted[2])
    v1 = sympy.simplify(expr.subs(region.symbol, 1))
    if not v1.is_Integer:
        raise ValueError('Local layout shape is not a concrete integer')
    v0 = sympy.simplify(expr.subs(region.symbol, 0))
    if v0.is_Integer and sympy.simplify(expr - ((v1 - v0) * region.symbol + v0)) == 0:
        a, b = int(v1 - v0), int(v0)
        res = (a, b) if a != 0 else b
    else:
        res = ('fn', sympy.lambdify(region.symbol, expr, 'math'), int(v1))
    cache[node] = res
    return res

def local_arguments(region, node, get, chunk=1):
    op_names = _slot(region, '_op_names')
    if (name := op_names.get(node)) is None:
        name = op_names[node] = str(node.target)
    if name not in RESHAPE_OPERATORS and name != 'aten.expand.default' and name not in _FILL_FACTORIES:
        return map_tree(node.args, get), map_tree(node.kwargs, get)

    def shape(n):
        compiled = compile_shape_arg(region, n)
        if compiled is None:
            return get(n)
        if type(compiled) is int:
            return compiled
        if type(compiled) is tuple and len(compiled) == 2:
            return compiled[0] * chunk + compiled[1]
        return compiled[2] if chunk == 1 else int(compiled[1](chunk))

    if name in _FILL_FACTORIES:
        return (map_tree(node.args[0], shape), *map_tree(node.args[1:], get)), map_tree(node.kwargs, get)
    return (get(node.args[0]), *map_tree(node.args[1:], shape)), map_tree(node.kwargs, shape)
