"""Layout axes, folded history roots, causal mixtures, and subgraph signatures."""
from itertools import combinations
import math
import sympy
import torch
from torch.fx import Interpreter, Node

from infergen.compiler.capture.algebra_core import Unsupported
from infergen.compiler.analysis.index_domains import RESHAPE_OPERATORS, extent_expression, factory_fill
from infergen.compiler.region import FACTORY, MATRIX, PERMUTE, RANGE
from infergen.compiler.analysis.stream_rules import (
    _reshape_layout,
    _stream_shape,
    local_rule,
    stream_axis,
    stream_layout,
)

from infergen.compiler.history.analysis import (
    _COPY_ALIAS,
    _DTYPE_CAST,
    _NOT_OPS,
    EXCLUSION_RESHAPE,
    _EVAL_ALLOWED,
    _EVAL_BENIGN,
    _need,
    _tval,
    _all_square_slices,
    exclusion_threshold,
    _coordinate_operand,
    _nonnegative_coordinates,
    _data_index_origin,
)

def layout_axes(node, axes):
    if not isinstance(node, Node) or not isinstance(axes, tuple) or len(axes) != 2 or not isinstance(node.args[0], Node):
        return None
    name, operand = str(node.target), node.args[0]
    rank, op_sh = node.meta['val'].ndim, tuple(operand.meta['val'].shape)
    if name == 'aten.expand.default' and tuple(map(str, op_sh)) == tuple(map(str, node.meta['val'].shape)):
        return axes
    if name in RESHAPE_OPERATORS or name == 'aten._unsafe_view.default':
        target, drops = tuple(node.meta['val'].shape), len(op_sh) - rank
        big, small = (target, op_sh) if drops < 0 else (op_sh, target)
        ones = [i for i, sz in enumerate(big) if sz == 1]
        if abs(drops) > len(ones):
            return None
        for choice in combinations(ones, abs(drops)):
            kept = [i for i in range(len(big)) if i not in choice]
            if tuple(big[i] for i in kept) != small:
                continue
            if drops < 0:
                return tuple(kept.index(ax) + sum(1 for s in choice if s < kept.index(ax))
                             if ax in kept else None for ax in axes)
            moved = tuple(kept.index(ax) if ax in kept else None for ax in axes)
            if all(ax is not None for ax in moved):
                return moved
        return None
    if name == 'aten.permute.default':
        dims = tuple(node.args[1])
        return tuple(dims.index(ax) for ax in axes) if len(dims) == rank and sorted(dims) == list(range(rank)) else None
    if name == 'aten.transpose.int':
        a, b = node.args[1] % rank, node.args[2] % rank
        return tuple({a: b, b: a}.get(ax, ax) for ax in axes)
    if name == 'aten.unsqueeze.default':
        dim = node.args[1] % (rank + 1)
        return None if dim in axes else tuple(ax + int(ax >= dim) for ax in axes)
    if name in ('aten.type_as.default', 'aten._to_copy.default', 'aten.to.dtype'):
        return axes
    if name in ('aten.squeeze.dims', 'aten.squeeze.default'):
        dims = node.args[1] if len(node.args) > 1 else ()
        dims = (dims,) if isinstance(dims, int) else dims
        if not dims:
            return None
        dims = tuple(int(d) % rank for d in dims)
        return None if any(ax in dims for ax in axes) else tuple(ax - sum(1 for d in dims if d < ax) for ax in axes)
    return None

def _zero_start_slice(node):
    return len(node.args) >= 4 and type(node.args[1]) is int and type(node.args[2]) is int and node.args[2] == 0

def _constant_tensor(region, node):
    cursor = node
    while isinstance(cursor, Node):
        if str(cursor.target) == 'aten.slice.Tensor':
            if not _zero_start_slice(cursor):
                return None
            cursor = cursor.args[0]
        elif cursor.op == 'placeholder':
            val = region.parameters.get(cursor.name)
            return val if isinstance(val, torch.Tensor) else None
        else:
            return None
    return None

def _constant_bool_mask(region, node):
    invert, cursor = False, node
    passthrough = set(_COPY_ALIAS) | set(_DTYPE_CAST) | EXCLUSION_RESHAPE | {
        'aten.unsqueeze.default', 'aten.squeeze.dims', 'aten.squeeze.default'}
    while isinstance(cursor, Node):
        name = str(cursor.target)
        if name == 'aten.slice.Tensor':
            if not _zero_start_slice(cursor):
                return None
            cursor = cursor.args[0]
        elif name in _NOT_OPS:
            invert, cursor = not invert, cursor.args[0]
        elif name in passthrough:
            cursor = cursor.args[0]
        else:
            break
    val = region.parameters.get(cursor.name) if isinstance(cursor, Node) and cursor.op == 'placeholder' else None
    return (~val if invert else val) if isinstance(val, torch.Tensor) and val.dtype == torch.bool else None

def _triu_causal_addend(node, dtype=None):
    cursor = node
    unwrap = ('aten.expand.default', 'aten.unsqueeze.default', *_COPY_ALIAS, 'aten._to_copy.default', 'aten.detach.default')
    for _ in range(12):
        if not isinstance(cursor, Node) or str(cursor.target) not in unwrap:
            break
        cursor = cursor.args[0]
    if not isinstance(cursor, Node) or str(cursor.target) != 'aten.triu.default' or len(cursor.args) < 2 or cursor.args[1] != 1:
        return None
    base = cursor.args[0]
    if not isinstance(base, Node) or str(base.target) not in FACTORY:
        return None
    fill = factory_fill(base)
    return None if isinstance(fill, Node) else exclusion_threshold(fill, dtype or cursor.meta['val'].dtype)

def _constant_masked_fill(region, masked):
    if (not isinstance(masked, Node) or str(masked.target) != 'aten.masked_fill.Scalar'
            or len(masked.args) < 3 or not isinstance(masked.args[1], Node)):
        return None
    threshold = exclusion_threshold(masked.args[2], masked.meta['val'].dtype)
    slices = None if threshold is None else _all_square_slices(_constant_bool_mask(region, masked.args[1]))
    if slices is None:
        return None
    rows = slices.shape[-1]
    above, at_or_below = torch.triu_indices(rows, rows, offset=1), torch.tril_indices(rows, rows)
    if not bool(slices[:, above[0], above[1]].all()) or bool(slices[:, at_or_below[0], at_or_below[1]].any()):
        return None
    return math.inf, masked, threshold

_SYM_SIZE_TARGETS = ('aten.sym_size', 'aten.sym_numel', 'aten.sym_stride')
_SYM_SHAPE_ONLY_USERS = (
    'aten.arange', 'aten.zeros', 'aten.ones', 'aten.full',
    'aten.view', 'aten.reshape', 'aten.expand', 'aten.slice.Tensor',
)

def _sym_size_leaks_to_value(root):
    seen, stack, sym_nodes = set(), [root], set()
    while stack:
        item = stack.pop()
        if item in seen or not isinstance(item, Node):
            continue
        seen.add(item)
        if str(item.target).startswith(_SYM_SIZE_TARGETS):
            sym_nodes.add(item)
        else:
            stack.extend(item.all_input_nodes)
    changed = True
    while changed:
        changed = False
        for item in seen:
            if item in sym_nodes:
                continue
            name = str(item.target)
            if any(inp in sym_nodes for inp in item.all_input_nodes):
                if name.startswith(_SYM_SHAPE_ONLY_USERS):
                    continue
                if name.startswith(('<built-in function ', 'operator.')):
                    sym_nodes.add(item)
                    changed = True
                else:
                    return True
    return False

def _evaluated_matrix(region, node):
    if not isinstance(node, Node):
        return None
    seen, stack = set(), [node]
    while stack:
        item = stack.pop()
        if item in seen:
            continue
        seen.add(item)
        name = str(item.target)
        if not (name.startswith(_EVAL_ALLOWED) or name.startswith(_EVAL_BENIGN)):
            return None
        if name == 'aten.slice.Tensor' and len(item.args) >= 3:
            if type(item.args[2].meta.get('val') if isinstance(item.args[2], Node) else item.args[2]) is not int:
                return None
        if not name.startswith(_SYM_SIZE_TARGETS):
            stack.extend(item.all_input_nodes)
    if _sym_size_leaks_to_value(node):
        return None
    try:
        example = getattr(region.ep, 'example_inputs', None)
        if not example or not example[0]:
            return None
        supplied, arguments, params = list(example[0]), [], getattr(region, 'parameters', {})
        for item in region.graph.nodes:
            if item.op == 'placeholder':
                if item.target in params:
                    arguments.append(params[item.target])
                elif supplied:
                    arguments.append(supplied.pop(0))
                else:
                    return None
        captured = {}
        class _Cap(Interpreter):
            def run_node(self, item):
                captured[item.name] = out = super().run_node(item)
                return out
        with torch.no_grad():
            _Cap(region.graph_module).run(*arguments)
        return _all_square_slices(captured[node.name])
    except Exception:
        return None

def _const_or_eval(region, node):
    if not isinstance(node, Node):
        return None
    val = _constant_tensor(region, node)
    return _evaluated_matrix(region, node) if val is None else val

def _is_lower_tri_nonzero(slices):
    return (float(slices.triu(diagonal=1).abs().max()) == 0.0
            and float(slices.diagonal(dim1=-2, dim2=-1).abs().min()) != 0.0)

def _hard_zero_scores(region, node):
    if not isinstance(node, Node):
        return None
    op = str(node.target)
    if op == 'aten.where.self' and len(node.args) == 3:
        cond, keep, drop = node.args
        dropped = _const_or_eval(region, drop)
        if dropped is None or float(dropped.to(torch.float64).abs().max()) != 0.0:
            return None
        slices = _evaluated_matrix(region, cond) if isinstance(cond, Node) else None
        return keep if slices is not None and _is_lower_tri_nonzero(slices.to(torch.float64)) else None
    if op != 'aten.mul.Tensor':
        return None
    for score, mask in ((node.args[0], node.args[1]), (node.args[1], node.args[0])):
        if isinstance(score, Node) and (val := _const_or_eval(region, mask)) is not None:
            slices = _all_square_slices(val.detach())
            if slices is not None and slices.is_floating_point() and _is_lower_tri_nonzero(slices):
                return score
    return None

def _unpack_1d_conv_param(val):
    return (val[0] if len(val) == 1 else None) if isinstance(val, (tuple, list)) else val

def _front_constant_rows(region, node, axis, depth=0):
    if depth > 8 or not isinstance(node, Node):
        return None
    name, args = str(node.target), node.args
    src, delta = None, 0
    if name == 'aten.pad.default':
        if not 0 <= axis < node.meta['val'].ndim:
            return None
        src, delta = args[0], region.pad_pairs(node)[axis][0]
    elif name == 'aten.slice.Tensor' and len(args) >= 4 and isinstance(args[0], Node):
        start = args[2].meta.get('val') if isinstance(args[2], Node) else args[2]
        if type(start) is not int or args[1] % args[0].meta['val'].ndim != axis:
            return None
        src, delta = args[0], -start
    elif name == 'aten.cat.default' and args and isinstance(args[0], (list, tuple)):
        parts, selected = list(args[0]), region.dim(args[1] if len(args) > 1 else 0, node.meta['val'].ndim)
        if selected != axis or len(parts) != 2 or not all(isinstance(p, Node) for p in parts) or type(parts[0].meta['val'].shape[axis]) is not int:
            return None
        src, delta = parts[1], parts[0].meta['val'].shape[axis]
    elif name in ('aten.convolution.default', 'aten.conv1d.default'):
        if len(args) < 2 or not (isinstance(args[0], Node) and isinstance(args[1], Node)):
            return None
        weight, pad, dil = args[1].meta.get('val'), _unpack_1d_conv_param(args[4] if len(args) > 4 else 0), _unpack_1d_conv_param(args[5] if len(args) > 5 else 1)
        if not hasattr(weight, 'shape') or len(weight.shape) != 3 or type(pad) is not int or type(dil) is not int:
            return None
        src, delta = args[0], pad - (weight.shape[2] - 1) * dil
    else:
        return 0
    inner = _front_constant_rows(region, src, axis, depth + 1)
    return None if inner is None else inner + delta

def _static_nontemporal_axis(region, tensor, dim):
    if type(dim) is not int or (val := _tval(tensor)) is None or not -val.ndim <= dim < val.ndim:
        return None
    axis = dim % val.ndim
    return None if axis in region.axes(tensor) or type(val.shape[axis]) is not int else axis

def _has_symbolic_scalar(value):
    if isinstance(value, Node):
        value = value.meta.get('val')
    if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return bool(value.node.expr.free_symbols)
    if isinstance(value, (tuple, list)):
        return any(_has_symbolic_scalar(item) for item in value)
    if isinstance(value, dict):
        return any(_has_symbolic_scalar(item) for item in value.values())
    return False

def folded_history_root(region, output):
    if stream_axis(region, output) is None:
        return None
    unwrap = RESHAPE_OPERATORS | PERMUTE | set(_COPY_ALIAS) | set(_DTYPE_CAST) | {'aten.to.device'}
    chain, node = [], output
    while str(node.target) in unwrap:
        chain.append(node)
        node = node.args[0]
    if not chain or str(node.target) not in MATRIX:
        return None
    value = node.args[1]
    layout = stream_layout(region, value)
    if layout is None or layout[0] != value.meta['val'].ndim - 2 or layout[1] != 1 or layout[2] <= 1:
        return None
    count, shape = layout[2], _stream_shape(region, node)
    if shape is None or shape[1:] != (count, 0, 0):
        return None
    layout = (shape[0], 1, count)
    for child in reversed(chain):
        op, src, target_shape = str(child.target), child.args[0], _stream_shape(region, child)
        if target_shape is None:
            return None
        if op in RESHAPE_OPERATORS:
            if (layout := _reshape_layout(region, src, child, layout, target_shape)) is None:
                return None
        elif op in PERMUTE:
            layout = (target_shape[0], layout[1], layout[2])
        elif target_shape != _stream_shape(region, src):
            return None
    return (node, count) if layout == (stream_axis(region, output), 1, 1) else None

def _causal_mixture(kernel, time, certify_softmax):
    leaves, factors = set(), {}
    shape = lambda node: tuple(v.shape) if (v := _tval(node)) is not None else ()

    def factor(node, query):
        sizes = shape(node)
        if not sizes or any(not (type(n) is int or (i == query and str(n) == str(time))) for i, n in enumerate(sizes)):
            return False
        factors[node] = query
        return True

    def walk(node, query, key):
        sizes = shape(node)
        if not sizes or query == key or not all(str(sizes[i]) == str(time) for i in (query, key)):
            return False
        op, args = str(node.target), node.args
        if op in ('aten.softmax.int', 'aten._softmax.default', 'aten._safe_softmax.default'):
            if query != len(sizes) - 2 or key != len(sizes) - 1 or args[1] % len(sizes) != key or not certify_softmax(node):
                return False
            leaves.add(node)
            return True
        if op == 'aten.permute.default':
            return walk(args[0], args[1][query], args[1][key])
        if op in ('aten.transpose.int', 'aten.swapaxes.default', 'aten.swapdims.default'):
            dims = list(range(len(sizes)))
            a, b = args[1] % len(dims), args[2] % len(dims)
            dims[a], dims[b] = dims[b], dims[a]
            return walk(args[0], dims[query], dims[key])
        if op in (*EXCLUSION_RESHAPE, 'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.default'):
            old = [(i, n) for i, n in enumerate(shape(args[0])) if not (type(n) is int and n == 1)]
            new = [(i, n) for i, n in enumerate(sizes) if not (type(n) is int and n == 1)]
            if len(old) != len(new) or any(str(a[1]) != str(b[1]) for a, b in zip(old, new)):
                return False
            mapping = {b[0]: a[0] for a, b in zip(old, new)}
            return walk(args[0], mapping[query], mapping[key])
        if op in (*_COPY_ALIAS, 'aten._to_copy.default', 'aten.to.dtype'):
            return walk(args[0], query, key)
        if op in ('aten.add.Tensor', 'aten.sub.Tensor', 'aten.mul.Tensor'):
            alpha = node.kwargs.get('alpha', 1)
            if set(node.kwargs) - {'alpha'} or type(alpha) not in (int, float) or not math.isfinite(alpha):
                return False
            cands = [(a, query - (len(sizes) - len(d)), key - (len(sizes) - len(d)), d) for a in args[:2] for d in (shape(a),)]
            if op != 'aten.mul.Tensor':
                return all(q >= 0 and k >= 0 and walk(a, q, k) for a, q, k, _ in cands)
            for idx, (a, q, k, dims) in enumerate(cands):
                other, oq, ok, os = cands[1 - idx]
                if q >= 0 and k >= 0 and dims and not (ok >= 0 and (not os or not (type(os[ok]) is int and os[ok] == 1))):
                    if factor(other, oq if oq >= 0 and str(os[oq]) == str(time) else None) and walk(a, q, k):
                        return True
            return False
        if op == 'aten.bmm.default' and len(sizes) == 3 and query == 0 and key == 2:
            ls, rs = shape(args[0]), shape(args[1])
            return len(ls) == len(rs) == 3 and type(ls[-1]) is int and ls[-1] == rs[-2] and factor(args[0], 0) and walk(args[1], 0, 2)
        return False

    rank = len(shape(kernel))
    return (leaves, tuple(factors.items())) if rank >= 2 and walk(kernel, rank - 2, rank - 1) else None

def _before_feature_broadcast(region, node, available):
    layout_ops = RESHAPE_OPERATORS | PERMUTE | {
        'aten.clone.default', 'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.dims',
        'aten.expand.default', *_DTYPE_CAST}

    def _row_bytes(n):
        val = n.meta.get('val')
        if not isinstance(val, torch.Tensor):
            return None
        elem = sympy.prod(d.node.expr if isinstance(d, torch.SymInt) else d for d in val.shape)
        return elem * val.dtype.itemsize

    root_bytes = _row_bytes(node)
    if root_bytes is None or root_bytes == 0:
        return None
    cur, best, best_bytes = node, None, root_bytes
    while str(cur.target) in layout_ops:
        if not cur.args or not isinstance(cur.args[0], Node):
            return best
        parent = cur.args[0]
        if parent not in available or local_rule(region, cur, available) is None:
            return best
        op = str(cur.target)
        if op in _DTYPE_CAST:
            cv, pv = cur.meta.get('val'), parent.meta.get('val')
            p_ax = stream_axis(region, parent)
            if (not isinstance(cv, torch.Tensor) or not isinstance(pv, torch.Tensor)
                    or not cv.is_floating_point() or not pv.is_floating_point()
                    or pv.device != cv.device or pv.dtype.itemsize >= cv.dtype.itemsize
                    or pv.ndim < 3 or p_ax not in (pv.ndim - 2, pv.ndim - 1)):
                return best
        p_bytes = _row_bytes(parent)
        if p_bytes is not None and p_bytes != 0 and stream_axis(region, parent) is not None:
            ratio = sympy.simplify(best_bytes / p_bytes)
            if ratio.is_number and ratio > 1:
                best, best_bytes = parent, p_bytes
        cur = parent
    return best

def _check_gather_stability(region, node, op, stable_coordinates):
    args, table = node.args, node.args[0]
    indices = (args[2],) if op == 'aten.gather.default' else tuple(i for i in args[1] if i is not None)
    if op == 'aten.gather.default':
        _need(type(args[1]) is int, 'History gather axis must be fixed')
        _need(isinstance(table, Node) and -table.meta['val'].ndim <= args[1] < table.meta['val'].ndim, 'History gather axis is out of bounds')
        if _static_nontemporal_axis(region, table, args[1]) is not None and _static_nontemporal_axis(region, node, args[1]) is not None:
            for item in (table, *indices):
                if isinstance(item, Node):
                    stable_coordinates(item)
            return
    memo, time = {}, region.input_meta.shape[0]
    if not all(_nonnegative_coordinates(item, time, memo) for item in indices):
        if (origin := next((n for item in indices for n in _data_index_origin(item, time, {})), None)) is not None:
            raise Unsupported(f'History gather index is computed from data (`{origin}`), not from coordinates: '
                              'which row it reads is not a function of the row being written, so no plan with bounded state can place it')
        raise Unsupported('History gather index must be a non-negative coordinate map')
    stable_coordinates(table)

def _check_slice_stability(region, node):
    args = node.args
    _need(len(args) >= 2 and isinstance(args[0], Node) and type(args[1]) is int
          and -args[0].meta['val'].ndim <= args[1] < args[0].meta['val'].ndim, 'History slice axis must be a fixed valid dimension')
    axis = args[1] % args[0].meta['val'].ndim
    if _static_nontemporal_axis(region, args[0], axis) is not None:
        return
    start, end, step = (args[2] if len(args) > 2 else 0), (args[3] if len(args) > 3 else None), (args[4] if len(args) > 4 else 1)
    win_end = end is not None and (isinstance(end, Node) or (type(end) is int and end > 0))
    identity = type(start) is int and start < 0 and win_end and node.meta['val'].shape[axis] == args[0].meta['val'].shape[axis]
    if isinstance(start, Node) and start.meta.get('val') is not None and isinstance(extent := args[0].meta['val'].shape[axis], torch.SymInt):
        try:
            val = start.meta['val']
            identity = sympy.simplify(sympy.sympify(val.node.expr if isinstance(val, torch.SymInt) else val) + extent_expression(extent)) == 0
        except Exception:
            identity = False
    _need((type(start) is int and start >= 0) or identity, 'History time slice start must be a fixed non-negative integer')
    _need(not isinstance(step, Node) and step == 1, 'History time slice step must be one')

def _check_cat_stability(node, stable_coordinates):
    args = node.args
    axis, operands = (args[1] if len(args) > 1 else node.kwargs.get('dim', 0)), args[0]
    _need(type(axis) is int and bool(operands) and -node.meta['val'].ndim <= axis < node.meta['val'].ndim, 'History concatenation axis must be fixed')
    axis %= node.meta['val'].ndim
    operands = [o for o in operands if not ((v := _tval(o)) is not None and v.numel() == 0)]
    _need(bool(operands), 'History concatenation has no operand that carries elements')
    _need(not any(o.meta['val'].ndim <= axis for o in operands), 'History concatenation joins operands of different rank')
    growing = [i for i, o in enumerate(operands) if type(o.meta['val'].shape[axis]) is not int]
    lockstep = len(growing) > 1 and len({str(operands[i].meta['val'].shape[axis]) for i in growing}) == 1
    _need(len(growing) <= 1 or lockstep, 'History concatenation has more than one growing operand')
    if growing and not lockstep:
        _need(all(type(o.meta['val'].shape[axis]) is int and o.meta['val'].shape[axis] == 0 for o in operands[growing[0] + 1:]),
              'History concatenation has a growing operand before the last')
    for operand in operands:
        stable_coordinates(operand)

def _check_conv_stability(region, node, stable_coordinates):
    args, weight = node.args, (node.args[1] if len(node.args) > 1 else None)
    _need(isinstance(weight, Node) and region.source_bound(weight), 'History convolution kernel must be a captured constant')
    _need(not any(isinstance(a, Node) for a in args[3:7]), 'History convolution stride, padding and dilation must be fixed')
    operand, axes = args[0], region.axes(args[0])
    _need(len(axes) == 1, 'History convolution operand must have one growing axis')
    kernel = weight.meta['val']
    _need(kernel.ndim == 3, 'History convolution kernel must be one dimensional')
    padding = _unpack_1d_conv_param(args[4] if len(args) > 4 else 0)
    _need(padding is not None, 'History convolution padding must name the stream axis only')
    dilation = _unpack_1d_conv_param(args[5] if len(args) > 5 else 1)
    _need(dilation is not None, 'History convolution dilation must name the stream axis only')
    front = _front_constant_rows(region, operand, axes[0])
    _need(front is not None, 'History convolution cannot count the rows before its operand')
    _need(front + padding >= (kernel.shape[2] - 1) * dilation,
          'History convolution kernel reads rows after its output coordinate, so an appended token would move an old one')
    for item in (weight, *(args[2:3] if len(args) > 2 else ()), operand):
        if isinstance(item, Node):
            stable_coordinates(item)

def _check_index_put_stability(region, node, stable_coordinates):
    args, indices = node.args, (node.args[1] if len(node.args) > 1 else ())
    _need(isinstance(indices, (list, tuple)), 'History scatter indices must be a fixed list')
    for pos, item in enumerate(indices):
        if item is None:
            continue
        _need(pos == 0, 'History scatter indexes past the first axis')
        if isinstance(item, Node):
            _need(item.meta['val'].ndim <= 1 and not region.axes(item) and all(type(sz) is int for sz in item.meta['val'].shape),
                  'History scatter index carries a dynamic or temporal axis')
        _need(_static_nontemporal_axis(region, node, pos) is not None and _static_nontemporal_axis(region, args[0], pos) is not None,
              'History scatter writes a dynamic or temporal axis')
        if isinstance(item, Node):
            stable_coordinates(item)
    for item in (args[0], *(args[2:3] if len(args) > 2 else ())):
        if isinstance(item, Node):
            stable_coordinates(item)

_HISTORY_BROADCAST_OPS = frozenset(
    RESHAPE_OPERATORS | PERMUTE | {
        'aten.clone.default', 'aten.unsqueeze.default', 'aten.squeeze.dim',
        'aten.squeeze.dims', 'aten.expand.default',
    }
)
_HISTORY_NONLEAF_OPS = frozenset(
    _HISTORY_BROADCAST_OPS | RANGE | FACTORY | {
        'aten.slice.Tensor', 'aten.select.int', 'aten.cat.default', 'aten.pad.default',
        'aten.add.Scalar', 'aten.sub.Scalar', 'aten.mul.Scalar', 'aten.div.Scalar',
    }
)
_HISTORY_SIG_MAX_NODES = 512

def _val_sig(val):
    if isinstance(val, torch.Tensor):
        return ('T', tuple(str(d) for d in val.shape), val.dtype, val.device, val.layout)
    if isinstance(val, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return ('Sym', type(val).__name__, str(val.node.expr))
    if isinstance(val, (tuple, list)):
        parts = tuple(_val_sig(x) for x in val)
        return None if any(p is None for p in parts) else (type(val).__name__, parts)
    if isinstance(val, float):
        return None if math.isnan(val) else ('float', val, math.copysign(1.0, val))
    if type(val) in (int, bool, str, type(None)) or isinstance(val, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
        return (type(val).__name__, val)
    return None

def _arg_child_nodes(obj):
    out, stack = [], [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Node):
            out.append(cur)
        elif isinstance(cur, (tuple, list)):
            stack.extend(reversed(cur))
        elif isinstance(cur, dict):
            for _, v in reversed(sorted(cur.items())):
                stack.append(v)
    return out


def _encode_sig_arg(x, node_to_id):
    if isinstance(x, Node):
        nid = node_to_id.get(x)
        return None if nid is None else ('_N', nid)
    if isinstance(x, (tuple, list)):
        parts = tuple(_encode_sig_arg(v, node_to_id) for v in x)
        return None if any(p is None for p in parts) else (type(x).__name__, parts)
    if isinstance(x, dict):
        items = tuple((k, _encode_sig_arg(v, node_to_id)) for k, v in sorted(x.items()))
        return None if any(v is None for _, v in items) else ('dict', items)
    return _val_sig(x)


def _history_subgraph_signature(region, output, available):
    node_to_id, nodes_by_id, entries = {}, [], []
    const_vals = getattr(region, 'constant_values', ())
    prefix_vals = getattr(region, 'prefix_values', ())
    premises = getattr(region, 'causal_mask_premises', ())
    params, time = region.parameters, region.input_meta.shape[0]
    coord_cache = getattr(region, '_coord_memo', None)
    if coord_cache is None or coord_cache[0] is not time:
        coord_memo = {}
        region._coord_memo = (time, coord_memo)
    else:
        coord_memo = coord_cache[1]

    stack = [(output, None)]
    while stack:
        n, meta = stack.pop()
        if n in node_to_id:
            continue
        if meta is None:
            if len(nodes_by_id) >= _HISTORY_SIG_MAX_NODES:
                return None, None, None
            val = n.meta.get('val')
            vsig = _val_sig(val)
            if vsig is None:
                return None, None, None
            in_avail = n in available
            in_const = n in const_vals
            in_pref = n.name in prefix_vals
            src_bound = region.source_bound(n)
            s_axis = stream_axis(region, n) if (in_avail or n is output) else None
            s_layout = stream_layout(region, n) if (in_avail or n is output) else None
            if n.op == 'placeholder':
                p_id = id(params[n.name]) if n.name in params else None
                entry = ('ph', n.name == region.input_name, p_id, n.name in premises, vsig, in_avail, s_axis, s_layout)
            elif n.op != 'call_function':
                entry = ('other', n.op, str(n.target), vsig, in_avail, s_axis, s_layout)
            elif (in_avail and s_axis is not None and not in_const and not src_bound
                  and isinstance(val, torch.Tensor) and val.is_floating_point()
                  and region.op_name(n) not in _HISTORY_NONLEAF_OPS
                  and not _coordinate_operand(n, time, coord_memo)):
                entry = ('leaf', vsig, in_pref, s_axis, s_layout)
            else:
                entry = None
            if entry is not None:
                node_to_id[n] = len(nodes_by_id)
                nodes_by_id.append(n)
                entries.append(entry)
                continue
            stack.append((n, (vsig, in_avail, in_const, in_pref, src_bound, s_axis, s_layout)))
            for child in reversed(_arg_child_nodes((n.args, n.kwargs))):
                if child not in node_to_id:
                    stack.append((child, None))
            continue

        c_args = _encode_sig_arg(n.args, node_to_id)
        c_kwargs = None if c_args is None else _encode_sig_arg(n.kwargs, node_to_id)
        if c_args is None or c_kwargs is None or len(nodes_by_id) >= _HISTORY_SIG_MAX_NODES:
            return None, None, None
        vsig, in_avail, in_const, in_pref, src_bound, s_axis, s_layout = meta
        node_to_id[n] = len(nodes_by_id)
        nodes_by_id.append(n)
        entries.append(('call', n.target, c_args, c_kwargs, vsig, in_avail, in_const, in_pref, src_bound, s_axis, s_layout))

    root_id = node_to_id.get(output)
    if root_id is None:
        return None, None, None
    return (root_id, tuple(entries)), nodes_by_id, node_to_id

