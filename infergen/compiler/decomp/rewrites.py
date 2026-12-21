"""FX decomposition rewrites for conv, complex, masks, and empty cats."""
import copy
import numbers
import operator
import os

import torch
from torch.fx import Node

from infergen.compiler.analysis.ops import RANGE
from infergen.compiler.capture.contract import _DEFER_FINALIZE_STACK, _finalize


aten = torch.ops.aten
CONV = ('aten.conv1d.default', 'aten.convolution.default')
SLICE = 'aten.slice.Tensor'
_FULL = torch.iinfo(torch.int64).max
_CASTS = ('aten.to.dtype', 'aten.to.dtype_layout', 'aten._to_copy.default')
_AXIS_MOVES = ('aten.unsqueeze.default', 'aten.transpose.int', 'aten.permute.default')
_REAL_VIEW, _META_ASSERT, _COPY, _WRITE, _EMPTY, _CAT = (
    'aten.view_as_real.default', 'aten._assert_tensor_metadata.default', 'aten.copy.default',
    'aten.slice_scatter.default', 'aten.empty.memory_format', 'aten.cat.default',
)
_EMPTY_OPS = {_EMPTY, 'aten.empty_permuted.default', 'aten.empty_strided.default'}
_TRANSCRIPTIONS = ('aten.lift_fresh_copy.default', 'aten.detach.default', 'aten.clone.default',
                   'aten.alias.default', 'aten.contiguous.default')
_MASKED_FILLS = ('aten.masked_fill_.Scalar', 'aten.masked_fill.Scalar')
_COORD_OPS = (
    'aten.view.default', 'aten.reshape.default', 'aten.unsqueeze.default', 'aten.squeeze.default',
    SLICE, 'aten.transpose.int', 'aten.permute.default', 'aten.clone.default', 'aten.alias.default',
    'aten.sub.Tensor', 'aten.add.Tensor', 'aten.mul.Tensor', 'aten.div.Tensor',
)
_COMPLEX_BINOPS = {
    'aten.mul.Tensor': (aten.mul.Tensor, aten.mul.Scalar),
    'aten.add.Tensor': (aten.add.Tensor, aten.add.Scalar),
    'aten.sub.Tensor': (aten.sub.Tensor, aten.sub.Scalar),
}
_SCALAR_OPS = {'aten.new_zeros.default': lambda n: 0, 'aten.new_full.default': lambda n: n.args[2],
               'aten.full.default': lambda n: n.args[1]}
_SCALAR_KEY_TYPES = (int, bool, str, type(None), torch.dtype, torch.device, torch.layout)
_PRESERVED_PACKETS = (
    'softmax', '_softmax', '_safe_softmax', 'log_softmax', '_log_softmax',
    'cumsum', 'cumprod', 'logcumsumexp', 'cummax', 'cummin',
    'linalg_solve_triangular', 'linalg_solve', 'linear', 'matmul', 'mm', 'bmm', 'addmm', 'baddbmm',
    'layer_norm', 'rms_norm', 'tril', 'triu', 'eye',
)
_SELECTIVE_PRIMITIVE_DECOMPOSITIONS = frozenset((
    'aten::outer', 'aten::std', 'aten::count_nonzero', 'aten::all',
    'aten::nansum', 'aten::logsumexp', 'aten::__and__', 'aten::__or__', 'aten::__xor__',
))
_AUTO, _MISS = object(), object()

class _Slot(int):
    pass

def _as_list(v):
    return list(v) if isinstance(v, (list, tuple)) else [v]

def _val(n):
    return n.meta.get('val') if isinstance(n, Node) else n

def _tval(n):
    return v if isinstance(n, Node) and isinstance(v := n.meta.get('val'), torch.Tensor) else None

def _shape(n):
    return tuple(v.shape) if (v := _tval(n)) is not None else None

def _is_op(n, ops):
    return isinstance(n, Node) and n.op == 'call_function' and (str(n.target) == ops if isinstance(ops, str) else str(n.target) in ops)

def _only_reader(n):
    return next(iter(n.users)) if len(n.users) == 1 else None

def _map_tree(obj, leaf):
    if (hit := leaf(obj)) is not _MISS:
        return hit
    if isinstance(obj, (tuple, list)):
        return type(obj)(_map_tree(v, leaf) for v in obj)
    return {k: _map_tree(v, leaf) for k, v in obj.items()} if isinstance(obj, dict) else obj

def _emit(graph, target, args, val=_AUTO, kwargs=None):
    kw = kwargs or {}
    node = graph.call_function(target, args, kw)
    if val is _AUTO:
        unwrap = lambda o: o.meta['val'] if isinstance(o, Node) else _MISS
        node.meta['val'] = target(*_map_tree(args, unwrap), **_map_tree(kw, unwrap))
    elif val is not None:
        node.meta['val'] = val
    return node

def _replace_and_erase(graph, old, new):
    old.replace_all_uses_with(new)
    if not old.users:
        graph.erase_node(old)

def _erase_dead(graph, nodes):
    for node in reversed([n for n in graph.nodes if n in nodes]):
        if not node.users:
            graph.erase_node(node)

_BASE_DECOMP_TABLE = None

def _rewrite_ops(program, ops, fn, *, dce=False, lint=True, as_bool=False):
    gm = getattr(program, 'graph_module', None)
    graph = (gm or program).graph
    count = sum(bool(fn(graph, n)) for n in list(graph.nodes) if _is_op(n, ops))
    if count:
        _finalize(program, dce=dce, lint=lint)
    return bool(count) if as_bool else count

def _binary_cat(node):
    if not _is_op(node, _CAT) or not node.args or not isinstance(node.args[0], (list, tuple)) or len(node.args[0]) != 2:
        return None
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get('dim', 0)
    rank = getattr(node.meta.get('val'), 'ndim', None)
    return (node.args[0], dim % rank) if type(dim) is int and rank is not None else None

def rewrite_causal_depthwise_conv(program):
    def rewrite(graph, node):
        if node.kwargs:
            return False
        name, args = str(node.target), list(node.args)
        if name == 'aten.conv1d.default' and len(args) >= 7:
            source, weight, bias, stride, padding, dilation, groups = args[:7]
        elif name == 'aten.convolution.default' and len(args) >= 9 and args[6] is False and _as_list(args[7]) in ([], [0]):
            source, weight, bias, stride, padding, dilation, _, _, groups = args[:9]
        else:
            return False
        val, fval, crop = _tval(source), _tval(weight), _only_reader(node)
        cval = _tval(crop)
        if (not isinstance(weight, Node) or val is None or val.ndim != 3 or fval is None or fval.ndim != 3
                or (pad := _as_list(padding)) != [fval.shape[2] - 1]
                or _as_list(stride) != [1] or _as_list(dilation) != [1]
                or fval.shape[0] != val.shape[1] or fval.shape[1] != 1 or groups != val.shape[1]
                or not _is_op(crop, SLICE) or len(crop.args) not in (4, 5)
                or crop.args[1] not in (2, -1) or crop.args[2] not in (0, None)
                or crop.kwargs or (len(crop.args) == 5 and crop.args[4] != 1) or cval is None or cval.ndim != 3
                or not isinstance(end := cval.shape[2], torch.SymInt) or end.node.expr != val.shape[2].node.expr):
            return False
        margin, channels, taps = pad[0], fval.shape[0], fval.shape[2]
        with graph.inserting_before(crop):
            length = _emit(graph, aten.sym_size.int, (source, 2), end)
            padded = _emit(graph, aten.pad.default, (source, [margin, margin], 'constant', None),
                           val.new_empty((val.shape[0], val.shape[1], end + 2 * margin)))
            total = None
            for tap in range(taps):
                stop = _emit(graph, operator.add, (length, tap)) if tap else length
                shifted = _emit(graph, aten.slice.Tensor, (padded, 2, tap, stop))
                col = _emit(graph, aten.slice.Tensor, (_emit(graph, aten.slice.Tensor, (weight, 1, 0, 1)), 2, tap, tap + 1))
                term = _emit(graph, aten.mul.Tensor, (shifted, _emit(graph, aten.view.default, (col, [1, channels, 1]))))
                total = term if total is None else _emit(graph, aten.add.Tensor, (total, term))
            if isinstance(bias, Node):
                total = _emit(graph, aten.add.Tensor, (total, _emit(graph, aten.view.default, (bias, [1, channels, 1]))))
        _replace_and_erase(graph, crop, total)
        graph.erase_node(node)
        return True
    return _rewrite_ops(program, CONV, rewrite, dce=True)

def _is_complex(n):
    return isinstance(v := _val(n), torch.Tensor) and v.is_complex()

def _complex_supported(node, complex_nodes):
    name = str(node.target)
    if name == 'aten.polar.default':
        a, b = _val(node.args[0]), _val(node.args[1])
        return (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and not a.is_complex() and not b.is_complex() and a.dtype == b.dtype and a.shape == b.shape)
    if name == 'aten.view_as_complex.default':
        s = _val(node.args[0])
        return isinstance(s, torch.Tensor) and not s.is_complex() and s.ndim >= 1 and s.shape[-1] == 2
    if name in _COMPLEX_BINOPS:
        if len(node.args) != 2 or node.kwargs:
            return False
        a, b = node.args
        pair = a if a in complex_nodes else (b if b in complex_nodes else None)
        other = b if a is pair else a
        if pair is None or (name == 'aten.sub.Tensor' and pair is not a and other not in complex_nodes):
            return False
        if other in complex_nodes:
            return True
        scale = _val(other)
        return isinstance(scale, numbers.Number) or (
            isinstance(scale, torch.Tensor) and not scale.is_complex() and scale.ndim < pair.meta['val'].ndim)
    if name == 'aten.neg.default':
        return node.args[0] in complex_nodes
    return (name in _AXIS_MOVES and node.args[0] in complex_nodes
            and all(type(a) is int and 0 <= a < node.args[0].meta['val'].ndim for a in node.args[1:]))

def _lower_complex_node(graph, node, pairs):
    part = lambda p, i: _emit(graph, aten.select.int, (p, -1, i))
    pack = lambda r, i: _emit(graph, aten.stack.default, ([r, i], -1))
    name = str(node.target)
    if name == 'aten.view_as_complex.default':
        return node.args[0]
    if name == 'aten.polar.default':
        mag, ang = node.args[:2]
        return pack(_emit(graph, aten.mul.Tensor, (mag, _emit(graph, aten.cos.default, (ang,)))),
                    _emit(graph, aten.mul.Tensor, (mag, _emit(graph, aten.sin.default, (ang,)))))
    if name in _AXIS_MOVES:
        return _emit(graph, node.target, (pairs[node.args[0]], *node.args[1:]))
    if name == 'aten.neg.default':
        p = pairs[node.args[0]]
        return pack(_emit(graph, aten.neg.default, (part(p, 0),)), _emit(graph, aten.neg.default, (part(p, 1),)))
    left, right = node.args[:2]
    if left in pairs and right in pairs:
        ar, ai, br, bi = part(pairs[left], 0), part(pairs[left], 1), part(pairs[right], 0), part(pairs[right], 1)
        mul = lambda x, y: _emit(graph, aten.mul.Tensor, (x, y))
        return pack(_emit(graph, aten.sub.Tensor, (mul(ar, br), mul(ai, bi))),
                    _emit(graph, aten.add.Tensor, (mul(ar, bi), mul(ai, br))))
    pair, scale = (pairs[left], right) if left in pairs else (pairs[right], left)
    op = _COMPLEX_BINOPS[name][0 if isinstance(scale, Node) else 1]
    return pack(_emit(graph, op, (part(pair, 0), scale)), _emit(graph, op, (part(pair, 1), scale)))

def lower_complex(exported):
    graph = exported.graph
    complex_nodes = {n for n in graph.nodes if n.op == 'call_function' and _is_complex(n)}
    if not complex_nodes:
        return False
    for node in graph.nodes:
        if node.op == 'output':
            if any(_is_complex(arg) for arg in node.args[0]):
                return False
            continue
        if (node in complex_nodes and not _complex_supported(node, complex_nodes)) or any(
                str(u.target) != _META_ASSERT and (
                    (_is_complex(u) and u not in complex_nodes) or (
                        node in complex_nodes and str(node.target) != _REAL_VIEW
                        and str(u.target) != _REAL_VIEW and u not in complex_nodes))
                for u in node.users):
            return False
    pairs = {}
    for node in [n for n in graph.nodes if n in complex_nodes]:
        with graph.inserting_before(node):
            pairs[node] = _lower_complex_node(graph, node, pairs)
    for node in [n for n in graph.nodes if str(n.target) == _REAL_VIEW]:
        node.replace_all_uses_with(pairs[node.args[0]])
    _erase_dead(graph, complex_nodes | {n for n in graph.nodes if str(n.target) in (_REAL_VIEW, _META_ASSERT)})
    _finalize(exported, dce=False)
    return True

def _write(scatter, chain):
    step = scatter.args[5] if len(scatter.args) > 5 else scatter.kwargs.get('step', 1)
    axis, start, end = scatter.args[2:5]
    if type(axis) is not int or type(start) is not int or type(end) is not int or step != 1:
        return None
    value, copy_node = scatter.args[1], None
    if str(value.target) == _COPY:
        if len(value.args) != 2 or value.args[0] not in chain:
            return None
        copy_node, value = value, value.args[1]
    elif value in chain:
        return None
    sv, vv = scatter.meta['val'], value.meta.get('val')
    rank, axis = sv.ndim, axis % sv.ndim
    interval = sv.shape[axis] if end == _FULL else end
    if (not (0 <= start < interval) or vv is None or vv.ndim != rank or vv.shape[axis] != interval - start
            or any(vv.shape[i] != sv.shape[i] for i in range(rank) if i != axis)
            or (vv.dtype, vv.device) != (sv.dtype, sv.device)):
        return None
    return {'scatter': scatter, 'axis': axis, 'start': start, 'end': interval, 'value': value, 'copy': copy_node}

def _writes(empty):
    writes, chain, node = [], {empty}, empty
    while True:
        readers = [u for u in node.users if str(u.target) == SLICE]
        writers = [u for u in node.users if str(u.target) == _WRITE]
        if (len(writers) != 1 or len(readers) + len(writers) != len(node.users)
                or any(not _is_op(_only_reader(r), _COPY) for r in readers)
                or (write := _write(writers[0], chain | set(readers))) is None):
            return None
        writes.append(write)
        chain |= set(readers) | {node} | ({write['copy']} if write['copy'] is not None else set())
        assembled = write['scatter']
        following = [u for u in assembled.users if str(u.target) == _WRITE]
        if not following:
            return writes, assembled, chain
        if len(following) != 1:
            return None
        node = assembled

def rewrite_empty_assembly(exported):
    graph, rewritten = exported.graph, 0
    for empty in list(graph.nodes):
        if str(empty.target) not in _EMPTY_OPS:
            continue
        copied = _only_reader(empty)
        if not _is_op(copied, _COPY) or len(copied.args) != 2 or copied.args[0] is not empty or copied.kwargs:
            continue
        src, dst = _tval(copied.args[1]), _tval(copied)
        if (src is None or dst is None or (src.dtype, src.device, src.layout) != (dst.dtype, dst.device, dst.layout)
                or src.shape != dst.shape or src.stride() != dst.stride() or not src.is_contiguous()):
            continue
        with graph.inserting_before(copied):
            cloned = graph.call_function(aten.clone.default, (copied.args[1],))
            cloned.meta = copied.meta.copy()
        _replace_and_erase(graph, copied, cloned)
        graph.erase_node(empty)
        rewritten += 1
    for empty in [n for n in graph.nodes if str(n.target) == _EMPTY]:
        if (plan := _writes(empty)) is None or len({w['axis'] for w in plan[0]}) != 1:
            continue
        writes, assembled, chain = plan
        axis, ordered = writes[0]['axis'], sorted(writes, key=lambda w: w['start'])
        if (ordered[0]['start'] != 0 or ordered[-1]['end'] != assembled.meta['val'].shape[axis]
                or any(a['end'] != b['start'] for a, b in zip(ordered, ordered[1:]))):
            continue
        with graph.inserting_after(assembled):
            joined = _emit(graph, aten.cat.default, ([w['value'] for w in ordered], axis))
        assembled.replace_all_uses_with(joined)
        _erase_dead(graph, set(chain) | {assembled})
        rewritten += 1
    if rewritten:
        _finalize(exported, dce=False)
    return rewritten

def fold_two_value_mask_casts(exported):
    constants = {s.arg.name: exported.constants[s.target]
                 for s in exported.graph_signature.input_specs if s.kind.name == 'CONSTANT_TENSOR'}
    def truth(node):
        if type(node) in (bool, int, float):
            return bool(node)
        while isinstance(node, Node) and node.op != 'placeholder':
            if str(node.target) not in _TRANSCRIPTIONS:
                return None
            node = node.args[0]
        val = constants.get(node.name) if isinstance(node, Node) else None
        if val is None or val.numel() == 0 or val.is_complex() or val.layout != torch.strided:
            return None
        nz = val.reshape(-1) != 0
        return True if bool(nz.all()) else (False if not bool(nz.any()) else None)
    def rewrite(graph, node):
        src = node.args[0]
        if (node.meta['val'].dtype != torch.bool or not isinstance(src, Node)
                or not str(src.target).startswith('aten.where.') or len(src.args) != 3 or src.kwargs):
            return False
        cond, yes, no = src.args
        allowed, refused = truth(yes), truth(no)
        if (not isinstance(cond, Node) or allowed is None or refused is None or allowed == refused
                or tuple(node.meta['val'].shape) != tuple(cond.meta['val'].shape)):
            return False
        with graph.inserting_before(node):
            rep = cond if allowed else _emit(graph, aten.logical_not.default, (cond,))
        _replace_and_erase(graph, node, rep)
        return True
    return _rewrite_ops(exported, _CASTS, rewrite)

def fold_bool_pair_masked_fill(exported):
    def rewrite(graph, node):
        if len(node.args) < 3:
            return False
        dest, cond, fill = node.args[:3]
        if not _is_op(dest, _CASTS) or not _is_op(cond, 'aten.eq.Scalar'):
            return False
        mask = dest.args[0]
        if (not isinstance(mask, Node) or mask.meta['val'].dtype != torch.bool or cond.args[0] is not dest
                or type(cond.args[1]) not in (int, float) or cond.args[1] != 0 or not isinstance(fill, float)):
            return False
        inner, wrappers = mask, []
        while _is_op(inner, 'aten.unsqueeze.default'):
            wrappers.append(inner)
            inner = inner.args[0]
        if not isinstance(inner, Node) or inner.meta['val'].dtype != torch.bool:
            return False
        dtype = node.meta['val'].dtype
        with graph.inserting_before(node):
            kept = _emit(graph, aten.scalar_tensor.default, (1.0,), torch.ones((), dtype=dtype), {'dtype': dtype})
            sent = _emit(graph, aten.scalar_tensor.default, (float(fill),),
                         torch.full((), float(fill), dtype=dtype), {'dtype': dtype})
            cur = _emit(graph, aten.where.self, (inner, kept, sent))
            for w in reversed(wrappers):
                cur = _emit(graph, aten.unsqueeze.default, (cur, w.args[1]))
        _replace_and_erase(graph, node, cur)
        return True
    return _rewrite_ops(exported, _MASKED_FILLS, rewrite, dce=True)

def drop_empty_cat_operands(exported):
    graph, rewritten = exported.graph_module.graph, 0
    for node in list(graph.nodes):
        if str(node.target) != _CAT:
            continue
        operands = node.args[0] if node.args else None
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get('dim', 0)
        shape = _shape(node)
        if not isinstance(operands, (list, tuple)) or len(operands) < 2 or type(dim) is not int or not shape:
            continue
        axis, shapes = dim % len(shape), [_shape(op) for op in operands]
        if (any(s is None or len(s) != len(shape) for s in shapes)
                or any(s[:axis] != shapes[0][:axis] or s[axis + 1:] != shapes[0][axis + 1:] for s in shapes)):
            continue
        kept = [op for op, s in zip(operands, shapes) if type(s[axis]) is not int or s[axis] != 0]
        if len(kept) == len(operands) or not kept:
            continue
        with graph.inserting_before(node):
            rep = kept[0] if len(kept) == 1 else _emit(graph, aten.cat.default, (list(kept), dim), node.meta.get('val'))
        _replace_and_erase(graph, node, rep)
        rewritten += 1
    if rewritten:
        _finalize(exported, dce=False, lint=True)
    return rewritten

def run_exported(program):
    try:
        carried = getattr(program, 'example_inputs', None)
        args = carried[0] if carried and carried[0] else None
        with torch.no_grad():
            return program.module()(*args) if args else None
    except Exception:
        return None

def _close(ref, cand):
    if isinstance(ref, torch.Tensor):
        return (isinstance(cand, torch.Tensor) and cand.shape == ref.shape
                and torch.allclose(cand, ref, rtol=0.0, atol=1e-15 * max(1.0, float(ref.abs().max()))))
    if isinstance(ref, (tuple, list)):
        return isinstance(cand, (tuple, list)) and len(cand) == len(ref) and all(_close(a, b) for a, b in zip(ref, cand))
    if isinstance(ref, dict):
        return isinstance(cand, dict) and ref.keys() == cand.keys() and all(_close(ref[k], cand[k]) for k in ref)
    return ref == cand

def _verified_rewrite(exported, find_fn, apply_fn, *, example=None, use_example=False, trace_env=None, tag=''):
    log = (lambda *a: print(tag, *a, flush=True)) if (trace_env and os.environ.get(trace_env)) else (lambda *a: None)
    found = find_fn(exported)
    log('candidates', len(found))
    if not found:
        return 0
    if _DEFER_FINALIZE_STACK and _DEFER_FINALIZE_STACK[-1][0]:
        exported.graph.lint()
        exported.graph_module.recompile()
        _DEFER_FINALIZE_STACK[-1][0] = False
        _DEFER_FINALIZE_STACK[-1][1] = False
    inputs = None
    if use_example:
        carried = getattr(exported, 'example_inputs', None)
        if isinstance(example, torch.Tensor):
            inputs = (example,)
        elif example:
            inputs = tuple(example)
        else:
            inputs = carried[0] if carried and carried[0] else None
        if not inputs:
            log('no example')
            return 0
    def run(prog):
        if (out := run_exported(prog)) is not None or not inputs:
            return out
        with torch.no_grad():
            return prog.module()(*inputs)
    try:
        ref = run(exported)
        if not use_example and ref is None:
            return 0
        memo = {id(v): v for v in (*exported.state_dict.values(), *exported.constants.values()) if isinstance(v, torch.Tensor)}
        trial = copy.deepcopy(exported, memo)
        if not apply_fn(trial):
            log('trial apply returned 0')
            return 0
        trial.graph_module.recompile()
        cand = run(trial)
    except Exception as exc:
        log('run raised:', type(exc).__name__, str(exc)[:120])
        return 0
    if (not use_example and cand is None) or not _close(ref, cand):
        log('verification declined')
        return 0
    applied = apply_fn(exported)
    if applied:
        _finalize(exported, dce=False, lint=True)
    log('applied:', applied)
    return 1 if applied else 0

def _cat_inside_matmul(exported):
    found = []
    for node in list(exported.graph_module.graph.nodes):
        if str(node.target) not in ('aten.matmul.default', 'aten.mm.default') or len(node.args) < 2:
            continue
        left, right = node.args[:2]
        if (not _is_op(right, ('aten.t.default', 'aten.transpose.int')) or not right.args
                or (cat := _binary_cat(right.args[0])) is None):
            continue
        operands, selected = cat
        if str(right.target) == 'aten.transpose.int':
            rank = right.args[0].meta['val'].ndim
            if len(right.args) < 2 or type(right.args[1]) is not int or right.args[1] % rank != selected:
                continue
        found.append((node, left, right, operands))
    return found

def _apply_split(exported):
    graph, changed = exported.graph_module.graph, 0
    for node, left, right, operands in _cat_inside_matmul(exported):
        try:
            with graph.inserting_before(node):
                parts = []
                for op in operands:
                    tr = graph.call_function(right.target, (op,) + tuple(right.args[1:]), {})
                    tr.meta = {**right.meta, 'val': torch.zeros_like(op.meta['val'].transpose(-1, -2))}
                    prod = graph.call_function(node.target, (left, tr), {})
                    prod.meta = {**node.meta, 'val': torch.zeros(
                        (left.meta['val'].shape[0], op.meta['val'].shape[0]),
                        dtype=left.meta['val'].dtype, device='meta')}
                    parts.append(prod)
                joined = graph.call_function(aten.cat.default, (parts, 1), {})
                joined.meta = dict(node.meta)
            _replace_and_erase(graph, node, joined)
            changed += 1
        except Exception:
            continue
    if changed:
        graph.eliminate_dead_code()
    return changed

def split_cat_inside_matmul(exported, example=None):
    return _verified_rewrite(exported, _cat_inside_matmul, _apply_split,
                             example=example, use_example=True, trace_env='GAP_SPLIT', tag='SPLIT')

def _placeholder_arguments(program):
    carried = getattr(program, 'example_inputs', None)
    supplied = list(carried[0]) if carried and carried[0] else []
    state = dict(program.state_dict) if isinstance(getattr(program, 'state_dict', None), dict) else {}
    args = []
    for item in program.graph_module.graph.nodes:
        if item.op != 'placeholder':
            continue
        key = item.target[2:] if str(item.target).startswith('p_') else item.target
        if key in state:
            args.append(state[key])
        elif supplied:
            args.append(supplied.pop(0))
        else:
            return None
    return args or None

def _refresh_metas(program):
    from torch.fx.passes.shape_prop import ShapeProp
    try:
        if not (args := _placeholder_arguments(program)):
            return False
        with torch.no_grad():
            ShapeProp(program.graph_module).propagate(*args)
        return True
    except Exception:
        return False

def _evaluated_support(program, name):
    from torch.fx import Interpreter
    try:
        if not (args := _placeholder_arguments(program)):
            return None
        captured = []
        class _Capture(Interpreter):
            def run_node(self, node):
                out = super().run_node(node)
                if node.name == name:
                    captured.append(out)
                return out
        with torch.no_grad():
            _Capture(program.graph_module).run(*args)
        if not captured or captured[-1] is None or captured[-1].ndim < 2:
            return None
        mat = captured[-1].to(torch.float64)
        flat = mat.reshape(-1, mat.shape[-2], mat.shape[-1])
        return {int(i) for i in (flat.abs().sum(dim=(0, 1)) > 0).nonzero().flatten().tolist()}
    except Exception:
        return None

def kept_columns(mask):
    def is_coord(node, depth):
        return depth <= 6 and hasattr(node, 'target') and (
            (name := str(node.target)) in RANGE or (name in _COORD_OPS and is_coord(node.args[0], depth + 1)))
    def resolve(node, depth=0):
        if depth > 6 or not hasattr(node, 'target'):
            return None
        name = str(node.target)
        if name in _CASTS:
            return resolve(node.args[0], depth + 1)
        if name in ('aten.eq.Tensor', 'aten.eq.Scalar'):
            for val, other in ((node.args[0], node.args[1]), (node.args[1], node.args[0])):
                lit = other if type(other) is int else (
                    other.meta.get('val') if hasattr(other, 'meta') and type(other.meta.get('val')) is int else None)
                if lit is not None and is_coord(val, depth + 1):
                    return {lit}
        return None
    return resolve(mask)

def _depends_on_user_input(program, node):
    if any(isinstance(s, torch.SymInt) for s in getattr(node.meta.get('val'), 'shape', ())):
        return True
    sig = getattr(program, 'graph_signature', None)
    if sig is None:
        return True
    user_inputs = {spec.arg.name for spec in sig.input_specs if spec.kind.name == 'USER_INPUT'}
    if not user_inputs:
        return False
    seen, stack = set(), [node]
    while stack:
        cur = stack.pop()
        if not hasattr(cur, 'op') or cur in seen:
            continue
        seen.add(cur)
        if cur.op == 'placeholder':
            if cur.name in user_inputs:
                return True
            continue
        for arg in cur.all_input_nodes:
            stack.append(arg)
    return False

