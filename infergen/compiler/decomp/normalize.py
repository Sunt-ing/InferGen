"""Masked concat narrowing, SDPA layout preservation, and FX normalization."""
import contextlib
import copy
import math
import operator
import os

import torch
from torch.fx import Node

from infergen.compiler.analysis.ops import RANGE, range_arguments
from infergen.compiler.capture.contract import _defer_finalize, _finalize, normalize_segmented_mm
from infergen.compiler.decomp.rewrites import (
    aten,
    SLICE,
    _FULL,
    _SCALAR_OPS,
    _SCALAR_KEY_TYPES,
    _PRESERVED_PACKETS,
    _SELECTIVE_PRIMITIVE_DECOMPOSITIONS,
    _MISS,
    _Slot,
    _tval,
    _is_op,
    _map_tree,
    _emit,
    _replace_and_erase,
    _BASE_DECOMP_TABLE,
    _rewrite_ops,
    _binary_cat,
    rewrite_causal_depthwise_conv,
    lower_complex,
    rewrite_empty_assembly,
    fold_two_value_mask_casts,
    fold_bool_pair_masked_fill,
    drop_empty_cat_operands,
    _verified_rewrite,
    split_cat_inside_matmul,
    _refresh_metas,
    _evaluated_support,
    kept_columns,
    _depends_on_user_input,
)

def narrow_masked_concat(exported, example=None):
    trace = os.environ.get('GAP_NARROW')
    def candidates(program):
        found = []
        for node in list(program.graph_module.graph.nodes):
            if str(node.target) != 'aten.mul.Tensor' or len(node.args) < 2:
                continue
            for cat, mask in ((node.args[0], node.args[1]), (node.args[1], node.args[0])):
                if (info := _binary_cat(cat)) is None or info[1] != 1:
                    continue
                if not isinstance(mask, Node) or len(cat.users) != 1 or len(mask.users) != 1:
                    continue
                parts = info[0]
                head = getattr(parts[0].meta.get('val'), 'shape', ())
                if len(head) < 2 or not isinstance(head[1], int) or head[1] <= 0:
                    continue
                support = kept_columns(mask) or (
                    None if _depends_on_user_input(program, mask) else _evaluated_support(program, mask.name)
                )
                if not support or min(support) < head[1]:
                    if trace:
                        print('NARROW', 'support unknown for' if not support else 'prelude column kept:',
                              mask.name if not support else sorted(support)[:4], flush=True)
                    continue
                found.append((cat, parts, mask, head[1]))
        return found
    def rewrite(program):
        graph, changed = program.graph_module.graph, 0
        for cat, parts, mask, width in candidates(program):
            try:
                with graph.inserting_after(mask):
                    trimmed = graph.call_function(aten.slice.Tensor, (mask, 1, width, _FULL), {})
                    trimmed.meta = {**mask.meta, 'val': mask.meta['val'][:, width:]}
                for u in list(mask.users):
                    if u is not trimmed:
                        u.replace_input_with(mask, trimmed)
                for u in list(cat.users):
                    u.replace_input_with(cat, parts[1])
                graph.erase_node(cat)
                graph.eliminate_dead_code()
                _refresh_metas(program)
                changed += 1
            except Exception as exc:
                if trace:
                    print('NARROW rewrite raised:', type(exc).__name__, str(exc)[:120], flush=True)
        return changed
    return _verified_rewrite(exported, candidates, rewrite, trace_env='GAP_NARROW', tag='NARROW')

from infergen.compiler.capture.normalize import sdpa_forward


def type_as_forward(value, other):
    return value.to(dtype=other.dtype, device=other.device)


def rewrite_identity_index_select(graph_module):
    def rewrite(graph, node):
        if len(node.args) < 3:
            return False
        source, dim, index = node.args[:3]
        if not isinstance(source, Node) or not _is_op(index, RANGE):
            return False
        start, end, step = range_arguments(index)
        if type(start) is not int or start != 0 or type(step) is not int or step != 1 or end is None:
            return False
        with graph.inserting_before(node):
            sliced = graph.call_function(aten.slice.Tensor, args=(source, dim, 0, end, 1))
        sliced.meta.update(node.meta)
        _replace_and_erase(graph, node, sliced)
        return True
    return _rewrite_ops(graph_module, 'aten.index_select.default', rewrite, lint=False, as_bool=True)

def fold_contiguous_position_segments(exported):
    def contiguous(node, axis):
        if node.meta['val'].dtype != torch.int64:
            return False
        if _is_op(node, 'aten.arange.default'):
            return axis == 0
        if _is_op(node, 'aten.add.Tensor') and node.args[1:] == (0,) and not node.kwargs:
            return contiguous(node.args[0], axis)
        if _is_op(node, 'aten.unsqueeze.default'):
            dim = node.args[1] % node.meta['val'].ndim
            return axis != dim and contiguous(node.args[0], axis - (axis > dim))
        return False
    def rewrite(graph, node):
        if (node.kwargs or not _is_op(pred := node.args[0], 'aten.ne.Scalar') or pred.args[1:] != (1,)
                or not _is_op(diff := pred.args[0], 'aten.sub.Tensor') or len(diff.args) != 2 or diff.kwargs):
            return False
        right, left = diff.args
        if (not (_is_op(right, SLICE) and _is_op(left, SLICE)) or left.args[0] is not right.args[0]
                or (cat_info := _binary_cat(right.args[0])) is None):
            return False
        (first, pos), axis = cat_info
        ndim, pos_shape = pos.meta['val'].ndim, tuple(map(str, pos.meta['val'].shape))
        if (not contiguous(pos, axis) or node.args[1] % ndim != axis
                or not _is_op(first, 'aten.sub.Tensor') or first.args[1:] != (1,) or first.kwargs
                or not _is_op(init := first.args[0], SLICE) or init.args[0] is not pos
                or init.args[1] % ndim != axis or init.args[2:4] != (0, 1) or (len(init.args) > 4 and init.args[4] != 1)
                or any(v.args[1] % ndim != axis or v.args[2] != st or (len(v.args) > 4 and v.args[4] != 1)
                       or tuple(map(str, v.meta['val'].shape)) != pos_shape for v, st in ((right, 1), (left, 0)))):
            return False
        with graph.inserting_before(node):
            shape = [_emit(graph, aten.sym_size.int, (pos, d), sz) if isinstance(sz, torch.SymInt) else sz
                     for d, sz in enumerate(pos.meta['val'].shape)]
            zero = graph.call_function(aten.full.default, (shape, 0),
                                       {'dtype': node.meta['val'].dtype, 'device': node.meta['val'].device})
            zero.meta = node.meta.copy()
        node.replace_all_uses_with(zero)
        return True
    return _rewrite_ops(exported, 'aten.cumsum.default', rewrite, dce=True, lint=False, as_bool=True)

def fold_single_segment_search(exported):
    def rewrite(graph, node):
        if (len(node.args) != 2 or not node.kwargs.get('right', False)
                or node.kwargs.get('side') not in (None, 'right') or node.kwargs.get('sorter') is not None):
            return False
        bounds, values = node.args
        while str(bounds.target) in ('aten.to.dtype', 'aten._to_copy.default') and bounds.args[0].meta['val'].dtype == bounds.meta['val'].dtype:
            bounds = bounds.args[0]
        if str(bounds.target) != 'aten.stack.default' or len(bounds.args[0]) != 2:
            return False
        first, last = (_SCALAR_OPS[str(n.target)](n)
                       if isinstance(n, Node) and tuple(n.meta['val'].shape) == () and str(n.target) in _SCALAR_OPS
                       else None for n in bounds.args[0])
        if type(first) is not int or first != 0 or str(values.target) not in RANGE:
            return False
        start, end, step = range_arguments(values)
        if (type(start) is not int or start != 0 or type(step) is not int or step != 1
                or last is not end or values.meta['val'].dtype not in (torch.int32, torch.int64)):
            return False
        with graph.inserting_before(node):
            ones = graph.call_function(aten.ones_like.default, (values,), {'dtype': node.meta['val'].dtype})
        ones.meta = node.meta.copy()
        _replace_and_erase(graph, node, ones)
        return True
    _rewrite_ops(exported, 'aten.searchsorted.Tensor', rewrite, dce=True, lint=False)

def preserve_sdpa_output_layout(exported):
    from torch._prims_common import compute_elementwise_output_logical_to_physical_perm
    def rewrite(graph, node):
        val = node.meta['val']
        order, _ = compute_elementwise_output_logical_to_physical_perm(val)
        if order == list(range(val.ndim)):
            return False
        inv, users, fake_mode = [order.index(ax) for ax in range(val.ndim)], tuple(node.users), getattr(val, 'fake_mode', None)
        with graph.inserting_after(node):
            phys = graph.call_function(aten.permute.default, (node, order))
        with graph.inserting_after(phys):
            dense = graph.call_function(aten.clone.default, (phys,), {'memory_format': torch.contiguous_format})
        with graph.inserting_after(dense):
            restored = graph.call_function(aten.permute.default, (dense, inv))
        if fake_mode is not None:
            with fake_mode:
                phys.meta['val'] = aten.permute.default(val, order)
                dense.meta['val'] = aten.clone.default(phys.meta['val'], memory_format=torch.contiguous_format)
                restored.meta['val'] = aten.permute.default(dense.meta['val'], inv)
        for u in users:
            u.replace_input_with(node, restored)
        return True
    _rewrite_ops(exported, 'aten.scaled_dot_product_attention.default', rewrite, lint=False)

def _cache_key(obj, nested=True):
    if isinstance(obj, torch.Tensor):
        return ('T', tuple(map(str, obj.shape)), tuple(map(str, obj.stride())),
                str(obj.storage_offset()), obj.dtype, obj.device, obj.layout, obj.requires_grad)
    if isinstance(obj, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return (type(obj).__name__, str(obj.node.expr))
    if isinstance(obj, float):
        return None if math.isnan(obj) else ('float', obj, math.copysign(1.0, obj))
    if isinstance(obj, _SCALAR_KEY_TYPES):
        return (type(obj).__name__, obj)
    if nested and isinstance(obj, (tuple, list)):
        parts = tuple(_cache_key(v) for v in obj)
        return None if any(p is None for p in parts) else (type(obj).__name__, parts)
    if nested and isinstance(obj, dict):
        items = tuple((k, _cache_key(v)) for k, v in sorted(obj.items()))
        return None if any(v is None for _, v in items) else ('dict', items)
    return None

def _fresh_fake_tensor(val):
    if isinstance(val, torch.Tensor):
        if val.layout != torch.strided:
            raise ValueError('non-strided fake tensor cannot be isolated')
        stor_elems = val.untyped_storage().size() // max(1, val.element_size())
        return torch.empty(
            (stor_elems,), dtype=val.dtype, device=val.device, requires_grad=val.requires_grad,
        ).as_strided(val.shape, val.stride(), val.storage_offset())
    if isinstance(val, tuple):
        return tuple(_fresh_fake_tensor(x) for x in val)
    if isinstance(val, list):
        return [_fresh_fake_tensor(x) for x in val]
    return val

def _refresh_meta_val(meta, fake_mode):
    try:
        with fake_mode:
            meta['val'] = _fresh_fake_tensor(meta['val'])
        return True
    except Exception:
        return False


def _splice_decomp(graph, node, sub, inp_nodes, is_mutable, fake_mode=None, refresh_val=False):
    placeholders = [sn for sn in sub.graph.nodes if sn.op == 'placeholder']
    if len(placeholders) != len(inp_nodes) or any(
            sn.op in ('get_attr', 'call_module') or (sn.op == 'call_function' and is_mutable(sn.target))
            for sn in sub.graph.nodes):
        return False
    sub_out = next(sn for sn in sub.graph.nodes if sn.op == 'output').args[0]
    env = dict(zip(placeholders, inp_nodes))
    is_seq = isinstance(sub_out, (tuple, list))
    if (is_seq and any(u.op != 'call_function' or u.target is not operator.getitem
                       or len(u.args) != 2 or type(u.args[1]) is not int for u in node.users)) or (
            not is_seq and not isinstance(sub_out, Node)):
        return False
    stack = {'nn_module_stack': node.meta['nn_module_stack']} if 'nn_module_stack' in node.meta else {}
    with graph.inserting_before(node):
        for sn in sub.graph.nodes:
            if sn.op in ('placeholder', 'output'):
                continue
            copied = graph.node_copy(sn, lambda old: env[old])
            meta = {**sn.meta, **stack}
            if refresh_val and fake_mode is not None and 'val' in meta:
                if not _refresh_meta_val(meta, fake_mode):
                    return False
            copied.meta = meta
            env[sn] = copied
    if is_seq:
        for u in list(node.users):
            if not isinstance(item := sub_out[u.args[1]], Node):
                return False
            _replace_and_erase(graph, u, env[item])
    else:
        node.replace_all_uses_with(env[sub_out])
    graph.erase_node(node)
    return True


@contextlib.contextmanager
def _skip_gm_recompile():
    orig = torch.fx.GraphModule.recompile
    torch.fx.GraphModule.recompile = lambda self: None
    try:
        yield
    finally:
        torch.fx.GraphModule.recompile = orig


def _clone_and_functionalize(exported, is_mutable, fx_functionalize):
    new_graph = copy.deepcopy(exported.graph)
    for orig_n, new_n in zip(exported.graph.nodes, new_graph.nodes):
        if orig_n.op == 'placeholder' and new_n.name != orig_n.name:
            new_n.name = orig_n.name
    with _skip_gm_recompile():
        new_gm = torch.fx.GraphModule(exported.graph_module, new_graph)
    new_gm.meta.update(exported.graph_module.meta)
    candidate = copy.copy(exported)
    candidate._graph_module = new_gm
    candidate.__dict__.pop('_infergen_unlifted', None)
    if not fx_functionalize(candidate) or any(
            n.op == 'call_function' and is_mutable(n.target) for n in candidate.graph.nodes):
        return None
    return candidate


def _rewrite_fast_decomp_node(graph, node):
    tname = str(node.target)
    if tname == 'aten.type_as.default' and len(node.args) == 2 and not node.kwargs:
        x, y = node.args
        xv = _tval(x)
        yv = _tval(y)
        if xv is not None and yv is not None:
            if (xv.dtype, xv.device) == (yv.dtype, yv.device):
                _replace_and_erase(graph, node, x)
            else:
                node.target = aten._to_copy.default
                node.args = (x,)
                node.kwargs = {'dtype': yv.dtype, 'device': yv.device}
            return True
    if tname == 'aten.__and__.Tensor' and len(node.args) == 2 and not node.kwargs:
        node.target = aten.bitwise_and.Tensor
        return True
    return False


def _trace_decomp_subgraph(node, fn, fake_inps, arg_t, kw_t, table, fake_mode, decomp_cache, make_fx):
    ak = _cache_key(arg_t)
    kk = _cache_key(kw_t)
    vks = tuple(_cache_key(v, nested=False) for v in fake_inps)
    dkey = (node.target, ak, kk, vks) if (ak is not None and kk is not None and all(k is not None for k in vks)) else None
    if dkey is not None and (cached_sub := decomp_cache.get(dkey)) is not None:
        return cached_sub, True
    try:
        with fake_mode:
            seen_ids = set()
            trace_inps = []
            for v in fake_inps:
                if isinstance(v, torch.Tensor) and id(v) in seen_ids:
                    v = _fresh_fake_tensor(v)
                if isinstance(v, torch.Tensor):
                    seen_ids.add(id(v))
                trace_inps.append(v)

            def _op_fn(*vals):
                rb = lambda o: vals[o] if isinstance(o, _Slot) else _MISS
                return fn(*_map_tree(arg_t, rb), **_map_tree(kw_t, rb))

            sub = make_fx(_op_fn, decomposition_table=table, tracing_mode='real')(*trace_inps)
    except Exception:
        return None, False
    if dkey is not None:
        decomp_cache[dkey] = sub
    return sub, False


def _run_fx_decomp_node(graph, node, table, fake_mode, decomp_cache, is_mutable, make_fx):
    if _rewrite_fast_decomp_node(graph, node):
        return True
    fn = table[node.target]
    inp_nodes = []

    def collect(o):
        if not isinstance(o, Node):
            return _MISS
        if o not in inp_nodes:
            inp_nodes.append(o)
        return _Slot(inp_nodes.index(o))

    arg_t = _map_tree(node.args, collect)
    kw_t = _map_tree(node.kwargs, collect)
    if any('val' not in inp.meta for inp in inp_nodes):
        return False
    fake_inps = [inp.meta['val'] for inp in inp_nodes]
    sub, cached = _trace_decomp_subgraph(node, fn, fake_inps, arg_t, kw_t, table, fake_mode, decomp_cache, make_fx)
    if sub is None:
        return False
    return _splice_decomp(graph, node, sub, inp_nodes, is_mutable, fake_mode=fake_mode, refresh_val=cached)


def _lower_copy_and_contiguous_ops(graph):
    for node in list(graph.nodes):
        if node.op != 'call_function':
            continue
        tname = str(node.target)
        if tname in ('aten.to.dtype', 'aten.to.device', 'aten.to.dtype_layout'):
            x = node.args[0]
            xv = _tval(x)
            nv = _tval(node)
            if xv is None or nv is None:
                continue
            if (xv.dtype, xv.device, xv.layout) == (nv.dtype, nv.device, nv.layout) and not node.kwargs.get('copy', False):
                _replace_and_erase(graph, node, x)
            else:
                kw = {k: getattr(nv, k) for k in ('dtype', 'device', 'layout') if getattr(nv, k) != getattr(xv, k)}
                if node.kwargs.get('memory_format') is not None:
                    kw['memory_format'] = node.kwargs['memory_format']
                node.target = aten._to_copy.default
                node.args = (x,)
                node.kwargs = kw
        elif tname == 'aten.contiguous.default':
            x = node.args[0]
            xv = _tval(x)
            mf = node.kwargs.get('memory_format', node.args[1] if len(node.args) > 1 else torch.contiguous_format)
            if xv is not None and xv.is_contiguous(memory_format=mf):
                _replace_and_erase(graph, node, x)
            else:
                node.target = aten.clone.default
                node.args = (x,)
                node.kwargs = {'memory_format': mf}


def _fx_normalize_table(exported, table):
    """Pure-FX local functionalization + single-op decomposition fast path."""
    from torch.fx.experimental.proxy_tensor import make_fx
    from infergen.compiler.capture.functionalize import _is_mutable_op, fx_functionalize

    fake_mode = next((v.fake_mode for n in exported.graph.nodes
                      if isinstance(v := n.meta.get('val'), torch.Tensor) and hasattr(v, 'fake_mode')), None)
    if fake_mode is None:
        return None
    candidate = _clone_and_functionalize(exported, _is_mutable_op, fx_functionalize)
    if candidate is None:
        return None

    skip = {aten.sym_size.int}
    graph = candidate.graph
    decomp_cache = {}
    for _ in range(4):
        pending = [n for n in list(graph.nodes) if n.op == 'call_function' and n.target in table and n.target not in skip]
        if not pending:
            break
        for node in pending:
            if node.target not in table or node.target in skip:
                continue
            if not _run_fx_decomp_node(graph, node, table, fake_mode, decomp_cache, _is_mutable_op, make_fx):
                return None
    else:
        if any(n.op == 'call_function' and n.target in table and n.target not in skip for n in graph.nodes):
            return None

    _lower_copy_and_contiguous_ops(graph)
    if any(n.op == 'call_function' and _is_mutable_op(n.target) for n in graph.nodes):
        return None
    _finalize(candidate, dce=True)
    return candidate

def _base_decomp_table():
    global _BASE_DECOMP_TABLE
    if _BASE_DECOMP_TABLE is None:
        from infergen.compiler.analysis import index_domains as _idom, ops as _ops
        table = torch.export.default_decompositions()
        preserved = set().union(
            *(getattr(_ops, k) for k in (
                'POINTWISE', 'MATRIX', 'REDUCE', 'SOFTMAX', 'PAD', 'PERMUTE', 'FACTORY',
                'OTHER', 'RANGE', 'PARTITION', 'LAYOUT_SCALARS',
            )),
            _idom.NORMALIZATION_OPERATORS,
            _idom.RESHAPE_OPERATORS,
        )
        preserved.update(str(getattr(pkt, ov)) for name in _PRESERVED_PACKETS
                         for pkt in (getattr(aten, name),) for ov in pkt.overloads())
        for op in tuple(table):
            if op._schema.name not in _SELECTIVE_PRIMITIVE_DECOMPOSITIONS and (
                    str(op) in preserved or torch.Tag.pointwise in op.tags or torch.Tag.reduction in op.tags):
                table.pop(op)
        table[aten.type_as.default] = type_as_forward
        table[aten.scaled_dot_product_attention.default] = sdpa_forward
        _BASE_DECOMP_TABLE = table
    return _BASE_DECOMP_TABLE

def rewrite_view_as(exported):
    """Rewrite aten.{view,reshape,expand}_as(x, ref) to explicit-size aten.{reshape,expand}(x, sizes)."""
    graph = exported.graph_module.graph
    changed = False
    target_map = {
        'aten.view_as.default': torch.ops.aten.reshape.default,
        'aten.reshape_as.default': torch.ops.aten.reshape.default,
        'aten.expand_as.default': torch.ops.aten.expand.default,
    }
    for node in list(graph.nodes):
        new_target = target_map.get(str(node.target)) if node.op == 'call_function' else None
        if (new_target is not None
                and len(node.args) == 2 and isinstance(node.args[1], torch.fx.Node)
                and isinstance(node.args[1].meta.get('val'), torch.Tensor)):
            sizes = []
            with graph.inserting_before(node):
                for axis, size in enumerate(node.args[1].meta['val'].shape):
                    if type(size) is int:
                        sizes.append(size)
                    else:
                        dim = graph.call_function(torch.ops.aten.sym_size.int, (node.args[1], axis))
                        dim.meta['val'] = size
                        sizes.append(dim)
            node.target = new_target
            node.args = (node.args[0], sizes)
            changed = True
    if changed:
        _finalize(exported, dce=True)


from infergen.compiler.decomp.scaled_scan import rewrite_scaled_cumsum_to_affine_scan


def normalize_exported(exported, example=None):
    from infergen.compiler.capture.feature_bridge import validate_purity

    with _defer_finalize() as seg_state:
        normalize_segmented_mm(exported)
    validate_purity(exported)
    table = _base_decomp_table()
    with _defer_finalize() as sdpa_state:
        preserve_sdpa_output_layout(exported)
    with _defer_finalize() as norm_state:
        normalized = _fx_normalize_table(exported, table)
        if normalized is None:
            if seg_state[1] or sdpa_state[0]:
                exported.graph_module.recompile()
            normalized = exported.run_decompositions(table)
        for fn in (
            rewrite_causal_depthwise_conv, rewrite_empty_assembly, rewrite_view_as, lower_complex,
            fold_two_value_mask_casts, fold_bool_pair_masked_fill, drop_empty_cat_operands,
            lambda p: split_cat_inside_matmul(p, example), lambda p: narrow_masked_concat(p, example),
            rewrite_identity_index_select, fold_contiguous_position_segments, fold_single_segment_search,
            rewrite_scaled_cumsum_to_affine_scan,
        ):
            fn(normalized)
    if norm_state[0]:
        normalized.graph.lint()
        normalized.graph_module.recompile()
    return normalized
