"""Algebraic lowering of P * L(cumsum(U / P)) scans into division-free affine recurrences."""
from __future__ import annotations

import operator

import torch
from torch._higher_order_ops.scan import scan_op
from torch.fx import Graph, GraphModule, Node

from infergen.compiler.capture.contract import _finalize
from infergen.compiler.decomp.rewrites import _emit, _tval, aten

_COPY_OPS = frozenset((
    'aten.alias.default',
    'aten.contiguous.default',
    'aten.clone.default',
    'aten.detach.default',
))
_CAST_OPS = frozenset((
    'aten._to_copy.default',
    'aten.to.dtype',
    'aten.to.dtype_layout',
))
_LINEAR_UNARY_OPS = frozenset((
    'aten.neg.default',
    'aten.mul.Scalar',
    'aten.div.Scalar',
    *_COPY_OPS,
    *_CAST_OPS,
))
_META_NOOP_OPS = frozenset((
    'aten._assert_tensor_metadata.default',
))


def _align_map(amap: tuple, target_ndim: int) -> tuple | None:
    pad = target_ndim - len(amap)
    if pad < 0:
        return None
    return (None,) * pad + amap


def _step_view_back(cur: Node, val: torch.Tensor) -> tuple[Node, str, object] | None:
    op = str(cur.target)
    args = cur.args
    if op in _COPY_OPS and args and isinstance(args[0], Node):
        return args[0], 'copy', None
    if op in _CAST_OPS and args and isinstance(args[0], Node):
        src_val = _tval(args[0])
        if (src_val is not None and src_val.is_floating_point() and not src_val.is_complex()
                and val.device == src_val.device):
            return args[0], 'cast', val.dtype
        return None
    if op == 'aten.unsqueeze.default' and len(args) >= 2 and isinstance(args[0], Node) and type(args[1]) is int:
        return args[0], 'unsqueeze', int(args[1]) % val.ndim
    if op == 'aten.squeeze.dim' and len(args) >= 2 and isinstance(args[0], Node) and type(args[1]) is int:
        src_val = _tval(args[0])
        if src_val is not None and not cur.kwargs:
            return args[0], 'squeeze', int(args[1]) % src_val.ndim
        return None
    if op == 'aten.transpose.int' and len(args) >= 3 and isinstance(args[0], Node):
        if type(args[1]) is int and type(args[2]) is int:
            return args[0], 'transpose', (int(args[1]) % val.ndim, int(args[2]) % val.ndim)
        return None
    if op == 'aten.permute.default' and len(args) >= 2 and isinstance(args[0], Node):
        if isinstance(args[1], (list, tuple)) and all(type(d) is int for d in args[1]):
            return args[0], 'permute', tuple(int(d) % val.ndim for d in args[1])
        return None
    if op == 'aten.expand.default' and len(args) >= 2 and isinstance(args[0], Node):
        if isinstance(args[1], (list, tuple)) and not cur.kwargs:
            return args[0], 'expand', tuple(args[1])
        return None
    if op == 'aten.slice.Tensor' and len(args) >= 4 and isinstance(args[0], Node) and not cur.kwargs:
        if type(args[1]) is int:
            dim = int(args[1]) % val.ndim
            start = 0 if args[2] is None else args[2]
            end = args[3]
            step = 1 if len(args) < 5 or args[4] is None else args[4]
            if all(type(v) is int for v in (start, end, step)) and step >= 1:
                return args[0], 'slice', (dim, start, end, step)
    return None


def _apply_forward_map(amap: list, cur_ax: int, kind: str, spec: object, src_val: torch.Tensor, out_val: torch.Tensor):
    if kind in ('copy', 'cast'):
        return amap, cur_ax
    if kind == 'unsqueeze':
        d = int(spec)
        amap.insert(d, None)
        return amap, cur_ax + int(d <= cur_ax)
    if kind == 'squeeze':
        d = int(spec)
        if d == cur_ax or src_val.shape[d] != 1:
            return None
        amap.pop(d)
        return amap, cur_ax - int(d < cur_ax)
    if kind == 'transpose':
        a, b = spec
        amap[a], amap[b] = amap[b], amap[a]
        nxt_ax = b if cur_ax == a else (a if cur_ax == b else cur_ax)
        return amap, nxt_ax
    if kind == 'permute':
        perm = spec
        new_map = [amap[i] for i in perm]
        return new_map, perm.index(cur_ax)
    if kind == 'expand':
        pad = out_val.ndim - src_val.ndim
        if pad < 0 or str(out_val.shape[cur_ax + pad]) != str(src_val.shape[cur_ax]):
            return None
        return [None] * pad + amap, cur_ax + pad
    if kind == 'slice':
        dim, start, end, step = spec
        if dim == cur_ax:
            return None
        amap[dim] = ('slice', amap[dim], start, end, step)
        return amap, cur_ax
    return None


def _build_trace_result(root: Node, r_node: Node, p_dim: int, root_val: torch.Tensor, steps: list, is_log: bool):
    amap = [('src', i) for i in range(root_val.ndim)]
    cur_ax = p_dim
    ops_chain = []
    prev_val = root_val
    for kind, spec, out_v in reversed(steps):
        res = _apply_forward_map(amap, cur_ax, kind, spec, prev_val, out_v)
        if res is None:
            return None
        amap, cur_ax = res
        ops_chain.append((kind, spec, out_v))
        prev_val = out_v
    return (root, r_node, p_dim, cur_ax, tuple(ops_chain), tuple(amap), is_log)


def _trace_exp_cumsum(exp_arg: Node, base_steps: list, *, inverted: bool):
    steps = list(base_steps)
    cur = exp_arg
    negated = False
    seen = set()
    while isinstance(cur, Node) and cur.op == 'call_function' and cur not in seen:
        seen.add(cur)
        val = _tval(cur)
        if val is None or not val.is_floating_point() or val.is_complex():
            return None
        op = str(cur.target)
        if op == 'aten.cumsum.default':
            if (negated != inverted or len(cur.args) < 2 or not isinstance(cur.args[0], Node)
                    or type(cur.args[1]) is not int or set(cur.kwargs) - {'dtype'}):
                return None
            g_node = cur.args[0]
            g_val = _tval(g_node)
            p_dim = int(cur.args[1]) % val.ndim
            if (g_val is None or not g_val.is_floating_point() or g_val.is_complex()
                    or not isinstance(val.shape[p_dim], torch.SymInt)):
                return None
            return _build_trace_result(cur, g_node, p_dim, val, steps, True)
        if inverted and not negated and (
                (op == 'aten.neg.default' and len(cur.args) == 1 and isinstance(cur.args[0], Node) and not cur.kwargs)
                or (op == 'aten.mul.Scalar' and len(cur.args) == 2 and isinstance(cur.args[0], Node)
                    and cur.args[1] in (-1, -1.0) and not cur.kwargs)):
            negated = True
            cur = cur.args[0]
            continue
        step = _step_view_back(cur, val)
        if step is None:
            return None
        prev, kind, spec = step
        steps.append((kind, spec, val))
        cur = prev
    return None


def _trace_cumprod_view(node: Node, cache: dict, *, inverted: bool = False):
    key = (node, inverted)
    if key in cache:
        return cache[key]
    steps = []
    cur = node
    seen = set()
    while isinstance(cur, Node) and cur.op == 'call_function' and cur not in seen:
        seen.add(cur)
        val = _tval(cur)
        if val is None or not val.is_floating_point() or val.is_complex():
            cache[key] = None
            return None
        op = str(cur.target)
        if not inverted and op == 'aten.cumprod.default':
            if (len(cur.args) < 2 or not isinstance(cur.args[0], Node) or type(cur.args[1]) is not int
                    or set(cur.kwargs) - {'dtype'}):
                cache[key] = None
                return None
            r_node = cur.args[0]
            r_val = _tval(r_node)
            p_dim = int(cur.args[1]) % val.ndim
            if (r_val is None or not r_val.is_floating_point() or r_val.is_complex()
                    or not isinstance(val.shape[p_dim], torch.SymInt)):
                cache[key] = None
                return None
            result = _build_trace_result(cur, r_node, p_dim, val, steps, False)
            cache[key] = result
            return result
        if op == 'aten.exp.default' and len(cur.args) == 1 and isinstance(cur.args[0], Node) and not cur.kwargs:
            result = _trace_exp_cumsum(cur.args[0], steps, inverted=inverted)
            cache[key] = result
            return result
        step = _step_view_back(cur, val)
        if step is None:
            cache[key] = None
            return None
        prev, kind, spec = step
        steps.append((kind, spec, val))
        cur = prev
    cache[key] = None
    return None


def _unwrap_reciprocal(node: Node) -> Node | None:
    if not isinstance(node, Node) or node.op != 'call_function' or node.kwargs:
        return None
    op = str(node.target)
    if op == 'aten.reciprocal.default' and len(node.args) == 1 and isinstance(node.args[0], Node):
        return node.args[0]
    if op == 'aten.pow.Tensor_Scalar' and len(node.args) == 2 and isinstance(node.args[0], Node) and node.args[1] in (-1, -1.0):
        return node.args[0]
    if op == 'aten.div.Tensor' and len(node.args) == 2 and node.args[0] in (1, 1.0) and isinstance(node.args[1], Node):
        return node.args[1]
    return None


def _match_divided_cumsum(node: Node, view_cache: dict):
    if (node.op != 'call_function' or str(node.target) != 'aten.cumsum.default'
            or len(node.args) != 2 or not isinstance(node.args[0], Node)
            or type(node.args[1]) is not int or set(node.kwargs) - {'dtype'}):
        return None
    q_node = node.args[0]
    c_val, q_val = _tval(node), _tval(q_node)
    if (c_val is None or q_val is None or not c_val.is_floating_point() or c_val.is_complex()
            or not q_val.is_floating_point() or q_val.is_complex() or c_val.shape != q_val.shape):
        return None
    c_dim = int(node.args[1]) % c_val.ndim
    if not isinstance(c_val.shape[c_dim], torch.SymInt):
        return None
    if any(type(d) is not int for i, d in enumerate(c_val.shape) if i != c_dim):
        return None
    if q_node.op != 'call_function' or q_node.kwargs or len(q_node.args) != 2:
        return None
    q_op = str(q_node.target)
    pairs = []
    if q_op == 'aten.div.Tensor' and isinstance(q_node.args[0], Node) and isinstance(q_node.args[1], Node):
        pairs.append((q_node.args[0], q_node.args[1], False))
    elif q_op == 'aten.mul.Tensor':
        a, b = q_node.args
        if isinstance(a, Node) and isinstance(b, Node):
            if (pv := _unwrap_reciprocal(b)) is not None:
                pairs.append((a, pv, False))
            if (pv := _unwrap_reciprocal(a)) is not None:
                pairs.append((b, pv, False))
            pairs.append((a, b, True))
            pairs.append((b, a, True))
    for u_node, p_view, inv in pairs:
        u_val = _tval(u_node)
        if u_val is None or u_val.is_complex() or u_val.device != c_val.device:
            continue
        traced = _trace_cumprod_view(p_view, view_cache, inverted=inv)
        if traced is None:
            continue
        p_node, r_node, p_dim, p_ax, ops_chain, amap, is_log = traced
        pv_val = _tval(p_view)
        if pv_val is None or q_val.ndim < pv_val.ndim:
            continue
        aligned = _align_map(amap, q_val.ndim)
        p_stream_ax = p_ax + (q_val.ndim - pv_val.ndim)
        if aligned is None or p_stream_ax != c_dim:
            continue
        if str(q_val.shape[c_dim]) != str(p_node.meta['val'].shape[p_dim]):
            continue
        return {
            'cumsum': node, 'p_node': p_node, 'r_node': r_node, 'p_dim': p_dim,
            'ops_chain': ops_chain, 'aligned': aligned, 'c_dim': c_dim, 'u_node': u_node,
            'is_log': is_log,
        }
    return None


def _propagate_user(u: Node, v: Node, p_node: Node, scaled: dict, view_cache: dict):
    op = str(u.target)
    u_val, v_val = _tval(u), _tval(v)
    if u_val is None or v_val is None or not u_val.is_floating_point() or u_val.is_complex():
        return None
    v_map = scaled[v]
    if op == 'aten.mul.Tensor' and len(u.args) == 2 and not u.kwargs:
        other = u.args[1] if u.args[0] is v else (u.args[0] if u.args[1] is v else None)
        if other is None or other in scaled:
            return None
        if isinstance(other, Node) and (traced := _trace_cumprod_view(other, view_cache)) is not None:
            if traced[0] is p_node and u_val.shape == v_val.shape and _align_map(traced[5], u_val.ndim) == v_map:
                return ('cancel', v)
        new_map = _align_map(v_map, u_val.ndim)
        if new_map is None:
            return None
        off = u_val.ndim - v_val.ndim
        if any(v_map[i] is not None and str(u_val.shape[off + i]) != str(v_val.shape[i]) for i in range(v_val.ndim)):
            return None
        return ('scale', new_map)
    if op in _LINEAR_UNARY_OPS and u.args and u.args[0] is v and u_val.shape == v_val.shape and u_val.device == v_val.device:
        return ('scale', v_map)
    if op == 'aten.div.Tensor' and len(u.args) == 2 and not u.kwargs and u.args[0] is v and u.args[1] not in scaled:
        new_map = _align_map(v_map, u_val.ndim)
        if new_map is None:
            return None
        off = u_val.ndim - v_val.ndim
        if any(v_map[i] is not None and str(u_val.shape[off + i]) != str(v_val.shape[i]) for i in range(v_val.ndim)):
            return None
        return ('scale', new_map)
    if op in ('aten.add.Tensor', 'aten.sub.Tensor') and len(u.args) == 2 and not (set(u.kwargs) - {'alpha'}):
        a, b = u.args
        if a in scaled and b in scaled:
            a_val, b_val = _tval(a), _tval(b)
            if a_val is not None and b_val is not None and scaled[a] == scaled[b] and u_val.shape == a_val.shape == b_val.shape:
                return ('scale', scaled[a])
            return None
        return ('wait', None) if (a in scaled or b in scaled) else None
    return None


def _collect_canceling_closure(p_node: Node, seeds: list[dict], view_cache: dict):
    scaled = {s['cumsum']: s['aligned'] for s in seeds}
    cancel_muls: dict[Node, Node] = {}
    pending_add: set[Node] = set()
    queue = [s['cumsum'] for s in seeds]
    idx = 0
    while idx < len(queue):
        v = queue[idx]
        idx += 1
        for u in v.users:
            if u.op != 'call_function':
                return None
            if str(u.target) in _META_NOOP_OPS:
                continue
            if u in cancel_muls:
                if cancel_muls[u] is not v:
                    return None
                continue
            res = _propagate_user(u, v, p_node, scaled, view_cache)
            if res is None:
                return None
            action, payload = res
            if action == 'cancel':
                cancel_muls[u] = payload
            elif action == 'wait':
                pending_add.add(u)
            elif u not in scaled:
                scaled[u] = payload
                pending_add.discard(u)
                queue.append(u)
            elif scaled[u] != payload:
                return None
    if pending_add or not cancel_muls:
        return None
    for v in scaled:
        for u in v.users:
            if u.op == 'call_function' and str(u.target) in _META_NOOP_OPS:
                continue
            if u not in scaled and u not in cancel_muls:
                return None
    return scaled, cancel_muls


def _replay_ops_chain(graph: Graph, r_node: Node, p_dtype: torch.dtype, ops_chain: tuple) -> Node:
    cur = r_node
    cur_val = _tval(cur)
    if cur_val.dtype != p_dtype:
        cur = _emit(graph, aten.to.dtype, (cur, p_dtype), cur_val.to(p_dtype))
        cur_val = cur.meta['val']
    for kind, spec, out_v in ops_chain:
        if kind == 'copy':
            continue
        if kind == 'cast':
            cur = _emit(graph, aten.to.dtype, (cur, spec), cur_val.to(spec))
        elif kind == 'unsqueeze':
            cur = _emit(graph, aten.unsqueeze.default, (cur, spec), out_v)
        elif kind == 'squeeze':
            cur = _emit(graph, aten.squeeze.dim, (cur, spec), out_v)
        elif kind == 'transpose':
            cur = _emit(graph, aten.transpose.int, (cur, spec[0], spec[1]), out_v)
        elif kind == 'permute':
            cur = _emit(graph, aten.permute.default, (cur, list(spec)), out_v)
        elif kind == 'expand':
            cur = _emit(graph, aten.expand.default, (cur, list(spec)), out_v)
        elif kind == 'slice':
            dim, start, end, step = spec
            cur = _emit(graph, aten.slice.Tensor, (cur, dim, start, end, step), out_v)
        cur_val = cur.meta['val']
    return cur


def _expand_to_target(graph: Graph, src: Node, sym_ref: Node, target_val: torch.Tensor) -> Node:
    src_val = _tval(src)
    if tuple(str(d) for d in src_val.shape) == tuple(str(d) for d in target_val.shape):
        return src
    sizes = []
    for ax, sz in enumerate(target_val.shape):
        if type(sz) is int:
            sizes.append(sz)
        else:
            sizes.append(_emit(graph, aten.sym_size.int, (sym_ref, ax), sz))
    return _emit(graph, aten.expand.default, (src, sizes), target_val)


def _make_affine_body(slice_fake: torch.Tensor) -> GraphModule:
    sub_graph = Graph()
    carry = sub_graph.placeholder('arg0_1')
    factor = sub_graph.placeholder('arg1_1')
    addition = sub_graph.placeholder('arg2_1')
    for ph in (carry, factor, addition):
        ph.meta['val'] = slice_fake
    mul = sub_graph.call_function(aten.mul.Tensor, (factor, carry))
    mul.meta['val'] = slice_fake
    add = sub_graph.call_function(aten.add.Tensor, (mul, addition))
    add.meta['val'] = slice_fake
    clone = sub_graph.call_function(aten.clone.default, (add,))
    clone.meta['val'] = slice_fake
    sub_graph.output([add, clone])
    sub_graph.lint()
    return GraphModule({}, sub_graph)


def _emit_affine_replacement(exported, graph: Graph, seed: dict, sub_idx: int) -> Node:
    c_node = seed['cumsum']
    c_val = _tval(c_node)
    out_dtype = c_val.dtype
    c_dim = seed['c_dim']
    p_dtype = _tval(seed['p_node']).dtype

    with graph.inserting_before(c_node):
        r_src = seed['r_node']
        if seed.get('is_log'):
            rv = _tval(r_src)
            if rv.dtype != p_dtype:
                r_src = _emit(graph, aten.to.dtype, (r_src, p_dtype), rv.to(p_dtype))
            r_src = _emit(graph, aten.exp.default, (r_src,), _tval(r_src).exp())
        r_b = _replay_ops_chain(graph, r_src, p_dtype, seed['ops_chain'])
        if _tval(r_b).dtype != out_dtype:
            r_b = _emit(graph, aten.to.dtype, (r_b, out_dtype), _tval(r_b).to(out_dtype))
        u_cur = seed['u_node']
        if _tval(u_cur).dtype != out_dtype:
            u_cur = _emit(graph, aten.to.dtype, (u_cur, out_dtype), _tval(u_cur).to(out_dtype))
        if c_dim != 0:
            r_b = _emit(graph, aten.transpose.int, (r_b, 0, c_dim))
            u_cur = _emit(graph, aten.transpose.int, (u_cur, 0, c_dim))
            target_val = c_val.transpose(0, c_dim)
        else:
            target_val = c_val
        r_stream = _expand_to_target(graph, r_b, r_b, target_val)
        u_stream = _expand_to_target(graph, u_cur, r_b, target_val)
        state_shape = tuple(int(d) for d in target_val.shape[1:])
        init_fake = target_val.select(0, 0).new_zeros(state_shape, dtype=out_dtype)
        init_zeros = _emit(
            graph, aten.zeros.default, (list(state_shape),), init_fake,
            {'dtype': out_dtype, 'device': target_val.device},
        )
        sub_name = f'_scaled_affine_scan_{sub_idx}'
        while hasattr(exported.graph_module, sub_name):
            sub_idx += 1
            sub_name = f'_scaled_affine_scan_{sub_idx}'
        exported.graph_module.add_submodule(sub_name, _make_affine_body(init_fake))
        body_attr = graph.get_attr(sub_name)
        scan_node = graph.call_function(scan_op, (body_attr, [init_zeros], [r_stream, u_stream], ()), {})
        scan_node.meta['val'] = [init_fake, target_val]
        out_node = graph.call_function(operator.getitem, (scan_node, 1), {})
        out_node.meta['val'] = target_val
        if c_dim != 0:
            out_node = _emit(graph, aten.transpose.int, (out_node, 0, c_dim), c_val)
    return out_node


def rewrite_scaled_cumsum_to_affine_scan(exported) -> int:
    """Lower P * L(cumsum(U / P)) where P = cumprod(r) into division-free affine scan_op recurrences."""
    graph = exported.graph_module.graph
    view_cache: dict = {}
    groups: dict[Node, list[dict]] = {}
    for node in list(graph.nodes):
        matched = _match_divided_cumsum(node, view_cache)
        if matched is not None:
            groups.setdefault(matched['p_node'], []).append(matched)
    if not groups:
        return 0

    rewritten = 0
    sub_idx = 0
    for p_node, seeds in groups.items():
        closure = _collect_canceling_closure(p_node, seeds, view_cache)
        if closure is None:
            continue
        _scaled, cancel_muls = closure
        seed_reps: dict[Node, Node] = {}
        for seed in seeds:
            c_node = seed['cumsum']
            rep = _emit_affine_replacement(exported, graph, seed, sub_idx)
            sub_idx += 1
            seed_reps[c_node] = rep
            c_node.replace_all_uses_with(rep)
        for mul_node, inner_v in cancel_muls.items():
            rep_v = seed_reps.get(inner_v, inner_v)
            mul_val, rep_val = _tval(mul_node), _tval(rep_v)
            if mul_val is not None and rep_val is not None and mul_val.dtype != rep_val.dtype:
                with graph.inserting_before(mul_node):
                    rep_v = _emit(graph, aten.to.dtype, (rep_v, mul_val.dtype), mul_val)
            mul_node.replace_all_uses_with(rep_v)
        rewritten += len(seeds)

    if rewritten:
        _finalize(exported, dce=True, lint=True)
    return rewritten
